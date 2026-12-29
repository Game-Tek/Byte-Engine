//! Virtual shadow maps: the alternative to cascades for the first shadowed directional light.
//!
//! The light's shadow is a clipmap of [`VIRTUAL_SHADOW_LEVELS`] levels around the first sink's camera. Each level is a
//! virtual map of [`VIRTUAL_SHADOW_RESOLUTION`] texels a side, cut into pages, and only the pages receivers need hold
//! depth, in a pool that keeps them across frames. The design follows *Virtual Shadow Maps* (Sakmary, Ryan, Hall,
//! Lustri) in *GPU Zen 3*, and its companion code; see the
//! [design note](/docs/develop/rendering/visibility/virtual-shadow-maps) for where the engine departs from it.
//!
//! This module places the levels on the CPU, a pure function of the light, the camera, and the previous placement.
//! [`super::super::render_pass::lighting::virtual_shadows::VirtualShadowMaps`] owns the GPU state and records the page passes.

use math::{Matrix, Point, UnitVector, inverse};
use maths_rs::{Vec3f, Vec4f};

use crate::rendering::View;

/// Levels in a light's clipmap. Level `l` spans the first level's size times `2^l`.
pub(crate) const VIRTUAL_SHADOW_LEVELS: usize = 16;
/// Texels per side of every level's virtual map.
pub(crate) const VIRTUAL_SHADOW_RESOLUTION: u32 = 4096;
/// Texels per side of a page.
pub(crate) const VIRTUAL_SHADOW_PAGE_TEXELS: u32 = 128;
/// Pages per side of a level, and of its page table.
pub(crate) const VIRTUAL_SHADOW_PAGES: u32 = VIRTUAL_SHADOW_RESOLUTION / VIRTUAL_SHADOW_PAGE_TEXELS;
/// How far each level's depth range reaches toward and away from the light, from the camera, in meters.
pub(crate) const VIRTUAL_SHADOW_DEPTH_REACH: f32 = 1000.0;
/// The most pages the pool holds: 128 pages a side keep the pool within 16,384 texels, which every backend creates.
pub(crate) const MAX_VIRTUAL_SHADOW_POOL_PAGES: u32 = 16384;
/// The bias added to page grid coordinates on the GPU, a multiple of [`VIRTUAL_SHADOW_PAGES`], so they stay positive and
/// a page's table slot is the remainder of an unsigned division. It covers grids of a million pages each way.
pub(crate) const VIRTUAL_SHADOW_ORIGIN_BIAS: i32 = 1 << 20;
/// Keep a 32-texel caster on both requested fallback levels. Each halves its projected diameter.
pub(crate) const VIRTUAL_SHADOW_MIN_CASTER_TEXELS: f32 = 8.0;
/// New pages per frame. Receivers without coverage get fallback pages before finer detail.
pub(crate) const VIRTUAL_SHADOW_MAX_ALLOCATIONS_PER_FRAME: u32 = 48;

/// The `DirectionalShadowTechnique` enum chooses how directional lights cast shadows.
///
/// Set it with `render.directional-shadows.technique` at startup.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DirectionalShadowTechnique {
	/// Four cascades per light, up to four lights, fitted to what the camera sees and redrawn on a texel budget.
	#[default]
	Cascades,
	/// One virtual shadow map, for the first directional light: 16 levels whose pages hold depth only where receivers
	/// need it, and keep it until something changes it.
	Virtual,
}

impl std::str::FromStr for DirectionalShadowTechnique {
	type Err = String;

	fn from_str(name: &str) -> Result<Self, Self::Err> {
		match name {
			"cascades" => Ok(Self::Cascades),
			"virtual" => Ok(Self::Virtual),
			_ => Err(format!(
				"Directional shadow technique was not set. The most likely cause is that `{name}` is neither `cascades` nor `virtual`."
			)),
		}
	}
}

/// The `VirtualShadowSettings` struct sizes a virtual shadow map: how large its finest level is, how coarse a level
/// receivers pick, and how many pages hold depth at once.
///
/// Set it with the startup parameters under `render.directional-shadows`; see
/// [`super::super::VIRTUAL_SHADOW_LEVEL_SIZE_PARAMETER`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VirtualShadowSettings {
	first_level_size: f32,
	level_bias: f32,
	pool_pages: u32,
}

impl Default for VirtualShadowSettings {
	fn default() -> Self {
		Self {
			first_level_size: 4.0,
			level_bias: 1.0,
			pool_pages: 4096,
		}
	}
}

impl VirtualShadowSettings {
	/// Returns settings whose finest level spans `first_level_size` meters, whose receivers measure their distance
	/// scaled by `level_bias`, and whose pool holds `pool_pages` pages.
	///
	/// # Errors
	///
	/// Returns an error when the size or bias isn't a positive finite number, or the pool holds no pages or more than
	/// 16,384, which keeps the pool within 16,384 texels a side.
	pub fn new(first_level_size: f32, level_bias: f32, pool_pages: u32) -> Result<Self, String> {
		if !(first_level_size.is_finite() && first_level_size > 0.0) {
			return Err(format!(
				"Virtual shadow level size was not set. The most likely cause is that {first_level_size} is not a positive number of meters. Set `render.directional-shadows.first-level-size` to a size such as 4."
			));
		}
		if !(level_bias.is_finite() && level_bias > 0.0) {
			return Err(format!(
				"Virtual shadow level bias was not set. The most likely cause is that {level_bias} is not a positive number. Set `render.directional-shadows.level-bias` to a bias such as 1."
			));
		}
		if !(1..=MAX_VIRTUAL_SHADOW_POOL_PAGES).contains(&pool_pages) {
			return Err(format!(
				"Virtual shadow pool was not set. The most likely cause is that {pool_pages} pages lie outside 1 through {MAX_VIRTUAL_SHADOW_POOL_PAGES}. Set `render.directional-shadows.pool-pages` to a count in that range, such as 4096."
			));
		}
		Ok(Self {
			first_level_size,
			level_bias,
			pool_pages,
		})
	}

	/// Returns the side of the finest level, in meters.
	pub fn first_level_size(&self) -> f32 {
		self.first_level_size
	}

	/// Returns the scale on the distance the receiver level rule measures.
	pub fn level_bias(&self) -> f32 {
		self.level_bias
	}

	/// Returns how many pages hold depth at once.
	pub fn pool_pages(&self) -> u32 {
		self.pool_pages
	}

	/// Returns the pool's pages per row: the pool is a square of pages, rounded up, so its texels stay within a
	/// texture side every backend creates.
	pub(crate) fn pool_pages_per_row(&self) -> u32 {
		(self.pool_pages as f32).sqrt().ceil() as u32
	}
}

/// The `VirtualShadowLevels` struct is one frame's placement of a light's clipmap: each level's view and where its
/// pages lie on the world-fixed page grid.
///
/// Make it with [`place_virtual_shadow_levels`] each frame, from the previous frame's placement, and write it into the
/// views and the page passes' frame data.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct VirtualShadowLevels {
	/// Distance multiplier shared by receiver marking, sampling, and caster culling.
	receiver_bias: f32,
	/// Each level's orthographic view, looking along the light.
	pub(crate) views: [View; VIRTUAL_SHADOW_LEVELS],
	/// The shared light-rotation rows (x, y, z) that project any world position into world-fixed light space once.
	pub(crate) light_rows: [[f32; 4]; 3],
	/// Each level's first page column and row on the level's world-fixed page grid. Columns grow along the light
	/// view's x axis, rows against its y axis, as texel rows grow down the map.
	pub(crate) origin_pages: [[i32; 2]; VIRTUAL_SHADOW_LEVELS],
	/// Each level's origin pages last frame, or this frame's when there was none.
	pub(crate) previous_origin_pages: [[i32; 2]; VIRTUAL_SHADOW_LEVELS],
	/// The light-space depth of every level's near plane, which follows the camera along the light.
	pub(crate) front: f32,
	/// Whether every page must be freed: there was no previous placement, or the light turned.
	pub(crate) free_all: bool,
	/// The direction the light travels, which the next frame compares against.
	pub(crate) light_direction: UnitVector,
}

impl VirtualShadowLevels {
	/// Returns a conservative orthographic view covering every shadow caster that can land on a page marked by
	/// `camera_view` within `shadow_distance` meters.
	pub(crate) fn caster_view(&self, camera_view: View, settings: VirtualShadowSettings, shadow_distance: f32) -> Option<View> {
		let receiver_view = if camera_view.y_fov() > math::Degrees::new(0.0) {
			let far = camera_view.far().min(shadow_distance);
			// A NaN range leaves nothing to shadow either.
			if far.partial_cmp(&camera_view.near()) != Some(std::cmp::Ordering::Greater) {
				return None;
			}
			camera_view.from_from_z_planes(camera_view.near(), far)
		} else {
			camera_view
		};
		// Every level shares the light's orientation and near-plane depth; level 0's view space has z in 0..depth.
		let light_view = self.views[0].view();
		let mut min_x = f32::INFINITY;
		let mut max_x = f32::NEG_INFINITY;
		let mut min_y = f32::INFINITY;
		let mut max_y = f32::NEG_INFINITY;
		for corner in receiver_view.get_frustum_corners() {
			let point = light_view * Vec4f::from((corner.into_maths(), 1.0));
			min_x = min_x.min(point.x);
			max_x = max_x.max(point.x);
			min_y = min_y.min(point.y);
			max_y = max_y.max(point.y);
		}
		if !(min_x.is_finite() && max_x.is_finite() && min_y.is_finite() && max_y.is_finite()) {
			return None;
		}
		// Matches `virtual_shadow_receiver_level` and `last_level` in `virtual-shadow-mark.besl`.
		let first_level = (shadow_distance * self.receiver_bias / (0.4375 * settings.first_level_size()))
			.max(1e-6)
			.log2()
			.ceil()
			.clamp(0.0, (VIRTUAL_SHADOW_LEVELS - 1) as f32) as usize;
		let max_level = (first_level + 2).min(VIRTUAL_SHADOW_LEVELS - 1);
		let max_size = virtual_shadow_level_size(settings.first_level_size(), max_level);
		// One marked page spans `max_size / VIRTUAL_SHADOW_PAGES`, and marking reaches 16 texels around each receiver.
		let margin = max_size / VIRTUAL_SHADOW_PAGES as f32 + max_size * (16.0 / VIRTUAL_SHADOW_RESOLUTION as f32);
		let origin = Point::from_maths(self.views[0].eye());
		Some(View::new_orthographic(
			min_x - margin,
			max_x + margin,
			min_y - margin,
			max_y + margin,
			0.0,
			2.0 * VIRTUAL_SHADOW_DEPTH_REACH,
			origin,
			self.light_direction,
		))
	}
}

/// Returns the side, in meters, of level `level` of a clipmap whose finest level spans `first_level_size`.
pub(crate) fn virtual_shadow_level_size(first_level_size: f32, level: usize) -> f32 {
	first_level_size * (1u32 << level) as f32
}

/// Fits the camera frustum within one unit of radial distance to the light's two transverse axes.
/// Perspective rays have camera coordinates (x, y, 1) before normalization. Project their rectangle,
/// include the eye, and intersect each interval with the unit sphere's extent. This bounds every
/// normalized ray, including extrema between corners and all receivers of finer levels needing fallback.
fn receiver_fit(view: View, light_rotation: Matrix) -> (f32, [f32; 2]) {
	let projection = view.projection();
	let reference = 37.5_f32.to_radians().tan();
	let tangent = projection[5].abs().recip();
	if view.y_fov().value() <= 0.0 || tangent >= reference {
		return (1.0, [0.0; 2]);
	}
	let axes = light_rotation * inverse(view.view());
	let mut scale = tangent / reference;
	let mut intervals = [[0.0; 2]; 2];
	for (axis, interval) in intervals.iter_mut().enumerate() {
		let row = axis * 4;
		let x = axes[row] / projection[0];
		let y = axes[row + 1] / projection[5];
		let forward = axes[row + 2] - x * projection[2] - y * projection[6];
		let radius = x.abs() + y.abs();
		let low = (forward - radius).clamp(-1.0, 0.0);
		let high = (forward + radius).clamp(0.0, 1.0);
		scale = scale.max((high - low) * 0.5);
		*interval = [low, high];
	}
	// Shift only once the visible interval leaves a centered level. This avoids a jump at the
	// reference lens and keeps the grid still on axes with room to spare.
	let center = intervals.map(|[low, high]| (high - scale).max(0.0) + (low + scale).min(0.0));
	(scale, center)
}

/// Places the clipmap on the world page grid. Narrow lenses move each level toward its visible
/// receivers. Depth still follows the eye along the light, independent of the lens.
pub(crate) fn place_virtual_shadow_levels(
	light_direction: UnitVector,
	view: View,
	settings: VirtualShadowSettings,
	previous: Option<&VirtualShadowLevels>,
) -> VirtualShadowLevels {
	let (first_level_size, camera_position) = (settings.first_level_size(), view.eye());
	// The light's orientation at the world origin, as the cascades take it. Light-space coordinates relative to the
	// origin are fixed in the world, so page grids in them stay still as the camera moves.
	let light_rotation: Matrix =
		View::new_orthographic(-1.0, 1.0, -1.0, 1.0, 0.0, 1.0, Point::origin(), light_direction).view();
	let camera = light_rotation * Vec4f::from((camera_position, 1.0));
	let (scale, offset) = receiver_fit(view, light_rotation);
	let receiver_bias = settings.level_bias() * scale;
	let front = camera.z - VIRTUAL_SHADOW_DEPTH_REACH;
	let depth = 2.0 * VIRTUAL_SHADOW_DEPTH_REACH;
	let to_world = inverse(light_rotation);

	let mut origin_pages = [[0; 2]; VIRTUAL_SHADOW_LEVELS];
	let views = std::array::from_fn(|level| {
		let size = virtual_shadow_level_size(first_level_size, level);
		let page = size / VIRTUAL_SHADOW_PAGES as f32;
		// Keep the eye inside even when a user requests finer levels than can fit the frustum.
		let reach = 0.4375 * size / receiver_bias.max(scale);
		let center_column = ((camera.x + reach * offset[0]) / page).round() as i32;
		let center_row = (-(camera.y + reach * offset[1]) / page).round() as i32;
		let half_pages = VIRTUAL_SHADOW_PAGES as i32 / 2;
		origin_pages[level] = [center_column - half_pages, center_row - half_pages];
		let center = to_world * Vec4f::new(center_column as f32 * page, -(center_row as f32) * page, front, 1.0);
		let half = size / 2.0;
		View::new_orthographic(
			-half,
			half,
			-half,
			half,
			0.0,
			depth,
			Point::from_maths(Vec3f::new(center.x, center.y, center.z)),
			light_direction,
		)
	});
	let light_rows = [
		[light_rotation[0], light_rotation[1], light_rotation[2], 0.0],
		[light_rotation[4], light_rotation[5], light_rotation[6], 0.0],
		[light_rotation[8], light_rotation[9], light_rotation[10], 0.0],
	];
	let turned = previous.is_none_or(|previous| previous.light_direction != light_direction);
	VirtualShadowLevels {
		receiver_bias,
		views,
		light_rows,
		origin_pages,
		previous_origin_pages: match previous {
			Some(previous) if !turned => previous.origin_pages,
			_ => origin_pages,
		},
		front,
		free_all: turned,
		light_direction,
	}
}

/// Returns the smallest range that covers both `a` and `b`, where an empty range covers nothing. The manager merges the
/// instance records each update rewrites with it, until a consumer such as the virtual shadow map's invalidation reads
/// them.
pub(crate) fn range_union(a: std::ops::Range<usize>, b: std::ops::Range<usize>) -> std::ops::Range<usize> {
	match (a.is_empty(), b.is_empty()) {
		(true, true) => 0..0,
		(false, true) => a,
		(true, false) => b,
		(false, false) => a.start.min(b.start)..a.end.max(b.end),
	}
}

/// The `ShaderVirtualShadowFrame` struct is the frame data every page pass and the samplers read: where each level's
/// pages lie, what the pool holds, and the receiver level rule's constants. It matches `VirtualShadowFrame` in
/// `layouts/virtual_shadows.besl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct ShaderVirtualShadowFrame {
	/// Each level's first page column and row this frame, then last frame's, each plus [`VIRTUAL_SHADOW_ORIGIN_BIAS`].
	pub(crate) origin_pages: [[u32; 4]; VIRTUAL_SHADOW_LEVELS],
	/// The camera's world position in xyz, and how far from it receivers are shadowed in w.
	pub(crate) camera: [f32; 4],
	/// The first level's size, the level bias, the light-space depth of the near plane, and the depth range, in meters.
	pub(crate) constants: [f32; 4],
	/// Shared light-rotation rows (x, y, z) so shaders project world points once instead of per level.
	pub(crate) light_row_x: [f32; 4],
	pub(crate) light_row_y: [f32; 4],
	pub(crate) light_row_z: [f32; 4],
	/// Nonzero to free every page this frame.
	pub(crate) free_all: u32,
	/// The pool's pages per row, and how many pages it holds.
	pub(crate) pool_pages_per_row: u32,
	pub(crate) pool_pages: u32,
	/// The instance records that may have changed since the pages last saw them, from the first up to the end, and how
	/// many records the scene holds.
	pub(crate) changed_first: u32,
	pub(crate) changed_end: u32,
	pub(crate) instance_count: u32,
	/// Maximum new static pages allocated per frame (0 = unlimited), with coverage first.
	pub(crate) max_allocations: u32,
	/// Minimum projected caster diameter shared by page invalidation and both draw culls.
	pub(crate) minimum_caster_texels: f32,
}

impl ShaderVirtualShadowFrame {
	/// Returns the frame data of `levels` for a pool sized by `settings`, a camera at `camera_position`, receivers out
	/// to `distance` meters, the instance records in `changed` that may have changed since the pages last saw them, and
	/// `instance_count` records in the scene.
	pub(crate) fn new(
		levels: &VirtualShadowLevels,
		settings: VirtualShadowSettings,
		camera_position: Point,
		distance: f32,
		changed: std::ops::Range<u32>,
		instance_count: u32,
	) -> Self {
		let camera = camera_position.into_maths();
		Self {
			origin_pages: std::array::from_fn(|level| {
				let [x, y] = levels.origin_pages[level];
				let [previous_x, previous_y] = levels.previous_origin_pages[level];
				[x, y, previous_x, previous_y].map(|page| (page + VIRTUAL_SHADOW_ORIGIN_BIAS) as u32)
			}),
			camera: [camera.x, camera.y, camera.z, distance],
			constants: [
				settings.first_level_size,
				levels.receiver_bias,
				levels.front,
				2.0 * VIRTUAL_SHADOW_DEPTH_REACH,
			],
			light_row_x: levels.light_rows[0],
			light_row_y: levels.light_rows[1],
			light_row_z: levels.light_rows[2],
			free_all: u32::from(levels.free_all),
			pool_pages_per_row: settings.pool_pages_per_row(),
			pool_pages: settings.pool_pages,
			changed_first: changed.start,
			changed_end: changed.end,
			instance_count,
			max_allocations: VIRTUAL_SHADOW_MAX_ALLOCATIONS_PER_FRAME,
			minimum_caster_texels: VIRTUAL_SHADOW_MIN_CASTER_TEXELS,
		}
	}
}

#[cfg(test)]
mod tests {
	use math::Vector;

	use super::*;

	fn wide_levels(light: UnitVector, eye: Point, size: f32, previous: Option<&VirtualShadowLevels>) -> VirtualShadowLevels {
		let view = View::new_perspective(math::Degrees::new(90.0), 1.0, 0.1, 500.0, eye, UnitVector::z_axis());
		place_virtual_shadow_levels(light, view, VirtualShadowSettings::new(size, 1.0, 4096).unwrap(), previous)
	}

	fn sun() -> UnitVector {
		Vector::new(0.3, -1.0, 0.2).normalized().expect("nonzero light direction")
	}

	/// Projects a world point into `view`'s normalized device coordinates.
	fn ndc(view: &View, point: [f32; 3]) -> [f32; 3] {
		let clip = view.view_projection() * Vec4f::new(point[0], point[1], point[2], 1.0);
		[clip.x / clip.w, clip.y / clip.w, clip.z / clip.w]
	}

	#[test]
	fn zoom_fits_the_receiver_frustum_and_both_fallback_levels() {
		let settings = VirtualShadowSettings::default();
		let eye = Point::new(7.0, 3.0, -11.0);
		for light in [sun(), UnitVector::z_axis(), UnitVector::x_axis()] {
			for aspect in [0.6, 1.0, 2.0] {
				let lens = View::new_perspective(math::Degrees::new(15.0), aspect, 0.1, 500.0, eye, UnitVector::z_axis());
				let wide = wide_levels(light, eye, 4.0, None);
				let zoom = place_virtual_shadow_levels(light, lens, settings, Some(&wide));
				assert!(!zoom.free_all);
				assert!(zoom.receiver_bias <= 0.51);
				assert_eq!(zoom.front, wide.front);
				for level in 0..8 {
					let reach = 0.4375 * virtual_shadow_level_size(4.0, level) / zoom.receiver_bias;
					for x in [-1.0, 0.0, 1.0] {
						for y in [-1.0, 0.0, 1.0] {
							let p = lens.ray([x, y]).point_at(reach);
							for view in &zoom.views[level..=level + 2] {
								let [u, v, _] = ndc(view, [p.x(), p.y(), p.z()]);
								assert!(u.abs().max(v.abs()) < 0.99, "level {level}, {u}, {v}");
							}
						}
					}
				}
			}
		}
	}

	#[test]
	fn every_level_centers_the_camera_within_half_a_page_and_doubles_the_one_before() {
		let camera = Point::new(13.7, 2.0, -41.3);
		let levels = wide_levels(sun(), camera, 4.0, None);
		let page_ndc = 2.0 / VIRTUAL_SHADOW_PAGES as f32;
		for (level, view) in levels.views.iter().enumerate() {
			let [x, y, z] = ndc(view, [13.7, 2.0, -41.3]);
			assert!(
				x.abs() <= page_ndc * 0.5 + 0.0001 && y.abs() <= page_ndc * 0.5 + 0.0001,
				"level {level}: {x} {y}"
			);
			// The camera lies halfway through the depth range, which is reversed: the light's side is one.
			assert!((z - 0.5).abs() < 0.001, "level {level}: depth {z}");
			// The first row of an orthographic view-projection maps one meter across to its share of two units.
			let matrix = view.view_projection();
			let width = 2.0 / (matrix[0] * matrix[0] + matrix[1] * matrix[1] + matrix[2] * matrix[2]).sqrt();
			assert!(
				(width - virtual_shadow_level_size(4.0, level)).abs() < width * 0.0001,
				"level {level}: {width}"
			);
		}
	}

	#[test]
	fn page_corners_stay_on_a_world_fixed_grid_as_the_camera_moves() {
		let first = wide_levels(sun(), Point::new(0.0, 0.0, 0.0), 4.0, None);
		let moved = wide_levels(sun(), Point::new(3.1, 0.4, -2.2), 4.0, Some(&first));
		for level in 0..VIRTUAL_SHADOW_LEVELS {
			// The world origin falls on the same texel position relative to each level's first page.
			let texel = |levels: &VirtualShadowLevels| {
				let [x, y, _] = ndc(&levels.views[level], [0.0, 0.0, 0.0]);
				let texels = VIRTUAL_SHADOW_RESOLUTION as f32;
				let page = VIRTUAL_SHADOW_PAGE_TEXELS as f32;
				let [origin_x, origin_y] = levels.origin_pages[level];
				[
					(x * 0.5 + 0.5) * texels + origin_x as f32 * page,
					(0.5 - y * 0.5) * texels + origin_y as f32 * page,
				]
			};
			// Within f32 rounding of the view matrices: a twentieth of a texel, a millimeter's twentieth at level zero.
			let [before, after] = [texel(&first), texel(&moved)];
			assert!(
				(before[0] - after[0]).abs() < 0.05 && (before[1] - after[1]).abs() < 0.05,
				"level {level}: {before:?} {after:?}"
			);
			assert_eq!(moved.previous_origin_pages[level], first.origin_pages[level]);
		}
		assert!(!moved.free_all);
	}

	#[test]
	fn moving_along_the_light_moves_only_the_depth_range() {
		let light = sun();
		let first = wide_levels(light, Point::new(1.0, 2.0, 3.0), 4.0, None);
		let step = light.into_maths() * 7.0;
		let moved = wide_levels(light, Point::new(1.0 + step.x, 2.0 + step.y, 3.0 + step.z), 4.0, Some(&first));
		assert_eq!(moved.origin_pages, first.origin_pages);
		assert!(
			(moved.front - first.front - 7.0).abs() < 0.001,
			"{} {}",
			first.front,
			moved.front
		);
	}

	#[test]
	fn the_first_placement_and_a_turned_light_free_every_page() {
		let first = wide_levels(sun(), Point::origin(), 4.0, None);
		assert!(first.free_all);
		let still = wide_levels(sun(), Point::origin(), 4.0, Some(&first));
		assert!(!still.free_all);
		let turned_direction = Vector::new(0.31, -1.0, 0.2).normalized().expect("nonzero light direction");
		let turned = wide_levels(turned_direction, Point::origin(), 4.0, Some(&still));
		assert!(turned.free_all);
		assert_eq!(turned.previous_origin_pages, turned.origin_pages);
	}

	#[test]
	fn settings_reject_values_they_cannot_use() {
		assert!(VirtualShadowSettings::new(0.0, 1.0, 4096).is_err());
		assert!(VirtualShadowSettings::new(4.0, f32::NAN, 4096).is_err());
		assert!(VirtualShadowSettings::new(4.0, 1.0, 0).is_err());
		assert!(VirtualShadowSettings::new(4.0, 1.0, MAX_VIRTUAL_SHADOW_POOL_PAGES + 1).is_err());
		let settings = VirtualShadowSettings::new(4.0, 1.0, 4096).expect("valid settings");
		assert_eq!(settings.pool_pages_per_row(), 64);
		assert_eq!(
			VirtualShadowSettings::new(4.0, 1.0, 4097)
				.expect("valid settings")
				.pool_pages_per_row(),
			65
		);
	}

	#[test]
	fn caster_view_covers_shadowed_receivers_and_excludes_distant_offscreen_points() {
		let light = sun();
		let settings = VirtualShadowSettings::default();
		let camera_view = View::new_perspective(
			math::Degrees::new(90.0),
			1.0,
			0.1,
			500.0,
			Point::origin(),
			UnitVector::z_axis(),
		);
		let levels = wide_levels(light, Point::origin(), settings.first_level_size(), None);
		let caster_view = levels
			.caster_view(camera_view, settings, 100.0)
			.expect("valid virtual shadow caster view");

		// A receiver inside the camera frustum within 100 m and a caster 50 m upstream toward the sun both lie inside.
		let receiver = [0.0, 0.0, 40.0];
		let upstream = [
			receiver[0] - light.x() * 50.0,
			receiver[1] - light.y() * 50.0,
			receiver[2] - light.z() * 50.0,
		];
		for point in [receiver, upstream] {
			let [x, y, z] = ndc(&caster_view, point);
			assert!(
				(-1.0..=1.0).contains(&x) && (-1.0..=1.0).contains(&y) && (0.0..=1.0).contains(&z),
				"{point:?} landed outside caster view: [{x}, {y}, {z}]"
			);
		}
		// A point 500 m behind the camera is well outside the shadow caster region.
		let [x, y, _] = ndc(&caster_view, [0.0, 0.0, -500.0]);
		assert!(!((-1.0..=1.0).contains(&x) && (-1.0..=1.0).contains(&y)));
	}

	#[test]
	fn shared_light_rows_match_every_level_view_projection() {
		let levels = wide_levels(sun(), Point::new(125.126, 5.225, -5.564), 4.0, None);
		let point = [142.77, 8.05, 25.11];
		let lx = levels.light_rows[0][0] * point[0] + levels.light_rows[0][1] * point[1] + levels.light_rows[0][2] * point[2];
		let ly = levels.light_rows[1][0] * point[0] + levels.light_rows[1][1] * point[1] + levels.light_rows[1][2] * point[2];
		let lz = levels.light_rows[2][0] * point[0] + levels.light_rows[2][1] * point[1] + levels.light_rows[2][2] * point[2];
		let expected_depth = 1.0 - (lz - levels.front) / (2.0 * VIRTUAL_SHADOW_DEPTH_REACH);
		for level in 0..VIRTUAL_SHADOW_LEVELS {
			let [x, y, z] = ndc(&levels.views[level], point);
			let ref_tx = (x * 0.5 + 0.5) * VIRTUAL_SHADOW_RESOLUTION as f32;
			let ref_ty = (0.5 - y * 0.5) * VIRTUAL_SHADOW_RESOLUTION as f32;
			let tpm = VIRTUAL_SHADOW_RESOLUTION as f32 / virtual_shadow_level_size(4.0, level);
			let [ox, oy] = levels.origin_pages[level];
			let fast_tx = lx * tpm - ox as f32 * VIRTUAL_SHADOW_PAGE_TEXELS as f32;
			let fast_ty = -ly * tpm - oy as f32 * VIRTUAL_SHADOW_PAGE_TEXELS as f32;
			assert!((ref_tx - fast_tx).abs() < 0.01, "level {level}: tx {ref_tx} vs {fast_tx}");
			assert!((ref_ty - fast_ty).abs() < 0.01, "level {level}: ty {ref_ty} vs {fast_ty}");
			assert!((z - expected_depth).abs() < 0.0001, "level {level}: z {z} vs {expected_depth}");
		}
	}
}
