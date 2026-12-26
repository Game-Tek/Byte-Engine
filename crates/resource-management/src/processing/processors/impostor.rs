//! Octahedral impostors: the settings a model asks for, the mapping between view directions and atlas frames, and the
//! proxy box an impostor primitive draws with.
//!
//! The [impostors reference](/docs/reference/rendering/impostors) specifies every formula here. The bake and the runtime frame
//! blend both follow these functions, so a frame is drawn from the direction it was baked from.

use math::{Point, Vector};

use super::mesh::MeshPrimitiveSource;
use crate::resources::ModelSpace;

/// The material an impostor's variant specializes when its settings name none.
pub const DEFAULT_IMPOSTOR_MATERIAL: &str = "byte_engine/rendering/impostor.bema";

/// The fragment of a model's ID that names its impostor variant, and the prefix of its atlas layers' fragments.
pub const IMPOSTOR_FRAGMENT: &str = "impostor";

/// The `ImpostorProjection` enum chooses which directions an impostor's frames are baked from.
///
/// Use `HemiOctahedral` for objects that stand on the ground, which are never seen from below, and `Octahedral` for
/// objects seen from every side.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Deserialize, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ImpostorProjection {
	HemiOctahedral,
	Octahedral,
}

impl ImpostorProjection {
	/// Returns the static value an impostor material's `projection` variable takes for this projection.
	pub fn material_value(self) -> f32 {
		match self {
			ImpostorProjection::HemiOctahedral => 0.0,
			ImpostorProjection::Octahedral => 1.0,
		}
	}

	/// Returns the projection a `projection` variable of value `value` names, the inverse of [`Self::material_value`].
	pub fn from_material_value(value: f32) -> Self {
		if value < 0.5 {
			ImpostorProjection::HemiOctahedral
		} else {
			ImpostorProjection::Octahedral
		}
	}
}

/// The `ImpostorSettings` struct carries a model's `impostor` block from its BEAD file to the impostor bake.
///
/// Asset handlers read it with the mesh settings and pass it on when they store the mesh.
#[derive(Clone, Debug, PartialEq, serde::Deserialize, serde::Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct ImpostorSettings {
	pub projection: ImpostorProjection,
	/// Frames per atlas axis, a power of two from 2 to 64.
	pub frames: u32,
	/// The atlas side in texels, a power of two that gives each frame at least [`MIN_FRAME_RESOLUTION`] texels.
	pub resolution: u32,
	/// Blended coverage below this is left out.
	pub alpha_cutoff: f32,
	/// The projected diameter, as a fraction of the view's shorter side, below which the impostor takes over.
	pub switch_size: f32,
	/// The asset ID of the `Impostor` domain material the impostor's variant specializes.
	pub material: String,
}

/// The fewest texels one frame of an atlas spans per side.
pub const MIN_FRAME_RESOLUTION: u32 = 16;
/// The largest impostor atlas resolution accepted per side.
pub const MAX_IMPOSTOR_RESOLUTION: u32 = 8_192;

impl Default for ImpostorSettings {
	/// Starting values from the defaults of Unreal's Impostor Baker.
	fn default() -> Self {
		Self {
			projection: ImpostorProjection::HemiOctahedral,
			frames: 16,
			resolution: 2048,
			alpha_cutoff: 0.5,
			switch_size: 0.1,
			material: DEFAULT_IMPOSTOR_MATERIAL.to_string(),
		}
	}
}

impl ImpostorSettings {
	/// Returns the side of one frame in texels.
	pub fn frame_resolution(&self) -> u32 {
		self.resolution / self.frames
	}

	/// Returns why these settings can't bake, or `None` when they can.
	pub fn invalid_reason(&self) -> Option<&'static str> {
		if !self.frames.is_power_of_two() || !(2..=64).contains(&self.frames) {
			return Some("`impostor.frames` must be a power of two from 2 to 64");
		}
		if !self.resolution.is_power_of_two()
			|| self.resolution > MAX_IMPOSTOR_RESOLUTION
			|| self.frame_resolution() < MIN_FRAME_RESOLUTION
		{
			return Some(
				"`impostor.resolution` must be a power of two up to 8192 that gives each frame at least 16 texels",
			);
		}
		if !(0.0..=1.0).contains(&self.alpha_cutoff) {
			return Some("`impostor.alpha_cutoff` must be from 0 to 1");
		}
		if !(self.switch_size > 0.0 && self.switch_size <= 1.0) {
			return Some("`impostor.switch_size` must be above 0 and at most 1");
		}
		None
	}
}

/// The `ImpostorLayer` enum names the images of an impostor atlas, so the bake, the variant, and the shaders agree on
/// which holds what.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ImpostorLayer {
	/// RGB albedo, A coverage. sRGB.
	Albedo,
	/// RGB mesh-space normal as `n * 0.5 + 0.5`, A depth. Linear.
	NormalDepth,
	/// R roughness, G metalness, B occlusion. Linear.
	Surface,
}

impl ImpostorLayer {
	pub const ALL: [ImpostorLayer; 3] = [ImpostorLayer::Albedo, ImpostorLayer::NormalDepth, ImpostorLayer::Surface];

	/// Returns the layer's name: the last part of its fragment, and the name of the material variable that binds it.
	pub fn name(self) -> &'static str {
		match self {
			ImpostorLayer::Albedo => "albedo",
			ImpostorLayer::NormalDepth => "normal_depth",
			ImpostorLayer::Surface => "surface",
		}
	}

	/// Returns the layer a fragment's last part names.
	pub fn from_name(name: &str) -> Option<Self> {
		Self::ALL.into_iter().find(|layer| layer.name() == name)
	}
}

/// Returns the ID of the impostor variant of the model `base`, the model's ID without a fragment.
pub fn impostor_variant_id(base: &str) -> String {
	format!("{base}#{IMPOSTOR_FRAGMENT}")
}

/// Returns the ID of the atlas layer `layer` of the model `base`, the model's ID without a fragment.
pub fn impostor_layer_id(base: &str, layer: ImpostorLayer) -> String {
	format!("{base}#{IMPOSTOR_FRAGMENT}/{}", layer.name())
}

/// The `ImpostorAtlas` struct holds the baked layers of one impostor, before they are encoded and stored.
///
/// Each layer is `resolution × resolution` RGBA texels of 8 bits, rows from the top, in [`ImpostorLayer::ALL`] order.
/// The albedo's color channels are sRGB-encoded; every other channel is linear.
pub struct ImpostorAtlas {
	pub resolution: u32,
	pub layers: [Vec<u8>; 3],
}

/// Returns `-1` for negative values and `1` otherwise, zero included, as the octahedral mapping specifies.
fn sign(value: f32) -> f32 {
	if value < 0.0 { -1.0 } else { 1.0 }
}

/// Maps octahedral coordinates in `[0, 1]²` to a unit direction in mesh space, with +Y up, as the
/// [impostors reference](/docs/reference/rendering/impostors) specifies. Hemi-octahedral coordinates cover only the upper hemisphere.
pub fn decode(projection: ImpostorProjection, coordinates: [f32; 2]) -> [f32; 3] {
	if !coordinates[0].is_finite() || !coordinates[1].is_finite() {
		return [0.0, 1.0, 0.0];
	}
	let e = [coordinates[0] * 2.0 - 1.0, coordinates[1] * 2.0 - 1.0];
	if !e[0].is_finite() || !e[1].is_finite() {
		return [0.0, 1.0, 0.0];
	}
	let direction = match projection {
		ImpostorProjection::Octahedral => {
			let y = 1.0 - e[0].abs() - e[1].abs();
			if y < 0.0 {
				[(1.0 - e[1].abs()) * sign(e[0]), y, (1.0 - e[0].abs()) * sign(e[1])]
			} else {
				[e[0], y, e[1]]
			}
		}
		ImpostorProjection::HemiOctahedral => {
			let x = (e[0] + e[1]) * 0.5;
			let z = (e[0] - e[1]) * 0.5;
			[x, 1.0 - x.abs() - z.abs(), z]
		}
	};
	let [x, y, z] = direction;
	if !x.is_finite() || !y.is_finite() || !z.is_finite() {
		return [0.0, 1.0, 0.0];
	}
	Vector::<ModelSpace>::new(x, y, z)
		.normalized()
		.map_or([0.0, 1.0, 0.0], |normalized| normalized.into_vector().to_array())
}

/// Returns the direction from the bake sphere's center toward the camera of frame `frame`, its column and row.
///
/// Frames sit on grid vertices, so the grid's edges map exactly to the pole and the horizon.
pub fn frame_direction(projection: ImpostorProjection, frames: u32, frame: [u32; 2]) -> [f32; 3] {
	if frames < 2 {
		return [0.0, 1.0, 0.0];
	}
	let last = (frames - 1) as f32;
	decode(
		projection,
		[frame[0].min(frames - 1) as f32 / last, frame[1].min(frames - 1) as f32 / last],
	)
}

/// Returns the constant error of an impostor's detail level, in mesh units, for a bake sphere of radius `radius`.
///
/// The renderer allows an error of 0.1% of the view's shorter side, so this error is within it once the sphere's
/// projected diameter shrinks to `switch_size` of that side.
pub fn takeover_error(radius: f32, switch_size: f32) -> f32 {
	0.002 * radius / switch_size
}

/// The `ProxyBox` struct is the geometry of an impostor primitive: the cube around its bake sphere, which every view
/// ray that hits the sphere enters through a front face. Its surface comes from the atlas, so it has positions alone.
///
/// Push it with [`MeshProcessorSession::push_impostor`](super::MeshProcessorSession::push_impostor).
pub struct ProxyBox {
	pub(crate) material_slot: usize,
	/// The cube's corners. Bit `axis` of a corner's index is set when it lies on the positive side of `axis`.
	positions: [[f32; 3]; 8],
}

/// The triangles of the cube's faces, as [`MeshPrimitiveSource::indices`] winds them: the cross product of their edges
/// points into the box.
const BOX_INDICES: [u32; 36] = box_indices();

/// Builds [`BOX_INDICES`], two triangles for each side of each axis.
const fn box_indices() -> [u32; 36] {
	let mut indices = [0; 36];
	let mut face = 0;
	while face < 6 {
		let axis = face / 2;
		// `u` and `v` follow `axis` in cyclic order, so u × v points along the axis.
		let (u, v) = (1 << ((axis + 1) % 3), 1 << ((axis + 2) % 3));
		let triangles = if face % 2 == 0 {
			let side = 1 << axis;
			[side, side + u + v, side + u, side, side + v, side + u + v]
		} else {
			[0, u, u + v, 0, u + v, v]
		};
		let mut corner = 0;
		while corner < 6 {
			indices[face * 6 + corner] = triangles[corner];
			corner += 1;
		}
		face += 1;
	}
	indices
}

impl ProxyBox {
	/// Creates the cube around the sphere `sphere`, xyz center and w radius, drawn with material slot `material_slot`.
	pub fn new(sphere: [f32; 4], material_slot: usize) -> Self {
		let [center @ .., radius] = sphere;
		Self {
			material_slot,
			positions: std::array::from_fn(|corner| {
				std::array::from_fn(|axis| center[axis] + if corner >> axis & 1 == 1 { radius } else { -radius })
			}),
		}
	}
}

impl MeshPrimitiveSource for ProxyBox {
	type Error = std::convert::Infallible;

	fn material_slot(&self) -> usize {
		self.material_slot
	}

	fn level_count(&self) -> Option<u8> {
		Some(1)
	}

	fn indices(&self) -> Result<impl ExactSizeIterator<Item = Result<u32, Self::Error>> + '_, Self::Error> {
		Ok(BOX_INDICES.iter().map(|&index| Ok(index)))
	}

	fn positions(&self) -> Result<impl ExactSizeIterator<Item = Result<Point<ModelSpace>, Self::Error>> + '_, Self::Error> {
		Ok(self.positions.iter().map(|&[x, y, z]| Ok(Point::new(x, y, z))))
	}
}

#[cfg(test)]
mod tests {
	use super::*;

	fn assert_close(a: [f32; 3], b: [f32; 3]) {
		let distance = (0..3).map(|axis| (a[axis] - b[axis]).powi(2)).sum::<f32>().sqrt();
		assert!(distance < 1e-4, "{a:?} != {b:?}");
	}

	fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
		(0..3).map(|axis| a[axis] * b[axis]).sum()
	}

	#[test]
	fn the_hemi_octahedral_grid_center_is_the_pole_and_its_corners_the_horizon() {
		assert_close(frame_direction(ImpostorProjection::HemiOctahedral, 17, [8, 8]), [0.0, 1.0, 0.0]);
		assert!(frame_direction(ImpostorProjection::HemiOctahedral, 16, [0, 0])[1].abs() < 1e-5);
	}

	#[test]
	fn the_takeover_error_is_the_allowed_error_at_the_switch_size() {
		// At 1 m from a sphere of radius 0.2 with a 90° field of view, the view's shorter side spans 2 m and the sphere's
		// diameter 0.4 m, a fifth of it; the allowed error there is 0.1% of 2 m.
		let error = takeover_error(0.2, 0.2);
		assert!((error - 0.002).abs() < 1e-7);
	}

	#[test]
	fn settings_outside_their_ranges_are_invalid() {
		assert!(ImpostorSettings::default().invalid_reason().is_none());
		for settings in [
			ImpostorSettings { frames: 12, ..Default::default() },
			ImpostorSettings { frames: 128, ..Default::default() },
			ImpostorSettings { resolution: 3000, ..Default::default() },
			ImpostorSettings { resolution: 128, ..Default::default() },
			ImpostorSettings { alpha_cutoff: 1.5, ..Default::default() },
			ImpostorSettings { switch_size: 0.0, ..Default::default() },
		] {
			assert!(settings.invalid_reason().is_some(), "{settings:?}");
		}
	}

	#[test]
	fn the_proxy_box_faces_outward_and_circumscribes_the_sphere() {
		let sphere = [1.0, 2.0, 3.0, 0.5];
		let proxy = ProxyBox::new(sphere, 0);
		let positions: Vec<[f32; 3]> = proxy.positions().unwrap().map(|p| p.unwrap().to_array()).collect();
		let indices: Vec<u32> = proxy.indices().unwrap().map(Result::unwrap).collect();
		for position in &positions {
			for axis in 0..3 {
				assert!(((position[axis] - sphere[axis]).abs() - 0.5).abs() < 1e-6);
			}
		}
		for triangle in indices.chunks(3) {
			let [a, b, c] = [0, 1, 2].map(|corner| positions[triangle[corner] as usize]);
			let edge_b = std::array::from_fn(|axis| b[axis] - a[axis]);
			let edge_c = std::array::from_fn(|axis| c[axis] - a[axis]);
			let center = std::array::from_fn(|axis| sphere[axis] - a[axis]);
			// The winding's cross product points into the surface, toward the center.
			let [edge_b, edge_c] = [edge_b, edge_c].map(|[x, y, z]: [f32; 3]| Vector::<ModelSpace>::new(x, y, z));
			assert!(dot(edge_b.cross(edge_c).to_array(), center) > 0.0);
		}
	}

	#[test]
	fn oversized_resolution_and_degenerate_impostor_inputs_are_guarded() {
		assert!(
			ImpostorSettings {
				resolution: MAX_IMPOSTOR_RESOLUTION * 2,
				..Default::default()
			}
			.invalid_reason()
			.is_some()
		);
		assert!(
			ImpostorSettings {
				resolution: MAX_IMPOSTOR_RESOLUTION,
				..Default::default()
			}
			.invalid_reason()
			.is_none()
		);

		for frames in [0, 1] {
			let dir = frame_direction(ImpostorProjection::HemiOctahedral, frames, [0, 0]);
			assert!(dir.iter().all(|c| c.is_finite()));
		}
		for coords in [
			[f32::NAN, 0.5],
			[0.5, f32::INFINITY],
			[f32::NEG_INFINITY, f32::INFINITY],
			[f32::MAX, f32::MAX],
		] {
			for projection in [ImpostorProjection::Octahedral, ImpostorProjection::HemiOctahedral] {
				let dir = decode(projection, coords);
				assert!(dir.iter().all(|c| c.is_finite()), "{projection:?} {coords:?} -> {dir:?}");
			}
		}
	}
}
