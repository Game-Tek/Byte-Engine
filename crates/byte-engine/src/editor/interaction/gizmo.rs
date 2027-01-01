//! Transform gizmo (`Move`, `Rotate`, `Scale`) drawn via `editor/gizmo.besl` with matching CPU hit-testing and drag math.
//! Shares [`State`] with the editor per [`Tool`]: the editor sets target/highlights and the pass reports the view it drew through.

use std::f32::consts::{FRAC_1_SQRT_2, TAU};

use maths_rs::{Quatf, Vec2f, Vec3f, Vec4f};
use serde::{Deserialize, Serialize};

use crate::core::handle::Handle;
use crate::ghi;
use crate::ghi::context::ContextCreate as _;
use crate::ghi::submission::frame::Frame as _;
use crate::math::{self, Orientation, Point, Scale};
use crate::rendering::render_pass::pixel_steps::PixelStep;
use crate::rendering::render_pass::simple_tile::Resource;
use crate::rendering::render_pass::{RenderFeature, RenderFeatureId, RenderPassBuilder};
use crate::rendering::{Sink, View};
use crate::simulation::space::Transform;
use crate::utils::Extent;

/// The gizmo's render pipeline, under the game's assets.
pub(crate) const PIPELINE: &str = "byte_engine/editor/gizmo.pipeline";

/// How long an arrow looks on screen, in pixels, when it lies across the view, wherever the gizmo is.
const ARROW_PIXELS: f32 = 110.0;
/// How close to a part, in pixels, the pointer grabs it. Wider than the part, so thin shafts are easy to grab.
const GRAB_PIXELS: f32 = 5.0;
/// Minimum visibility to allow grabbing; fainter edge-on parts still draw but are too imprecise to drag.
const GRAB_VISIBILITY: f32 = 0.5;
/// Minimum drawn arrow length in pixels so foreshortened arrows still have a grabbable head.
const MIN_ARROW_PIXELS: f32 = 50.0;
/// Projected-length fade range (pixels) where an arrow pointing straight down the view fades out.
const ARROW_FADE_START: f32 = 4.0;
const ARROW_FADE_LENGTH: f32 = 8.0;
/// Minimum projected arrow length (pixels) for drag scaling so foreshortened drags don't fling the entity.
const MIN_DRAG_PIXELS: f32 = 30.0;
/// Minimum pixels per radian on a ring drag so edge-on grabs don't spin wildly.
const MIN_TURN_PIXELS: f32 = 60.0;
/// Minimum distance from center (pixels) for scale drags so near-center grabs don't jump.
const MIN_STRETCH_PIXELS: f32 = 10.0;
/// The smallest factor a scale drag scales by, so the selection never collapses to nothing or turns inside out.
const MIN_STRETCH: f32 = 0.01;
/// The steps a snapped drag moves, turns, and scales by: Blender's increments, a metre, five degrees, and a tenth.
const MOVE_STEP: f32 = 1.0;
const TURN_STEP: f32 = 5.0;
const SCALE_STEP: f32 = 0.1;
/// How much finer the steps of a [`Snap::Fine`] drag are.
const FINE: f32 = 0.1;

/// How far the pointer drags the toolbar's step to double it, in layout units.
const STEP_DOUBLING: f32 = 60.0;

/// The `SnapGrid` enum names where the steps of a snapped Move drag are counted from.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub(crate) enum SnapGrid {
	/// From where the drag starts, so an entity off the world's grid stays off it.
	#[default]
	Relative,
	/// From the world's origin, so the entity lands on multiples of the step.
	World,
}

impl SnapGrid {
	/// Returns the other grid, which the toolbar's button and the palette switch to.
	pub(crate) fn toggled(self) -> Self {
		match self {
			Self::Relative => Self::World,
			Self::World => Self::Relative,
		}
	}
}

/// Persistent gizmo snapping configuration edited from the toolbar or command palette, and saved in
/// [`PersistentState`](crate::editor::persistence::PersistentState).
///
/// A step out of its tool's range, which only a saved file can hold, counts as the nearest one in it.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub(crate) struct SnapConfig {
	/// When `true`, drags snap by default and holding `Cmd` temporarily frees them; when `false`, `Cmd` enables snap.
	pub(crate) enabled: bool,
	/// The grid Move drags snap to.
	pub(crate) grid: SnapGrid,
	/// The Move step, in meters.
	move_step: f32,
	/// The Rotate step, in degrees.
	turn_step: f32,
	/// The Scale step, as a factor.
	scale_step: f32,
}

impl Default for SnapConfig {
	fn default() -> Self {
		Self {
			enabled: false,
			grid: SnapGrid::default(),
			move_step: MOVE_STEP,
			turn_step: TURN_STEP,
			scale_step: SCALE_STEP,
		}
	}
}

/// The `StepRule` struct says which steps a tool's drags can snap to, and how the toolbar shows and changes them.
struct StepRule {
	/// The smallest and the largest step.
	range: [f32; 2],
	/// What a step dragged in the toolbar is a multiple of, so a drag lands on round steps. A typed one needn't be.
	round: f32,
	/// What follows the step in the toolbar.
	unit: &'static str,
}

impl StepRule {
	fn of(tool: Tool) -> Self {
		let (range, round, unit) = match tool {
			Tool::Move => ([0.01, 1000.0], 0.05, " m"),
			Tool::Rotate => ([0.1, 180.0], 1.0, "°"),
			Tool::Scale => ([0.01, 10.0], 0.05, "×"),
		};
		Self { range, round, unit }
	}

	fn clamp(&self, step: f32) -> f32 {
		step.clamp(self.range[0], self.range[1])
	}
}

impl SnapConfig {
	/// Returns `tool`'s step: meters for Move, degrees for Rotate, and a factor for Scale.
	pub(crate) fn step(self, tool: Tool) -> f32 {
		let step = match tool {
			Tool::Move => self.move_step,
			Tool::Rotate => self.turn_step,
			Tool::Scale => self.scale_step,
		};
		StepRule::of(tool).clamp(step)
	}

	/// Makes `tool` snap to `step`, or to the nearest one it can.
	pub(crate) fn set_step(&mut self, tool: Tool, step: f32) {
		let step = StepRule::of(tool).clamp(step);
		match tool {
			Tool::Move => self.move_step = step,
			Tool::Rotate => self.turn_step = step,
			Tool::Scale => self.scale_step = step,
		}
	}

	/// Returns `tool`'s step as the toolbar shows it, such as `0.25 m`.
	pub(crate) fn step_label(self, tool: Tool) -> String {
		format!("{}{}", self.step(tool), StepRule::of(tool).unit)
	}

	/// Reads a step typed for `tool`, with or without its unit, or returns `None` for text that isn't a number over 0.
	pub(crate) fn parse_step(tool: Tool, text: &str) -> Option<f32> {
		let number = text.trim().trim_end_matches(StepRule::of(tool).unit.trim()).trim();
		number.parse().ok().filter(|step: &f32| step.is_finite() && *step > 0.0)
	}

	/// Returns `tool`'s step after dragging it `across` layout units right from `start`: a round one, which doubles over
	/// equal distances, so small and large steps are as easy to reach.
	pub(crate) fn dragged_step(tool: Tool, start: f32, across: f32) -> f32 {
		let round = StepRule::of(tool).round;
		let step = start * (across / STEP_DOUBLING).exp2();
		// Dividing by a whole number gives the float nearest to the decimal, which shows without a tail.
		let per_unit = (1.0 / round).round();
		(step * per_unit).round() / per_unit
	}

	/// Resolves the effective drag [`Snap`] from persistent [`Self::enabled`] and held `Cmd` / `Shift` modifiers.
	pub(crate) fn resolve(self, cmd: bool, shift: bool) -> Snap {
		if self.enabled {
			if cmd {
				Snap::Free
			} else if shift {
				Snap::Fine
			} else {
				Snap::Steps
			}
		} else if cmd && shift {
			Snap::Fine
		} else if cmd {
			Snap::Steps
		} else {
			Snap::Free
		}
	}
}

/// How far around the shapes the shader draws, in pixels: the widest shape's half width and antialiasing.
const MARGIN_PIXELS: f32 = 8.0;

// The shapes, in pixels or, for the plane handles and rings, in fractions of an arrow. These must match `gizmo.besl`.
const CENTER_GAP: f32 = 11.0;
const SHAFT_HALF_WIDTH: f32 = 2.0;
const HEAD_LENGTH: f32 = 15.0;
const HEAD_HALF_WIDTH: f32 = 6.5;
const TIP_ROUNDING: f32 = 1.0;
const BASE_ROUNDING: f32 = 3.0;
const HEAD_TAPER: f32 = 4.0;
const CAP_HALF: f32 = 5.5;
const CAP_ROUNDING: f32 = 1.5;
const CENTER_RADIUS: f32 = 5.0;
const PLANE_CENTER: f32 = 0.3;
const PLANE_HALF: f32 = 0.075;
const PLANE_ROUNDING: f32 = 1.0;
const RING_RADIUS: f32 = 0.85;
const RING_HALF_WIDTH: f32 = 1.75;
const RING_SEGMENTS: usize = 64;
const VIEW_RING_PIXELS: f32 = 112.0;

/// The `Tool` enum names what the gizmo does to the selection, which the toolbar picks.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub(crate) enum Tool {
	#[default]
	Move,
	Rotate,
	Scale,
}

impl Tool {
	/// Every tool, in the toolbar's order.
	pub(crate) const ALL: [Tool; 3] = [Tool::Move, Tool::Rotate, Tool::Scale];

	/// The tool's name on its toolbar button.
	pub(crate) fn label(self) -> &'static str {
		match self {
			Tool::Move => "Move",
			Tool::Rotate => "Rotate",
			Tool::Scale => "Scale",
		}
	}

	/// The part a grab with this tool drags until it's locked: the one that follows the pointer across the view.
	pub(crate) fn free_part(self) -> Part {
		match self {
			Tool::Rotate => Part::RingView,
			Tool::Move | Tool::Scale => Part::Center,
		}
	}

	/// The part a grab with this tool drags when it's locked to `asked`, an axis or a plane. Turning in a plane is
	/// turning around the axis it faces.
	pub(crate) fn locked_part(self, asked: Part) -> Part {
		match self {
			Tool::Rotate => Part::RINGS[asked.axis()],
			Tool::Move | Tool::Scale => asked,
		}
	}

	/// World-space gizmo axes: the entity's own when `local` or for scale (matching `Transform` scale), else the world's.
	fn axes(self, orientation: Orientation, local: bool) -> [Vec3f; 3] {
		if local || self == Tool::Scale {
			return orientation.axes::<math::WorldSpace>().map(|axis| axis.into_maths());
		}
		[
			Vec3f::new(1.0, 0.0, 0.0),
			Vec3f::new(0.0, 1.0, 0.0),
			Vec3f::new(0.0, 0.0, 1.0),
		]
	}
}

/// The `Part` enum names what the pointer can grab on the gizmo, numbered as `gizmo.besl` numbers its parts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Part {
	/// The arrow or, for the scale tool, the square-capped handle along X.
	AxisX = 1,
	AxisY,
	AxisZ,
	/// The handle in the plane facing X, which moves or scales along Y and Z.
	PlaneX,
	PlaneY,
	PlaneZ,
	/// The dot at the center, which moves in the plane facing the camera, or scales evenly.
	Center,
	/// The ring around X, which turns around X.
	RingX,
	RingY,
	RingZ,
	/// The ring around the others, which turns around the view's direction.
	RingView,
}

impl Part {
	const AXES: [Part; 3] = [Part::AxisX, Part::AxisY, Part::AxisZ];
	const PLANES: [Part; 3] = [Part::PlaneX, Part::PlaneY, Part::PlaneZ];
	const RINGS: [Part; 3] = [Part::RingX, Part::RingY, Part::RingZ];

	/// The gizmo axis, 0 to 2, that an axis handle points along, a plane handle faces, or a ring turns around.
	fn axis(self) -> usize {
		match self {
			Part::AxisX | Part::PlaneX | Part::RingX => 0,
			Part::AxisY | Part::PlaneY | Part::RingY => 1,
			Part::AxisZ | Part::PlaneZ | Part::RingZ | Part::Center | Part::RingView => 2,
		}
	}

	/// The number the shader lights a part by, 0 for none.
	fn shader_index(part: Option<Part>) -> f32 {
		part.map_or(0.0, |part| part as u8 as f32)
	}
}

/// Per-frame state exchanged between the editor and [`GizmoStep`] via [`Gizmo::show`] (editor sets target/highlights, pass reports view).
#[derive(Clone, Default)]
pub(crate) struct State {
	/// The selection's transform, which the gizmo stands at, or `None` to draw nothing.
	pub(crate) target: Option<Transform>,
	/// What the gizmo does to the selection.
	pub(crate) tool: Tool,
	/// Whether the axes are the selection's own instead of the world's.
	pub(crate) local: bool,
	/// The camera whose view shows the gizmo, or `None` for every view.
	pub(crate) camera: Option<Handle>,
	/// The part under the pointer.
	pub(crate) hovered: Option<Part>,
	/// The part being dragged.
	pub(crate) active: Option<Part>,
	/// While scaling, how much each axis handle stretches on screen, so the gizmo shows the scale it applies.
	pub(crate) stretch: Option<[f32; 3]>,
	/// The view and pixel extent the gizmo was last drawn through.
	pub(crate) view: Option<(View, Extent)>,
}

impl State {
	/// Projects the gizmo at `target` in the last-drawn view, or `None` if undrawn or behind the camera.
	pub(crate) fn placement(&self, target: &Transform) -> Option<Placement> {
		let (view, extent) = self.view?;
		Placement::new(view, extent, target, self.tool, self.local)
	}
}

/// Screen-space gizmo layout shared by the shader and CPU picking so visuals and hit-testing match.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Placement {
	/// The view the gizmo is drawn through.
	view: View,
	/// The tool whose shapes the gizmo shows.
	tool: Tool,
	/// The camera's position in the world.
	camera: Vec3f,
	/// Maps a pixel's coordinate and reverse-Z depth to a homogeneous offset from the camera.
	pixel_to_offset: math::Matrix,
	/// The world length of one arrow.
	size: f32,
	/// The world directions of the gizmo's three axes.
	axes: [Vec3f; 3],
	/// The unit direction from the camera to the gizmo's center.
	view_direction: Vec3f,
	/// The gizmo's center, in pixels.
	center: Vec2f,
	/// Each axis's true projection, in pixels: where one arrow's length along it lands on screen, from the center.
	screen_axes: [Vec2f; 3],
	/// The tip of each arrow as drawn, in pixels, by axis: along its projection, and at least [`MIN_ARROW_PIXELS`] long.
	tips: [Vec2f; 3],
	/// How visible each arrow and then each plane handle is, from 0 to 1, by axis.
	visibility: [f32; 6],
	/// How far each axis points away from the camera, from -1 to 1: the view direction along it.
	facing: [f32; 3],
	/// Per axis, 1 or -1: the side of the center the plane handles sit on, the side facing the camera.
	quadrant: [f32; 3],
	/// The pixel rectangle the gizmo can cover: left, top, right, bottom.
	rect: [f32; 4],
	/// The size of the image the gizmo is drawn into.
	extent: Extent,
}

impl Placement {
	/// Computes screen-space gizmo placement of `tool` at `target` ([`ARROW_PIXELS`] across the view), along the target's
	/// own axes when `local`, or `None` behind the camera.
	pub(crate) fn new(view: View, extent: Extent, target: &Transform, tool: Tool, local: bool) -> Option<Self> {
		let height = extent.height() as f32;
		let target_maths = target.get_position().into_maths();
		let center = to_pixel(view, extent, target_maths)?;
		let camera = view.eye();
		let offset = target_maths - camera;
		let distance = maths_rs::length(offset);
		if distance <= view.near() {
			return None;
		}
		// Scale by view-space depth (not Euclidean distance) so the gizmo keeps constant screen size off-center.
		let depth = (view.view() * Vec4f::new(target_maths.x, target_maths.y, target_maths.z, 1.0))
			.z
			.abs();
		let pixel_angle = 2.0 * (view.y_fov().to_radians().value() * 0.5).tan() / height;
		let size = depth * pixel_angle * ARROW_PIXELS;
		// Without the view's translation, the inverse lands relative to the camera instead of the world origin.
		let mut rotation = view.view();
		rotation.set_column(3, Vec4f::new(0.0, 0.0, 0.0, 1.0));
		let pixel_to_offset = math::inverse(view.projection() * rotation) * pixel_to_ndc(extent.width() as f32, height);

		// Fade plane handles edge-on and arrows only when pointing nearly straight down the view.
		let axes = tool.axes(target.get_orientation(), local);
		let view_direction = offset / distance;
		let facing = axes.map(|axis| maths_rs::dot(view_direction, axis));
		let mut visibility = [0.0; 6];
		let mut screen_axes = [Vec2f::new(0.0, 0.0); 3];
		let mut tips = [center; 3];
		// Project a tiny step so foreshortening follows local slope rather than perspective stretch toward the camera.
		const STEP: f32 = 0.001;
		for axis in 0..3 {
			let projected = to_pixel(view, extent, target_maths + axes[axis] * (size * STEP))
				.map_or(Vec2f::new(0.0, 0.0), |step| (step - center) * (1.0 / STEP));
			let length = maths_rs::length(projected);
			screen_axes[axis] = projected;
			visibility[axis] = ((length - ARROW_FADE_START) / ARROW_FADE_LENGTH).clamp(0.0, 1.0);
			visibility[axis + 3] = ((facing[axis].abs() - 0.15) / 0.15).clamp(0.0, 1.0);
			tips[axis] = center + projected * (length.max(MIN_ARROW_PIXELS) / length.max(0.0001));
		}
		let quadrant = facing.map(|along| if along > 0.0 { -1.0 } else { 1.0 });

		let rect = match tool {
			Tool::Move | Tool::Scale => handle_bounds(center, tips, quadrant),
			// Exact ellipse extent `sqrt(u² + v²)` per axis, bounded by the outer view ring.
			Tool::Rotate => {
				let mut reach = Vec2f::new(VIEW_RING_PIXELS, VIEW_RING_PIXELS);
				for axis in 0..3 {
					let [u, v] = ring_axes(&screen_axes, axis);
					reach.x = reach.x.max((u.x * u.x + v.x * v.x).sqrt());
					reach.y = reach.y.max((u.y * u.y + v.y * v.y).sqrt());
				}
				bounds([center - reach, center + reach].into_iter())
			}
		};
		Some(Self {
			view,
			tool,
			camera,
			pixel_to_offset,
			size,
			axes,
			view_direction,
			center,
			screen_axes,
			tips,
			visibility,
			facing,
			quadrant,
			rect,
			extent,
		})
	}

	/// Converts normalized window coordinates (`[-1, 1]`, y-up) to image pixels for [`Self::pick`] and [`Self::grab`].
	pub(crate) fn pixel(&self, pointer: [f32; 2]) -> [f32; 2] {
		pixel(pointer, self.extent)
	}

	/// Returns the pixel the gizmo's center shows at.
	pub(crate) fn center(&self) -> [f32; 2] {
		[self.center.x, self.center.y]
	}

	/// Returns the world direction from the camera through `pixel`, which may fall anywhere within a pixel.
	fn direction(&self, pixel: [f32; 2]) -> Vec3f {
		// `pixel_to_offset` puts pixel centers at whole coordinates, and `pixel` puts them half a pixel in.
		let far = self.pixel_to_offset * Vec4f::new(pixel[0] - 0.5, pixel[1] - 0.5, 0.0, 1.0);
		maths_rs::normalize(Vec3f::from(far) / far.w)
	}

	/// Returns `(signed_distance, depth_behind_center, angle)` from `p` to the ring around `axis`.
	fn ring(&self, p: Vec2f, axis: usize) -> (f32, f32, f32) {
		let [u, v] = ring_axes(&self.screen_axes, axis);
		let [first, second] = ring_basis(axis);
		ring(p, self.center, u, v, self.facing[first], self.facing[second])
	}

	/// Returns the grabbable part within [`GRAB_PIXELS`] of `pixel` in shader draw order (center, axis, plane; or nearest ring).
	pub(crate) fn pick(&self, pixel: [f32; 2]) -> Option<Part> {
		let p = Vec2f::new(pixel[0], pixel[1]);
		let nearest = |parts: &mut dyn Iterator<Item = (f32, Part)>| {
			parts
				.filter(|&(distance, _)| distance < GRAB_PIXELS)
				.min_by(|a, b| a.0.total_cmp(&b.0))
				.map(|(_, part)| part)
		};
		if self.tool == Tool::Rotate {
			let view_ring = (maths_rs::length(p - self.center) - VIEW_RING_PIXELS).abs() - RING_HALF_WIDTH;
			let rings = (0..3).map(|axis| (self.ring(p, axis).0 - RING_HALF_WIDTH, Part::RINGS[axis]));
			return nearest(&mut rings.chain([(view_ring, Part::RingView)]));
		}
		if maths_rs::length(p - self.center) - CENTER_RADIUS < GRAB_PIXELS {
			return Some(Part::Center);
		}
		let visible = |first: usize| move |&axis: &usize| self.visibility[first + axis] >= GRAB_VISIBILITY;
		let mut handles = (0..3).filter(visible(0)).map(|axis| {
			let distance = match self.tool {
				Tool::Scale => scale_handle(p, self.center, self.tips[axis], SHAFT_HALF_WIDTH),
				_ => arrow(p, self.center, self.tips[axis], SHAFT_HALF_WIDTH),
			};
			(distance, Part::AXES[axis])
		});
		let mut planes = (0..3).filter(visible(3)).map(|axis| {
			// The handle facing an axis lies in the plane of the other two.
			let (first, second) = ((axis + 1) % 3, (axis + 2) % 3);
			let (first, second) = (first.min(second), first.max(second));
			let distance = plane(
				p,
				self.center,
				[self.tips[first] - self.center, self.tips[second] - self.center],
				[self.quadrant[first], self.quadrant[second]],
			);
			(distance, Part::PLANES[axis])
		});
		nearest(&mut handles).or_else(|| nearest(&mut planes))
	}

	/// Builds a tangent-following rotation [`Motion`] around `axis` from the screen-space motion of ring point `point`.
	fn turn(&self, axis: Vec3f, origin: Vec3f, point: Vec3f, pixel: Vec2f) -> Option<Motion> {
		const STEP: f32 = 0.01;
		let turned = origin + Quatf::from_axis_angle(axis, STEP) * (point - origin);
		let motion = (to_pixel(self.view, self.extent, turned)? - to_pixel(self.view, self.extent, point)?) / STEP;
		let pixels_per_radian = maths_rs::length(motion);
		Some(Motion::Turn {
			axis,
			pixel,
			tangent: motion / pixels_per_radian.max(0.0001),
			radians_per_pixel: 1.0 / pixels_per_radian.max(MIN_TURN_PIXELS),
		})
	}
}

/// The two gizmo axes whose plane the ring around `axis` lies in, in the order that turns positively around it.
fn ring_basis(axis: usize) -> [usize; 2] {
	[(axis + 1) % 3, (axis + 2) % 3]
}

/// The ring around `axis` on screen, as the two vectors from its center to where its basis axes cross it, in pixels.
fn ring_axes(screen_axes: &[Vec2f; 3], axis: usize) -> [Vec2f; 2] {
	ring_basis(axis).map(|basis| screen_axes[basis] * RING_RADIUS)
}

/// Computes [`Placement::rect`] covering arrows and camera-facing plane-handle parallelograms (which can sit opposite arrows).
fn handle_bounds(center: Vec2f, tips: [Vec2f; 3], quadrant: [f32; 3]) -> [f32; 4] {
	let reach = PLANE_CENTER + PLANE_HALF;
	let arms = [0, 1, 2].map(|axis| (tips[axis] - center) * (reach * quadrant[axis]));
	let corners = [(0, 1), (0, 2), (1, 2)].map(|(first, second)| center + arms[first] + arms[second]);
	bounds(
		[center]
			.into_iter()
			.chain(tips)
			.chain(arms.map(|arm| center + arm))
			.chain(corners),
	)
}

/// Axis-aligned pixel bounding box `[left, top, right, bottom]` of `points` padded by [`MARGIN_PIXELS`].
fn bounds(points: impl Iterator<Item = Vec2f>) -> [f32; 4] {
	let [mut left, mut top, mut right, mut bottom] = [f32::MAX, f32::MAX, f32::MIN, f32::MIN];
	for point in points {
		[left, top, right, bottom] = [left.min(point.x), top.min(point.y), right.max(point.x), bottom.max(point.y)];
	}
	[
		left - MARGIN_PIXELS,
		top - MARGIN_PIXELS,
		right + MARGIN_PIXELS,
		bottom + MARGIN_PIXELS,
	]
}

/// Returns the pixel `point` shows in `view`, drawn at `extent`, or `None` behind the camera.
fn to_pixel(view: View, extent: Extent, point: Vec3f) -> Option<Vec2f> {
	let ndc = view.project(Point::from_maths(point))?;
	let [x, y] = pixel(ndc, extent);
	Some(Vec2f::new(x, y))
}

/// Matrix mapping pixel coordinates to y-up NDC pixel centers (passing z/w through).
fn pixel_to_ndc(width: f32, height: f32) -> math::Matrix {
	math::Matrix::from((
		Vec4f::new(2.0 / width, 0.0, 0.0, 1.0 / width - 1.0),
		Vec4f::new(0.0, -2.0 / height, 0.0, 1.0 - 1.0 / height),
		Vec4f::new(0.0, 0.0, 1.0, 0.0),
		Vec4f::new(0.0, 0.0, 0.0, 1.0),
	))
}

/// The z component of the cross product of `a` and `b`. Mirrors `cross2` in `gizmo.besl`.
fn cross2(a: Vec2f, b: Vec2f) -> f32 {
	a.x * b.y - a.y * b.x
}

/// The distance from `p` to the segment from `a` to `b`. Mirrors `segment` in `gizmo.besl`.
fn segment(p: Vec2f, a: Vec2f, b: Vec2f) -> f32 {
	let (pa, ba) = (p - a, b - a);
	let h = (maths_rs::dot(pa, ba) / maths_rs::dot(ba, ba).max(0.0001)).clamp(0.0, 1.0);
	maths_rs::length(pa - ba * h)
}

/// Signed distance from `p` to convex quad `corners` (negative inside, winding-independent); mirrors `gizmo.besl`.
fn quadrilateral(p: Vec2f, corners: [Vec2f; 4]) -> f32 {
	let edges = (0..4).map(|index| (corners[index], corners[(index + 1) % 4]));
	let distance = edges.clone().map(|(a, b)| segment(p, a, b)).fold(f32::MAX, f32::min);
	let sides = edges.map(|(a, b)| cross2(b - a, p - a));
	let inside = sides.clone().all(|side| side >= 0.0) || sides.clone().all(|side| side <= 0.0);
	if inside { -distance } else { distance }
}

/// The signed distance from `p` to the arrow from `center` to `tip`. Mirrors `arrow` in `gizmo.besl`.
fn arrow(p: Vec2f, center: Vec2f, tip: Vec2f, half_width: f32) -> f32 {
	let axis = tip - center;
	let direction = axis / maths_rs::length(axis).max(0.0001);
	let side = Vec2f::new(-direction.y, direction.x);
	// The head is the meeting of its two sides and its base, each corner rounded on its own.
	let offset = p - tip;
	let back = -maths_rs::dot(offset, direction);
	let lateral = maths_rs::dot(offset, side);
	let slant = (HEAD_LENGTH * HEAD_LENGTH + HEAD_HALF_WIDTH * HEAD_HALF_WIDTH).sqrt();
	let left = (lateral * HEAD_LENGTH - back * HEAD_HALF_WIDTH) / slant;
	let right = (-lateral * HEAD_LENGTH - back * HEAD_HALF_WIDTH) / slant;
	let tip_sides = -smooth_min(-left, -right, TIP_ROUNDING);
	let head = -smooth_min(-tip_sides, HEAD_LENGTH - back, BASE_ROUNDING);
	let shaft = segment(p, center + direction * CENTER_GAP, tip - direction * HEAD_LENGTH) - half_width;
	smooth_min(shaft, head, HEAD_TAPER)
}

/// Signed distance from `p` to the square-capped scale handle; mirrors `scale_handle` in `gizmo.besl`.
fn scale_handle(p: Vec2f, center: Vec2f, tip: Vec2f, half_width: f32) -> f32 {
	let axis = tip - center;
	let direction = axis / maths_rs::length(axis).max(0.0001);
	let side = Vec2f::new(-direction.y, direction.x);
	let cap = tip - direction * CAP_HALF;
	let shaft = segment(p, center + direction * CENTER_GAP, cap) - half_width;
	// The cap is a box along the handle, measured from its middle.
	let offset = p - cap;
	let qx = maths_rs::dot(offset, direction).abs() - (CAP_HALF - CAP_ROUNDING);
	let qy = maths_rs::dot(offset, side).abs() - (CAP_HALF - CAP_ROUNDING);
	let outside = Vec2f::new(qx.max(0.0), qy.max(0.0));
	let cap = maths_rs::length(outside) + qx.max(qy).min(0.0) - CAP_ROUNDING;
	shaft.min(cap)
}

/// Polynomial smooth minimum filleting `a` and `b` over width `k`; mirrors `smooth_min` in `gizmo.besl`.
fn smooth_min(a: f32, b: f32, k: f32) -> f32 {
	let h = (k - (a - b).abs()).max(0.0) / k;
	a.min(b) - h * h * k * 0.25
}

/// Signed distance from `p` to a plane handle on `sides` of `arrows`; mirrors `plane` in `gizmo.besl`.
fn plane(p: Vec2f, center: Vec2f, [first, second]: [Vec2f; 2], sides: [f32; 2]) -> f32 {
	let near_first = first * ((PLANE_CENTER - PLANE_HALF) * sides[0]);
	let far_first = first * ((PLANE_CENTER + PLANE_HALF) * sides[0]);
	let near_second = second * ((PLANE_CENTER - PLANE_HALF) * sides[1]);
	let far_second = second * ((PLANE_CENTER + PLANE_HALF) * sides[1]);
	quadrilateral(
		p,
		[
			center + near_first + near_second,
			center + far_first + near_second,
			center + far_first + far_second,
			center + near_first + far_second,
		],
	) - PLANE_ROUNDING
}

/// Traces the ellipse in [`RING_SEGMENTS`] segments, returning `(distance, depth_behind_center, angle)`; mirrors `gizmo.besl`.
fn ring(p: Vec2f, center: Vec2f, u: Vec2f, v: Vec2f, first: f32, second: f32) -> (f32, f32, f32) {
	let (step_sin, step_cos) = (TAU / RING_SEGMENTS as f32).sin_cos();
	let (mut cos, mut sin) = (1.0f32, 0.0f32);
	let mut previous = center + u;
	let mut nearest = (f32::MAX, 0.0, 0.0);
	for index in 0..RING_SEGMENTS {
		// Turning by the step each segment instead of evaluating the angle keeps the shader free of trigonometry.
		let (next_cos, next_sin) = (cos * step_cos - sin * step_sin, sin * step_cos + cos * step_sin);
		let next = center + u * next_cos + v * next_sin;
		let distance = segment(p, previous, next);
		if distance < nearest.0 {
			let (middle_cos, middle_sin) = ((cos + next_cos) * 0.5, (sin + next_sin) * 0.5);
			let angle = (index as f32 + 0.5) * TAU / RING_SEGMENTS as f32;
			nearest = (distance, middle_cos * first + middle_sin * second, angle);
		}
		(previous, cos, sin) = (next, next_cos, next_sin);
	}
	nearest
}

/// Drag snapping mode selected from held keys so snapping can toggle mid-drag; see [`Drag::transform`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Snap {
	Free,
	/// Steps of [`MOVE_STEP`], [`TURN_STEP`], and [`SCALE_STEP`].
	Steps,
	/// Steps [`FINE`] times those.
	Fine,
}

impl Snap {
	/// The step this snap moves in for a drag whose whole step is `step`, or `None` when free.
	fn step(self, step: f32) -> Option<f32> {
		match self {
			Snap::Free => None,
			Snap::Steps => Some(step),
			Snap::Fine => Some(step * FINE),
		}
	}

	/// Rounds `value` to the nearest whole number of this snap's steps for `step`, or keeps it as it is when free.
	fn round(self, value: f32, step: f32) -> f32 {
		self.step(step).map_or(value, |step| (value / step).round() * step)
	}
}

/// Strategy mapping pointer motion to a transform delta during a gizmo drag.
#[derive(Clone, Copy, Debug)]
enum Motion {
	/// Screen-space projection along `axis` so drags stay steady even when the arrow points nearly at the camera.
	Axis {
		axis: Vec3f,
		pixel: Vec2f,
		/// The arrow's direction on screen.
		direction: Vec2f,
		/// How far the selection moves for each pixel the pointer moves along `direction`.
		world_per_pixel: f32,
	},
	/// Ray-plane intersection using the grab-time `camera` so carry-dragging the camera doesn't double-count motion.
	Plane {
		origin: Vec3f,
		normal: Vec3f,
		grab: Vec3f,
		camera: Vec3f,
		/// The gizmo's axes, which a snapped drag steps along.
		axes: [Vec3f; 3],
	},
	/// Screen-space tangent drag around `axis`, staying well-behaved even when the ring is viewed edge-on.
	Turn {
		axis: Vec3f,
		pixel: Vec2f,
		tangent: Vec2f,
		radians_per_pixel: f32,
	},
	/// Scales masked axes by pointer travel along `direction` relative to grab distance `base` so the handle tracks the pointer.
	Stretch {
		mask: Vec3f,
		pixel: Vec2f,
		direction: Vec2f,
		base: f32,
	},
}

/// Returns `orientation` turned `angle` radians around the world's `axis`.
fn turned(orientation: Orientation, axis: Vec3f, angle: f32) -> Option<Orientation> {
	let turn = Orientation::try_from_maths(Quatf::from_axis_angle(axis, angle)).ok()?;
	Some(turn.compose(orientation))
}

/// Ray-plane intersection, returning `None` if parallel or behind `camera`.
fn plane_hit(origin: Vec3f, normal: Vec3f, camera: Vec3f, direction: Vec3f) -> Option<Vec3f> {
	let facing = maths_rs::dot(direction, normal);
	if facing.abs() < 1e-4 {
		return None;
	}
	let t = maths_rs::dot(origin - camera, normal) / facing;
	(t > 0.0).then(|| camera + direction * t)
}

/// Active gizmo drag from grab to release, computing transforms relative to `start`.
#[derive(Clone, Debug)]
pub(crate) struct Drag {
	pub(crate) part: Part,
	/// The selection's transform when the drag began.
	start: Transform,
	motion: Motion,
}

impl Drag {
	/// Computes the dragged transform at `pixel` with `snap` using default step sizes, or `None` if the ray misses.
	#[cfg_attr(not(test), allow(dead_code))]
	pub(crate) fn transform(&self, placement: &Placement, pixel: [f32; 2], snap: Snap) -> Option<Transform> {
		self.transform_with(placement, pixel, snap, SnapConfig::default())
	}

	/// Computes the dragged transform at `pixel` with `snap` and `config`, or `None` if the pointer ray misses the drag plane.
	pub(crate) fn transform_with(
		&self,
		placement: &Placement,
		pixel: [f32; 2],
		snap: Snap,
		config: SnapConfig,
	) -> Option<Transform> {
		let p = Vec2f::new(pixel[0], pixel[1]);
		let mut transform = self.start.clone();
		let start = self.start.get_position().into_maths();
		let move_step = config.step(Tool::Move);
		let turn_step = config.step(Tool::Rotate).to_radians();
		let scale_step = config.step(Tool::Scale);
		// How far a move of `moved` along `axis` goes once snapped, on the grid's steps from its origin or the drag's start.
		let step_along = |axis: Vec3f, moved: f32| {
			let from = match config.grid {
				SnapGrid::World => maths_rs::dot(start, axis),
				SnapGrid::Relative => 0.0,
			};
			snap.step(move_step)
				.map_or(moved, |step| ((from + moved) / step).round() * step - from)
		};
		match self.motion {
			Motion::Axis {
				axis,
				pixel: grabbed,
				direction,
				world_per_pixel,
			} => {
				let moved = maths_rs::dot(p - grabbed, direction) * world_per_pixel;
				let moved = axis * step_along(axis, moved);
				transform.set_position(Point::from_maths(start + moved));
			}
			Motion::Plane {
				origin,
				normal,
				grab,
				camera,
				axes,
			} => {
				let mut moved = plane_hit(origin, normal, camera, placement.direction(pixel))? - grab;
				if snap != Snap::Free {
					let free = moved;
					moved = Vec3f::new(0.0, 0.0, 0.0);
					for axis in axes {
						// The world's grid is stepped over only along the plane, so the entity keeps its distance from it.
						if config.grid == SnapGrid::Relative || maths_rs::dot(normal, axis).abs() < 0.5 {
							moved += axis * step_along(axis, maths_rs::dot(free, axis));
						}
					}
				}
				transform.set_position(Point::from_maths(start + moved));
			}
			Motion::Turn {
				axis,
				pixel: grabbed,
				tangent,
				radians_per_pixel,
			} => {
				let angle = snap.round(maths_rs::dot(p - grabbed, tangent) * radians_per_pixel, turn_step);
				transform.set_orientation(turned(self.start.get_orientation(), axis, angle)?);
			}
			Motion::Stretch { mask, .. } => {
				let factor = self.stretch_factor(p, snap, scale_step);
				let scale = self.start.scale().into_maths();
				let scaled = Vec3f::new(1.0, 1.0, 1.0) + mask * (factor - 1.0);
				transform.set_scale(Scale::from_maths(scale * scaled));
			}
		}
		Some(transform)
	}

	/// The selection's transform when the drag began.
	pub(crate) fn start(&self) -> &Transform {
		&self.start
	}

	/// The selection changed by exactly `amount`: moved that many meters along the drag's first free axis, which is X
	/// for the center, turned that many degrees around a ring's axis, or scaled by that factor along the masked axes.
	pub(crate) fn by(&self, amount: f32) -> Option<Transform> {
		let mut transform = self.start.clone();
		let along = match self.motion {
			Motion::Axis { axis, .. } => axis,
			Motion::Plane { axes, .. } => axes[usize::from(self.part == Part::PlaneX)],
			Motion::Turn { axis, .. } => {
				transform.set_orientation(turned(self.start.get_orientation(), axis, amount.to_radians())?);
				return Some(transform);
			}
			Motion::Stretch { mask, .. } => {
				let factor = amount.max(MIN_STRETCH);
				let scale = self.start.scale().into_maths();
				let scaled = Vec3f::new(1.0, 1.0, 1.0) + mask * (factor - 1.0);
				transform.set_scale(Scale::from_maths(scale * scaled));
				return Some(transform);
			}
		};
		let position = self.start.get_position().into_maths() + along * amount;
		transform.set_position(Point::from_maths(position));
		Some(transform)
	}

	/// How many degrees a ring's drag turns once the pointer swept `swept` radians clockwise around the gizmo's center
	/// on screen, so the selection turns the way the pointer does from either side. `None` for a drag that doesn't turn.
	pub(crate) fn degrees(&self, placement: &Placement, swept: f32, snap: Snap, config: SnapConfig) -> Option<f32> {
		let Motion::Turn { axis, .. } = self.motion else {
			return None;
		};
		// A positive turn around an axis that points away from the camera looks counterclockwise.
		let away = maths_rs::dot(axis, placement.view_direction) >= 0.0;
		let degrees = if away { -swept } else { swept }.to_degrees();
		Some(snap.round(degrees, config.step(Tool::Rotate)))
	}

	/// How far `to` is from where the drag began: meters for a move, or scale factor for a scale drag.
	pub(crate) fn distance(&self, to: &Transform) -> f32 {
		if let Motion::Stretch { mask, .. } = self.motion {
			let start = self.start.scale().to_array();
			let now = to.scale().to_array();
			for axis in 0..3 {
				if mask[axis] > 0.5 && start[axis].abs() > 1e-6 {
					return now[axis] / start[axis];
				}
			}
			return 1.0;
		}
		let moved = to.get_position().into_maths() - self.start.get_position().into_maths();
		match self.motion {
			Motion::Axis { axis, .. } => maths_rs::dot(moved, axis),
			_ => maths_rs::length(moved),
		}
	}

	/// Per-axis handle stretch for a typed scale `factor`, or `None` for non-scale drags.
	pub(crate) fn stretch_by(&self, factor: f32) -> Option<[f32; 3]> {
		let Motion::Stretch { mask, .. } = self.motion else {
			return None;
		};
		let factor = factor.max(MIN_STRETCH);
		Some([0, 1, 2].map(|axis| 1.0 + mask[axis] * (factor - 1.0)))
	}

	/// Per-axis handle stretch for [`State::stretch`] while scaling with default step size, or `None` for other tools.
	#[cfg_attr(not(test), allow(dead_code))]
	pub(crate) fn stretch(&self, pixel: [f32; 2], snap: Snap) -> Option<[f32; 3]> {
		self.stretch_with(pixel, snap, SnapConfig::default())
	}

	/// Per-axis handle stretch for [`State::stretch`] while scaling with `config`, or `None` for other tools.
	pub(crate) fn stretch_with(&self, pixel: [f32; 2], snap: Snap, config: SnapConfig) -> Option<[f32; 3]> {
		let Motion::Stretch { mask, .. } = self.motion else {
			return None;
		};
		let factor = self.stretch_factor(Vec2f::new(pixel[0], pixel[1]), snap, config.step(Tool::Scale));
		Some([0, 1, 2].map(|axis| 1.0 + mask[axis] * (factor - 1.0)))
	}

	/// Computes scale factor at `p` (1 at grab), clamping snapped values to at least one step so scale never hits zero.
	fn stretch_factor(&self, p: Vec2f, snap: Snap, scale_step: f32) -> f32 {
		let Motion::Stretch {
			pixel, direction, base, ..
		} = self.motion
		else {
			return 1.0;
		};
		let factor = (1.0 + maths_rs::dot(p - pixel, direction) / base).max(MIN_STRETCH);
		snap.step(scale_step)
			.map_or(factor, |step| ((factor / step).round() * step).max(step))
	}
}

impl Placement {
	/// Starts a [`Drag`] on the gizmo part under `pixel`, or `None` if nothing is hit.
	pub(crate) fn grab(&self, target: &Transform, pixel: [f32; 2]) -> Option<Drag> {
		self.drag(target, pixel, self.pick(pixel)?)
	}

	/// Starts a [`Drag`] of `part` from `pixel`, wherever the part is, or `None` if the view can't drag it from there.
	pub(crate) fn drag(&self, target: &Transform, pixel: [f32; 2], part: Part) -> Option<Drag> {
		let placement = self;
		let origin = target.get_position().into_maths();
		let ray = placement.direction(pixel);
		let p = Vec2f::new(pixel[0], pixel[1]);
		let from_center = p - placement.center;
		let camera = placement.camera;
		let plane = |normal: Vec3f| {
			plane_hit(origin, normal, camera, ray).map(|grab| Motion::Plane {
				origin,
				normal,
				grab,
				camera,
				axes: placement.axes,
			})
		};
		let axis = part.axis();
		let motion = match (placement.tool, part) {
			(Tool::Move, Part::AxisX | Part::AxisY | Part::AxisZ) => {
				let projected = placement.tips[axis] - placement.center;
				Motion::Axis {
					axis: placement.axes[axis],
					pixel: p,
					direction: projected / maths_rs::length(projected).max(0.0001),
					world_per_pixel: placement.size / maths_rs::length(placement.screen_axes[axis]).max(MIN_DRAG_PIXELS),
				}
			}
			(Tool::Move, Part::PlaneX | Part::PlaneY | Part::PlaneZ) => plane(placement.axes[axis])?,
			// The dot moves in the plane facing the pointer's ray, so it stays under the pointer.
			(Tool::Move, Part::Center) => plane(ray)?,
			(Tool::Rotate, Part::RingView) => {
				// Rotate around view direction via the grabbed point on the view-facing plane.
				let normal = placement.view_direction;
				let point = plane_hit(origin, normal, placement.camera, ray)?;
				placement.turn(normal, origin, point, p)?
			}
			(Tool::Rotate, Part::RingX | Part::RingY | Part::RingZ) => {
				let (_, _, angle) = placement.ring(p, axis);
				let [first, second] = ring_basis(axis).map(|basis| placement.axes[basis]);
				let point = origin + (first * angle.cos() + second * angle.sin()) * (placement.size * RING_RADIUS);
				placement.turn(placement.axes[axis], origin, point, p)?
			}
			(Tool::Scale, Part::AxisX | Part::AxisY | Part::AxisZ) => {
				let projected = placement.tips[axis] - placement.center;
				let direction = projected / maths_rs::length(projected).max(0.0001);
				let mut mask = Vec3f::new(0.0, 0.0, 0.0);
				mask[axis] = 1.0;
				let distance = maths_rs::length(from_center);
				// A keyboard grab starts at the center, where one arrow length doubles scale.
				let base = if distance < MIN_STRETCH_PIXELS {
					ARROW_PIXELS
				} else {
					maths_rs::dot(from_center, direction).max(MIN_STRETCH_PIXELS)
				};
				Motion::Stretch {
					mask,
					pixel: p,
					direction,
					base,
				}
			}
			// A plane handle scales its two axes by how far the pointer moves away from the center; a keyboard grab
			// starts at the center and uses the same right/up diagonal as the center dot.
			(Tool::Scale, Part::PlaneX | Part::PlaneY | Part::PlaneZ) => {
				let mut mask = Vec3f::new(1.0, 1.0, 1.0);
				mask[axis] = 0.0;
				let distance = maths_rs::length(from_center);
				let (direction, base) = if distance < MIN_STRETCH_PIXELS {
					(Vec2f::new(FRAC_1_SQRT_2, -FRAC_1_SQRT_2), ARROW_PIXELS * FRAC_1_SQRT_2)
				} else {
					(from_center / distance, distance)
				};
				Motion::Stretch {
					mask,
					pixel: p,
					direction,
					base,
				}
			}
			// Center dot scales uniformly along right/up; moving one arrow length doubles scale.
			(Tool::Scale, Part::Center) => Motion::Stretch {
				mask: Vec3f::new(1.0, 1.0, 1.0),
				pixel: p,
				direction: Vec2f::new(FRAC_1_SQRT_2, -FRAC_1_SQRT_2),
				base: ARROW_PIXELS * FRAC_1_SQRT_2,
			},
			_ => return None,
		};
		Some(Drag {
			part,
			start: target.clone(),
			motion,
		})
	}
}

/// Converts a pointer position in normalized window coordinates, -1 to 1 with y up, to a pixel of `extent`.
fn pixel(pointer: [f32; 2], extent: Extent) -> [f32; 2] {
	[
		(pointer[0] + 1.0) * 0.5 * extent.width() as f32,
		(1.0 - pointer[1]) * 0.5 * extent.height() as f32,
	]
}

/// The gizmo's constants as the shader reads them; see `GizmoParameters` in `gizmo.besl`.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Parameters {
	center: [f32; 4],
	x_tip: [f32; 4],
	y_tip: [f32; 4],
	z_tip: [f32; 4],
	planes: [f32; 4],
	quadrant: [f32; 4],
	rect: [f32; 4],
	state: [f32; 4],
	xy_axes: [f32; 4],
	z_axis: [f32; 4],
	facing: [f32; 4],
}

/// Gizmo render feature holding shared [`State`] for [`GizmoStep`]; register via [`register`] and update via [`crate::rendering::Renderer::render_feature_mut`].
#[derive(Default)]
pub(crate) struct Gizmo {
	state: State,
	dirty: bool,
}

impl Gizmo {
	/// Shows `state` from the next frame on, and returns the view the gizmo was last drawn through, which the pass wrote.
	pub(crate) fn show(&mut self, state: &State) -> Option<(View, Extent)> {
		let view = self.state.view;
		if self.state.target != state.target
			|| self.state.tool != state.tool
			|| self.state.local != state.local
			|| self.state.camera != state.camera
			|| self.state.hovered != state.hovered
			|| self.state.active != state.active
			|| self.state.stretch != state.stretch
		{
			self.dirty = true;
		}
		self.state = State { view, ..state.clone() };
		view
	}
}

impl RenderFeature for Gizmo {
	type Pass = GizmoStep;

	fn name(&self) -> &'static str {
		"editor-gizmo"
	}

	fn create_pass(&mut self, builder: &mut RenderPassBuilder) -> GizmoStep {
		GizmoStep::new(builder)
	}

	fn take_scene_dirty(&mut self) -> crate::rendering::render_pass::SceneDirty {
		if std::mem::take(&mut self.dirty) {
			crate::rendering::render_pass::SceneDirty::Shallow
		} else {
			crate::rendering::render_pass::SceneDirty::None
		}
	}
}

/// Per-sink pixel step that draws the gizmo over the active editor view.
pub(crate) struct GizmoStep {
	resources: [Resource; 1],
	parameters: ghi::BufferHandle<Parameters>,
}

/// Registers the gizmo pass on `renderer`; call after game passes and before the editor UI so layering is correct.
pub(crate) fn register(renderer: &mut crate::rendering::Renderer) -> RenderFeatureId<Gizmo> {
	renderer.add_pixel_step(PIPELINE, Gizmo::default())
}

impl GizmoStep {
	fn new(builder: &mut RenderPassBuilder) -> Self {
		let context = builder.context();
		let parameters = context.build_buffer(
			ghi::resources::buffer::Builder::new(ghi::Uses::Storage)
				.name("Editor Gizmo Parameters")
				.host_access(ghi::HostAccess::Write)
				.copies(ghi::Copies::PerFrame),
		);
		Self {
			resources: [Resource::buffer("gizmo_parameters", parameters)],
			parameters,
		}
	}
}

impl PixelStep<Gizmo> for GizmoStep {
	fn output(&self) -> &'static str {
		"Editor Gizmo"
	}

	fn resources(&self) -> &[Resource] {
		&self.resources
	}

	fn prepare(&mut self, feature: &mut Gizmo, frame: &mut ghi::implementation::Frame, sink: &Sink) -> bool {
		let state = &mut feature.state;
		if state.camera.is_some() && sink.camera() != state.camera {
			return false;
		}
		state.view = Some((sink.view(), sink.extent()));
		let Some(placement) = state
			.target
			.as_ref()
			.and_then(|target| Placement::new(sink.view(), sink.extent(), target, state.tool, state.local))
		else {
			return false;
		};
		let Placement {
			tool,
			center,
			screen_axes: [x_axis, y_axis, z_axis],
			mut tips,
			visibility,
			facing: [fx, fy, fz],
			quadrant: [qx, qy, qz],
			mut rect,
			..
		} = placement;
		// Stretch handles during a scale drag and recompute bounds so the shader rect covers them.
		if let Some(stretch) = state.stretch {
			for axis in 0..3 {
				tips[axis] = center + (tips[axis] - center) * stretch[axis];
			}
			rect = handle_bounds(center, tips, [qx, qy, qz]);
		}
		let tip = |axis: usize| [tips[axis].x, tips[axis].y, visibility[axis], 0.0];
		*frame.map(self.parameters) = Parameters {
			center: [center.x, center.y, 0.0, 0.0],
			x_tip: tip(0),
			y_tip: tip(1),
			z_tip: tip(2),
			planes: [visibility[3], visibility[4], visibility[5], 0.0],
			quadrant: [qx, qy, qz, 0.0],
			rect,
			state: [
				Part::shader_index(state.hovered),
				Part::shader_index(state.active),
				tool as u8 as f32,
				0.0,
			],
			xy_axes: [x_axis.x, x_axis.y, y_axis.x, y_axis.y],
			z_axis: [z_axis.x, z_axis.y, 0.0, 0.0],
			facing: [fx, fy, fz, 0.0],
		};
		true
	}
}

#[cfg(test)]
mod tests {
	use super::*;
	use crate::math::Degrees;

	/// A 800 by 600 view from 5 m behind the origin, looking along +Z.
	fn view() -> (View, Extent) {
		view_from(Point::new(0.0, 0.0, -5.0))
	}

	/// A 800 by 600 view from `camera`, looking at the origin.
	fn view_from(camera: Point) -> (View, Extent) {
		let direction = (Point::origin() - camera).normalized().unwrap();
		let view = View::new_perspective(Degrees::new(60.0), 800.0 / 600.0, 0.1, 100.0, camera, direction);
		(view, Extent::rectangle(800, 600))
	}

	/// Returns the pixel `point` shows in [`view`].
	fn pixel_of(point: Point) -> [f32; 2] {
		let (view, extent) = view();
		pixel(view.project(point).unwrap(), extent)
	}

	fn at(target: Point) -> Transform {
		Transform::from_position(target)
	}

	fn placement_for(target: Point, tool: Tool) -> Placement {
		let (view, extent) = view();
		Placement::new(view, extent, &at(target), tool, false).unwrap()
	}

	fn placement(target: Point) -> Placement {
		placement_for(target, Tool::Move)
	}

	#[test]
	fn plane_handles_sit_on_the_side_facing_the_camera() {
		// From the left, above, and behind, the handles sit to the left of, above, and behind the center.
		let (view, extent) = view_from(Point::new(-4.0, 3.0, -5.0));
		let placement = Placement::new(view, extent, &at(Point::origin()), Tool::Move, false).unwrap();
		let handle = PLANE_CENTER * placement.size;
		let at = |x: f32, y: f32| pixel(view.project(Point::new(x, y, 0.0)).unwrap(), extent);

		assert_eq!(placement.pick(at(-handle, handle)), Some(Part::PlaneZ));
		assert_eq!(placement.pick(at(handle, handle)), None);
	}

	#[test]
	fn the_drawn_area_holds_every_part_from_any_side() {
		// From each corner around the selection, the plane handles sit on the camera's side, opposite some arrows.
		for x in [-4.0, 4.0] {
			for y in [-3.0, 3.0] {
				for z in [-5.0, 5.0] {
					let (view, extent) = view_from(Point::new(x, y, z));
					for tool in [Tool::Move, Tool::Scale, Tool::Rotate] {
						let placement = Placement::new(view, extent, &at(Point::origin()), tool, false).unwrap();
						// Pad rect by `GRAB_PIXELS` since picking extends that far outside the drawn shape.
						let [left, top, right, bottom] = placement.rect;
						let [left, top, right, bottom] = [
							left - GRAB_PIXELS,
							top - GRAB_PIXELS,
							right + GRAB_PIXELS,
							bottom + GRAB_PIXELS,
						];
						// Every fourth pixel finds every part, which are each wider than that.
						for px in (0..800).step_by(4) {
							for py in (0..600).step_by(4) {
								let pixel = [px as f32, py as f32];
								if let Some(part) = placement.pick(pixel) {
									let inside = (left..=right).contains(&pixel[0]) && (top..=bottom).contains(&pixel[1]);
									assert!(
										inside,
										"{part:?} at {pixel:?} lies outside {:?} from {:?}",
										placement.rect,
										(x, y, z)
									);
								}
							}
						}
					}
				}
			}
		}
	}

	#[test]
	fn an_arrow_pointing_nearly_at_the_camera_can_be_grabbed_and_dragged() {
		// ~14° off Z makes the Z arrow's true projection ~26 px, exercising foreshortened grabs.
		let (view, extent) = view_from(Point::new(0.0, 3.0, -12.0));
		let placement = Placement::new(view, extent, &at(Point::origin()), Tool::Move, false).unwrap();
		assert!(maths_rs::length(placement.screen_axes[2]) < 30.0);
		let projected = placement.tips[2] - placement.center;
		let on_arrow = placement.center + projected * 0.75;
		let pixel = [on_arrow.x, on_arrow.y];
		assert_eq!(placement.pick(pixel), Some(Part::AxisZ));

		// Dragging toward the tip moves the selection toward +Z, and only along Z.
		let drag = placement.grab(&at(Point::origin()), pixel).unwrap();
		let farther = on_arrow + projected / maths_rs::length(projected) * 13.0;
		let moved = drag
			.transform(&placement, [farther.x, farther.y], Snap::Free)
			.unwrap()
			.get_position();
		assert!(moved.z() > 0.0, "{moved:?}");
		assert_eq!((moved.x(), moved.y()), (0.0, 0.0));
	}

	#[test]
	fn the_pointer_grabs_the_part_it_is_over() {
		let placement = placement(Point::origin());
		let size = placement.size;
		let along = |x: f32, y: f32, z: f32| pixel_of(Point::new(x * size, y * size, z * size));

		assert_eq!(placement.pick(along(0.0, 0.0, 0.0)), Some(Part::Center));
		assert_eq!(placement.pick(along(0.5, 0.0, 0.0)), Some(Part::AxisX));
		assert_eq!(placement.pick(along(0.0, 0.9, 0.0)), Some(Part::AxisY));
		assert_eq!(placement.pick(along(PLANE_CENTER, PLANE_CENTER, 0.0)), Some(Part::PlaneZ));
		assert_eq!(placement.pick(along(0.6, 0.6, 0.0)), None);
		// The Z arrow points straight away from the camera, so it has no direction on screen and fades out.
		assert_ne!(placement.pick(along(0.0, 0.0, 0.9)), Some(Part::AxisZ));

		// View ring sits outside axis rings; inside Z ring and off edge-on X/Y rings hits nothing.
		let placement = placement_for(Point::origin(), Tool::Rotate);
		let outside = [placement.center.x + VIEW_RING_PIXELS, placement.center.y];
		assert_eq!(placement.pick(outside), Some(Part::RingView));
		assert_eq!(placement.pick([placement.center.x + 30.0, placement.center.y + 30.0]), None);
	}

	#[test]
	fn arrows_keep_their_length_on_screen_at_any_distance_and_place() {
		// Near, far, and off to the side and up, an arrow across the view is as long on screen.
		for target in [
			Point::new(0.0, 0.0, 0.0),
			Point::new(0.0, 0.0, 20.0),
			Point::new(3.0, 2.0, 0.0),
		] {
			let placement = placement(target);
			let length = maths_rs::length(placement.tips[0] - placement.center);
			assert!((length - ARROW_PIXELS).abs() < 0.5, "{target:?}: {length}");
		}
	}

	#[test]
	fn dragging_an_arrow_moves_only_along_its_axis() {
		let target = Point::new(1.0, 0.5, 2.0);
		let placement = placement(target);
		let size = placement.size;
		let drag = placement
			.grab(&at(target), pixel_of(Point::new(1.0 + 0.5 * size, 0.5, 2.0)))
			.unwrap();
		assert_eq!(drag.part, Part::AxisX);

		// Along the axis, the selection follows the pointer exactly.
		let moved = drag
			.transform(&placement, pixel_of(Point::new(1.5 + 0.5 * size, 0.5, 2.0)), Snap::Free)
			.unwrap();
		let moved = moved.get_position();
		assert!((moved.x() - 1.5).abs() < 1e-3, "{moved:?}");
		// Off the axis, it still moves only along it.
		let moved = drag
			.transform(&placement, pixel_of(Point::new(1.5 + 0.5 * size, 0.9, 2.0)), Snap::Free)
			.unwrap();
		let moved = moved.get_position();
		assert!(moved.x() > 1.0, "{moved:?}");
		assert_eq!((moved.y(), moved.z()), (0.5, 2.0));
	}

	#[test]
	fn dragging_a_plane_handle_moves_within_its_plane() {
		let target = Point::new(0.0, 0.0, 0.0);
		let placement = placement(target);
		let handle = PLANE_CENTER * placement.size;
		let drag = placement
			.grab(&at(target), pixel_of(Point::new(handle, handle, 0.0)))
			.unwrap();
		assert_eq!(drag.part, Part::PlaneZ);

		let moved = drag
			.transform(&placement, pixel_of(Point::new(handle + 0.25, handle - 0.5, 0.0)), Snap::Free)
			.unwrap();
		let moved = moved.get_position();
		assert!((moved.x() - 0.25).abs() < 1e-3 && (moved.y() + 0.5).abs() < 1e-3, "{moved:?}");
		assert!(moved.z().abs() < 1e-4, "{moved:?}");
	}

	#[test]
	fn dragging_a_ring_turns_around_its_axis_only() {
		// Looking along +Z, Z ring faces the camera while X/Y are edge-on, isolating RingZ at 45°.
		let placement = placement_for(Point::origin(), Tool::Rotate);
		let radius = placement.size * RING_RADIUS * std::f32::consts::FRAC_1_SQRT_2;
		let top = pixel_of(Point::new(radius, radius, 0.0));
		assert_eq!(placement.pick(top), Some(Part::RingZ));

		// Dragging a quarter circumference along the tangent rotates 90° around Z without moving or scaling.
		let drag = placement.grab(&at(Point::origin()), top).unwrap();
		let Motion::Turn { tangent, .. } = drag.motion else {
			panic!("{:?}", drag.motion)
		};
		let quarter = maths_rs::length(placement.screen_axes[0]) * RING_RADIUS * std::f32::consts::FRAC_PI_2;
		let moved = Vec2f::new(top[0], top[1]) + tangent * quarter;
		let turned = drag.transform(&placement, [moved.x, moved.y], Snap::Free).unwrap();
		let x = turned.get_orientation().axes::<math::WorldSpace>()[0].into_maths();
		assert!((x.y - 1.0).abs() < 0.02, "X turned to {x:?}");
		assert_eq!(turned.get_position(), Point::origin());
		assert_eq!(turned.scale(), Scale::identity());
	}

	#[test]
	fn dragging_a_scale_handle_scales_its_own_axis_by_how_far_its_tip_follows() {
		// Turned a quarter around Z, the selection's X axis points up, so its X handle does too.
		let turned =
			Orientation::try_from_maths(Quatf::from_axis_angle(Vec3f::new(0.0, 0.0, 1.0), std::f32::consts::FRAC_PI_2))
				.unwrap();
		let target = at(Point::origin()).rotation(turned);
		let (view, extent) = view();
		let placement = Placement::new(view, extent, &target, Tool::Scale, false).unwrap();
		let tip = placement.tips[0];
		assert!(tip.y < placement.center.y - ARROW_PIXELS * 0.9, "{tip:?}");
		let on_cap = tip - (tip - placement.center) * (CAP_HALF / ARROW_PIXELS);
		assert_eq!(placement.pick([on_cap.x, on_cap.y]), Some(Part::AxisX));

		// Dragging the cap out to twice its distance from the center doubles X and leaves the others.
		let drag = placement.grab(&target, [on_cap.x, on_cap.y]).unwrap();
		let doubled = placement.center + (on_cap - placement.center) * 2.0;
		let scaled = drag
			.transform(&placement, [doubled.x, doubled.y], Snap::Free)
			.unwrap()
			.scale()
			.to_array();
		assert!(
			(scaled[0] - 2.0).abs() < 1e-3 && scaled[1] == 1.0 && scaled[2] == 1.0,
			"{scaled:?}"
		);
		assert_eq!(
			drag.stretch([doubled.x, doubled.y], Snap::Free)
				.map(|s| s.map(|s| (s * 100.0).round())),
			Some([200.0, 100.0, 100.0])
		);
	}

	#[test]
	fn the_center_scales_evenly_and_never_through_zero() {
		let placement = placement_for(Point::origin(), Tool::Scale);
		let center = [placement.center.x, placement.center.y];
		let drag = placement.grab(&at(Point::origin()), center).unwrap();
		assert_eq!(drag.part, Part::Center);

		let right = drag
			.transform(&placement, [center[0] + ARROW_PIXELS, center[1]], Snap::Free)
			.unwrap();
		assert_eq!(right.scale().to_array(), [2.0, 2.0, 2.0]);
		let far_left = drag
			.transform(&placement, [center[0] - ARROW_PIXELS * 3.0, center[1]], Snap::Free)
			.unwrap();
		assert!(
			far_left.scale().to_array().iter().all(|s| (s - MIN_STRETCH).abs() < 1e-6),
			"{far_left:?}"
		);
	}

	#[test]
	fn a_snapped_drag_moves_turns_and_scales_in_whole_steps() {
		// Moving along X by 1.3 m snaps to 1 m, or to 1.3 m in fine steps.
		let move_placement = placement(Point::origin());
		let on_arrow = pixel_of(Point::new(0.5 * move_placement.size, 0.0, 0.0));
		let drag = move_placement.grab(&at(Point::origin()), on_arrow).unwrap();
		let farther = pixel_of(Point::new(0.5 * move_placement.size + 1.3, 0.0, 0.0));
		let x = |snap| drag.transform(&move_placement, farther, snap).unwrap().get_position().x();
		assert_eq!(x(Snap::Steps), 1.0);
		assert!((x(Snap::Fine) - 1.3).abs() < 1e-4, "{}", x(Snap::Fine));

		// Turning the Z ring by about 27 degrees snaps to 25.
		let turn_placement = placement_for(Point::origin(), Tool::Rotate);
		let radius = turn_placement.size * RING_RADIUS * std::f32::consts::FRAC_1_SQRT_2;
		let top = pixel_of(Point::new(radius, radius, 0.0));
		let drag = turn_placement.grab(&at(Point::origin()), top).unwrap();
		let Motion::Turn {
			tangent,
			radians_per_pixel,
			..
		} = drag.motion
		else {
			panic!("{:?}", drag.motion)
		};
		let moved = Vec2f::new(top[0], top[1]) + tangent * (27f32.to_radians() / radians_per_pixel);
		let turned = drag.transform(&turn_placement, [moved.x, moved.y], Snap::Steps).unwrap();
		let x_axis = turned.get_orientation().axes::<math::WorldSpace>()[0].into_maths();
		let degrees = x_axis.y.atan2(x_axis.x).to_degrees();
		assert!((degrees - 25.0).abs() < 0.01, "turned {degrees} degrees");

		// Scaling evenly by 1.37 snaps to 1.4, and a squeeze to nothing stops one step above it.
		let scale_placement = placement_for(Point::origin(), Tool::Scale);
		let center = [scale_placement.center.x, scale_placement.center.y];
		let drag = scale_placement.grab(&at(Point::origin()), center).unwrap();
		let scale = |dx: f32, snap| {
			drag.transform(&scale_placement, [center[0] + dx, center[1]], snap)
				.unwrap()
				.scale()
				.to_array()[0]
		};
		assert!((scale(ARROW_PIXELS * 0.37, Snap::Steps) - 1.4).abs() < 1e-5);
		assert!((scale(-ARROW_PIXELS * 3.0, Snap::Steps) - SCALE_STEP).abs() < 1e-6);
		assert!((scale(-ARROW_PIXELS * 3.0, Snap::Fine) - SCALE_STEP * FINE).abs() < 1e-6);
	}

	#[test]
	fn a_plane_drag_measures_from_where_the_camera_stood_at_the_grab() {
		// Carry-moving camera and target keeps pointer pixel fixed; drag must not double-count the camera move.
		let placement = placement(Point::origin());
		let center = [placement.center.x, placement.center.y];
		let drag = placement.grab(&at(Point::origin()), center).unwrap();
		assert_eq!(drag.part, Part::Center);
		let pixel = pixel_of(Point::new(0.5, 0.25, 0.0));
		let still = drag.transform(&placement, pixel, Snap::Free).unwrap().get_position();

		// The camera and the selection both moved by (2, 1, 0).
		let (target, camera) = (Point::new(2.0, 1.0, 0.0), Point::new(2.0, 1.0, -5.0));
		let direction = (target - camera).normalized().unwrap();
		let view = View::new_perspective(Degrees::new(60.0), 800.0 / 600.0, 0.1, 100.0, camera, direction);
		let followed = Placement::new(view, Extent::rectangle(800, 600), &at(target), Tool::Move, false).unwrap();
		let carried = drag.transform(&followed, pixel, Snap::Free).unwrap().get_position();
		let (carried, still) = (carried.into_maths(), still.into_maths());
		assert!(maths_rs::length(carried - still) < 1e-4, "{still:?} became {carried:?}");
	}

	#[test]
	fn a_snap_step_is_typed_exactly_and_dragged_to_round_steps_in_its_range() {
		let mut config = SnapConfig::default();
		assert_eq!(Tool::ALL.map(|tool| config.step_label(tool)), ["1 m", "5°", "0.1×"]);

		config.set_step(Tool::Rotate, SnapConfig::parse_step(Tool::Rotate, " 22.5° ").unwrap());
		assert_eq!(config.step_label(Tool::Rotate), "22.5°");
		assert_eq!(SnapConfig::parse_step(Tool::Move, "0.3 m"), Some(0.3));
		for refused in ["", "0", "-1", "inf", "wide"] {
			assert_eq!(SnapConfig::parse_step(Tool::Move, refused), None, "{refused:?}");
		}

		let drag = |tool, start, across| {
			let mut config = SnapConfig::default();
			config.set_step(tool, SnapConfig::dragged_step(tool, start, across));
			config.step_label(tool)
		};
		assert_eq!(drag(Tool::Move, 1.0, 60.0), "2 m");
		assert_eq!(drag(Tool::Move, 1.0, -25.0), "0.75 m");
		assert_eq!(drag(Tool::Rotate, 5.0, 10.0), "6°");
		assert_eq!(drag(Tool::Rotate, 5.0, 10_000.0), "180°");
		assert_eq!(drag(Tool::Scale, 0.1, -10_000.0), "0.01×");
	}

	#[test]
	fn snap_config_inverts_modifiers_and_snaps_to_world_grid() {
		let mut config = SnapConfig::default();
		// Disabled by default: Cmd snaps, Cmd+Shift snaps finely.
		assert_eq!(config.resolve(false, false), Snap::Free);
		assert_eq!(config.resolve(true, false), Snap::Steps);
		assert_eq!(config.resolve(true, true), Snap::Fine);

		// Enabled: snaps by default, Shift snaps finely, Cmd temporarily frees the drag.
		config.enabled = true;
		assert_eq!(config.resolve(false, false), Snap::Steps);
		assert_eq!(config.resolve(false, true), Snap::Fine);
		assert_eq!(config.resolve(true, false), Snap::Free);

		config.set_step(Tool::Move, 0.5);

		// World-grid mode aligns an off-grid entity (x = 0.37) to multiples of 0.5 m along X while keeping Y/Z intact.
		config.grid = SnapGrid::World;
		let start = Point::new(0.37, 0.23, 0.0);
		let p = placement(start);
		let grab = pixel_of(Point::new(0.37 + 0.5 * p.size, 0.23, 0.0));
		let drag = p.grab(&at(start), grab).unwrap();
		let target = pixel_of(Point::new(0.37 + 0.5 * p.size + 0.45, 0.23, 0.0));
		let moved = drag.transform_with(&p, target, Snap::Steps, config).unwrap().get_position();
		assert!((moved.x() - 1.0).abs() < 1e-4, "expected x snapped to 1.0 grid, got {moved:?}");
		assert!((moved.y() - 0.23).abs() < 1e-5, "y must stay unchanged: {moved:?}");

		// Plane drag (view-facing XY plane at center) in world-grid mode snaps X and Y to 0.5 m multiples while keeping Z intact.
		let plane_drag = p.grab(&at(start), [p.center.x, p.center.y]).unwrap();
		assert_eq!(plane_drag.part, Part::Center);
		let plane_target = pixel_of(Point::new(0.82, 0.63, 0.0));
		let plane_moved = plane_drag
			.transform_with(&p, plane_target, Snap::Steps, config)
			.unwrap()
			.get_position();
		assert!((plane_moved.x() - 1.0).abs() < 1e-3, "{plane_moved:?}");
		assert!((plane_moved.y() - 0.5).abs() < 1e-3, "{plane_moved:?}");
		assert!((plane_moved.z() - 0.0).abs() < 1e-5, "{plane_moved:?}");
	}
}
