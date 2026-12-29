//! Moving the selection with G and turning it with R, as Blender does: it follows the pointer with no button held until
//! a click or Enter keeps the change, or Escape or a right click drops it.
//!
//! A grab is a gizmo [`Drag`] that starts at the gizmo's center wherever the pointer is, so it shares the gizmo's
//! math and snapping. This module holds what a grab adds to one: where the pointer went, and the amount typed. The
//! rules are specified in [Moving and rotating with the keyboard](/docs/reference/editor/keyboard-transform).

use crate::core::handle::Handle;
use crate::editor::interaction::gizmo::{Drag, Part, Tool};
use crate::math::{Point, Scale, Vector};
use crate::simulation::space::Transform;

/// The `Dragging` struct is the entities a gizmo drag or a grab changes, from its start until it ends.
pub(crate) struct Dragging {
	/// Every entity participating in the drag and its transform when the drag started.
	pub(crate) targets: Vec<(Handle, Transform)>,
	pub(crate) drag: Drag,
	/// What G or R started, or `None` for a gizmo part held with the pointer's button.
	pub(crate) grab: Option<Grab>,
	/// Whether the drag started with Alt held to duplicate in place (suppresses Alt camera-carry during this drag).
	pub(crate) duplicated: bool,
}

/// Applies the transform change of the shared pivot (`pivot_start` -> `pivot_now`) to one entity's `start` transform.
///
/// For a single selected entity, returns `pivot_now` directly so single-selection behavior is exact. For multiple
/// entities, moves by the pivot's offset, orbits and turns around the pivot's center, and scales positions and scales
/// relative to the pivot.
pub(crate) fn apply_pivot_transform(
	pivot_start: &Transform,
	pivot_now: &Transform,
	start: &Transform,
	multi: bool,
) -> Transform {
	if !multi {
		return pivot_now.clone();
	}
	let origin = pivot_start.get_position();
	let offset = pivot_now.get_position() - origin;
	let turn = pivot_now.get_orientation().compose(pivot_start.get_orientation().inverse());
	let factor = pivot_now.scale().to_array();
	let rel = start.get_position() - origin;
	let scaled_rel = Vector::<crate::math::WorldSpace>::new(rel.x() * factor[0], rel.y() * factor[1], rel.z() * factor[2]);
	let rotated_rel = turn.rotate_vector(scaled_rel);
	let position = Point::new(
		origin.x() + offset.x() + rotated_rel.x(),
		origin.y() + offset.y() + rotated_rel.y(),
		origin.z() + offset.z() + rotated_rel.z(),
	);
	let start_scale = start.scale().to_array();
	let scale = Scale::new(
		start_scale[0] * factor[0],
		start_scale[1] * factor[1],
		start_scale[2] * factor[2],
	);
	let orientation = turn.compose(start.get_orientation());
	Transform::new(position, scale, orientation)
}

/// The `Grab` struct is what a move started with G or a turn started with R keeps besides its [`Drag`].
pub(crate) struct Grab {
	/// The pixel the pointer was at when the grab started, which a move measures the pointer's motion from.
	from: [f32; 2],
	/// The pixel its drag starts at: the selection's origin, so the entity doesn't jump to the pointer.
	pub(crate) center: [f32; 2],
	/// The pixel the pointer was at last.
	last: [f32; 2],
	/// How far the pointer went around the selection's origin, in radians clockwise on screen, over any number of turns.
	pub(crate) swept: f32,
	/// The amount typed so far, which replaces the pointer's while there is one.
	typed: String,
}

impl Grab {
	pub(crate) fn new(from: [f32; 2], center: [f32; 2]) -> Self {
		Self {
			from,
			center,
			last: from,
			swept: 0.0,
			typed: String::new(),
		}
	}

	/// Follows the pointer to `pointer`, while the selection's origin shows at `center`.
	pub(crate) fn follow(&mut self, pointer: [f32; 2], center: [f32; 2]) {
		let [[ax, ay], [bx, by]] = [self.last, pointer].map(|at| [at[0] - center[0], at[1] - center[1]]);
		self.swept += (ax * by - ay * bx).atan2(ax * bx + ay * by);
		self.last = pointer;
	}

	/// The pixel a move's drag is at, as far from its center as the pointer is from where it started.
	pub(crate) fn pixel(&self) -> [f32; 2] {
		[0, 1].map(|lane| self.center[lane] + self.last[lane] - self.from[lane])
	}

	/// Adds `character` to the typed amount, and returns whether it's part of one. A minus turns the amount around
	/// wherever it's typed, so it can come last.
	pub(crate) fn type_character(&mut self, character: char) -> bool {
		match character {
			'0'..='9' => self.typed.push(character),
			'.' if !self.typed.contains('.') => self.typed.push(character),
			'-' if self.typed.starts_with('-') => {
				self.typed.remove(0);
			}
			'-' => self.typed.insert(0, character),
			_ => return false,
		}
		true
	}

	/// Erases the last character typed. With none left, the pointer sets the amount again.
	pub(crate) fn erase(&mut self) {
		self.typed.pop();
	}

	/// The typed amount, in meters or degrees, or `None` while the pointer sets it. One that isn't a number yet, such as
	/// a lone minus, is zero.
	pub(crate) fn amount(&self) -> Option<f32> {
		(!self.typed.is_empty()).then(|| self.typed.parse().unwrap_or(0.0))
	}

	/// What the grab does, as the shell says it, such as `Move 1.25 m along X`, `Rotate 45.0° around Y`, or
	/// `Scale 1.50× along X`. `amount` is in meters, degrees, or scale factor, and the axes are the entity's own when
	/// `local`.
	pub(crate) fn label(&self, tool: Tool, part: Part, local: bool, amount: f32) -> String {
		let (verb, unit, along, decimals) = match tool {
			Tool::Rotate => ("Rotate", "°", "around", 1),
			Tool::Move => ("Move", " m", "along", 2),
			Tool::Scale => ("Scale", "×", "along", 2),
		};
		let typed = !self.typed.is_empty();
		let amount = if typed {
			self.typed.clone()
		} else {
			format!("{amount:.decimals$}")
		};
		let axes = match part {
			Part::AxisX | Part::RingX => "X",
			Part::AxisY | Part::RingY => "Y",
			Part::AxisZ | Part::RingZ => "Z",
			Part::PlaneX => "Y and Z",
			Part::PlaneY => "X and Z",
			Part::PlaneZ => "X and Y",
			// A typed move distance needs a direction (X); a typed scale scales uniformly.
			Part::Center if typed && tool == Tool::Move => "X",
			Part::Center | Part::RingView => return format!("{verb} {amount}{unit}"),
		};
		let local = if local && tool != Tool::Scale { "local " } else { "" };
		format!("{verb} {amount}{unit} {along} {local}{axes}")
	}
}

/// What locking a grab of `tool` to `asked` does while it's locked to `part`, along the entity's own axes when
/// `local`, with toolbar default `base_local`: the part it drags next, and whether along the entity's own axes.
/// For Move and Rotate, asking again toggles between `base_local` and its opposite, then back to `free`.
/// For Scale (which always scales along local axes), asking again unlocks back to `free`.
pub(crate) fn next_lock(
	tool: Tool,
	part: Part,
	local: bool,
	asked: Part,
	free: Part,
	base_local: bool,
) -> (Part, bool) {
	if tool == Tool::Scale {
		return if part == asked { (free, base_local) } else { (asked, base_local) };
	}
	match (part == asked, local == base_local) {
		(false, _) => (asked, base_local),
		(true, true) => (asked, !base_local),
		(true, false) => (free, base_local),
	}
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn a_typed_amount_takes_one_point_and_a_minus_anywhere() {
		let mut grab = Grab::new([0.0; 2], [0.0; 2]);
		assert_eq!(grab.amount(), None, "the pointer sets the amount until one is typed");
		for character in "1.5".chars() {
			assert!(grab.type_character(character));
		}
		assert!(!grab.type_character('.') && !grab.type_character('g'));
		assert_eq!(grab.amount(), Some(1.5));
		grab.type_character('-');
		assert_eq!(grab.amount(), Some(-1.5));
		grab.type_character('-');
		assert_eq!(grab.amount(), Some(1.5));
		for _ in 0..3 {
			grab.erase();
		}
		assert_eq!(grab.amount(), None);
		grab.type_character('-');
		assert_eq!(grab.amount(), Some(0.0), "a lone minus is no amount yet");
	}

	#[test]
	fn a_lock_goes_from_the_worlds_axis_to_the_entitys_to_none() {
		let world = next_lock(Tool::Move, Part::Center, false, Part::AxisX, Part::Center, false);
		assert_eq!(world, (Part::AxisX, false));
		let own = next_lock(Tool::Move, world.0, world.1, Part::AxisX, Part::Center, false);
		assert_eq!(own, (Part::AxisX, true));
		assert_eq!(
			next_lock(Tool::Move, own.0, own.1, Part::AxisX, Part::Center, false),
			(Part::Center, false)
		);
		assert_eq!(
			next_lock(Tool::Move, own.0, own.1, Part::PlaneY, Part::Center, false),
			(Part::PlaneY, false),
			"another key starts over"
		);
		// Starting from toolbar Local space goes Local -> World -> unlocked Local.
		let local_first = next_lock(Tool::Move, Part::Center, true, Part::AxisX, Part::Center, true);
		assert_eq!(local_first, (Part::AxisX, true));
		let world_second = next_lock(Tool::Move, local_first.0, local_first.1, Part::AxisX, Part::Center, true);
		assert_eq!(world_second, (Part::AxisX, false));
		assert_eq!(
			next_lock(Tool::Move, world_second.0, world_second.1, Part::AxisX, Part::Center, true),
			(Part::Center, true)
		);
		// Scale always uses local axes, so pressing the same axis twice unlocks immediately.
		let scale_x = next_lock(Tool::Scale, Part::Center, false, Part::AxisX, Part::Center, false);
		assert_eq!(scale_x, (Part::AxisX, false));
		assert_eq!(
			next_lock(Tool::Scale, scale_x.0, scale_x.1, Part::AxisX, Part::Center, false),
			(Part::Center, false)
		);
	}

	#[test]
	fn the_pointer_sweeps_past_half_a_turn_without_starting_over() {
		let mut grab = Grab::new([10.0, 0.0], [0.0; 2]);
		// Three quarters of a turn clockwise on screen, where y points down, in steps of an eighth.
		for step in 1..=6 {
			let (sin, cos) = (step as f32 * std::f32::consts::FRAC_PI_4).sin_cos();
			grab.follow([10.0 * cos, 10.0 * sin], [0.0; 2]);
		}
		assert!((grab.swept.to_degrees() - 270.0).abs() < 1e-2, "{}", grab.swept.to_degrees());
	}

	#[test]
	fn pivot_transform_moves_orbits_and_scales_multiple_entities_around_their_centroid() {
		use crate::math::{Orientation, Radians, UnitVector};

		let pivot_start = Transform::from_position(Point::new(0.0, 0.0, 0.0));
		let entity_start = Transform::from_position(Point::new(2.0, 0.0, 0.0));

		// Move: offsets each entity by the pivot delta.
		let moved_pivot = Transform::from_position(Point::new(1.0, 2.0, 3.0));
		let moved = apply_pivot_transform(&pivot_start, &moved_pivot, &entity_start, true);
		assert_eq!(moved.get_position(), Point::new(3.0, 2.0, 3.0));

		// Rotate 90° around Y: entity at (2, 0, 0) orbits around (0, 0, 0) to (0, 0, -2) (or +2 depending on handedness)
		// and keeps its distance of 2 m from the pivot.
		let turn = Orientation::try_from_axis_angle(
			UnitVector::<crate::math::WorldSpace>::y_axis(),
			Radians::new(std::f32::consts::FRAC_PI_2),
		)
		.unwrap();
		let rotated_pivot = Transform::new(Point::new(0.0, 0.0, 0.0), Scale::identity(), turn);
		let rotated = apply_pivot_transform(&pivot_start, &rotated_pivot, &entity_start, true);
		assert!(rotated.get_position().x().abs() < 1e-4);
		assert!((rotated.get_position().z().abs() - 2.0).abs() < 1e-4);

		// Scale by (2, 1, 1): entity at (2, 0, 0) moves to (4, 0, 0) and doubles X scale.
		let scaled_pivot = Transform::new(
			Point::new(0.0, 0.0, 0.0),
			Scale::new(2.0, 1.0, 1.0),
			Orientation::identity(),
		);
		let scaled = apply_pivot_transform(&pivot_start, &scaled_pivot, &entity_start, true);
		assert_eq!(scaled.get_position(), Point::new(4.0, 0.0, 0.0));
		assert_eq!(scaled.scale(), Scale::new(2.0, 1.0, 1.0));
	}
}
