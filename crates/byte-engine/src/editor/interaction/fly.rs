//! How the editor's own camera flies: the model viewer's movement, where held keys push the camera along its view and
//! it glides to a stop once they're released, a drag of the pointer turns it, a scroll sets how fast it flies, and an
//! Alt+scroll how wide it sees. Framing an entity glides the camera there on the curve a list's highlight slides
//! on, [`drawer::following`], until it arrives or keys steer it.
//!
//! These are pure functions of the camera's state and its input; the editor feeds them the keys and the drag, and
//! sends the transform [`Fly::step`] returns to the camera it switched the game window to.

use std::f32::consts::{FRAC_PI_2, PI};

use math::Degrees;

use crate::configuration::constants::up;
use crate::editor::views::drawer;
use crate::inspector::SelectionBounds;
use crate::math::{Point, Scale, UnitVector, Vector, direction_from_orientation};
use crate::rendering::Camera;
use crate::simulation::space::Transform;
use crate::ui::animation::Motion;

/// How fast held keys speed the camera up, in meters per second squared.
const ACCELERATION: f32 = 100.0;
/// How much one scroll step speeds the camera up, as a factor of its speed.
const SPEED_STEP: f32 = 1.25;
/// The slowest and fastest the camera flies, as factors of its starting speed.
const SPEED_RANGE: [f32; 2] = [1.0 / 64.0, 64.0];
/// How much one Alt+scroll step narrows or widens the camera's vertical field of view, in degrees.
const FOV_STEP: f32 = 5.0;
/// The narrowest and widest vertical field of view an Alt+scroll sets, in degrees.
const FOV_RANGE: [f32; 2] = [10.0, 120.0];
/// The share of its speed the camera keeps after a second without keys, so it glides to a stop at any frame rate.
const DAMPING: f32 = 0.01;
/// How far short of straight up or down a camera can look, in radians, so its view keeps a direction to call right.
const PITCH_MARGIN: f32 = 0.01;
/// The steepest a camera can look up or down, in radians.
const PITCH_LIMIT: f32 = FRAC_PI_2 - PITCH_MARGIN;
/// How many radii of its subject a camera stands from it when it frames it, as a preview does when it opens, which fits the subject in the default
/// field of view with a margin.
pub(crate) const FRAMING: f32 = 3.0;

/// The `Fly` struct is the editor camera's place and motion while it's flown, so each frame moves it on from the last.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Fly {
	position: Point,
	/// The view's turn about the vertical, from +Z toward +X, in radians.
	yaw: f32,
	/// The view's tilt above the horizon, in radians.
	pitch: f32,
	/// Meters per second, in the world.
	velocity: Vector,
	/// Where the camera glides to as it frames an entity, until it arrives there or keys steer it; see [`Self::glide`].
	destination: Option<Destination>,
}

/// The `Destination` struct is the view a glide of [`Fly`] ends at.
#[derive(Clone, Debug, PartialEq)]
struct Destination {
	position: Point,
	/// The yaw the short way around from the glide's start, so it may be past a full circle.
	yaw: f32,
	pitch: f32,
}

impl Fly {
	/// Starts flying from where `transform` places a camera, at rest, so the view doesn't jump when the editor's camera
	/// takes over from the game's.
	pub(crate) fn from_transform(transform: &Transform) -> Self {
		let direction = direction_from_orientation(transform.get_orientation());
		Self {
			position: transform.get_position(),
			yaw: direction.x().atan2(direction.z()),
			pitch: direction.y().clamp(-1.0, 1.0).asin().clamp(-PITCH_LIMIT, PITCH_LIMIT),
			velocity: Vector::new(0.0, 0.0, 0.0),
			destination: None,
		}
	}

	/// Turns the view by a pointer drag of `delta`, in normalized window coordinates: a drag across the whole window
	/// turns it a full circle, and one from bottom to top looks from straight down to straight up, as the model
	/// viewer's pointer does.
	pub(crate) fn turn(&mut self, delta: [f32; 2]) {
		// A drag takes the camera over from a glide, which framed the entity along the view it had.
		if delta != [0.0; 2] {
			self.destination = None;
		}
		self.yaw += delta[0] * PI;
		self.pitch = (self.pitch + delta[1] * FRAC_PI_2).clamp(-PITCH_LIMIT, PITCH_LIMIT);
	}

	/// Moves the camera on by `dt` seconds with `thrust` held, right, up, and forward along its view, each from -1 to
	/// 1, pushing `speed` times as hard as at the starting speed, and returns where it now is.
	pub(crate) fn step(&mut self, thrust: [f32; 3], speed: f32, dt: f32) -> Transform {
		if thrust != [0.0; 3] {
			self.destination = None;
		}
		if let Some(destination) = &self.destination {
			// Each axis and angle chases the destination on the selection's curve, so the camera lands with the list's
			// highlight.
			let motion = drawer::following();
			let (at, to) = (self.position, destination.position);
			let mut lanes = [
				(at.x(), to.x()),
				(at.y(), to.y()),
				(at.z(), to.z()),
				(self.yaw, destination.yaw),
				(self.pitch, destination.pitch),
			];
			for (at, to) in &mut lanes {
				motion.step(at, *to, dt);
			}
			let settled = lanes.iter().all(|(at, to)| motion.is_settled(at, *to));
			let [x, y, z, yaw, pitch] = lanes.map(|(at, to)| if settled { to } else { at });
			self.position = Point::new(x, y, z);
			(self.yaw, self.pitch) = (yaw, pitch);
			if settled {
				self.destination = None;
			}
			return self.transform();
		}
		let forward = heading(self.yaw, self.pitch);
		let right = rightward(forward);
		let up = forward.cross(right);
		let push = thrust[0] * right + thrust[1] * up + thrust[2] * forward.into_vector();
		self.velocity += push * ACCELERATION * speed * dt;
		self.velocity = self.velocity * DAMPING.powf(dt);
		self.position += self.velocity * dt;
		self.transform()
	}

	/// Moves the camera by `offset` without turning it, as when it follows an entity a gizmo drag carries, and returns
	/// where it now is.
	pub(crate) fn carry(&mut self, offset: Vector) -> Transform {
		self.position += offset;
		if let Some(destination) = &mut self.destination {
			destination.position += offset;
		}
		self.transform()
	}

	/// Where the camera is, looking along its view.
	pub(crate) fn transform(&self) -> Transform {
		Transform::new(self.position, Scale::identity(), heading(self.yaw, self.pitch).into())
	}

	/// The camera turned no way and moved until `target` sits `distance` meters ahead and `aside` meters right of the
	/// middle of the view, at rest, as when the editor looks at an entity someone found. See [`beside`].
	pub(crate) fn framing(&self, target: Point, distance: f32, aside: f32) -> Self {
		let forward = heading(self.yaw, self.pitch);
		Self {
			position: target - forward.into_vector() * distance - rightward(forward) * aside,
			velocity: Vector::new(0.0, 0.0, 0.0),
			destination: None,
			..self.clone()
		}
	}

	/// Sends the camera gliding from rest to where `to` stands, and turning to look as it does, as when the editor frames
	/// an entity someone found. Each [`Self::step`] moves it on until it arrives, or until keys or a drag steer it.
	pub(crate) fn glide(&mut self, to: &Self) {
		self.velocity = Vector::new(0.0, 0.0, 0.0);
		let turn = (to.yaw - self.yaw + PI).rem_euclid(2.0 * PI) - PI;
		self.destination = Some(Destination {
			position: to.position,
			yaw: self.yaw + turn,
			pitch: to.pitch,
		});
	}

	/// Whether the camera is still gliding, so the editor knows to keep moving it.
	pub(crate) fn moving(&self) -> bool {
		self.destination.is_some() || self.velocity.dot(self.velocity) > 1e-6
	}
}

/// The speed one scroll of `delta` from `speed` sets: faster for a scroll up, `delta` above zero, or slower for a scroll
/// down, one step per scroll, so a trackpad and a wheel change it alike. The editor keeps the speed apart from any one
/// flight, and passes it to [`Fly::step`].
pub(crate) fn throttle(speed: f32, delta: f32) -> f32 {
	let factor = if delta > 0.0 { SPEED_STEP } else { 1.0 / SPEED_STEP };
	(speed * factor).clamp(SPEED_RANGE[0], SPEED_RANGE[1])
}

/// The vertical field of view one Alt+scroll of `delta` from `fov` sets: narrower for a scroll up, `delta` above zero,
/// so the view zooms in as a scroll over a texture does, or wider for a scroll down, one step per scroll.
pub(crate) fn widen(fov: Degrees, delta: f32) -> Degrees {
	let step = if delta > 0.0 { -FOV_STEP } else { FOV_STEP };
	Degrees::new((fov.value() + step).clamp(FOV_RANGE[0], FOV_RANGE[1]))
}

/// The direction a camera turned `yaw` about the vertical, from +Z toward +X, and tilted `pitch` above the horizon
/// looks along, both in radians.
pub(crate) fn heading(yaw: f32, pitch: f32) -> UnitVector {
	Vector::new(yaw.sin() * pitch.cos(), pitch.sin(), yaw.cos() * pitch.cos())
		.normalized()
		.expect("A direction from angles has unit length.")
}

/// The direction to the right of a view along `forward`, level with the horizon.
fn rightward(forward: UnitVector) -> Vector {
	// Up across a view that tilts is shorter than a unit, so it's scaled back to one, and keys push alike at any tilt.
	up().cross(forward.into_vector())
		.normalized()
		.expect("The camera stops short of looking straight up or down.")
		.into_vector()
}

/// How far to stand from a round subject that fits a whole `window`, its width and height, from `distance`, and how far
/// right of the view's middle to keep it, both in meters, so it sits in the middle of `room` instead, and all of it
/// shows there: the left and right edges of the part of the window that panels leave open. `fov` is the camera's
/// vertical field of view.
///
/// Next, pass both to [`Fly::framing`].
pub(crate) fn beside(room: [f32; 2], window: [f32; 2], fov: Degrees, distance: f32) -> (f32, f32) {
	let [width, height] = window;
	let half_fov = fov.to_radians().value() * 0.5;
	// The room's edges, and how wide it is, as meters to the right for each meter ahead.
	let [left, right] = room.map(|edge| (edge * 2.0 - width) / height.max(1.0) * half_fov.tan());
	let open = (right - left).max(f32::EPSILON);
	// A view stretches what's away from its middle, so a sphere in a room off to a side covers more of the window. The
	// farther edge of the room is the one it would cross: `hypot` turns the meters to it across the view into the
	// shortest way to it. The camera stands up to four times as far, so a window with hardly any room doesn't send it
	// away.
	let clear = half_fov.sin() * 2.0 * left.abs().max(right.abs()).hypot(1.0) / open;
	let distance = distance * clear.clamp(1.0, 4.0);
	(distance, (left + right) * 0.5 * distance)
}

/// The box of an entity that draws no mesh, such as a light, for [`subject`]: as large as a person or a crate, so the
/// camera stands a few meters from one of scale 1.
pub(crate) const POINT: SelectionBounds = SelectionBounds {
	center: [0.0; 3],
	half_extents: [0.77; 3],
};

/// Returns the middle and the radius of the sphere around `boxes`, each in the space of the transform beside it, or
/// `None` without any. One box keeps its own orientation, and more share the smallest upright box around their corners.
///
/// Next, pass the radius to [`fitting`].
pub(crate) fn subject(boxes: &[(&Transform, SelectionBounds)]) -> Option<(Point, f32)> {
	let corner = |transform: &Transform, bounds: &SelectionBounds, side: [f32; 3]| {
		let [x, y, z] = std::array::from_fn(|axis| bounds.center[axis] + bounds.half_extents[axis] * side[axis]);
		transform
			.compose(&Transform::from_position(Point::new(x, y, z)))
			.get_position()
	};
	let (center, half) = if let [(transform, bounds)] = boxes {
		let scale = transform.scale().to_array();
		let half: [f32; 3] = std::array::from_fn(|axis| bounds.half_extents[axis] * scale[axis]);
		(corner(transform, bounds, [0.0; 3]), half)
	} else {
		let corners = boxes.iter().flat_map(|(transform, bounds)| {
			(0..8).map(move |index| {
				let side = [1, 2, 4].map(|bit| if index & bit == 0 { -1.0 } else { 1.0 });
				let corner = corner(transform, bounds, side);
				[corner.x(), corner.y(), corner.z()]
			})
		});
		let around = SelectionBounds::around(corners)?;
		let [x, y, z] = around.center;
		(Point::new(x, y, z), around.half_extents)
	};
	Some((center, half.iter().map(|half| half * half).sum::<f32>().sqrt()))
}

/// How far to stand from the middle of a sphere of `radius` so that all of it shows with a margin in a window `fov` tall:
/// [`FRAMING`] radii in the default field of view, and closer in a wider one.
///
/// Next, pass it to [`beside`].
pub(crate) fn fitting(radius: f32, fov: Degrees) -> f32 {
	let half = |fov: Degrees| (fov.to_radians().value() * 0.5).sin();
	radius * FRAMING * half(Camera::new().vertical_fov()) / half(fov)
}

/// The speed the camera settles at while a key is held, in meters per second, when flown at `speed` times its starting
/// speed.
pub(crate) fn top_speed(speed: f32) -> f32 {
	// Where a second's push makes up for what the damping takes of it.
	ACCELERATION * speed / -DAMPING.ln()
}

#[cfg(test)]
mod tests {
	use super::*;
	use crate::math::orientation_from_direction;

	fn looking(direction: Vector) -> Transform {
		let direction = direction.normalized().unwrap();
		Transform::new(
			Point::new(1.0, 2.0, 3.0),
			Scale::identity(),
			orientation_from_direction(direction),
		)
	}

	fn view(transform: &Transform) -> Vector {
		direction_from_orientation(transform.get_orientation()).into_vector()
	}

	#[test]
	fn framing_puts_the_target_ahead_in_the_middle_of_the_view() {
		let start = looking(Vector::new(1.0, -0.5, 1.0));
		let target = Point::new(10.0, 0.0, -4.0);
		let framed = Fly::from_transform(&start).framing(target, 5.0, 0.0);
		let shown = framed.transform();
		assert!((view(&shown) - view(&start)).length() < 1e-4, "it keeps its heading");
		let ahead = target - shown.get_position();
		assert!((ahead.length() - 5.0).abs() < 1e-4, "it stands the distance off: {ahead:?}");
		assert!(
			(ahead.normalized().unwrap() - view(&shown)).length() < 1e-4,
			"the target is straight ahead"
		);
		assert!(!framed.moving(), "it arrives at rest");
	}

	#[test]
	fn a_subject_framed_beside_panels_sits_in_the_middle_of_the_room_they_leave() {
		let start = looking(Vector::new(1.0, -0.5, 1.0));
		let target = Point::new(10.0, 0.0, -4.0);
		let fov = Degrees::new(45.0);
		// Where the target shows across a window, in layout units from its left edge, and how far ahead it is.
		let shown = |room: [f32; 2], window: [f32; 2]| {
			let (distance, aside) = beside(room, window, fov, 5.0);
			let camera = Fly::from_transform(&start).framing(target, distance, aside).transform();
			let offset = target - camera.get_position();
			let forward = direction_from_orientation(camera.get_orientation());
			let ahead = offset.dot(forward.into_vector());
			let right = offset.dot(rightward(forward));
			let across = right / (ahead * (fov.to_radians().value() * 0.5).tan());
			(window[0] * 0.5 + across * window[1] * 0.5, ahead)
		};
		let (x, ahead) = shown([560.0, 1600.0], [1600.0, 900.0]);
		assert!((x - 1080.0).abs() < 0.1, "it sits in the middle of the room: {x}");
		assert!(
			(ahead - 5.0).abs() < 1e-3,
			"a room wider than the window is tall fits it from as close"
		);
		let (x, ahead) = shown([560.0, 800.0], [800.0, 450.0]);
		assert!((x - 680.0).abs() < 0.1, "a narrow room too: {x}");
		assert!(ahead > 5.0, "it's seen from farther, so it fits: {ahead}");

		// A sphere that fits the whole window from 5 meters shows whole in the room too, though a view stretches what's
		// off to a side.
		let half = fov.to_radians().value() * 0.5;
		let radius = 5.0 * half.sin();
		for (room, window) in [
			([560.0, 800.0], [800.0, 450.0]),
			([356.0, 1000.0], [1000.0, 562.0]),
			([300.0, 1100.0], [1100.0, 1000.0]),
		] {
			let (distance, aside) = beside(room, window, fov, 5.0);
			let middle = aside.atan2(distance);
			let reach = (radius / distance.hypot(aside)).asin();
			let [left, right] =
				[middle - reach, middle + reach].map(|angle| window[0] * 0.5 + angle.tan() / half.tan() * window[1] * 0.5);
			assert!(
				left >= room[0] - 0.1 && right <= room[1] + 0.1,
				"it spans {left} to {right} in {room:?}"
			);
		}
	}

	#[test]
	fn a_framing_glide_keeps_pace_with_the_scene_lists_highlight_and_lands_with_it() {
		use crate::simulation::time::MediaTime;
		use crate::ui::Animation;

		let start = looking(Vector::new(0.0, 0.0, 1.0));
		let mut fly = Fly::from_transform(&start);
		let framed = fly.framing(Point::new(1.0, 2.0, 103.0), 5.0, 0.0);
		fly.glide(&framed);
		// A highlight sliding a whole list's height on the curve the list's highlight slides on.
		let mut highlight = Animation::new(0.0, drawer::following());
		highlight.set_target(400.0);
		let way = (framed.transform().get_position() - start.get_position()).length();
		for _ in 0..60 {
			let dt = 1.0 / 120.0;
			let shown = fly.step([0.0; 3], 1.0, dt);
			let slid = highlight.step(MediaTime::from_seconds_f32(dt)) / 400.0;
			let left = (framed.transform().get_position() - shown.get_position()).length() / way;
			assert!(
				(left - (1.0 - slid)).abs() < 1e-3,
				"the camera has as much of its way left as the highlight: {left} against {}",
				1.0 - slid
			);
		}
		assert!(
			!fly.moving() && highlight.is_settled(),
			"both have landed within half a second"
		);
		assert!((fly.transform().get_position() - framed.transform().get_position()).length() < 1e-5);
		assert!(
			(view(&fly.transform()) - view(&start)).length() < 1e-4,
			"it keeps its heading"
		);
	}

	#[test]
	fn held_keys_take_the_camera_over_from_a_glide() {
		let start = looking(Vector::new(0.0, 0.0, 1.0));
		let mut fly = Fly::from_transform(&start);
		fly.glide(&fly.framing(Point::new(0.0, 0.0, 100.0), 5.0, 0.0));
		fly.step([1.0, 0.0, 0.0], 1.0, 0.01);
		let steered = fly.step([0.0; 3], 1.0, 0.5).get_position();
		assert!(
			steered.z() - start.get_position().z() < 1.0,
			"it stops heading for the entity"
		);
	}

	#[test]
	fn what_is_framed_fits_the_view_whole() {
		// A mesh standing on its origin, two meters tall, on an entity scaled twice over.
		let placed = Transform::new(
			Point::new(5.0, 0.0, 0.0),
			Scale::new(2.0, 2.0, 2.0),
			looking(Vector::new(0.0, 0.0, 1.0)).get_orientation(),
		);
		let person = SelectionBounds {
			center: [0.0, 1.0, 0.0],
			half_extents: [0.5, 1.0, 0.5],
		};
		let (center, radius) = subject(&[(&placed, person)]).unwrap();
		assert!(
			(center - Point::new(5.0, 2.0, 0.0)).length() < 1e-4,
			"its middle, scaled: {center:?}"
		);
		assert!(
			(radius - 1.5f32.sqrt() * 2.0).abs() < 1e-4,
			"its corners are on the sphere: {radius}"
		);

		// Two of them: the sphere reaches the far corners of both.
		let other = Transform::from_position(Point::new(-5.0, 0.0, 0.0));
		let (center, radius) = subject(&[(&placed, person), (&other, person)]).unwrap();
		for corner in [Point::new(6.0, 4.0, 1.0), Point::new(-5.5, 0.0, -0.5)] {
			assert!(
				(corner - center).length() <= radius + 1e-4,
				"{corner:?} is outside {radius} of {center:?}"
			);
		}
		assert!(subject(&[]).is_none());

		// The view's cone, as narrow or wide as it's set, holds the whole sphere.
		for fov in [10.0, 45.0, 120.0] {
			let fov = Degrees::new(fov);
			let sphere = (radius / fitting(radius, fov)).asin();
			assert!(sphere < fov.to_radians().value() * 0.5, "{fov:?} cuts it off");
		}
	}

	#[test]
	fn a_glide_to_another_view_turns_the_short_way_and_lands_on_it() {
		let mut fly = Fly::from_transform(&looking(Vector::new(0.1, 0.0, -1.0)));
		let view_there = looking(Vector::new(-0.1, 0.5, -1.0));
		let there = Fly::from_transform(&Transform::new(
			Point::new(9.0, 8.0, 7.0),
			Scale::identity(),
			view_there.get_orientation(),
		));
		fly.glide(&there);
		for _ in 0..120 {
			let shown = view(&fly.step([0.0; 3], 1.0, 1.0 / 120.0));
			assert!(shown.z() < -0.5, "it never looks away: {shown:?}");
		}
		assert!(!fly.moving());
		let landed = fly.transform();
		assert!((landed.get_position() - there.transform().get_position()).length() < 1e-4);
		assert!((view(&landed) - view(&view_there)).length() < 1e-4);
	}

	#[test]
	fn a_held_key_flies_at_the_speed_shown() {
		let mut fly = Fly::from_transform(&looking(Vector::new(0.0, 0.0, 1.0)));
		for _ in 0..1200 {
			fly.step([0.0, 0.0, 1.0], 2.0, 1.0 / 240.0);
		}
		let before = fly.transform().get_position();
		for _ in 0..240 {
			fly.step([0.0, 0.0, 1.0], 2.0, 1.0 / 240.0);
		}
		let flown = (fly.transform().get_position() - before).length();
		assert!(
			(flown / top_speed(2.0) - 1.0).abs() < 0.02,
			"{flown} against {}",
			top_speed(2.0)
		);
	}

	#[test]
	fn held_keys_push_along_the_view_and_the_camera_glides_to_a_stop() {
		let mut fly = Fly::from_transform(&looking(Vector::new(1.0, 0.0, 0.0)));
		let start = fly.transform().get_position();
		for _ in 0..10 {
			fly.step([0.0, 0.0, 1.0], 1.0, 1.0 / 60.0);
		}
		let pushed = fly.transform().get_position() - start;
		assert!(
			pushed.x() > 0.0 && pushed.y().abs() < 1e-4 && pushed.z().abs() < 1e-4,
			"forward is the view: {pushed:?}"
		);
		for _ in 0..600 {
			fly.step([0.0; 3], 1.0, 1.0 / 60.0);
		}
		assert!(!fly.moving(), "released keys let the camera stop");
	}

	#[test]
	fn a_scroll_up_flies_faster_and_a_scroll_down_slower() {
		let distance = |scrolls: f32| {
			let speed = (0..scrolls.abs() as usize).fold(1.0, |speed, _| throttle(speed, scrolls));
			let mut fly = Fly::from_transform(&looking(Vector::new(0.0, 0.0, 1.0)));
			let start = fly.transform().get_position();
			fly.step([0.0, 0.0, 1.0], speed, 0.1);
			(fly.transform().get_position() - start).length()
		};
		assert!(distance(3.0) > distance(0.0) && distance(0.0) > distance(-3.0));
		assert_eq!(distance(1000.0), distance(100.0), "the speed stops at its fastest");
	}

	#[test]
	fn an_alt_scroll_up_narrows_the_view_and_down_widens_it_within_its_range() {
		let fov = Degrees::new(45.0);
		assert!(widen(fov, 1.0) < fov && widen(fov, -1.0) > fov);
		let widest = (0..100).fold(fov, |fov, _| widen(fov, -1.0));
		assert_eq!(widest, Degrees::new(FOV_RANGE[1]));
	}

	#[test]
	fn a_drag_turns_the_view_and_stops_short_of_straight_up() {
		let mut fly = Fly::from_transform(&looking(Vector::new(0.0, 0.0, 1.0)));
		fly.turn([0.5, 0.0]);
		let turned = view(&fly.transform());
		assert!(
			(turned - Vector::new(1.0, 0.0, 0.0)).length() < 1e-4,
			"half a window turns a quarter: {turned:?}"
		);
		fly.turn([0.0, 5.0]);
		let up = view(&fly.transform());
		assert!(up.y() < 1.0 && up.y() > 0.99, "the view stops short of straight up: {up:?}");
	}
}
