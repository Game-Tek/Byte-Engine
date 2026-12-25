//! Animations a component owns and runs on its elements.
//!
//! An [`Animation`] is a value your component moves over time: where it's headed, where it stands, and how each of
//! its numbers moves, as a [`Motion`] such as a [`Easing`], a [`Spring`], or a [`Smoothing`] decides. All of that
//! state lives in the animation, which the component owns directly or through a handle, so an animation lives exactly
//! as long as the component that owns it, and a motion you interrupt continues from where it stood.
//!
//! Run one on a container with [`crate::ui::EvaluationContext::animation`], which serves each frame's [`Values`] to
//! callbacks that write whichever properties they drive. For motion a loop heads somewhere new as things change, or
//! that drives several elements, hand it to the engine with [`crate::ui::EvaluationContext::animation`] and keep the
//! [`crate::ui::AnimationHandle`] it returns.

use smallvec::SmallVec;
use utils::RGBA;

use crate::{simulation::time::MediaTime, ui::flow::Offset, ui::flow::Size};

/// The longest step a spring takes in one frame, in seconds, so a motion doesn't jump ahead after a stalled frame.
const MAX_SPRING_STEP: f32 = 1.0 / 30.0;
/// How close to its target a lane must stand, and how slowly a spring must move, to count as settled.
const SETTLE_EPSILON: f32 = 0.001;

/// The `Animatable` trait lets a value be animated: it splits the value into lanes, numbers that each move on their
/// own, and joins lanes back into a value.
///
/// Implement it for a value of your own, such as a pose with several parts, to animate all of it with one
/// [`Animation`] while a spring keeps a speed for each part.
pub trait Animatable: Copy + PartialEq {
	/// How many numbers the value has.
	const LANES: usize;
	/// Returns the number at `index`, below [`Self::LANES`].
	fn lane(&self, index: usize) -> f32;
	/// Builds a value from its numbers, which `lane` returns by index.
	fn from_lanes(lane: impl Fn(usize) -> f32) -> Self;
}

impl Animatable for f32 {
	const LANES: usize = 1;

	fn lane(&self, _: usize) -> f32 {
		*self
	}

	fn from_lanes(lane: impl Fn(usize) -> f32) -> Self {
		lane(0)
	}
}

impl<const N: usize> Animatable for [f32; N] {
	const LANES: usize = N;

	fn lane(&self, index: usize) -> f32 {
		self[index]
	}

	fn from_lanes(lane: impl Fn(usize) -> f32) -> Self {
		std::array::from_fn(lane)
	}
}

impl Animatable for Size {
	const LANES: usize = 2;

	fn lane(&self, index: usize) -> f32 {
		[self.x(), self.y()][index]
	}

	fn from_lanes(lane: impl Fn(usize) -> f32) -> Self {
		Size::new(lane(0), lane(1))
	}
}

impl Animatable for Offset {
	const LANES: usize = 2;

	fn lane(&self, index: usize) -> f32 {
		[self.x(), self.y()][index]
	}

	fn from_lanes(lane: impl Fn(usize) -> f32) -> Self {
		Offset::new(lane(0), lane(1))
	}
}

impl Animatable for RGBA {
	const LANES: usize = 4;

	fn lane(&self, index: usize) -> f32 {
		[self.r, self.g, self.b, self.a][index]
	}

	fn from_lanes(lane: impl Fn(usize) -> f32) -> Self {
		RGBA::new(lane(0), lane(1), lane(2), lane(3))
	}
}

/// A pair animates the lanes of its first value, then those of its second.
impl<A: Animatable, B: Animatable> Animatable for (A, B) {
	const LANES: usize = A::LANES + B::LANES;

	fn lane(&self, index: usize) -> f32 {
		if index < A::LANES {
			self.0.lane(index)
		} else {
			self.1.lane(index - A::LANES)
		}
	}

	fn from_lanes(lane: impl Fn(usize) -> f32) -> Self {
		(A::from_lanes(&lane), B::from_lanes(|index| lane(index + A::LANES)))
	}
}

/// The `Motion` trait describes how one lane of an [`Animation`] moves toward its target, such as along a [`Easing`] or
/// as a [`Spring`].
///
/// A motion is only a description; [`Self::State`] holds what one lane needs to move, so one motion serves every lane.
/// Implement it for a motion of your own and use it with [`Animation::new`].
pub trait Motion: Clone {
	/// What one lane keeps between frames, such as its value and speed.
	type State: Copy;
	/// A lane at rest at `value`.
	fn rest(&self, value: f32) -> Self::State;
	/// Where the lane stands.
	fn value(state: &Self::State) -> f32;
	/// Starts the lane toward `target` from where it stands, keeping what carries over, such as a spring's speed.
	fn retarget(&self, state: &mut Self::State, target: f32);
	/// Moves the lane toward `target` by `seconds`.
	fn step(&self, state: &mut Self::State, target: f32, seconds: f32);
	/// Whether the lane has reached `target` and stopped.
	fn is_settled(&self, state: &Self::State, target: f32) -> bool;
}

/// The shape of a curve: progress from 0 to 1 in, eased progress out, given the curve's parameter.
type Shape = fn(f32, f32) -> f32;

/// The `Easing` struct moves each lane from where it stood when its target last changed to the target, over a fixed
/// duration, along an easing shape. Get one from [`ease_out`], [`emphasized_out`], or the other easing functions.
#[derive(Debug, Clone, Copy)]
pub struct Easing {
	duration: f32,
	shape: Shape,
	/// A value the shape takes, such as [`back_out`]'s overshoot.
	parameter: f32,
}

/// One lane moving along a [`Easing`].
#[derive(Debug, Clone, Copy)]
pub struct EasingState {
	from: f32,
	value: f32,
	elapsed: f32,
}

impl Easing {
	fn new(duration: f32, shape: Shape, parameter: f32) -> Self {
		Self {
			duration: if duration.is_finite() && duration > 0.0 { duration } else { 0.0 },
			shape,
			parameter: if parameter.is_finite() { parameter } else { 0.0 },
		}
	}

	fn progress(&self, elapsed: f32) -> f32 {
		if self.duration == 0.0 {
			1.0
		} else {
			(elapsed / self.duration).clamp(0.0, 1.0)
		}
	}
}

impl Motion for Easing {
	type State = EasingState;

	fn rest(&self, value: f32) -> EasingState {
		EasingState {
			from: value,
			value,
			elapsed: f32::INFINITY,
		}
	}

	fn value(state: &EasingState) -> f32 {
		state.value
	}

	fn retarget(&self, state: &mut EasingState, target: f32) {
		// A lane already at its target stays at rest, so a new motion or target doesn't make it wait out a duration.
		*state = if (state.value - target).abs() <= SETTLE_EPSILON {
			self.rest(target)
		} else {
			EasingState {
				from: state.value,
				value: state.value,
				elapsed: 0.0,
			}
		};
	}

	fn step(&self, state: &mut EasingState, target: f32, seconds: f32) {
		state.elapsed += seconds.max(0.0);
		let eased = (self.shape)(self.progress(state.elapsed), self.parameter);
		state.value = state.from + (target - state.from) * eased;
	}

	fn is_settled(&self, state: &EasingState, target: f32) -> bool {
		// A zero duration has passed before its first step, so the lane must also stand at its target.
		state.elapsed >= self.duration && (state.value - target).abs() <= SETTLE_EPSILON
	}
}

fn ease_in_shape(t: f32, _: f32) -> f32 {
	t * t
}

fn ease_out_shape(t: f32, _: f32) -> f32 {
	1.0 - (1.0 - t) * (1.0 - t)
}

fn ease_out_cubic_shape(t: f32, _: f32) -> f32 {
	1.0 - (1.0 - t).powi(3)
}

fn ease_out_quart_shape(t: f32, _: f32) -> f32 {
	1.0 - (1.0 - t).powi(4)
}

fn emphasized_out_shape(t: f32, _: f32) -> f32 {
	1.0 - (1.0 - t).powi(5)
}

fn ease_in_out_shape(t: f32, _: f32) -> f32 {
	if t < 0.5 {
		2.0 * t * t
	} else {
		1.0 - (-2.0 * t + 2.0).powi(2) * 0.5
	}
}

/// The back-out shape: past the end near the finish, by `overshoot`, then back to it.
fn back_out_shape(t: f32, overshoot: f32) -> f32 {
	let t = t - 1.0;
	1.0 + t * t * ((overshoot + 1.0) * t + overshoot)
}

/// A quadratic curve that starts slowly, over `duration` seconds.
pub fn ease_in(duration: f32) -> Easing {
	Easing::new(duration, ease_in_shape, 0.0)
}

/// A quadratic curve that slows into place, over `duration` seconds.
pub fn ease_out(duration: f32) -> Easing {
	Easing::new(duration, ease_out_shape, 0.0)
}

/// A cubic curve that slows into place, over `duration` seconds.
pub fn ease_out_cubic(duration: f32) -> Easing {
	Easing::new(duration, ease_out_cubic_shape, 0.0)
}

/// A quartic curve that slows into place, over `duration` seconds.
pub fn ease_out_quart(duration: f32) -> Easing {
	Easing::new(duration, ease_out_quart_shape, 0.0)
}

/// A quintic curve that moves most of the way at once and lands gently, over `duration` seconds.
pub fn emphasized_out(duration: f32) -> Easing {
	Easing::new(duration, emphasized_out_shape, 0.0)
}

/// A curve that starts and ends slowly, over `duration` seconds.
pub fn ease_in_out(duration: f32) -> Easing {
	Easing::new(duration, ease_in_out_shape, 0.0)
}

/// A curve that passes its target by `overshoot` and comes back, over `duration` seconds.
pub fn back_out(duration: f32, overshoot: f32) -> Easing {
	Easing::new(duration, back_out_shape, overshoot.max(0.0))
}

/// The `Spring` struct moves each lane as a damped spring, so a lane keeps its speed when its target changes and a
/// motion you interrupt bends toward the new target instead of starting over.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Spring {
	mass: f32,
	stiffness: f32,
	damping: f32,
}

/// One lane moving as a [`Spring`].
#[derive(Debug, Clone, Copy)]
pub struct SpringState {
	value: f32,
	velocity: f32,
}

impl Default for Spring {
	fn default() -> Self {
		Self {
			mass: 1.0,
			stiffness: 380.0,
			damping: 16.0,
		}
	}
}

impl Spring {
	pub fn mass(self, mass: f32) -> Self {
		let mass = if mass.is_finite() && mass > 0.0 { mass } else { 1.0 };
		Self { mass, ..self }
	}

	pub fn stiffness(self, stiffness: f32) -> Self {
		let stiffness = if stiffness.is_finite() && stiffness >= 0.0 {
			stiffness
		} else {
			0.0
		};
		Self { stiffness, ..self }
	}

	pub fn damping(self, damping: f32) -> Self {
		let damping = if damping.is_finite() && damping >= 0.0 { damping } else { 0.0 };
		Self { damping, ..self }
	}
}

impl Motion for Spring {
	type State = SpringState;

	fn rest(&self, value: f32) -> SpringState {
		SpringState { value, velocity: 0.0 }
	}

	fn value(state: &SpringState) -> f32 {
		state.value
	}

	/// A spring keeps its value and speed, so the motion bends toward the new target.
	fn retarget(&self, _: &mut SpringState, _: f32) {}

	fn step(&self, state: &mut SpringState, target: f32, seconds: f32) {
		if !target.is_finite() {
			state.value = 0.0;
			state.velocity = 0.0;
			return;
		}
		if !state.value.is_finite() || !state.velocity.is_finite() {
			state.value = target;
			state.velocity = 0.0;
			return;
		}
		if !seconds.is_finite() || seconds <= 0.0 {
			return;
		}
		let seconds = seconds.min(MAX_SPRING_STEP);
		let mass = if self.mass.is_finite() && self.mass > 0.0 { self.mass } else { 1.0 };
		let stiffness = if self.stiffness.is_finite() && self.stiffness >= 0.0 {
			self.stiffness
		} else {
			0.0
		};
		let damping = if self.damping.is_finite() && self.damping >= 0.0 {
			self.damping
		} else {
			0.0
		};
		// The exact motion of a damped spring over the step, so a stiff or heavily damped one can't gain energy from a
		// long frame, as it would from adding up forces.
		let pull = stiffness / mass;
		let drag = damping / (2.0 * mass);
		// A spring with zero stiffness or non-finite parameters has no restoring force toward `target`; snap instead of
		// spinning forever.
		if !pull.is_finite() || !drag.is_finite() || pull <= 0.0 {
			state.value = target;
			state.velocity = 0.0;
			return;
		}
		let (offset, velocity) = (state.value - target, state.velocity);
		let rate = (drag * drag - pull).abs().sqrt();
		if !rate.is_finite() {
			state.value = target;
			state.velocity = 0.0;
			return;
		}
		// How much of the offset is left, and how far the speed carries it, by the end of the step.
		let (left, carried) = if rate * seconds < 1e-3 {
			let fade = (-drag * seconds).exp();
			(fade, fade * seconds)
		} else if drag * drag < pull {
			let fade = (-drag * seconds).exp();
			let (sin, cos) = (rate * seconds).sin_cos();
			(fade * cos, fade * sin / rate)
		} else {
			let (slow, fast) = ((-(drag - rate) * seconds).exp(), (-(drag + rate) * seconds).exp());
			((slow + fast) * 0.5, (slow - fast) * 0.5 / rate)
		};
		let next_value = target + offset * left + (velocity + drag * offset) * carried;
		let next_velocity = velocity * left - (pull * offset + drag * velocity) * carried;
		if next_value.is_finite() && next_velocity.is_finite() {
			state.value = next_value;
			state.velocity = next_velocity;
		} else {
			state.value = target;
			state.velocity = 0.0;
		}
	}

	fn is_settled(&self, state: &SpringState, target: f32) -> bool {
		(state.value - target).abs() <= SETTLE_EPSILON && state.velocity.abs() <= SETTLE_EPSILON
	}
}

/// The `Smoothing` struct chases a target by closing the same share of the distance left in equal times.
///
/// This is exponential smoothing: a lane moves fast at first, slows as it arrives, and never overshoots. Steps of any
/// size land on the same curve, so it looks the same at every frame rate. Use [`Spring`] when the motion should keep
/// its speed.
#[derive(Debug, Clone, Copy)]
pub struct Smoothing {
	retention: f32,
}

impl Default for Smoothing {
	fn default() -> Self {
		Self { retention: 0.01 }
	}
}

impl Smoothing {
	/// Sets the share of the distance that's still left after one second, between 0 and 1. Lower is snappier.
	pub fn retention(self, retention: f32) -> Self {
		Self {
			retention: if retention.is_finite() {
				retention.clamp(0.0, 1.0)
			} else {
				0.0
			},
		}
	}

	/// Sets the time in seconds it takes to close half of the distance left.
	pub fn half_life(self, seconds: f32) -> Self {
		if !seconds.is_finite() || seconds <= 0.0 {
			return self.retention(0.0);
		}
		self.retention(0.5f32.powf(1.0 / seconds.max(f32::EPSILON)))
	}
}

impl Motion for Smoothing {
	type State = f32;

	fn rest(&self, value: f32) -> f32 {
		value
	}

	fn value(state: &f32) -> f32 {
		*state
	}

	fn retarget(&self, _: &mut f32, _: f32) {}

	fn step(&self, state: &mut f32, target: f32, seconds: f32) {
		if seconds > 0.0 {
			*state = target + (*state - target) * self.retention.powf(seconds);
		}
	}

	fn is_settled(&self, state: &f32, target: f32) -> bool {
		(*state - target).abs() <= SETTLE_EPSILON
	}
}

/// The `Values` struct is what an animation serves for one frame: where it's headed, for logical properties that
/// place and lay out at once, and where it stands, for display properties that are only seen.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Values<V> {
	pub target: V,
	pub current: V,
}

/// The `Animation` struct is motion your component owns: a value's target, and where each of its lanes stands and how
/// it moves.
///
/// Create one with [`Self::new`], set where it's headed with [`Self::set_target`], and hand it to the engine with
/// [`crate::ui::EvaluationContext::animation`].
pub struct Animation<V: Animatable, M: Motion = Spring> {
	motion: M,
	target: V,
	/// One state per lane of `V`, inline for values of up to four lanes.
	lanes: SmallVec<[M::State; 4]>,
}

impl<V: Animatable, M: Motion> Animation<V, M> {
	/// An animation at rest at `value`, which moves as `motion` says once it has a new target.
	pub fn new(value: V, motion: M) -> Self {
		let lanes = (0..V::LANES).map(|index| motion.rest(value.lane(index))).collect();
		Self {
			motion,
			target: value,
			lanes,
		}
	}

	/// Sets where the animation is headed. Each lane starts toward it from where it stands, keeping what its motion
	/// carries over; the target it already has changes nothing.
	pub fn set_target(&mut self, target: V) {
		if target == self.target {
			return;
		}
		self.target = target;
		for (index, lane) in self.lanes.iter_mut().enumerate() {
			self.motion.retarget(lane, target.lane(index));
		}
	}

	/// Changes how the animation moves from now on, toward the target it has, from where each lane stands.
	pub fn set_motion(&mut self, motion: M) {
		self.motion = motion;
		for (index, lane) in self.lanes.iter_mut().enumerate() {
			self.motion.retarget(lane, self.target.lane(index));
		}
	}

	/// Puts the animation at rest at `value` at once, as its target and where it stands.
	pub fn snap(&mut self, value: V) {
		self.target = value;
		for (index, lane) in self.lanes.iter_mut().enumerate() {
			*lane = self.motion.rest(value.lane(index));
		}
	}

	pub fn target(&self) -> V {
		self.target
	}

	/// Where the animation stands.
	pub fn current(&self) -> V {
		V::from_lanes(|index| M::value(&self.lanes[index]))
	}

	/// Where it's headed and where it stands, as a run serves them.
	pub fn values(&self) -> Values<V> {
		Values {
			target: self.target,
			current: self.current(),
		}
	}

	/// Whether every lane has reached the target and stopped.
	pub fn is_settled(&self) -> bool {
		self.lanes.iter().enumerate().all(|(index, lane)| {
			let target = self.target.lane(index);
			!target.is_finite() || self.motion.is_settled(lane, target)
		})
	}

	/// Advances the animation by `elapsed` and returns where it stands. Once every lane settles, it stands exactly at
	/// the target.
	///
	/// A run and the engine call this each frame; call it yourself to move an animation outside a UI engine.
	pub fn step(&mut self, elapsed: MediaTime) -> V {
		let seconds = elapsed.as_seconds_f32();
		if !seconds.is_finite() {
			return self.current();
		}
		for (index, lane) in self.lanes.iter_mut().enumerate() {
			let target = self.target.lane(index);
			if !target.is_finite() {
				*lane = self.motion.rest(0.0);
				continue;
			}
			if !M::value(lane).is_finite() {
				*lane = self.motion.rest(target);
				continue;
			}
			if !self.motion.is_settled(lane, target) {
				self.motion.step(lane, target, seconds);
				if !M::value(lane).is_finite() {
					*lane = self.motion.rest(target);
				}
			}
		}
		if self.is_settled() {
			let settled_target = V::from_lanes(|index| {
				let target = self.target.lane(index);
				if target.is_finite() { target } else { 0.0 }
			});
			self.snap(settled_target);
		}
		self.current()
	}
}

impl<V: Animatable> Animation<V, Spring> {
	/// Heads the animation to `target` from `current`, already moving at `velocity` units per second, such as content
	/// a fling hands to a spring.
	pub(crate) fn launch(&mut self, target: V, current: V, velocity: V) {
		self.target = V::from_lanes(|index| {
			let lane = target.lane(index);
			if lane.is_finite() { lane } else { 0.0 }
		});
		for (index, lane) in self.lanes.iter_mut().enumerate() {
			let target_lane = self.target.lane(index);
			let current_lane = current.lane(index);
			let velocity_lane = velocity.lane(index);
			*lane = SpringState {
				value: if current_lane.is_finite() { current_lane } else { target_lane },
				velocity: if velocity_lane.is_finite() { velocity_lane } else { 0.0 },
			};
		}
	}

	/// How fast each lane moves, in units per second.
	pub(crate) fn velocity(&self) -> V {
		V::from_lanes(|index| self.lanes[index].velocity)
	}
}

#[cfg(test)]
mod tests {
	use super::*;

	/// Steps `animation` in frames of `frame` seconds until it settles, at most `frames` times, and returns every value.
	fn run<V: Animatable, M: Motion>(animation: &mut Animation<V, M>, frame: f32, frames: usize) -> Vec<V> {
		(0..frames)
			.map_while(|_| (!animation.is_settled()).then(|| animation.step(MediaTime::from_seconds_f32(frame))))
			.collect()
	}

	/// A stiff or heavily damped spring lands on its target at a low frame rate, and stands in the same place at any.
	#[test]
	fn a_spring_of_any_strength_moves_the_same_at_every_frame_rate() {
		for (stiffness, damping) in [(380.0, 16.0), (900.0, 60.0), (900.0, 200.0), (20_000.0, 40.0)] {
			let spring = Spring::default().stiffness(stiffness).damping(damping);
			let stand = |frames: usize| {
				let mut animation = Animation::new(0.0, spring);
				animation.set_target(100.0);
				run(&mut animation, 0.1 / frames as f32, frames);
				animation.current()
			};
			let (slow, fast) = (stand(3), stand(24));
			assert!(
				(slow - fast).abs() < 0.1,
				"{stiffness}, {damping}: {slow} at 30 Hz, {fast} at 240 Hz"
			);

			let mut animation = Animation::new(0.0, spring);
			animation.set_target(100.0);
			run(&mut animation, 1.0 / 30.0, 300);
			assert!(animation.is_settled(), "{stiffness}, {damping} never lands");
		}
	}

	/// A new animation is settled where it starts and stays so when its motion changes; setting the same target again
	/// doesn't restart a curve.
	#[test]
	fn a_new_animation_is_settled_where_it_starts() {
		let mut animation = Animation::new(3.0, ease_out(1.0));
		animation.set_motion(ease_in(2.0));
		assert!(animation.is_settled());
		assert_eq!(
			animation.values(),
			Values {
				target: 3.0,
				current: 3.0
			}
		);

		animation.set_target(10.0);
		animation.step(MediaTime::from_seconds_f32(1.8));
		animation.set_target(10.0);
		assert_eq!(run(&mut animation, 0.1, 100).len(), 2);
	}

	#[test]
	fn a_curve_reaches_its_target_at_its_duration_and_never_before() {
		let mut animation = Animation::new(0.0, ease_out(0.5));
		animation.set_target(10.0);
		let values = run(&mut animation, 0.1, 100);
		assert_eq!(values.len(), 5);
		assert!(values[..4].iter().all(|value| *value < 10.0));
		assert_eq!(*values.last().unwrap(), 10.0);
		assert!(animation.is_settled());
	}

	#[test]
	fn a_retargeted_curve_starts_over_from_where_it_stands() {
		let mut animation = Animation::new(0.0, ease_in(1.0));
		animation.set_target(10.0);
		let halfway = animation.step(MediaTime::from_seconds_f32(0.5));
		animation.set_target(0.0);
		assert_eq!(animation.current(), halfway, "a new target never jumps");
		let next = animation.step(MediaTime::from_seconds_f32(0.1));
		assert!(next < halfway && next > 0.0);
	}

	#[test]
	fn a_retargeted_spring_keeps_its_speed_and_settles_on_the_new_target() {
		let mut toward = Animation::new(0.0, Spring::default());
		toward.set_target(100.0);
		toward.step(MediaTime::from_millis(16));
		let mut fresh = Animation::new(toward.current(), Spring::default());
		toward.set_target(0.0);
		fresh.set_target(0.0);
		let (kept, rested) = (
			toward.step(MediaTime::from_millis(16)),
			fresh.step(MediaTime::from_millis(16)),
		);
		assert!(kept > rested, "the turned spring still moves outward for a moment");
		run(&mut toward, 0.016, 1000);
		assert_eq!(
			toward.values(),
			Values {
				target: 0.0,
				current: 0.0
			}
		);
	}

	#[test]
	fn a_spring_steps_at_most_a_thirtieth_of_a_second_per_frame() {
		let mut large = Animation::new(0.0, Spring::default());
		let mut capped = Animation::new(0.0, Spring::default());
		large.set_target(1.0);
		capped.set_target(1.0);
		assert_eq!(
			large.step(MediaTime::from_seconds(1)),
			capped.step(MediaTime::from_seconds_f32(MAX_SPRING_STEP))
		);
	}

	#[test]
	fn smoothing_reaches_the_same_value_whatever_the_step_size() {
		let motion = Smoothing::default().half_life(0.1);
		let (mut coarse, mut fine) = (Animation::new(0.0, motion), Animation::new(0.0, motion));
		coarse.set_target(10.0);
		fine.set_target(10.0);
		coarse.step(MediaTime::from_seconds_f32(0.2));
		for _ in 0..20 {
			fine.step(MediaTime::from_seconds_f32(0.01));
		}
		// Two half lives close three quarters of the distance, and never pass the target.
		assert!((coarse.current() - 7.5).abs() < 0.001);
		assert!((fine.current() - coarse.current()).abs() < 0.001);
	}

	#[test]
	fn each_lane_of_a_value_moves_on_its_own() {
		let mut animation = Animation::new((Size::new(0, 0), 1.0), ease_out(1.0));
		animation.set_target((Size::new(10, 0), 1.0));
		let (size, opacity) = animation.step(MediaTime::from_seconds_f32(0.5));
		assert!(size.x() > 0.0 && size.x() < 10.0);
		assert_eq!((size.y(), opacity), (0.0, 1.0), "lanes already at their target stay");
	}

	#[test]
	fn curves_keep_their_endpoints_and_a_zero_duration_arrives_at_once() {
		for curve in [
			ease_in(1.0),
			ease_out(1.0),
			ease_in_out(1.0),
			emphasized_out(1.0),
			back_out(1.0, 1.7),
		] {
			let mut animation = Animation::new(0.0, curve);
			animation.set_target(1.0);
			assert_eq!(animation.step(MediaTime::ZERO), 0.0);
			assert_eq!(animation.step(MediaTime::from_seconds(1)), 1.0);
		}
		let mut instant = Animation::new(0.0, ease_out(0.0));
		instant.set_target(1.0);
		assert_eq!(instant.step(MediaTime::ZERO), 1.0);
	}

	#[test]
	fn degenerate_spring_and_non_finite_targets_settle_cleanly() {
		for spring in [
			Spring::default().mass(0.0).stiffness(380.0).damping(16.0),
			Spring::default().mass(-5.0).stiffness(f32::NAN).damping(f32::INFINITY),
			Spring::default().mass(1e-38).stiffness(380.0).damping(16.0),
			Spring::default().stiffness(0.0).damping(0.0),
		] {
			let mut animation = Animation::new(0.0f32, spring);
			animation.set_target(100.0);
			run(&mut animation, 1.0 / 60.0, 600);
			assert!(animation.is_settled(), "spring {spring:?} failed to settle");
			assert!(animation.current().is_finite());
		}

		let mut nan_target = Animation::new(5.0f32, Spring::default());
		nan_target.set_target(f32::NAN);
		assert!(nan_target.is_settled());
		let value = nan_target.step(MediaTime::from_millis(16));
		assert!(value.is_finite());
	}
}
