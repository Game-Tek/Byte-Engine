//! How a container lets its content be scrolled, and the published physics a scroll moves by.
//!
//! [`Scroll`] is the description a component sets on a container through
//! [`Properties::scroll`](crate::ui::Properties::scroll). The functions here are the pure parts of
//! [Scrolling](/docs/reference/gui/layout#scrolling): UIKit's fling decay and rubber band, and Android's velocity tracker.
//! The engine keeps the state they move; this module knows nothing about elements.

use crate::ui::Spring;

/// The `Scroll` struct describes how a container lets the player and its components scroll its flow children, such as
/// a list longer than its panel or a row of cards a gamepad walks through.
///
/// Get one from [`Self::x`], [`Self::y`], or [`Self::both`] and set it with
/// [`Properties::scroll`](crate::ui::Properties::scroll). Next, follow where it stands with
/// [`Context::scroll_change`](crate::ui::EvaluationContext::scroll_change), or head it somewhere with
/// [`Context::scroll_to`](crate::ui::EvaluationContext::scroll_to). See [Scrolling](/docs/reference/gui/layout#scrolling).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Scroll {
	pub(crate) axes: [bool; 2],
	pub(crate) deceleration: f32,
	pub(crate) snap: bool,
	pub(crate) anchor: bool,
	pub(crate) spring: Spring,
}

/// UIKit's `UIScrollView.DecelerationRate.normal`: the share of its speed a fling keeps each millisecond.
pub const DECELERATION_NORMAL: f32 = 0.998;
/// UIKit's `UIScrollView.DecelerationRate.fast`.
pub const DECELERATION_FAST: f32 = 0.99;

impl Scroll {
	fn along(axes: [bool; 2]) -> Self {
		Self {
			axes,
			deceleration: DECELERATION_NORMAL,
			snap: false,
			anchor: true,
			// SwiftUI's default spring: a response of 0.55 s and a damping fraction of 0.825, at a mass of 1.
			spring: Spring::default().stiffness(130.5).damping(18.85),
		}
	}

	/// Scrolls across only, such as a row of cards.
	pub fn x() -> Self {
		Self::along([true, false])
	}

	/// Scrolls down only, such as a list.
	pub fn y() -> Self {
		Self::along([false, true])
	}

	/// Scrolls both ways, such as a map.
	pub fn both() -> Self {
		Self::along([true, true])
	}

	/// Sets the share of its speed a fling keeps each millisecond: [`DECELERATION_NORMAL`] by default, or
	/// [`DECELERATION_FAST`] for a fling that stops sooner. A value outside `(0, 1)` counts as the normal rate.
	pub fn deceleration(self, rate: f32) -> Self {
		Self {
			// Outside `(0, 1)` a fling would never stop or would run backward.
			deceleration: if rate > 0.0 && rate < 1.0 { rate } else { DECELERATION_NORMAL },
			..self
		}
	}

	/// Makes the content rest only where a child's leading edge meets the container's leading padding, such as a
	/// carousel that always shows a whole first card.
	pub fn snap(self) -> Self {
		Self { snap: true, ..self }
	}

	/// Controls whether layout changes keep visible content in place by adjusting the scroll position; `true` by
	/// default. Pass `false` to keep the scroll offset fixed from the content's start instead.
	pub fn anchor(self, anchor: bool) -> Self {
		Self { anchor, ..self }
	}

	/// Sets how the drawn content heads to a new position after a jump, such as a snap or a component's scroll.
	pub fn spring(self, spring: Spring) -> Self {
		Self { spring, ..self }
	}
}

/// UIKit's rubber band constant: how stiff the content feels past an end of its range.
const RUBBER_BAND: f32 = 0.55;

/// How far a fling at `speed`, in layout units per millisecond, still travels when it keeps `rate` of its speed each
/// millisecond: UIKit's projection, `v × r / (1 − r)`.
pub(crate) fn projection(speed: f32, rate: f32) -> f32 {
	speed * rate / (1.0 - rate)
}

/// Moves a fling by `milliseconds`: returns the distance it travels and the speed it's left with. Steps of any size add
/// up to the same path, since the distance is the sum of the per-millisecond decay over the step.
pub(crate) fn decay(speed: f32, rate: f32, milliseconds: f32) -> (f32, f32) {
	let kept = rate.powf(milliseconds);
	(speed * rate * (1.0 - kept) / (1.0 - rate), speed * kept)
}

/// Where content held `overshoot` layout units past an end is placed, in a container `dimension` long on that axis:
/// UIKit's rubber band, `(1 − 1 / (x × 0.55 / d + 1)) × d`. It's always less than the dimension.
fn rubber_band(overshoot: f32, dimension: f32) -> f32 {
	if dimension <= 0.0 {
		return 0.0;
	}
	(1.0 - 1.0 / (overshoot * RUBBER_BAND / dimension + 1.0)) * dimension
}

/// The overshoot [`rubber_band`] places at `placed`, so a grab of content already past an end continues from where
/// it's drawn.
fn unband(placed: f32, dimension: f32) -> f32 {
	if dimension <= 0.0 {
		return 0.0;
	}
	// Banded content never reaches the dimension, so the clamp only guards against a value set from outside.
	let placed = placed.min(dimension * 0.999);
	dimension / RUBBER_BAND * placed / (dimension - placed)
}

/// Places `raw` within `0..=end`, banding what lies past either end; see [`rubber_band`].
pub(crate) fn band(raw: f32, end: f32, dimension: f32) -> f32 {
	if raw < 0.0 {
		-rubber_band(-raw, dimension)
	} else if raw > end {
		end + rubber_band(raw - end, dimension)
	} else {
		raw
	}
}

/// The raw place [`band`] put at `placed`.
pub(crate) fn unband_place(placed: f32, end: f32, dimension: f32) -> f32 {
	if placed < 0.0 {
		-unband(-placed, dimension)
	} else if placed > end {
		end + unband(placed - end, dimension)
	} else {
		placed
	}
}

/// How far back the velocity tracker looks: Android's `HORIZON`.
const HORIZON_MILLISECONDS: f32 = 100.0;
/// How many samples the velocity tracker keeps: Android's `HISTORY_SIZE`.
const HISTORY: usize = 20;

/// The `VelocityTracker` struct estimates how fast a dragging pointer moves when it's let go, so a fling starts at the
/// speed the player gave it.
///
/// It is Android's least-squares strategy of degree 2: it fits a quadratic through the samples of the last 100 ms on
/// each axis and takes its slope at the newest one. Push a sample each frame with [`Self::push`], then read
/// [`Self::velocity`] at the release. It keeps a fixed ring, so it never allocates.
#[derive(Clone, Copy)]
pub(crate) struct VelocityTracker {
	/// Time in milliseconds (`f64` so multi-hour sessions keep sub-millisecond precision).
	times: [f64; HISTORY],
	/// Pointer x and y in layout units.
	positions: [[f32; 2]; HISTORY],
	/// How many samples are kept, up to [`HISTORY`].
	len: usize,
	/// Where the next sample goes.
	next: usize,
}

impl VelocityTracker {
	pub(crate) fn new() -> Self {
		Self {
			times: [0.0; HISTORY],
			positions: [[0.0; 2]; HISTORY],
			len: 0,
			next: 0,
		}
	}

	/// Records the pointer at `x`, `y` at `milliseconds`. A sample at the time of the newest replaces it.
	pub(crate) fn push(&mut self, milliseconds: f64, x: f32, y: f32) {
		if !milliseconds.is_finite() || !x.is_finite() || !y.is_finite() {
			return;
		}
		if self.len > 0 {
			let newest = (self.next + HISTORY - 1) % HISTORY;
			if self.times[newest] == milliseconds {
				self.positions[newest] = [x, y];
				return;
			}
		}
		self.times[self.next] = milliseconds;
		self.positions[self.next] = [x, y];
		self.next = (self.next + 1) % HISTORY;
		self.len = (self.len + 1).min(HISTORY);
	}

	/// The pointer's speed at the newest sample, in layout units per millisecond on each axis, or zero with fewer than
	/// two samples in the horizon.
	pub(crate) fn velocity(&self) -> [f32; 2] {
		if self.len == 0 {
			return [0.0; 2];
		}
		let newest_slot = (self.next + HISTORY - 1) % HISTORY;
		let newest_time = self.times[newest_slot];
		let newest_position = self.positions[newest_slot];
		// Sums for the normal equations of x(t) = a + b t + c t², with t relative to the newest sample.
		let mut sums = [0.0f32; 5];
		let mut moments = [[0.0f32; 3]; 2];
		let mut count = 0;
		for back in 0..self.len {
			let slot = (self.next + HISTORY - 1 - back) % HISTORY;
			let t = (self.times[slot] - newest_time) as f32;
			if !t.is_finite() || -t > HORIZON_MILLISECONDS {
				break;
			}
			count += 1;
			let mut power = 1.0;
			for sum in &mut sums {
				*sum += power;
				power *= t;
			}
			for axis in 0..2 {
				let value = self.positions[slot][axis] - newest_position[axis];
				moments[axis][0] += value;
				moments[axis][1] += value * t;
				moments[axis][2] += value * t * t;
			}
		}
		let linear = |axis: usize| {
			if sums[2].abs() <= f32::EPSILON {
				0.0
			} else {
				let slope = moments[axis][1] / sums[2];
				if slope.is_finite() { slope } else { 0.0 }
			}
		};
		match count {
			0 | 1 => [0.0; 2],
			// Two samples fit a line exactly; the quadratic system would be singular.
			2 => [linear(0), linear(1)],
			_ => [0, 1].map(|axis| {
				quadratic_slope(sums, moments[axis])
					.filter(|slope| slope.is_finite())
					.unwrap_or_else(|| linear(axis))
			}),
		}
	}
}

/// Solves the least-squares normal equations of a quadratic fit and returns its linear coefficient, the slope at t = 0,
/// or `None` when the samples don't pin a quadratic down, such as three at two distinct times.
fn quadratic_slope(sums: [f32; 5], moments: [f32; 3]) -> Option<f32> {
	let [s0, s1, s2, s3, s4] = sums;
	let matrix = [[s0, s1, s2], [s1, s2, s3], [s2, s3, s4]];
	let determinant = |m: [[f32; 3]; 3]| {
		m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
			+ m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
	};
	let whole = determinant(matrix);
	if whole.abs() <= f32::EPSILON * s4.abs().max(1.0) {
		return None;
	}
	// Cramer's rule for the middle unknown.
	let mut linear = matrix;
	for row in 0..3 {
		linear[row][1] = moments[row];
	}
	Some(determinant(linear) / whole)
}

#[cfg(test)]
mod tests {
	use super::*;

	/// UIKit's projection is the sum of the per-millisecond decay, so stepping a fling to its end travels it.
	#[test]
	fn a_fling_travels_its_projection() {
		let (speed, rate) = (2.0, DECELERATION_NORMAL);
		let mut travelled = 0.0;
		let mut left = speed;
		for _ in 0..20_000 {
			let (distance, kept) = decay(left, rate, 1.0);
			travelled += distance;
			left = kept;
		}
		// `1 − r` loses digits in f32, so compare to a part in ten thousand.
		assert!((travelled - projection(speed, rate)).abs() < 0.1, "{travelled}");
		assert!((projection(speed, rate) - 998.0).abs() < 0.1);
	}

	/// A frame of 16 ms decays a fling as sixteen frames of 1 ms do.
	#[test]
	fn a_fling_decays_the_same_at_any_frame_rate() {
		let rate = DECELERATION_NORMAL;
		let (whole, kept) = decay(3.0, rate, 16.0);
		let (mut parts, mut speed) = (0.0, 3.0);
		for _ in 0..16 {
			let (distance, left) = decay(speed, rate, 1.0);
			parts += distance;
			speed = left;
		}
		assert!((whole - parts).abs() < 1e-4);
		assert!((kept - speed).abs() < 1e-5);
	}

	/// The rubber band follows UIKit's formula, never reaches the dimension, and `unband` inverts it.
	#[test]
	fn the_rubber_band_follows_uikit() {
		let dimension = 400.0;
		assert_eq!(rubber_band(0.0, dimension), 0.0);
		let placed = rubber_band(100.0, dimension);
		assert!((placed - (1.0 - 1.0 / (100.0 * 0.55 / 400.0 + 1.0)) * 400.0).abs() < 1e-4);
		assert!(rubber_band(1e9, dimension) < dimension);
		assert!((unband(placed, dimension) - 100.0).abs() < 1e-2);
		assert!((band(-100.0, 50.0, dimension) + placed).abs() < 1e-4);
		assert!((band(150.0, 50.0, dimension) - (50.0 + placed)).abs() < 1e-4);
		assert!((unband_place(band(150.0, 50.0, dimension), 50.0, dimension) - 150.0).abs() < 1e-2);
	}

	/// Samples on a straight line give its slope; samples on a parabola give the slope at the newest one.
	#[test]
	fn the_velocity_tracker_fits_the_motion() {
		let mut tracker = VelocityTracker::new();
		assert_eq!(tracker.velocity(), [0.0, 0.0]);
		tracker.push(0.0, 0.0, 0.0);
		assert_eq!(tracker.velocity(), [0.0, 0.0]);
		for step in 1..6 {
			let t = step as f32 * 16.0;
			tracker.push(f64::from(t), 2.0 * t, -0.5 * t);
		}
		let [x, y] = tracker.velocity();
		assert!((x - 2.0).abs() < 1e-3 && (y + 0.5).abs() < 1e-3, "{x} {y}");

		let mut tracker = VelocityTracker::new();
		for step in 0..6 {
			let t = step as f32 * 16.0;
			tracker.push(f64::from(t), 0.01 * t * t, 0.0);
		}
		// d/dt 0.01 t² at t = 80 ms.
		assert!((tracker.velocity()[0] - 1.6).abs() < 1e-2, "{:?}", tracker.velocity());
	}

	/// Samples older than 100 ms before the newest don't count, so a pointer that stopped before the release has no
	/// speed.
	#[test]
	fn the_velocity_tracker_forgets_old_motion() {
		let mut tracker = VelocityTracker::new();
		for step in 0..5 {
			tracker.push(step as f64 * 16.0, step as f32 * 40.0, 0.0);
		}
		tracker.push(300.0, 160.0, 0.0);
		assert_eq!(tracker.velocity(), [0.0, 0.0]);
		tracker.push(316.0, 160.0, 0.0);
		assert_eq!(tracker.velocity(), [0.0, 0.0]);
	}

	/// After more than 4.66 hours (`f32` precision freeze at 16,777,216 ms), `f64` timestamps still measure velocity
	/// accurately, and non-finite or coincident samples never produce NaN.
	#[test]
	fn velocity_tracker_retains_precision_past_four_point_six_hours_and_guards_nan() {
		let base_ms = 20_000_000.0_f64;
		let mut tracker = VelocityTracker::new();
		for step in 0..5 {
			let dt = step as f32 * 16.0;
			tracker.push(base_ms + f64::from(dt), 1.5 * dt, -0.25 * dt);
		}
		let [vx, vy] = tracker.velocity();
		assert!((vx - 1.5).abs() < 1e-3 && (vy + 0.25).abs() < 1e-3, "{vx} {vy}");

		tracker.push(f64::NAN, f32::NAN, f32::INFINITY);
		let [vx2, vy2] = tracker.velocity();
		assert!(vx2.is_finite() && vy2.is_finite());
	}
}
