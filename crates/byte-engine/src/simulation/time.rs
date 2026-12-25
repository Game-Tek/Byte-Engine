//! Fixed-rate time used by engine simulation and media timelines.

use std::{
	ops::{Add, AddAssign, Div, Mul, Neg, Sub, SubAssign},
	time::Duration,
};

use serde::{Deserialize, Serialize};
use utils::sync::Mutex;

/// The number of engine ticks in one second.
///
/// This rate exactly represents the engine's conventional frame rates and
/// 44.1, 48, 96, and 192 kHz audio sample boundaries.
pub const TICKS_PER_SECOND: i64 = 28_224_000;

const NANOS_PER_SECOND: i128 = 1_000_000_000;

/// The `MediaTime` struct provides a shared, allocation-free time unit for
/// simulation, animation, and media synchronization.
#[derive(Clone, Copy, Default, Eq, Hash, Ord, PartialEq, PartialOrd)]
#[repr(transparent)]
pub struct MediaTime(i64);

impl MediaTime {
	/// A time value at the engine timeline origin.
	pub const ZERO: Self = Self(0);
	/// The earliest representable engine time.
	pub const MIN: Self = Self(i64::MIN);
	/// The latest representable engine time.
	pub const MAX: Self = Self(i64::MAX);
	/// The number of engine ticks in one second.
	pub const TICKS_PER_SECOND: i64 = TICKS_PER_SECOND;

	/// Creates a time value from raw engine ticks.
	pub const fn from_ticks(ticks: i64) -> Self {
		Self(ticks)
	}

	/// Returns the raw engine tick count.
	pub const fn as_ticks(self) -> i64 {
		self.0
	}

	/// Creates a time value from a whole number of seconds.
	pub fn from_seconds(seconds: i64) -> Self {
		Self(
			seconds
				.checked_mul(TICKS_PER_SECOND)
				.expect("Media time seconds overflowed. The most likely cause is an invalid or excessively large duration."),
		)
	}

	/// Creates a time value from fractional seconds, rounded to the nearest tick.
	pub fn from_seconds_f64(seconds: f64) -> Self {
		assert!(
			seconds.is_finite(),
			"Media time seconds must be finite. The most likely cause is a NaN or infinite simulation duration."
		);

		let ticks = seconds * TICKS_PER_SECOND as f64;

		assert!(
			ticks >= -((1_u64 << 63) as f64) && ticks < (1_u64 << 63) as f64,
			"Media time seconds overflowed. The most likely cause is an invalid or excessively large duration."
		);
		Self(ticks.round() as i64)
	}

	/// Creates a time value from fractional seconds, rounded to the nearest tick.
	pub fn from_seconds_f32(seconds: f32) -> Self {
		Self::from_seconds_f64(f64::from(seconds))
	}

	/// Creates a time value from milliseconds.
	pub fn from_millis(milliseconds: i64) -> Self {
		Self::from_ratio(milliseconds, 1_000)
			.expect("Media time milliseconds overflowed. The most likely cause is an invalid or excessively large duration.")
	}

	/// Creates a time value from microseconds, rounded to the nearest tick.
	pub fn from_micros(microseconds: i64) -> Self {
		Self::from_ratio_rounded(microseconds, 1_000_000)
			.expect("Media time microseconds overflowed. The most likely cause is an invalid or excessively large duration.")
	}

	/// Creates the duration occupied by an exact number of frames.
	///
	/// Returns `None` when the frame rate does not divide the engine timebase or
	/// when the resulting tick count would overflow.
	pub fn from_frames(frame_count: i64, frames_per_second: u32) -> Option<Self> {
		Self::from_rate_units(frame_count, frames_per_second)
	}

	/// Creates the duration occupied by an exact number of audio samples.
	///
	/// Returns `None` when the sample rate does not divide the engine timebase or
	/// when the resulting tick count would overflow.
	pub fn from_samples(sample_count: i64, samples_per_second: u32) -> Option<Self> {
		Self::from_rate_units(sample_count, samples_per_second)
	}

	/// Converts a standard duration into engine time, rounded to the nearest tick.
	pub fn from_std(duration: Duration) -> Self {
		let whole_ticks = i128::from(duration.as_secs()) * i128::from(TICKS_PER_SECOND);
		let fractional_ticks =
			(i128::from(duration.subsec_nanos()) * i128::from(TICKS_PER_SECOND) + NANOS_PER_SECOND / 2) / NANOS_PER_SECOND;
		let ticks = whole_ticks + fractional_ticks;

		Self(i64::try_from(ticks).expect(
			"Standard duration does not fit in media time. The most likely cause is a duration longer than the engine timeline range.",
		))
	}

	/// Converts a non-negative engine time into a standard duration.
	pub fn to_std(self) -> Duration {
		assert!(
			self.0 >= 0,
			"Negative media time cannot become a standard duration. The most likely cause is converting a signed timeline offset at an OS time boundary."
		);

		// Use one integer conversion so rounding cannot carry nanoseconds without
		// also carrying the corresponding whole second.
		let total_nanos =
			(i128::from(self.0) * NANOS_PER_SECOND + i128::from(TICKS_PER_SECOND) / 2) / i128::from(TICKS_PER_SECOND);
		let seconds = total_nanos / NANOS_PER_SECOND;
		let nanoseconds = total_nanos % NANOS_PER_SECOND;

		Duration::new(seconds as u64, nanoseconds as u32)
	}

	/// Returns this time value as fractional seconds.
	pub fn as_seconds_f64(self) -> f64 {
		self.0 as f64 / TICKS_PER_SECOND as f64
	}

	/// Returns this time value as fractional seconds.
	pub fn as_seconds_f32(self) -> f32 {
		self.0 as f32 / TICKS_PER_SECOND as f32
	}

	/// Returns the sum, or `None` when it falls outside the timeline range.
	pub const fn checked_add(self, rhs: Self) -> Option<Self> {
		match self.0.checked_add(rhs.0) {
			Some(ticks) => Some(Self(ticks)),
			None => None,
		}
	}

	/// Returns the difference, or `None` when it falls outside the timeline range.
	pub const fn checked_sub(self, rhs: Self) -> Option<Self> {
		match self.0.checked_sub(rhs.0) {
			Some(ticks) => Some(Self(ticks)),
			None => None,
		}
	}

	/// Returns the difference clamped to the timeline range.
	pub const fn saturating_sub(self, rhs: Self) -> Self {
		Self(self.0.saturating_sub(rhs.0))
	}

	/// Returns the quotient, or `None` when dividing by zero or when the result falls outside the timeline range.
	pub const fn checked_div(self, rhs: i64) -> Option<Self> {
		match self.0.checked_div(rhs) {
			Some(ticks) => Some(Self(ticks)),
			None => None,
		}
	}

	/// Creates a time value from units whose rate exactly divides the timebase.
	fn from_rate_units(unit_count: i64, units_per_second: u32) -> Option<Self> {
		if units_per_second == 0 || TICKS_PER_SECOND % i64::from(units_per_second) != 0 {
			return None;
		}

		unit_count
			.checked_mul(TICKS_PER_SECOND / i64::from(units_per_second))
			.map(Self)
	}

	/// Converts an integer ratio when it maps to an exact tick count.
	fn from_ratio(value: i64, denominator: i64) -> Option<Self> {
		let scaled = i128::from(value) * i128::from(TICKS_PER_SECOND);
		if scaled % i128::from(denominator) != 0 {
			return None;
		}
		i64::try_from(scaled / i128::from(denominator)).ok().map(Self)
	}

	/// Converts an integer ratio to the nearest tick without floating-point loss.
	fn from_ratio_rounded(value: i64, denominator: i64) -> Option<Self> {
		let scaled = i128::from(value) * i128::from(TICKS_PER_SECOND);
		let half = i128::from(denominator) / 2;
		let rounded = if scaled >= 0 {
			(scaled + half) / i128::from(denominator)
		} else {
			(scaled - half) / i128::from(denominator)
		};
		i64::try_from(rounded).ok().map(Self)
	}
}

impl std::fmt::Debug for MediaTime {
	fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
		formatter
			.debug_struct("MediaTime")
			.field("ticks", &self.0)
			.field("seconds", &self.as_seconds_f64())
			.finish()
	}
}

impl From<Duration> for MediaTime {
	fn from(duration: Duration) -> Self {
		Self::from_std(duration)
	}
}

impl Add for MediaTime {
	type Output = Self;

	fn add(self, rhs: Self) -> Self::Output {
		self.checked_add(rhs).expect(
			"Media time addition overflowed. The most likely cause is accumulating an invalid or excessively large duration.",
		)
	}
}

impl AddAssign for MediaTime {
	fn add_assign(&mut self, rhs: Self) {
		*self = *self + rhs;
	}
}

impl Sub for MediaTime {
	type Output = Self;

	fn sub(self, rhs: Self) -> Self::Output {
		self.checked_sub(rhs).expect(
			"Media time subtraction overflowed. The most likely cause is subtracting an invalid or excessively large timeline offset.",
		)
	}
}

impl SubAssign for MediaTime {
	fn sub_assign(&mut self, rhs: Self) {
		*self = *self - rhs;
	}
}

impl Mul<i64> for MediaTime {
	type Output = Self;

	fn mul(self, rhs: i64) -> Self::Output {
		Self(self.0.checked_mul(rhs).expect(
			"Media time multiplication overflowed. The most likely cause is an invalid or excessively large timeline scale.",
		))
	}
}

impl Div<i64> for MediaTime {
	type Output = Self;

	fn div(self, rhs: i64) -> Self::Output {
		assert!(
			rhs != 0,
			"Media time division by zero is invalid. The most likely cause is averaging an empty timeline. Check that the divisor is non-zero before dividing."
		);
		self.checked_div(rhs).expect(
			"Media time division overflowed. The most likely cause is dividing the minimum timeline value by -1. Use `MediaTime::checked_div` or clamp the input before dividing.",
		)
	}
}

impl Neg for MediaTime {
	type Output = Self;

	fn neg(self) -> Self::Output {
		Self(
			self.0
				.checked_neg()
				.expect("Media time negation overflowed. The most likely cause is negating the minimum timeline value."),
		)
	}
}

#[cfg(test)]
mod tests {
	use super::{MediaTime, TICKS_PER_SECOND};

	#[test]
	fn media_timebase_exactly_represents_supported_frame_rates() {
		let rates = [
			1, 2, 4, 8, 12, 16, 24, 30, 48, 50, 60, 90, 96, 120, 140, 144, 200, 240, 360, 480,
		];

		for rate in rates {
			let frame = MediaTime::from_frames(1, rate).expect("expected test value");

			assert_eq!(frame.as_ticks() * i64::from(rate), TICKS_PER_SECOND);
		}
	}

	#[test]
	fn media_timebase_exactly_represents_supported_audio_rates() {
		for rate in [44_100, 48_000, 96_000, 192_000] {
			let sample = MediaTime::from_samples(1, rate).expect("expected test value");

			assert_eq!(sample.as_ticks() * i64::from(rate), TICKS_PER_SECOND);
		}
	}

	#[test]
	fn standard_duration_conversion_rounds_without_float_loss() {
		let standard = std::time::Duration::new(12, 345_678_901);
		let media = MediaTime::from_std(standard);
		let round_trip = media.to_std();
		let error = round_trip.abs_diff(standard);

		assert!(error <= std::time::Duration::from_nanos(18));
	}

	#[test]
	fn checked_div_rejects_zero_and_min_by_negative_one() {
		assert_eq!(MediaTime::from_ticks(120).checked_div(3), Some(MediaTime::from_ticks(40)));
		assert_eq!(MediaTime::from_ticks(120).checked_div(0), None);
		assert_eq!(MediaTime::MIN.checked_div(-1), None);
		assert_eq!(MediaTime::MIN.checked_div(2), Some(MediaTime::from_ticks(i64::MIN / 2)));
	}

	#[test]
	#[should_panic(expected = "Media time division overflowed")]
	fn dividing_min_by_negative_one_reports_timeline_overflow() {
		let _ = MediaTime::MIN / -1;
	}

	#[test]
	fn world_clock_pauses_scales_single_steps_and_reports_state_changes() {
		use super::{TimeController, TimeSource, TimeState, WorldClock};

		let controller = TimeController::new();
		let mut clock = WorldClock::new();
		let frame = MediaTime::from_frames(1, 60).unwrap();

		// Running at 1.0x advances exact ticks with no state change on the first tick.
		let t1 = clock.advance(frame, None, &controller);
		assert!(t1.advances_simulation());
		assert!(!t1.state_changed);
		assert_eq!(t1.world.delta(), frame);
		assert_eq!(t1.world.elapsed(), frame);

		// Pausing freezes elapsed time, produces zero delta, and flags state_changed once.
		assert_eq!(controller.set_paused(true), TimeState { paused: true, scale: 1.0 });
		let t2 = clock.advance(frame, None, &controller);
		assert!(!t2.advances_simulation());
		assert!(t2.state_changed);
		assert_eq!(t2.world.delta(), MediaTime::ZERO);
		assert_eq!(t2.world.elapsed(), frame);

		let t3 = clock.advance(frame, None, &controller);
		assert!(!t3.state_changed);
		assert_eq!(t3.world.delta(), MediaTime::ZERO);
		assert_eq!(t3.world.elapsed(), frame);

		// Single-stepping while paused advances exactly one frame, then freezes again.
		controller.step(1, None);
		let t4 = clock.advance(frame, None, &controller);
		assert!(t4.advances_simulation());
		assert_eq!(t4.world.delta(), frame);
		assert_eq!(t4.world.elapsed(), frame * 2);

		let t5 = clock.advance(frame, None, &controller);
		assert!(!t5.advances_simulation());
		assert_eq!(t5.world.elapsed(), frame * 2);

		// Explicit step duration overrides frame delta.
		let explicit = MediaTime::from_millis(25);
		controller.step(1, Some(explicit));
		let t6 = clock.advance(frame, None, &controller);
		assert_eq!(t6.world.delta(), explicit);
		assert_eq!(t6.world.elapsed(), frame * 2 + explicit);

		// Unpausing clears any leftover queued steps and respects time scale.
		controller.step(3, None);
		assert!(controller.set_scale(-1.0).is_err());
		assert!(controller.set_scale(f32::NAN).is_err());
		assert_eq!(controller.set_scale(0.5).unwrap().scale, 0.5);
		controller.set_paused(false);
		assert_eq!(controller.take_step(), None);

		let t7 = clock.advance(frame, None, &controller);
		assert!(t7.state_changed);
		assert_eq!(t7.world.delta(), MediaTime::from_frames(1, 120).unwrap());
	}
}

/// The [`Time`] struct provides frame timing to application systems without exposing
/// the lifecycle clock owned by the application.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Time {
	elapsed: MediaTime,
	delta: MediaTime,
}

impl Time {
	/// Creates frame timing data for systems that run inside an application tick.
	pub fn new(elapsed: MediaTime, delta: MediaTime) -> Self {
		Self { elapsed, delta }
	}

	/// Returns the total time since the application started.
	pub fn elapsed(&self) -> MediaTime {
		self.elapsed
	}

	/// Returns the time since the previous application tick.
	pub fn delta(&self) -> MediaTime {
		self.delta
	}
}

/// Default single-step duration used when stepping a paused clock on a zero-delta tick with no fixed simulation step.
const DEFAULT_SINGLE_STEP: MediaTime = MediaTime::from_ticks(TICKS_PER_SECOND / 60);

/// World simulation time state: whether simulation time is paused and its speed multiplier.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct TimeState {
	/// When `true`, world time stops advancing (except on explicit single-step requests).
	pub paused: bool,
	/// World time multiplier when running (`1.0` = real time, `0.5` = half speed, `0.0` = frozen).
	pub scale: f32,
}

impl Default for TimeState {
	fn default() -> Self {
		Self {
			paused: false,
			scale: 1.0,
		}
	}
}

/// Dependency-injected policy supplying world time state and single-step requests to [`WorldClock`].
///
/// Inject [`TimeController`] for live editor/HTTP/inspector control, or a custom implementation for deterministic
/// tests, replays, or application-specific pause rules.
pub trait TimeSource: Send + Sync {
	/// Returns the desired [`TimeState`] for the current tick.
	fn state(&self) -> TimeState;

	/// Consumes one pending single-step request if queued.
	///
	/// Returns `Some(Some(delta))` to step by an explicit duration, `Some(None)` to step by the clock's default
	/// step/frame delta, or `None` when no step is pending.
	fn take_step(&self) -> Option<Option<MediaTime>>;
}

/// Dependency-injected observer notified whenever [`WorldClock`] observes a [`TimeState`] transition.
pub trait TimeSink {
	/// Called when world time pauses, resumes, or changes scale.
	fn on_time_state(&mut self, state: TimeState);
}

#[derive(Debug)]
struct ControllerInner {
	state: TimeState,
	pending_steps: u32,
	step_delta: Option<MediaTime>,
}

/// Thread-safe [`TimeSource`] shared between an application's [`WorldClock`] and control clients (editor, HTTP
/// inspector, or game code).
#[derive(Debug)]
pub struct TimeController {
	inner: Mutex<ControllerInner>,
}

impl Default for TimeController {
	fn default() -> Self {
		Self::new()
	}
}

impl TimeController {
	/// Creates a running controller at `1.0×` speed.
	pub fn new() -> Self {
		Self {
			inner: Mutex::new(ControllerInner {
				state: TimeState::default(),
				pending_steps: 0,
				step_delta: None,
			}),
		}
	}

	/// Returns the current [`TimeState`].
	pub fn state(&self) -> TimeState {
		self.inner.lock().state
	}

	/// Sets whether world time is paused and returns the resulting [`TimeState`].
	///
	/// Unpausing clears any unconsumed single-step requests.
	pub fn set_paused(&self, paused: bool) -> TimeState {
		let mut inner = self.inner.lock();
		Self::apply_paused(&mut inner, paused)
	}

	/// Toggles [`TimeState::paused`] and returns the resulting [`TimeState`].
	pub fn toggle_paused(&self) -> TimeState {
		let mut inner = self.inner.lock();
		let next = !inner.state.paused;
		Self::apply_paused(&mut inner, next)
	}

	fn apply_paused(inner: &mut ControllerInner, paused: bool) -> TimeState {
		inner.state.paused = paused;
		if !paused {
			inner.pending_steps = 0;
			inner.step_delta = None;
		}
		inner.state
	}

	/// Sets [`TimeState::scale`] after validating that it is finite and non-negative.
	pub fn set_scale(&self, scale: f32) -> Result<TimeState, String> {
		if !scale.is_finite() || scale < 0.0 {
			return Err(format!(
				"Time scale `{scale}` is invalid. The most likely cause is a negative, NaN, or infinite multiplier. Pass a finite scale of at least 0.0."
			));
		}
		let mut inner = self.inner.lock();
		inner.state.scale = scale;
		Ok(inner.state)
	}

	/// Pauses world time and queues `frames` single-step ticks (each advancing by `delta`, or the clock's default
	/// simulation/frame step when `None`).
	pub fn step(&self, frames: u32, delta: Option<MediaTime>) -> TimeState {
		let mut inner = self.inner.lock();
		inner.state.paused = true;
		if frames > 0 {
			inner.pending_steps = inner.pending_steps.saturating_add(frames);
			inner.step_delta = delta;
		}
		inner.state
	}
}

impl TimeSource for TimeController {
	fn state(&self) -> TimeState {
		self.state()
	}

	fn take_step(&self) -> Option<Option<MediaTime>> {
		let mut inner = self.inner.lock();
		if inner.pending_steps == 0 {
			return None;
		}
		inner.pending_steps -= 1;
		let delta = inner.step_delta;
		if inner.pending_steps == 0 {
			inner.step_delta = None;
		}
		Some(delta)
	}
}

/// Output of one [`WorldClock::advance`] call, separating wall frame pacing from world simulation time.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WorldTick {
	/// Unmodified wall/display frame delta for this tick.
	pub wall_delta: MediaTime,
	/// World simulation time (`delta == MediaTime::ZERO` while paused without a queued step).
	pub world: Time,
	/// World time state applied to this tick.
	pub state: TimeState,
	/// Whether [`Self::state`] changed since the previous tick.
	pub state_changed: bool,
}

impl WorldTick {
	/// Returns `true` when world time advanced on this tick (simulation systems should step).
	pub fn advances_simulation(self) -> bool {
		self.world.delta() > MediaTime::ZERO
	}
}

/// Pure, deterministic world-time accumulator driven by any injected [`TimeSource`].
#[derive(Clone, Copy, Debug)]
pub struct WorldClock {
	elapsed: MediaTime,
	last_state: TimeState,
}

impl Default for WorldClock {
	fn default() -> Self {
		Self::new()
	}
}

impl WorldClock {
	/// Creates a world clock starting at [`MediaTime::ZERO`] in the default running state.
	pub fn new() -> Self {
		Self {
			elapsed: MediaTime::ZERO,
			last_state: TimeState::default(),
		}
	}

	/// Returns accumulated world simulation time.
	pub fn elapsed(&self) -> MediaTime {
		self.elapsed
	}

	/// Returns the last observed [`TimeState`].
	pub fn state(&self) -> TimeState {
		self.last_state
	}

	/// Advances world time from a display `wall_delta` using `source`.
	pub fn advance(&mut self, wall_delta: MediaTime, default_step: Option<MediaTime>, source: &dyn TimeSource) -> WorldTick {
		let state = source.state();
		let state_changed = state != self.last_state;
		self.last_state = state;

		let world_delta = if let Some(explicit) = source.take_step() {
			let candidate = explicit
				.or(default_step)
				.unwrap_or_else(|| if wall_delta > MediaTime::ZERO { wall_delta } else { DEFAULT_SINGLE_STEP });
			candidate.max(MediaTime::ZERO)
		} else if state.paused || !state.scale.is_finite() || state.scale <= 0.0 {
			MediaTime::ZERO
		} else if (state.scale - 1.0).abs() <= f32::EPSILON {
			wall_delta.max(MediaTime::ZERO)
		} else {
			scale_media_time(wall_delta.max(MediaTime::ZERO), state.scale)
		};

		self.elapsed += world_delta;
		WorldTick {
			wall_delta,
			world: Time::new(self.elapsed, world_delta),
			state,
			state_changed,
		}
	}
}

/// Scales a non-negative `MediaTime` by a finite non-negative `scale`, rounded to the nearest tick.
fn scale_media_time(delta: MediaTime, scale: f32) -> MediaTime {
	let scaled = (delta.as_ticks() as f64) * f64::from(scale);
	if !scaled.is_finite() || scaled <= 0.0 {
		return MediaTime::ZERO;
	}
	if scaled >= i64::MAX as f64 {
		return MediaTime::MAX;
	}
	MediaTime::from_ticks(scaled.round() as i64)
}
