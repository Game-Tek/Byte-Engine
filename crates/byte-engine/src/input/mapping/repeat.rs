//! How a held action repeats: its mode, and the device class timing a mode falls back to. See
//! [Repeat](/docs/reference/input/actions#repeat).

use std::time::Duration;

/// The `Repeat` enum lets an action that steps through something while held, such as a list a D-pad moves through,
/// choose how its repeats are paced.
///
/// Give it to [`TickPolicy::OnChangeAndRepeat`](super::super::TickPolicy::OnChangeAndRepeat). `Repeat::default()`
/// repeats at a constant pace with the device class's timing, which suits most menus; use
/// [`Repeat::Exponential`] to speed up through long lists. See [Repeat modes](/docs/reference/input/actions#repeat-modes).
#[derive(Copy, Clone, Debug, PartialEq)]
pub enum Repeat {
	/// Repeats at one steady interval.
	Constant(ConstantRepeat),
	/// Starts at the same pace as constant and speeds up the longer the value is held.
	Exponential(ExponentialRepeat),
}

impl Default for Repeat {
	fn default() -> Self {
		Self::Constant(ConstantRepeat::default())
	}
}

/// The `ConstantRepeat` struct holds the values a constant [`Repeat`] sets; each one left `None` takes the device
/// class's.
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct ConstantRepeat {
	/// The time from a change of value to the first repeat.
	pub delay: Option<Duration>,
	/// The time between later repeats.
	pub interval: Option<Duration>,
}

/// The `ExponentialRepeat` struct holds the values an exponential [`Repeat`] sets; each one left `None` takes its
/// default.
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct ExponentialRepeat {
	/// The time from a change of value to the first repeat. Defaults to the device class's delay.
	pub delay: Option<Duration>,
	/// The time from the first repeat to the second. Defaults to the device class's interval.
	pub first_interval: Option<Duration>,
	/// What each interval is multiplied by to give the next, above 0 and up to 1. Defaults to
	/// [`ExponentialRepeat::FACTOR`].
	pub factor: Option<f32>,
	/// The interval the repeats stop speeding up at. Defaults to [`ExponentialRepeat::SHORTEST_INTERVAL`].
	pub shortest_interval: Option<Duration>,
}

impl ExponentialRepeat {
	/// The default factor. It isn't from a published source: with the default timing it reaches about 33 repeats
	/// per second at the twelfth repeat, about 1.2 seconds into a hold.
	pub const FACTOR: f32 = 0.9;
	/// The default shortest interval, about two frames at 60 frames per second.
	pub const SHORTEST_INTERVAL: Duration = Duration::from_millis(30);
}

/// The `RepeatTiming` struct holds the delay and interval a device class's held actions repeat at where their
/// [`Repeat`] mode sets none, such as the operating system's keyboard repeat settings for the keyboard.
///
/// Set it with [`InputCollector::set_repeat`](super::super::InputCollector::set_repeat).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct RepeatTiming {
	/// The time from a change of value to the first repeat.
	pub delay: Duration,
	/// The time between later repeats.
	pub interval: Duration,
}

impl RepeatTiming {
	/// The timing of a device class that sets none: those of Unity's UI input module.
	pub const DEFAULT: Self = Self {
		delay: Duration::from_millis(500),
		interval: Duration::from_millis(100),
	};
}

impl RepeatTiming {
	/// The timing of a device class whose held actions don't repeat unless their [`Repeat`] mode sets its own times,
	/// such as a keyboard whose repeating the user turned off.
	pub const OFF: Self = Self {
		delay: Duration::MAX,
		interval: Duration::MAX,
	};
}

impl Default for RepeatTiming {
	fn default() -> Self {
		Self::DEFAULT
	}
}

impl Repeat {
	/// The time from a change of value to the first repeat, for a value from a device class repeating at `class`.
	pub(in super::super) fn delay(&self, class: RepeatTiming) -> Duration {
		match self {
			Self::Constant(constant) => constant.delay,
			Self::Exponential(exponential) => exponential.delay,
		}
		.unwrap_or(class.delay)
	}

	/// The time from repeat `n` to the next, counting the first repeat as 0.
	pub(in super::super) fn interval(&self, class: RepeatTiming, n: u32) -> Duration {
		match self {
			Self::Constant(constant) => constant.interval.unwrap_or(class.interval),
			Self::Exponential(exponential) => {
				let first = exponential.first_interval.unwrap_or(class.interval);
				let shortest = exponential.shortest_interval.unwrap_or(ExponentialRepeat::SHORTEST_INTERVAL);
				let factor = exponential.factor.unwrap_or(ExponentialRepeat::FACTOR);
				// The power saturates at a tiny factor long before `n` leaves `i32`, so the cast clamps harmlessly.
				first.mul_f32(factor.powi(n.min(i32::MAX as u32) as i32)).max(shortest)
			}
		}
	}
}
