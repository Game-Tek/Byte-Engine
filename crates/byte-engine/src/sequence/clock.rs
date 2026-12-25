//! The pure rules of a sequence player's clock: how an advance moves its time past holds, and which markers a move
//! crosses. The system owns the state; these functions only compute from it, so the rules test on their own.
//!
//! See [clock](/docs/reference/sequences#clock), [holds](/docs/reference/sequences#holds), and
//! [markers](/docs/reference/sequences#markers).

use crate::MediaTime;

/// The `Advanced` struct is where one advance leaves a player.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Advanced {
	pub time: MediaTime,
	/// The hold the advance stopped at, as an index into the sequence's holds.
	pub held: Option<usize>,
}

/// Moves `time` by `delta` within `[0, duration]`, stopping at the first unreleased hold forward of it.
///
/// `holds` are the holds' times in ascending order and `released` says which gameplay released. A player resting at
/// an unreleased hold stays there. Playing backward crosses no holds.
pub(crate) fn advance(
	time: MediaTime,
	delta: MediaTime,
	duration: MediaTime,
	holds: &[MediaTime],
	released: &[bool],
) -> Advanced {
	let duration = duration.max(MediaTime::ZERO);
	let shifted = MediaTime::from_ticks(time.as_ticks().saturating_add(delta.as_ticks()));
	if delta < MediaTime::ZERO {
		return Advanced {
			time: shifted.max(MediaTime::ZERO),
			held: None,
		};
	}
	let target = shifted.min(duration);
	// Holds at or after `time` in order; one at `time` itself is one the player rests at.
	let first = holds.partition_point(|hold| *hold < time);
	let blocking = (first..holds.len())
		.take_while(|&index| holds[index] <= target)
		.find(|&index| !released.get(index).copied().unwrap_or(false));
	match blocking {
		Some(index) => Advanced {
			time: holds[index],
			held: Some(index),
		},
		None => Advanced {
			time: target,
			held: None,
		},
	}
}

/// Returns the indices of the markers a move from `from` to `to` crosses, in the order they fire.
///
/// Forward, the markers after `from` and at or before `to`, in time order; backward, those at or after `to` and
/// before `from`, in reverse time order. `markers` are the markers' times in ascending order, each beside whatever
/// identifies it.
pub(crate) fn crossed<T>(markers: &[(MediaTime, T)], from: MediaTime, to: MediaTime) -> CrossedMarkers {
	if to >= from {
		CrossedMarkers {
			range: markers.partition_point(|(marker, _)| *marker <= from)..markers.partition_point(|(marker, _)| *marker <= to),
			reverse: false,
		}
	} else {
		CrossedMarkers {
			range: markers.partition_point(|(marker, _)| *marker < to)..markers.partition_point(|(marker, _)| *marker < from),
			reverse: true,
		}
	}
}

/// The `CrossedMarkers` struct iterates the markers one move crosses without collecting them.
pub(crate) struct CrossedMarkers {
	range: std::ops::Range<usize>,
	reverse: bool,
}

impl Iterator for CrossedMarkers {
	type Item = usize;

	fn next(&mut self) -> Option<usize> {
		if self.reverse {
			self.range.next_back()
		} else {
			self.range.next()
		}
	}
}

/// Scales a step's delta by a player's rate, rounding to the nearest tick so equal steps advance equally.
pub(crate) fn scaled(delta: MediaTime, rate: f32) -> MediaTime {
	if !rate.is_finite() {
		return MediaTime::ZERO;
	}
	if rate == 1.0 {
		return delta;
	}
	let product = (delta.as_ticks() as f64 * f64::from(rate)).round();
	let ticks = if product >= i64::MAX as f64 {
		i64::MAX
	} else if product <= i64::MIN as f64 {
		i64::MIN
	} else {
		product as i64
	};
	MediaTime::from_ticks(ticks)
}

#[cfg(test)]
mod tests {
	use super::{Advanced, advance, crossed};
	use crate::MediaTime;

	fn s(seconds: i64) -> MediaTime {
		MediaTime::from_seconds(seconds)
	}

	#[test]
	fn an_advance_clamps_to_the_duration_and_to_zero_backward() {
		assert_eq!(advance(s(9), s(2), s(10), &[], &[]), Advanced { time: s(10), held: None });
		assert_eq!(
			advance(s(1), s(-2), s(10), &[s(0)], &[false]),
			Advanced { time: s(0), held: None }
		);
	}

	#[test]
	fn an_advance_stops_at_the_first_unreleased_hold_and_rests_there() {
		let holds = [s(2), s(4)];
		assert_eq!(advance(s(1), s(5), s(10), &holds, &[false, false]).time, s(2));
		assert_eq!(
			advance(s(2), s(5), s(10), &holds, &[false, false]).time,
			s(2),
			"a held player rests"
		);
		assert_eq!(
			advance(s(2), s(5), s(10), &holds, &[true, false]),
			Advanced {
				time: s(4),
				held: Some(1)
			}
		);
		assert_eq!(advance(s(2), s(5), s(10), &holds, &[true, true]).time, s(7));
		assert_eq!(
			advance(s(0), s(1), s(10), &[s(0)], &[false]).held,
			Some(0),
			"a hold at the start holds"
		);
	}

	#[test]
	fn crossing_is_half_open_and_reverses_backward() {
		let markers = [(s(1), ()), (s(2), ()), (s(2), ()), (s(3), ())];
		assert_eq!(crossed(&markers, s(1), s(2)).collect::<Vec<_>>(), [1, 2]);
		assert_eq!(crossed(&markers, s(0), s(1)).collect::<Vec<_>>(), [0]);
		assert_eq!(crossed(&markers, s(2), s(2)).count(), 0, "standing still crosses nothing");
		assert_eq!(
			crossed(&markers, s(3), s(2)).collect::<Vec<_>>(),
			[2, 1],
			"backward fires [to, from)"
		);
	}

	#[test]
	fn scaled_and_advance_saturate_without_overflow_for_extreme_rates() {
		use super::scaled;

		let huge_forward = scaled(s(1), f32::MAX);
		assert_eq!(huge_forward, MediaTime::MAX);
		assert_eq!(
			advance(s(5), huge_forward, s(10), &[], &[]),
			Advanced {
				time: s(10),
				held: None,
			}
		);

		let huge_backward = scaled(s(1), -f32::MAX);
		assert_eq!(huge_backward, MediaTime::MIN);
		assert_eq!(
			advance(s(5), huge_backward, s(10), &[], &[]),
			Advanced {
				time: s(0),
				held: None,
			}
		);

		assert_eq!(scaled(s(1), f32::NAN), MediaTime::ZERO);
		assert_eq!(scaled(s(1), f32::INFINITY), MediaTime::ZERO);
		// Negative duration clamps to zero and short released slices do not panic.
		assert_eq!(
			advance(s(0), s(5), s(-1), &[s(2)], &[]),
			Advanced {
				time: s(0),
				held: None,
			}
		);
	}
}
