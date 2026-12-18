//! Clip events: named moments of a clip, such as a foot landing, that the animation system tells gameplay about as
//! playback passes them.

/// The `AnimationEventId` struct identifies a clip event by its name, so gameplay can tell which event an
/// [`AnimationEvent`](super::system::AnimationEvent) carries without comparing strings.
///
/// Build one from the name a clip's sidecar gives the event, usually as a `const`, and compare it with
/// [`AnimationEvent::event`](super::system::AnimationEvent::event):
///
/// ```
/// use byte_engine::animation::AnimationEventId;
///
/// const LEFT_FOOT: AnimationEventId = AnimationEventId::named("foot.left");
/// assert_ne!(LEFT_FOOT, AnimationEventId::named("foot.right"));
/// ```
///
/// The identifier is the name's 64-bit FNV-1a hash, as the
/// [animation reference](/docs/reference/animation/animators#events) specifies.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct AnimationEventId(u64);

impl AnimationEventId {
	/// Returns the identifier of the event called `name`.
	pub const fn named(name: &str) -> Self {
		Self(fnv1a(name))
	}
}

/// Returns the 64-bit FNV-1a hash of `name`'s UTF-8 bytes, the identifier every named moment uses: clip events and
/// sequence markers alike.
pub(crate) const fn fnv1a(name: &str) -> u64 {
	const OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
	const PRIME: u64 = 0x0000_0100_0000_01b3;
	let bytes = name.as_bytes();
	let mut hash = OFFSET;
	let mut index = 0;
	while index < bytes.len() {
		hash = (hash ^ bytes[index] as u64).wrapping_mul(PRIME);
		index += 1;
	}
	hash
}

/// The `ClipMark` struct places one event on a clip for playback to find: where it sits, as a phase of the clip.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct ClipMark {
	/// The event's phase, from 0 at the clip's start up to 1 at its end; below 1 on a looping clip.
	pub(crate) phase: f32,
	pub(crate) event: AnimationEventId,
}

/// Places `events`, given as seconds sorted by time, on a clip of `duration` seconds as phases. A clip of zero
/// duration has no moments to place them at.
pub(crate) fn pack_marks(
	events: &[resource_management::resources::geometry::animation::ClipEvent],
	duration: f32,
) -> Box<[ClipMark]> {
	if duration <= 0.0 {
		return Box::default();
	}
	events
		.iter()
		.map(|event| ClipMark {
			phase: (event.time / duration).clamp(0.0, 1.0),
			event: AnimationEventId::named(&event.name),
		})
		.collect()
}

/// Returns `marks`, sorted by phase, as a clip played with `looping` meets them: a looping clip's end is its start,
/// so a mark there moves to phase 0.
pub(crate) fn playback_marks(marks: &[ClipMark], looping: bool) -> Box<[ClipMark]> {
	let mut marks: Box<[ClipMark]> = marks
		.iter()
		.map(|mark| ClipMark {
			phase: if looping && mark.phase >= 1.0 { 0.0 } else { mark.phase },
			..*mark
		})
		.collect();
	// Only end marks moved, to the front; a stable sort keeps the rest in authored order.
	marks.sort_by(|left, right| left.phase.total_cmp(&right.phase));
	marks
}

/// Calls `fire` with each of `marks`, sorted by phase, that an advance from phase `from` across `wraps` loop wraps to
/// phase `to` passes, in playback order. `inclusive` also counts the marks at `from`, as a motion's first advance does.
pub(crate) fn crossed_marks(
	marks: &[ClipMark],
	from: f32,
	to: f32,
	wraps: usize,
	inclusive: bool,
	mut fire: impl FnMut(&ClipMark),
) {
	if marks.is_empty() {
		return;
	}
	// On the unwrapped phase axis the advance covers (from, to + wraps]; cycle k holds each mark at phase + k.
	let end = to + wraps as f32;
	for cycle in 0..=wraps {
		let offset = cycle as f32;
		for mark in marks {
			let at = mark.phase + offset;
			let after_start = at > from || (inclusive && at == from);
			if after_start && at <= end {
				fire(mark);
			}
		}
	}
}

/// Most events an animator fires in one step.
pub(crate) const EVENTS_PER_STEP: usize = 8;

/// The `FiredEvent` struct is one event an animator fired in a step, which the animation system posts as an
/// [`AnimationEvent`](super::system::AnimationEvent).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct FiredEvent {
	pub(crate) event: AnimationEventId,
	pub(crate) state: crate::animation::graph::AnimationStateId,
	pub(crate) weight: f32,
}

/// The `StepEvents` struct collects the events one animator fires in a step, in playback order, without allocating.
#[derive(Default)]
pub(crate) struct StepEvents {
	fired: smallvec::SmallVec<[FiredEvent; EVENTS_PER_STEP]>,
	/// Whether the animator has reported firing more than [`EVENTS_PER_STEP`] in a step; it reports that once.
	reported: bool,
}

impl StepEvents {
	/// Forgets the previous step's events.
	pub(crate) fn clear(&mut self) {
		self.fired.clear();
	}

	/// Records `fired`, or drops it once the step holds [`EVENTS_PER_STEP`] events.
	pub(crate) fn push(&mut self, fired: FiredEvent) {
		if self.fired.len() < EVENTS_PER_STEP {
			self.fired.push(fired);
			return;
		}
		if !self.reported {
			self.reported = true;
			log::warn!(
				"An animator fired more than {EVENTS_PER_STEP} clip events in one step and dropped the rest. The most likely cause is clip events closer together than one frame, or a very long step. Space the clip's events further apart."
			);
		}
	}

	/// Returns the step's events in playback order.
	pub(crate) fn as_slice(&self) -> &[FiredEvent] {
		&self.fired
	}
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn names_hash_with_fnv_1a() {
		// The published FNV-1a 64 test vectors.
		assert_eq!(AnimationEventId::named("").0, 0xcbf2_9ce4_8422_2325);
		assert_eq!(AnimationEventId::named("a").0, 0xaf63_dc4c_8601_ec8c);
		assert_eq!(AnimationEventId::named("foobar").0, 0x8594_4171_f739_67e8);
	}
}
