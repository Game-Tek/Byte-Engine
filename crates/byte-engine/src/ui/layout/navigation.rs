//! Chooses where a directional focus move lands, from element boxes alone.
//!
//! The rules are Android's `FocusFinder` ones, with its constants: a candidate must lie in the direction of the move,
//! a candidate in the source's beam beats one outside it, and otherwise the lower weighted distance wins. See
//! [Directional moves](/docs/reference/gui/focus#directional-moves). The engine picks the source and the candidates; this
//! module only compares boxes.

use crate::ui::Geometry;

/// The `Direction` enum names where a directional focus move goes, such as the D-pad button or arrow key a player
/// pressed.
///
/// Pass it to [`crate::ui::Engine::move_focus`]. Down is the direction of growing y.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Direction {
	Up,
	Down,
	Left,
	Right,
}

/// Returns the candidate a move from `source` in `direction` lands on, or `None` when none lies that way.
///
/// Candidates come in layout order, each with its box; of two that tie, the earlier wins.
pub(crate) fn nearest<T>(
	direction: Direction,
	source: Geometry,
	candidates: impl IntoIterator<Item = (T, Geometry)>,
) -> Option<T> {
	let source = Bounds::facing(source, direction);
	// Left and right moves always prefer a candidate in the beam: rows of controls read as rows.
	let horizontal = matches!(direction, Direction::Left | Direction::Right);
	let mut best: Option<(T, Bounds)> = None;
	for (candidate, geometry) in candidates {
		let bounds = Bounds::facing(geometry, direction);
		// Only a strictly better candidate replaces the best so far, so ties keep layout order.
		if in_direction(source, bounds) && best.as_ref().is_none_or(|(_, best)| beats(source, bounds, *best, horizontal)) {
			best = Some((candidate, bounds));
		}
	}
	best.map(|(candidate, _)| candidate)
}

/// Returns the candidate whose box center is nearest `from`, the center of the box focus is leaving, or the first
/// candidate when there's no such box. See [Kept focus](/docs/reference/gui/focus#kept-focus).
///
/// Candidates come in layout order, each with its box; of two that tie, the earlier wins.
pub(crate) fn closest<T>(from: Option<(f32, f32)>, candidates: impl IntoIterator<Item = (T, Geometry)>) -> Option<T> {
	let mut candidates = candidates.into_iter();
	let Some(from) = from else {
		return candidates.next().map(|(candidate, _)| candidate);
	};
	let mut best: Option<(T, f32)> = None;
	for (candidate, geometry) in candidates {
		let (x, y) = center(geometry);
		let distance = (x - from.0).powi(2) + (y - from.1).powi(2);
		// Only a strictly nearer candidate replaces the best so far, so ties keep layout order.
		if best.as_ref().is_none_or(|(_, best)| distance < *best) {
			best = Some((candidate, distance));
		}
	}
	best.map(|(candidate, _)| candidate)
}

/// Returns the center of `geometry`'s box.
pub(crate) fn center(geometry: Geometry) -> (f32, f32) {
	(geometry.x() + geometry.width() * 0.5, geometry.y() + geometry.height() * 0.5)
}

/// The `Bounds` struct is a box by its edges, turned so the move points toward growing y, so each rule is written
/// once, for down.
#[derive(Clone, Copy)]
struct Bounds {
	left: f32,
	top: f32,
	right: f32,
	bottom: f32,
}

impl Bounds {
	/// Turns `geometry` for a move in `direction`: up flips y, right swaps the axes, and left swaps them and flips
	/// the new y. The minor axis may come out mirrored, which no rule depends on, since they compare minor extents and
	/// distances only.
	fn facing(geometry: Geometry, direction: Direction) -> Self {
		let (left, top) = (geometry.x(), geometry.y());
		let (right, bottom) = (left + geometry.width(), top + geometry.height());
		match direction {
			Direction::Down => Self {
				left,
				top,
				right,
				bottom,
			},
			Direction::Up => Self {
				left,
				top: -bottom,
				right,
				bottom: -top,
			},
			Direction::Right => Self {
				left: top,
				top: left,
				right: bottom,
				bottom: right,
			},
			Direction::Left => Self {
				left: top,
				top: -right,
				right: bottom,
				bottom: -left,
			},
		}
	}
}

/// Reports whether `candidate` lies in the direction of the move, which every chosen container must.
fn in_direction(source: Bounds, candidate: Bounds) -> bool {
	(source.top < candidate.top || source.bottom <= candidate.top) && source.bottom < candidate.bottom
}

/// Reports whether `a` is a better place than `b` for the move; both lie in its direction.
fn beats(source: Bounds, a: Bounds, b: Bounds, horizontal: bool) -> bool {
	if beam_beats(source, a, b, horizontal) {
		return true;
	}
	if beam_beats(source, b, a, horizontal) {
		return false;
	}
	weighted_distance(source, a) < weighted_distance(source, b)
}

/// Reports whether `candidate` is in the beam of `source` for a move in `direction`: it overlaps the source on the
/// axis across the move. See [Tree order](/docs/reference/gui/focus#tree-order).
pub(crate) fn in_line(direction: Direction, source: Geometry, candidate: Geometry) -> bool {
	in_beam(Bounds::facing(source, direction), Bounds::facing(candidate, direction))
}

/// Reports whether `a` wins over `b` because `a` sits in the source's beam and `b` doesn't.
fn beam_beats(source: Bounds, a: Bounds, b: Bounds, horizontal: bool) -> bool {
	if !in_beam(source, a) || in_beam(source, b) {
		return false;
	}
	// A candidate outside the beam that doesn't lie wholly past the source's leading edge is never closer.
	let b_beyond = source.bottom <= b.top;
	!b_beyond || horizontal || major_distance(source, a) < far_major_distance(source, b)
}

/// Reports whether `candidate` overlaps the source's extent on the minor axis, edges included.
fn in_beam(source: Bounds, candidate: Bounds) -> bool {
	candidate.right >= source.left && candidate.left <= source.right
}

/// The gap from the source's leading edge to the candidate's facing edge, at least 0.
fn major_distance(source: Bounds, candidate: Bounds) -> f32 {
	(candidate.top - source.bottom).max(0.0)
}

/// The distance from the source's leading edge to the candidate's far edge, at least 1.
fn far_major_distance(source: Bounds, candidate: Bounds) -> f32 {
	(candidate.bottom - source.bottom).max(1.0)
}

/// Weighs the major distance 13 times more than the minor one, squared, as `FocusFinder` does, so moves prefer what
/// lies straight ahead.
fn weighted_distance(source: Bounds, candidate: Bounds) -> f32 {
	let major = major_distance(source, candidate);
	let minor = (candidate.left + candidate.right - source.left - source.right) / 2.0;
	13.0 * major * major + minor * minor
}
