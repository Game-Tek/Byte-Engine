//! The scroll position of every container with a scroll, and the input that moves it; see
//! [Scrolling](/docs/reference/gui/layout#scrolling).
//!
//! This module turns scroll deltas, a scrolling gesture, flings, springs, and component requests into each
//! container's position and drawn position, and writes them into the tree as visual edits. The physics are the pure
//! functions of [`crate::ui::scroll`]; the visual pass applies what this module writes.

use super::*;
use crate::{
	accessibility::MotionPreference,
	simulation::time::MediaTime,
	ui::{
		Animatable, Animation, Scroll, Spring, UiPoint, UiVector, Values,
		flow::Offset,
		layout::visual_transform::Affine2,
		scroll::{VelocityTracker, band, decay, projection, unband_place},
	},
};

/// How long a container with snap waits after the last scroll delta before it snaps.
const SNAP_WAIT_MILLISECONDS: f64 = 100.0;
/// A fling stops once the distance it has left is under this many layout units.
const FLING_REST: f32 = 0.5;
/// How far, in layout units, a box may reach past the visible part and still count as shown, so float error in a
/// layout never makes a snap point fail to show the box it lines up.
const SHOW_TOLERANCE: f32 = 1e-3;

/// The `ScrollLayout` struct is what scrolling reads from the last layout: each element's place and size, and the
/// transforms that turn pointer motion into a container's units.
pub(super) struct ScrollLayout<'a> {
	/// The elements the last layout placed, before visual transforms.
	placement: &'a [LayoutElement],
	/// Each tree index's offset into `placement`, or `usize::MAX` when it wasn't placed.
	indices: &'a [usize],
	/// Each tree index's transform from the last visual pass.
	transforms: &'a [Affine2],
}

impl<'a> ScrollLayout<'a> {
	pub(super) fn new(placement: &'a [LayoutElement], indices: &'a [usize], transforms: &'a [Affine2]) -> Self {
		Self {
			placement,
			indices,
			transforms,
		}
	}
}

/// The `ScrollInput` struct is the pointer input one step applies.
pub(super) struct ScrollInput<'a> {
	/// Where the held pointer is, in layout units, while a gesture is held.
	pub(super) pointer: Option<UiPoint>,
	/// The scroll deltas queued since the last step.
	pub(super) deltas: &'a [UiVector],
	/// The element under the pointer, which deltas scroll.
	pub(super) over: Option<Id>,
}

/// The `ScrollMotion` struct owns the scroll of every container that was scrolled, keyed by id, and the gesture that
/// scrolls one of them, so the runtime answers scroll-change waits and the engine applies input in one place.
#[derive(Default)]
pub(in crate::ui::layout) struct ScrollMotion {
	states: HashMap<Id, State>,
	gesture: Option<Gesture>,
	/// The element the pointer last pressed, which anchoring prefers while it stays visible inside a scroll container.
	interacted: Option<Id>,
	/// Whether scroll state or interaction changed since anchors were last refreshed.
	anchors_dirty: bool,
	/// Milliseconds of frame time since the engine started, which pointer samples and snap waits are timed by.
	clock: f64,
}

/// The `Anchor` struct records a visible element's content-space offset before a layout change so [`ScrollMotion::fit`]
/// can shift the scroll by the same delta and keep that element still on screen.
#[derive(Clone, Copy)]
struct Anchor {
	element: Id,
	/// The element's offset from its scroll container's origin in the previous layout.
	before: [f32; 2],
}

/// One container's scroll. A container with a scroll and no state stands at 0.
struct State {
	/// The position, which hits follow, as the target, and where the content is drawn, a spring heading to the
	/// position after a jump, as the current value.
	drawn: Animation<Offset, Spring>,
	/// A fling's speed on each axis, in layout units per millisecond, or 0.
	speed: [f32; 2],
	/// When the last scroll delta landed, while a snap waits for the deltas to stop.
	snap_after: Option<f64>,
	/// The offset a component asked for, applied at the next step.
	requested: Option<Offset>,
	/// The element to keep still across the next layout change, captured while the tree and layout matched.
	anchor: Option<Anchor>,
}

impl State {
	fn new() -> Self {
		Self {
			drawn: Animation::new(Offset::new(0, 0), Spring::default()),
			speed: [0.0; 2],
			snap_after: None,
			requested: None,
			anchor: None,
		}
	}

	/// The position on each axis.
	fn position(&self) -> [f32; 2] {
		lanes(self.drawn.target())
	}

	/// Puts the position at `position` and draws the content there, at rest, as a gesture or a delta moves it.
	fn place(&mut self, position: [f32; 2]) {
		self.drawn.snap(offset(position));
	}

	/// Whether the content flings or its drawn position springs.
	fn in_motion(&self) -> bool {
		self.speed != [0.0; 2] || !self.drawn.is_settled()
	}
}

/// The pointer gesture that scrolls one container.
struct Gesture {
	owner: Id,
	/// Where the pointer was when the gesture started scrolling, in layout units.
	origin: UiPoint,
	/// The position the content had then, before any rubber band, so content grabbed past an end continues from where
	/// it was drawn.
	from: [f32; 2],
	tracker: VelocityTracker,
	/// How the gesture ended, once it did.
	release: Option<Release>,
}

/// How a scrolling gesture ends.
#[derive(Clone, Copy)]
enum Release {
	/// The pointer was let go here, and the content flings at its speed.
	At(UiPoint),
	/// The gesture was cancelled: the content stays where it stands, with no speed.
	Cancel,
}

/// What the last layout says about one scrolling container.
#[derive(Clone, Copy)]
struct Range {
	scroll: Scroll,
	/// The largest position on each axis, 0 on an axis the scroll doesn't include.
	end: [f32; 2],
	/// The logical size, which the rubber band stretches against.
	dimension: [f32; 2],
}

impl ScrollMotion {
	/// Reports whether a scroll flings, springs, waits to snap or for a request, or has a release to apply, so the
	/// engine asks for another frame.
	pub(super) fn moving(&self) -> bool {
		self.gesture.as_ref().is_some_and(|gesture| gesture.release.is_some())
			|| self
				.states
				.values()
				.any(|state| state.requested.is_some() || state.snap_after.is_some() || state.in_motion())
	}

	/// Returns the position and drawn position of the container `id`, as a scroll-change wait reads them.
	pub(super) fn values(&self, id: Id) -> Values<Offset> {
		self.states.get(&id).map_or_else(Values::default, |state| state.drawn.values())
	}

	/// Asks the container `id` to head to `offset`, which the next step keeps within its range. A container no layout has
	/// placed yet starts there instead; see [`Self::fit`].
	pub(super) fn scroll_to(&mut self, id: Id, offset: Offset) {
		if !offset.x().is_finite() || !offset.y().is_finite() {
			return;
		}
		self.states.entry(id).or_insert_with(State::new).requested = Some(offset);
	}

	/// Moves the place the container `id` heads to by `by`, from where a request already heads it or else from its
	/// position, so requests that arrive before a step add up. The next step keeps it within the range.
	pub(super) fn scroll_by(&mut self, id: Id, by: Offset) {
		if !by.x().is_finite() || !by.y().is_finite() {
			return;
		}
		let state = self.states.entry(id).or_insert_with(State::new);
		let from = state.requested.map_or_else(|| state.position(), lanes);
		let next = Offset::new(from[0] + by.x(), from[1] + by.y());
		if !next.x().is_finite() || !next.y().is_finite() {
			return;
		}
		state.requested = Some(next);
	}

	/// Scrolls each container with a scroll among `target`'s ancestors, innermost first, so `target`'s box from the
	/// last layout shows, as focus that lands on it asks. See [Reveal](/docs/reference/gui/focus#reveal).
	pub(super) fn reveal(&mut self, tree: &RetainedTree, layout: &ScrollLayout, target: Id) {
		let Some(element) = tree
			.index_of_id(target)
			.and_then(|index| layout.placement.get(*layout.indices.get(index)?))
		else {
			return;
		};
		let held = self.gesture.as_ref().map(|gesture| gesture.owner);
		let length = [element.size.x(), element.size.y()];
		// How far the containers already revealed, inside the one at hand, move the box.
		let mut moved = [0.0; 2];
		for ancestor in tree.ancestors_in_layer(target).skip(1) {
			let Some((index, range)) = range_of(tree, layout, ancestor) else {
				continue;
			};
			let container = layout.placement[layout.indices[index]].position;
			let padding = padding_of(tree, index);
			let state = self.states.entry(ancestor).or_insert_with(State::new);
			let position = state.requested.map_or_else(|| state.position(), lanes);
			// The box's start as an offset into the container's content.
			let start = [
				element.position.x() - container.x() - moved[0],
				element.position.y() - container.y() - moved[1],
			];
			let edge = within(
				&range,
				[0, 1].map(|axis| nearest_edge(start[axis], length[axis], position[axis], range.dimension[axis], padding[axis])),
			);
			let to = if range.scroll.snap {
				// A snap point that shows the whole box, nearest the edge; otherwise the one that starts the box.
				let shows = |point: &[f32; 2]| {
					(0..2).all(|axis| {
						start[axis] >= point[axis] + padding[axis] - SHOW_TOLERANCE
							&& start[axis] + length[axis]
								<= point[axis] + range.dimension[axis] - padding[axis] + SHOW_TOLERANCE
					})
				};
				nearest(snap_points(tree, layout, index, &range).filter(shows), edge).unwrap_or_else(|| {
					let aligned = [0, 1].map(|axis| start[axis] - padding[axis]);
					nearest_snap(tree, layout, index, &range, aligned)
				})
			} else {
				edge
			};
			// A container a gesture holds stays where the pointer has it.
			let to = if Some(ancestor) == held { position } else { to };
			if to != position {
				state.requested = Some(offset(to));
			}
			moved = [0, 1].map(|axis| moved[axis] + to[axis]);
		}
	}

	/// Returns the innermost container with a scroll, among `source` and its ancestors, whose scroll is moving, so a
	/// press on moving content can stop it.
	pub(super) fn moving_owner(&self, tree: &RetainedTree, source: Id) -> Option<Id> {
		innermost_scroll(tree, source, |id, _| self.states.get(&id).is_some_and(State::in_motion))
	}

	/// Records the element the pointer last pressed so scroll anchoring prefers keeping it under the pointer during
	/// subsequent layout animations (such as collapsing a section after clicking its toggle).
	pub(super) fn note_interaction(&mut self, element: Option<Id>) {
		if self.interacted != element {
			self.interacted = element;
			self.anchors_dirty = true;
		}
	}

	/// Captures each scrolled container's anchor element while `tree` and `layout` match 1-to-1, so the next layout
	/// change can keep visible content still on screen.
	pub(super) fn refresh_anchors(&mut self, tree: &RetainedTree, layout: &ScrollLayout) {
		if !self.anchors_dirty || self.states.is_empty() {
			self.anchors_dirty = false;
			return;
		}
		self.anchors_dirty = false;
		let held = self.gesture.as_ref().map(|gesture| gesture.owner);
		let interacted = self.interacted;
		for (&id, state) in self.states.iter_mut() {
			state.anchor = if Some(id) != held
				&& state.requested.is_none()
				&& let Some((index, range)) = range_of(tree, layout, id)
			{
				pick_anchor(tree, layout, id, index, &range, state.position(), interacted)
			} else {
				None
			};
		}
	}

	/// Starts a gesture that scrolls `owner` from the pointer at `origin`. The content stops where it's drawn and
	/// follows the pointer from there.
	pub(super) fn begin(&mut self, owner: Id, origin: UiPoint, tree: &RetainedTree, layout: &ScrollLayout) {
		self.interacted = None;
		let range = range_of(tree, layout, owner).map(|(_, range)| range);
		let state = self.states.entry(owner).or_insert_with(State::new);
		let drawn = lanes(state.drawn.current());
		state.place(drawn);
		state.speed = [0.0; 2];
		state.snap_after = None;
		state.requested = None;
		let from =
			[0, 1].map(|axis| range.map_or(drawn[axis], |range| unband_place(drawn[axis], range.end[axis], range.dimension[axis])));
		let mut tracker = VelocityTracker::new();
		tracker.push(self.clock, origin.x, origin.y);
		self.gesture = Some(Gesture {
			owner,
			origin,
			from,
			tracker,
			release: None,
		});
	}

	/// Ends the gesture with the pointer let go at `point`; the next step flings, snaps, or springs back.
	pub(super) fn release(&mut self, point: UiPoint) {
		if let Some(gesture) = self.gesture.as_mut() {
			gesture.release = Some(Release::At(point));
		}
	}

	/// Ends the gesture without a speed, as a cancel does; the content stays, or springs back past an end.
	pub(super) fn cancel(&mut self) {
		if let Some(gesture) = self.gesture.as_mut() {
			gesture.release = Some(Release::Cancel);
		}
	}

	/// Moves every scroll by one frame of `elapsed`: the held gesture follows `pointer`, each delta in `deltas` lands
	/// on the container under `over` that can take it, and flings, springs, snaps, and requests advance. Writes each
	/// position into the tree and returns whether any scroll-change wait may see a new value.
	pub(super) fn step(
		&mut self,
		tree: &mut RetainedTree,
		layout: &ScrollLayout,
		input: ScrollInput,
		elapsed: MediaTime,
		motion: MotionPreference,
	) -> bool {
		let ScrollInput { pointer, deltas, over } = input;
		let milliseconds = elapsed.as_seconds_f64() * 1000.0;
		if milliseconds.is_finite() && milliseconds > 0.0 {
			self.clock += milliseconds;
		}
		// An idle frame, the common one, touches no state.
		if self.gesture.is_none() && deltas.is_empty() && !self.moving() {
			return false;
		}
		self.step_gesture(tree, layout, pointer);
		for &delta in deltas {
			self.land_delta(tree, layout, over, delta);
		}
		let held = self.gesture.as_ref().map(|gesture| gesture.owner);
		let frame = Frame {
			clock: self.clock,
			elapsed,
			motion,
		};
		for (&id, state) in self.states.iter_mut() {
			if Some(id) == held {
				continue;
			}
			let Some((index, range)) = range_of(tree, layout, id) else {
				continue;
			};
			advance(state, &range, frame, |to| nearest_snap(tree, layout, index, &range, to));
		}
		let changed = self.publish(tree);
		if changed {
			self.anchors_dirty = true;
		}
		changed
	}

	/// Moves the gesture's content to follow the pointer, or applies its release.
	fn step_gesture(&mut self, tree: &RetainedTree, layout: &ScrollLayout, pointer: Option<UiPoint>) {
		let Some(gesture) = self.gesture.as_mut() else {
			return;
		};
		let Some((index, range)) = range_of(tree, layout, gesture.owner) else {
			// The container left the layout or lost its scroll, so nothing is left to scroll.
			self.gesture = None;
			return;
		};
		// A cancel carries no pointer: the content ends where it stands.
		let point = match gesture.release {
			Some(Release::At(point)) => Some(point),
			Some(Release::Cancel) => None,
			None if pointer.is_some() => pointer,
			None => return,
		};
		let transform = layout.transforms.get(index).copied().unwrap_or_else(Affine2::identity);
		let state = self.states.entry(gesture.owner).or_insert_with(State::new);
		if let Some(point) = point {
			gesture.tracker.push(self.clock, point.x, point.y);
			let moved = transform.local_offset(point.x - gesture.origin.x, point.y - gesture.origin.y);
			let moved = [moved.0, moved.1];
			let mut position = state.position();
			for axis in 0..2 {
				if range.scroll.axes[axis] {
					position[axis] = band(gesture.from[axis] - moved[axis], range.end[axis], range.dimension[axis]);
				}
			}
			state.place(position);
		}
		let Some(release) = gesture.release else {
			return;
		};
		let velocity = match release {
			Release::At(_) => gesture.tracker.velocity(),
			Release::Cancel => [0.0; 2],
		};
		// The content follows the pointer, so it moves the other way the position grows.
		let velocity = transform.local_offset(velocity[0], velocity[1]);
		let speed = [-velocity.0, -velocity.1];
		self.gesture = None;
		release_state(state, &range, tree, layout, index, speed);
	}

	/// Moves the content of the innermost container with a scroll, among `over` and its ancestors, that can still
	/// move toward `delta`. The position stays within the range, and a fling or a spring stops there.
	fn land_delta(&mut self, tree: &RetainedTree, layout: &ScrollLayout, over: Option<Id>, delta: UiVector) {
		let delta = [delta.x, delta.y];
		if !delta[0].is_finite() || !delta[1].is_finite() {
			return;
		}
		let Some(over) = over else {
			return;
		};
		// An axis the scroll doesn't include has an end of 0, so it never takes a delta.
		let owner = tree.ancestors_in_layer(over).find_map(|id| {
			let (_, range) = range_of(tree, layout, id)?;
			let position = self.states.get(&id).map_or([0.0; 2], State::position);
			let takes = (0..2).any(|axis| {
				(delta[axis] > 0.0 && position[axis] > 0.0) || (delta[axis] < 0.0 && position[axis] < range.end[axis])
			});
			takes.then_some((id, range))
		});
		let Some((id, range)) = owner else {
			return;
		};
		self.interacted = None;
		let clock = self.clock;
		let state = self.states.entry(id).or_insert_with(State::new);
		let position = state.position();
		state.place([0, 1].map(|axis| (position[axis] - delta[axis]).clamp(0.0, range.end[axis])));
		state.speed = [0.0; 2];
		if range.scroll.snap {
			state.snap_after = Some(clock);
		}
	}

	/// Keeps every position within the range the last layout gave it, shifts anchored containers so their anchor
	/// element stays at the same screen offset, and forgets the scroll of every container that left the layout or lost
	/// its scroll. Returns whether any scroll-change wait may see a new value.
	///
	/// A request still waiting here is for a container this layout placed first, as the step before it takes every other
	/// one. Nobody has seen its content yet, so it starts at the requested position rather than springing there.
	pub(super) fn fit(&mut self, tree: &mut RetainedTree, layout: &ScrollLayout) -> bool {
		let held = self.gesture.as_ref().map(|gesture| gesture.owner);
		let interacted = self.interacted;
		self.states.retain(|&id, state| {
			let Some((index, range)) = range_of(tree, layout, id) else {
				// A container still in the tree draws its children in place again.
				tree.set_motion(id, |motion| motion.scroll = Values::default());
				return false;
			};
			if Some(id) != held {
				if let Some(requested) = state.requested.take() {
					state.place([0, 1].map(|axis| requested.lane(axis).clamp(0.0, range.end[axis])));
				} else {
					let position = state.position();
					let delta = anchor_delta(tree, layout, index, &range, position, state.anchor);
					let next = [0, 1].map(|axis| (position[axis] + delta[axis]).clamp(0.0, range.end[axis]));
					if !state.in_motion() {
						// At rest, follow layout shrinks and anchor shifts in lockstep so there is no spring lag or drift.
						state.place(next);
					} else if delta != [0.0; 2] {
						// Preserve active spring/fling velocity while shifting both endpoints with the anchored content.
						let current = lanes(state.drawn.current());
						let shifted = [0, 1].map(|axis| (current[axis] + delta[axis]).clamp(0.0, range.end[axis]));
						state.drawn.launch(offset(next), offset(shifted), state.drawn.velocity());
					} else {
						state.drawn.set_target(offset(next));
					}
				}
				state.anchor = pick_anchor(tree, layout, id, index, &range, state.position(), interacted);
			} else {
				state.anchor = None;
			}
			true
		});
		if held.is_some_and(|held| !self.states.contains_key(&held)) {
			self.gesture = None;
		}
		self.anchors_dirty = false;
		self.publish(tree)
	}

	/// Writes each scroll into the tree, returning whether any of them changed. A forgotten scroll publishes 0, which a
	/// wait already sees through [`Self::values`].
	fn publish(&self, tree: &mut RetainedTree) -> bool {
		let mut changed = false;
		for (&id, state) in &self.states {
			changed |= tree.set_motion(id, |motion| motion.scroll = state.drawn.values());
		}
		changed
	}
}

/// Returns the innermost of `source` and its ancestors whose scroll `accepts`, as a gesture or a press picks the
/// container it scrolls.
pub(super) fn innermost_scroll(tree: &RetainedTree, source: Id, accepts: impl Fn(Id, Scroll) -> bool) -> Option<Id> {
	tree.ancestors_in_layer(source)
		.find(|&id| tree.container(id).and_then(|container| container.scroll()).is_some_and(|scroll| accepts(id, scroll)))
}

/// The `Frame` struct is the time one step moves every scroll by.
#[derive(Clone, Copy)]
struct Frame {
	/// Milliseconds since the engine started, at the end of this frame.
	clock: f64,
	elapsed: MediaTime,
	motion: MotionPreference,
}

/// Moves one container's scroll that no gesture holds by one `frame`: a request, a fling, a snap wait, and the drawn
/// spring, in that order. `snap` returns the snap point nearest a position.
fn advance(state: &mut State, range: &Range, frame: Frame, snap: impl FnOnce([f32; 2]) -> [f32; 2]) {
	// A spring's retarget is a no-op, so setting the same spring each frame keeps the content's motion.
	state.drawn.set_motion(range.scroll.spring);
	if let Some(requested) = state.requested.take() {
		// A fling's speed carries into the spring, so the content bends toward the request.
		let fling = offset(state.speed.map(|speed| speed * 1000.0));
		let target = [0, 1].map(|axis| requested.lane(axis).clamp(0.0, range.end[axis]));
		state.drawn.launch(offset(target), state.drawn.current(), state.drawn.velocity() + fling);
		state.speed = [0.0; 2];
		state.snap_after = None;
	}
	if state.speed != [0.0; 2] {
		let milliseconds = frame.elapsed.as_seconds_f32() * 1000.0;
		let mut position = state.position();
		let mut current = lanes(state.drawn.current());
		let mut velocity = lanes(state.drawn.velocity());
		for axis in 0..2 {
			let speed = state.speed[axis];
			if speed == 0.0 {
				continue;
			}
			let (distance, kept) = decay(speed, range.scroll.deceleration, milliseconds);
			let next = position[axis] + distance;
			let edge = next.clamp(0.0, range.end[axis]);
			position[axis] = edge;
			current[axis] = edge;
			if edge != next {
				// The position stops at the end and the drawn content runs on past it, then springs back.
				velocity[axis] = kept * 1000.0;
				state.speed[axis] = 0.0;
			} else {
				velocity[axis] = 0.0;
				let rests = projection(kept, range.scroll.deceleration).abs() < FLING_REST;
				state.speed[axis] = if rests { 0.0 } else { kept };
			}
		}
		state.drawn.launch(offset(position), offset(current), offset(velocity));
	}
	if state.snap_after.is_some_and(|after| frame.clock - after >= SNAP_WAIT_MILLISECONDS) {
		state.snap_after = None;
		state.drawn.set_target(offset(snap(state.position())));
	}
	super::runtime::advance(&mut state.drawn, frame.elapsed, frame.motion);
}

/// Ends a gesture on a container: past an end the position moves to it, with snap it moves to the snap point nearest
/// the projected end, and otherwise the content flings at `speed`. The drawn content springs to a moved position,
/// starting at `speed`.
fn release_state(
	state: &mut State,
	range: &Range,
	tree: &RetainedTree,
	layout: &ScrollLayout,
	index: usize,
	speed: [f32; 2],
) {
	let position = state.position();
	let past = (0..2).any(|axis| position[axis] < 0.0 || position[axis] > range.end[axis]);
	let speed = [0, 1].map(|axis| if range.scroll.axes[axis] { speed[axis] } else { 0.0 });
	if !past && !range.scroll.snap {
		state.speed = speed;
		return;
	}
	let destination = if past {
		[0, 1].map(|axis| position[axis].clamp(0.0, range.end[axis]))
	} else {
		let projected = [0, 1].map(|axis| position[axis] + projection(speed[axis], range.scroll.deceleration));
		nearest_snap(tree, layout, index, range, projected)
	};
	state.drawn.launch(offset(destination), offset(position), offset(speed.map(|speed| speed * 1000.0)));
}

/// Returns the snap point nearest `to` of the container at `index`. A container with no placed flow children snaps
/// to `to` kept within the range.
fn nearest_snap(tree: &RetainedTree, layout: &ScrollLayout, index: usize, range: &Range, to: [f32; 2]) -> [f32; 2] {
	nearest(snap_points(tree, layout, index, range), to).unwrap_or_else(|| within(range, to))
}

/// Returns the snap points of the container at `index`: each placed flow child's offset less the leading padding, kept
/// within the range.
fn snap_points<'a>(
	tree: &'a RetainedTree,
	layout: &'a ScrollLayout,
	index: usize,
	range: &'a Range,
) -> impl Iterator<Item = [f32; 2]> + 'a {
	let owner = layout.placement[layout.indices[index]].position;
	let padding = padding_of(tree, index);
	tree.children[index]
		.iter()
		.filter(|&&child| crate::ui::layout::in_flow(&tree.elements[child]))
		.filter_map(|&child| layout.placement.get(*layout.indices.get(child)?))
		.map(move |child| {
			within(
				range,
				[
					child.position.x() - owner.x() - padding[0],
					child.position.y() - owner.y() - padding[1],
				],
			)
		})
}

/// Returns the point of `points` nearest `to`; of two that tie, the first.
fn nearest(points: impl Iterator<Item = [f32; 2]>, to: [f32; 2]) -> Option<[f32; 2]> {
	let distance = |point: &[f32; 2]| (0..2).map(|axis| (point[axis] - to[axis]).powi(2)).sum::<f32>();
	points.min_by(|a, b| distance(a).total_cmp(&distance(b)))
}

/// Keeps `point` within the range.
fn within(range: &Range, point: [f32; 2]) -> [f32; 2] {
	[0, 1].map(|axis| point[axis].clamp(0.0, range.end[axis]))
}

/// The padding of the container at `index` on each axis, which it keeps on both sides.
fn padding_of(tree: &RetainedTree, index: usize) -> [f32; 2] {
	match &tree.elements[index].primitive {
		Primitives::Container(container) => [container.padding.x(), container.padding.y()],
		_ => [0.0; 2],
	}
}

/// Returns the position that shows a box starting at `start` and `length` long, on one axis of a container `dimension`
/// long with `padding` on each side, scrolled to `position`: the position it has when the box shows, and otherwise
/// the one that lines the box up with the nearer edge of the visible part, or with its start when the box is longer.
fn nearest_edge(start: f32, length: f32, position: f32, dimension: f32, padding: f32) -> f32 {
	let (low, high) = (position + padding, position + dimension - padding);
	if start < low || length > high - low {
		start - padding
	} else if start + length > high {
		start + length + padding - dimension
	} else {
		position
	}
}

/// Returns the tree index of the scrolling container `id` and what the last layout says about it, or `None` when it
/// has no scroll or wasn't placed.
fn range_of(tree: &RetainedTree, layout: &ScrollLayout, id: Id) -> Option<(usize, Range)> {
	let index = tree.index_of_id(id)?;
	let Primitives::Container(container) = &tree.elements[index].primitive else {
		return None;
	};
	let scroll = container.scroll()?;
	let element = layout.placement.get(*layout.indices.get(index)?)?;
	let overflow = [element.content.x() - element.size.x(), element.content.y() - element.size.y()];
	let range = Range {
		scroll,
		end: [0, 1].map(|axis| if scroll.axes[axis] { overflow[axis].max(0.0) } else { 0.0 }),
		dimension: [element.size.x(), element.size.y()],
	};
	Some((index, range))
}

fn offset(lanes: [f32; 2]) -> Offset {
	Offset::new(lanes[0], lanes[1])
}

fn lanes(offset: Offset) -> [f32; 2] {
	[offset.x(), offset.y()]
}

/// Reports whether `target` descends from a flow child of `container_id` within the same layer (excluding absolute
/// overlays such as scroll bars).
fn in_flow_descendant(tree: &RetainedTree, container_id: Id, target: Id) -> bool {
	let mut direct_child = None;
	for ancestor in tree.ancestors_in_layer(target) {
		if ancestor == container_id {
			return direct_child
				.and_then(|child| tree.index_of_id(child))
				.is_some_and(|index| crate::ui::layout::in_flow(&tree.elements[index]));
		}
		direct_child = Some(ancestor);
	}
	false
}

/// Picks the element inside `container_index` to keep still across the next layout change: prefers `interacted` when
/// it belongs to a visible flow subtree of the container, and otherwise picks the first flow child whose leading edge
/// lies inside the visible viewport (falling back to the first flow child intersecting the viewport).
fn pick_anchor(
	tree: &RetainedTree,
	layout: &ScrollLayout,
	container_id: Id,
	container_index: usize,
	range: &Range,
	position: [f32; 2],
	interacted: Option<Id>,
) -> Option<Anchor> {
	if !range.scroll.anchor || !(0..2).any(|axis| range.scroll.axes[axis] && position[axis] > 0.0) {
		return None;
	}
	let owner = layout.placement.get(*layout.indices.get(container_index)?)?;
	let visible_box = |element: &LayoutElement| {
		let start = [
			element.position.x() - owner.position.x(),
			element.position.y() - owner.position.y(),
		];
		let end = [start[0] + element.size.x(), start[1] + element.size.y()];
		let intersects = (0..2).all(|axis| {
			!range.scroll.axes[axis]
				|| (end[axis] > position[axis] && start[axis] < position[axis] + range.dimension[axis])
		});
		(start, intersects)
	};
	// Priority 1: the element the pointer last pressed, when it lives in a flow child of this container and is visible.
	if let Some(target) = interacted
		&& let Some(target_index) = tree.index_of_id(target)
		&& let Some(element) = layout.placement.get(*layout.indices.get(target_index)?)
		&& element.id == target
		&& in_flow_descendant(tree, container_id, target)
	{
		let (start, intersects) = visible_box(element);
		if intersects {
			return Some(Anchor {
				element: target,
				before: start,
			});
		}
	}
	// Priority 2: the first flow child whose leading edge is inside the viewport, or else the first intersecting one.
	let mut fallback: Option<Anchor> = None;
	for &child in &tree.children[container_index] {
		if !crate::ui::layout::in_flow(&tree.elements[child]) {
			continue;
		}
		let Some(element) = layout.placement.get(*layout.indices.get(child)?) else {
			continue;
		};
		let (start, intersects) = visible_box(element);
		if !intersects {
			continue;
		}
		let leading_visible = (0..2).all(|axis| {
			!range.scroll.axes[axis]
				|| (start[axis] >= position[axis] - SHOW_TOLERANCE
					&& start[axis] < position[axis] + range.dimension[axis])
		});
		let anchor = Anchor {
			element: element.id,
			before: start,
		};
		if leading_visible {
			return Some(anchor);
		}
		if fallback.is_none() {
			fallback = Some(anchor);
		}
	}
	fallback
}

/// Returns how far `anchor` moved in content space since the previous layout on scrolled axes where `position > 0`.
fn anchor_delta(
	tree: &RetainedTree,
	layout: &ScrollLayout,
	container_index: usize,
	range: &Range,
	position: [f32; 2],
	anchor: Option<Anchor>,
) -> [f32; 2] {
	let delta = || -> Option<[f32; 2]> {
		let anchor = anchor.filter(|_| range.scroll.anchor)?;
		let owner = layout.placement.get(*layout.indices.get(container_index)?)?;
		let element = layout.placement.get(*layout.indices.get(tree.index_of_id(anchor.element)?)?)?;
		if element.id != anchor.element {
			return None;
		}
		let after = [
			element.position.x() - owner.position.x(),
			element.position.y() - owner.position.y(),
		];
		Some([0, 1].map(|axis| {
			// Stay pinned at 0 when already at the leading edge so prepended or expanded top content stays visible.
			if range.scroll.axes[axis] && position[axis] > 0.0 {
				after[axis] - anchor.before[axis]
			} else {
				0.0
			}
		}))
	};
	delta().unwrap_or([0.0; 2])
}
