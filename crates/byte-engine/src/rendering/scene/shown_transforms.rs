//! The transforms frames show, blended between the samples simulation steps publish.
//!
//! [`ShownTransforms`] reads the transform route of every scene once for the whole renderer, so scene pipelines,
//! lights, cameras, and particle emitters move on one timeline. The rules are specified under
//! [shown transforms](/docs/reference/rendering#shown-transforms).

use utils::hash::HashMap;

use crate::core::handle::Handle;
use crate::core::messaging::listener::{DefaultListener, Listener as _};
use crate::core::messaging::message::DeleteMessage;
use crate::core::messaging::message_bus::MessageScope;
use crate::simulation::space::Transform;
use crate::simulation::space::transform::{
	ParentedTransformationUpdate, PlaceTransformation, TransformationUpdate, UnparentTransformation,
};
use crate::simulation::time::MediaTime;
use crate::simulation::time::Time;

/// The longest time one sample is shown moving toward. A source quieter than this rests between its samples.
const SPAN_LIMIT: MediaTime = MediaTime::from_ticks(MediaTime::TICKS_PER_SECOND / 4);

/// The `ShownTransforms` struct gives every consumer of a frame the same transform for each entity, blended between
/// the samples its source published, so what one pipeline draws lines up with what the cameras and other pipelines
/// show.
///
/// The renderer keeps it and lends it to `crate::rendering::PipelineManager::update` and
/// `crate::rendering::PipelineManager::prepare`. Read [`Self::changed`] in `prepare` to move what a manager
/// already draws, and [`Self::get`] to place what it starts drawing.
pub struct ShownTransforms {
	/// The routes of every scene's scope. Handles are unique across scopes, so one timeline per handle serves every
	/// scene.
	routes: smallvec::SmallVec<[Routes; 2]>,
	timelines: HashMap<Handle, Timeline>,
	/// The handles shown relative to a parent. They're kept apart from `timelines` because their local transform
	/// isn't blended: it follows the latest update, like the poses it usually comes from.
	parented: HashMap<Handle, Parented>,
	/// The handles whose shown transform may still change, so frames skip entities at rest.
	moving: Vec<Handle>,
	/// The transforms the last resolved frame changed, in no particular order.
	changed: Vec<(Handle, Transform)>,
	/// Counts resolved frames, so a parented handle can tell whether its parent moved in the frame being resolved.
	frame: u64,
	/// The handles deleted in this tick, kept so one pass releases the children of every deleted parent.
	deleted: Vec<Handle>,
	/// Scratch for the parented handles a frame resolves, kept to avoid allocating every frame.
	keys: Vec<Handle>,
	/// The handles whose next world transform shows at once, from [`PlaceTransformation`]s not yet matched.
	placing: Vec<Handle>,
}

/// The `Routes` struct holds the listeners one scene's scope feeds shown transforms through.
struct Routes {
	transforms: DefaultListener<TransformationUpdate>,
	placements: DefaultListener<PlaceTransformation>,
	parented: DefaultListener<ParentedTransformationUpdate>,
	unparented: DefaultListener<UnparentTransformation>,
	deletions: DefaultListener<DeleteMessage>,
}

/// The `Parented` struct keeps what a handle shown relative to a parent needs to follow it each frame.
struct Parented {
	parent: Handle,
	local: Transform,
	/// The transform the handle was last shown at, kept to place it at rest when its parenting ends.
	shown: Transform,
	/// Whether `local` or `parent` changed since the last resolved frame, so the frame shows it even if the parent
	/// rests.
	dirty: bool,
	/// The resolved frame that last visited the handle, so a parent shared by many children resolves once.
	visited_at: u64,
	/// The resolved frame that last moved the handle, so its own parented children know to follow.
	changed_at: u64,
}

impl ShownTransforms {
	/// Subscribes to `world`'s transforms and deletions. Next, call [`Self::step`] after every simulation step and
	/// [`Self::adopt`] once per tick.
	pub(crate) fn new(world: &MessageScope) -> Self {
		let mut transforms = Self {
			routes: smallvec::SmallVec::new(),
			timelines: HashMap::default(),
			parented: HashMap::default(),
			moving: Vec::new(),
			changed: Vec::new(),
			frame: 0,
			deleted: Vec::new(),
			keys: Vec::new(),
			placing: Vec::new(),
		};
		transforms.follow(world);
		transforms
	}

	/// Subscribes to the transforms and deletions of `scene`, another scene's scope, too.
	pub(crate) fn follow(&mut self, scene: &MessageScope) {
		self.routes.push(Routes {
			transforms: scene.channel::<TransformationUpdate>().listener(),
			placements: scene.channel::<PlaceTransformation>().listener(),
			parented: scene.channel::<ParentedTransformationUpdate>().listener(),
			unparented: scene.channel::<UnparentTransformation>().listener(),
			deletions: scene.channel::<DeleteMessage>().listener(),
		});
	}

	/// Keeps the transforms published by the step that ended at `time.elapsed()` and lasted `time.delta()` as that
	/// step's samples.
	pub(crate) fn step(&mut self, time: Time) {
		self.read_transforms(Some(time));
	}

	/// Places the transforms published outside a step and forgets deleted handles.
	///
	/// Call it once per tick, after the application's frame code and whether or not the tick renders, so the
	/// routes never hold back their publishers.
	pub(crate) fn adopt(&mut self) {
		self.read_transforms(None);
		let Self {
			routes,
			timelines,
			parented,
			deleted,
			..
		} = self;
		for routes in routes.iter_mut() {
			while let Some(message) = routes.deletions.read() {
				let handle = message.into_handle();
				timelines.remove(&handle);
				if parented.is_empty() {
					continue;
				}
				parented.remove(&handle);
				deleted.push(handle);
			}
		}
		// The children of a deleted parent rest where they were last shown.
		if !deleted.is_empty() {
			parented.retain(|handle, entry| {
				if !deleted.contains(&entry.parent) {
					return true;
				}
				rest(timelines, *handle, entry);
				false
			});
			deleted.clear();
		}
	}

	/// Drains the transform routes: world transforms as samples of the step `step` names, or as placements without
	/// one, then parented and unparent updates. Queues every handle it touched for the next resolved frame.
	fn read_transforms(&mut self, step: Option<Time>) {
		let Self {
			routes,
			timelines,
			parented,
			moving,
			placing,
			frame,
			..
		} = self;
		// What this reads shows from the next resolved frame on.
		let next_frame = *frame + 1;
		for routes in routes.iter_mut() {
			// Placements are read first, so one sent after its transform in the same step still places it.
			while let Some(message) = routes.placements.read() {
				placing.push(message.handle());
			}
			while let Some(message) = routes.transforms.read() {
				let handle = message.handle();
				let placed = match placing.iter().position(|placed| *placed == handle) {
					Some(index) => {
						placing.swap_remove(index);
						true
					}
					None => false,
				};
				// A world transform ends the handle's parenting.
				if !parented.is_empty() {
					parented.remove(&handle);
				}
				let mut wake = true;
				let timeline = match timelines.entry(handle) {
					std::collections::hash_map::Entry::Occupied(entry) => {
						let timeline = entry.into_mut();
						match step {
							Some(time) if !placed => timeline.sample(message.transform(), time.elapsed(), time.delta()),
							_ => {
								if !placed && timeline.at_rest_at(message.transform()) {
									wake = false;
								} else {
									timeline.place(message.transform(), next_frame);
								}
							}
						}
						timeline
					}
					std::collections::hash_map::Entry::Vacant(entry) => {
						entry.insert(Timeline::new(message.transform(), step.map(|time| time.elapsed())))
					}
				};
				if wake && timeline.wake() {
					moving.push(handle);
				}
			}
			while let Some(message) = routes.parented.read() {
				let handle = message.handle();
				// A handle already parented keeps its shown transform until the next frame resolves it.
				if let Some(entry) = parented.get_mut(&handle) {
					if entry.parent != message.parent() || entry.local != *message.local() {
						entry.parent = message.parent();
						entry.local = message.local().clone();
						entry.dirty = true;
					}
					continue;
				}
				// A new one is shown right away, so `get` places it before the next frame resolves.
				let shown = match shown_of(timelines, parented, message.parent()) {
					Some(parent) => parent.compose(message.local()),
					None => message.local().clone(),
				};
				// A timeline left from before would show a world transform beside the parented one.
				timelines.remove(&handle);
				parented.insert(
					handle,
					Parented {
						parent: message.parent(),
						local: message.local().clone(),
						shown,
						dirty: true,
						visited_at: 0,
						changed_at: 0,
					},
				);
			}
			while let Some(message) = routes.unparented.read() {
				if let Some(entry) = parented.remove(&message.handle()) {
					rest(timelines, message.handle(), &entry);
				}
			}
		}
	}

	/// Moves every handle that isn't at rest to where it stands at `display_time`, and lists the new transforms in
	/// [`Self::changed`].
	pub(crate) fn resolve(&mut self, display_time: MediaTime) {
		self.frame += 1;
		let frame = self.frame;
		self.changed.clear();
		let Self {
			timelines,
			parented,
			moving,
			changed,
			keys,
			..
		} = self;
		// A handle leaves the list once its latest sample is shown, or when it was deleted.
		moving.retain(|handle| {
			let Some(timeline) = timelines.get_mut(handle) else {
				return false;
			};
			let (shown, moving) = timeline.show_at(display_time, frame);
			changed.push((*handle, shown.clone()));
			moving
		});
		// Parented handles follow the transforms their parents were shown at above, so the two never drift a frame
		// apart.
		keys.clear();
		keys.extend(parented.keys().copied());
		for handle in keys.iter() {
			resolve_parented(*handle, frame, timelines, parented, changed);
		}
	}

	/// Returns the transforms the frame being prepared changed: one entry per handle that moved, was placed, or
	/// appeared since the last frame.
	pub fn changed(&self) -> &[(Handle, Transform)] {
		&self.changed
	}

	/// Returns whether the frame being prepared shows `handle` at a transform placed since the last frame, by a
	/// [`PlaceTransformation`] or a transform published outside a step, rather than moved toward it. The renderer reads
	/// it to tell a camera that jumped, such as one a sequence seek moved, from one that moved.
	pub fn placed(&self, handle: Handle) -> bool {
		// Resolved frames count from one, so a handle never placed, at zero, never matches.
		self.frame != 0
			&& self
				.timelines
				.get(&handle)
				.is_some_and(|timeline| timeline.placed_at == self.frame)
	}

	/// Returns the transform `handle` is shown at, or `None` when nothing published one.
	///
	/// A handle whose first transform arrived this tick is already shown at it.
	pub fn get(&self, handle: Handle) -> Option<&Transform> {
		shown_of(&self.timelines, &self.parented, handle)
	}
}

/// Returns the transform `handle` is shown at, whether it moves on its own or follows a parent.
fn shown_of<'a>(
	timelines: &'a HashMap<Handle, Timeline>,
	parented: &'a HashMap<Handle, Parented>,
	handle: Handle,
) -> Option<&'a Transform> {
	timelines
		.get(&handle)
		.map(Timeline::shown)
		.or_else(|| parented.get(&handle).map(|entry| &entry.shown))
}

/// Ends the parenting of `handle`, resting it where it was last shown.
fn rest(timelines: &mut HashMap<Handle, Timeline>, handle: Handle, entry: &Parented) {
	timelines.insert(handle, Timeline::new(&entry.shown, None));
}

/// Shows the parented `handle` at its parent's transform of frame `frame` composed with its local transform, after
/// resolving a parent that is parented too, so a chain moves together. Lists the handle in `changed` when it moved,
/// and returns whether it did.
///
/// A parent with no transform yet counts as the identity. A cycle of parents ends where it closes, at the transform
/// that handle was last shown at.
fn resolve_parented(
	handle: Handle,
	frame: u64,
	timelines: &HashMap<Handle, Timeline>,
	parented: &mut HashMap<Handle, Parented>,
	changed: &mut Vec<(Handle, Transform)>,
) -> bool {
	let Some(entry) = parented.get_mut(&handle) else {
		return false;
	};
	if entry.visited_at == frame {
		return entry.changed_at == frame;
	}
	// Marked before the parent resolves, so a cycle stops here.
	entry.visited_at = frame;
	let parent = entry.parent;
	let parent_moved = match timelines.get(&parent) {
		Some(timeline) => timeline.changed_at == frame,
		None => resolve_parented(parent, frame, timelines, parented, changed),
	};
	let Some(entry) = parented.get(&handle) else {
		return false;
	};
	if !entry.dirty && !parent_moved {
		return false;
	}
	let shown = match shown_of(timelines, parented, parent) {
		Some(parent) => parent.compose(&entry.local),
		None => entry.local.clone(),
	};
	let entry = parented.get_mut(&handle).expect("the entry was read above");
	entry.dirty = false;
	entry.changed_at = frame;
	entry.shown = shown;
	changed.push((handle, entry.shown.clone()));
	true
}

/// The `Timeline` struct keeps what one handle shows: the segment toward its latest sample and that sample's stamp.
struct Timeline {
	segment: Segment,
	/// The stamp of the latest sample, or `None` when a placement was the latest update.
	stamp: Option<MediaTime>,
	/// The transform the last resolved frame showed.
	shown: Transform,
	/// Whether the handle is queued for the next resolved frame.
	moving: bool,
	/// The resolved frame that last showed the handle, so its parented children know when to follow.
	changed_at: u64,
	/// The resolved frame that first shows the latest placement, or `0` when the handle was never placed; see
	/// [`ShownTransforms::placed`].
	placed_at: u64,
}

impl Timeline {
	/// Starts the handle moving toward its latest sample. Returns `true` when it was at rest, so the caller lists it
	/// among the moving handles once.
	fn wake(&mut self) -> bool {
		!std::mem::replace(&mut self.moving, true)
	}

	/// Shows the handle where it stands at `display_time`. Returns that transform and whether it still moves after
	/// this frame, which it stops doing once its latest sample is shown.
	fn show_at(&mut self, display_time: MediaTime, frame: u64) -> (&Transform, bool) {
		self.shown = self.segment.at(display_time);
		self.changed_at = frame;
		self.moving = display_time < self.segment.end();
		(&self.shown, self.moving)
	}

	/// The transform the handle was last shown at.
	fn shown(&self) -> &Transform {
		&self.shown
	}

	/// Starts a handle at rest at its first update, stamped when it was a sample.
	fn new(transform: &Transform, stamp: Option<MediaTime>) -> Self {
		Self {
			segment: Segment::at_rest(transform),
			stamp,
			shown: transform.clone(),
			moving: false,
			changed_at: 0,
			placed_at: 0,
		}
	}

	/// Starts a segment toward a sample stamped `stamp` by a step that lasted `step`.
	fn sample(&mut self, transform: &Transform, stamp: MediaTime, step: MediaTime) {
		self.segment = self.segment.toward(transform, stamp, step, self.stamp);
		self.stamp = Some(stamp);
	}

	/// Shows `transform` at once from the resolved frame `frame` on and forgets the stamp, so the next sample spans one
	/// step.
	fn place(&mut self, transform: &Transform, frame: u64) {
		self.segment = Segment::at_rest(transform);
		self.stamp = None;
		self.placed_at = frame;
	}

	/// Reports whether this handle is already at rest at `transform`, so re-publishing the identical transform outside
	/// a step (e.g. while simulation time is paused) does not flag a spurious placement or change.
	fn at_rest_at(&self, transform: &Transform) -> bool {
		!self.moving && self.shown == *transform && self.segment.to == *transform
	}
}

/// The `Segment` struct is the motion a handle shows from one transform to its latest sample.
#[derive(Clone)]
struct Segment {
	from: Transform,
	to: Transform,
	start: MediaTime,
	span: MediaTime,
}

impl Segment {
	/// A segment that already reached `transform`.
	fn at_rest(transform: &Transform) -> Self {
		Self {
			from: transform.clone(),
			to: transform.clone(),
			start: MediaTime::ZERO,
			span: MediaTime::ZERO,
		}
	}

	/// The segment toward a sample of `transform` stamped `stamp` by a step that lasted `step`, after the sample
	/// stamped `previous`.
	///
	/// It starts at the stamp less one step, from wherever this segment stands then, and lasts the time since the
	/// previous stamp up to [`SPAN_LIMIT`], or one step after a placement. A later sample of the same step keeps
	/// this segment and replaces its target.
	fn toward(&self, transform: &Transform, stamp: MediaTime, step: MediaTime, previous: Option<MediaTime>) -> Self {
		if previous == Some(stamp) {
			return Self {
				to: transform.clone(),
				..self.clone()
			};
		}
		let start = stamp - step;
		let span = previous.map_or(step, |previous| (stamp - previous).clamp(MediaTime::ZERO, SPAN_LIMIT));
		Self {
			from: self.at(start),
			to: transform.clone(),
			start,
			span,
		}
	}

	/// The display time this segment reaches its target at.
	fn end(&self) -> MediaTime {
		self.start + self.span
	}

	/// The transform shown at `time`: the start before the segment begins, the target once it ends, and the
	/// blend of the two in between.
	fn at(&self, time: MediaTime) -> Transform {
		if time >= self.end() {
			return self.to.clone();
		}
		if time <= self.start {
			return self.from.clone();
		}
		let progress = (time - self.start).as_ticks() as f64 / self.span.as_ticks() as f64;
		self.from.interpolate(&self.to, progress as f32)
	}
}

#[cfg(test)]
mod tests {
	use super::*;
	use crate::core::messaging::channel::Channel as _;

	/// The stepped loop's default step.
	const STEP: MediaTime = MediaTime::from_ticks(MediaTime::TICKS_PER_SECOND / 60);

	fn at(x: f32) -> Transform {
		Transform::from_position(math::Point::new(x, 0.0, 0.0))
	}

	/// The time `steps` steps into the run.
	fn steps(steps: i64) -> MediaTime {
		STEP * steps
	}

	/// The stepped loop's display time after `step` steps and `pending` more time.
	fn display(step: i64, pending: MediaTime) -> MediaTime {
		steps(step) - STEP + pending
	}

	/// A world, the renderer's shown transforms on it, and the handle every test moves.
	struct Rig {
		world: MessageScope,
		shown: ShownTransforms,
		handle: Handle,
	}

	impl Rig {
		fn new() -> Self {
			let world = MessageScope::standalone("shown transforms");
			let shown = ShownTransforms::new(&world);
			Self {
				world,
				shown,
				handle: Handle::new(),
			}
		}

		fn publish(&self, x: f32) {
			self.world
				.channel::<TransformationUpdate>()
				.send(TransformationUpdate::new(self.handle, at(x)));
		}

		/// Publishes `x` from the step that ends `step` steps into the run.
		fn sample(&mut self, step: i64, x: f32) {
			self.publish(x);
			self.shown.step(Time::new(steps(step), STEP));
		}

		/// Publishes `x` outside a step.
		fn place(&mut self, x: f32) {
			self.publish(x);
			self.shown.adopt();
		}

		/// The x the frame at `display_time` shows, or `None` when the frame changed nothing.
		fn frame(&mut self, display_time: MediaTime) -> Option<f32> {
			self.shown.adopt();
			self.shown.resolve(display_time);
			self.shown
				.changed()
				.iter()
				.find(|(handle, _)| *handle == self.handle)
				.map(|(_, transform)| transform.get_position().x())
		}
	}

	fn close(shown: Option<f32>, expected: f32) -> bool {
		shown.is_some_and(|x| (x - expected).abs() < 1e-4)
	}

	#[test]
	fn a_source_publishing_every_step_moves_by_the_blend_factor_then_rests() {
		let mut rig = Rig::new();
		rig.sample(1, 0.0);
		rig.sample(2, 2.0);

		assert!(close(rig.frame(display(2, MediaTime::ZERO)), 0.0));
		assert!(close(rig.frame(display(2, STEP / 2)), 1.0));
		// No sample in step 3: the handle reaches its latest sample, reports it once, and rests.
		rig.shown.step(Time::new(steps(3), STEP));
		assert!(close(rig.frame(display(3, STEP / 4)), 2.0));
		assert_eq!(rig.frame(display(3, STEP / 2)), None);
	}

	#[test]
	fn sources_publishing_every_fourth_step_move_without_stopping_four_steps_behind_at_every_phase() {
		let world = MessageScope::standalone("shown transforms");
		let mut shown = ShownTransforms::new(&world);
		let transforms = world.channel::<TransformationUpdate>();
		// One handle per phase. Each publishes its step number as its x every fourth step, so it moves one unit per
		// step.
		let handles: [Handle; 4] = std::array::from_fn(|_| Handle::new());
		let second_sample = |phase: i64| if phase == 0 { 8 } else { phase + 4 };
		for step in 1..=24 {
			let phase = step % 4;
			transforms.send(TransformationUpdate::new(handles[phase as usize], at(step as f32)));
			shown.step(Time::new(steps(step), STEP));
			// Frames at four times the step rate.
			for quarter in 0..4 {
				shown.adopt();
				shown.resolve(display(step, STEP * quarter / 4));
				for (phase, handle) in handles.iter().enumerate() {
					if step < second_sample(phase as i64) {
						continue;
					}
					let x = shown
						.changed()
						.iter()
						.find(|(changed, _)| changed == handle)
						.map(|(_, transform)| transform.get_position().x());
					let expected = (step - 4) as f32 + quarter as f32 / 4.0;
					assert!(close(x, expected), "phase {phase}, step {step}, quarter {quarter}: {x:?}");
				}
			}
		}
	}

	#[test]
	fn a_placement_shows_at_once_and_ends_the_motion_in_progress() {
		let mut rig = Rig::new();
		rig.sample(1, 0.0);
		rig.sample(2, 2.0);
		assert!(close(rig.frame(display(2, MediaTime::ZERO)), 0.0));
		assert!(!rig.shown.placed(rig.handle), "a sample moves the handle");
		rig.place(10.0);

		assert!(close(rig.frame(display(2, STEP / 2)), 10.0));
		assert!(rig.shown.placed(rig.handle), "the frame that shows a placement reports it");
		assert_eq!(rig.frame(display(2, STEP)), None);
		assert!(!rig.shown.placed(rig.handle), "only the first frame after it does");
		// The sample after a placement spans one step.
		rig.sample(3, 12.0);
		assert!(close(rig.frame(display(3, STEP / 2)), 11.0));
		assert!(!rig.shown.placed(rig.handle));
	}

	#[test]
	fn a_placed_sample_of_a_step_shows_at_once_whichever_message_comes_first() {
		let mut rig = Rig::new();
		rig.sample(1, 0.0);
		rig.sample(2, 2.0);
		// A cut inside a step: the placement after its transform.
		rig.publish(10.0);
		rig.world
			.channel::<PlaceTransformation>()
			.send(PlaceTransformation::new(rig.handle));
		rig.shown.step(Time::new(steps(3), STEP));
		assert!(close(rig.frame(display(3, STEP / 4)), 10.0), "a placed sample doesn't blend");

		// The placement before its transform places it too, and only that one.
		rig.world
			.channel::<PlaceTransformation>()
			.send(PlaceTransformation::new(rig.handle));
		rig.sample(4, 20.0);
		assert!(close(rig.frame(display(4, STEP / 4)), 20.0));
		rig.sample(5, 22.0);
		assert!(close(rig.frame(display(5, STEP / 2)), 21.0), "the next sample blends again");
	}

	#[test]
	fn the_first_sample_after_a_rest_spans_at_most_the_limit_then_catches_up() {
		let mut rig = Rig::new();
		rig.sample(1, 0.0);
		// A minute at rest, then two samples one step apart.
		let resumed = 1 + 60 * 60;
		rig.sample(resumed, 30.0);
		let quarter_of_limit = SPAN_LIMIT / 4;
		assert!(close(rig.frame(steps(resumed) - STEP + quarter_of_limit), 7.5));
		rig.sample(resumed + 1, 31.0);

		// The next segment starts from where the first stood at its stamp less one step and lasts one step.
		let shown_at_start = 30.0 * STEP.as_seconds_f32() / SPAN_LIMIT.as_seconds_f32();
		assert!(close(rig.frame(display(resumed + 1, MediaTime::ZERO)), shown_at_start));
		assert!(close(rig.frame(display(resumed + 1, STEP)), 31.0));
	}

	#[test]
	fn a_later_sample_in_the_same_step_replaces_the_earlier_ones_target() {
		let mut rig = Rig::new();
		rig.sample(1, 0.0);
		rig.publish(1.0);
		rig.publish(4.0);
		rig.shown.step(Time::new(steps(2), STEP));

		assert!(close(rig.frame(display(2, MediaTime::ZERO)), 0.0));
		assert!(close(rig.frame(display(2, STEP / 2)), 2.0));
	}

	#[test]
	fn a_handle_is_shown_at_its_first_update_before_any_frame_and_forgotten_once_deleted() {
		let mut rig = Rig::new();
		rig.place(3.0);
		assert_eq!(
			rig.shown.get(rig.handle).map(|transform| transform.get_position().x()),
			Some(3.0)
		);

		rig.world.channel::<DeleteMessage>().send(DeleteMessage::new(rig.handle));
		assert_eq!(rig.frame(display(1, MediaTime::ZERO)), None);
		assert!(rig.shown.get(rig.handle).is_none());
	}

	/// A parent the rig moves and a child anchored to it.
	struct Family {
		rig: Rig,
		child: Handle,
	}

	impl Family {
		fn new() -> Self {
			Self {
				rig: Rig::new(),
				child: Handle::new(),
			}
		}

		/// Places the child `x` along the parent's x axis.
		fn parent(&self, x: f32) {
			self.rig
				.world
				.channel::<ParentedTransformationUpdate>()
				.send(ParentedTransformationUpdate::new(self.child, self.rig.handle, at(x)));
		}

		/// The child's x the frame at `display_time` shows, or `None` when the frame didn't change it.
		fn frame(&mut self, display_time: MediaTime) -> Option<f32> {
			self.rig.frame(display_time);
			self.rig
				.shown
				.changed()
				.iter()
				.find(|(handle, _)| *handle == self.child)
				.map(|(_, transform)| transform.get_position().x())
		}

		fn shown(&self) -> Option<f32> {
			self.rig.shown.get(self.child).map(|transform| transform.get_position().x())
		}
	}

	#[test]
	fn a_parented_handle_follows_its_parents_shown_transform_in_the_same_frame() {
		let mut family = Family::new();
		family.rig.sample(1, 0.0);
		family.parent(1.0);
		family.rig.sample(2, 2.0);
		assert_eq!(family.shown(), Some(1.0));

		assert!(close(family.frame(display(2, MediaTime::ZERO)), 1.0));
		assert!(close(family.frame(display(2, STEP / 2)), 2.0));
		assert!(close(family.frame(display(2, STEP)), 3.0));
		// Both rest: neither changes.
		assert_eq!(family.frame(display(2, STEP * 2)), None);
	}

	#[test]
	fn a_parented_local_is_shown_at_once_without_blending() {
		let mut family = Family::new();
		family.rig.place(10.0);
		family.parent(1.0);
		assert!(close(family.frame(display(1, MediaTime::ZERO)), 11.0));

		// A new local in a step shows whole in the next frame, though the parent rests.
		family.parent(5.0);
		family.rig.shown.step(Time::new(steps(2), STEP));
		assert!(close(family.frame(display(2, MediaTime::ZERO)), 15.0));
		assert_eq!(family.frame(display(2, STEP / 2)), None);
	}

	#[test]
	fn unparenting_rests_where_last_shown_and_a_world_transform_detaches_too() {
		let mut family = Family::new();
		family.rig.place(10.0);
		family.parent(1.0);
		family.frame(display(1, MediaTime::ZERO));
		family
			.rig
			.world
			.channel::<UnparentTransformation>()
			.send(UnparentTransformation::new(family.child));
		family.rig.place(20.0);
		assert_eq!(family.frame(display(1, STEP)), None);
		assert_eq!(family.shown(), Some(11.0));

		family.parent(1.0);
		family.frame(display(1, STEP));
		family
			.rig
			.world
			.channel::<TransformationUpdate>()
			.send(TransformationUpdate::new(family.child, at(-3.0)));
		family.rig.place(30.0);
		assert!(close(family.frame(display(1, STEP * 2)), -3.0));
	}

	#[test]
	fn a_deleted_parent_leaves_its_child_at_rest_where_last_shown() {
		let mut family = Family::new();
		family.rig.place(10.0);
		family.parent(1.0);
		family.frame(display(1, MediaTime::ZERO));

		family
			.rig
			.world
			.channel::<DeleteMessage>()
			.send(DeleteMessage::new(family.rig.handle));
		assert_eq!(family.frame(display(1, STEP)), None);
		assert_eq!(family.shown(), Some(11.0));
	}

	#[test]
	fn a_chain_of_parents_moves_together_in_the_same_frame() {
		let mut family = Family::new();
		let grandchild = Handle::new();
		family.rig.place(10.0);
		family.parent(1.0);
		family
			.rig
			.world
			.channel::<ParentedTransformationUpdate>()
			.send(ParentedTransformationUpdate::new(grandchild, family.child, at(1.0)));
		family.frame(display(1, MediaTime::ZERO));
		let grandchild_x = |family: &Family| family.rig.shown.get(grandchild).map(|transform| transform.get_position().x());
		assert_eq!(grandchild_x(&family), Some(12.0));

		// A new local moves the child as it's read, so its own child follows in the same frame.
		family.parent(4.0);
		family.frame(display(1, STEP));
		assert_eq!(family.shown(), Some(14.0));
		assert_eq!(grandchild_x(&family), Some(15.0));
		// A moving grandparent moves the whole chain in the same frame.
		family.rig.place(20.0);
		family.frame(display(1, STEP * 2));
		assert_eq!(family.shown(), Some(24.0));
		assert_eq!(grandchild_x(&family), Some(25.0));
	}

	#[test]
	fn republishing_an_identical_transform_at_rest_outside_a_step_neither_changes_nor_places() {
		let mut rig = Rig::new();
		rig.sample(1, 0.0);
		rig.sample(2, 5.0);
		assert!(close(rig.frame(display(2, STEP)), 5.0));
		// Re-publishing the exact same transform while paused leaves the handle at rest and does not break history.
		rig.place(5.0);
		assert_eq!(rig.frame(display(2, STEP)), None);
		assert!(!rig.shown.placed(rig.handle));
	}
}
