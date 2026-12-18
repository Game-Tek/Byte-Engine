//! UI retained tree evaluation, interaction state, and render snapshots.

#![expect(
	clippy::disallowed_types,
	reason = "Not given one owner yet; see \"Give the remaining shared state one owner\" in todo.md"
)]

/// The [`Engine`] struct owns UI evaluation state, text shaping, and pointer
/// interaction for one viewport.
///
/// Create an engine with [`Self::new`] or [`Self::with_context`], mount the root
/// component with [`Self::mount`], then call [`Self::evaluate`] and
/// [`Self::render`] for each frame.
/// See [Build a user interface](/docs/use/gui)
/// for component, event, focus, and render-pass integration.
pub struct Engine<C = ()> {
	cursor_position: UiPoint,
	/// Whether a press is down, from [`Self::pointer_pressed`] until its release or a cancel.
	is_clicking: bool,
	/// Sources released as clicks since the last evaluation, each actuated when it routes input.
	clicks: Vec<Id>,
	scrolls: Vec<UiVector>,
	/// The surface under the pointer after the last evaluation, for enter and exit events.
	hovered: Option<Id>,
	/// The ancestor chains of the previous and the new hover target, reused by every hover change.
	hover_chains: [Vec<Id>; 2],
	/// The pointer shape the held source or the hovered surface asks for after the last evaluation.
	pointer: Pointer,
	/// Whether [`Self::pointer`] changed since [`Self::take_pointer_change`] last reported it.
	pointer_changed: bool,
	/// Buffers of render entries that dropped off the lists, which later entries reuse.
	render_spares: Spares,
	key_states: HashMap<Key, bool>,
	key_presses: VecDeque<Key>,
	text_edits: VecDeque<TextEdit>,
	/// Directional focus moves queued since the last evaluation, applied in order; see [`Self::move_focus`].
	focus_moves: VecDeque<Direction>,
	/// Each layer's last placed focused element, its box center, and whether it was a focusable container, which
	/// kept focus hands over from; see [Kept focus](/docs/reference/gui/focus#kept-focus).
	focus_memory: Vec<FocusMemory>,
	/// Each layer's focused element as the last reveal saw it, so only focus that's new scrolls into view. See
	/// [Reveal](/docs/reference/gui/focus#reveal).
	revealed: Vec<runtime::Focus>,
	/// The boxes of the element keys reach after the last evaluation, so a focus box change wakes its waits.
	focus_box: Option<ElementGeometry>,
	/// Reused by kept focus to list the layers that have a placed focusable container.
	focus_layers: Vec<Option<Id>>,
	/// Reused by directional moves for their breadth-first walks.
	focus_walk: VecDeque<usize>,
	/// Enter presses (`true`) and releases (`false`) queued since the last evaluation, which accept the focused
	/// element; see [Accept](/docs/reference/gui/focus#accept).
	accepts: VecDeque<bool>,
	/// The element the routed accept press marked, which its release actuates while it keeps focus.
	accept_target: Option<Id>,
	/// Whether input arrived since the last evaluation, which the next one delivers; see [`Self::next_tick`].
	input: bool,
	text_system: TextSystem,
	/// The factor every text's font size is multiplied by; see [`Self::set_text_scale`].
	text_scale: f32,
	/// The runtime, retained tree, and application context, lent to every task poll; see [`UiPoll`].
	core: UiPoll<C>,
	retained_layout: Option<RetainedLayout>,
	retained_render: Option<RetainedRender>,
	visual_state: Vec<VisualState>,
	visual_state_key: Option<(u64, u64, Size)>,
	measurements: Vec<super::Measurement>,
	/// What each rendered element last looked like, by tree index, so the next render can report damage.
	rendered_footprints: Vec<Option<Footprint>>,
	footprint_scratch: Vec<Option<Footprint>>,
	/// Depth and snapshot offset of each visible element, kept so ordering never allocates.
	depth_order: Vec<(u32, u32)>,
	/// Flow placement stays in layout units while snapshots expose transformed surfaces.
	placement: Vec<LayoutElement>,
	hit_curves: HashMap<Id, crate::ui::components::curve::FlattenedCurve>,
	transforms: Vec<Affine2>,
	transform_work: Vec<usize>,
	placement_indices: Vec<usize>,
	/// Placed elements inside the subtrees moved since the retained layout, parents before children.
	dirty: Vec<usize>,
	/// The layout revision that last moved each tree index, so a render walk can skip the rest.
	dirty_stamps: Vec<u64>,
	/// Each tree index's entry in the retained hit index, or `u32::MAX` when it has none.
	hit_offsets: Vec<u32>,
	/// The revision the next changed render receives. Each engine numbers its own renders.
	next_render_revision: u64,
	/// Tree indices of the elements the retained render shows moving, with the area their blur covers. The next
	/// render revisits them and repairs that area, so they settle.
	moving: Vec<(usize, Option<Geometry>)>,
	/// Where visual edits first found each element since the retained render, by tree index, which the next render's
	/// motions start from. Only records of [`Self::moved_generation`] are current.
	moved_boxes: Vec<clipping::MovedBox>,
	/// The generation of current [`Self::moved_boxes`] records. Advancing it forgets every record without a write.
	moved_generation: u64,
	/// The previous render's `moving`, kept so listing moving elements allocates nothing while they keep moving.
	moving_scratch: Vec<(usize, Option<Geometry>)>,
	/// Whether an evaluation ran since the retained render was built while it showed motion; the next
	/// [`Self::render`] then rebuilds it, so still elements draw sharp.
	settle_motion: bool,
	/// Frame time evaluated since the retained render was built, which its successor's motion spans.
	motion_interval: crate::simulation::time::MediaTime,
	/// The springs that move children of containers with a placement spring; see
	/// [Placement motion](/docs/reference/gui/layout#placement-motion).
	placement_motion: placement_motion::PlacementMotion,
	/// The nodes the host last received, so each accessibility update sends what changed; see
	/// [Accessibility tree](/docs/reference/gui/accessibility).
	accessibility: accessibility_tree::AccessibilityTree,
}

/// The `RetainedLayout` struct keeps the last computed layout so unchanged trees skip evaluation.
struct RetainedLayout {
	/// The tree revisions last evaluated; `revision` advances only when snapshot geometry changes.
	tree: TreeRevisions,
	revision: u64,
	/// The layout this one differs from by visual transforms inside the engine's dirty roots alone.
	transformed_from: Option<u64>,
	size: Size,
	elements: Vec<LayoutElement>,
	acceleration: MouseClickAcceleration,
}

/// Lends a host the retained layout.
///
/// It takes the field rather than the engine, so input routing can hit-test while it keeps changing the engine's
/// other state.
fn snapshot_of(retained: &RetainedLayout) -> Snapshot<'_> {
	Snapshot {
		#[cfg(test)]
		elements: &retained.elements,
		acceleration: &retained.acceleration,
		size: retained.size,
	}
}

/// The `RetainedRender` struct keeps the last render so unchanged trees report the same revision.
struct RetainedRender {
	/// The tree revisions this render was built from.
	tree: TreeRevisions,
	visible: Vec<LayoutElement>,
	layout_revision: u64,
	size: Size,
	render: Render,
}

/// The `Footprint` struct records everything that decides one element's pixels.
///
/// Two equal footprints draw identically, so a render only damages elements whose
/// footprint changed, appeared, or disappeared since the previous render.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Footprint {
	id: u32,
	/// The node revision covers style, content, and every other primitive property.
	revision: u64,
	/// Visible rectangle after the element's own outset and its clip.
	rect: Option<Geometry>,
	clip: Option<Geometry>,
	mask: Option<ClipMask>,
	rotation: Option<Rotation>,
	opacity: f32,
	scale: [f32; 2],
}

/// Damage lists longer than this collapse into their union so consumers stay bounded.
pub const MAX_DAMAGE_RECTS: usize = 8;

/// Layout distance a captured pointer must travel before a press becomes a drag.
const DRAG_THRESHOLD: f32 = 6.0;

impl<C> Drop for Engine<C> {
	fn drop(&mut self) {
		// Tasks go first: their mounted scopes send cleanup to a channel nobody drains anymore.
		self.core.runtime.tasks.clear();
	}
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PointerState {
	/// Where the pointer is in layout units of the frame being evaluated, so it compares directly with
	/// [`Geometry`].
	pub position: UiPoint,
	pub pressed: bool,
}

impl Default for PointerState {
	fn default() -> Self {
		Self {
			position: UiPoint::zero(),
			pressed: false,
		}
	}
}

// Isolate clipping, evaluation, future, and runtime mechanics from the engine facade.
mod accessibility_tree;
mod animations;
mod clipping;
mod commands;
mod coverage;
mod evaluation_context;
mod futures;
#[cfg(test)]
mod invalidation_tests;
mod placement_motion;
mod scroll_motion;
mod poll;
pub(super) mod properties;
pub mod reactive;
mod runtime;
pub mod timer;

use animations::tick_animations;
pub use animations::{AnimationHandle, AnimationWait};
use clipping::*;
use commands::UiCommand;
use commands::apply;
pub(crate) use coverage::CoverageRects;
pub use coverage::MAX_COVERAGE_RECTS;
pub use evaluation_context::*;
pub use futures::*;
use poll::*;
pub use properties::{ElementKind, Properties, Setup};
pub use runtime::*;

use super::retained_tree::Spares;

impl Default for Engine<()> {
	fn default() -> Self {
		Self::new()
	}
}

impl Engine<()> {
	/// Creates a UI engine without application-specific shared context.
	///
	/// Next, call [`Self::mount`] with the root asynchronous component.
	pub fn new() -> Self {
		Self::with_context(())
	}
}

impl<C: 'static> Engine<C> {
	/// Measures text with `fonts` instead of a system font: the first is the default, and text picks another by name
	/// with [`Properties::font`](crate::ui::Properties::font).
	///
	/// Give the UI render pass the same list, so layout and drawing agree on glyph sizes. See [`crate::ui::Fonts`].
	pub fn with_fonts(mut self, fonts: crate::ui::Fonts<'_>) -> Self {
		self.text_system = TextSystem::with_fonts(fonts);
		self
	}

	/// Creates a UI engine with shared application context available to components.
	///
	/// Next, call [`Self::mount`] with the root component, then begin the per-frame
	/// [`Self::evaluate`] and [`Self::render`] sequence.
	pub fn with_context(ctx: C) -> Self {
		let (sender, commands) = std::sync::mpsc::channel();
		Self {
			cursor_position: UiPoint::zero(),
			is_clicking: false,
			clicks: Vec::new(),
			scrolls: Vec::new(),
			hovered: None,
			hover_chains: [Vec::new(), Vec::new()],
			pointer: Pointer::Default,
			pointer_changed: false,
			render_spares: Spares::default(),
			key_states: HashMap::new(),
			key_presses: VecDeque::new(),
			text_edits: VecDeque::new(),
			focus_moves: VecDeque::new(),
			focus_memory: Vec::new(),
			revealed: Vec::new(),
			focus_box: None,
			focus_layers: Vec::new(),
			focus_walk: VecDeque::new(),
			accepts: VecDeque::new(),
			accept_target: None,
			input: false,
			text_system: TextSystem::new(),
			text_scale: 1.0,
			core: UiPoll {
				runtime: Runtime::new(),
				ctx,
				tree: RetainedTree::new(),
				commands,
				sender,
				written: false,
			},
			retained_layout: None,
			retained_render: None,
			visual_state: Vec::new(),
			visual_state_key: None,
			measurements: Vec::new(),
			rendered_footprints: Vec::new(),
			footprint_scratch: Vec::new(),
			depth_order: Vec::new(),
			placement: Vec::new(),
			hit_curves: HashMap::new(),
			transforms: Vec::new(),
			transform_work: Vec::new(),
			dirty: Vec::new(),
			dirty_stamps: Vec::new(),
			hit_offsets: Vec::new(),
			placement_indices: Vec::new(),
			next_render_revision: 1,
			moving: Vec::new(),
			moving_scratch: Vec::new(),
			moved_boxes: Vec::new(),
			moved_generation: 1,
			settle_motion: false,
			motion_interval: crate::simulation::time::MediaTime::ZERO,
			placement_motion: placement_motion::PlacementMotion::default(),
			accessibility: accessibility_tree::AccessibilityTree::default(),
		}
	}

	/// Sets the waker that runs the tick in which this engine evaluates.
	///
	/// A component woken from another thread, such as by a worker that finished loading, wakes this waker so the
	/// host runs the tick that polls it. Pass `GraphicsApplication::waker` converted into a [`Waker`].
	pub fn set_waker(&mut self, waker: Waker) {
		self.core.runtime.tasks.set_host_waker(waker);
	}

	/// Returns when this engine next needs an evaluation, or `None` when it only reacts to events.
	///
	/// The engine needs one now while a component waits for a frame, which includes every running animation, or a
	/// woken component waits to be polled, or a component waits on a polled value and the application context was
	/// written since it last read it. It needs one too when input arrived since the last evaluation, or when a
	/// component changed the tree after the last layout, as one does in response to an event, so the change is laid
	/// out. Otherwise the earliest UI timer decides. Hand the answer to the host that drives the engine, such as
	/// `GraphicsApplication::schedule_tick`, or skip [`Self::evaluate`] until it comes; evaluate anyway when the
	/// viewport's size changes.
	pub fn next_tick(&self) -> Option<std::time::Instant> {
		let runtime = &self.core.runtime;
		let unlaid = self
			.retained_layout
			.as_ref()
			.is_none_or(|retained| retained.tree.any != self.core.tree.revisions.any);
		// Moving elements need one more render to draw still.
		let settling = !self.moving.is_empty();
		if self.input
			|| unlaid
			|| settling
			|| runtime.needs_tick()
			|| self.placement_motion.moving()
			|| runtime.scroll.moving()
			|| runtime.focus != self.revealed
			|| (self.core.written && runtime.has_readers()) {
			return Some(std::time::Instant::now());
		}
		runtime.next_deadline()
	}

	/// Moves the engine's clock on by `elapsed`, which the next evaluation's frame takes as its time. From the first
	/// call on, frames take only the time advanced this way instead of the wall clock, so a test can step to any frame
	/// of an animation run; see [`EvaluationContext::animate`]. Timers keep the wall clock.
	pub fn advance_clock(&mut self, elapsed: crate::simulation::time::MediaTime) {
		self.core.runtime.clock.advance(elapsed);
	}

	/// Sets whether animations move or jump to their targets, from the player's preference. Under
	/// [`MotionPreference::Reduced`](crate::accessibility::MotionPreference::Reduced), every animation run and every
	/// animation handle reaches its target in the next frame it moves; callbacks still run, so components need no
	/// change.
	///
	/// Pass `GraphicsApplication::motion` each frame
	/// before [`Self::evaluate`], as you pass its layout size. See [Reduced motion](/docs/reference/gui/animation#reduced-motion).
	pub fn set_motion(&mut self, motion: crate::accessibility::MotionPreference) {
		self.core.runtime.motion = motion;
	}

	/// Sets the factor every text's font size is multiplied by, from the player's preference, so text reads larger
	/// without the rest of the UI growing. A new scale measures and draws every text again in the next evaluation.
	///
	/// Pass `GraphicsApplication::text_scale` each
	/// frame before [`Self::evaluate`], as you pass its layout size. See [Text scale](/docs/reference/gui#text-scale).
	pub fn set_text_scale(&mut self, text_scale: f32) {
		if self.text_scale != text_scale {
			self.text_scale = text_scale;
			self.core.tree.invalidate_texts();
		}
	}

	/// Returns the application context components read through [`Context::with`].
	pub fn ctx(&self) -> &C {
		&self.core.ctx
	}

	/// Returns the application context for the host to change between evaluations.
	///
	/// Components waiting on polled values read it again in the next evaluation, so change it before
	/// [`Self::evaluate`]: a change made after asks for one more evaluation through [`Self::next_tick`]. Read with
	/// [`Self::ctx`] when you don't change it.
	pub fn ctx_mut(&mut self) -> &mut C {
		self.core.written = true;
		&mut self.core.ctx
	}

	/// Mounts the root asynchronous component into the retained UI tree.
	///
	/// Pass an async function or closure, such as `async |ctx| { ... }`. Next, call [`Self::evaluate`] once per frame
	/// after updating pointer, key, and text input state.
	pub fn mount<F>(&mut self, root: F)
	where
		F: AsyncFnOnce(&mut EvaluationContext<C>) + 'static,
	{
		let ctx = EvaluationContext::<C>::new_root();
		// Store an owning future while preserving the borrowed component interface.
		let future = Box::pin(async move {
			let mut ctx = ctx;
			root(&mut ctx).await;
		});
		self.core.runtime.spawn(ScopeId::ROOT, ROOT_PATH, future);
	}

	/// Evaluates mounted UI tasks and returns a snapshot of the resulting layout.
	///
	/// A changed viewport size first ends the interaction in progress as
	/// [`Self::cancel`] does. The snapshot borrows the engine, so inspect or hit-test it, then drop it.
	/// Next, call [`Self::render`] and submit the returned render data through [`crate::ui::UiRenderPass`].
	pub fn evaluate(&mut self, size: Size, frame_allocator: &bumpalo::Bump) -> Snapshot<'_> {
		// Layout distances and the held source's place change with the viewport.
		if self.retained_layout.as_ref().is_some_and(|retained| retained.size != size) {
			self.cancel();
		}
		self.input = false;
		self.sync_pointer_state(size);
		self.route_drag();
		self.core.runtime.begin_frame();
		// Animations move before the tasks the frame woke run, so those tasks see where they stand this frame.
		tick_animations(&mut self.core);
		self.motion_interval += self.core.runtime.frame_time;
		self.settle_motion = !self.moving.is_empty();
		self.core.tree.begin_frame();
		poll_ready_tasks(&mut self.core);
		// Polled values read the context after the tasks the frame woke, so their changes are laid out this frame.
		poll_reads(&mut self.core);

		self.build_layout(size, frame_allocator);
		self.route_input_events();
		// Moves run before keys route, so a key pressed with a move reaches the element the move focused.
		self.route_focus_moves();
		self.route_accepts();
		self.route_focused_input();
		self.keep_focus();
		self.reveal_focus();
		self.update_pressed();
		self.follow_focus_box();

		poll_ready_tasks(&mut self.core);
		let retained = self
			.retained_layout
			.as_ref()
			.expect("UI layout was not retained. Evaluation did not prepare its snapshot.");
		snapshot_of(retained)
	}

	// Flows are pure, so placement replays only when the tree's placement inputs or the size change.
	fn build_layout(&mut self, size: Size, frame_allocator: &bumpalo::Bump) {
		// Scroll deltas land on the container under the pointer in the frame the player saw.
		let over = if self.scrolls.is_empty() {
			None
		} else {
			self.retained_layout
				.as_ref()
				.and_then(|retained| snapshot_of(retained).hit(self.cursor_position, None))
		};
		let tree = &mut self.core.tree;
		// Scrolls move before layout, from the last layout's ranges, so this frame draws where they stand. See
		// [Scrolling](/docs/reference/gui/layout#scrolling).
		let runtime = &mut self.core.runtime;
		let (elapsed, motion) = (runtime.frame_time, runtime.motion);
		let pointer = runtime.drag.capture().map(|capture| capture.position);
		let layout = scroll_motion::ScrollLayout::new(&self.placement, &self.placement_indices, &self.transforms);
		let input = scroll_motion::ScrollInput {
			pointer,
			deltas: &self.scrolls,
			over,
		};
		if runtime.scroll.step(tree, &layout, input, elapsed, motion) {
			runtime.wake_state_waits();
		}
		// Placement springs move before layout, as visual edits, so a replayed layout retargets them from this frame's
		// place. See [Placement motion](/docs/reference/gui/layout#placement-motion).
		self.placement_motion.step(tree, elapsed, motion);
		let mut revisions = tree.revisions;
		let unchanged = self
			.retained_layout
			.as_ref()
			.is_some_and(|retained| retained.tree.any == revisions.any && retained.size == size);
		if !unchanged {
			let placement_unchanged = self.retained_layout.as_ref().is_some_and(|retained| {
				retained.tree.placement == revisions.placement
					&& retained.size == size
					// Only edited text needs checking. Keep the refreshed measurement if a
					// changed size falls through to full placement, so it is not measured twice.
					&& tree.text_changes.iter().all(|&index| {
						let cached = &mut self.measurements[index];
						let Some((_, available, previous_size)) = *cached else {
							return false;
						};
						super::measure_element(&tree.elements[index], available, &mut self.text_system, self.text_scale, cached)
							== previous_size
					})
			});
			let visuals_changed = !tree.visual_changes.is_empty();
			// Unchanged placement reuses the retained elements. They are moved out while the rest of the retained
			// layout is updated, and moved back once this evaluation no longer reads them.
			let previous = self
				.retained_layout
				.as_mut()
				.filter(|_| placement_unchanged && !visuals_changed)
				.map(|retained| std::mem::take(&mut retained.elements));
			let mut placed = Vec::new_in(frame_allocator);
			self.dirty.clear();
			if placement_unchanged && visuals_changed {
				placed.extend_from_slice(&self.retained_layout.as_ref().unwrap().elements);
				// Recompute from retained placement, never from already transformed bounds.
				// An edited ancestor owns the whole subtree, including nested edited roots.
				for &index in &tree.visual_changes {
					let covered = tree.lineage(index).skip(1).any(|ancestor| tree.visual_changed(ancestor));
					if !covered {
						update_visual_subtree(
							index,
							tree,
							&self.placement,
							&self.placement_indices,
							&mut self.transforms,
							&mut placed,
							&mut self.transform_work,
							&mut self.dirty,
							Some(clipping::MovedBoxes {
								boxes: &mut self.moved_boxes,
								generation: self.moved_generation,
							}),
						);
					}
				}
			} else if !placement_unchanged {
				// A replayed layout draws still, so boxes visual edits recorded before it start no motion.
				self.moved_generation += 1;
				placed = layout_elements(
					tree,
					size,
					&mut self.text_system,
					self.text_scale,
					&mut self.measurements,
					frame_allocator,
				);
				self.placement.clear();
				self.placement.extend_from_slice(&placed);
				self.transforms.resize(tree.elements.len(), Affine2::identity());
				self.moved_boxes.resize(tree.elements.len(), clipping::MovedBox::stale());
				self.placement_indices.clear();
				self.placement_indices.resize(tree.elements.len(), usize::MAX);
				for (offset, element) in self.placement.iter().enumerate() {
					self.placement_indices[element.index] = offset;
				}
				// The new places head each placement spring somewhere new; the shifts they leave are visual edits the
				// pass below draws, so the revisions this layout is retained with include them.
				self.placement_motion
					.retarget(tree, &self.placement, &self.placement_indices);
				// A new layout can shrink a scroll's range, so each position is kept within it before the pass below.
				let layout =
					scroll_motion::ScrollLayout::new(&self.placement, &self.placement_indices, &self.transforms);
				if self.core.runtime.scroll.fit(tree, &layout) {
					self.core.runtime.wake_state_waits();
				}
				revisions = tree.revisions;
				for index in 0..tree.elements.len() {
					if tree.parent(index).is_none() {
						update_visual_subtree(
							index,
							tree,
							&self.placement,
							&self.placement_indices,
							&mut self.transforms,
							&mut placed,
							&mut self.transform_work,
							&mut self.dirty,
							None,
						);
					}
				}
				self.dirty.clear();
			}
			let elements = previous.as_deref().unwrap_or(placed.as_slice());
			let geometry_unchanged = self.retained_layout.as_ref().is_some_and(|retained| {
				retained.size == size
					&& retained.tree.clip == revisions.clip
					&& !visuals_changed
					&& (placement_unchanged || retained.elements.as_slice() == elements)
			});
			if !geometry_unchanged {
				// Resizing changes geometry without a tree mutation. Give each changed
				// geometry its own revision so older snapshots keep distinct cache keys.
				let layout_revision = self.retained_layout.as_ref().map_or(1, |retained| retained.revision + 1);
				// Only the transformed subtrees moved, so appearance outside them is still current.
				let transformed_from = self
					.retained_layout
					.as_ref()
					.filter(|_| placement_unchanged && visuals_changed)
					.map(|retained| retained.revision);
				Self::prepare_appearance(
					&mut self.visual_state,
					&mut self.visual_state_key,
					&self.dirty,
					&self.placement_indices,
					elements,
					tree,
					layout_revision,
					size,
					transformed_from,
				);
				// Moved subtrees patch the retained hit index in place while nothing else holds it
				// and the topology is stable; anything else rebuilds the index from every element.
				let refreshed = transformed_from.is_some()
					&& self.hit_offsets.len() == tree.elements.len()
					&& self.retained_layout.as_mut().is_some_and(|retained| {
						retained.tree.clip == revisions.clip
							&& refresh_hit_entries(
								&self.dirty,
								elements,
								tree,
								&self.visual_state,
								&self.placement_indices,
								&self.hit_offsets,
								&mut self.hit_curves,
								&mut retained.acceleration,
								frame_allocator,
							)
					});
				let hit = (!refreshed)
					.then(|| clipped_hit_elements(elements, tree, &self.visual_state, &mut self.hit_curves, frame_allocator));
				// A stable topology keeps IDs and layout order, so update only changed bounds.
				// Structural edits also advance the clip revision (`TreeRevisions::clip`), including removal and remount of the same ID.
				if let Some(previous) = self
					.retained_layout
					.as_ref()
					.filter(|retained| retained.tree.clip == revisions.clip)
				{
					let runtime = &mut self.core.runtime;
					debug_assert_eq!(previous.elements.len(), elements.len());
					for (previous, element) in previous.elements.iter().zip(elements.iter()) {
						debug_assert_eq!(previous.id, element.id);
						// A changed logical size also changes the transformed one, short of a transform that collapses
						// the element, which hides it anyway. Transforms never touch the content extent, so a change
						// there is a placement change, such as a child that grew inside a fixed-size container.
						if previous.position != element.position
							|| previous.size != element.size
							|| previous.display_size != element.display_size
							|| previous.display_offset != element.display_offset
							|| previous.content != element.content
						{
							let published = runtime::Published::of(element, &self.placement, &self.placement_indices);
							runtime.geometry.insert(element.id, published);
						}
					}
				} else {
					self.core
						.runtime
						.update_geometry(elements, &self.placement, &self.placement_indices);
				}
				self.core.runtime.wake_extent_changes();
				let retained = self.retained_layout.get_or_insert_with(|| RetainedLayout {
					tree: revisions,
					revision: layout_revision,
					transformed_from,
					size,
					elements: Vec::new(),
					acceleration: MouseClickAcceleration::default(),
				});
				retained.revision = layout_revision;
				retained.transformed_from = transformed_from;
				retained.size = size;
				if !placement_unchanged || visuals_changed {
					retained.elements.clear();
					retained.elements.extend_from_slice(elements);
				}
				if let Some(hit) = hit {
					retained
						.acceleration
						.update(&hit.elements, &hit.shapes, &hit.curves, &hit.points);
					self.hit_offsets.clear();
					self.hit_offsets.resize(tree.elements.len(), u32::MAX);
					for (offset, element) in hit.elements.iter().enumerate() {
						if let Some(index) = tree.index_of(element) {
							self.hit_offsets[index] = offset as u32;
						}
					}
				}
			}
			let retained = self
				.retained_layout
				.as_mut()
				.expect("UI layout was not retained. Evaluation did not prepare its snapshot.");
			// Every class is current now, clipping included: an unchanged geometry already had the same clip revision.
			retained.tree = revisions;
			if let Some(previous) = previous {
				retained.elements = previous;
			}
			tree.text_changes.clear();
			tree.clear_visual_changes();
		}
	}

	/// Reuses inherited appearance only for the same tree inputs and snapshot geometry.
	///
	/// `transformed_from` names the layout this geometry differs from by visual transforms
	/// alone, within [`Self::dirty`]; appearance prepared for that layout is then refreshed
	/// for those elements only, since state inherits strictly from the parent.
	/// Refreshes inherited clipping and opacity for `elements`, or keeps them while the tree's appearance and the
	/// layout are unchanged. Takes the engine's fields apart so callers can keep borrowing the tree.
	#[allow(clippy::too_many_arguments)]
	fn prepare_appearance(
		visual_state: &mut Vec<VisualState>,
		visual_state_key: &mut Option<(u64, u64, Size)>,
		dirty: &[usize],
		placement_indices: &[usize],
		elements: &[LayoutElement],
		tree: &RetainedTree,
		layout_revision: u64,
		size: Size,
		transformed_from: Option<u64>,
	) {
		let key = (tree.revisions.appearance, layout_revision, size);
		if *visual_state_key == Some(key) {
			return;
		}
		let previous = transformed_from.map(|revision| (tree.revisions.appearance, revision, size));
		if previous.is_some() && *visual_state_key == previous && visual_state.len() == tree.elements.len() {
			for &index in dirty {
				let element = &elements[placement_indices[index]];
				visual_state[index] = inherited_visual_state(element, index, tree, visual_state);
			}
		} else {
			prepare_visual_state(elements, tree, visual_state);
		}
		*visual_state_key = Some(key);
	}

	fn sync_pointer_state(&mut self, size: Size) {
		self.core.runtime.pointer = PointerState {
			position: normalized_to_layout(self.cursor_position, size),
			pressed: self.is_clicking,
		};
	}

	/// Hit-tests this frame's pointer once, then delivers hover changes, clicks, and scrolls.
	fn route_input_events(&mut self) {
		let held = self.core.runtime.drag.capture().map(|capture| capture.source);
		let position = self.cursor_position;
		let retained = self
			.retained_layout
			.as_ref()
			.expect("UI layout was not retained. Evaluation did not prepare its snapshot.");
		let snapshot = snapshot_of(retained);
		let hovered = snapshot.hit(position, held);
		// Every scroll this frame lands on the same position.
		let target = if self.scrolls.is_empty() {
			None
		} else {
			snapshot.hit(position, None)
		};

		self.route_hover(hovered, held);
		self.resolve_pointer(held.or(hovered));
		for target in self.clicks.drain(..) {
			self.core.runtime.push_event(bare_event(target, Events::Actuated));
		}

		while let Some(delta) = self.scrolls.pop() {
			if let Some(target) = target {
				self.route_bubbling_event(target, Events::Scrolled, Some(delta), None);
			}
		}
	}

	/// Takes focus from the layer a press landed in, `target`'s or the base layer's when it hit nothing, unless it
	/// landed on or inside the focused element, such as a button in a focused modal, or on the nearest hit-testable
	/// element holding it, such as a text field's well, or the focused element is a focusable container, which a
	/// gamepad needs to move from.
	fn release_pressed_focus(&mut self, target: Option<Id>) {
		let tree = &self.core.tree;
		let runtime = &mut self.core.runtime;
		let layer = target.and_then(|target| tree.layer_of(target));
		let kept = |focused: Id| {
			tree.is_focusable(focused)
				|| target.is_some_and(|target| {
					Some(target) == tree.holder_of(focused) || tree.ancestors(target).any(|ancestor| ancestor == focused)
				})
		};
		if let Some(focused) = runtime.focused_in(layer)
			&& !kept(focused)
		{
			runtime.release_focus(focused);
		}
	}

	/// Tells surfaces the pointer entered or left them, from this frame's geometry.
	///
	/// A held source is skipped so the surface beneath a dragged item is the one
	/// that hears about the pointer, and the capture records it as its drop preview.
	// Kept small so the unchanged-hover comparison stays inline in every idle evaluation.
	#[inline]
	fn route_hover(&mut self, hovered: Option<Id>, held: Option<Id>) {
		if held.is_some() {
			self.core.runtime.drag.set_over(hovered);
		}
		let previous = std::mem::replace(&mut self.hovered, hovered);
		if previous != hovered {
			self.route_hover_change(previous, hovered);
		}
	}

	/// Sends pointer exits and entries to the surfaces between the previous and the new hover target.
	#[cold]
	fn route_hover_change(&mut self, previous: Option<Id>, hovered: Option<Id>) {
		let tree = &self.core.tree;
		let [exited, entered] = &mut self.hover_chains;
		exited.clear();
		exited.extend(previous.into_iter().flat_map(|id| tree.ancestors(id)));
		entered.clear();
		entered.extend(hovered.into_iter().flat_map(|id| tree.ancestors(id)));
		let runtime = &mut self.core.runtime;
		// A surface containing both the old and the new target keeps the pointer and hears nothing.
		for &target in exited.iter().filter(|id| !entered.contains(id)) {
			runtime.push_event(bare_event(target, Events::PointerExited));
		}
		for &target in entered.iter().filter(|id| !exited.contains(id)) {
			runtime.push_event(bare_event(target, Events::PointerEntered));
		}
	}

	/// Takes the pointer shape from `target` or its nearest ancestor that sets one, or the default when none does.
	///
	/// It runs every evaluation rather than on hover changes only, so an edit to the hovered surface's shape, such as a
	/// button that turns [`Pointer::NotAllowed`], shows without the pointer moving. The walk is as deep as the tree.
	fn resolve_pointer(&mut self, target: Option<Id>) {
		let tree = &self.core.tree;
		let pointer = target
			.into_iter()
			.flat_map(|id| tree.ancestors(id))
			.find_map(|id| match &tree.element(id)?.primitive {
				Primitives::Container(container) => container.pointer,
				_ => None,
			})
			.unwrap_or_default();
		if pointer != self.pointer {
			self.pointer = pointer;
			self.pointer_changed = true;
		}
	}

	/// Tells a dragged source where it is, once per evaluation and only after it moved.
	///
	/// The offset is in the units of the source's parent, through the transforms placed around it in the last
	/// evaluated frame, so a source inside a zoomed layer moves by the layer's units and stays under the pointer.
	fn route_drag(&mut self) {
		let UiPoll { runtime, tree, .. } = &mut self.core;
		let Some(capture) = runtime.drag.report_motion() else {
			return;
		};
		let (x, y) = (capture.position.x - capture.origin.x, capture.position.y - capture.origin.y);
		let (x, y) = tree
			.element_indices
			.get(&capture.source)
			.and_then(|&index| tree.parent(index))
			.and_then(|parent| self.transforms.get(parent))
			.map_or((x, y), |transform| transform.local_offset(x, y));
		runtime.push_event(UiEvent {
			target: capture.source,
			kind: Events::Dragged,
			delta: Some(UiVector::new(x, y)),
			source: None,
		});
	}

	/// Converts normalized window coordinates to the last evaluated frame's layout units.
	fn layout_point(&self, position: UiPoint) -> Option<UiPoint> {
		let size = self.retained_layout.as_ref()?.size;
		Some(normalized_to_layout(position, size))
	}

	/// Returns the frontmost surface at normalized window coordinates in the
	/// last evaluated frame, without running layout.
	pub fn hit(&self, position: UiPoint) -> Option<Id> {
		snapshot_of(self.retained_layout.as_ref()?).hit(position, None)
	}

	/// Delivers one event to a target and then to each of its ancestors.
	fn route_bubbling_event(&mut self, target: Id, kind: Events, delta: Option<UiVector>, source: Option<Id>) {
		let UiPoll { runtime, tree, .. } = &mut self.core;
		for target in tree.ancestors(target) {
			runtime.push_event(UiEvent {
				target,
				kind,
				delta,
				source,
			});
		}
	}

	/// Applies the directional focus moves queued since the last evaluation, each from the focus the one before left,
	/// against the boxes the last layout placed.
	fn route_focus_moves(&mut self) {
		if self.focus_moves.is_empty() {
			return;
		}
		let Some(layout) = self.retained_layout.as_ref() else {
			self.focus_moves.clear();
			return;
		};
		let tree = &self.core.tree;
		let runtime = &mut self.core.runtime;
		let focusable = |element: &&LayoutElement| tree.is_focusable(element.id);
		while let Some(direction) = self.focus_moves.pop_front() {
			let source = runtime
				.focused()
				.and_then(|id| Some((id, runtime.geometry.get(&id)?.geometry.logical)));
			// A move stays in the source's layer. With no source, the frontmost focusable container names the layer:
			// the highest depth rank, then the later layout index, which `max_by_key` keeps on ties.
			let layer = match source {
				Some((id, _)) => tree.layer_of(id),
				None => {
					let front = layout
						.elements
						.iter()
						.filter(focusable)
						.max_by_key(|element| element.position.z());
					let Some(front) = front else {
						continue;
					};
					tree.layer_of(front.id)
				}
			};
			let mut in_layer = layout
				.elements
				.iter()
				.filter(focusable)
				.filter(|element| tree.layer_of(element.id) == layer);
			let chosen = match source {
				Some((id, _)) => tree_move(tree, &runtime.geometry, layer, id, direction, &mut self.focus_walk),
				// With no source, the move focuses the layer's first focusable container, whatever its direction.
				None => in_layer.next().map(|element| element.id),
			};
			match (chosen, source) {
				(Some(chosen), _) => runtime.request_focus(chosen, layer),
				// A move from a source that goes nowhere tells the source and its ancestors, as a bubbling event.
				(None, Some((id, _))) => {
					for target in tree.ancestors(id) {
						runtime.push_event(bare_event(target, Events::FocusBlocked));
					}
				}
				(None, None) => {}
			}
		}
	}

	/// Scrolls each layer's newly focused element into view, in the containers with a scroll that hold it. See
	/// [Reveal](/docs/reference/gui/focus#reveal).
	fn reveal_focus(&mut self) {
		let runtime = &mut self.core.runtime;
		if runtime.focus == self.revealed {
			return;
		}
		let layout = scroll_motion::ScrollLayout::new(&self.placement, &self.placement_indices, &self.transforms);
		for focus in &runtime.focus {
			if !self.revealed.contains(focus) {
				runtime.scroll.reveal(&self.core.tree, &layout, focus.element);
			}
		}
		self.revealed.clear();
		self.revealed.extend_from_slice(&runtime.focus);
	}

	/// Wakes focus box waits when the boxes of the element keys reach changed since the last evaluation. See
	/// [Focus](/docs/reference/gui/focus).
	fn follow_focus_box(&mut self) {
		let runtime = &mut self.core.runtime;
		let focus_box = runtime.focus_box();
		if focus_box != self.focus_box {
			self.focus_box = focus_box;
			runtime.wake_state_waits();
		}
	}

	/// Keeps a focused element in every layer that has a placed focusable container, and takes focus from elements
	/// the last layout didn't place. See [Kept focus](/docs/reference/gui/focus#kept-focus).
	fn keep_focus(&mut self) {
		let Some(layout) = self.retained_layout.as_ref() else {
			return;
		};
		let tree = &self.core.tree;
		let runtime = &mut self.core.runtime;
		runtime.release_unplaced();
		// A removed layer's memory has nothing left to hand focus to.
		self.focus_memory
			.retain(|memory| memory.layer.is_none_or(|layer| tree.element_indices.contains_key(&layer)));
		let focusable = |element: &&LayoutElement| tree.is_focusable(element.id);
		// Each layer with a placed focusable container, once. A UI has a few layers, so a scan finds repeats.
		let layers = &mut self.focus_layers;
		layers.clear();
		for element in layout.elements.iter().filter(focusable) {
			let layer = tree.layer_of(element.id);
			if !layers.contains(&layer) {
				layers.push(layer);
			}
		}
		for &layer in layers.iter() {
			let memory = self.focus_memory.iter().find(|memory| memory.layer == layer);
			let current = runtime.focused_in(layer);
			// A focused container whose focusable flag turned off gives focus up; anything else focused keeps it.
			let keeps = current.is_some_and(|id| {
				tree.is_focusable(id) || !memory.is_some_and(|memory| memory.element == id && memory.focusable)
			});
			if keeps {
				continue;
			}
			let from = current
				.and_then(|id| runtime.geometry.get(&id))
				.map(|published| navigation::center(published.geometry.logical))
				.or(memory.map(|memory| memory.center));
			let in_layer = layout
				.elements
				.iter()
				.filter(focusable)
				.filter(|element| tree.layer_of(element.id) == layer)
				.map(|element| (element.id, element.geometry().logical));
			if let Some(receiver) = navigation::closest(from, in_layer) {
				runtime.request_focus(receiver, layer);
			}
		}
		// Remember where each placed focused element is now, for the evaluation that hands focus over from it.
		for focus in &runtime.focus {
			let Some(published) = runtime.geometry.get(&focus.element) else {
				continue;
			};
			let remembered = FocusMemory {
				layer: focus.layer,
				element: focus.element,
				center: navigation::center(published.geometry.logical),
				focusable: tree.is_focusable(focus.element),
			};
			match self.focus_memory.iter_mut().find(|memory| memory.layer == focus.layer) {
				Some(memory) => *memory = remembered,
				None => self.focus_memory.push(remembered),
			}
		}
	}

	/// Publishes which elements a release would actuate now, by the pointer and by Enter, after focus settled. See
	/// [Pressed state](/docs/reference/gui/interaction#pressed-state).
	fn update_pressed(&mut self) {
		let runtime = &mut self.core.runtime;
		let retained = self
			.retained_layout
			.as_ref()
			.expect("UI layout was not retained. Evaluation did not prepare its snapshot.");
		let position = self.cursor_position;
		// The held source is pressed while a release here would click it: before activation, and over it.
		let scrolling = runtime.drag.scrolling();
		let pointer = runtime
			.drag
			.capture()
			.filter(|capture| !capture.dragging && !scrolling)
			.map(|capture| capture.source)
			.filter(|&source| snapshot_of(retained).hit(position, None) == Some(source));
		let enter = self.accept_target.filter(|&target| runtime.focused() == Some(target));
		runtime.set_pressed([pointer, enter]);
	}

	/// Actuates the element each Enter press marked when its release finds it still focused, as a click actuates
	/// the surface it presses.
	fn route_accepts(&mut self) {
		let runtime = &mut self.core.runtime;
		while let Some(pressed) = self.accepts.pop_front() {
			if pressed {
				self.accept_target = runtime.focused();
			} else if let Some(target) = self.accept_target.take()
				&& runtime.focused() == Some(target)
			{
				runtime.push_event(bare_event(target, Events::Actuated));
			}
		}
	}

	/// Delivers the key presses and text edits queued since the last evaluation to the focused element.
	fn route_focused_input(&mut self) {
		// Most evaluations have no typed input, so skip resolving focus for them.
		if self.key_presses.is_empty() && self.text_edits.is_empty() {
			return;
		}
		let runtime = &mut self.core.runtime;
		let target = runtime.focused();
		route_focused(&mut self.key_presses, runtime, target, |target, key| UiKeyEvent {
			target,
			key,
		});
		route_focused(&mut self.text_edits, runtime, target, |target, edit| UiTextEditEvent {
			target,
			edit,
		});
	}

	/// Builds render data from the layout the last [`Self::evaluate`] produced.
	///
	/// Next, give the returned data to [`crate::ui::UiRenderPass`] for GPU drawing.
	/// The render is retained by the engine: while the tree, its layout, and the
	/// viewport are unchanged, the same render with the same [`Render::revision`]
	/// is returned again. Cloning shares its contents; publish a clone only when
	/// the revision changed, since a retained clone forces the next build to
	/// allocate fresh buffers instead of reusing the engine's.
	pub fn render(&mut self) -> &Render {
		let layout = self
			.retained_layout
			.as_mut()
			.expect("UI render has no layout to draw. The most likely cause is calling render before the first evaluate.");
		let (layout_revision, size) = (layout.revision, layout.size);
		let tree_revision = self.core.tree.revision();
		let retained = !self.settle_motion
			&& self.retained_render.as_ref().is_some_and(|retained| {
				retained.tree.any == tree_revision && retained.layout_revision == layout_revision && retained.size == size
			});
		if !retained {
			// The elements are moved out for the build, which reads them while it changes the engine's other state.
			let elements = std::mem::take(&mut layout.elements);
			self.retained_render = Some(self.build_render(&elements, layout_revision, size));
			if let Some(layout) = self.retained_layout.as_mut() {
				layout.elements = elements;
			}
		}
		&self
			.retained_render
			.as_ref()
			.expect("UI render must be retained after a rebuild. The most likely cause is a rebuild that returned early.")
			.render
	}

	// Rebuild visible draw data while preserving its layout order and owned render buffers.
	#[allow(clippy::too_many_lines)]
	fn build_render(&mut self, layout_elements: &[LayoutElement], layout_revision: u64, size: Size) -> RetainedRender {
		let text_scale = self.text_scale;
		let tree = &self.core.tree;
		let mut visibility_unchanged = self.retained_render.as_ref().is_some_and(|retained| {
			retained.tree.clip == tree.revisions.clip && retained.layout_revision == layout_revision && retained.size == size
		});
		// Geometry that moved by visual transforms alone, with appearance and clipping as
		// the retained render saw them, leaves every entry outside the dirty subtrees as it is.
		let incremental = self
			.retained_render
			.as_ref()
			.zip(self.retained_layout.as_ref())
			.is_some_and(|(render, layout)| {
				layout.transformed_from == Some(render.layout_revision)
					&& layout.revision == layout_revision
					&& render.tree.clip == tree.revisions.clip
					&& render.tree.appearance == tree.revisions.appearance
					&& render.size == size
					&& self.transforms.len() == tree.elements.len()
					// Once most of the tree moved, patching costs more than the plain rebuild.
					&& self.dirty.len() * 4 < tree.elements.len()
			});
		// Damage is relative to the previous render only while the viewport is the same size.
		let damage_base = self
			.retained_render
			.as_ref()
			.filter(|retained| retained.size == size)
			.map(|retained| retained.render.revision);
		let render_revision = RenderRevision(self.next_render_revision);
		self.next_render_revision += 1;
		// Reuse the engine-owned contents in place, allocation included. A consumer still holding the previous render
		// keeps it, and every entry is then written into fresh contents.
		let placement_unchanged = self
			.retained_render
			.as_ref()
			.is_some_and(|retained| retained.tree.placement == tree.revisions.placement);
		let (mut shared, mut visible) = match self.retained_render.take() {
			Some(retained) => (retained.render.contents, retained.visible),
			None => (std::sync::Arc::new(RenderContents::empty(render_revision)), Vec::new()),
		};
		let reclaimed = std::sync::Arc::get_mut(&mut shared).is_some();
		if !reclaimed {
			let mut fresh = RenderContents::empty(shared.surface_revision);
			// An unchanged placement keeps the surface list, so it is copied over; a changed one is refilled below.
			if placement_unchanged {
				fresh.surface_ids.clone_from(&shared.surface_ids);
			}
			shared = std::sync::Arc::new(fresh);
		}
		let contents = std::sync::Arc::get_mut(&mut shared).expect("The render contents were just reclaimed or made.");
		// Keep live identities independently of culling so sinks retain hidden canvas data.
		// Placement edits are a conservative boundary for refreshing membership.
		if !placement_unchanged {
			// Refilled in place, so a changed screen keeps the list's storage.
			let ids = &mut contents.surface_ids;
			ids.clear();
			ids.extend(tree.elements.iter().map(|element| element.serial));
			ids.sort_unstable();
			contents.surface_revision = render_revision;
		}
		// Motion is measured against the previous render only while it shows the same placement at the same size, so a
		// layout replay, a resize, or a first render draws still.
		let motion_allowed = placement_unchanged && damage_base.is_some();
		contents.motion_interval =
			std::mem::replace(&mut self.motion_interval, crate::simulation::time::MediaTime::ZERO).as_seconds_f32();
		self.settle_motion = false;
		let RenderContents {
			elements,
			curve_elements,
			path_elements,
			image_elements,
			text_elements,
			damage,
			motions,
			painted,
			opaque,
			blurred,
			..
		} = contents;
		damage.clear();
		motions.clear();
		*painted = None;
		// Elements shown moving last time are revisited even when nothing else changed, so they settle, and the area
		// their blur covered is repaired.
		let previously_moving = std::mem::replace(&mut self.moving, std::mem::take(&mut self.moving_scratch));
		// The earliest box each element had since the last render is where its motion starts. The records are read
		// here and forgotten for the next render.
		let moved_generation = self.moved_generation;
		self.moved_generation += 1;
		damage.extend(previously_moving.iter().filter_map(|&(_, swept)| swept));
		let spares = &mut self.render_spares;
		// Entries can only be kept where they are when the previous lists were reclaimed.
		let incremental = incremental && reclaimed;
		// Rewrite the live prefix while reusing each entry's owned buffers. Entries left
		// beyond that prefix are dropped after the walk, so removed content cannot escape.
		// The live prefix length of each list, in the order of [`render_list`].
		let mut counts = [0usize; 5];
		let previous_footprints = std::mem::take(&mut self.rendered_footprints);
		let mut next_footprints = std::mem::take(&mut self.footprint_scratch);
		next_footprints.clear();
		next_footprints.resize(tree.elements.len(), None);
		// Input callbacks can change appearance after layout. The cache key includes those changes.
		Self::prepare_appearance(
			&mut self.visual_state,
			&mut self.visual_state_key,
			&self.dirty,
			&self.placement_indices,
			layout_elements,
			tree,
			layout_revision,
			size,
			None,
		);
		let stamp = layout_revision;
		if incremental {
			self.dirty_stamps.resize(tree.elements.len(), 0);
			// Depth is a placement property, so order holds; only membership can flip, and a
			// flip shifts entry slots, which the full walk below then rewrites.
			let mut flipped = false;
			for &(index, _) in &previously_moving {
				self.dirty_stamps[index] = stamp;
			}
			for &index in &self.dirty {
				self.dirty_stamps[index] = stamp;
				let offset = self.placement_indices[index];
				let element = layout_elements[offset];
				let now_visible = self.visual_state[index].paint_clip().apply(element.display_geometry()).is_some();
				let slot = self.depth_order.binary_search(&(element.position.z(), offset as u32)).ok();
				if slot.is_some() != now_visible {
					flipped = true;
				} else if let Some(slot) = slot {
					visible[slot] = element;
				}
			}
			visibility_unchanged = !flipped;
		}
		let incremental = incremental && visibility_unchanged;
		if !visibility_unchanged {
			// Stable depth order is shared by every primitive list. Keep it with visibility
			// so paint-only rebuilds neither sort nor allocate scratch for larger render entries.
			// Offsets are unique, so an unstable sort of (depth, offset) keeps layout order
			// at equal depth without the scratch buffer a stable element sort would allocate.
			self.depth_order.clear();
			self.depth_order
				.extend(layout_elements.iter().enumerate().filter_map(|(offset, element)| {
					let visible = tree
						.index_of(element)
						.is_some_and(|index| self.visual_state[index].paint_clip().apply(element.display_geometry()).is_some());
					visible.then(|| (element.position.z(), offset as u32))
				}));
			self.depth_order.sort_unstable();
			visible.clear();
			visible.extend(self.depth_order.iter().map(|&(_, offset)| layout_elements[offset as usize]));
		}
		for element in &visible {
			let Some(index) = tree.index_of(element) else {
				continue;
			};
			let retained_element = &tree.elements[index];
			// The footprint drawn last time records the revision it was built from, so an equal one means the
			// element's content is what its retained entry shows.
			let previous_footprint = previous_footprints.get(index).copied().flatten();
			// A container with no layers draws nothing itself, so it leaves the painted area alone.
			let paints =
				!matches!(retained_element.primitive, Primitives::Container(_)) || !retained_element.style.layers().is_empty();
			let local_unchanged = previous_footprint.is_some_and(|footprint| {
				footprint.id == retained_element.serial && footprint.revision == retained_element.revision
			});
			if incremental && local_unchanged && self.dirty_stamps[index] != stamp {
				// Neither its geometry nor its content changed: the retained entry and footprint hold.
				next_footprints[index] = previous_footprint;
				if paints {
					join(painted, previous_footprint.and_then(|footprint| footprint.rect));
				}
				counts[render_list(&retained_element.primitive)] += 1;
				continue;
			}
			let state = self.visual_state[index];
			let clip = state.paint_clip().as_rect();
			let clip_mask = state.paint_mask();
			let rotation = self
				.transforms
				.get(index)
				.filter(|transform| !transform.rotation.is_identity())
				.map(|transform| transform.display_rotation());
			let opacity = effective_opacity(index, tree, &mut self.visual_state);
			let style = &retained_element.style;
			// Curves stroke outward from their path; rectangles stroke inward.
			let outset = match &retained_element.primitive {
				Primitives::Curve(_) => border_width(style.layers()) * state.scale[0].max(state.scale[1]) * 0.5,
				// An outer shadow paints past the box, so its reach joins the damaged area.
				_ => {
					style
						.layers()
						.iter()
						.map(|layer| match layer.kind {
							LayerKind::Shadow(shadow) => shadow.outset(),
							_ => 0.0,
						})
						.fold(0.0f32, f32::max)
						* state.scale[0].max(state.scale[1])
				}
			};
			let footprint = Footprint {
				id: retained_element.serial,
				revision: retained_element.revision,
				rect: {
					let rect = element.display_geometry().expanded(outset);
					let rect = match clip {
						Some(clip) => rect.intersect(clip),
						None => Some(rect),
					};
					// Damage covers where the pixels land, which a turn moves away from the placement.
					rect.map(|rect| rotation.map_or(rect, |rotation| rotation.geometry(rect)))
				},
				clip,
				mask: clip_mask,
				rotation,
				opacity,
				scale: state.scale,
			};
			// Only elements a visual edit visited can have moved, and only while motion is measured.
			let before = match motion_allowed {
				true => self
					.moved_boxes
					.get(index)
					.filter(|moved| moved.generation == moved_generation)
					.copied(),
				false => None,
			};
			let moved = previous_footprint
				.zip(before)
				.and_then(|(previous, before)| element_motion(previous, before, &footprint, element.display_geometry()));
			let motion = match moved {
				Some((motion, swept)) => {
					// The blur draws between the two places, so the damage of a moving element is the area both
					// span, which already covers each place.
					damage.extend(swept);
					// The blur of a moving element paints everywhere between its two places.
					join(painted, swept);
					self.moving.push((index, swept));
					motions.push(motion);
					motions.len() as u32
				}
				None => {
					match previous_footprint {
						Some(previous) if previous == footprint => {}
						Some(previous) => {
							damage.extend(previous.rect);
							damage.extend(footprint.rect);
						}
						None => damage.extend(footprint.rect),
					}
					0
				}
			};
			if paints {
				join(painted, footprint.rect);
			}
			next_footprints[index] = Some(footprint);
			let placement = RenderPlacement {
				id: retained_element.serial,
				position: element.display_geometry().position,
				size: element.display_size,
				clip,
				clip_mask,
				rotation,
				opacity,
				scale: state.scale,
				motion,
			};
			// Each arm writes its kind's next slot. Only layered geometry retains a style copy; images and text borrow
			// what they need.
			let count = &mut counts[render_list(&retained_element.primitive)];
			match &retained_element.primitive {
				Primitives::Container(container) => write_entry(elements, count, local_unchanged, placement, |previous| {
					let mut layers = previous
						.map(|entry| std::mem::take(&mut entry.style.layers))
						.unwrap_or_default();
					spares.fit_layers(&mut layers, style.layers.len());
					layers.clone_from(&style.layers);
					RenderElement {
						placement,
						style: ConcreteStyle { layers },
						corner_radii: container.corner_radii,
						corner_exponent: container.corner_exponent,
						sector: container.sector,
						trapezoid: container.trapezoid,
					}
				}),
				Primitives::Curve(curve) => write_entry(curve_elements, count, local_unchanged, placement, |previous| {
					let (mut layers, mut segments) = previous
						.map(|entry| (std::mem::take(&mut entry.style.layers), std::mem::take(&mut entry.segments)))
						.unwrap_or_else(|| (SmallVec::new(), spares.segments()));
					spares.fit_layers(&mut layers, style.layers.len());
					layers.clone_from(&style.layers);
					segments.clear();
					segments.extend_from_slice(curve.path().segments());
					RenderCurveElement {
						placement,
						style: ConcreteStyle { layers },
						segments,
					}
				}),
				Primitives::Path(path) => write_entry(path_elements, count, local_unchanged, placement, |previous| {
					// The outline is shared with every draw list entry that shows it, and only copied here when the
					// element changed.
					let segments = previous
						.as_ref()
						.filter(|entry| entry.path_id == path.id() && entry.version == path.version())
						.map(|entry| std::sync::Arc::clone(&entry.segments))
						.unwrap_or_else(|| std::sync::Arc::from(path.path().segments()));
					let mut layers = previous
						.map(|entry| std::mem::take(&mut entry.style.layers))
						.unwrap_or_default();
					spares.fit_layers(&mut layers, style.layers.len());
					layers.clone_from(&style.layers);
					RenderPathElement {
						placement,
						path_id: path.id(),
						version: path.version(),
						fill_rule: path.fill_rule,
						view_box: path.view_box,
						style: ConcreteStyle { layers },
						segments,
					}
				}),
				Primitives::Image(image) => {
					write_entry(image_elements, count, local_unchanged, placement, |_| RenderImageElement {
						placement,
						image_id: image.id(),
						version: image.version(),
						source_width: image.width_pixels(),
						source_height: image.height_pixels(),
						source: image.source().clone(),
					})
				}
				Primitives::Text(text) => write_entry(text_elements, count, local_unchanged, placement, |previous| {
					let mut content = previous
						.map(|entry| std::mem::take(&mut entry.content))
						.unwrap_or_else(|| spares.string());
					content.clear();
					content.push_str(text.content());
					RenderTextElement {
						placement,
						color: match style.layers().first().map(|layer| &layer.color) {
							Some(Color::Value(rgba)) => *rgba,
							_ => RGBA::white(),
						},
						font_size: text.settings().font_size * text_scale,
						font: text.settings().font,
						wrap: super::text_wrap(text, placement.size.x(), text_scale),
						content,
					}
				}),
			}
		}

		// Entries past the live prefix leave their buffers to the entries of later renders.
		let [element_count, curve_count, path_count, image_count, text_count] = counts;
		for entry in elements.drain(element_count..) {
			spares.keep_layers(entry.style.layers);
		}
		for entry in curve_elements.drain(curve_count..) {
			spares.keep_layers(entry.style.layers);
			spares.keep_segments(entry.segments);
		}
		for entry in path_elements.drain(path_count..) {
			spares.keep_layers(entry.style.layers);
		}
		for entry in text_elements.drain(text_count..) {
			spares.keep_string(entry.content);
		}
		image_elements.truncate(image_count);
		// Coverage is read from the finished container list, so entries the walk kept in place count as well.
		coverage::cover(elements, size, opaque, blurred);

		// Elements that were drawn last time and are now culled, removed, or truncated leave a hole.
		for (index, previous) in previous_footprints.iter().enumerate() {
			if let Some(previous) = previous
				&& next_footprints.get(index).copied().flatten().is_none()
			{
				damage.extend(previous.rect);
			}
		}
		self.footprint_scratch = previous_footprints;
		self.moving_scratch = previously_moving;
		self.moving_scratch.clear();
		self.rendered_footprints = next_footprints;
		match damage_base {
			Some(_) => collapse_damage(damage),
			None => damage.clear(),
		}
		contents.revision = render_revision;
		contents.viewport_size = size;
		contents.damage_base = damage_base;

		RetainedRender {
			tree: tree.revisions,
			layout_revision,
			size,
			visible,
			render: Render { contents: shared },
		}
	}

	pub fn update_scroll_state(&mut self, delta: UiVector) {
		self.input = true;
		self.scrolls.push(delta);
	}

	/// Reports `key` held or let go, such as from a keyboard or a gamepad button the host maps to a key.
	///
	/// A press reaches the focused element's [`on_key`](crate::ui::ContainerContext::on_key) waits. [`Key::Enter`]
	/// is also the accept key: its press marks the focused element, and its release gives that element
	/// [`Events::Actuated`], as a click does, if it's still focused. Map a gamepad's A button to Enter so one
	/// Actuated wait answers the pointer, the keyboard, and the gamepad. See [Accept](/docs/reference/gui/focus#accept).
	pub fn update_key_state(&mut self, key: Key, pressed: bool) {
		self.input = true;
		let was_pressed = self.key_states.insert(key, pressed).unwrap_or(false);
		if pressed == was_pressed {
			return;
		}
		if pressed {
			self.key_presses.push_back(key);
		}
		if key == Key::Enter {
			self.accepts.push_back(pressed);
		}
	}

	/// Presses a held key again for the focused element, as a platform key repeat does, without letting it go first.
	///
	/// Its [`on_key`](crate::ui::ContainerContext::on_key) future resolves once per repeat. See
	/// [Key repeat](/docs/reference/input/actions#key-repeat).
	pub fn repeat_key(&mut self, key: Key) {
		debug_assert!(
			self.key_states.get(&key).copied().unwrap_or(false),
			"A key repeated while it isn't held. The most likely cause is a press that never reached the UI engine. Pass the press to `update_key_state` first."
		);
		self.input = true;
		self.key_presses.push_back(key);
	}

	/// Moves focus to the nearest focusable container in `direction`, such as for a D-pad press or an arrow key.
	///
	/// The move applies in the next [`Self::evaluate`], against the boxes its layout places, and leaves focus where
	/// it is when nothing lies that way, sending [`Events::FocusBlocked`] to the focused element and its ancestors.
	/// With nothing focused, it focuses the first focusable container instead.
	/// Mark the containers it can reach with [`Properties::focusable`](crate::ui::Properties::focusable). See
	/// [Directional moves](/docs/reference/gui/focus#directional-moves).
	pub fn move_focus(&mut self, direction: Direction) {
		self.input = true;
		self.focus_moves.push_back(direction);
	}

	pub fn input_character(&mut self, character: char) {
		self.input = true;
		if character != '\0' {
			self.text_edits.push_back(TextEdit::Inserted(character));
		}
	}

	pub fn delete_text_backward(&mut self) {
		self.input = true;
		if let Some(character) = self.focused_text_field_last_char() {
			self.text_edits.push_back(TextEdit::Deleted(character));
		}
	}

	/// Moves the pointer to normalized window coordinates, and a held source's capture with it.
	///
	/// Hover follows from the next [`Self::evaluate`]. Returns whether a source is held, so a host can keep a gesture
	/// the UI took away from what's behind it. Next, end a held gesture with [`Self::pointer_released`].
	pub fn pointer_moved(&mut self, position: UiPoint) -> bool {
		self.input |= self.cursor_position != position;
		self.cursor_position = position;
		let Some(point) = self.layout_point(position) else {
			return false;
		};
		let held = self.core.runtime.drag.move_to(point);
		self.begin_scroll_gesture();
		held
	}

	/// Turns the held press into a scroll once the pointer has moved past the drag threshold, when the source or one of
	/// its ancestors scrolls along the axis the pointer moved further along. The innermost such container takes it.
	/// See [Scrolling](/docs/reference/gui/layout#scrolling).
	fn begin_scroll_gesture(&mut self) {
		let runtime = &mut self.core.runtime;
		let Some((x, y)) = runtime.drag.may_scroll() else {
			return;
		};
		let capture = runtime.drag.capture().expect("a gesture that may scroll is held");
		let axis = usize::from(y.abs() > x.abs());
		let owner = scroll_motion::innermost_scroll(&self.core.tree, capture.source, |_, scroll| scroll.axes[axis]);
		if let Some(owner) = owner {
			self.start_scroll(owner, capture.position);
		}
	}

	/// Turns the held gesture into one that scrolls `owner` from the pointer at `point`.
	fn start_scroll(&mut self, owner: Id, point: UiPoint) {
		let layout = scroll_motion::ScrollLayout::new(&self.placement, &self.placement_indices, &self.transforms);
		let runtime = &mut self.core.runtime;
		runtime.scroll.begin(owner, point, &self.core.tree, &layout);
		runtime.drag.start_scrolling();
	}

	/// Presses the pointer at normalized window coordinates, and holds the surface it lands on until the release.
	///
	/// The surface comes from the last evaluated frame and receives [`Events::Grabbed`]. Only a surface with
	/// [`Properties::draggable`](crate::ui::Properties::draggable) on can turn the press into a drag;
	/// on any other, the press stays a click however far the pointer moves. Returns `false` when the UI
	/// didn't take the press: it hit nothing, no frame was evaluated yet, or another source is held; give such a press
	/// to what's behind the UI. Either way, the press takes focus from the layer it landed in; see
	/// [Focus](/docs/reference/gui/focus). Next, forward motion through [`Self::pointer_moved`] and the release
	/// through [`Self::pointer_released`].
	pub fn pointer_pressed(&mut self, position: UiPoint) -> bool {
		self.cursor_position = position;
		self.is_clicking = true;
		self.input = true;
		let source = self.hit(position);
		self.release_pressed_focus(source);
		let (Some(source), Some(point)) = (source, self.layout_point(position)) else {
			return false;
		};
		let draggable = self.core.tree.container(source).is_some_and(|container| container.draggable);
		let runtime = &mut self.core.runtime;
		if !runtime.drag.press(source, point, draggable) {
			return false;
		}
		runtime.push_event(bare_event(source, Events::Grabbed));
		// A press on moving content stops it where it's drawn and scrolls it from here, so it never actuates the
		// surface it stopped on.
		if let Some(owner) = runtime.scroll.moving_owner(&self.core.tree, source) {
			self.start_scroll(owner, point);
		}
		true
	}

	/// Releases the pointer at normalized window coordinates and ends the held gesture as a click or a drop.
	///
	/// A gesture that never moved the drag threshold is a click: when the release lands on the held source in the last
	/// evaluated frame, the source gets [`Events::Actuated`] when the next [`Self::evaluate`] routes input. An activated
	/// gesture returns its drop, which also goes out as [`Events::Dropped`] to the surface under the release position,
	/// so either the caller or a component can apply it. The source gets [`Events::DragEnded`] either way, last.
	/// Components hear all of them from the next [`Self::evaluate`]. See
	/// [Press, click, and drag](/docs/reference/gui/interaction#press-click-and-drag).
	pub fn pointer_released(&mut self, position: UiPoint) -> Option<DragDrop> {
		self.cursor_position = position;
		self.is_clicking = false;
		self.input = true;
		let point = self.layout_point(position)?;
		let held = self.core.runtime.drag.capture()?.source;
		// A release alone can move the pointer far enough to start a scroll.
		self.core.runtime.drag.move_to(point);
		self.begin_scroll_gesture();
		let scrolling = self.core.runtime.drag.scrolling();
		let dropped = self.core.runtime.drag.release(point);
		if scrolling {
			self.core.runtime.scroll.release(point);
		}
		// A click counts only where it was pressed, as a DOM click needs its press and release on one element.
		if dropped.is_none() && !scrolling && self.hit(position) == Some(held) {
			self.clicks.push(held);
		}
		// The target is any surface under the release point other than the source, in the frame the caller measured
		// the release against. Both events go out now, so a cancel or resize before the next evaluation can't lose them.
		let target = dropped.and_then(|dropped| {
			let point = crate::ui::flow::Location::new(dropped.position.x, dropped.position.y);
			self.retained_layout
				.as_ref()?
				.acceleration
				.query_excluding(point, Some(dropped.source.get()))
				.and_then(Id::new)
		});
		if let Some(target) = target {
			self.route_bubbling_event(target, Events::Dropped, None, Some(held));
		}
		self.core.runtime.push_event(UiEvent {
			target: held,
			kind: Events::DragEnded,
			delta: None,
			source: target,
		});
		dropped
	}

	/// Finds the element at the key `path`, the keys of every slot from the root context down to it, components
	/// included, and returns its geometry from the last evaluated frame.
	///
	/// Use it where code outside the components needs an element's place, such as a test that clicks a button through
	/// [`Self::pointer_pressed`] at the element's center. Returns `None` when no element at that path was laid out.
	/// See [Finding an element](/docs/reference/gui#finding-an-element).
	pub fn find<K: Into<ElementKey>>(&self, path: impl IntoIterator<Item = K>) -> Option<ElementGeometry> {
		// An element's id is its path, so the lookup hashes the keys and needs no walk of the tree.
		// No slot has the root's path, so an empty path finds nothing.
		let path = path
			.into_iter()
			.fold(ROOT_PATH, |parent, key| slot_path(parent, key.into()).get());
		self.geometry(Id::new(path)?)
	}

	/// Returns the geometry of element `id` from the last evaluated frame, or `None` when it wasn't laid out; see
	/// [`Self::find`].
	pub fn geometry(&self, id: Id) -> Option<ElementGeometry> {
		self.core.runtime.geometry.get(&id).map(|published| published.geometry)
	}

	/// Returns the whole accessibility tree, for a host whose platform adapter just started reading, such as when a
	/// screen reader turns on. `window` maps layout units to the window's pixels, such as a scale by the display's
	/// pixels per layout unit. Next, send [`Self::accessibility_update`] after each evaluation, and pass the actions the
	/// adapter reports to [`Self::accessibility_action`]. See
	/// [Accessibility tree](/docs/reference/gui/accessibility).
	pub fn accessibility_tree(&mut self, window: accesskit::Affine) -> accesskit::TreeUpdate {
		let sources = accessibility_sources(&self.core, self.retained_layout.as_ref(), window);
		self.accessibility.full(&sources)
	}

	/// Returns the accessibility tree's changes since the last update, or `None` when nothing changed. The first one is
	/// the whole tree. The engine builds the tree only here, so call it only while the platform's adapter is active;
	/// `window` is as [`Self::accessibility_tree`] takes it.
	pub fn accessibility_update(&mut self, window: accesskit::Affine) -> Option<accesskit::TreeUpdate> {
		let sources = accessibility_sources(&self.core, self.retained_layout.as_ref(), window);
		self.accessibility.update(&sources)
	}

	/// Applies an action a screen reader asked for, such as a click, a focus, or a scroll, against the last layout;
	/// the next evaluation delivers its effects. An action on an element the tree doesn't show, or one its node doesn't
	/// list, changes nothing. See [Accessibility tree](/docs/reference/gui/accessibility).
	pub fn accessibility_action(&mut self, request: accesskit::ActionRequest) {
		use accesskit::{Action, ActionData, ScrollUnit};
		/// How far a scroll by one item moves, in layout units: the 40-point line a macOS mouse wheel scrolls.
		const ITEM: f32 = 40.0;
		let Some(id) = Id::new(request.target_node.0).filter(|id| self.core.runtime.geometry.contains_key(id)) else {
			return;
		};
		let tree = &self.core.tree;
		let runtime = &mut self.core.runtime;
		let container = tree.container(id);
		match request.action {
			Action::Click if container.is_some_and(|container| container.takes_hits() || container.focusable) => {
				self.clicks.push(id);
			}
			Action::Focus if tree.is_focusable(id) => runtime.request_focus(id, tree.layer_of(id)),
			Action::ScrollIntoView => {
				let layout = scroll_motion::ScrollLayout::new(&self.placement, &self.placement_indices, &self.transforms);
				runtime.scroll.reveal(tree, &layout, id);
			}
			Action::ScrollUp | Action::ScrollDown | Action::ScrollLeft | Action::ScrollRight => {
				let Some(container) = container.filter(|container| container.scroll.is_some()) else {
					return;
				};
				let axis = usize::from(matches!(request.action, Action::ScrollUp | Action::ScrollDown));
				if !container.scroll.is_some_and(|scroll| scroll.axes[axis]) {
					return;
				}
				let distance = if matches!(request.data, Some(ActionData::ScrollUnit(ScrollUnit::Item))) {
					ITEM
				} else {
					let size = runtime.geometry[&id].extent.size;
					let size = if axis == 0 { size.x() } else { size.y() };
					let padding = if axis == 0 { container.padding.x() } else { container.padding.y() };
					(size - padding * 2.0).max(0.0)
				};
				let distance = if matches!(request.action, Action::ScrollUp | Action::ScrollLeft) {
					-distance
				} else {
					distance
				};
				let by = if axis == 0 { Offset::new(distance, 0.0) } else { Offset::new(0.0, distance) };
				runtime.scroll.scroll_by(id, by);
			}
			Action::SetScrollOffset => {
				if let (Some(ActionData::SetScrollOffset(point)), Some(_)) =
					(request.data, container.and_then(|container| container.scroll))
				{
					runtime.scroll.scroll_to(id, Offset::new(point.x as f32, point.y as f32));
				}
			}
			_ => return,
		}
		self.input = true;
	}

	/// Returns the captured drag gesture, if a source is held.
	pub fn drag(&self) -> Option<DragCapture> {
		self.core.runtime.drag.capture()
	}

	/// Returns the surface under the pointer after the last evaluation, skipping a held source.
	pub fn hovered(&self) -> Option<Id> {
		self.hovered
	}

	/// Returns the pointer shape the UI asks for, once after an evaluation changed it, and `None` until it changes
	/// again.
	///
	/// The shape comes from the held source, or else the hovered surface: the nearest of it and its ancestors that set
	/// one with [`crate::ui::Properties::pointer`], or [`Pointer::Default`]. Next, send it to the window with
	/// [`crate::rendering::SetWindowPointer`]; see [Pointer shape](/docs/reference/gui/interaction#pointer-shape).
	pub fn take_pointer_change(&mut self) -> Option<Pointer> {
		std::mem::take(&mut self.pointer_changed).then_some(self.pointer)
	}

	/// Ends the interaction in progress and returns the source of a cancelled drag.
	///
	/// Queued clicks, scrolls, key presses, accepts, and text edits are discarded,
	/// held keys and the pointer are released, and a held source is restored
	/// without a drop. The source gets [`Events::DragEnded`]. Call this when the
	/// window loses focus or the user cancels; a changed viewport size calls it
	/// from [`Self::evaluate`].
	pub fn cancel(&mut self) -> Option<Id> {
		self.is_clicking = false;
		self.clicks.clear();
		self.scrolls.clear();
		self.key_states.clear();
		self.key_presses.clear();
		self.text_edits.clear();
		self.accepts.clear();
		self.accept_target = None;
		let runtime = &mut self.core.runtime;
		if runtime.drag.scrolling() {
			runtime.scroll.cancel();
		}
		let source = runtime.drag.cancel()?;
		runtime.push_event(bare_event(source, Events::DragEnded));
		self.input = true;
		Some(source)
	}

	/// Returns the compact id render data carries for the element `id`.
	#[cfg(test)]
	pub(crate) fn render_id(&self, id: Id) -> u32 {
		self.core.tree.element(id).expect("the element is in the tree").serial
	}

	fn focused_text_field_last_char(&mut self) -> Option<char> {
		let target = self.core.runtime.focused()?;
		let element = self.core.tree.element(target)?;
		match &element.primitive {
			Primitives::Text(text) if text.editable => text.content().chars().last(),
			_ => None,
		}
	}
}

/// Returns which render list draws `primitive`: rectangles, curves, paths, images, or text, in that order.
fn render_list(primitive: &Primitives) -> usize {
	match primitive {
		Primitives::Container(_) => 0,
		Primitives::Curve(_) => 1,
		Primitives::Path(_) => 2,
		Primitives::Image(_) => 3,
		Primitives::Text(_) => 4,
	}
}

/// The `Placed` trait reaches the [`RenderPlacement`] every render list entry carries, so one writer serves all lists.
trait Placed {
	fn placement(&mut self) -> &mut RenderPlacement;
}

macro_rules! placed {
	($($entry:ty),*) => {$(
		impl Placed for $entry {
			fn placement(&mut self) -> &mut RenderPlacement {
				&mut self.placement
			}
		}
	)*};
}

placed!(
	RenderElement,
	RenderCurveElement,
	RenderPathElement,
	RenderImageElement,
	RenderTextElement
);

/// Writes the entry at slot `*count` of a render list and advances the count.
///
/// While the element is `unchanged` and the slot already shows it, only its placement is patched, so its content and
/// buffers stay. Otherwise `build` makes the entry from the slot's previous occupant, whose buffers it may take, and
/// the entry replaces that occupant or joins the end of the list.
fn write_entry<T: Placed>(
	list: &mut Vec<T>,
	count: &mut usize,
	unchanged: bool,
	placement: RenderPlacement,
	build: impl FnOnce(Option<&mut T>) -> T,
) {
	let slot = *count;
	*count += 1;
	if let Some(entry) = list.get_mut(slot)
		&& let head = entry.placement()
		&& unchanged
		&& head.id == placement.id
	{
		*head = placement;
		return;
	}
	let entry = build(list.get_mut(slot));
	match list.get_mut(slot) {
		Some(previous) => *previous = entry,
		None => list.push(entry),
	}
}

/// Returns where a move from `source` in `direction` lands: it climbs the tree from `source`, and at each level compares
/// the branch holding `source` with the level's other children that have an entry, and focuses the winner's entry.
/// See [Tree order](/docs/reference/gui/focus#tree-order).
fn tree_move(
	tree: &RetainedTree,
	placed: &utils::hash::HashMap<Id, runtime::Published>,
	layer: Option<Id>,
	source: Id,
	direction: Direction,
	walk: &mut VecDeque<usize>,
) -> Option<Id> {
	let boxed = |index: usize| {
		placed
			.get(&tree.elements[index].id)
			.map(|published| published.geometry.logical)
	};
	let mut branch = *tree.element_indices.get(&source)?;
	// Entries are walked in line with the focused element's own box, not the branch's.
	let origin = boxed(branch)?;
	loop {
		let parent = tree.parent(branch);
		// Above the topmost parent the level is the set of roots, which compaction keeps in declaration order.
		let level: &mut dyn Iterator<Item = usize> = match parent {
			Some(parent) => &mut tree.children[parent].iter().copied(),
			None => &mut (0..tree.elements.len()).filter(|&index| tree.parent(index).is_none()),
		};
		if let Some(from) = boxed(branch) {
			let sequence = parent.and_then(|parent| sequence_order(tree, placed, parent, direction));
			let chosen = match (parent, sequence) {
				(Some(parent), Some((forward, wraps))) => {
					// A sequence walks its children in order, wherever they're drawn or clipped.
					let children = &tree.children[parent];
					let at = children.iter().position(|&child| child == branch)?;
					let (before, after) = (&children[..at], &children[at + 1..]);
					let mut walked = |children: &mut dyn Iterator<Item = &usize>| {
						children
							.filter(|&&child| crate::ui::layout::in_flow(&tree.elements[child]))
							.find_map(|&child| entry(tree, placed, layer, child, (direction, origin), walk))
					};
					let (ahead, wrapped): (&mut dyn Iterator<Item = &usize>, &mut dyn Iterator<Item = &usize>) = if forward {
						(&mut after.iter(), &mut before.iter())
					} else {
						(&mut before.iter().rev(), &mut after.iter().rev())
					};
					walked(ahead).or_else(|| if wraps { walked(wrapped) } else { None })
				}
				_ => {
					// Each child's entry needs a walk of its own, so this stays linear in the subtrees a level holds.
					let children = level.filter(|&child| child != branch).filter_map(|child| {
						Some((entry(tree, placed, layer, child, (direction, origin), walk)?, boxed(child)?))
					});
					navigation::nearest(direction, from, children)
				}
			};
			if chosen.is_some() {
				return chosen;
			}
		}
		branch = parent?;
	}
}

/// Lends the accessibility tree what it reads from the last evaluation.
fn accessibility_sources<'a, C>(
	core: &'a UiPoll<C>,
	retained: Option<&RetainedLayout>,
	window: accesskit::Affine,
) -> accessibility_tree::Sources<'a> {
	accessibility_tree::Sources {
		tree: &core.tree,
		placed: &core.runtime.geometry,
		layout: retained.map_or(0, |retained| retained.revision),
		focus: core.runtime.focused(),
		scroll: &core.runtime.scroll,
		window,
	}
}

/// Returns, for a move in `direction` at a level whose parent is the container at `parent`, whether the move walks its
/// children forward and whether it wraps past the ends, or `None` when that container isn't a sequence along the
/// move's axis. See [Sequences](/docs/reference/gui/focus#sequences).
fn sequence_order(
	tree: &RetainedTree,
	placed: &utils::hash::HashMap<Id, runtime::Published>,
	parent: usize,
	direction: Direction,
) -> Option<(bool, bool)> {
	let (axis, flow_positive) = sequence_axis(tree, placed, parent)?;
	let (along, positive) = match direction {
		Direction::Left => (0, false),
		Direction::Right => (0, true),
		Direction::Up => (1, false),
		Direction::Down => (1, true),
	};
	let Primitives::Container(container) = &tree.elements[parent].primitive else {
		return None;
	};
	(along == axis).then_some((positive == flow_positive, container.focus_wraps))
}

/// Returns the axis the flow of the container at `index` moves its cursor along, 0 for x and 1 for y, and whether it
/// moves toward larger values, or `None` when the container isn't placed or isn't a sequence because its flow moves
/// along both axes or neither. See [Sequences](/docs/reference/gui/focus#sequences).
fn sequence_axis(
	tree: &RetainedTree,
	placed: &utils::hash::HashMap<Id, runtime::Published>,
	index: usize,
) -> Option<(usize, bool)> {
	let Primitives::Container(container) = &tree.elements[index].primitive else {
		return None;
	};
	let size = placed.get(&tree.elements[index].id)?.extent.size;
	let inner = Size::new(
		(size.x() - container.padding.x() * 2.0).max(0.0),
		(size.y() - container.padding.y() * 2.0).max(0.0),
	);
	let cursor = crate::ui::flow::probe(&container.flow, inner);
	match (cursor.x() != 0.0, cursor.y() != 0.0) {
		(true, false) => Some((0, cursor.x() > 0.0)),
		(false, true) => Some((1, cursor.y() > 0.0)),
		_ => None,
	}
}

/// Returns the first focusable container in `layer` that a breadth-first walk of the subtree at `root` reaches, `root`
/// first, skipping subtrees the last layout didn't place. At each parent the walk visits only the children in line
/// with `origin`'s box for a move in its direction, when any is; otherwise all of them.
fn entry(
	tree: &RetainedTree,
	placed: &utils::hash::HashMap<Id, runtime::Published>,
	layer: Option<Id>,
	root: usize,
	(direction, origin): (Direction, Geometry),
	walk: &mut VecDeque<usize>,
) -> Option<Id> {
	let in_line = |child: &usize| {
		placed
			.get(&tree.elements[*child].id)
			.is_some_and(|published| navigation::in_line(direction, origin, published.geometry.logical))
	};
	walk.clear();
	walk.push_back(root);
	while let Some(index) = walk.pop_front() {
		let id = tree.elements[index].id;
		if !placed.contains_key(&id) {
			continue;
		}
		if tree.is_focusable(id) && tree.layer_of(id) == layer {
			return Some(id);
		}
		let children = &tree.children[index];
		// Two passes over the children rather than a buffer, so the walk stays allocation free.
		let narrowed = children.iter().any(in_line);
		walk.extend(children.iter().copied().filter(|child| !narrowed || in_line(child)));
	}
	None
}

/// The `FocusMemory` struct is what kept focus remembers of a layer's last placed focused element, so it can hand focus
/// to the focusable container nearest where that element was.
struct FocusMemory {
	layer: Option<Id>,
	element: Id,
	/// The element's box center in the last evaluation that placed it.
	center: (f32, f32),
	/// Whether the element was a focusable container then.
	focusable: bool,
}

/// Drains `queue` into inputs `make` addresses to `target`, the focused element; without one they are dropped.
fn route_focused<T, E: UiInput>(queue: &mut VecDeque<T>, runtime: &mut Runtime, target: Option<Id>, make: impl Fn(Id, T) -> E)
where
	UiTask: runtime::Routes<E>,
{
	let Some(target) = target else {
		queue.clear();
		return;
	};
	for item in queue.drain(..) {
		runtime.push_event(make(target, item));
	}
}

/// Returns where an element was drawn in the previous render and the area both places span, or `None` when the
/// element didn't move.
///
/// `previous` is the element's footprint in the previous render, `before` its box and turn before its first visual
/// edit since then, and `footprint` and `display` its footprint and display box now. It moved when its box, turn,
/// clip, or mask differs.
// Kept out of line: inlined, it grows `build_render` past the size the compiler inlines small helpers into, which
// slows every render, moving or not.
#[inline(never)]
fn element_motion(
	previous: Footprint,
	before: clipping::MovedBox,
	footprint: &Footprint,
	display: Geometry,
) -> Option<(super::RenderMotion, Option<Geometry>)> {
	let before_rotation = Some(before.rotation).filter(|rotation| !rotation.is_identity());
	let moved = previous.id == footprint.id
		&& (before.geometry != display
			|| before_rotation != footprint.rotation
			|| previous.clip != footprint.clip
			|| previous.mask.map(|mask| mask.geometry) != footprint.mask.map(|mask| mask.geometry));
	if !moved {
		return None;
	}
	let motion = super::RenderMotion {
		position: [before.geometry.x(), before.geometry.y()],
		size: [before.geometry.width(), before.geometry.height()],
		rotation: before_rotation,
		clip: previous.clip,
		mask: previous.mask.map(|mask| mask.geometry),
	};
	let swept = match (footprint.rect, previous.rect) {
		(Some(rect), Some(before)) => Some(rect.union(before)),
		(rect, before) => rect.or(before),
	};
	Some((motion, swept))
}

/// Grows `area` to cover `rect`, when there is one.
fn join(area: &mut Option<Geometry>, rect: Option<Geometry>) {
	if let Some(rect) = rect {
		*area = Some(area.map_or(rect, |area| area.union(rect)));
	}
}

/// Drops empty rectangles and bounds the damage list at [`MAX_DAMAGE_RECTS`] by taking the union.
fn collapse_damage(damage: &mut Vec<Geometry>) {
	damage.retain(|rect| !rect.is_empty());
	// An element that changed in place pushes its rectangle twice.
	damage.dedup();
	if damage.len() > MAX_DAMAGE_RECTS {
		let union = damage
			.iter()
			.copied()
			.reduce(Geometry::union)
			.expect("Damage list is non-empty. The most likely cause is a length check that changed.");
		damage.clear();
		damage.push(union);
	}
}

/// The `RenderRevision` struct identifies the content of one [`Render`].
///
/// Revisions are unique within one [`Engine`]. Two renders from the same engine
/// with equal revisions describe identical visuals, so consumers keep the revision they last adopted
/// and skip work while it repeats.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct RenderRevision(u64);

/// The `Render` struct preserves the visual data derived from a snapshot so UI primitives can be submitted to the renderer.
///
/// Its contents are shared, so cloning a render costs a reference count instead of
/// copying every element. The engine reuses the buffers of a render nobody else
/// holds; a consumer that retains a clone keeps it intact while the next one is built.
#[derive(Clone)]
pub struct Render {
	// Shared, not owned: the engine keeps the render it built to patch the next one in place, while the render pass
	// reads it until it adopts the frame. `Arc::get_mut` hands the buffers back to the engine once the pass lets go,
	// which a move-and-return exchange would only do after a round trip.
	contents: std::sync::Arc<RenderContents>,
}

impl std::ops::Deref for Render {
	type Target = RenderContents;

	fn deref(&self) -> &Self::Target {
		&self.contents
	}
}

/// The `RenderContents` struct holds the primitive lists a [`Render`] shares.
pub struct RenderContents {
	pub(crate) surface_revision: RenderRevision,
	pub(crate) surface_ids: Vec<u32>,
	/// The viewport defines layout units independently of the root visual transform.
	pub(crate) viewport_size: Size,
	elements: Vec<RenderElement>,
	curve_elements: Vec<RenderCurveElement>,
	path_elements: Vec<RenderPathElement>,
	image_elements: Vec<RenderImageElement>,
	text_elements: Vec<RenderTextElement>,
	revision: RenderRevision,
	/// Layout-unit rectangles whose pixels differ from `damage_base`; at most [`MAX_DAMAGE_RECTS`].
	damage: Vec<Geometry>,
	/// The render this damage is relative to; `None` when everything changed, such as after a viewport resize.
	damage_base: Option<RenderRevision>,
	/// Where each moving entry was in the previous render, indexed by [`RenderPlacement::motion`] minus one.
	motions: Vec<super::RenderMotion>,
	/// Seconds evaluated between the previous render and this one, which its motions span.
	motion_interval: f32,
	/// The layout-unit rectangle that holds everything this render paints; `None` when it paints nothing.
	painted: Option<Geometry>,
	/// Layout-unit rectangles nothing under this render shows through; see [`Render::opaque`].
	opaque: CoverageRects,
	/// Layout-unit rectangles under this render that only show through a backdrop blur; see [`Render::blurred`].
	blurred: CoverageRects,
}

impl RenderContents {
	/// Makes contents with no entries and an empty surface list, which a render build then fills.
	fn empty(surface_revision: RenderRevision) -> Self {
		Self {
			surface_revision,
			surface_ids: Vec::new(),
			viewport_size: Size::new(0, 0),
			elements: Vec::new(),
			curve_elements: Vec::new(),
			path_elements: Vec::new(),
			image_elements: Vec::new(),
			text_elements: Vec::new(),
			revision: surface_revision,
			damage: Vec::new(),
			damage_base: None,
			motions: Vec::new(),
			motion_interval: 0.0,
			painted: None,
			opaque: CoverageRects::new(),
			blurred: CoverageRects::new(),
		}
	}
}

impl Render {
	/// Identifies this render's content; unchanged UI keeps the same revision across frames.
	pub fn revision(&self) -> RenderRevision {
		self.revision
	}

	/// Returns the base revision and the layout-unit regions that differ from it.
	///
	/// A consumer holding pixels for the base revision only needs to redraw inside these
	/// rectangles. `None` means everything changed. Rectangles cover element bounds plus any
	/// outward stroke and are already intersected with the element clip; consumers add their own
	/// pixel-space margins such as anti-aliasing, glyph padding, and blur kernels.
	pub fn damage(&self) -> Option<(RenderRevision, &[Geometry])> {
		self.damage_base.map(|base| (base, self.damage.as_slice()))
	}

	/// Returns the layout-unit rectangle that holds everything this render paints, or `None` when it paints nothing.
	///
	/// It covers what [`Self::damage`] rectangles cover for every element that draws: its bounds, outward stroke or
	/// shadow, and the path of its motion, inside its clip. A consumer that places the render over another picture only
	/// needs to touch this rectangle, plus its own pixel-space margins.
	pub fn painted(&self) -> Option<Geometry> {
		self.painted
	}

	/// Returns layout-unit rectangles inside the viewport that this render paints fully opaque, at most
	/// [`MAX_COVERAGE_RECTS`].
	///
	/// A renderer drawing a scene under the UI can skip shading there. The list never reports a pixel the UI leaves
	/// partly see-through, so it may miss covered areas; see [Render output](/docs/reference/gui/rendering#render-output) for
	/// which layers count.
	pub fn opaque(&self) -> &[Geometry] {
		&self.opaque
	}

	/// Returns layout-unit rectangles inside the viewport where what lies under this render only shows through a
	/// backdrop blur, at most [`MAX_COVERAGE_RECTS`].
	///
	/// A renderer drawing a scene under the UI can shade it coarsely there. The list may cover more than the blurs do,
	/// such as their rounded corners or the gaps between blurs it merged; see
	/// [Render output](/docs/reference/gui/rendering#render-output).
	pub fn blurred(&self) -> &[Geometry] {
		&self.blurred
	}

	#[cfg(test)]
	pub(crate) fn root(&self) -> &RenderElement {
		self.elements.iter().find(|e| e.placement.id == 1).unwrap()
	}

	#[cfg(test)]
	pub(crate) fn size(&self) -> usize {
		self.elements.len()
			+ self.curve_elements.len()
			+ self.path_elements.len()
			+ self.image_elements.len()
			+ self.text_elements.len()
	}

	/// Returns where a moving entry was drawn in the previous render, or `None` when it didn't move.
	///
	/// The render pass blurs the entry from there to its current [`RenderPlacement`]; see
	/// [`Self::motion_interval`] for the time the motion took.
	pub(crate) fn motion(&self, placement: &RenderPlacement) -> Option<&super::RenderMotion> {
		placement
			.motion
			.checked_sub(1)
			.and_then(|index| self.motions.get(index as usize))
	}

	/// Seconds evaluated between the previous render and this one, which every motion of this render spans.
	pub(crate) fn motion_interval(&self) -> f32 {
		self.motion_interval
	}

	pub(crate) fn elements(&self) -> impl Iterator<Item = &RenderElement> {
		self.elements.iter()
	}

	pub(crate) fn texts(&self) -> impl Iterator<Item = &RenderTextElement> {
		self.text_elements.iter()
	}

	pub(crate) fn curves(&self) -> impl Iterator<Item = &RenderCurveElement> {
		self.curve_elements.iter()
	}

	pub(crate) fn paths(&self) -> impl Iterator<Item = &RenderPathElement> {
		self.path_elements.iter()
	}

	pub(crate) fn images(&self) -> impl Iterator<Item = &RenderImageElement> {
		self.image_elements.iter()
	}
}

#[derive(Debug, Clone, PartialEq)]
pub struct UiEvent {
	pub target: Id,
	pub kind: Events,
	/// The scroll delta of an [`Events::Scrolled`] event, or the offset from the
	/// press point of an [`Events::Dragged`] event in the units of the source's parent.
	pub delta: Option<UiVector>,
	/// The released drag source of an [`Events::Dropped`] event, or the surface
	/// dropped on of an [`Events::DragEnded`] event.
	pub source: Option<Id>,
}

/// Builds an event addressed to `source` without a payload, such as a click or a drag notification.
fn bare_event(source: Id, kind: Events) -> UiEvent {
	UiEvent {
		target: source,
		kind,
		delta: None,
		source: None,
	}
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UiKeyEvent {
	pub target: Id,
	pub key: Key,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UiTextEditEvent {
	pub target: Id,
	pub edit: TextEdit,
}

#[cfg(test)]
mod tests;

use std::{
	boxed::Box,
	collections::{HashMap, VecDeque},
	future::Future,
	marker::PhantomData,
	pin::Pin,
	task::{Context as TaskContext, Poll, Waker},
};

use smallvec::SmallVec;
use utils::{RGBA, StableVec, StableVecHandle, r#async::FusedFuture};

use super::{
	ClipMask, ElementGeometry, ElementKey, Geometry, IdedElement, LayoutElement, LayoutExtent, RenderCurveElement,
	RenderElement, RenderImageElement, RenderPathElement, RenderPlacement, RenderTextElement,
	element::Id,
	flow::{Location, Location3, Offset, Size},
	layout_elements,
	navigation::{self, Direction},
	retained_tree::{ROOT_PATH, RetainedTree, TreeRevisions},
	slot_path,
	snapshot::Snapshot,
	visual_transform::Affine2,
};
use crate::rendering::Pointer;
use crate::ui::{
	Container, Depth, Text, Transform, UiPoint, UiVector,
	components::{curve::Curve, image::Image},
	drag::{Drag, DragCapture, DragDrop},
	font::TextSystem,
	geometry::point::normalized_to_layout,
	geometry::transform::Rotation,
	layout::intersection::{HitCurve, MouseClickAcceleration},
	primitive::{Events, Key, Primitives, TextEdit},
	style::{Color, ConcreteStyle, EdgeFeather, LayerKind},
};
