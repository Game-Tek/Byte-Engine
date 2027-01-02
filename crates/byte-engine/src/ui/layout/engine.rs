//! UI retained tree evaluation, interaction state, and render snapshots.

#![expect(
	clippy::disallowed_types,
	reason = "Not given one owner yet; see \"Give the remaining shared state one owner\" in todo.md"
)]

use std::{
	boxed::Box,
	collections::VecDeque,
	future::Future,
	marker::PhantomData,
	num::NonZeroU32,
	pin::Pin,
	task::{Context as TaskContext, Poll, Waker},
};

use smallvec::SmallVec;
use utils::{RGBA, StableVec, StableVecHandle, r#async::FusedFuture, hash::HashMap};

use super::{
	ClipMask, ElementGeometry, ElementKey, Geometry, IdedElement, LayoutElement, LayoutExtent, PathKey, RenderCurveElement,
	RenderElement, RenderImageElement, RenderPathElement, RenderPlacement, RenderTextElement,
	element::Id,
	flow::{Location, Location3, Offset, Size},
	layout_elements,
	navigation::{self, Direction},
	retained_tree::{ROOT_PATH, RetainedTree, Spares, TreeRevisions},
	slot_path,
	snapshot::Snapshot,
	visual_transform::Affine2,
};
use crate::rendering::Pointer;
use crate::ui::{
	Container, Depth, Text, Transform, UiPoint, UiVector,
	components::{
		curve::{Curve, CurveSegment},
		image::Image,
	},
	drag::{Drag, DragCapture, DragDrop},
	font::TextSystem,
	geometry::point::normalized_to_layout,
	geometry::transform::Rotation,
	interaction::InteractionStep,
	layout::intersection::{HitCurve, MouseClickAcceleration, QueryElement},
	primitive::{Events, Key, Primitives, TextEdit},
	style::{Color, ConcreteStyle, EdgeFeather, LayerKind},
};

/// Owns UI evaluation, text shaping, and input for one viewport ([`Self::new`]/[`Self::with_context`] -> [`Self::mount`] -> [`Self::evaluate`] -> [`Self::render`]).
pub struct Engine<C = ()> {
	/// The runtime, retained tree, and application context, lent to every task poll; see [`UiPoll`].
	core: UiPoll<C>,
	text_system: TextSystem,
	/// The factor every text's font size is multiplied by; see [`Self::set_text_scale`].
	text_scale: f32,
	input: InputState,
	focus: FocusState,
	layout: LayoutCache,
	render: RenderCache,
}

/// Pointer, hover, click, scroll, and key state queued between evaluations.
#[derive(Default)]
struct InputState {
	cursor_position: UiPoint,
	/// Whether a press is down, from [`Engine::pointer_pressed`] until its release or a cancel.
	is_clicking: bool,
	/// Sources released as clicks since the last evaluation, each actuated when it routes input.
	clicks: Vec<Id>,
	scrolls: Vec<UiVector>,
	/// The scrolls that change a value instead of scrolling; see [`Engine::adjust`].
	adjustments: Vec<UiVector>,
	/// The surface under the pointer after the last evaluation, for enter and exit events.
	hovered: Option<Id>,
	/// The ancestor chains of the previous and the new hover target, reused by every hover change.
	hover_chains: [Vec<Id>; 2],
	/// The pointer shape the held source or the hovered surface asks for after the last evaluation.
	pointer: Pointer,
	/// Whether [`Self::pointer`] changed since [`Engine::take_pointer_change`] last reported it.
	pointer_changed: bool,
	key_states: [bool; Key::COUNT],
	key_presses: VecDeque<Key>,
	/// Whether input arrived since the last evaluation, which the next one delivers; see [`Engine::next_tick`].
	pending: bool,
}

/// Focus navigation, text-edit, accept, and accessibility tree state.
#[derive(Default)]
struct FocusState {
	/// Directional focus moves queued since the last evaluation, applied in order; see [`Engine::move_focus`].
	moves: VecDeque<Direction>,
	/// Per-layer last placed focus (center + focusable flag) for kept-focus handoff.
	memory: Vec<FocusMemory>,
	/// Last revealed focus per layer so only new focus triggers scroll-into-view.
	revealed: Vec<runtime::Focus>,
	/// The boxes of the element keys reach after the last evaluation, so a focus box change wakes its waits.
	focus_box: Option<ElementGeometry>,
	/// Reused by kept focus to list the layers that have a placed focusable container.
	layers: Vec<Option<Id>>,
	/// Reused by directional moves for their breadth-first walks.
	walk: VecDeque<usize>,
	text_edits: VecDeque<TextEdit>,
	/// Queued Enter presses (`true`) and releases (`false`) for focused-element accept.
	accepts: VecDeque<bool>,
	/// The element the routed accept press marked, which its release actuates while it keeps focus.
	accept_target: Option<Id>,
	/// Retained accessibility tree for incremental host updates.
	accessibility: accessibility_tree::AccessibilityTree,
}

/// Retained layout, visual transform, hit-index, and placement-motion buffers.
#[derive(Default)]
struct LayoutCache {
	retained: Option<RetainedLayout>,
	visual_state: Vec<VisualState>,
	visual_masks: Vec<ClipMask>,
	visual_state_key: Option<(u64, u64, Size)>,
	measurements: Vec<super::Measurement>,
	/// Flow placement stays in layout units while snapshots expose transformed surfaces.
	placement: Vec<LayoutElement>,
	placement_indices: Vec<usize>,
	transforms: Vec<Affine2>,
	transform_work: Vec<usize>,
	/// Placed elements inside the subtrees moved since the retained layout, parents before children.
	dirty: Vec<usize>,
	hit_curves: HashMap<Id, crate::ui::components::curve::FlattenedCurve>,
	/// Each tree index's entry in the retained hit index, or `u32::MAX` when it has none.
	hit_offsets: Vec<u32>,
	/// Earliest box per element since the retained render (valid only for [`Self::moved_generation`]).
	moved_boxes: Vec<clipping::MovedBox>,
	/// The generation of current [`Self::moved_boxes`] records. Advancing it forgets every record without a write.
	moved_generation: u64,
	/// Placement-motion springs for children of spring-animated containers.
	placement_motion: placement_motion::PlacementMotion,
}

impl LayoutCache {
	/// Borrows the placement slices for [`scroll_motion::ScrollLayout`].
	fn scroll_layout(&self) -> scroll_motion::ScrollLayout<'_> {
		scroll_motion::ScrollLayout::new(&self.placement, &self.placement_indices, &self.transforms)
	}

	/// Refreshes inherited clipping/opacity (incrementally over [`Self::dirty`] when only `transformed_from` visual transforms changed).
	fn prepare_appearance(
		&mut self,
		elements: Option<&[LayoutElement]>,
		tree: &RetainedTree,
		layout_revision: u64,
		size: Size,
		transformed_from: Option<u64>,
	) {
		let key = (tree.revisions.appearance, layout_revision, size);
		if self.visual_state_key == Some(key) {
			return;
		}
		let elements = elements.unwrap_or_else(|| {
			self.retained
				.as_ref()
				.expect("UI layout was not retained. Evaluation did not prepare its snapshot.")
				.elements
				.as_slice()
		});
		let previous = transformed_from.map(|revision| (tree.revisions.appearance, revision, size));
		if previous.is_some() && self.visual_state_key == previous && self.visual_state.len() == tree.elements.len() {
			for &index in &self.dirty {
				let element = &elements[self.placement_indices[index]];
				self.visual_state[index] =
					inherited_visual_state(element, index, tree, &self.visual_state, &mut self.visual_masks);
			}
		} else {
			prepare_visual_state(elements, tree, &mut self.visual_state, &mut self.visual_masks);
		}
		self.visual_state_key = Some(key);
	}
}

/// Retained render snapshot, buffer pools, damage footprints, and motion-blur scratch state.
#[derive(Default)]
struct RenderCache {
	retained: Option<RetainedRender>,
	/// Buffers of render entries that dropped off the lists, which later entries reuse.
	spares: Spares,
	/// What each rendered element last looked like, by tree index, so the next render can report damage.
	rendered_footprints: Vec<Option<Footprint>>,
	footprint_scratch: Vec<Option<Footprint>>,
	/// Depth and snapshot offset of each visible element, kept so ordering never allocates.
	depth_order: Vec<(u32, u32)>,
	/// The layout revision that last moved each tree index, so a render walk can skip the rest.
	dirty_stamps: Vec<u64>,
	/// The revision the next changed render receives. Each engine numbers its own renders.
	next_revision: u64,
	/// Moving elements and their swept blur areas from the retained render so next frame settles and repairs them.
	moving: Vec<(usize, Option<Geometry>)>,
	/// The previous render's `moving`, kept so listing moving elements allocates nothing while they keep moving.
	moving_scratch: Vec<(usize, Option<Geometry>)>,
	/// Triggers a rebuild on next [`Engine::render`] so previously moving elements settle sharp.
	settle_motion: bool,
	/// Frame time evaluated since the retained render was built, which its successor's motion spans.
	motion_interval: crate::simulation::time::MediaTime,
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

/// Borrows the retained layout separately from `Engine` so input routing can hit-test while mutating other fields.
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

/// Visual fingerprint of one rendered element so unchanged elements emit no damage.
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
	/// Pointer position in layout units (compares directly with [`Geometry`]).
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

impl Default for Engine<()> {
	fn default() -> Self {
		Self::new()
	}
}

impl Engine<()> {
	/// Creates a UI engine without shared context; next call [`Self::mount`].
	pub fn new() -> Self {
		Self::with_context(())
	}
}

impl<C: 'static> Engine<C> {
	/// Uses custom [`crate::ui::Fonts`] (first = default; pass the same list to the UI render pass, select via [`Properties::font`](crate::ui::Properties::font)).
	pub fn with_fonts(mut self, fonts: crate::ui::Fonts<'_>) -> Self {
		self.text_system = TextSystem::with_fonts(fonts);
		self
	}

	/// Replaces the fonts this engine lays text out with and invalidates text measurements so the next evaluation
	/// re-measures with the new faces.
	pub fn set_fonts(&mut self, fonts: crate::ui::Fonts<'_>) {
		self.text_system = TextSystem::with_fonts(fonts);
		self.core.tree.invalidate_texts();
		self.layout.retained = None;
		self.render.retained = None;
	}

	/// Returns the size `text` takes in the font named `font` at `font_size`, as a text element with them would lay out,
	/// to size what has to match it, such as a grid of characters.
	pub fn measure_text(&mut self, text: &str, font: Option<&'static str>, font_size: f32) -> Size {
		self.text_system.measure(text, font, font_size * self.text_scale, None)
	}

	/// Creates a UI engine with shared context `ctx`; next call [`Self::mount`], then [`Self::evaluate`]/[`Self::render`].
	pub fn with_context(ctx: C) -> Self {
		let (sender, commands) = std::sync::mpsc::channel();
		Self {
			core: UiPoll {
				runtime: Runtime::new(),
				ctx,
				tree: RetainedTree::new(),
				commands,
				sender,
				written: false,
			},
			text_system: TextSystem::new(),
			text_scale: 1.0,
			input: InputState::default(),
			focus: FocusState::default(),
			layout: LayoutCache {
				moved_generation: 1,
				..Default::default()
			},
			render: RenderCache {
				next_revision: 1,
				..Default::default()
			},
		}
	}

	/// Sets the host [`Waker`] notified when a background task wakes a UI component.
	pub fn set_waker(&mut self, waker: Waker) {
		self.core.runtime.tasks.set_host_waker(waker);
	}

	/// Earliest instant this engine needs [`Self::evaluate`] (now if input, animations, motion, focus, context writes, or unlaid edits are pending; else next timer or `None`).
	pub fn next_tick(&self) -> Option<std::time::Instant> {
		let runtime = &self.core.runtime;
		let unlaid = self
			.layout
			.retained
			.as_ref()
			.is_none_or(|retained| retained.tree.any != self.core.tree.revisions.any);
		// Moving elements need one more render to draw still.
		let settling = !self.render.moving.is_empty();
		if self.input.pending
			|| unlaid
			|| settling
			|| runtime.needs_tick()
			|| self.layout.placement_motion.moving()
			|| runtime.scroll.moving()
			|| runtime.focus != self.focus.revealed
			|| (self.core.written && runtime.has_readers()) {
			return Some(std::time::Instant::now());
		}
		runtime.next_deadline()
	}

	/// Switches animation frames ([`EvaluationContext::animation`]) to a manual clock advanced by `elapsed` (timers keep wall clock).
	pub fn advance_clock(&mut self, elapsed: crate::simulation::time::MediaTime) {
		self.core.runtime.clock.advance(elapsed);
	}

	/// Sets [`MotionPreference::Reduced`](crate::accessibility::MotionPreference::Reduced) before [`Self::evaluate`] so animations snap to targets while keeping callbacks.
	pub fn set_motion(&mut self, motion: crate::accessibility::MotionPreference) {
		self.core.runtime.motion = motion;
	}

	/// Scales all font sizes before [`Self::evaluate`], invalidating cached text measurements on change.
	pub fn set_text_scale(&mut self, text_scale: f32) {
		if self.text_scale != text_scale {
			self.text_scale = text_scale;
			self.core.tree.invalidate_texts();
		}
	}

	/// Returns the application context components read through [`EvaluationContext::with`].
	pub fn ctx(&self) -> &C {
		&self.core.ctx
	}

	/// Mutably borrows context and marks it written so polled readers re-evaluate (prefer [`Self::ctx`] when reading; call before [`Self::evaluate`] to avoid extra [`Self::next_tick`]).
	pub fn ctx_mut(&mut self) -> &mut C {
		self.core.written = true;
		&mut self.core.ctx
	}

	/// Mounts the root async component; call [`Self::evaluate`] each frame after updating input.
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

	/// Evaluates UI tasks/layout/input for `size` (cancelling active gestures via [`Self::cancel`] on resize) and returns a snapshot; next call [`Self::render`] for [`crate::ui::UiRenderPass`].
	pub fn evaluate(&mut self, size: Size, frame_allocator: &bumpalo::Bump) -> Snapshot<'_> {
		// Layout distances and the held source's place change with the viewport.
		if self.layout.retained.as_ref().is_some_and(|retained| retained.size != size) {
			self.cancel();
		}
		self.input.pending = false;
		self.sync_pointer_state(size);
		self.route_drag();
		self.core.runtime.begin_frame();
		// Animations move before the tasks the frame woke run, so those tasks see where they stand this frame.
		tick_animations(&mut self.core);
		self.render.motion_interval += self.core.runtime.frame_time;
		self.render.settle_motion = !self.render.moving.is_empty();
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
		// Capture scroll anchors while the tree and last layout still match, before woken tasks mutate the tree.
		let scroll_layout = self.layout.scroll_layout();
		self.core.runtime.scroll.refresh_anchors(&self.core.tree, &scroll_layout);

		poll_ready_tasks(&mut self.core);
		let retained = self
			.layout
			.retained
			.as_ref()
			.expect("UI layout was not retained. Evaluation did not prepare its snapshot.");
		snapshot_of(retained)
	}

	// Flows are pure, so placement replays only when the tree's placement inputs or the size change.
	fn build_layout(&mut self, size: Size, frame_allocator: &bumpalo::Bump) {
		// Scroll deltas land on the container under the pointer in the frame the player saw.
		let over = if self.input.scrolls.is_empty() {
			None
		} else {
			self.layout
				.retained
				.as_ref()
				.and_then(|retained| snapshot_of(retained).hit(self.input.cursor_position, None))
		};
		let tree = &mut self.core.tree;
		// Step scroll and placement springs before layout so placement sees current offsets.
		let runtime = &mut self.core.runtime;
		let (elapsed, motion) = (runtime.frame_time, runtime.motion);
		let pointer = runtime.drag.capture().map(|capture| capture.position);
		let layout = self.layout.scroll_layout();
		let input = scroll_motion::ScrollInput {
			pointer,
			deltas: &self.input.scrolls,
			over,
		};
		if runtime.scroll.step(tree, &layout, input, elapsed, motion) {
			runtime.wake_state_waits();
		}
		// Step placement springs as visual edits so a replayed layout retargets from their current pose.
		self.layout.placement_motion.step(tree, elapsed, motion);
		let mut revisions = tree.revisions;
		let unchanged = self
			.layout
			.retained
			.as_ref()
			.is_some_and(|retained| retained.tree.any == revisions.any && retained.size == size);
		if !unchanged {
			let placement_unchanged = self.layout.retained.as_ref().is_some_and(|retained| {
				retained.tree.placement == revisions.placement
					&& retained.size == size
					// Re-measure only edited texts, keeping cached sizes if full layout runs.
					&& tree.text_changes.iter().all(|&index| {
						let cached = &mut self.layout.measurements[index];
						let Some((_, available, previous_size)) = *cached else {
							return false;
						};
						super::measure_element(&tree.elements[index], available, &mut self.text_system, self.text_scale, cached)
							== previous_size
					})
			});
			let visuals_changed = !tree.visual_changes.is_empty();
			let use_retained = placement_unchanged && !visuals_changed;
			let mut placed = Vec::new_in(frame_allocator);
			self.layout.dirty.clear();
			if placement_unchanged && visuals_changed {
				placed.extend_from_slice(&self.layout.retained.as_ref().unwrap().elements);
				// Recompute from retained placement, never from already transformed bounds.
				// An edited ancestor owns the whole subtree, including nested edited roots.
				for &index in &tree.visual_changes {
					let covered = tree.lineage(index).skip(1).any(|ancestor| tree.visual_changed(ancestor));
					if !covered {
						update_visual_subtree(index, tree, &mut self.layout, &mut placed, true);
					}
				}
			} else if !placement_unchanged {
				// A replayed layout draws still, so boxes visual edits recorded before it start no motion.
				self.layout.moved_generation += 1;
				placed = layout_elements(
					tree,
					size,
					&mut self.text_system,
					self.text_scale,
					&mut self.layout.measurements,
					frame_allocator,
				);
				self.layout.placement.clear();
				self.layout.placement.extend_from_slice(&placed);
				self.layout.transforms.resize(tree.elements.len(), Affine2::identity());
				self.layout.moved_boxes.resize(tree.elements.len(), clipping::MovedBox::stale());
				self.layout.placement_indices.clear();
				self.layout.placement_indices.resize(tree.elements.len(), usize::MAX);
				for (offset, element) in self.layout.placement.iter().enumerate() {
					self.layout.placement_indices[element.index] = offset;
				}
				// Retarget placement springs to the new boxes; their shifts are included in retained revisions.
				self.layout
					.placement_motion
					.retarget(tree, &self.layout.placement, &self.layout.placement_indices);
				// A new layout can shrink a scroll's range, so each position is kept within it before the pass below.
				let layout = self.layout.scroll_layout();
				if self.core.runtime.scroll.fit(tree, &layout) {
					self.core.runtime.wake_state_waits();
				}
				revisions = tree.revisions;
				for index in 0..tree.elements.len() {
					if tree.parent(index).is_none() {
						update_visual_subtree(index, tree, &mut self.layout, &mut placed, false);
					}
				}
				self.layout.dirty.clear();
			}
			let geometry_unchanged = self.layout.retained.as_ref().is_some_and(|retained| {
				retained.size == size
					&& retained.tree.clip == revisions.clip
					&& !visuals_changed
					&& (placement_unchanged || retained.elements.as_slice() == placed.as_slice())
			});
			if !geometry_unchanged {
				// Advance revision on resize so cached snapshots stay distinct.
				let layout_revision = self.layout.retained.as_ref().map_or(1, |retained| retained.revision + 1);
				// Only the transformed subtrees moved, so appearance outside them is still current.
				let transformed_from = self
					.layout
					.retained
					.as_ref()
					.filter(|_| placement_unchanged && visuals_changed)
					.map(|retained| retained.revision);
				self.layout.prepare_appearance(
					(!use_retained).then_some(placed.as_slice()),
					tree,
					layout_revision,
					size,
					transformed_from,
				);
				// Patch retained hit index in place when only visual subtrees moved and topology is unchanged.
				let refreshed = transformed_from.is_some()
					&& self.layout.hit_offsets.len() == tree.elements.len()
					&& self
						.layout
						.retained
						.as_ref()
						.is_some_and(|retained| retained.tree.clip == revisions.clip)
					&& refresh_hit_entries(&mut self.layout, &placed, tree, frame_allocator);
				let hit = (!refreshed).then(|| {
					let elements = if use_retained {
						self.layout.retained.as_ref().unwrap().elements.as_slice()
					} else {
						placed.as_slice()
					};
					clipped_hit_elements(
						elements,
						tree,
						&self.layout.visual_state,
						&mut self.layout.hit_curves,
						frame_allocator,
					)
				});
				// A stable topology keeps IDs and layout order, so update only changed bounds.
				// Structural edits also advance the clip revision (`TreeRevisions::clip`), including removal and remount of the same ID.
				{
					let elements = if use_retained {
						self.layout.retained.as_ref().unwrap().elements.as_slice()
					} else {
						placed.as_slice()
					};
					if let Some(previous) = self
						.layout
						.retained
						.as_ref()
						.filter(|retained| retained.tree.clip == revisions.clip)
					{
						let runtime = &mut self.core.runtime;
						debug_assert_eq!(previous.elements.len(), elements.len());
						for (previous, element) in previous.elements.iter().zip(elements.iter()) {
							debug_assert_eq!(previous.id, element.id);
							// Skip unchanged bounds; transforms never alter content extent.
							if previous.position != element.position
								|| previous.size != element.size
								|| previous.display_size != element.display_size
								|| previous.display_offset != element.display_offset
								|| previous.content != element.content
							{
								let published = runtime::Published::of(element, &self.layout.placement, &self.layout.placement_indices);
								runtime.geometry.insert(element.id, published);
							}
						}
					} else {
						self.core
							.runtime
							.update_geometry(elements, &self.layout.placement, &self.layout.placement_indices);
					}
				}
				self.core.runtime.wake_extent_changes();
				let retained = self.layout.retained.get_or_insert_with(|| RetainedLayout {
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
				if !use_retained {
					retained.elements.clear();
					retained.elements.extend_from_slice(&placed);
				}
				if let Some(hit) = hit {
					retained.acceleration.update(&hit.elements, &hit.curves, &hit.points);
					self.layout.hit_offsets.clear();
					self.layout.hit_offsets.resize(tree.elements.len(), u32::MAX);
					for (offset, &index) in hit.tree_indices.iter().enumerate() {
						if index != usize::MAX {
							self.layout.hit_offsets[index] = offset as u32;
						}
					}
				}
			}
			let retained = self
				.layout
				.retained
				.as_mut()
				.expect("UI layout was not retained. Evaluation did not prepare its snapshot.");
			// Every class is current now, clipping included: an unchanged geometry already had the same clip revision.
			retained.tree = revisions;
			tree.text_changes.clear();
			tree.clear_visual_changes();
		}
	}

	fn sync_pointer_state(&mut self, size: Size) {
		self.core.runtime.pointer = PointerState {
			position: normalized_to_layout(self.input.cursor_position, size),
			pressed: self.input.is_clicking,
		};
	}

	/// Hit-tests this frame's pointer once, then delivers hover changes, clicks, and scrolls.
	fn route_input_events(&mut self) {
		let held = self.core.runtime.drag.capture().map(|capture| capture.source);
		let position = self.input.cursor_position;
		let retained = self
			.layout
			.retained
			.as_ref()
			.expect("UI layout was not retained. Evaluation did not prepare its snapshot.");
		let snapshot = snapshot_of(retained);
		let hovered = snapshot.hit(position, held);
		// Every scroll this frame lands on the same position.
		let target = if self.input.scrolls.is_empty() && self.input.adjustments.is_empty() {
			None
		} else {
			snapshot.hit(position, None)
		};

		self.route_hover(hovered, held);
		self.resolve_pointer(held.or(hovered));
		for target in self.input.clicks.drain(..) {
			self.core.runtime.push_event(bare_event(target, Events::Actuated));
		}

		while let Some(delta) = self.input.scrolls.pop() {
			if let Some(target) = target {
				self.route_bubbling_event(target, Events::Scrolled, Some(delta), None);
			}
		}
		while let Some(delta) = self.input.adjustments.pop() {
			if let Some(target) = target {
				self.route_bubbling_event(target, Events::Adjusted, Some(delta), None);
			}
		}
	}

	/// Releases focus in `target`'s layer unless the press hit inside the focused element, its holder, or a focusable container.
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

	/// Routes pointer enter/exit events; skips `held` so surfaces underneath dragged items receive hover and drop previews.
	// Kept small so the unchanged-hover comparison stays inline in every idle evaluation.
	#[inline]
	fn route_hover(&mut self, hovered: Option<Id>, held: Option<Id>) {
		if held.is_some() {
			self.core.runtime.drag.set_over(hovered);
		}
		let previous = std::mem::replace(&mut self.input.hovered, hovered);
		if previous != hovered {
			self.route_hover_change(previous, hovered);
		}
	}

	/// Sends pointer exits and entries to the surfaces between the previous and the new hover target.
	#[cold]
	fn route_hover_change(&mut self, previous: Option<Id>, hovered: Option<Id>) {
		let tree = &self.core.tree;
		let [exited, entered] = &mut self.input.hover_chains;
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

	/// Resolves pointer shape from `target` and ancestors every evaluation so style edits (e.g. [`Pointer::NotAllowed`]) update without mouse motion.
	fn resolve_pointer(&mut self, target: Option<Id>) {
		let tree = &self.core.tree;
		let pointer = target
			.into_iter()
			.flat_map(|id| tree.ancestors(id))
			.find_map(|id| match &tree.element(id)?.primitive {
				Primitives::Container(container) => container.pointer(),
				_ => None,
			})
			.unwrap_or_default();
		if pointer != self.input.pointer {
			self.input.pointer = pointer;
			self.input.pointer_changed = true;
		}
	}

	/// Emits drag motion once per evaluation in the source parent's local units so zoomed layers track the pointer.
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
			.and_then(|parent| self.layout.transforms.get(parent))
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
		let size = self.layout.retained.as_ref()?.size;
		Some(normalized_to_layout(position, size))
	}

	/// Frontmost surface at normalized window coordinates in the last evaluated frame (no layout).
	pub fn hit(&self, position: UiPoint) -> Option<Id> {
		snapshot_of(self.layout.retained.as_ref()?).hit(position, None)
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

	/// Applies queued directional focus moves sequentially against the last layout.
	fn route_focus_moves(&mut self) {
		if self.focus.moves.is_empty() {
			return;
		}
		let Some(layout) = self.layout.retained.as_ref() else {
			self.focus.moves.clear();
			return;
		};
		let tree = &self.core.tree;
		let runtime = &mut self.core.runtime;
		let focusable = |element: &&LayoutElement| tree.is_focusable(element.id);
		while let Some(direction) = self.focus.moves.pop_front() {
			let source = runtime
				.focused()
				.and_then(|id| Some((id, runtime.geometry.get(&id)?.geometry.logical)));
			// Stay in source's layer, or pick the frontmost focusable container's layer (`max_by_key` keeps later ties).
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
				Some((id, _)) => tree_move(tree, &runtime.geometry, layer, id, direction, &mut self.focus.walk),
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

	/// Scrolls newly focused elements into view within their scroll containers.
	fn reveal_focus(&mut self) {
		let runtime = &mut self.core.runtime;
		if runtime.focus == self.focus.revealed {
			return;
		}
		let layout = self.layout.scroll_layout();
		for focus in &runtime.focus {
			if !self.focus.revealed.contains(focus) {
				runtime.scroll.reveal(&self.core.tree, &layout, focus.element);
			}
		}
		self.focus.revealed.clear();
		self.focus.revealed.extend_from_slice(&runtime.focus);
	}

	/// Wakes focus-box waiters when the focused element's geometry changes.
	fn follow_focus_box(&mut self) {
		let runtime = &mut self.core.runtime;
		let focus_box = runtime.focus_box();
		if focus_box != self.focus.focus_box {
			self.focus.focus_box = focus_box;
			runtime.wake_state_waits();
		}
	}

	/// Releases unplaced focus and keeps one focusable container focused per layer that has any.
	fn keep_focus(&mut self) {
		let Some(layout) = self.layout.retained.as_ref() else {
			return;
		};
		let tree = &self.core.tree;
		let runtime = &mut self.core.runtime;
		runtime.release_unplaced();
		// A removed layer's memory has nothing left to hand focus to.
		self.focus
			.memory
			.retain(|memory| memory.layer.is_none_or(|layer| tree.element_indices.contains_key(&layer)));
		let focusable = |element: &&LayoutElement| tree.is_focusable(element.id);
		// Each layer with a placed focusable container, once. A UI has a few layers, so a scan finds repeats.
		let layers = &mut self.focus.layers;
		layers.clear();
		for element in layout.elements.iter().filter(focusable) {
			let layer = tree.layer_of(element.id);
			if !layers.contains(&layer) {
				layers.push(layer);
			}
		}
		for &layer in layers.iter() {
			let memory = self.focus.memory.iter().find(|memory| memory.layer == layer);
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
			match self.focus.memory.iter_mut().find(|memory| memory.layer == focus.layer) {
				Some(memory) => *memory = remembered,
				None => self.focus.memory.push(remembered),
			}
		}
	}

	/// Publishes pointer/Enter pressed targets that would actuate on release.
	fn update_pressed(&mut self) {
		let runtime = &mut self.core.runtime;
		let retained = self
			.layout
			.retained
			.as_ref()
			.expect("UI layout was not retained. Evaluation did not prepare its snapshot.");
		let position = self.input.cursor_position;
		// The held source is pressed while a release here would click it: before activation, and over it.
		let scrolling = runtime.drag.scrolling();
		let pointer = runtime
			.drag
			.capture()
			.filter(|capture| !capture.dragging && !scrolling)
			.map(|capture| capture.source)
			.filter(|&source| snapshot_of(retained).hit(position, None) == Some(source));
		let enter = self.focus.accept_target.filter(|&target| runtime.focused() == Some(target));
		runtime.set_pressed([pointer, enter]);
	}

	/// Actuates the Enter-marked element on release if it is still focused.
	fn route_accepts(&mut self) {
		let runtime = &mut self.core.runtime;
		while let Some(pressed) = self.focus.accepts.pop_front() {
			if pressed {
				self.focus.accept_target = runtime.focused();
			} else if let Some(target) = self.focus.accept_target.take()
				&& runtime.focused() == Some(target)
			{
				runtime.push_event(bare_event(target, Events::Actuated));
			}
		}
	}

	/// Delivers the key presses and text edits queued since the last evaluation to the focused element.
	fn route_focused_input(&mut self) {
		// Most evaluations have no typed input, so skip resolving focus for them.
		if self.input.key_presses.is_empty() && self.focus.text_edits.is_empty() {
			return;
		}
		let runtime = &mut self.core.runtime;
		let target = runtime.focused();
		route_focused(&mut self.input.key_presses, runtime, target, |target, key| UiKeyEvent {
			target,
			key,
		});
		route_focused(&mut self.focus.text_edits, runtime, target, |target, edit| UiTextEditEvent {
			target,
			edit,
		});
	}

	/// Returns retained render data for [`crate::ui::UiRenderPass`] (same [`Render::revision`] while unchanged; only clone on change so the engine can reuse buffers).
	pub fn render(&mut self) -> &Render {
		let layout = self
			.layout
			.retained
			.as_ref()
			.expect("UI render has no layout to draw. The most likely cause is calling render before the first evaluate.");
		let (layout_revision, size) = (layout.revision, layout.size);
		let tree_revision = self.core.tree.revision();
		let retained = !self.render.settle_motion
			&& self.render.retained.as_ref().is_some_and(|retained| {
				retained.tree.any == tree_revision && retained.layout_revision == layout_revision && retained.size == size
			});
		if !retained {
			self.render.build(&mut self.layout, &self.core.tree, self.text_scale);
		}
		&self
			.render
			.retained
			.as_ref()
			.expect("UI render must be retained after a rebuild. The most likely cause is a rebuild that returned early.")
			.render
	}

	pub fn update_scroll_state(&mut self, delta: UiVector) {
		self.input.pending = true;
		self.input.scrolls.push(delta);
	}

	/// Queues a scroll by `delta` that changes the value under the pointer instead of scrolling, sent as
	/// [`Events::Adjusted`]. Call it instead of [`Self::update_scroll_state`] while the user holds the modifier the
	/// application picked for that, such as Alt.
	pub fn adjust(&mut self, delta: UiVector) {
		self.input.pending = true;
		self.input.adjustments.push(delta);
	}

	/// Asks what's at normalized `position` for its menu, sent as [`Events::MenuRequested`]. Call it when the button the
	/// application picked for menus goes down, such as the right one.
	pub fn request_menu(&mut self, position: UiPoint) {
		self.input.cursor_position = position;
		self.input.pending = true;
		if let Some(target) = self.hit(position) {
			self.route_bubbling_event(target, Events::MenuRequested, None, None);
		}
	}

	/// Updates `key` state for focused [`on_key`](crate::ui::EvaluationContext::on_key) waits; [`Key::Enter`] also actuates via [`Events::Actuated`] on release.
	pub fn update_key_state(&mut self, key: Key, pressed: bool) {
		self.input.pending = true;
		let slot = &mut self.input.key_states[key as usize];
		let was_pressed = std::mem::replace(slot, pressed);
		if pressed == was_pressed {
			return;
		}
		if pressed {
			self.input.key_presses.push_back(key);
		}
		if key == Key::Enter {
			self.focus.accepts.push_back(pressed);
		}
	}

	/// Re-fires a held key for focused [`on_key`](crate::ui::EvaluationContext::on_key) waits without releasing it.
	pub fn repeat_key(&mut self, key: Key) {
		debug_assert!(
			self.input.key_states[key as usize],
			"A key repeated while it isn't held. The most likely cause is a press that never reached the UI engine. Pass the press to `update_key_state` first."
		);
		self.input.pending = true;
		self.input.key_presses.push_back(key);
	}

	/// Queues a directional focus move among [`Properties::focusable`](crate::ui::Properties::focusable) containers for next [`Self::evaluate`], sending [`Events::FocusBlocked`] if nothing lies that way.
	pub fn move_focus(&mut self, direction: Direction) {
		self.input.pending = true;
		self.focus.moves.push_back(direction);
	}

	/// Tells the interface that the user asked to close its window, sent to the root component as
	/// [`Events::CloseRequested`]. Call it when the window reports
	/// [`Events::Close`](crate::ghi::platform::window::Events::Close).
	///
	/// The engine closes nothing. A window with [`Features::ASKS_TO_CLOSE`](crate::rendering::Features::ASKS_TO_CLOSE)
	/// stays open until the application sends [`CloseWindow`](crate::rendering::CloseWindow).
	pub fn request_close(&mut self) {
		self.core.runtime.push_event(bare_event(Id::MIN, Events::CloseRequested));
		self.input.pending = true;
	}

	pub fn input_character(&mut self, character: char) {
		self.input.pending = true;
		if character != '\0' {
			self.focus.text_edits.push_back(TextEdit::Inserted(character));
		}
	}

	pub fn delete_text_backward(&mut self) {
		self.input.pending = true;
		if let Some(character) = self.focused_text_field_last_char() {
			self.focus.text_edits.push_back(TextEdit::Deleted(character));
		}
	}

	/// Updates pointer position (normalized coords) and active capture; returns whether a source is held (end with [`Self::pointer_released`]).
	pub fn pointer_moved(&mut self, position: UiPoint) -> bool {
		self.input.pending |= self.input.cursor_position != position;
		self.input.cursor_position = position;
		let Some(point) = self.layout_point(position) else {
			return false;
		};
		let held = self.core.runtime.drag.move_to(point);
		self.begin_scroll_gesture();
		held
	}

	/// Promotes a held press past the drag threshold into a scroll on the innermost matching scroll container.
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
		let layout = self.layout.scroll_layout();
		let runtime = &mut self.core.runtime;
		runtime.scroll.begin(owner, point, &self.core.tree, &layout);
		runtime.drag.start_scrolling();
	}

	/// Presses at normalized `position`, capturing the hit surface ([`Events::Grabbed`], draggable via [`Properties::draggable`](crate::ui::Properties::draggable)) and clearing layer focus; returns `false` if unhandled.
	pub fn pointer_pressed(&mut self, position: UiPoint) -> bool {
		self.input.cursor_position = position;
		self.input.is_clicking = true;
		self.input.pending = true;
		let source = self.hit(position);
		self.release_pressed_focus(source);
		let (Some(source), Some(point)) = (source, self.layout_point(position)) else {
			return false;
		};
		let draggable = self.core.tree.container(source).is_some_and(|container| container.draggable());
		let runtime = &mut self.core.runtime;
		if !runtime.drag.press(source, point, draggable) {
			return false;
		}
		runtime.push_event(bare_event(source, Events::Grabbed));
		runtime.scroll.note_interaction(Some(source));
		// Pressing moving scroll content stops it and starts scrolling instead of clicking it.
		if let Some(owner) = runtime.scroll.moving_owner(&self.core.tree, source) {
			self.start_scroll(owner, point);
		}
		true
	}

	/// Releases the held gesture as a click ([`Events::Actuated`]) or drop ([`Events::Dropped`]), always emitting [`Events::DragEnded`] for next [`Self::evaluate`].
	pub fn pointer_released(&mut self, position: UiPoint) -> Option<DragDrop> {
		self.input.cursor_position = position;
		self.input.is_clicking = false;
		self.input.pending = true;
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
			self.input.clicks.push(held);
		}
		// Resolve drop target now against the last layout so a cancel/resize before evaluate cannot lose events.
		let target = dropped.and_then(|dropped| {
			let point = crate::ui::flow::Location::new(dropped.position.x, dropped.position.y);
			self.layout
				.retained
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

	/// Looks up an element's last-evaluated geometry by key `path` (e.g. for test clicks via [`Self::pointer_pressed`]).
	///
	/// A tool outside the process names elements by the same path in a [`UiInteraction`](crate::ui::UiInteraction).
	pub fn find<K: Into<PathKey>>(&self, path: impl IntoIterator<Item = K>) -> Option<ElementGeometry> {
		self.geometry(self.locate(path)?)
	}

	/// The placed element at `path`; see [`Self::find`].
	pub(crate) fn locate<K: Into<PathKey>>(&self, path: impl IntoIterator<Item = K>) -> Option<Id> {
		// No slot has the root's path, so an empty path finds nothing.
		Id::new(self.follow(path)?).filter(|id| self.core.runtime.geometry.contains_key(id))
	}

	/// Whether `path` leads to an element or a component, placed or not.
	pub(crate) fn declares<K: Into<PathKey>>(&self, path: impl IntoIterator<Item = K>) -> bool {
		self.follow(path).is_some_and(|path| self.core.tree.declares(path))
	}

	/// Hashes `path` into the id it names, which needs no walk of the tree but to find a list's item.
	fn follow<K: Into<PathKey>>(&self, path: impl IntoIterator<Item = K>) -> Option<u64> {
		path.into_iter().try_fold(ROOT_PATH, |parent, key| match key.into() {
			PathKey::Slot(key) => Some(slot_path(parent, key).get()),
			PathKey::Item(place) => {
				let collection = slot_path(parent, ElementKey::hashed(COLLECTION_KEY)).get();
				self.core.tree.item_at(collection, place)
			}
		})
	}

	/// The middle of what the last evaluated frame shows of element `id`, in normalized window coordinates, or `None`
	/// when it's clipped away or outside the window.
	pub(crate) fn visible_center(&self, id: Id) -> Option<UiPoint> {
		let size = self.layout.retained.as_ref()?.size;
		let clip = self.layout.visual_state.get(self.core.tree.index_of_id(id)?)?.clip;
		let shown = clip
			.apply(self.geometry(id)?.logical)?
			.intersect(Geometry::new(Location3::new(0.0, 0.0, 0), size))?;
		let [x, y] = [shown.x() + shown.width() * 0.5, shown.y() + shown.height() * 0.5];
		Some(UiPoint::new(x * 2.0 / size.x() - 1.0, 1.0 - y * 2.0 / size.y()))
	}

	/// Whether one of the elements holds the other, or they're the same.
	pub(crate) fn related(&self, a: Id, b: Id) -> bool {
		self.core.tree.ancestors(a).any(|id| id == b) || self.core.tree.ancestors(b).any(|id| id == a)
	}

	/// Whether `id` is a container that can take the focus.
	pub(crate) fn focusable(&self, id: Id) -> bool {
		self.core.tree.is_focusable(id)
	}

	/// Whether `id` is a container that scrolls.
	pub(crate) fn scrolls(&self, id: Id) -> bool {
		self.core.tree.container(id).is_some_and(|container| container.scroll().is_some())
	}

	/// The element keys reach.
	pub(crate) fn focused(&self) -> Option<Id> {
		self.core.runtime.focused()
	}

	/// How many times the engine was evaluated.
	pub(crate) fn frame(&self) -> u64 {
		self.core.runtime.frame
	}

	/// Plays one step of an interaction that [`Interactions::steps`](crate::ui::Interactions::steps) returned, as the
	/// input it stands for. Next, call [`Self::evaluate`].
	pub fn play(&mut self, step: InteractionStep) {
		match step {
			InteractionStep::Move(at) | InteractionStep::Drag(at) => {
				self.pointer_moved(at);
			}
			InteractionStep::Press(at) => {
				self.pointer_pressed(at);
			}
			InteractionStep::Release(at) => {
				self.pointer_released(at);
			}
			InteractionStep::Menu(at) => self.request_menu(at),
			InteractionStep::Cancel => {
				self.cancel();
			}
			InteractionStep::Key(key) => {
				self.update_key_state(key, true);
				if key == Key::Backspace {
					self.delete_text_backward();
				}
				self.update_key_state(key, false);
			}
			InteractionStep::Character(character) => self.input_character(character),
			InteractionStep::Focus(id) => self.focus_element(id),
			InteractionStep::Reveal(id) => self.reveal_element(id),
			InteractionStep::Scroll(id, by) => {
				self.core.runtime.scroll.scroll_by(id, Offset::new(by.x, by.y));
				self.input.pending = true;
			}
		}
	}

	/// Makes `id` its layer's focused element, if it can take the focus.
	fn focus_element(&mut self, id: Id) {
		if self.core.tree.is_focusable(id) {
			self.core.runtime.request_focus(id, self.core.tree.layer_of(id));
			self.input.pending = true;
		}
	}

	/// Scrolls the containers of `id` until it shows.
	fn reveal_element(&mut self, id: Id) {
		let layout = self.layout.scroll_layout();
		self.core.runtime.scroll.reveal(&self.core.tree, &layout, id);
		self.input.pending = true;
	}

	/// Last-evaluated geometry of element `id`; see [`Self::find`].
	pub fn geometry(&self, id: Id) -> Option<ElementGeometry> {
		self.core.runtime.geometry.get(&id).map(|published| published.geometry)
	}

	/// Builds the full AccessKit tree mapped by `window`; follow up with [`Self::accessibility_update`] and [`Self::accessibility_action`].
	pub fn accessibility_tree(&mut self, window: accesskit::Affine) -> accesskit::TreeUpdate {
		let sources = accessibility_sources(&self.core, self.layout.retained.as_ref(), window);
		self.focus.accessibility.full(&sources)
	}

	/// Returns incremental AccessKit changes since the last update (or full tree first time); call only while an adapter is active (see [`Self::accessibility_tree`]).
	pub fn accessibility_update(&mut self, window: accesskit::Affine) -> Option<accesskit::TreeUpdate> {
		let sources = accessibility_sources(&self.core, self.layout.retained.as_ref(), window);
		self.focus.accessibility.update(&sources)
	}

	/// Applies a screen-reader action against the last layout for delivery on the next evaluation.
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
			Action::Click if container.is_some_and(|container| container.takes_hits() || container.focusable()) => {
				self.input.clicks.push(id);
			}
			Action::Focus => return self.focus_element(id),
			Action::ScrollIntoView => return self.reveal_element(id),
			Action::ScrollUp | Action::ScrollDown | Action::ScrollLeft | Action::ScrollRight => {
				let Some(container) = container.filter(|container| container.scroll().is_some()) else {
					return;
				};
				let axis = usize::from(matches!(request.action, Action::ScrollUp | Action::ScrollDown));
				if !container.scroll().is_some_and(|scroll| scroll.axes[axis]) {
					return;
				}
				let distance = if matches!(request.data, Some(ActionData::ScrollUnit(ScrollUnit::Item))) {
					ITEM
				} else {
					let inner = container.inner_size(runtime.geometry[&id].extent.size);
					if axis == 0 { inner.x() } else { inner.y() }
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
					(request.data, container.and_then(|container| container.scroll()))
				{
					runtime.scroll.scroll_to(id, Offset::new(point.x as f32, point.y as f32));
				}
			}
			_ => return,
		}
		self.input.pending = true;
	}

	/// Returns the captured drag gesture, if a source is held.
	pub fn drag(&self) -> Option<DragCapture> {
		self.core.runtime.drag.capture()
	}

	/// Returns the surface under the pointer after the last evaluation, skipping a held source.
	pub fn hovered(&self) -> Option<Id> {
		self.input.hovered
	}

	/// Returns the active [`Pointer`] shape ([`crate::ui::Properties::pointer`] or [`Pointer::Default`]) once per change for [`crate::rendering::SetWindowPointer`].
	pub fn take_pointer_change(&mut self) -> Option<Pointer> {
		std::mem::take(&mut self.input.pointer_changed).then_some(self.input.pointer)
	}

	/// Discards queued input, cancels any active scroll/drag (emitting [`Events::DragEnded`]), and returns the cancelled drag source; called on focus loss or [`Self::evaluate`] resize.
	pub fn cancel(&mut self) -> Option<Id> {
		self.input.is_clicking = false;
		self.input.clicks.clear();
		self.input.scrolls.clear();
		self.input.adjustments.clear();
		self.input.key_states = [false; Key::COUNT];
		self.input.key_presses.clear();
		self.focus.text_edits.clear();
		self.focus.accepts.clear();
		self.focus.accept_target = None;
		let runtime = &mut self.core.runtime;
		if runtime.drag.scrolling() {
			runtime.scroll.cancel();
		}
		let source = runtime.drag.cancel()?;
		runtime.push_event(bare_event(source, Events::DragEnded));
		self.input.pending = true;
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

impl RenderCache {
	// Rebuild visible draw data while preserving its layout order and owned render buffers.
	#[allow(clippy::too_many_lines)]
	fn build(&mut self, layout: &mut LayoutCache, tree: &RetainedTree, text_scale: f32) {
		let (layout_revision, size, transformed_from) = {
			let retained = layout
				.retained
				.as_ref()
				.expect("UI render has no layout to draw. The most likely cause is calling render before the first evaluate.");
			(retained.revision, retained.size, retained.transformed_from)
		};
		// Input callbacks can change appearance after layout. The cache key includes those changes.
		layout.prepare_appearance(None, tree, layout_revision, size, None);
		let layout_elements = layout
			.retained
			.as_ref()
			.expect("UI render has no layout to draw. The most likely cause is calling render before the first evaluate.")
			.elements
			.as_slice();
		let mut visibility_unchanged = self.retained.as_ref().is_some_and(|retained| {
			retained.tree.clip == tree.revisions.clip && retained.layout_revision == layout_revision && retained.size == size
		});
		// Patch only dirty subtrees when solely visual transforms changed.
		let incremental = self.retained.as_ref().is_some_and(|render| {
			transformed_from == Some(render.layout_revision)
				&& render.tree.clip == tree.revisions.clip
				&& render.tree.appearance == tree.revisions.appearance
				&& render.size == size
				&& layout.transforms.len() == tree.elements.len()
				// Once most of the tree moved, patching costs more than the plain rebuild.
				&& layout.dirty.len() * 4 < tree.elements.len()
		});
		// Damage is relative to the previous render only while the viewport is the same size.
		let damage_base = self
			.retained
			.as_ref()
			.filter(|retained| retained.size == size)
			.map(|retained| retained.render.revision);
		let render_revision = RenderRevision(self.next_revision);
		self.next_revision += 1;
		// Reuse buffers in place if no consumer still holds the previous Arc.
		let placement_unchanged = self
			.retained
			.as_ref()
			.is_some_and(|retained| retained.tree.placement == tree.revisions.placement);
		let (mut shared, mut visible) = match self.retained.take() {
			Some(retained) => (retained.render.contents, retained.visible),
			None => (std::sync::Arc::new(RenderContents::empty(render_revision)), Vec::new()),
		};
		let reclaimed = std::sync::Arc::get_mut(&mut shared).is_some();
		// A consumer still holds the previous render, so its curves are read there and not from the slots they're in.
		let mut held = None;
		if !reclaimed {
			let mut fresh = RenderContents::empty(shared.surface_revision);
			// An unchanged placement keeps the surface list, so it is copied over; a changed one is refilled below.
			if placement_unchanged {
				fresh.surface_ids.clone_from(&shared.surface_ids);
			}
			held = Some(std::mem::replace(&mut shared, std::sync::Arc::new(fresh)));
		}
		let contents = std::sync::Arc::get_mut(&mut shared).expect("The render contents were just reclaimed or made.");
		// Track live surface IDs independent of culling so sinks retain hidden canvases.
		if !placement_unchanged {
			// Refilled in place, so a changed screen keeps the list's storage.
			let ids = &mut contents.surface_ids;
			ids.clear();
			ids.extend(tree.elements.iter().map(|element| element.serial));
			ids.sort_unstable();
			contents.surface_revision = render_revision;
		}
		// Only measure motion across identical placement and viewport size.
		let motion_allowed = placement_unchanged && damage_base.is_some();
		contents.motion_interval =
			std::mem::replace(&mut self.motion_interval, crate::simulation::time::MediaTime::ZERO).as_seconds_f32();
		self.settle_motion = false;
		let frame_bounds = Geometry::new(Location3::new(0, 0, 0), size);
		let RenderContents {
			elements,
			curve_elements,
			path_elements,
			image_elements,
			text_elements,
			damage,
			clip_masks,
			motions,
			painted,
			opaque,
			blurred,
			..
		} = contents;
		let mut lists = RenderLists {
			elements,
			curves: curve_elements,
			paths: path_elements,
			images: image_elements,
			texts: text_elements,
		};
		damage.clear();
		motions.clear();
		*painted = None;
		// Revisit previously moving elements so they settle sharp and repair their blur area.
		let previously_moving = std::mem::replace(&mut self.moving, std::mem::take(&mut self.moving_scratch));
		// Consume earliest boxes since last render and advance generation for the next.
		let moved_generation = layout.moved_generation;
		layout.moved_generation += 1;
		damage.extend(previously_moving.iter().filter_map(|&(_, swept)| swept));
		let spares = &mut self.spares;
		// Entries can only be kept where they are when the previous lists were reclaimed.
		let incremental = incremental && reclaimed;
		// Overwrite live prefix in place (recycling entry buffers) and drain tails after the walk.
		let mut counts = RenderCounts::default();
		let previous_footprints = std::mem::take(&mut self.rendered_footprints);
		let mut next_footprints = std::mem::take(&mut self.footprint_scratch);
		next_footprints.clear();
		next_footprints.resize(tree.elements.len(), None);
		let stamp = layout_revision;
		if incremental {
			self.dirty_stamps.resize(tree.elements.len(), 0);
			// Depth is fixed by placement; if clip visibility flipped, fall back to a full rebuild.
			let mut flipped = false;
			for &(index, _) in &previously_moving {
				self.dirty_stamps[index] = stamp;
			}
			for &index in &layout.dirty {
				self.dirty_stamps[index] = stamp;
				let offset = layout.placement_indices[index];
				let element = layout_elements[offset];
				let now_visible = layout.visual_state[index].paint_clip().apply(element.display_geometry()).is_some();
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
		if !incremental {
			clip_masks.clear();
		}
		if !visibility_unchanged {
			// Unstable sort on `(depth, offset)` preserves layout order on ties without allocating scratch.
			self.depth_order.clear();
			self.depth_order
				.extend(layout_elements.iter().enumerate().filter_map(|(offset, element)| {
					let visible = tree
						.index_of(element)
						.is_some_and(|index| layout.visual_state[index].paint_clip().apply(element.display_geometry()).is_some());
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
				if paints && let Some(footprint) = previous_footprint.filter(|footprint| footprint.opacity > 0.0) {
					join(painted, footprint.rect.and_then(|rect| rect.intersect(frame_bounds)));
				}
				counts.advance(&retained_element.primitive);
				continue;
			}
			let state = layout.visual_state[index];
			let clip = state.paint_clip().as_rect();
			let clip_mask = state.paint_mask(&layout.visual_masks);
			let rotation = layout
				.transforms
				.get(index)
				.filter(|transform| !transform.rotation.is_identity())
				.map(|transform| transform.display_rotation());
			let opacity = effective_opacity(index, tree, &mut layout.visual_state);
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
			// New points move a curve inside a box that can stay where it is.
			let bend = match &retained_element.primitive {
				Primitives::Curve(curve) if motion_allowed && !local_unchanged => {
					held.as_ref()
						.map_or(&*lists.curves, |held| &held.curve_elements)
						.get(counts.curves)
						.filter(|entry| entry.placement.id == retained_element.serial)
						.map_or(0.0, |entry| bend(&entry.segments, curve.path().segments()))
						* state.scale[0].max(state.scale[1])
				}
				_ => 0.0,
			};
			// Otherwise only elements a visual edit visited can have moved, and only while motion is measured.
			let before = match motion_allowed {
				true => layout
					.moved_boxes
					.get(index)
					.filter(|moved| moved.generation == moved_generation)
					.copied()
					.or_else(|| {
						(bend > 0.0).then(|| clipping::MovedBox {
							generation: moved_generation,
							geometry: element.display_geometry(),
							rotation: rotation.unwrap_or(Rotation::IDENTITY),
						})
					}),
				false => None,
			};
			let moved = previous_footprint
				.zip(before)
				.and_then(|(previous, before)| element_motion(previous, before, &footprint, element.display_geometry(), bend));
			let motion = match moved {
				Some((motion, swept)) => {
					// Motion blur spans both endpoints, so `swept` covers both damage and painted area.
					damage.extend(swept);
					if paints && (footprint.opacity > 0.0 || previous_footprint.is_some_and(|previous| previous.opacity > 0.0)) {
						join(painted, swept.and_then(|rect| rect.intersect(frame_bounds)));
					}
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
			if paints && footprint.opacity > 0.0 {
				join(painted, footprint.rect.and_then(|rect| rect.intersect(frame_bounds)));
			}
			next_footprints[index] = Some(footprint);
			let clip_mask_index = clip_mask.and_then(|mask| {
				if incremental
					&& let Some(slot) = lists.existing_clip_mask(&retained_element.primitive, &counts)
					&& let Some(entry) = clip_masks.get_mut(slot.get() as usize - 1)
				{
					*entry = mask;
					Some(slot)
				} else {
					clip_masks.push(mask);
					NonZeroU32::new(clip_masks.len() as u32)
				}
			});
			let placement = RenderPlacement {
				id: retained_element.serial,
				position: element.display_geometry().position,
				size: element.display_size,
				clip,
				clip_mask: clip_mask_index,
				rotation,
				opacity,
				scale: state.scale,
				motion,
			};
			lists.emit(
				&retained_element.primitive,
				style,
				placement,
				local_unchanged,
				(bend > 0.0).then_some(held.as_deref()),
				text_scale,
				&mut counts,
				spares,
			);
		}

		// Entries past the live prefix leave their buffers to the entries of later renders.
		lists.truncate_and_recycle(&counts, spares);
		// Coverage is read from the finished container list, so entries the walk kept in place count as well.
		coverage::cover(lists.elements, clip_masks, size, opaque, blurred);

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

		self.retained = Some(RetainedRender {
			tree: tree.revisions,
			layout_revision,
			size,
			visible,
			render: Render { contents: shared },
		});
	}
}

/// Live entry counts written into each [`RenderContents`] primitive list during one render build.
#[derive(Default)]
struct RenderCounts {
	elements: usize,
	curves: usize,
	paths: usize,
	images: usize,
	texts: usize,
}

impl RenderCounts {
	#[inline]
	fn advance(&mut self, primitive: &Primitives) {
		match primitive {
			Primitives::Container(_) => self.elements += 1,
			Primitives::Curve(_) => self.curves += 1,
			Primitives::Path(_) => self.paths += 1,
			Primitives::Image(_) => self.images += 1,
			Primitives::Text(_) => self.texts += 1,
		}
	}
}

/// Mutable borrows of the five primitive lists in [`RenderContents`], kept apart from `damage` and `motions`.
struct RenderLists<'a> {
	elements: &'a mut Vec<RenderElement>,
	curves: &'a mut Vec<RenderCurveElement>,
	paths: &'a mut Vec<RenderPathElement>,
	images: &'a mut Vec<RenderImageElement>,
	texts: &'a mut Vec<RenderTextElement>,
}

impl RenderLists<'_> {
	/// Returns the previous `clip_mask` slot held at `counts` for `primitive` (reused on incremental rebuilds).
	fn existing_clip_mask(&self, primitive: &Primitives, counts: &RenderCounts) -> Option<NonZeroU32> {
		match primitive {
			Primitives::Container(_) => self.elements.get(counts.elements).and_then(|e| e.placement.clip_mask),
			Primitives::Curve(_) => self.curves.get(counts.curves).and_then(|e| e.placement.clip_mask),
			Primitives::Path(_) => self.paths.get(counts.paths).and_then(|e| e.placement.clip_mask),
			Primitives::Image(_) => self.images.get(counts.images).and_then(|e| e.placement.clip_mask),
			Primitives::Text(_) => self.texts.get(counts.texts).and_then(|e| e.placement.clip_mask),
		}
	}

	/// Writes the next slot for `primitive`, patching only placement when `local_unchanged` holds. `bent` is set for a
	/// curve whose points moved, to the previous render when these lists don't hold it anymore.
	#[inline]
	#[allow(clippy::too_many_arguments)]
	fn emit(
		&mut self,
		primitive: &Primitives,
		style: &ConcreteStyle,
		placement: RenderPlacement,
		local_unchanged: bool,
		bent: Option<Option<&RenderContents>>,
		text_scale: f32,
		counts: &mut RenderCounts,
		spares: &mut Spares,
	) {
		match primitive {
			Primitives::Container(container) => {
				write_entry(self.elements, &mut counts.elements, local_unchanged, placement, |previous| {
					RenderElement {
						placement,
						style: recycle_layers(previous.map(|entry| &mut entry.style.layers), style, spares),
						corner_radii: container.corner_radii,
						corner_exponent: container.corner_exponent,
						shape: container.shape(),
					}
				})
			}
			Primitives::Curve(curve) => {
				let slot = counts.curves;
				write_entry(self.curves, &mut counts.curves, local_unchanged, placement, |previous| {
					let (previous_layers, mut segments, mut before) = match previous {
						Some(entry) => (
							Some(&mut entry.style.layers),
							std::mem::take(&mut entry.segments),
							std::mem::take(&mut entry.before),
						),
						None => (None, spares.segments(), Vec::new()),
					};
					match bent {
						Some(Some(held)) => before.clone_from(&held.curve_elements[slot].segments),
						Some(None) => std::mem::swap(&mut segments, &mut before),
						None => {}
					}
					segments.clear();
					segments.extend_from_slice(curve.path().segments());
					RenderCurveElement {
						placement,
						style: recycle_layers(previous_layers, style, spares),
						segments,
						before,
					}
				})
			}
			Primitives::Path(path) => {
				write_entry(self.paths, &mut counts.paths, local_unchanged, placement, |previous| {
					// Share path outline across draws; only copy when id/version changed.
					let segments = previous
						.as_deref()
						.filter(|entry| entry.path_id == path.id() && entry.version == path.version())
						.map(|entry| std::sync::Arc::clone(&entry.segments))
						.unwrap_or_else(|| std::sync::Arc::from(path.path().segments()));
					RenderPathElement {
						placement,
						path_id: path.id(),
						version: path.version(),
						fill_rule: path.fill_rule,
						view_box: path.view_box,
						style: recycle_layers(previous.map(|entry| &mut entry.style.layers), style, spares),
						segments,
					}
				})
			}
			Primitives::Image(image) => {
				write_entry(self.images, &mut counts.images, local_unchanged, placement, |_| {
					RenderImageElement {
						placement,
						image_id: image.id(),
						version: image.version(),
						source_width: image.width_pixels(),
						source_height: image.height_pixels(),
						source: image.source().clone(),
					}
				})
			}
			Primitives::Text(text) => {
				write_entry(self.texts, &mut counts.texts, local_unchanged, placement, |previous| {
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
						vertical: text.vertical(),
						content,
					}
				})
			}
		}
	}

	/// Recycles heap buffers from entries past `counts` and truncates all five lists.
	fn truncate_and_recycle(&mut self, counts: &RenderCounts, spares: &mut Spares) {
		for entry in self.elements.drain(counts.elements..) {
			spares.keep_layers(entry.style.layers);
		}
		for entry in self.curves.drain(counts.curves..) {
			spares.keep_layers(entry.style.layers);
			spares.keep_segments(entry.segments);
			spares.keep_segments(entry.before);
		}
		for entry in self.paths.drain(counts.paths..) {
			spares.keep_layers(entry.style.layers);
		}
		for entry in self.texts.drain(counts.texts..) {
			spares.keep_string(entry.content);
		}
		self.images.truncate(counts.images);
	}
}

/// Clones `style`'s layers into `previous`'s buffer (or a spare heap buffer) so steady-state renders allocate nothing.
#[inline]
fn recycle_layers(
	previous: Option<&mut SmallVec<[crate::ui::style::ConcreteLayer; 1]>>,
	style: &ConcreteStyle,
	spares: &mut Spares,
) -> ConcreteStyle {
	let mut layers = previous.map(std::mem::take).unwrap_or_default();
	spares.fit_layers(&mut layers, style.layers.len());
	layers.clone_from(&style.layers);
	ConcreteStyle { layers }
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

/// Writes slot `*count` of a render list, patching only placement when `unchanged` and matching `id`, else recycling the old entry's buffers via `build`.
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

/// Climbs the tree from `source` to find the next focusable entry in `direction` (sequence order or nearest sibling).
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

/// Returns `(forward, wraps)` if `parent` is a single-axis sequence along `direction`, else `None`.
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
	(along == axis).then_some((positive == flow_positive, container.focus_wraps()))
}

/// Probes `index`'s container flow to return `(axis, positive)` for single-axis sequences, else `None`.
fn sequence_axis(
	tree: &RetainedTree,
	placed: &utils::hash::HashMap<Id, runtime::Published>,
	index: usize,
) -> Option<(usize, bool)> {
	let Primitives::Container(container) = &tree.elements[index].primitive else {
		return None;
	};
	let size = placed.get(&tree.elements[index].id)?.extent.size;
	let inner = container.inner_size(size);
	let cursor = crate::ui::flow::probe(&container.flow, inner);
	match (cursor.x() != 0.0, cursor.y() != 0.0) {
		(true, false) => Some((0, cursor.x() > 0.0)),
		(false, true) => Some((1, cursor.y() > 0.0)),
		_ => None,
	}
}

/// BFS for the first placed focusable container in `layer` under `root`, narrowing to children in line with `origin` when any exist.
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

/// Last placed focus per layer for kept-focus nearest-neighbor handoff.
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

/// How far the farthest point of a curve moved from `before` to `now`, or 0 when their segments don't match one to one.
fn bend(before: &[CurveSegment], now: &[CurveSegment]) -> f32 {
	if before.len() != now.len() {
		return 0.0;
	}
	before
		.iter()
		.zip(now)
		.try_fold(0.0f32, |reach, (before, now)| Some(reach.max(before.farthest(now)?)))
		.filter(|reach| reach.is_finite())
		.unwrap_or(0.0)
}

/// Computes previous-frame motion and swept damage bounds when an element's box, rotation, clip, or mask changed, or
/// when the points of its curve moved by `bend`.
// Kept out of line so `build_render` stays small enough for the compiler to inline hot helpers.
#[inline(never)]
fn element_motion(
	previous: Footprint,
	before: clipping::MovedBox,
	footprint: &Footprint,
	display: Geometry,
	bend: f32,
) -> Option<(super::RenderMotion, Option<Geometry>)> {
	let before_rotation = Some(before.rotation).filter(|rotation| !rotation.is_identity());
	let moved = previous.id == footprint.id
		&& (bend > 0.0
			|| before.geometry != display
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
		bend,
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

/// Per-[`Engine`] unique identity of a [`Render`] so consumers skip work when unchanged.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct RenderRevision(u64);

/// Ref-counted render snapshot; the engine reuses buffers in place via `Arc::get_mut` once no consumer holds a clone.
#[derive(Clone)]
pub struct Render {
	// Arc lets the engine patch in place via `Arc::get_mut` as soon as the render pass drops its clone.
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
	/// Clip masks indexed by 1-based [`RenderPlacement::clip_mask`].
	clip_masks: Vec<ClipMask>,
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
			clip_masks: Vec::new(),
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

	/// Base revision and layout-unit damaged rects (clipped, excluding pixel margins), or `None` on full redraw.
	pub fn damage(&self) -> Option<(RenderRevision, &[Geometry])> {
		self.damage_base.map(|base| (base, self.damage.as_slice()))
	}

	/// Layout-unit union of all painted elements (bounds, strokes/shadows, motion, like [`Self::damage`]), or `None` if empty.
	pub fn painted(&self) -> Option<Geometry> {
		self.painted
	}

	/// Up to [`MAX_COVERAGE_RECTS`] conservative fully-opaque layout-unit rects so underlying scene passes can skip shading.
	pub fn opaque(&self) -> &[Geometry] {
		&self.opaque
	}

	/// Up to [`MAX_COVERAGE_RECTS`] backdrop-blurred layout-unit rects so underlying scene passes can shade coarsely.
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

	/// The clip mask for `placement`, or `None` when it has none.
	pub(crate) fn clip_mask(&self, placement: &RenderPlacement) -> Option<ClipMask> {
		placement
			.clip_mask
			.and_then(|index| self.clip_masks.get(index.get() as usize - 1).copied())
	}

	/// Previous-render motion for `placement` (blurred over [`Self::motion_interval`] into [`RenderPlacement`]), or `None`.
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
	/// Scroll delta for [`Events::Scrolled`] and [`Events::Adjusted`], or parent-space drag offset for [`Events::Dragged`].
	pub delta: Option<UiVector>,
	/// Drag source for [`Events::Dropped`], or drop target for [`Events::DragEnded`].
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
