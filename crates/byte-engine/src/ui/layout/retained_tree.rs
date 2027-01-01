// Element ids are already well-mixed hashes, so the fast hasher is enough for every id-keyed map.
use std::fmt::Write as _;

use smallvec::SmallVec;
use utils::hash::{HashMap, HashSet};

use super::{EngineMotion, Id, IdedElement, LayoutElement};
use crate::ui::{
	components::{
		container::{Container, ContainerProperties},
		curve::CurveSegment,
		path::FillRule,
		text::TextSettings,
	},
	primitive::Primitives,
	style::ConcreteLayer,
};

/// The path of the root context. Nothing is declared above it, so it can never be removed.
pub(super) const ROOT_PATH: u64 = 0;

/// Reports whether `path` is `ancestor` or was declared somewhere under it, following `declarations`.
fn is_declared_under(declarations: &HashMap<u64, u64>, mut path: u64, ancestor: u64) -> bool {
	loop {
		if path == ancestor {
			return true;
		}
		match declarations.get(&path) {
			Some(&declared_in) if path != ROOT_PATH => path = declared_in,
			_ => return false,
		}
	}
}

/// The fixed-size properties that, with style, content, transform, and opacity, fully describe a primitive.
#[derive(PartialEq)]
enum PropertyInputs {
	Container(ContainerProperties),
	Image {
		content: (u64, u64, u32, u32),
		width: super::Sizing,
		height: super::Sizing,
	},
	Text {
		settings: TextSettings,
		editable: bool,
	},
	Curve {
		width: super::Sizing,
		height: super::Sizing,
		hit_width: Option<f32>,
	},
	Path {
		content: (u64, u64, FillRule),
		width: super::Sizing,
		height: super::Sizing,
		view_box: Option<[f32; 2]>,
	},
}

impl PropertyInputs {
	/// True when placement inputs (sizes, depth, position, flow, hit participation) match.
	fn same_placement(&self, other: &Self) -> bool {
		match (self, other) {
			(Self::Container(a), Self::Container(b)) => {
				a.width == b.width
					&& a.height == b.height
					&& a.depth == b.depth
					&& a.position == b.position
					&& a.hit_testable == b.hit_testable
					&& a.flow == b.flow
					&& a.visual_center == b.visual_center
			}
			(Self::Text { editable: a, .. }, Self::Text { editable: b, .. }) => a == b,
			(
				Self::Curve {
					width: aw,
					height: ah,
					hit_width: a_hit,
				},
				Self::Curve {
					width: bw,
					height: bh,
					hit_width: b_hit,
				},
			) => aw == bw && ah == bh && a_hit.is_some() == b_hit.is_some(),
			(Self::Image { width: aw, height: ah, .. }, Self::Image { width: bw, height: bh, .. })
			| (Self::Path { width: aw, height: ah, .. }, Self::Path { width: bw, height: bh, .. }) => {
				aw == bw && ah == bh
			}
			_ => false,
		}
	}

	/// True when container display size (which resizes the visual box without moving placement) matches.
	fn same_display(&self, other: &Self) -> bool {
		match (self, other) {
			(Self::Container(a), Self::Container(b)) => {
				a.display_width == b.display_width && a.display_height == b.display_height
			}
			(Self::Container(_), _) | (_, Self::Container(_)) => false,
			_ => true,
		}
	}

	/// True when container clip/mask geometry fields match (style feather is checked separately).
	fn same_clip(&self, other: &Self) -> bool {
		match (self, other) {
			(Self::Container(a), Self::Container(b)) => {
				a.clip == b.clip
					&& matches!(a.depth, super::Depth::Absolute(_)) == matches!(b.depth, super::Depth::Absolute(_))
					&& a.corner_radii == b.corner_radii
					&& a.corner_exponent == b.corner_exponent
					&& a.shape == b.shape
			}
			(Self::Container(_), _) | (_, Self::Container(_)) => false,
			_ => true,
		}
	}
}

/// Captures the properties an edit is compared on.
fn property_inputs(primitive: &Primitives) -> PropertyInputs {
	match primitive {
		Primitives::Container(container) => PropertyInputs::Container(container.properties()),
		Primitives::Image(image) => PropertyInputs::Image {
			content: image.content_key(),
			width: image.width,
			height: image.height,
		},
		Primitives::Text(text) => PropertyInputs::Text {
			settings: *text.settings(),
			editable: text.editable,
		},
		Primitives::Curve(curve) => PropertyInputs::Curve {
			width: curve.path.width,
			height: curve.path.height,
			hit_width: curve.hit_width,
		},
		Primitives::Path(path) => PropertyInputs::Path {
			content: path.content_key(),
			width: path.path.width,
			height: path.path.height,
			view_box: path.view_box,
		},
	}
}

/// Captures accessibility-only container metadata (role, label/value hash, focusable, toggled, scroll axes) not tracked by revision classes.
fn semantic_inputs(primitive: &Primitives) -> Option<(Option<accesskit::Role>, u64, bool, Option<bool>, Option<[bool; 2]>)> {
	let Primitives::Container(container) = primitive else {
		return None;
	};
	let texts = {
		use std::hash::BuildHasher as _;
		std::hash::BuildHasherDefault::<std::collections::hash_map::DefaultHasher>::default()
			.hash_one((container.label(), container.value()))
	};
	Some((
		container.role(),
		texts,
		container.focusable(),
		container.toggled(),
		container.scroll().map(|scroll| scroll.axes),
	))
}

/// Returns the curve segments of a primitive, which are compared by content.
fn curve_segments(primitive: &Primitives) -> &[CurveSegment] {
	match primitive {
		Primitives::Curve(curve) => &curve.path.segments,
		_ => &[],
	}
}

/// Returns only the text inputs that affect intrinsic size.
fn text_measurement_inputs(primitive: &Primitives) -> Option<(&str, f32, Option<&'static str>)> {
	match primitive {
		Primitives::Text(text) => Some((text.content(), text.settings().font_size, text.settings().font)),
		_ => None,
	}
}

/// Records `index` once in `changes` (guarded by `changed`) as a root for the next visual pass.
fn mark_visual(changed: &mut Vec<bool>, changes: &mut Vec<usize>, index: usize) {
	if index >= changed.len() {
		changed.resize(index + 1, false);
	}
	if !std::mem::replace(&mut changed[index], true) {
		changes.push(index);
	}
}

/// Per-invalidation-class mutation counters so layout/render caches skip work when their inputs didn't change (structural edits bump all via [`Self::advance`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(super) struct TreeRevisions {
	/// The last mutation of any kind, structural or property.
	pub(super) any: u64,
	/// Advances when a mutation may change element positions, sizes, or hit participation.
	pub(super) placement: u64,
	/// Structural edits also invalidate clipping, including remounts that reuse IDs.
	pub(super) clip: u64,
	/// Clipping and inherited opacity can change independently of paint color.
	pub(super) appearance: u64,
}

impl TreeRevisions {
	/// Numbers a new mutation that may change every class, as a structural edit does.
	pub(super) fn advance(&mut self) {
		let any = self.any + 1;
		*self = Self {
			any,
			placement: any,
			clip: any,
			appearance: any,
		};
	}
}

/// Owns live UI elements, dense layout topology, declaration ancestry, and recycled buffers (written via [`super::engine::properties`]).
#[derive(Default)]
pub(super) struct RetainedTree {
	pub(super) elements: Vec<IdedElement>,
	pub(super) element_indices: HashMap<Id, usize>,
	/// Dense child lists parallel to `elements`; spare lists retain capacity after scope removal.
	pub(super) children: Vec<Vec<usize>>,
	// usize::MAX marks a root; vector indices cannot reach it. Parent lookup keeps the sentinel private.
	pub(super) parents: Vec<usize>,
	/// Declaration-parent map (outlives elements so reparented nodes still belong to their declaring scope and can re-declare).
	declarations: HashMap<u64, u64>,
	/// Elements created in the current frame, to detect a key declared twice under the same parent.
	declared: HashSet<Id>,
	/// Collection item scope ranks used by [`Self::set_ranks`] to keep ranked children in list order.
	ranks: HashMap<u64, u32>,
	/// Reused by [`Self::sort_ranked`]: each ranked child's slot among its siblings, and its rank and index.
	rank_slots: Vec<usize>,
	rank_order: Vec<(u32, usize)>,
	/// The compact render order of every id this tree has held. A remounted element keeps its order.
	serials: HashMap<Id, u32>,
	next_serial: u32,
	/// The last id given to an image's or a path's contents; see [`Self::add_element`].
	next_content_id: u64,
	/// Reused during scope cleanup; the caller consumes these IDs before the next removal.
	removed: HashSet<Id>,
	/// The heap buffers of removed elements, which new elements take instead of allocating.
	spares: Spares,
	/// Advances per invalidation class so consumers can retain derived state.
	pub(super) revisions: TreeRevisions,
	/// Roots with transform/display-size edits since last evaluation (replayed in visual pass without relayout).
	pub(super) visual_changes: Vec<usize>,
	/// Whether each tree index is listed in `visual_changes`, so membership needs no search.
	visual_changed: Vec<bool>,
	/// Maps each index before a scope removal compacted the elements to its index after, or `usize::MAX`.
	remap: Vec<usize>,
	/// Text nodes needing intrinsic remeasurement before placement can be reused (invalidated by structural edits).
	pub(super) text_changes: Vec<usize>,
	/// Reused to compare text edits without allocating for visual-only updates.
	text_before: String,
	/// Counts accessibility-only edits (role/label/value/toggled/scroll axes) not tracked by revision classes; see [`semantic_inputs`].
	pub(super) semantics: u64,
	/// Counts text content edits so the accessibility tree rebuilds when a label changes without a placement edit.
	pub(super) text_content: u64,
	/// Reused to compare style layers and curve segments across an edit.
	style_before: Vec<ConcreteLayer>,
	segments_before: Vec<CurveSegment>,
}

impl RetainedTree {
	pub(super) fn new() -> Self {
		// Reserve a small screen up front; larger screens grow these collections normally.
		const ELEMENT_CAPACITY: usize = 256;
		Self {
			elements: Vec::with_capacity(ELEMENT_CAPACITY),
			element_indices: HashMap::with_capacity_and_hasher(ELEMENT_CAPACITY, Default::default()),
			children: Vec::with_capacity(ELEMENT_CAPACITY),
			parents: Vec::with_capacity(ELEMENT_CAPACITY),
			declarations: HashMap::with_capacity_and_hasher(ELEMENT_CAPACITY, Default::default()),
			declared: HashSet::with_capacity_and_hasher(ELEMENT_CAPACITY, Default::default()),
			serials: HashMap::with_capacity_and_hasher(ELEMENT_CAPACITY, Default::default()),
			removed: HashSet::with_capacity_and_hasher(ELEMENT_CAPACITY, Default::default()),
			text_changes: Vec::with_capacity(ELEMENT_CAPACITY),
			..Self::default()
		}
	}

	pub(super) fn begin_frame(&mut self) {
		self.declared.clear();
	}

	/// Monotonic revision bumped on any structural or property mutation.
	pub(super) fn revision(&self) -> u64 {
		self.revisions.any
	}

	/// Records that the component scope `path` was declared in `declared_in`, so removing an ancestor ends it.
	pub(super) fn declare_scope(&mut self, path: u64, declared_in: u64) {
		self.declarations.insert(path, declared_in);
	}

	/// True if `path` was declared at or under `ancestor` (independent of visual reparenting).
	pub(super) fn path_is_under(&self, path: u64, ancestor: u64) -> bool {
		is_declared_under(&self.declarations, path, ancestor)
	}

	/// Inserts a new element via `create` (reusing [`Spares`]) and returns it for in-place setup; returns `None` if already present, duplicate in this frame, or parent missing.
	pub(super) fn add_element(
		&mut self,
		parent: Option<Id>,
		declared_in: u64,
		id: Id,
		create: impl FnOnce(u64, &mut Spares) -> Primitives,
	) -> Option<(&mut IdedElement, &mut Spares)> {
		let parent_index = match parent.map(|parent| self.element_indices.get(&parent).copied()) {
			Some(Some(index)) => Some(index),
			Some(None) => {
				// Writes from one task land in order, so this parent was removed before its child was declared.
				log::error!(
					"A UI element was declared under a parent that no longer exists. The most likely cause is declaring an element from a context whose element was removed."
				);
				return None;
			}
			None => None,
		};
		if !self.declared.insert(id) {
			log::error!(
				"A UI element key was declared twice under the same parent in one frame. The most likely cause is declaring siblings in a loop with one key; give each one a distinct key, such as `(\"row\", index)`."
			);
			debug_assert!(false, "UI element {id} was declared twice under the same parent in one frame");
			return None;
		}
		self.declarations.insert(id.get(), declared_in);
		let std::collections::hash_map::Entry::Vacant(entry) = self.element_indices.entry(id) else {
			return None;
		};
		entry.insert(self.elements.len());

		let next_serial = &mut self.next_serial;
		let serial = *self.serials.entry(id).or_insert_with(|| {
			*next_serial += 1;
			*next_serial
		});
		self.revisions.advance();
		self.next_content_id += 1;
		let primitive = create(self.next_content_id, &mut self.spares);
		self.elements
			.push(IdedElement::new(id, serial, self.revisions.any, primitive));

		let index = self.elements.len() - 1;
		self.parents.push(parent_index.unwrap_or(usize::MAX));
		if index == self.children.len() {
			self.children.push(Vec::new());
		}
		debug_assert!(self.children[index].is_empty());
		if let Some(parent_index) = parent_index {
			self.children[parent_index].push(index);
			// Collection items usually arrive in rank order; only sort when an insertion breaks order.
			if let Some(rank) = self.rank_of(index) {
				let out_of_order = self.children[parent_index]
					.iter()
					.rev()
					.skip(1)
					.find_map(|&sibling| self.rank_of(sibling))
					.is_some_and(|previous| previous > rank);
				if out_of_order {
					self.sort_ranked(parent_index);
				}
			}
		}
		Some((&mut self.elements[index], &mut self.spares))
	}

	/// Updates scope ranks and reorders `parent`'s ranked children to match.
	pub(super) fn set_ranks(&mut self, parent: Id, ranks: impl IntoIterator<Item = (u64, u32)>) {
		self.ranks.extend(ranks);
		if let Some(&parent_index) = self.element_indices.get(&parent) {
			self.sort_ranked(parent_index);
		}
	}

	/// The rank of the scope the element at `index` was declared in, if a collection ranks it.
	fn rank_of(&self, index: usize) -> Option<u32> {
		let declared_in = self.declarations.get(&self.elements[index].id.get())?;
		self.ranks.get(declared_in).copied()
	}

	/// The scope of the item at place `rank` in the collection declared at `collection`. Walks every ranked item, which
	/// only tools and tests ask for.
	pub(super) fn item_at(&self, collection: u64, rank: usize) -> Option<u64> {
		self.ranks
			.iter()
			.find(|&(path, &place)| place as usize == rank && self.declarations.get(path) == Some(&collection))
			.map(|(&path, _)| path)
	}

	/// Whether an element or a component is declared at `path`.
	pub(super) fn declares(&self, path: u64) -> bool {
		self.declarations.contains_key(&path)
	}

	/// Sorts `parent_index`'s ranked children in place across their existing slots while preserving unranked siblings.
	fn sort_ranked(&mut self, parent_index: usize) {
		let (mut slots, mut order) = (std::mem::take(&mut self.rank_slots), std::mem::take(&mut self.rank_order));
		slots.clear();
		order.clear();
		for (slot, &child) in self.children[parent_index].iter().enumerate() {
			if let Some(rank) = self.rank_of(child) {
				slots.push(slot);
				order.push((rank, child));
			}
		}
		if !order.is_sorted_by_key(|&(rank, _)| rank) {
			order.sort_by_key(|&(rank, _)| rank);
			for (&slot, &(_, child)) in slots.iter().zip(&order) {
				self.children[parent_index][slot] = child;
			}
			self.revisions.advance();
		}
		(self.rank_slots, self.rank_order) = (slots, order);
	}

	/// Moves `child` to the end of `parent`'s children (preserving declaration path; logs and ignores missing/cyclic moves).
	pub(super) fn reparent(&mut self, child: Id, parent: Id) {
		let (Some(&child_index), Some(&parent_index)) = (self.element_indices.get(&child), self.element_indices.get(&parent))
		else {
			log::error!(
				"A UI element could not be reparented because it or its new parent does not exist. The most likely cause is an element that was removed before the reparent was applied."
			);
			return;
		};
		if self.lineage(parent_index).any(|ancestor| ancestor == child_index) {
			log::error!(
				"A UI element could not be moved under itself or one of its descendants. The most likely cause is adopting an ancestor of the adopting element."
			);
			return;
		}
		if self.parent(child_index) == Some(parent_index) {
			return;
		}
		if let Some(previous) = self.parent(child_index) {
			self.children[previous].retain(|&sibling| sibling != child_index);
		}
		self.parents[child_index] = parent_index;
		self.children[parent_index].push(child_index);
		self.revisions.advance();
	}

	/// Returns an element's parent index, or `None` for a root.
	pub(super) fn parent(&self, index: usize) -> Option<usize> {
		let parent = self.parents[index];
		(parent != usize::MAX).then_some(parent)
	}

	/// Walks from the element at `index` up through its visual ancestors, starting with the element itself.
	pub(super) fn lineage(&self, index: usize) -> impl Iterator<Item = usize> + '_ {
		std::iter::successors(Some(index), |&index| self.parent(index))
	}

	/// Yields `id` followed by its visual ancestors (used for event bubbling and hover diffing; unknown id yields only itself).
	pub(super) fn ancestors(&self, id: Id) -> impl Iterator<Item = Id> + '_ {
		let parent = self.element_indices.get(&id).and_then(|&index| self.parent(index));
		std::iter::once(id).chain(
			parent
				.into_iter()
				.flat_map(|parent| self.lineage(parent))
				.map(|index| self.elements[index].id),
		)
	}

	/// Yields `id` followed by its visual ancestors up to the layer [`Self::layer_of`] names, so scrolling inside a layer
	/// never moves what the layer covers.
	pub(super) fn ancestors_in_layer(&self, id: Id) -> impl Iterator<Item = Id> + '_ {
		let layer = self.layer_of(id);
		let mut inside = true;
		self.ancestors(id)
			.take_while(move |&ancestor| std::mem::replace(&mut inside, Some(ancestor) != layer))
	}

	/// Returns the nearest absolute-depth ancestor container starting `id`'s focus layer, or `None` for the base layer.
	pub(super) fn layer_of(&self, id: Id) -> Option<Id> {
		let index = *self.element_indices.get(&id)?;
		self.lineage(index)
			.find(|&index| {
				matches!(
					&self.elements[index].primitive,
					Primitives::Container(container) if matches!(container.depth, super::Depth::Absolute(_))
				)
			})
			.map(|index| self.elements[index].id)
	}

	/// Returns `id`'s live container (used for non-layout flags like `focusable` and `draggable`).
	pub(super) fn container(&self, id: Id) -> Option<&Container> {
		match &self.element(id)?.primitive {
			Primitives::Container(container) => Some(container),
			_ => None,
		}
	}

	/// Reports whether `id` is a container a directional move or kept focus can give focus to now.
	pub(super) fn is_focusable(&self, id: Id) -> bool {
		self.container(id).is_some_and(|container| container.focusable())
	}

	/// Returns the nearest hit-testable visual ancestor of `id` (e.g. a field's well that preserves focus on click).
	pub(super) fn holder_of(&self, id: Id) -> Option<Id> {
		let parent = self.parent(*self.element_indices.get(&id)?)?;
		self.lineage(parent)
			.find(|&index| self.elements[index].primitive.hit_testable())
			.map(|index| self.elements[index].id)
	}

	/// True if `index`'s transform or display size changed since last evaluation.
	pub(super) fn visual_changed(&self, index: usize) -> bool {
		self.visual_changed.get(index).copied().unwrap_or(false)
	}

	/// Forgets the visual changes the last evaluation consumed, keeping the storage.
	pub(super) fn clear_visual_changes(&mut self) {
		for &index in &self.visual_changes {
			self.visual_changed[index] = false;
		}
		self.visual_changes.clear();
	}

	/// Runs `update` in place on `id` and bumps only the revision classes whose inputs actually changed.
	pub(super) fn update_element(
		&mut self,
		id: Id,
		update: impl FnOnce(&mut IdedElement, &mut Spares) -> bool,
	) -> Option<bool> {
		let index = *self.element_indices.get(&id)?;
		let element = &mut self.elements[index];
		// Snapshot every input a revision class depends on, so the classes the edit left alone keep their numbers.
		let properties = property_inputs(&element.primitive);
		let text_before = text_measurement_inputs(&element.primitive).map(|(content, size, font)| {
			self.text_before.clear();
			self.text_before.push_str(content);
			(size, font)
		});
		let transform = element.transform;
		let feather = matches!(element.primitive, Primitives::Container(_))
			.then(|| crate::ui::style::first_layer_feather(element.style.layers()));
		let opacity = element.opacity;
		let semantics = semantic_inputs(&element.primitive);
		self.style_before.clear();
		self.style_before.extend_from_slice(element.style.layers());
		self.segments_before.clear();
		self.segments_before.extend_from_slice(curve_segments(&element.primitive));
		let before = self.revisions;
		let old_element_revision = element.revision;
		// Invalidate before application code runs, including when a callback unwinds.
		self.revisions.advance();
		element.revision = self.revisions.any;
		let updated = update(element, &mut self.spares);
		if semantics != semantic_inputs(&element.primitive) {
			self.semantics += 1;
		}
		let properties_after = property_inputs(&element.primitive);
		// No-op edits restore prior revisions so retained renders stay valid.
		if properties == properties_after
			&& transform == element.transform
			&& opacity == element.opacity
			&& text_measurement_inputs(&element.primitive)
				.is_none_or(|(content, size, font)| text_before == Some((size, font)) && content == self.text_before)
			&& self.style_before.as_slice() == element.style.layers()
			&& self.segments_before.as_slice() == curve_segments(&element.primitive)
		{
			self.revisions = before;
			element.revision = old_element_revision;
			return Some(updated);
		}
		// A transform and a display size only change the visual box, so each replays the visual pass alone.
		if transform != element.transform || !properties.same_display(&properties_after) {
			mark_visual(&mut self.visual_changed, &mut self.visual_changes, index);
		}
		if text_measurement_inputs(&element.primitive).is_some_and(|(content, _, _)| content != self.text_before) {
			self.text_content += 1;
		}
		if properties.same_placement(&properties_after) {
			self.revisions.placement = before.placement;
			if text_measurement_inputs(&element.primitive)
				.is_some_and(|(content, size, font)| text_before != Some((size, font)) || content != self.text_before)
			{
				self.text_changes.push(index);
			}
		}
		let feather_after = matches!(element.primitive, Primitives::Container(_))
			.then(|| crate::ui::style::first_layer_feather(element.style.layers()));
		if properties.same_clip(&properties_after)
			&& feather == feather_after
			&& !matches!(&element.primitive, Primitives::Curve(curve) if curve.hit_width().is_some())
		{
			self.revisions.clip = before.clip;
			if opacity == element.opacity {
				self.revisions.appearance = before.appearance;
			}
		}
		Some(updated)
	}

	/// Mutates `id`'s engine-driven [`EngineMotion`] for visual-pass-only replay; returns `true` if changed.
	pub(super) fn set_motion(&mut self, id: Id, edit: impl FnOnce(&mut EngineMotion)) -> bool {
		let Some(&index) = self.element_indices.get(&id) else {
			return false;
		};
		let element = &mut self.elements[index];
		let motion = element.motion;
		edit(&mut element.motion);
		if element.motion == motion {
			return false;
		}
		// Only the element's own revision and the any revision move: placement, clips, and appearance stay as they are.
		let before = self.revisions;
		self.revisions.advance();
		element.revision = self.revisions.any;
		self.revisions = TreeRevisions {
			any: self.revisions.any,
			..before
		};
		mark_visual(&mut self.visual_changed, &mut self.visual_changes, index);
		true
	}

	/// Marks all text nodes dirty for remeasurement and redraw (e.g. on text scale change).
	pub(super) fn invalidate_texts(&mut self) {
		// Full advance forces relayout; bumping each text's revision invalidates its measurement and render caches.
		self.revisions.advance();
		for element in &mut self.elements {
			if matches!(element.primitive, Primitives::Text(_)) {
				// Measurements are kept by tree index, which a removal shifts, so no two elements may share a revision.
				self.revisions.advance();
				element.revision = self.revisions.any;
			}
		}
	}

	pub(super) fn element(&self, id: Id) -> Option<&IdedElement> {
		let index = *self.element_indices.get(&id)?;
		self.elements.get(index)
	}

	/// Removes the scope and lends its identities to runtime cleanup without reallocating the set.
	pub(super) fn remove_scope(&mut self, scope: u64) -> &HashSet<Id> {
		self.removed.clear();
		if scope == ROOT_PATH {
			return &self.removed;
		}

		let Self {
			elements,
			declarations,
			removed,
			declared,
			spares,
			remap,
			..
		} = self;
		remap.clear();
		let mut kept = 0;
		elements.retain_mut(|element| {
			// Scope ownership follows declaration paths, never the current visual parent.
			let should_remove = is_declared_under(declarations, element.id.get(), scope);
			if should_remove {
				removed.insert(element.id);
				// The same key may be declared again in this frame once its element is gone.
				declared.remove(&element.id);
				spares.recycle(element);
				remap.push(usize::MAX);
			} else {
				remap.push(kept);
				kept += 1;
			}
			!should_remove
		});

		// A removed collection item's scope, or anything under a removed scope, needs no rank anymore.
		let Self { ranks, declarations, .. } = self;
		ranks.retain(|&path, _| !is_declared_under(declarations, path, scope));
		if self.removed.is_empty() {
			return &self.removed;
		}
		self.revisions.advance();
		// The listed indices are stale now; structural edits replay placement, which recomputes every transform.
		self.clear_visual_changes();
		self.remap_links();
		&self.removed
	}

	/// Rewrites parent/child indices through [`Self::remap`] after compaction, preserving sibling order and promoting orphans to roots.
	fn remap_links(&mut self) {
		let Self {
			remap,
			element_indices,
			parents,
			children,
			elements,
			..
		} = self;
		let live = |index: usize| Some(remap[index]).filter(|&index| index != usize::MAX);
		element_indices.retain(|_, index| match live(*index) {
			Some(new) => {
				*index = new;
				true
			}
			None => false,
		});
		// Every new index is at most its old one, so walking old indices upward only overwrites entries already read.
		for old in 0..remap.len() {
			let Some(new) = live(old) else {
				// A removed element's list keeps its capacity for later mounts.
				children[old].clear();
				continue;
			};
			let parent = parents[old];
			parents[new] = if parent == usize::MAX { usize::MAX } else { remap[parent] };
			children[old].retain_mut(|child| match live(*child) {
				Some(new) => {
					*child = new;
					true
				}
				None => false,
			});
			// Slots between `new` and `old` hold emptied lists, so the swap moves one of those out of the way.
			children.swap(new, old);
		}
		parents.truncate(elements.len());
	}

	/// Returns the tree index of the element `id`, or `None` when the tree holds no such element.
	pub(super) fn index_of_id(&self, id: Id) -> Option<usize> {
		self.element_indices.get(&id).copied()
	}

	/// Resolves `element`'s tree index without hashing when its cached index still matches `element.id`.
	pub(super) fn index_of(&self, element: &LayoutElement) -> Option<usize> {
		match self.elements.get(element.index) {
			Some(candidate) if candidate.id == element.id => Some(element.index),
			_ => self.element_indices.get(&element.id).copied(),
		}
	}
}
/// Pool of heap buffers recycled from removed elements so remounts avoid reallocating.
#[derive(Default)]
pub(crate) struct Spares {
	/// Emptied text contents.
	strings: Vec<String>,
	/// Emptied style layer lists that outgrew their inline storage.
	layers: Vec<SmallVec<[ConcreteLayer; 1]>>,
	/// Emptied curve and path segment lists.
	segments: Vec<Vec<CurveSegment>>,
}

impl Spares {
	/// Returns an empty string, reusing spare storage when there is some.
	pub(crate) fn string(&mut self) -> String {
		self.strings.pop().unwrap_or_default()
	}

	/// Formats `content` into a string that reuses spare storage when there is some.
	pub(crate) fn format(&mut self, content: impl std::fmt::Display) -> String {
		let mut string = self.string();
		// Writing to a string fails only when `content`'s own formatting fails, which leaves what it wrote.
		let _ = write!(string, "{content}");
		string
	}

	/// Returns an empty segment list, reusing spare storage when there is some.
	pub(crate) fn segments(&mut self) -> Vec<CurveSegment> {
		self.segments.pop().unwrap_or_default()
	}

	/// Swaps a pooled heap buffer into `layers` when `count` exceeds inline capacity to avoid allocation.
	pub(crate) fn fit_layers(&mut self, layers: &mut SmallVec<[ConcreteLayer; 1]>, count: usize) {
		if count > layers.inline_size()
			&& !layers.spilled()
			&& let Some(mut spare) = self.layers.pop()
		{
			spare.extend(layers.drain(..));
			*layers = spare;
		}
	}

	pub(crate) fn keep_string(&mut self, mut string: String) {
		if string.capacity() > 0 {
			string.clear();
			self.strings.push(string);
		}
	}

	pub(crate) fn keep_segments(&mut self, mut segments: Vec<CurveSegment>) {
		if segments.capacity() > 0 {
			segments.clear();
			self.segments.push(segments);
		}
	}

	/// Keeps a layer list only when it outgrew its inline storage; an inline list owns no heap buffer.
	pub(crate) fn keep_layers(&mut self, mut layers: SmallVec<[ConcreteLayer; 1]>) {
		if layers.spilled() {
			layers.clear();
			self.layers.push(layers);
		}
	}

	/// Takes the heap buffers of an element the tree is removing.
	pub(crate) fn recycle(&mut self, element: &mut IdedElement) {
		self.keep_layers(std::mem::take(&mut element.style.layers));
		match &mut element.primitive {
			Primitives::Text(text) => self.keep_string(std::mem::take(&mut text.content)),
			Primitives::Curve(curve) => self.keep_segments(std::mem::take(&mut curve.path.segments)),
			Primitives::Path(path) => self.keep_segments(std::mem::take(&mut path.path.segments)),
			Primitives::Container(_) | Primitives::Image(_) => {}
		}
	}
}
