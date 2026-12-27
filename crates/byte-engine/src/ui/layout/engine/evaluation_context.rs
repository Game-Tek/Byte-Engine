//! Evaluation context and component-construction implementations.

use std::{fmt::Display, sync::mpsc::Sender, time::Duration};

use super::{
	properties::{Setup, assert_rgba_len, properties},
	reactive::{Polled, Reactive, Source},
	timer::WaitFuture,
	*,
};
use crate::core::execution::tasks::lent_state;
use crate::ui::{
	animation::{Animatable, Animation, Motion, Values},
	components::{image::ImageSource, path::Path},
	layout::slot_path,
};

/// Handle for a mounted async UI component to declare and edit its subtree.
/// Operations return futures that apply on first poll against the owning engine ([`Engine::mount`], [`ElementSlot`]).
pub struct EvaluationContext<C = ()> {
	/// The element this context edits, or for a component scope the element it was declared under.
	pub(super) id: Id,
	/// The element declarations from this context attach under.
	pub(super) parent: Option<Id>,
	/// The path slots declared from this context are keyed under; see [`slot_path`].
	pub(super) path: u64,
	/// The mounted scope that owns tasks spawned from this context.
	pub(super) owner: ScopeId,
	pub(super) ctx: PhantomData<fn() -> C>,
}

impl<C: 'static> EvaluationContext<C> {
	pub(super) fn new(id: Id, parent: Option<Id>, path: u64, owner: ScopeId) -> Self {
		Self {
			id,
			parent,
			path,
			owner,
			ctx: PhantomData,
		}
	}

	/// Makes the context of the root component, which declares top-level elements.
	pub(super) fn new_root() -> Self {
		// The root context edits no element; its id only names the root for focus and events.
		Self::new(Id::MIN, None, ROOT_PATH, ScopeId::ROOT)
	}

	/// Returns a future that applies `command` on its first poll, so what the component does next already sees it.
	fn change(command: UiCommand) -> impl Future<Output = ()> {
		direct(move |poll: &mut UiPoll<C>| poll.apply(command))
	}

	/// Moves this element to the end of `parent`'s children (no-op with log if invalid or cyclic).
	pub fn reparent(&mut self, parent: Id) -> impl Future<Output = ()> {
		let child = self.id;
		direct(move |poll: &mut UiPoll<C>| poll.tree.reparent(child, parent))
	}

	/// Moves `child` to the end of this element's children (no-op with log if invalid or cyclic).
	pub fn adopt(&mut self, child: Id) -> impl Future<Output = ()> {
		let parent = self.id;
		direct(move |poll: &mut UiPoll<C>| poll.tree.reparent(child, parent))
	}

	/// Removes this element, its descendants, and child components; re-declaring the same key later reuses its id.
	pub fn remove(&mut self) -> impl Future<Output = ()> {
		Self::change(UiCommand::Remove {
			path: self.path,
			owner: None,
		})
	}

	/// Edits this container in place; unchanged values are skipped via diffing.
	pub fn update_container(&mut self, setup: impl Setup<Container>) -> impl Future<Output = ()> {
		update::<C, Container>(self.id, setup)
	}

	/// Registers `animation` to step each frame until settled, invoking `frame` to update elements via [`AnimationFrame::update_container`]; dropping the handle stops it.
	pub fn animation<V: Animatable + 'static, M: Motion + 'static>(
		&self,
		animation: Animation<V, M>,
		frame: impl FnMut(&mut AnimationFrame<'_>, Values<V>) + 'static,
	) -> impl Future<Output = AnimationHandle<C, V, M>> {
		super::animations::register::<C, V, M>(animation, frame)
	}

	/// Edits this text element or text field. See [`Self::update_container`].
	pub fn update_text(&mut self, setup: impl Setup<Text>) -> impl Future<Output = ()> {
		update::<C, Text>(self.id, setup)
	}

	/// Edits a retained curve in place; segment-only edits keep layout placement and [`Properties::clear_segments`] reuses storage.
	pub fn update_curve(&mut self, setup: impl Setup<Curve>) -> impl Future<Output = ()> {
		update::<C, Curve>(self.id, setup)
	}

	/// Edits a retained path in place. Replacing its outline repacks it; a style edit repaints only.
	pub fn update_path(&mut self, setup: impl Setup<Path>) -> impl Future<Output = ()> {
		update::<C, Path>(self.id, setup)
	}

	/// Edits this image. See [`Self::update_container`].
	pub fn update_image(&mut self, setup: impl Setup<Image>) -> impl Future<Output = ()> {
		update::<C, Image>(self.id, setup)
	}

	/// Mounts one `component` per item in `items` keyed by item hash, preserving existing components and list order.
	/// Closures must be [`Clone`] (capture handles/values); use [`Self::each_by`] for custom keys.
	pub fn each<T>(
		&mut self,
		items: impl Fn(&C) -> &[T] + Clone + 'static,
		component: impl AsyncFn(&mut EvaluationContext<C>, T) + Clone + 'static,
	) -> impl Future<Output = ()>
	where
		T: std::hash::Hash + Clone + 'static,
	{
		self.keyed(items, hash_of::<T>, component)
	}

	/// Like [`Self::each`], but keys each item by `key(item)` so components persist across value updates under the same key.
	pub fn each_by<T, K>(
		&mut self,
		items: impl Fn(&C) -> &[T] + Clone + 'static,
		key: impl Fn(&T) -> K + Clone + 'static,
		component: impl AsyncFn(&mut EvaluationContext<C>, T) + Clone + 'static,
	) -> impl Future<Output = ()>
	where
		T: Clone + 'static,
		K: std::hash::Hash,
	{
		self.keyed(items, move |item: &T| hash_of(&key(item)), component)
	}

	/// Starts the task that keeps one component per key of `items`, keyed by `key`, under this element.
	fn keyed<T: Clone + 'static>(
		&mut self,
		items: impl Fn(&C) -> &[T] + Clone + 'static,
		key: impl Fn(&T) -> u64 + Clone + 'static,
		component: impl AsyncFn(&mut EvaluationContext<C>, T) + Clone + 'static,
	) -> impl Future<Output = ()> {
		self.element(ElementKey::hashed(COLLECTION_KEY))
			.component(async move |ctx| follow_collection(ctx, items, key, component).await)
	}

	fn read<T>(&self, read: fn(&Runtime, Id) -> T) -> Read<C, T> {
		Read {
			target: self.id,
			read,
			ctx: PhantomData,
		}
	}

	pub fn id(&self) -> Id {
		self.id
	}

	/// Mutably accesses the engine's application context (also reachable via [`crate::ui::Engine::ctx`] / [`crate::ui::Engine::ctx_mut`]) without holding a borrow across `.await`.
	pub fn with<F, T>(&self, read: F) -> With<C, F>
	where
		F: FnOnce(&mut C) -> T,
	{
		With {
			read: Some(read),
			ctx: PhantomData,
		}
	}

	/// Declares a keyed slot under this context; path + [`ElementKey`] yields a stable id across frames.
	pub fn element<'a>(&'a mut self, key: impl Into<ElementKey>) -> ElementSlot<'a, C> {
		ElementSlot {
			parent: self,
			key: key.into(),
		}
	}

	pub fn text(&mut self, content: impl Display, setup: impl Setup<Text>) -> impl Future<Output = EvaluationContext<C>> {
		self.element("text").text(content, setup)
	}

	pub fn text_field(&mut self, content: impl Display, setup: impl Setup<Text>) -> impl Future<Output = EvaluationContext<C>> {
		self.element("text_field").text_field(content, setup)
	}

	pub fn curve(&mut self, setup: impl Setup<Curve>) -> impl Future<Output = EvaluationContext<C>> {
		self.element("curve").curve(setup)
	}

	pub fn image(
		&mut self,
		width: u32,
		height: u32,
		source: impl Into<ImageSource>,
		setup: impl Setup<Image>,
	) -> impl Future<Output = EvaluationContext<C>> {
		self.element("image").image(width, height, source, setup)
	}

	pub fn path(&mut self, setup: impl Setup<Path>) -> impl Future<Output = EvaluationContext<C>> {
		self.element("path").path(setup)
	}

	/// Waits for the next frame and resolves with its timestamp for manual stepping (e.g. [`Animation::step`](crate::ui::Animation::step)).
	pub fn render(&mut self) -> RenderFuture<C> {
		RenderFuture {
			wait: None,
			complete: false,
			ctx: PhantomData,
		}
	}

	/// Reads last-layout [`ElementGeometry::logical`] (interaction) and [`ElementGeometry::display`] (visual) boxes, or `None` before layout.
	pub fn geometry(&self) -> Read<C, Option<ElementGeometry>> {
		self.read(|runtime, id| runtime.geometry.get(&id).map(|published| published.geometry))
	}

	/// Reads which [`Position::or`](crate::ui::Position::or) fallback index (0..=3) layout chose, or `None` before layout; await [`Self::extent_change`] first.
	pub fn position_choice(&self) -> Read<C, Option<u8>> {
		self.read(|runtime, id| runtime.geometry.get(&id).map(|published| published.position_choice))
	}

	/// Waits until resolved pre-transform [`LayoutExtent`] (size and overflow, e.g. for [`Sizing::Fit`](crate::ui::Sizing::Fit) or scrollbars) differs from `known`.
	pub fn extent_change(&self, known: LayoutExtent) -> ExtentChangeFuture<C> {
		ChangeFuture::new(
			self.id,
			known,
			|runtime, target| runtime.geometry.get(&target).map(|published| published.extent),
			Runtime::wait_for_extent,
		)
	}

	/// Reads the pointer state the engine last synchronized.
	pub fn pointer(&self) -> Read<C, PointerState> {
		self.read(|runtime, _| runtime.pointer)
	}

	/// Reads the engine's captured drag gesture, if a source is held.
	pub fn drag(&self) -> Read<C, Option<DragCapture>> {
		self.read(|runtime, _| runtime.drag.capture())
	}

	/// Focuses this element within its depth layer so key/text input reaches it while no higher layer is focused.
	pub fn request_focus(&mut self) -> impl Future<Output = ()> {
		let target = self.id;
		direct(move |poll: &mut UiPoll<C>| poll.runtime.request_focus(target, poll.tree.layer_of(target)))
	}

	/// Leaves this element's layer without a focused element, if this element was it. Await it.
	pub fn release_focus(&mut self) -> impl Future<Output = ()> {
		let target = self.id;
		direct(move |poll: &mut UiPoll<C>| poll.runtime.release_focus(target))
	}

	/// Resolves when this element's layer focus state differs from `known`.
	pub fn focus_change(&self, known: bool) -> FocusChangeFuture<C> {
		ChangeFuture::state(self.id, known, |runtime, target| Some(runtime.holds_focus(target)))
	}

	/// Resolves when this element's pressed state differs from `known` (distinct from [`Events::Actuated`](crate::ui::Events::Actuated) on release).
	pub fn press_change(&self, known: bool) -> PressChangeFuture<C> {
		ChangeFuture::state(self.id, known, |runtime, target| {
			Some(runtime.pressed.contains(&Some(target)))
		})
	}

	/// Resolves when this container's scroll target or drawn offset differs from `known`.
	pub fn scroll_change(&self, known: Values<Offset>) -> ScrollChangeFuture<C> {
		ChangeFuture::state(self.id, known, |runtime, target| Some(runtime.scroll.values(target)))
	}

	/// Resolves when the focused element's [`Self::geometry`] (or `None`) differs from `known`.
	pub fn focus_box_change(&self, known: Option<ElementGeometry>) -> FocusBoxChangeFuture<C> {
		ChangeFuture::state(self.id, known, |runtime, _| Some(runtime.focus_box()))
	}

	/// Springs this container's scroll to `offset` (clamped to its scrollable range). Called before the container is first
	/// laid out, it's where the content starts, such as a list that opens at its chosen row.
	pub fn scroll_to(&mut self, offset: Offset) -> impl Future<Output = ()> {
		let target = self.id;
		direct(move |poll: &mut UiPoll<C>| poll.runtime.scroll.scroll_to(target, offset))
	}

	/// Follows a push-notified source (e.g. [`Watch`](crate::ui::Watch)) via [`Reactive::next`]; use [`Self::proactive`] for context reads.
	pub fn reactive<S: Source<C>>(&self, source: S) -> Reactive<S, C> {
		Reactive::new(source)
	}

	/// Follows a small `PartialEq` value read from context after writes via [`Reactive::next`] without requesting frames; see [`Polled`].
	pub fn proactive<T, F>(&self, read: F) -> Reactive<Polled<F>, C>
	where
		T: PartialEq + 'static,
		F: FnMut(&C) -> T,
	{
		Reactive::new(Polled(read))
	}

	/// Returns a future that completes after `duration`. See [`WaitFuture`].
	pub fn wait(&mut self, duration: Duration) -> WaitFuture<C> {
		WaitFuture::new(duration)
	}

	pub fn seconds(&mut self, seconds: u64) -> WaitFuture<C> {
		WaitFuture::new(Duration::from_secs(seconds))
	}

	pub fn on(&mut self, event: Events) -> EventFuture<C> {
		InputFuture::new(self.id, event)
	}

	pub fn on_key(&mut self, key: Key) -> KeyFuture<C> {
		InputFuture::new(self.id, key)
	}

	pub fn on_text_edit(&mut self) -> TextEditFuture<C> {
		InputFuture::new(self.id, ())
	}
}

/// Keyed slot for declaring an element, component, or mount.
/// Element [`Setup`] runs only on creation via [`Properties`](crate::ui::layout::engine::Properties); existing elements keep their properties.
pub struct ElementSlot<'a, C: 'static = ()> {
	pub(crate) parent: &'a mut EvaluationContext<C>,
	pub(crate) key: ElementKey,
}

impl<C: 'static> ElementSlot<'_, C> {
	pub fn container(self, setup: impl Setup<Container>) -> impl Future<Output = EvaluationContext<C>> {
		declare(self, |_, _| Primitives::Container(Container::default()), setup)
	}

	/// Declares a text element, formatting `content` directly into pooled storage without intermediate allocation.
	pub fn text(self, content: impl Display, setup: impl Setup<Text>) -> impl Future<Output = EvaluationContext<C>> {
		declare(
			self,
			move |_, spares| Primitives::Text(Text::new(spares.format(content), false)),
			setup,
		)
	}

	/// Declares a hit-testable [`Text`] field that handles backward deletes while focused; edit via [`EvaluationContext::update_text`].
	pub fn text_field(self, content: impl Display, setup: impl Setup<Text>) -> impl Future<Output = EvaluationContext<C>> {
		declare(
			self,
			move |_, spares| Primitives::Text(Text::new(spares.format(content), true)),
			setup,
		)
	}

	/// Declares an empty stroked curve; add segments via [`Properties::line`](crate::ui::layout::engine::Properties::line) and sibling setters.
	pub fn curve(self, setup: impl Setup<Curve>) -> impl Future<Output = EvaluationContext<C>> {
		let create = |_, spares: &mut Spares| {
			let mut curve = Curve::new();
			curve.path.segments = spares.segments();
			Primitives::Curve(curve)
		};
		declare(self, create, setup)
	}

	/// Declares an image from copied RGBA bytes or a live GPU image (needs [`ghi::Uses::Image`]).
	/// Panics on await if RGBA byte length is not `width * height * 4`.
	pub fn image(
		self,
		width: u32,
		height: u32,
		source: impl Into<ImageSource>,
		setup: impl Setup<Image>,
	) -> impl Future<Output = EvaluationContext<C>> {
		let create = move |content_id, _: &mut Spares| {
			let source = source.into();
			assert_rgba_len(width, height, &source);
			Primitives::Image(Image::new(content_id, width, height, source))
		};
		declare(self, create, setup)
	}

	/// Declares an empty filled path; populate via [`Properties::outline`](crate::ui::layout::engine::Properties::outline) or segment setters.
	pub fn path(self, setup: impl Setup<Path>) -> impl Future<Output = EvaluationContext<C>> {
		let create = |content_id, spares: &mut Spares| {
			let mut path = Path::new(content_id);
			path.path.segments = spares.segments();
			Primitives::Path(path)
		};
		declare(self, create, setup)
	}

	/// Spawns `component` as an independent task under this slot until it finishes or its enclosing scope is removed.
	pub fn component(self, component: impl AsyncFnOnce(&mut EvaluationContext<C>) + 'static) -> impl Future<Output = ()> {
		let EvaluationContext {
			id,
			parent,
			path: declared_in,
			owner,
			..
		} = *self.parent;
		let path = slot_path(declared_in, self.key).get();
		// Owned by the enclosing mounted scope; ends when that scope or its declaring element is removed.
		direct(move |poll: &mut UiPoll<C>| {
			poll.tree.declare_scope(path, declared_in);
			let mut ctx = EvaluationContext::new(id, parent, path, owner);
			// The runtime owns the context through this future; the component's borrow of it never escapes it.
			poll.runtime
				.spawn(owner, path, Box::pin(async move { component(&mut ctx).await }));
		})
	}

	/// Runs `component` inline and returns its output, removing its scope on completion or drop; see [`MountedComponentFuture`].
	pub fn mount<F, T>(self, component: F) -> MountedComponentFuture<F, T, C>
	where
		F: AsyncFnOnce(&mut EvaluationContext<C>) -> T + 'static,
	{
		MountedComponentFuture {
			component: Some(component),
			future: None,
			id: self.parent.id,
			parent: self.parent.parent,
			parent_path: self.parent.path,
			path: slot_path(self.parent.path, self.key).get(),
			scope: None,
			complete: false,
			output: PhantomData,
		}
	}
}

/// The slot a collection's task takes under its element, which no name hashes to in practice.
pub(super) const COLLECTION_KEY: u64 = 0xC011_EC71_0000_0001;

/// Hashes `value` the same way in every run, for a collection item's key.
fn hash_of<T: std::hash::Hash + ?Sized>(value: &T) -> u64 {
	use std::hash::Hasher;
	let mut hasher = utils::hash::FxHasher::default();
	value.hash(&mut hasher);
	hasher.finish()
}

/// Maintains one child component per key of `items`, diffing removals, reordering ranks, and spawning new keys.
async fn follow_collection<C: 'static, T: Clone + 'static>(
	ctx: &mut EvaluationContext<C>,
	items: impl Fn(&C) -> &[T] + Clone + 'static,
	key: impl Fn(&T) -> u64 + Clone + 'static,
	component: impl AsyncFn(&mut EvaluationContext<C>, T) + Clone + 'static,
) {
	use std::hash::Hasher;
	// Hash key order so changes wake without allocating; closures are cloned to outlive local borrows.
	let mut sequence = {
		let (items, key) = (items.clone(), key.clone());
		ctx.proactive(move |app: &C| {
			let mut hasher = utils::hash::FxHasher::default();
			for item in items(app) {
				hasher.write_u64(key(item));
			}
			hasher.finish()
		})
	};
	let (collection, list) = (ctx.path, ctx.id);
	let item_path = move |key: u64| slot_path(collection, ElementKey::hashed(key)).get();
	// The keys shown now, and buffers reused by every change.
	let mut shown: utils::hash::HashSet<u64> = Default::default();
	let mut listed: utils::hash::HashSet<u64> = Default::default();
	let mut order: Vec<u64> = Vec::new();
	let mut fresh: Vec<(u64, T)> = Vec::new();
	loop {
		sequence.next().await;
		// The keys in list order, and the items whose keys are new.
		(order, fresh, listed) = {
			let (items, key, shown) = (&items, &key, &shown);
			ctx.with(move |app: &mut C| {
				listed.clear();
				for item in items(app) {
					let key = key(item);
					if !listed.insert(key) {
						log::error!(
							"A UI collection skipped an item whose key another item already has. The most likely cause is equal items in a list given to `each`, or a key function for `each_by` that isn't unique. Give each item a distinct key, such as an id."
						);
						continue;
					}
					order.push(key);
					if !shown.contains(&key) {
						fresh.push((key, item.clone()));
					}
				}
				(order, fresh, listed)
			})
			.await
		};
		for &gone in shown.iter().filter(|key| !listed.contains(key)) {
			EvaluationContext::<C>::change(UiCommand::Remove {
				path: item_path(gone),
				owner: None,
			})
			.await;
		}
		shown.retain(|key| listed.contains(key));
		// Ranks come before the new items' declarations, so each one lands in its place as it's declared.
		direct(|poll: &mut UiPoll<C>| {
			let ranks = order.iter().enumerate().map(|(rank, &key)| (item_path(key), rank as u32));
			poll.tree.set_ranks(list, ranks);
		})
		.await;
		order.clear();
		for (key, item) in fresh.drain(..) {
			// Each item's component is its own task, so it owns a copy of the closure.
			let component = component.clone();
			ctx.element(ElementKey::hashed(key))
				.component(async move |ctx| component(ctx, item).await)
				.await;
			shown.insert(key);
		}
	}
}

/// Creates the element at `slot` if absent, runs `setup` in place, and resolves to its context.
pub(super) fn declare<C: 'static, K: ElementKind>(
	slot: ElementSlot<'_, C>,
	create: impl FnOnce(u64, &mut Spares) -> Primitives,
	setup: impl Setup<K>,
) -> impl Future<Output = EvaluationContext<C>> {
	let EvaluationContext { parent, path, owner, .. } = *slot.parent;
	let id = crate::ui::layout::slot_path(path, slot.key);
	direct(move |poll: &mut UiPoll<C>| {
		if let Some((element, spares)) = poll.tree.add_element(parent, path, id, create) {
			let _ = setup(properties(element, spares).expect("a new element has its declared kind"));
		}
		EvaluationContext::new(id, Some(id), id.get(), owner)
	})
}

/// Edits element `id` on first poll; unchanged values are skipped via tree diffing.
pub(super) fn update<C: 'static, K: ElementKind>(id: Id, setup: impl Setup<K>) -> impl Future<Output = ()> {
	direct(move |poll: &mut UiPoll<C>| {
		let updated = poll
			.tree
			.update_element(id, |element, spares| properties(element, spares).map(setup).is_some());
		match updated {
			Some(true) => {}
			Some(false) => log::error!(
				"A UI element update was skipped because the element is of another kind. The most likely cause is calling an `update_*` method that does not match the element the context declared."
			),
			// A component awaited from outside a removed element keeps running and may still edit its elements.
			None => log::debug!("A UI element update was skipped because the element was removed."),
		}
	})
}

type BoxedMountedUiFuture<T> = Pin<Box<dyn Future<Output = T> + 'static>>;

/// Runs a mounted component inline (from [`ElementSlot::mount`]) and removes its scope on completion or drop.
pub struct MountedComponentFuture<F, T, C = ()> {
	pub(super) component: Option<F>,
	pub(super) future: Option<BoxedMountedUiFuture<T>>,
	/// The id and attach target of the context the scope was declared from, which the scope's context inherits.
	pub(super) id: Id,
	pub(super) parent: Option<Id>,
	pub(super) parent_path: u64,
	/// The path of the mounted scope, computed from the parent's path and the slot key.
	pub(super) path: u64,
	/// Scope owner and removal channel used by `Drop` when cancelled before completion.
	pub(super) scope: Option<(ScopeId, Sender<UiCommand>)>,
	pub(super) complete: bool,
	pub(super) output: PhantomData<fn() -> (T, C)>,
}

impl<F, T, C> Unpin for MountedComponentFuture<F, T, C> {}

impl<F, T, C> MountedComponentFuture<F, T, C>
where
	C: 'static,
	T: 'static,
	F: AsyncFnOnce(&mut EvaluationContext<C>) -> T + 'static,
{
	/// Starts the scope on the first poll: declares it in the tree and takes its task-ownership identity.
	fn start(&mut self, poll: &mut UiPoll<C>) {
		let Some(component) = self.component.take() else {
			return;
		};
		poll.apply_commands();
		let owner = poll.runtime.next_scope();
		poll.tree.declare_scope(self.path, self.parent_path);
		let ctx = EvaluationContext::new(self.id, self.parent, self.path, owner);
		// Keep the context and its borrowing component future in one owned future.
		self.future = Some(Box::pin(async move {
			let mut ctx = ctx;
			component(&mut ctx).await
		}));
		self.scope = Some((owner, poll.sender.clone()));
	}
}

impl<F, T, C> Future for MountedComponentFuture<F, T, C>
where
	C: 'static,
	T: 'static,
	F: AsyncFnOnce(&mut EvaluationContext<C>) -> T + 'static,
{
	type Output = T;

	fn poll(mut self: Pin<&mut Self>, cx: &mut TaskContext<'_>) -> Poll<Self::Output> {
		if self.complete {
			return Poll::Pending;
		}

		self.start(lent_state(cx));

		let Some(future) = self.future.as_mut() else {
			return Poll::Pending;
		};

		match future.as_mut().poll(cx) {
			Poll::Ready(output) => {
				self.complete = true;
				self.future = None;
				if let Some((owner, _)) = self.scope.take() {
					let path = self.path;
					lent_state::<UiPoll<C>>(cx).apply(UiCommand::Remove {
						path,
						owner: Some(owner),
					});
				}
				Poll::Ready(output)
			}
			Poll::Pending => Poll::Pending,
		}
	}
}

impl<F, T, C> Drop for MountedComponentFuture<F, T, C> {
	fn drop(&mut self) {
		if self.complete {
			return;
		}
		// Drop the component's future first: the scope ends after everything it owns.
		self.future = None;
		if let Some((owner, sender)) = self.scope.take() {
			// Nothing is left to clean up once the engine was dropped, so a failed send is ignored.
			let _ = sender.send(UiCommand::Remove {
				path: self.path,
				owner: Some(owner),
			});
		}
	}
}

impl<F, T, C> FusedFuture for MountedComponentFuture<F, T, C>
where
	C: 'static,
	T: 'static,
	F: AsyncFnOnce(&mut EvaluationContext<C>) -> T + 'static,
{
	fn is_terminated(&self) -> bool {
		self.complete
	}
}
