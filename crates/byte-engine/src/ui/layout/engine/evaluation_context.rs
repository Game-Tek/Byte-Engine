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

/// The `EvaluationContext` struct lets a mounted asynchronous UI component declare and edit its part of the tree.
///
/// It holds no engine state, only the identifiers that place its declarations. Every declaration, edit, and change is
/// a future that completes on its first poll, writing straight into the engine the task is polled by; reads such as
/// [`Context::geometry`] and [`Context::with`] complete the same way. Get one from [`Engine::mount`] or from an
/// [`ElementSlot`] of another context.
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

	/// Moves this element under another parent as its last child, keeping its
	/// id, path, and properties. Await it. The new parent's flow lays it out from
	/// the next frame. An unknown parent, or a parent that is this element or one
	/// of its descendants, is logged and changes nothing.
	pub fn reparent(&mut self, parent: Id) -> impl Future<Output = ()> {
		Self::change(UiCommand::Reparent { child: self.id, parent })
	}

	/// Moves another retained element under this element as its last child, so a
	/// drop target can take in the source it was given. Await it. An unknown
	/// element, or one that is this element or one of its ancestors, is logged and
	/// changes nothing.
	pub fn adopt(&mut self, child: Id) -> impl Future<Output = ()> {
		Self::change(UiCommand::Reparent { child, parent: self.id })
	}

	/// Removes this element, everything declared under it, and the components started
	/// there. Await it.
	///
	/// Awaited in a component's own context, it removes that component's elements
	/// and ends the component, so return right after. The context stays usable only
	/// to declare again: a later declaration of the same key under the same parent
	/// gets the same id. A mounted component awaited from outside the removed element
	/// keeps running until its own future ends; its elements are gone, so its updates
	/// change nothing.
	pub fn remove(&mut self) -> impl Future<Output = ()> {
		Self::change(UiCommand::Remove {
			path: self.path,
			owner: None,
		})
	}

	/// Edits this container with `setup`. Await it. The engine compares the container before and after the whole
	/// edit, so writing values it already has changes nothing.
	pub fn update_container(&mut self, setup: impl Setup<Container>) -> impl Future<Output = ()> {
		update::<C, Container>(self.id, setup)
	}

	/// Runs `animation` on this container: chain the callbacks that write its values, such as
	/// [`Animate::on_every_frame`], then await the run. It resolves once the animation settles; drop it to interrupt
	/// the run, and the animation keeps where it stands and how it moves for the next one.
	///
	/// Next, set where the animation is headed with [`Animation::set_target`] and run it again.
	pub fn animate<'a, V: Animatable + 'static, M: Motion>(&self, animation: &'a mut Animation<V, M>) -> Animate<'a, C, V, M> {
		Animate {
			target: self.id,
			animation,
			start: None,
			frame: None,
			render: None,
			started: false,
			complete: false,
			end: EndGuard::new(self.id, None),
		}
	}

	/// Hands `animation` to the engine, which moves it on every frame until it settles and calls `frame` with each
	/// frame's values, to edit the elements it drives through [`AnimationFrame::update_container`]. Await it for the
	/// handle that heads it somewhere; dropping the handle stops it.
	///
	/// Prefer it over [`Self::animate`] for motion a loop retargets as things change, such as a drawer that follows
	/// whether it's open: the handle needs no branch in the loop's `select!`. Next, call
	/// [`AnimationHandle::set_target`], and await [`AnimationHandle::settled`] where what follows needs it at rest.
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

	/// Edits a retained curve in place, such as re-routing a wire while its ends move.
	///
	/// Changing only the segments keeps the layout placement, and re-routing with
	/// [`Properties::clear_segments`] reuses the segment storage. Changing its size or
	/// transform replays placement like any other element edit.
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

	/// Declares one `component` per item of the list `items` borrows from the application context, keyed by each item's
	/// own hash, such as a row per entity handle in a list of handles.
	///
	/// The list is read again whenever the application context is written, without allocating; an item is cloned only
	/// when its key is new. An item with a new key gets its component,
	/// given the item; one whose key left the list loses its component and every element it declared; one that stays
	/// keeps its component untouched. The elements each component declares directly under this element follow the
	/// list's order. Equal items are one item. Use [`Self::each_by`] for items that don't hash, or whose identity isn't
	/// their whole value. See [Collections](/docs/reference/gui#collections).
	///
	/// Every item's component owns a copy of `component`, and the list's read owns copies of `items` and the key, so the
	/// closures must be [`Clone`]: capture handles and plain values rather than state.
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

	/// Declares one `component` per item of the list `items` borrows from the application context, keyed by what `key`
	/// returns for the item, such as a toast's id; see [`Self::each`].
	///
	/// `key` is called for every item each time the list is read. An item keeps its component while its key stays in
	/// the list, so a component that shows data that changes under one key reads it by that key.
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
}

impl<C: 'static> Context<C> for EvaluationContext<C> {
	fn id(&self) -> Id {
		self.id
	}

	fn with<F, T>(&self, read: F) -> With<C, F>
	where
		F: FnOnce(&mut C) -> T,
	{
		With {
			read: Some(read),
			ctx: PhantomData,
		}
	}

	fn element<'a>(&'a mut self, key: impl Into<ElementKey>) -> ElementSlot<'a, C> {
		ElementSlot {
			parent: self,
			key: key.into(),
		}
	}

	fn render(&mut self) -> RenderFuture<C> {
		RenderFuture {
			wait: None,
			complete: false,
			ctx: PhantomData,
		}
	}

	fn geometry(&self) -> Read<C, Option<ElementGeometry>> {
		self.read(|runtime, id| runtime.geometry.get(&id).map(|published| published.geometry))
	}

	fn extent_change(&self, known: LayoutExtent) -> ExtentChangeFuture<C> {
		ChangeFuture::new(self.id, known)
	}

	fn pointer(&self) -> Read<C, PointerState> {
		self.read(|runtime, _| runtime.pointer)
	}

	fn drag(&self) -> Read<C, Option<DragCapture>> {
		self.read(|runtime, _| runtime.drag.capture())
	}

	fn request_focus(&mut self) -> impl Future<Output = ()> {
		Self::change(UiCommand::Focus {
			target: self.id,
			focused: true,
		})
	}

	fn release_focus(&mut self) -> impl Future<Output = ()> {
		Self::change(UiCommand::Focus {
			target: self.id,
			focused: false,
		})
	}

	fn focus_change(&self, known: bool) -> FocusChangeFuture<C> {
		ChangeFuture::new(self.id, known)
	}

	fn press_change(&self, known: bool) -> PressChangeFuture<C> {
		ChangeFuture::new(self.id, known)
	}

	fn scroll_change(&self, known: Values<Offset>) -> ScrollChangeFuture<C> {
		ChangeFuture::new(self.id, known)
	}

	fn focus_box_change(&self, known: Option<ElementGeometry>) -> FocusBoxChangeFuture<C> {
		ChangeFuture::new(self.id, known)
	}

	fn scroll_to(&mut self, offset: Offset) -> impl Future<Output = ()> {
		Self::change(UiCommand::ScrollTo { target: self.id, offset })
	}

	fn remove(&mut self) -> impl Future<Output = ()> {
		EvaluationContext::remove(self)
	}
}

impl<C: 'static> ElementContext<C> for ElementSlot<'_, C> {
	fn container(self, setup: impl Setup<Container>) -> impl Future<Output = EvaluationContext<C>> {
		declare(self, |_, _| Primitives::Container(Container::default()), setup)
	}

	fn text(self, content: impl Display, setup: impl Setup<Text>) -> impl Future<Output = EvaluationContext<C>> {
		declare(
			self,
			move |_, spares| Primitives::Text(Text::new(spares.format(content), false)),
			setup,
		)
	}

	fn text_field(self, content: impl Display, setup: impl Setup<Text>) -> impl Future<Output = EvaluationContext<C>> {
		declare(
			self,
			move |_, spares| Primitives::Text(Text::new(spares.format(content), true)),
			setup,
		)
	}

	fn curve(self, setup: impl Setup<Curve>) -> impl Future<Output = EvaluationContext<C>> {
		let create = |_, spares: &mut Spares| {
			let mut curve = Curve::new();
			curve.path.segments = spares.segments();
			Primitives::Curve(curve)
		};
		declare(self, create, setup)
	}

	fn image(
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

	fn path(self, setup: impl Setup<Path>) -> impl Future<Output = EvaluationContext<C>> {
		let create = |content_id, spares: &mut Spares| {
			let mut path = Path::new(content_id);
			path.path.segments = spares.segments();
			Primitives::Path(path)
		};
		declare(self, create, setup)
	}

	fn component(self, component: impl AsyncFnOnce(&mut EvaluationContext<C>) + 'static) -> impl Future<Output = ()> {
		let EvaluationContext {
			id,
			parent,
			path: declared_in,
			owner,
			..
		} = *self.parent;
		let path = slot_path(declared_in, self.key).get();
		// The task belongs to the enclosing mounted scope and ends when that scope is removed,
		// or earlier when the element it was declared under is removed.
		direct(move |poll: &mut UiPoll<C>| {
			poll.tree.declare_scope(path, declared_in);
			let mut ctx = EvaluationContext::new(id, parent, path, owner);
			// The runtime owns the context through this future; the component's borrow of it never escapes it.
			poll.runtime
				.spawn(owner, path, Box::pin(async move { component(&mut ctx).await }));
		})
	}

	fn mount<F, T>(self, component: F) -> MountedComponentFuture<F, T, C>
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

impl<C: 'static> ContainerContext<C> for EvaluationContext<C> {
	fn on(&mut self, event: Events) -> EventFuture<C> {
		InputFuture::new(self.id, event)
	}

	fn on_key(&mut self, key: Key) -> KeyFuture<C> {
		InputFuture::new(self.id, key)
	}

	fn on_text_edit(&mut self) -> TextEditFuture<C> {
		InputFuture::new(self.id, ())
	}
}

/// The slot a collection's task takes under its element, which no name hashes to in practice.
const COLLECTION_KEY: u64 = 0xC011_EC71_0000_0001;

/// Hashes `value` the same way in every run, for a collection item's key.
fn hash_of<T: std::hash::Hash + ?Sized>(value: &T) -> u64 {
	use std::hash::Hasher;
	let mut hasher = utils::hash::FxHasher::default();
	value.hash(&mut hasher);
	hasher.finish()
}

/// Keeps one `component` per key of `items` under `ctx`'s element, for as long as the collection's task runs.
///
/// It wakes when the sequence of keys changes, then removes the scopes of keys that left, ranks every item's scope in
/// list order, which the tree keeps its elements in, and declares a component for each new key.
async fn follow_collection<C: 'static, T: Clone + 'static>(
	ctx: &mut EvaluationContext<C>,
	items: impl Fn(&C) -> &[T] + Clone + 'static,
	key: impl Fn(&T) -> u64 + Clone + 'static,
	component: impl AsyncFn(&mut EvaluationContext<C>, T) + Clone + 'static,
) {
	use std::hash::Hasher;
	// One hash of every key in order: the collection wakes only when that sequence changes, and reading it allocates
	// nothing.
	// The read owns its own copies of the closures, since it outlives every borrow of this task's locals.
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

/// Element-construction API available to async UI components.
///
/// Writes such as declaring elements, updates, and removals are futures: await them and they write straight into the
/// engine on their first poll, in the order they were awaited. Reads such as [`Self::geometry`] and [`Self::with`]
/// complete on their first poll the same way.
pub trait Context<C: 'static = ()>: Sized {
	fn id(&self) -> Id;

	/// Reads or changes the engine's application context, which the engine lends mutably while it polls this
	/// component.
	///
	/// Await the result: `let value = ctx.with(|app: &mut App| app.value).await;`. The closure runs to completion
	/// before the future resolves, so the borrow never spans an `.await`. The host reaches the same value
	/// through [`crate::ui::Engine::ctx`] and [`crate::ui::Engine::ctx_mut`].
	fn with<F, T>(&self, read: F) -> With<C, F>
	where
		F: FnOnce(&mut C) -> T;

	/// Declares a keyed slot under this context for an element, component, or mount.
	///
	/// The slot's id is computed from this context's path and `key`, so declaring the same key in a later frame
	/// finds the same element. See [`ElementKey`] for the keys you can pass and the rule for siblings.
	fn element<'a>(&'a mut self, key: impl Into<ElementKey>) -> ElementSlot<'a, C>;

	fn text(&mut self, content: impl Display, setup: impl Setup<Text>) -> impl Future<Output = EvaluationContext<C>> {
		self.element("text").text(content, setup)
	}

	fn text_field(&mut self, content: impl Display, setup: impl Setup<Text>) -> impl Future<Output = EvaluationContext<C>> {
		self.element("text_field").text_field(content, setup)
	}

	fn curve(&mut self, setup: impl Setup<Curve>) -> impl Future<Output = EvaluationContext<C>> {
		self.element("curve").curve(setup)
	}

	fn image(
		&mut self,
		width: u32,
		height: u32,
		source: impl Into<ImageSource>,
		setup: impl Setup<Image>,
	) -> impl Future<Output = EvaluationContext<C>> {
		self.element("image").image(width, height, source, setup)
	}

	fn path(&mut self, setup: impl Setup<Path>) -> impl Future<Output = EvaluationContext<C>> {
		self.element("path").path(setup)
	}

	/// Waits for the next frame and resolves with its time, which a component steps its own animations by, such as
	/// with [`Animation::step`](crate::ui::Animation::step).
	fn render(&mut self) -> RenderFuture<C>;

	/// Reads this element's logical and display boxes from the last layout, or `None` before it was laid out.
	///
	/// Use [`ElementGeometry::logical`] for interaction and [`ElementGeometry::display`] to follow what is seen.
	fn geometry(&self) -> Read<C, Option<ElementGeometry>>;

	/// Waits until this element's [`LayoutExtent`] differs from `known`, then resolves with the new one.
	///
	/// Use it to follow what the engine decides about a container's size:
	/// - The size a [`Sizing::Fit`](crate::ui::Sizing::Fit) container takes, to animate its display size toward
	///   [`LayoutExtent::size`] with an [`Animation`](crate::ui::Animation).
	/// - How far its children overflow it, [`LayoutExtent::overflow`], to fade a list's edges, size a scrollbar, or clamp
	///   how far the component scrolls its content.
	///
	/// Pass the extent you last acted on, so a change between two waits is never missed. The extent is the one layout
	/// resolved, before visual transforms, so neither a transform, such as the one that scrolls the content, nor a
	/// display size edit completes the wait.
	///
	/// Next, retarget the animation with [`Animation::set_target`](crate::ui::Animation::set_target) and run it with
	/// [`EvaluationContext::animate`](crate::ui::EvaluationContext::animate), writing its current value to
	/// [`crate::ui::Properties::display_width`]; or restyle the container's
	/// [`EdgeFeather`](crate::ui::style::EdgeFeather) for the new overflow.
	fn extent_change(&self, known: LayoutExtent) -> ExtentChangeFuture<C>;

	/// Reads the pointer state the engine last synchronized.
	fn pointer(&self) -> Read<C, PointerState>;

	/// Reads the engine's captured drag gesture, if a source is held.
	fn drag(&self) -> Read<C, Option<DragCapture>>;

	/// Makes this element its layer's focused element, so key and text input reach it while no higher layer has one.
	/// Await it. Each absolute-depth layer keeps its own focused element, so a modal that requests focus leaves the
	/// screen under it focused as it was.
	///
	/// Next, await the element's [`ContainerContext::on_text_edit`] or [`ContainerContext::on_key`], beside
	/// [`Context::focus_change`] to learn when a press elsewhere takes the focus away.
	fn request_focus(&mut self) -> impl Future<Output = ()>;

	/// Leaves this element's layer without a focused element, if this element was it. Await it.
	fn release_focus(&mut self) -> impl Future<Output = ()>;

	/// Resolves with whether this element is its layer's focused element, once that differs from `known`, what the
	/// component last knew. A text field being typed into awaits `focus_change(true)` to end the typing when a press
	/// elsewhere in its layer, a release, or its removal takes the focus away.
	fn focus_change(&self, known: bool) -> FocusChangeFuture<C>;

	/// Resolves with whether this element is pressed, once that differs from `known`, what the component last knew: a
	/// release by the pointer or the Enter key would actuate it now. A button awaits it to sink on the press and rise
	/// however the press ends, and awaits [`Events::Actuated`](crate::ui::Events::Actuated) for what the press does.
	/// See [Pressed state](/docs/reference/gui/interaction#pressed-state).
	fn press_change(&self, known: bool) -> PressChangeFuture<C>;

	/// Resolves with this container's scroll once it differs from `known`, what the component last knew: the position
	/// as the target, which hits follow, and where the content is drawn as the current value. A container without a
	/// scroll stands at 0. A scroll bar awaits it in a loop to follow its list. See
	/// [Scrolling](/docs/reference/gui/layout#scrolling).
	fn scroll_change(&self, known: Values<Offset>) -> ScrollChangeFuture<C>;

	/// Resolves with the boxes of the element keys reach, as [`Self::geometry`] reports them, or `None` when no layer
	/// has a placed focused element, once that differs from `known`, what the component last knew. A focus ring awaits
	/// it in a loop and springs to the new box, whether focus moved or the focused element scrolled or glided. See
	/// [Focus](/docs/reference/gui/focus).
	fn focus_box_change(&self, known: Option<ElementGeometry>) -> FocusBoxChangeFuture<C>;

	/// Heads this container's scroll to `offset`, kept within its range, such as a "back to top" button. The content
	/// springs there from where it's drawn, bending a fling in progress. Await it. See
	/// [Scrolling](/docs/reference/gui/layout#scrolling).
	fn scroll_to(&mut self, offset: Offset) -> impl Future<Output = ()>;

	/// Removes everything declared under this context, including the component
	/// itself when awaited from one. See [`EvaluationContext::remove`].
	fn remove(&mut self) -> impl Future<Output = ()>;

	/// Follows a value that tells when it changes, such as a [`Watch`](crate::ui::Watch) subscriber.
	///
	/// Await [`Reactive::next`] in a loop or a `select!`: it resolves at once with the current value, then on each
	/// change. For a value you read from the application context, use [`Self::proactive`].
	fn reactive<S: Source<C>>(&self, source: S) -> Reactive<S, C> {
		Reactive::new(source)
	}

	/// Follows a value read from the application context by `read`, such as whether an item is selected.
	///
	/// Await [`Reactive::next`] like a [`Self::reactive`] value. `read` runs in evaluations after the context was
	/// written, and a read equal to the last one is not a change. It never asks for a frame, so a component that
	/// waits only on these leaves the interface idle. Keep the value small; see [`Polled`].
	fn proactive<T, F>(&self, read: F) -> Reactive<Polled<F>, C>
	where
		T: PartialEq + 'static,
		F: FnMut(&C) -> T,
	{
		Reactive::new(Polled(read))
	}

	/// Returns a future that completes after `duration`. See [`WaitFuture`].
	fn wait(&mut self, duration: Duration) -> WaitFuture<C> {
		WaitFuture::new(duration)
	}

	fn seconds(&mut self, seconds: u64) -> WaitFuture<C> {
		WaitFuture::new(Duration::from_secs(seconds))
	}
}

pub struct ElementSlot<'a, C: 'static = ()> {
	pub(crate) parent: &'a mut EvaluationContext<C>,
	pub(crate) key: ElementKey,
}

/// The `ElementContext` trait declares what fills an [`ElementSlot`]: an element, a component, or a mount.
///
/// Each element declaration takes a [`Setup`] function that sets the new element's properties through [`Properties`](crate::ui::layout::engine::Properties),
/// such as `|frame| frame.width(240.into()).clip(false)`, and returns a future. Await it: the engine creates the
/// element in its tree and runs setup on it in place. Setup runs only when the declaration creates the element; an
/// element that already exists keeps its properties. The future resolves to the element's own context, where you
/// declare children and edit the element with an `update_*` method such as [`EvaluationContext::update_container`].
pub trait ElementContext<C: 'static = ()> {
	fn container(self, setup: impl Setup<Container>) -> impl Future<Output = EvaluationContext<C>>;

	/// Declares a text element showing `content`, formatted straight into the new element's storage.
	///
	/// Pass a `&str`, a number, or `format_args!("{name} {score}")`: none of them allocates a string of its own.
	fn text(self, content: impl Display, setup: impl Setup<Text>) -> impl Future<Output = EvaluationContext<C>>;

	/// Declares a text field showing `content`, the current value of an application-owned string.
	///
	/// It is a [`Text`] the pointer can hit and that receives backward deletes while focused. Edit it with
	/// [`EvaluationContext::update_text`] once the application changed its string.
	fn text_field(self, content: impl Display, setup: impl Setup<Text>) -> impl Future<Output = EvaluationContext<C>>;

	/// Declares a stroked curve. It starts full size with no segments; add them with [`Properties::line`](crate::ui::layout::engine::Properties::line) and the
	/// other segment setters.
	fn curve(self, setup: impl Setup<Curve>) -> impl Future<Output = EvaluationContext<C>>;

	/// Declares an image of `width` by `height` pixels, shown at its pixel size until setup sizes it.
	///
	/// `source` is RGBA pixels, which are copied into the engine's storage, or a GPU image, such as the one a
	/// [`crate::rendering::RenderImageReady`] names. The UI samples a GPU image where it is, every frame it draws, so the
	/// element follows what the GPU writes into it; the image needs the [`ghi::Uses::Image`] use.
	///
	/// # Panics
	///
	/// Awaiting it panics when pixels don't hold exactly `width * height * 4` bytes.
	fn image(
		self,
		width: u32,
		height: u32,
		source: impl Into<ImageSource>,
		setup: impl Setup<Image>,
	) -> impl Future<Output = EvaluationContext<C>>;

	/// Declares a filled path. It starts full size with no contours; give it one with [`Properties::outline`](crate::ui::layout::engine::Properties::outline) or the
	/// segment setters.
	fn path(self, setup: impl Setup<Path>) -> impl Future<Output = EvaluationContext<C>>;

	/// Starts `component` as a task of its own, such as a widget that reacts to its own events. Await the start.
	///
	/// Pass an async function or closure, such as `async move |ctx| { ... }`. The component gets a context of its
	/// own that declares under this slot, and it runs until its future ends or the enclosing scope is removed.
	fn component(self, component: impl AsyncFnOnce(&mut EvaluationContext<C>) + 'static) -> impl Future<Output = ()>;

	/// Runs `component` inside the awaiting task and returns its output, such as a dialog that resolves to the
	/// button the player pressed. Its elements and tasks are removed when it returns or the future is dropped. See
	/// [`MountedComponentFuture`].
	fn mount<F, T>(self, component: F) -> MountedComponentFuture<F, T, C>
	where
		F: AsyncFnOnce(&mut EvaluationContext<C>) -> T + 'static;
}

pub trait ContainerContext<C: 'static = ()>: Context<C> {
	fn on(&mut self, event: Events) -> EventFuture<C>;
	fn on_key(&mut self, key: Key) -> KeyFuture<C>;
	fn on_text_edit(&mut self) -> TextEditFuture<C>;
}

/// Returns a future that declares the element `slot` names. Its first poll creates the element with `create` when the
/// tree does not hold it yet, then runs `setup` on it in place, and resolves to the element's context.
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

/// Returns a future that edits element `id` with `setup` on its first poll. The tree compares the element before and
/// after the whole edit, so writing values it already has changes nothing.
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

/// The `MountedComponentFuture` struct runs a component inside the awaiting task and removes its scope when it ends.
///
/// Get one from [`ElementContext::mount`] and await it. The scope starts on the first poll, and its elements and the
/// components spawned inside it are removed when the component returns or this future is dropped.
pub struct MountedComponentFuture<F, T, C = ()> {
	pub(super) component: Option<F>,
	pub(super) future: Option<BoxedMountedUiFuture<T>>,
	/// The id and attach target of the context the scope was declared from, which the scope's context inherits.
	pub(super) id: Id,
	pub(super) parent: Option<Id>,
	pub(super) parent_path: u64,
	/// The path of the mounted scope, computed from the parent's path and the slot key.
	pub(super) path: u64,
	/// The started scope's task owner, and the channel its removal goes through when this future is dropped before
	/// the component ends; a destructor cannot reach the engine any other way.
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
