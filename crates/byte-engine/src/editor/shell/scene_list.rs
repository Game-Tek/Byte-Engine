//! The scene drawer's list: a row per entity, which travels between its place and the slot over the list as the entity
//! is selected, and fades in and out as the entity comes and goes.
//!
//! The editor says what the list shows with [`Shell::shown`] and [`Shell::pinned`]. [`Rows`] follows those, and keeps
//! the rows that are on their way until they arrive.

use super::{CONTENT_WIDTH, INSET, ROW_GAP, ROW_HEIGHT, SEARCH_HEIGHT, Shell, TextRole, row, when};
use crate::core::handle::Handle;
use crate::editor::kit;
use crate::ui::layout::engine::EvaluationContext;
use crate::ui::{
	Animation, Container, Depth, Position, Properties, Scroll, Sizing, Smoothing, Spring, Transform, Values, flow,
};
use crate::utils::r#async::{FutureExt as _, select};

/// How far a row's top is from the next one's.
const PITCH: f32 = ROW_HEIGHT + ROW_GAP as f32;
/// How fast a row fades: half of the way in this many seconds.
const FADE: f32 = 0.03;

/// How the rows move to their places: those that make room, and the one that travels, arrive together.
fn travel() -> Spring {
	Spring::default().stiffness(900.0).damping(60.0)
}

/// The `Rows` struct keeps the rows the scene list draws, which are more than it shows while some are on their way. Places
/// are in layout units down from the slot's top.
#[derive(Default)]
pub(crate) struct Rows {
	/// The rows in the list: those it shows, in order, then those in `leaving`.
	listed: Vec<Handle>,
	/// How many of `listed` the list shows.
	shown: usize,
	/// The entity whose row belongs in the slot.
	slot: Option<Handle>,
	/// The rows that draw over the list, with where each rose from, if it was in the list: the slot's, and those on their
	/// way back. Their rows in the list wait unseen.
	raised: Vec<(Handle, Option<f32>)>,
	/// The rows that fade out, with how far down the list's box each one was.
	leaving: Vec<(Handle, f32)>,
	/// How far the list was scrolled as the rows last changed.
	scrolled: f32,
}

/// The `Stand` enum says how a row in the list draws.
#[derive(Clone, Copy, PartialEq)]
enum Stand {
	Listed,
	/// It waits unseen in its place for the row over the list to arrive.
	Raised,
	/// It fades out this far down the list's box, out of the other rows' way.
	Leaving(f32),
}

impl Rows {
	/// Follows the list, which now has the rows `shown` under the slot's row `slot`, and is scrolled by `scrolled` in a
	/// window `height` tall. Rows out of view leave at once, so a search of a large scene moves only what's seen.
	fn follow(&mut self, shown: &[Handle], slot: Option<Handle>, scrolled: f32, height: f32) {
		self.scrolled = scrolled;
		if let Some(slot) = slot
			&& !self.raised.iter().any(|(raised, _)| *raised == slot)
		{
			self.raised.push((slot, self.place(slot)));
		}
		let stays = |handle: &Handle| slot == Some(*handle) || shown.contains(handle);
		self.leaving.retain(|(handle, _)| !stays(handle));
		for (index, handle) in self.listed[..self.shown].iter().enumerate() {
			let top = index as f32 * PITCH - scrolled;
			if (-PITCH..height).contains(&top) && !stays(handle) {
				self.leaving.push((*handle, top));
			}
		}
		self.slot = slot;
		self.shown = shown.len();
		self.listed.clear();
		self.listed.extend_from_slice(shown);
		self.listed.extend(self.leaving.iter().map(|(handle, _)| handle));
	}

	/// Where the row of `handle` belongs, or `None` when neither the slot nor the list has it.
	fn place(&self, handle: Handle) -> Option<f32> {
		if self.slot == Some(handle) {
			return Some(0.0);
		}
		let index = self.listed[..self.shown].iter().position(|listed| *listed == handle)?;
		let list = if self.slot.is_some() { PITCH } else { 0.0 };
		Some(list + index as f32 * PITCH - self.scrolled)
	}

	fn stand(&self, handle: Handle) -> Stand {
		if self.raised.iter().any(|(raised, _)| *raised == handle) {
			return Stand::Raised;
		}
		let leaving = self.leaving.iter().find(|(leaving, _)| *leaving == handle);
		leaving.map_or(Stand::Listed, |(_, top)| Stand::Leaving(*top))
	}

	/// Drops the row of `handle` over the list, which arrived, so the one in the list shows.
	fn land(&mut self, handle: Handle) {
		self.raised.retain(|(raised, _)| *raised != handle);
	}

	/// Drops the row of `handle`, which faded out.
	fn leave(&mut self, handle: Handle) {
		self.leaving.retain(|(leaving, _)| *leaving != handle);
		let mut index = 0;
		self.listed.retain(|listed| {
			index += 1;
			index <= self.shown || *listed != handle
		});
	}
}

/// Declares the scene's rows via [`EvaluationContext::each`]: the selected entity's in the slot at the top, over the list
/// of the others, which scrolls. Returns the list, to scroll, and its empty-state label.
pub(super) async fn scene_list(content: &mut EvaluationContext<Shell>) -> (EvaluationContext<Shell>, EvaluationContext<Shell>) {
	let width = CONTENT_WIDTH;
	let mut scene = content
		.element("scene")
		.container(|c| {
			// The rows take the drawer's height over the search field.
			c.width(width.into())
				.height(Sizing::fill())
				.flow(flow::column)
				.placement(travel())
				.role(crate::ui::Role::List)
				.label("Scene")
		})
		.await;
	// The slot has no height while nothing is selected, so the list starts at the top. Rows on their way draw outside of
	// it, over the list.
	let mut slot = scene
		.element("pinned")
		.container(|c| c.width(width.into()).height(0.0.into()).clip(false).depth(Depth::Relative(1)))
		.await;
	slot.each_by(
		|shell: &Shell| &shell.rows.raised,
		|(handle, _)| *handle,
		async |ctx, (handle, _)| row(ctx, handle, true).await,
	)
	.await;
	let mut list = scene
		.element("list")
		.container(|c| {
			c.width(width.into())
				.height(Sizing::fill())
				.clip(true)
				.scroll(Scroll::y())
				.flow(flow::column_with_gap(ROW_GAP))
				.placement(travel())
		})
		.await;
	// Out of the list's flow, so it takes no row's place.
	let mut empty_line = list
		.element("empty")
		.container(|c| {
			c.absolute_position(0, 0)
				.width(width.into())
				.height(ROW_HEIGHT.into())
				.flow(flow::centered_row)
		})
		.await;
	let empty = kit::label(&mut empty_line, "text", "", TextRole::Label).await;
	list.element("rows").component(async move |ctx| follow(ctx, slot).await).await;
	list.each(
		|shell: &Shell| &shell.rows.listed,
		async |ctx, handle| row(ctx, handle, false).await,
	)
	.await;
	kit::scroll_bar(&mut list, |shell: &mut Shell, bar| shell.scene_bar = bar).await;
	// The list ends where the search's sheet begins.
	content
		.element("search room")
		.container(|c| c.width(width.into()).height((SEARCH_HEIGHT - INSET).into()))
		.await;
	(list, empty)
}

/// Keeps [`Shell::rows`] with what the editor lists, in the scrolling list `ctx`, and the height of the `slot` over it.
async fn follow(ctx: &mut EvaluationContext<Shell>, mut slot: EvaluationContext<Shell>) {
	use std::hash::{Hash as _, Hasher as _};

	let mut changed = ctx.proactive(|shell: &Shell| {
		let mut hasher = utils::hash::FxHasher::default();
		(&shell.shown, shell.pinned).hash(&mut hasher);
		hasher.finish()
	});
	let mut scrolled = Values::default();
	loop {
		select! {
			to = ctx.scroll_change(scrolled) => {
				scrolled = to;
				continue;
			},
			_ = changed.next() => {},
		}
		let by = scrolled.current.y();
		let taken = ctx
			.with(move |shell: &mut Shell| {
				shell.rows.follow(&shell.shown, shell.pinned, by, shell.viewport.y());
				shell.pinned.is_some()
			})
			.await;
		slot.update_container(|c| c.height(if taken { PITCH } else { 0.0 }.into()))
			.await;
	}
}

/// Moves the row `ctx` of `handle`, which draws over the list: to the slot while it belongs there, and back to its place
/// in the list otherwise, where the list's own row takes over.
pub(super) async fn travel_over(ctx: &mut EvaluationContext<Shell>, handle: Handle) {
	let (from, bottom) = ctx
		.with(move |shell: &mut Shell| {
			let raised = shell.rows.raised.iter().find(|(raised, _)| *raised == handle);
			(raised.and_then(|(_, from)| *from), shell.viewport.y())
		})
		.await;
	// A place scrolled out of view is only as far as the edge, so the row doesn't race there.
	let seen = move |top: f32| top.clamp(-PITCH, bottom);
	// A row that wasn't in the list, such as a new entity's, fades in where it belongs.
	let start = from.map_or([0.0, 0.0], |from| [seen(from), 1.0]);
	fn stand<'s>(row: Properties<'s, Container>, [top, opacity]: [f32; 2]) -> Properties<'s, Container> {
		row.transform(Transform::identity().translate_y(top)).opacity(opacity)
	}
	// The animation draws from the next frame on, and the list's row is gone in this one.
	ctx.update_container(|c| stand(c, start)).await;
	let id = ctx.id();
	let motion = ctx
		.animation(Animation::new(start, travel()), move |frame, v| {
			frame.update_container(id, |c| stand(c, v.current));
		})
		.await;
	let mut place = ctx.proactive(move |shell: &Shell| (shell.rows.slot == Some(handle), shell.rows.place(handle)));
	place.next().await;
	while let Some(&(slot, belongs)) = place.latest() {
		// One that belongs nowhere anymore, such as a deleted entity's, fades out where it was headed.
		let [headed, _] = motion.target().await;
		motion
			.set_target(belongs.map_or([headed, 0.0], |place| [seen(place), 1.0]))
			.await;
		select! {
			_ = place.next() => {},
			_ = when((!slot).then(|| motion.settled())).fuse() => {
				ctx.with(move |shell: &mut Shell| shell.rows.land(handle)).await;
				// The row is removed now, unless it's picked again at this very moment.
				place.next().await;
			},
		}
	}
}

/// Fades the row `ctx` of `handle` in the list in as it appears and out as it leaves, and hides it while its entity's
/// row is over the list.
pub(super) async fn come_and_go(ctx: &mut EvaluationContext<Shell>, handle: Handle) {
	let id = ctx.id();
	let fade = ctx
		.animation(Animation::new(0.0, Smoothing::default().half_life(FADE)), move |frame, v| {
			frame.update_container(id, |c| c.opacity(v.current))
		})
		.await;
	let mut stand = ctx.proactive(move |shell: &Shell| shell.rows.stand(handle));
	stand.next().await;
	let mut hidden = false;
	while let Some(&now) = stand.latest() {
		match now {
			// It trades places with the row over the list within one frame, so neither fades.
			Stand::Raised => {
				hidden = true;
				ctx.update_container(|c| c.opacity(0.0)).await;
				fade.snap(0.0).await;
			}
			Stand::Listed if hidden => {
				hidden = false;
				ctx.update_container(|c| c.opacity(1.0)).await;
				fade.snap(1.0).await;
			}
			Stand::Listed => {
				ctx.update_container(|c| c.position(Position::Flow).hit_testable(true)).await;
				fade.set_target(1.0).await;
			}
			Stand::Leaving(top) => {
				ctx.update_container(|c| c.absolute_position(0.0, top).hit_testable(false))
					.await;
				fade.set_target(0.0).await;
			}
		}
		let leaves = matches!(now, Stand::Leaving(_));
		select! {
			_ = stand.next() => {},
			_ = when(leaves.then(|| fade.settled())).fuse() => {
				ctx.with(move |shell: &mut Shell| shell.rows.leave(handle)).await;
				// The row is removed now, unless a search finds it again at this very moment.
				stand.next().await;
			},
		}
	}
}

#[cfg(test)]
mod tests {
	use super::PITCH;
	use crate::core::handle::Handle;
	use crate::editor::scene::SceneEntity;
	use crate::editor::shell::{self, LIST_TOP, Shell};
	use crate::editor::views::{icons, layers::Layer};
	use crate::simulation::space::Transform;
	use crate::simulation::time::MediaTime;
	use crate::ui::{Engine, Size};

	fn size() -> Size {
		Size::new(800, 600)
	}

	/// The `List` struct is an open editor whose scene holds entities called `a`, `b`, `c`, `d`, and `e`.
	struct List {
		engine: Engine<Shell>,
		handles: Vec<Handle>,
	}

	impl List {
		fn new() -> Self {
			let factory = crate::core::standalone::factory::<u8>();
			let mut shell = Shell::new(size(), icons::defaults());
			let handles: Vec<_> = (0..5).map(|index| factory.create(index)).collect();
			for (&handle, name) in handles.iter().zip(["a", "b", "c", "d", "e"]) {
				shell.scene.push(SceneEntity {
					handle,
					name: name.to_owned(),
					kind: String::new(),
					transform: Transform::identity(),
					camera: None,
					light: None,
					decal: None,
					types: Vec::new(),
					properties: Vec::new(),
				});
			}
			shell.shown.clone_from(&handles);
			shell.scene_revision = 1;
			shell.layers.push(Layer::Scene);
			let mut engine = Engine::with_context(shell);
			engine.mount(async |ctx| shell::shell(ctx).await);
			let mut list = Self { engine, handles };
			list.run("a");
			list
		}

		/// Lists the entities at these places among the five, under the pinned one.
		fn show(&mut self, shown: &[usize], pinned: Option<usize>) {
			let shell = self.engine.ctx_mut();
			shell.shown = shown.iter().map(|&index| self.handles[index]).collect();
			shell.pinned = pinned.map(|index| self.handles[index]);
		}

		/// Draws a second, and returns where the row of `name` was in every frame, in rows under the top of the list,
		/// with its opacity. A frame that doesn't draw it has none, and the strongest counts when two rows do.
		fn run(&mut self, name: &str) -> Vec<Option<(f32, f32)>> {
			let allocator = bumpalo::Bump::new();
			let frames = (0..60).map(|_| {
				self.engine.advance_clock(MediaTime::from_seconds_f32(1.0 / 60.0));
				self.engine.evaluate(size(), &allocator);
				let render = self.engine.render();
				let rows = render
					.texts()
					.filter(|text| text.content == name && text.placement.opacity > 0.0);
				rows.map(|text| ((text.placement.position.y() - LIST_TOP) / PITCH, text.placement.opacity))
					.max_by(|a, b| a.1.total_cmp(&b.1))
			});
			frames.collect()
		}
	}

	/// Checks that a row was drawn whole in all `frames` and moved from row `from` to row `to` without a jump. Names sit
	/// a little under their row's top, so places count from the one the row ends at.
	fn travels(frames: &[Option<(f32, f32)>], from: f32, to: f32) {
		let places: Vec<f32> = frames
			.iter()
			.map(|frame| {
				let (place, opacity) = frame.expect("a frame doesn't draw the row");
				assert!(opacity > 0.99, "the row fades to {opacity}: {frames:?}");
				place
			})
			.collect();
		let inset = places[places.len() - 1] - to;
		assert!((0.0..0.5).contains(&inset), "the row ends at {inset} past row {to}");
		assert!(
			(places[0] - inset - from).abs() < 0.5,
			"the row starts at {} and not {from}",
			places[0]
		);
		let most = places.windows(2).map(|pair| (pair[1] - pair[0]).abs()).fold(0.0, f32::max);
		assert!(most < (to - from).abs() * 0.4, "the row jumps by {most} rows: {places:?}");
	}

	#[test]
	fn a_selected_row_travels_to_the_slot_and_back_to_its_place() {
		let mut list = List::new();
		list.show(&[0, 1, 2, 4], Some(3));
		travels(&list.run("d"), 3.0, 0.0);

		// Another takes the slot, and the first goes back to its place under it.
		list.show(&[0, 2, 3, 4], Some(1));
		travels(&list.run("d"), 0.0, 3.0);
		list.show(&[0, 1, 2, 4], Some(3));
		travels(&list.run("b"), 0.0, 2.0);

		list.show(&[0, 1, 2, 3, 4], None);
		travels(&list.run("d"), 0.0, 3.0);
	}

	#[test]
	fn a_row_fades_out_where_it_was_and_back_in() {
		let mut list = List::new();
		list.show(&[0, 2, 3, 4], None);
		let frames = list.run("b");
		let shown: Vec<_> = frames.iter().flatten().collect();
		assert!(shown.len() > 3, "the row vanishes at once");
		assert!(
			shown.iter().all(|(place, _)| place.floor() == 1.0),
			"the row moves as it leaves: {shown:?}"
		);
		assert!(
			shown.windows(2).all(|pair| pair[1].1 <= pair[0].1),
			"the row doesn't fade: {shown:?}"
		);
		assert_eq!(frames[59], None, "the row stays");

		list.show(&[0, 1, 2, 3, 4], None);
		let frames = list.run("b");
		assert!(
			frames.iter().flatten().any(|(_, opacity)| *opacity < 0.9),
			"the row appears at once"
		);
		assert!(frames[59].is_some_and(|(place, opacity)| place.floor() == 1.0 && opacity > 0.99));
	}

	#[test]
	fn a_row_picked_again_on_its_way_back_turns_around() {
		let mut list = List::new();
		list.show(&[0, 1, 2, 4], Some(3));
		list.run("d");
		let allocator = bumpalo::Bump::new();
		list.show(&[0, 1, 2, 3, 4], None);
		for _ in 0..4 {
			list.engine.advance_clock(MediaTime::from_seconds_f32(1.0 / 60.0));
			list.engine.evaluate(size(), &allocator);
		}
		list.show(&[0, 1, 2, 4], Some(3));
		let frames = list.run("d");
		assert!(frames.iter().all(|frame| frame.is_some_and(|(_, opacity)| opacity > 0.99)));
		assert!(frames[59].is_some_and(|(place, _)| place < 0.5), "the row isn't in the slot");
	}

	#[test]
	fn the_rows_take_the_games_icons_once_they_load() {
		let mut list = List::new();
		let outlines = |list: &mut List| -> usize {
			list.run("a");
			list.engine.render().paths().map(|path| path.segments.len()).sum()
		};
		let before = outlines(&mut list);
		let loaded = icons::defaults().into_iter().map(|(purpose, icon)| {
			let replaced = purpose == icons::ENTITY;
			(purpose, if replaced { icons::own(icons::TOAST_ERROR) } else { icon })
		});
		list.engine.ctx_mut().set_icons(loaded.collect());
		assert_ne!(outlines(&mut list), before);
	}
}
