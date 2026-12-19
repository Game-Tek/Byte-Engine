//! Tests of mounted scopes, component lifetimes, and task wakes.

use super::*;

#[derive(Default)]
struct ScopeCounters {
	ticks: [u32; 2],
	open: [bool; 2],
}

fn counting_scope(scope: usize) -> impl AsyncFnOnce(&mut EvaluationContext<ScopeCounters>) + 'static {
	async move |ctx| {
		ctx.element("body").container(|c| c).await;
		ctx.element("ticker").component(async move |ctx| {
			loop {
				ctx.with(|counters| counters.ticks[scope] += 1).await;
				ctx.render().await;
			}
		}).await;
		while ctx.with(|counters| counters.open[scope]).await {
			ctx.render().await;
		}
	}
}

#[test]
fn removing_a_mounted_scope_ends_the_components_spawned_inside_it() {
	let mut engine = mount(ScopeCounters { ticks: [0; 2], open: [true, false] }, async move |ctx| {
		let mut root = ctx.element("root").container(|c| c).await;
		loop {
			if ctx.with(|c| c.open[0]).await {
				root.element("menu").mount(counting_scope(0)).await;
			} else {
				ctx.render().await;
			}
		}
	});
	eval_n(&mut engine, Size::new(100, 100), 3);
	assert!(engine.ctx().ticks[0] > 0);
	engine.ctx_mut().open[0] = false;
	eval_n(&mut engine, Size::new(100, 100), 2);
	let closed = engine.ctx().ticks[0];
	eval_n(&mut engine, Size::new(100, 100), 3);
	assert_eq!(engine.ctx().ticks[0], closed);

	engine.ctx_mut().open[0] = true;
	eval_n(&mut engine, Size::new(100, 100), 3);
	assert!(engine.ctx().ticks[0] > closed);
}

#[test]
fn removing_a_mounted_scope_keeps_tasks_of_a_live_scope_with_the_same_path() {
	let mut engine = mount(ScopeCounters { ticks: [0; 2], open: [true, true] }, async move |ctx| {
		let mut root = ctx.element("root").container(|c| c).await;
		let mut first = root.element("toast").mount(counting_scope(0));
		utils::r#async::select_biased! {
			_ = first => {},
			_ = ctx.render() => {},
		}
		let mut second = root.element("toast").mount(counting_scope(1));
		loop {
			utils::r#async::select_biased! {
				_ = first => {},
				_ = second => {},
				_ = ctx.render() => {},
			}
		}
	});
	eval_n(&mut engine, Size::new(100, 100), 3);
	assert!(engine.ctx().ticks[0] > 0 && engine.ctx().ticks[1] > 0);
	engine.ctx_mut().open[0] = false;
	eval_n(&mut engine, Size::new(100, 100), 2);
	let (first_closed, second_closed) = (engine.ctx().ticks[0], engine.ctx().ticks[1]);
	eval_n(&mut engine, Size::new(100, 100), 3);
	assert_eq!(engine.ctx().ticks[0], first_closed);
	assert!(engine.ctx().ticks[1] > second_closed);
}

#[test]
fn context_pointer_updates_across_render_await_frames() {
	let mut engine = mount(Vec::new(), async move |ctx| {
		for _ in 0..2 {
			let value = ctx.pointer().await;
			ctx.with(|observed| observed.push(value)).await;
			ctx.render().await;
		}
	});
	engine.pointer_moved(UiPoint::new(-1.0, -1.0));
	eval100(&mut engine);
	engine.pointer_pressed(UiPoint::new(0.75, 0.5));
	eval100(&mut engine);
	assert_eq!(*engine.ctx(), [
		PointerState { position: UiPoint::new(0.0, 100.0), pressed: false },
		PointerState { position: UiPoint::new(87.5, 25.0), pressed: true },
	]);
}

#[test]
fn scroll_event_bubbles_from_hovered_child_to_parent() {
	let mut engine = mount(None, async move |ctx| {
		let mut parent = ctx.element("parent").container(|c| c).await;
		parent.element("child").container(|c| c.hit_testable(true)).await;
		let value = parent.on(Events::Scrolled).await.delta;
		ctx.with(|received| *received = value).await;
	});
	eval100(&mut engine);
	engine.pointer_moved(UiPoint::zero());
	engine.update_scroll_state(UiVector::new(0.0, -1.0));
	eval100(&mut engine);
	assert_eq!(*engine.ctx(), Some(UiVector::new(0.0, -1.0)));
}

#[test]
fn nested_retained_components_attach_under_declaring_element_with_stable_ids() {
	let allocator = bumpalo::Bump::new();
	let mut engine = mount_unit(async move |ctx| {
		let mut frame = ctx.element("frame").container(|c| c.flow(flow::column)).await;
		frame.element("child").component(async move |ctx| {
			ctx.element("button").container(|c| c.size(20.into())).await;
		}).await;
	});
	let first_ids: Vec<_> = engine.evaluate(Size::new(100, 100), &allocator).elements.iter().map(|e| e.id).collect();
	assert_eq!(first_ids.len(), 2);
	assert!(engine.core.tree.ancestors(first_ids[1]).eq([first_ids[1], first_ids[0]]));

	let second_ids: Vec<_> = engine.evaluate(Size::new(100, 100), &allocator).elements.iter().map(|e| e.id).collect();
	assert_eq!(second_ids, first_ids);
	assert!(engine.core.tree.ancestors(first_ids[1]).eq([first_ids[1], first_ids[0]]));
}

#[test]
fn formatted_and_owned_names_key_the_same_element() {
	let mut engine = mount(None, async move |ctx| {
		let node = 7;
		let formatted = ctx.element(format_args!("node-{node}")).container(|c| c).await.id();
		ctx.render().await;
		let owned = ctx.element(format!("node-{node}")).container(|c| c).await.id();
		ctx.with(|ids| *ids = Some((formatted, owned))).await;
	});
	eval_n(&mut engine, Size::new(100, 100), 2);
	let (formatted, owned) = engine.ctx().unwrap();
	assert_eq!(formatted, owned);
}

#[test]
fn retained_hits_and_render_clones_keep_their_geometry_after_resize() {
	let mut engine = mount_unit(async move |ctx| {
		ctx.element("root").container(|c| c.size(Sizing::Relative(1, 1)).hit_testable(true)).await;
	});
	eval100(&mut engine);
	let first_render = engine.render().clone();
	let root = engine.hit(UiPoint::zero()).unwrap();
	assert_eq!(engine.hit(UiPoint::new(2.0, -2.0)), None);
	eval(&mut engine, Size::new(200, 200));
	assert_eq!(engine.hit(UiPoint::new(0.5, -0.5)), Some(root));
	assert_eq!(engine.render().elements().next().unwrap().placement.size, Size::new(200, 200));
	assert_eq!(first_render.elements().next().unwrap().placement.size, Size::new(100, 100));
}

#[test]
fn a_task_waking_during_its_poll_completes_in_the_same_evaluation() {
	let allocator = bumpalo::Bump::new();
	let mut engine = mount_unit(async move |ctx| {
		let mut waiting = true;
		std::future::poll_fn(move |cx| {
			if std::mem::take(&mut waiting) {
				cx.waker().wake_by_ref();
				cx.waker().wake_by_ref();
				Poll::Pending
			} else {
				Poll::Ready(())
			}
		}).await;
		ctx.element("ready").container(|c| c.size(20.into())).await;
	});
	let snapshot = engine.evaluate(Size::new(100, 100), &allocator);
	assert_eq!((snapshot.elements.len(), snapshot.elements[0].size), (1, Size::new(20, 20)));
}

#[test]
fn mounted_scope_cleanup_follows_ownership_after_reparenting() {
	let allocator = bumpalo::Bump::new();
	let mut engine = mount_unit(async move |ctx| {
		let mut root = ctx.element("root").container(|c| c).await;
		let destination = root.element("destination").container(|c| c).await.id();
		root.element("scope").mount(async move |ctx| {
			let mut child = ctx.element("child").container(|c| c).await;
			child.reparent(destination).await;
			child.element("grandchild").container(|c| c).await;
			ctx.render().await;
		}).await;
		root.element("replacement").container(|c| c.size(15.into())).await;
	});
	let first = engine.evaluate(Size::new(100, 100), &allocator);
	assert_eq!(first.elements.len(), 4);
	let survivors = [first.elements[0].id, first.elements[1].id];
	let second = engine.evaluate(Size::new(100, 100), &allocator);
	assert_eq!((second.elements.len(), [second.elements[0].id, second.elements[1].id], second.elements[2].size), (3, survivors, Size::new(15, 15)));
	let replacement = second.elements[2].id;
	let tree = &engine.core.tree;
	let children: Vec<_> = tree.children[tree.element_indices[&survivors[0]]].iter().map(|&c| tree.elements[c].id).collect();
	assert_eq!(children, [survivors[1], replacement]);
	assert!(tree.ancestors(survivors[1]).eq([survivors[1], survivors[0]]));
}

#[test]
fn clipping_decides_where_descendants_draw_and_hit() {
	let root_box = Geometry::new(Location3::new(0, 0, 0), Size::new(100, 100));
	let parent_box = Geometry::new(Location3::new(0, 0, 1), Size::new(50, 50));
	for (clip, absolute, x, drawn) in [
		(true, false, 70, None),
		(true, false, 35, Some(Some(parent_box))),
		(false, false, 70, Some(Some(root_box))),
		(true, true, 70, Some(None)),
	] {
		let mut engine = mount_unit(async move |ctx| {
			let mut root = ctx.element("root").container(|c| c).await;
			let mut parent = root.element("parent").container(move |c| c.size(50.into()).clip(clip)).await;
			parent.element("child").container(move |c| {
				let c = c.size(20.into()).absolute_position(x, 10).hit_testable(true);
				if absolute { c.depth(Depth::absolute(1)) } else { c }
			}).await;
		});
		eval100(&mut engine);
		let hit = engine.hit(UiPoint::new(0.5, 0.7)).is_some();
		let child = engine.render().elements().find(|e| e.placement.position.x() == x as f32);
		assert_eq!(child.map(|c| c.placement.clip), drawn, "clip {clip}, abs {absolute}, x {x}");
		assert_eq!(hit, x == 70 && drawn.is_some(), "clip {clip}, abs {absolute}, x {x}");
	}
}
