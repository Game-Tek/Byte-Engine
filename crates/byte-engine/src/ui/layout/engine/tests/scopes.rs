//! Tests of mounted scopes, component lifetimes, and task wakes.

use super::*;

/// Mounts a scope that spawns a component counting the frames it runs in `ticks[scope]`, until `open[scope]` clears.
pub(super) fn counting_scope(scope: usize) -> impl AsyncFnOnce(&mut EvaluationContext<ScopeCounters>) + 'static {
	async move |ctx| {
		ctx.element("body").container(|c| c).await;
		ctx.element("ticker")
			.component(async move |ctx| {
				loop {
					ctx.with(|counters| counters.ticks[scope] += 1).await;
					ctx.render().await;
				}
			})
			.await;
		while ctx.with(|counters| counters.open[scope]).await {
			ctx.render().await;
		}
	}
}

#[test]
pub(super) fn removing_a_mounted_scope_ends_the_components_spawned_inside_it() {
	let allocator = bumpalo::Bump::new();
	let mut engine = Engine::with_context(ScopeCounters::default());
	engine.ctx_mut().open[0] = true;
	engine.mount(async move |ctx| {
		let mut root = ctx.element("root").container(|c| c).await;
		loop {
			if ctx.with(|counters| counters.open[0]).await {
				root.element("menu").mount(counting_scope(0)).await;
			} else {
				ctx.render().await;
			}
		}
	});
	let frames = |engine: &mut Engine<ScopeCounters>, count: usize| {
		for _ in 0..count {
			engine.evaluate(Size::new(100, 100), &allocator);
		}
	};

	frames(&mut engine, 3);
	assert!(engine.ctx().ticks[0] > 0);
	engine.ctx_mut().open[0] = false;
	frames(&mut engine, 2);
	let closed = engine.ctx().ticks[0];
	frames(&mut engine, 3);
	assert_eq!(
		engine.ctx().ticks[0],
		closed,
		"A component kept running after its scope was removed."
	);

	// Reopening spawns a fresh component that runs again.
	engine.ctx_mut().open[0] = true;
	frames(&mut engine, 3);
	assert!(engine.ctx().ticks[0] > closed);
}

#[test]
pub(super) fn removing_a_mounted_scope_keeps_tasks_of_a_live_scope_with_the_same_path() {
	let allocator = bumpalo::Bump::new();
	let mut engine = Engine::with_context(ScopeCounters::default());
	engine.ctx_mut().open[0] = true;
	engine.ctx_mut().open[1] = true;
	engine.mount(async move |ctx| {
		let mut root = ctx.element("root").container(|c| c).await;
		let mut first = root.element("toast").mount(counting_scope(0));
		utils::r#async::select_biased! {
			_ = first => {},
			_ = ctx.render() => {},
		}
		// Declared on a later frame under the same parent and name, so its path repeats the first's.
		let mut second = root.element("toast").mount(counting_scope(1));
		loop {
			utils::r#async::select_biased! {
				_ = first => {},
				_ = second => {},
				_ = ctx.render() => {},
			}
		}
	});
	let frames = |engine: &mut Engine<ScopeCounters>, count: usize| {
		for _ in 0..count {
			engine.evaluate(Size::new(100, 100), &allocator);
		}
	};

	frames(&mut engine, 3);
	assert!(engine.ctx().ticks[0] > 0 && engine.ctx().ticks[1] > 0);
	engine.ctx_mut().open[0] = false;
	frames(&mut engine, 2);
	let (first_closed, second_closed) = (engine.ctx().ticks[0], engine.ctx().ticks[1]);
	frames(&mut engine, 3);
	assert_eq!(engine.ctx().ticks[0], first_closed);
	assert!(
		engine.ctx().ticks[1] > second_closed,
		"Removing one scope ended a live scope's component."
	);
}

#[test]
pub(super) fn context_pointer_updates_across_render_await_frames() {
	let frame_allocator = bumpalo::Bump::new();
	let mut engine = Engine::with_context(Vec::new());

	engine.mount(async move |ctx| {
		let value = ctx.pointer().await;
		ctx.with(|observed| observed.push(value)).await;
		ctx.render().await;
		let value = ctx.pointer().await;
		ctx.with(|observed| observed.push(value)).await;
	});

	engine.pointer_moved(UiPoint::new(-1.0, -1.0));
	let _ = engine.evaluate(Size::new(100, 100), &frame_allocator);
	engine.pointer_pressed(UiPoint::new(0.75, 0.5));
	engine.evaluate(Size::new(100, 100), &frame_allocator);

	assert_eq!(
		*engine.ctx(),
		vec![
			PointerState {
				position: UiPoint::new(0.0, 100.0),
				pressed: false,
			},
			PointerState {
				position: UiPoint::new(87.5, 25.0),
				pressed: true,
			},
		]
	);
}

#[test]
pub(super) fn scroll_event_bubbles_from_hovered_child_to_parent() {
	let frame_allocator = bumpalo::Bump::new();
	let mut engine = Engine::with_context(None);

	engine.mount(async move |ctx| {
		let mut parent = ctx.element("parent").container(|c| c).await;
		parent.element("child").container(|c| c.hit_testable(true)).await;
		let event = parent.on(Events::Scrolled).await;
		let value = event.delta;
		ctx.with(|received| *received = value).await;
	});

	let _ = engine.evaluate(Size::new(100, 100), &frame_allocator);
	engine.pointer_moved(UiPoint::zero());
	engine.update_scroll_state(UiVector::new(0.0, -1.0));
	engine.evaluate(Size::new(100, 100), &frame_allocator);

	assert_eq!(*engine.ctx(), Some(UiVector::new(0.0, -1.0)));
}

#[test]
pub(super) fn nested_retained_components_attach_under_declaring_element_with_stable_ids() {
	let frame_allocator = bumpalo::Bump::new();
	let mut engine = Engine::new();

	engine.mount(async move |ctx| {
		let mut frame = ctx.element("frame").container(|c| c.flow(flow::column)).await;
		frame
			.element("child")
			.component(async move |ctx| {
				ctx.element("button").container(|c| c.size(20.into())).await;
			})
			.await;
	});

	let first = engine.evaluate(Size::new(100, 100), &frame_allocator);
	let first_ids = first.elements.iter().map(|element| element.id).collect::<Vec<_>>();
	assert_eq!(first_ids.len(), 2);
	assert!(engine.core.tree.ancestors(first_ids[1]).eq([first_ids[1], first_ids[0]]));

	let second = engine.evaluate(Size::new(100, 100), &frame_allocator);
	let second_ids = second.elements.iter().map(|element| element.id).collect::<Vec<_>>();

	assert_eq!(second_ids, first_ids);
	assert!(engine.core.tree.ancestors(first_ids[1]).eq([first_ids[1], first_ids[0]]));
}

#[test]
pub(super) fn formatted_and_owned_names_key_the_same_element() {
	let frame_allocator = bumpalo::Bump::new();
	let mut engine = Engine::with_context(None);

	engine.mount(async move |ctx| {
		let node = 7;
		let formatted = ctx.element(format_args!("node-{node}")).container(|c| c).await.id();
		ctx.render().await;
		let owned = ctx.element(format!("node-{node}")).container(|c| c).await.id();
		ctx.with(|ids| *ids = Some((formatted, owned))).await;
	});
	for _ in 0..2 {
		engine.evaluate(Size::new(100, 100), &frame_allocator);
	}

	let (formatted, owned) = engine.ctx().expect("The component did not declare both keys.");
	assert_eq!(formatted, owned);
}

#[test]
pub(super) fn retained_hits_and_render_clones_keep_their_geometry_after_resize() {
	let allocator = bumpalo::Bump::new();
	let mut engine = Engine::new();
	engine.mount(async move |ctx| {
		ctx.element("root")
			.container(|c| c.size(Sizing::Relative(1, 1)).hit_testable(true))
			.await;
	});
	engine.evaluate(Size::new(100, 100), &allocator);
	let first_render = engine.render().clone();
	let root = engine.hit(UiPoint::zero()).unwrap();
	assert_eq!(engine.hit(UiPoint::new(2.0, -2.0)), None);
	engine.evaluate(Size::new(200, 200), &allocator);
	assert_eq!(engine.hit(UiPoint::new(0.5, -0.5)), Some(root));
	assert_eq!(engine.render().elements().next().unwrap().placement.size, Size::new(200, 200));
	// A render the host cloned belongs to the host, so a later frame leaves it as it was.
	assert_eq!(first_render.elements().next().unwrap().placement.size, Size::new(100, 100));
}

#[test]
pub(super) fn a_task_waking_during_its_poll_completes_in_the_same_evaluation() {
	let allocator = bumpalo::Bump::new();
	let mut engine = Engine::new();
	engine.mount(async move |ctx| {
		let mut waiting = true;
		std::future::poll_fn(move |cx| {
			if std::mem::take(&mut waiting) {
				cx.waker().wake_by_ref();
				cx.waker().wake_by_ref();
				Poll::Pending
			} else {
				Poll::Ready(())
			}
		})
		.await;
		ctx.element("ready").container(|c| c.size(20.into())).await;
	});
	let snapshot = engine.evaluate(Size::new(100, 100), &allocator);
	assert_eq!(snapshot.elements.len(), 1);
	assert_eq!(snapshot.elements[0].size, Size::new(20, 20));
}

#[test]
pub(super) fn mounted_scope_cleanup_follows_ownership_after_reparenting() {
	let allocator = bumpalo::Bump::new();
	let mut engine = Engine::new();
	engine.mount(async move |ctx| {
		let mut root = ctx.element("root").container(|c| c).await;
		let destination = root.element("destination").container(|c| c).await.id();
		root.element("scope")
			.mount(async move |ctx| {
				let mut child = ctx.element("child").container(|c| c).await;
				child.reparent(destination).await;
				child.element("grandchild").container(|c| c).await;
				ctx.render().await;
			})
			.await;
		root.element("replacement").container(|c| c.size(15.into())).await;
	});
	let first = engine.evaluate(Size::new(100, 100), &allocator);
	assert_eq!(first.elements.len(), 4);
	let survivors = [first.elements[0].id, first.elements[1].id];
	let second = engine.evaluate(Size::new(100, 100), &allocator);
	assert_eq!(second.elements.len(), 3);
	assert_eq!([second.elements[0].id, second.elements[1].id], survivors);
	assert_eq!(second.elements[2].size, Size::new(15, 15));
	let replacement = second.elements[2].id;
	let tree = &engine.core.tree;
	let children = tree.children[tree.element_indices[&survivors[0]]]
		.iter()
		.map(|&child| tree.elements[child].id)
		.collect::<Vec<_>>();
	assert_eq!(children, [survivors[1], replacement]);
	assert!(tree.ancestors(survivors[1]).eq([survivors[1], survivors[0]]));
}

/// A container clips what its descendants draw and where they hit to its box, unless it sets `clip(false)`; a
/// container at an absolute depth escapes every ancestor's clip.
#[test]
pub(super) fn clipping_decides_where_descendants_draw_and_hit() {
	let frame_allocator = bumpalo::Bump::new();
	let root_box = Geometry::new(Location3::new(0, 0, 0), Size::new(100, 100));
	let parent_box = Geometry::new(Location3::new(0, 0, 1), Size::new(50, 50));
	// Whether the parent clips, whether the child is at an absolute depth, the child's x, and the clip it draws
	// with, or `None` when it doesn't draw. A child at x 70 is hit at (75, 15) only when it draws unclipped.
	for (clip, absolute, x, drawn) in [
		(true, false, 70, None),
		(true, false, 35, Some(Some(parent_box))),
		(false, false, 70, Some(Some(root_box))),
		(true, true, 70, Some(None)),
	] {
		let mut engine = Engine::new();
		engine.mount(async move |ctx| {
			let mut root = ctx.element("root").container(|c| c).await;
			let mut parent = root.element("parent").container(move |c| c.size(50.into()).clip(clip)).await;
			parent
				.element("child")
				.container(move |c| {
					let c = c.size(20.into()).absolute_position(x, 10).hit_testable(true);
					if absolute { c.depth(Depth::absolute(1)) } else { c }
				})
				.await;
		});
		engine.evaluate(Size::new(100, 100), &frame_allocator);
		let hit = engine.hit(UiPoint::new(0.5, 0.7)).is_some();
		let render = engine.render();
		let child = render.elements().find(|element| element.placement.position.x() == x as f32);
		let case = format!("clip {clip}, absolute {absolute}, x {x}");
		assert_eq!(child.map(|child| child.placement.clip), drawn, "{case}");
		assert_eq!(hit, x == 70 && drawn.is_some(), "{case}");
	}
}
