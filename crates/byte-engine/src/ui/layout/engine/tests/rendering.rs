//! Tests of render order, masks, opacity, edits, and the render revision.

use super::*;

#[test]
fn feathered_layer_mask_propagates_to_descendant_elements_and_text() {
	for clip in [true, false] {
		let mut engine = mount_unit(async move |ctx| {
			let mut frame = ctx.element("frame").container(move |c| {
				c.width(50.into()).height(40.into()).clip(clip).style(
					ConcreteStyle::new()
						.layer(ConcreteLayer::default())
						.layer(ConcreteLayer::default().feather(EdgeFeather::horizontal(4.0)))
						.layer(ConcreteLayer::default().feather(EdgeFeather::vertical(9.0))),
				)
			}).await;
			frame.element("child").container(|c| c.size(10.into())).await;
			frame.element("label").text("Masked", |t| t).await;
		});
		eval100(&mut engine);
		let render = engine.render();
		let mask = |id| {
			render
				.elements()
				.find(|e| e.placement.id == id)
				.map(|e| render.clip_mask(&e.placement))
		};
		let text = render.texts().find(|t| t.placement.id == 3).unwrap();
		let expected = clip.then_some(ClipMask {
			geometry: Geometry::new(Location3::new(0, 0, 0), Size::new(50, 40)),
			feather: EdgeFeather::horizontal(4.0),
			corners: [[0.0, 0.0]; 4],
			corner_exponent: 2.0,
		});
		assert_eq!(mask(1).flatten(), None);
		assert_eq!(mask(2), Some(expected));
		assert_eq!(render.clip_mask(&text.placement), expected);
	}
}

#[test]
fn descendants_clip_to_a_border_with_its_own_width_per_side_and_radius_per_corner() {
	let mut engine = mount_unit(async move |ctx| {
		let mut frame = ctx.element("frame").container(|c| {
			c.width(50.into())
				.height(40.into())
				.corner_radii([12.0, 0.0, 6.0, 30.0])
				.style(ConcreteLayer::default().stroke_sides([2.0, 4.0, 6.0, 8.0]))
		}).await;
		frame.element("child").container(|c| c.size(60.into())).await;
	});
	eval100(&mut engine);
	let render = engine.render();
	let child = render.elements().find(|e| e.placement.id == 2).unwrap();
	let inside = Geometry::new(Location3::new(8, 2, 0), Size::new(38, 32));
	let mask = render.clip_mask(&child.placement).unwrap();
	assert_eq!(child.placement.clip, Some(inside));
	assert_eq!(mask.geometry.size, inside.size);
	let fit: f32 = 40.0 / 42.0;
	let expected = [
		[12.0 * fit - 8.0, 12.0 * fit - 2.0],
		[0.0, 0.0],
		[(6.0 * fit - 4.0).max(0.0), 0.0],
		[30.0 * fit - 8.0, 30.0 * fit - 6.0],
	];
	for (corner, (found, wanted)) in mask.corners.iter().zip(expected).enumerate() {
		assert!((found[0] - wanted[0]).abs() < 1e-4 && (found[1] - wanted[1]).abs() < 1e-4, "corner {corner}");
	}
}

#[test]
fn render_multiplies_nested_and_local_opacity() {
	let mut engine = mount(0, async move |ctx| {
		let mut frame = ctx.element("frame").container(|c| c.size(10.into()).opacity(0.5)).await;
		frame.element("child").container(|c| c.size(10.into()).opacity(0.25)).await;
		let mut root = ctx.element("root").container(|c| c.size(10.into()).clip(false)).await;
		root.element("negative").container(|c| c.size(10.into()).opacity(-1.0)).await;
		root.element("invalid").container(|c| c.size(10.into()).opacity(f32::NAN)).await;
		let mut button = ctx.element("button").container(|c| c.size(100.into()).opacity(0.0).hit_testable(true)).await;
		loop {
			button.on(Events::Actuated).await;
			ctx.with(|hits| *hits += 1).await;
		}
	});
	eval100(&mut engine);
	let render = engine.render();
	let opacity = |id| render.elements().find(|e| e.placement.id == id).unwrap().placement.opacity;
	assert_eq!([opacity(2), opacity(4), opacity(5)], [0.125, 0.0, 1.0]);

	click(&mut engine, UiPoint::zero());
	eval100(&mut engine);
	assert_eq!(*engine.ctx(), 1);
}

#[test]
fn input_asks_for_a_tick_and_an_edit_made_for_it_for_one_more_to_lay_it_out() {
	let mut engine = mount_unit(async move |ctx| {
		let mut button = ctx.element("button").container(|c| c.size(100.into()).hit_testable(true)).await;
		button.on(Events::Actuated).await;
		button.update_container(|c| c.opacity(0.5)).await;
		std::future::pending::<()>().await;
	});
	eval100(&mut engine);
	assert_eq!(engine.next_tick(), None);

	click(&mut engine, UiPoint::zero());
	assert!(engine.next_tick().is_some());
	eval100(&mut engine);
	assert!(engine.next_tick().is_some());
	eval100(&mut engine);
	assert_eq!(engine.next_tick(), None);
}

#[test]
fn updates_that_change_nothing_keep_the_render_revision() {
	let mut engine = mount(0u8, async move |ctx| {
		let mut frame = ctx.element("frame").container(|c| {
			c.size(40.into()).style(ConcreteLayer::default().color(RGBA::new(0.1, 0.2, 0.3, 1.0).into()))
		}).await;
		let mut label = ctx.element("label").text("Hello", |t| t).await;
		let mut wire = ctx.element("wire").curve(|c| {
			c.size(100.into()).line((0.0, 0.0), (10.0, 10.0)).style(ConcreteLayer::default().stroke(2.0))
		}).await;
		let mut picture = ctx.element("picture").image(1, 1, vec![255; 4], |i| i).await;
		loop {
			ctx.render().await;
			match ctx.with(|edit| std::mem::replace(edit, 0)).await {
				1 => {
					frame.update_container(|c| {
						c.width(Sizing::pixels(40)).opacity(1.0).style(ConcreteLayer::default().color(RGBA::new(0.1, 0.2, 0.3, 1.0).into()))
					}).await;
					label.update_text(|t| t.content("Hello").opacity(1.0)).await;
					wire.update_curve(|c| c.clear_segments().line((0.0, 0.0), (10.0, 10.0))).await;
					picture.update_image(|i| i.opacity(1.0)).await;
				}
				2 => label.update_text(|t| t.content("Changed").content("Hello")).await,
				3 => frame.update_container(|c| c.style(ConcreteLayer::default().color(RGBA::new(0.9, 0.2, 0.3, 1.0).into()))).await,
				4 => picture.update_image(|i| i.source(1, 1, vec![255; 4])).await,
				_ => {}
			}
		}
	});
	eval100(&mut engine);
	let first = engine.render().revision();
	for step in [1, 2] {
		*engine.ctx_mut() = step;
		eval100(&mut engine);
		assert_eq!(engine.render().revision(), first, "edit {step}");
	}
}

#[test]
fn text_edits_reach_only_the_focused_field_in_order() {
	let mut engine = mount(Vec::<(&'static str, TextEdit)>::new(), async move |ctx| {
		let mut idle = ctx.element("idle").text_field("", |f| f).await;
		let mut field = ctx.element("field").text_field("Hié", |f| f).await;
		field.request_focus().await;
		loop {
			let (name, event) = utils::r#async::select! {
				event = idle.on_text_edit() => ("idle", event),
				event = field.on_text_edit() => ("field", event),
			};
			ctx.with(move |edits: &mut Vec<_>| edits.push((name, event.edit))).await;
		}
	});
	eval100(&mut engine);
	for ch in "ab".chars() {
		engine.input_character(ch);
	}
	eval100(&mut engine);
	engine.delete_text_backward();
	eval100(&mut engine);
	assert_eq!(*engine.ctx(), [
		("field", TextEdit::Inserted('a')),
		("field", TextEdit::Inserted('b')),
		("field", TextEdit::Deleted('é')),
	]);
}

#[test]
fn app_owned_string_update_changes_later_text_field_render() {
	let mut engine = mount(String::from("a"), async move |ctx| {
		let initial = ctx.with(|s| s.clone()).await;
		let mut field = ctx.element("field").text_field(initial, |f| f).await;
		field.request_focus().await;
		let event = field.on_text_edit().await;
		let updated = ctx.with(|s| { event.edit.apply_to(s); s.clone() }).await;
		field.update_text(|f| f.content(updated)).await;
		field.render().await;
	});
	eval100(&mut engine);
	engine.input_character('b');
	eval_n(&mut engine, Size::new(100, 100), 2);
	assert_eq!(*engine.ctx(), "ab");
	assert_eq!(engine.render().texts().next().unwrap().content, "ab");
}

#[test]
fn removing_an_element_drops_its_subtree_and_ends_components_declared_under_it() {
	#[derive(Default)]
	struct Removal {
		ticks: u32,
		stage: u8,
		ids: Option<(Id, Id, Id)>,
	}
	let allocator = bumpalo::Bump::new();
	let mut engine = mount(Removal::default(), async move |ctx| {
		let mut root = ctx.element("root").container(|c| c).await;
		let mut node = root.element("node").container(|c| c.size(10.into())).await;
		let label = node.element("label").text("node", |t| t).await;
		node.element("ticker").component(async move |ctx| {
			loop {
				ctx.with(|state| state.ticks += 1).await;
				ctx.render().await;
			}
		}).await;
		let keep = root.element("keep").container(|c| c.size(10.into())).await;
		let ids = (node.id(), label.id(), keep.id());
		ctx.with(|state| state.ids = Some(ids)).await;
		loop {
			ctx.render().await;
			match ctx.with(|state| std::mem::replace(&mut state.stage, 0)).await {
				1 => {
					assert!(node.geometry().await.is_some());
					node.remove().await;
					node.remove().await;
					node.update_container(|c| c.opacity(1.0)).await;
					ctx.render().await;
					assert!(node.geometry().await.is_none());
				}
				2 => {
					let again = root.element("node").container(|c| c.size(10.into())).await;
					assert_eq!(again.id(), node.id());
				}
				_ => {}
			}
		}
	});
	let frames = |engine: &mut Engine<Removal>, count: usize| {
		for _ in 1..count {
			engine.evaluate(Size::new(100, 100), &allocator);
		}
		engine.evaluate(Size::new(100, 100), &allocator).elements.iter().map(|e| e.id).collect::<Vec<_>>()
	};

	let snapshot = frames(&mut engine, 3);
	let (node, label, keep) = engine.ctx().ids.unwrap();
	assert!(snapshot.contains(&node) && snapshot.contains(&label) && snapshot.contains(&keep));
	assert!(engine.ctx().ticks > 0);

	engine.ctx_mut().stage = 1;
	let snapshot = frames(&mut engine, 2);
	assert!(!snapshot.contains(&node) && !snapshot.contains(&label) && snapshot.contains(&keep));
	let closed = engine.ctx().ticks;
	frames(&mut engine, 3);
	assert_eq!(engine.ctx().ticks, closed);

	engine.ctx_mut().stage = 2;
	assert!(frames(&mut engine, 2).contains(&node));
}

/// A vertical text is as narrow as its widest character and as tall as its characters stacked, and never wraps.
#[test]
fn a_vertical_text_takes_a_column_of_its_characters() {
	let mut engine = mount_unit(async move |ctx| {
		let mut row = ctx.element("row").container(|c| c.width(80.into()).height(90.into()).flow(flow::row)).await;
		row.element("m").text("m", |t| t.font_size(10.0)).await;
		row.element("stack").text("Giz\nmo", |t| t.font_size(10.0).vertical(true).wrap(true)).await;
	});
	eval100(&mut engine);
	let render = engine.render();
	let [m, stack] = render.texts().collect::<Vec<_>>()[..] else { panic!("two texts") };
	assert_eq!(stack.placement.size, Size::new(m.placement.size.x(), 50.0));
	assert_eq!((stack.vertical, stack.wrap), (true, None));
}

#[test]
fn update_curve_repaints_segments_without_replaying_placement() {
	let mut engine = mount(false, async move |ctx| {
		let mut root = ctx.element("root").container(|c| c).await;
		let mut wire = root.element("wire").curve(|c| {
			c.size(100.into()).line((0.0, 0.0), (10.0, 10.0)).style(ConcreteLayer::default().stroke(2.0))
		}).await;
		loop {
			ctx.render().await;
			if ctx.with(|reroute| std::mem::replace(reroute, false)).await {
				wire.update_curve(|c| c.clear_segments().cubic((0.0, 0.0), (5.0, 0.0), (5.0, 10.0), (10.0, 10.0))).await;
			}
		}
	});
	eval100(&mut engine);
	let first = engine.render().revision();
	assert!(matches!(engine.render().curves().next().unwrap().segments.as_slice(), [CurveSegment::Line { .. }]));
	let placement = engine.core.tree.revisions.placement;

	*engine.ctx_mut() = true;
	eval100(&mut engine);
	let render = engine.render();
	assert_ne!(render.revision(), first);
	assert!(matches!(render.curves().next().unwrap().segments.as_slice(), [CurveSegment::Cubic { .. }]));
	assert_eq!(engine.core.tree.revisions.placement, placement);
}

#[test]
fn a_zoomed_rounded_clip_masks_its_children_with_scaled_corners() {
	let mut engine = mount_unit(async move |ctx| {
		let mut card = ctx
			.element("zoom")
			.container(|c| c.transform(Transform::identity().origin(UiPoint::zero()).scale(2.0)))
			.await
			.element("card")
			.container(|c| c.size(40.into()).corner_radius(6.0).style(ConcreteLayer::default().stroke(1.0)))
			.await;
		card.element("child").container(|c| c.size(10.into())).await;
	});
	eval(&mut engine, Size::new(200, 200));
	let render = engine.render();
	let mask = render.clip_mask(&render.elements().last().unwrap().placement).unwrap();
	assert_eq!(mask.corners, [[10.0, 10.0]; 4]);
	assert_eq!(mask.geometry.position.x(), 2.0);
}
