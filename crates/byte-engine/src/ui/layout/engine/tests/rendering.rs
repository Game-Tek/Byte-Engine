//! Tests of render order, masks, opacity, edits, and the render revision.

use super::*;

/// The first layer with a feather masks a clipping container's descendants, text included, but not the container.
#[test]
pub(super) fn feathered_layer_mask_propagates_to_descendant_elements_and_text() {
	let frame_allocator = bumpalo::Bump::new();
	for clip in [true, false] {
		let mut engine = Engine::new();
		engine.mount(async move |ctx| {
			let mut frame = ctx
				.element("frame")
				.container(move |c| {
					c.width(50.into()).height(40.into()).clip(clip).style(
						ConcreteStyle::new()
							.layer(ConcreteLayer::default())
							.layer(ConcreteLayer::default().feather(EdgeFeather::horizontal(4.0)))
							.layer(ConcreteLayer::default().feather(EdgeFeather::vertical(9.0))),
					)
				})
				.await;
			frame.element("child").container(|c| c.size(10.into())).await;
			frame.element("label").text("Masked", |t| t).await;
		});

		engine.evaluate(Size::new(100, 100), &frame_allocator);
		let render = engine.render();
		let mask = |id| {
			render
				.elements()
				.find(|element| element.placement.id == id)
				.map(|e| e.placement.clip_mask)
		};
		let text = render.texts().find(|text| text.placement.id == 3).expect("the label draws");
		let expected = clip.then_some(ClipMask {
			geometry: Geometry::new(Location3::new(0, 0, 0), Size::new(50, 40)),
			feather: EdgeFeather::horizontal(4.0),
			corners: [[0.0, 0.0]; 4],
			corner_exponent: 2.0,
		});

		assert_eq!(mask(1).flatten(), None);
		assert_eq!(mask(2), Some(expected));
		assert_eq!(text.placement.clip_mask, expected);
	}
}

#[test]
pub(super) fn descendants_clip_to_a_border_with_its_own_width_per_side_and_radius_per_corner() {
	let frame_allocator = bumpalo::Bump::new();
	let mut engine = Engine::new();

	engine.mount(async move |ctx| {
		let mut frame = ctx
			.element("frame")
			.container(|c| {
				c.width(50.into())
					.height(40.into())
					.corner_radii([12.0, 0.0, 6.0, 30.0])
					.style(ConcreteLayer::default().stroke_sides([2.0, 4.0, 6.0, 8.0]))
			})
			.await;
		frame.element("child").container(|c| c.size(60.into())).await;
	});

	engine.evaluate(Size::new(100, 100), &frame_allocator);
	let render = engine.render();
	let child = render
		.elements()
		.find(|element| element.placement.id == 2)
		.expect("expected test value");
	// In by 8 on the left, 2 on top, 4 on the right, and 6 on the bottom.
	let inside = Geometry::new(Location3::new(8, 2, 0), Size::new(38, 32));
	let mask = child.placement.clip_mask.expect("expected test value");

	assert_eq!(child.placement.clip, Some(inside));
	assert_eq!(mask.geometry.size, inside.size);
	// The left side's radii add up to 42 against a height of 40, so all four first scale by 40 / 42.
	let fit: f32 = 40.0 / 42.0;
	let expected = [
		[12.0 * fit - 8.0, 12.0 * fit - 2.0],
		[0.0, 0.0],
		[(6.0 * fit - 4.0).max(0.0), 0.0],
		[30.0 * fit - 8.0, 30.0 * fit - 6.0],
	];
	for (corner, (found, wanted)) in mask.corners.iter().zip(expected).enumerate() {
		assert!(
			(found[0] - wanted[0]).abs() < 1e-4 && (found[1] - wanted[1]).abs() < 1e-4,
			"corner {corner}: expected {wanted:?}, found {found:?}"
		);
	}
}

/// Opacity multiplies down the tree, clamps to between 0 and 1 with NaN as 1, and leaves hit testing alone.
#[test]
pub(super) fn render_multiplies_nested_and_local_opacity() {
	let frame_allocator = bumpalo::Bump::new();
	let mut engine = Engine::with_context(0);

	engine.mount(async move |ctx| {
		let mut frame = ctx.element("frame").container(|c| c.size(10.into()).opacity(0.5)).await;
		frame.element("child").container(|c| c.size(10.into()).opacity(0.25)).await;
		let mut root = ctx.element("root").container(|c| c.size(10.into()).clip(false)).await;
		root.element("negative").container(|c| c.size(10.into()).opacity(-1.0)).await;
		root.element("invalid")
			.container(|c| c.size(10.into()).opacity(f32::NAN))
			.await;
		let mut button = ctx
			.element("button")
			.container(|c| c.size(100.into()).opacity(0.0).hit_testable(true))
			.await;
		loop {
			button.on(Events::Actuated).await;
			ctx.with(|hits| *hits += 1).await;
		}
	});

	let _ = engine.evaluate(Size::new(100, 100), &frame_allocator);
	let render = engine.render();
	let opacity = |id| {
		render
			.elements()
			.find(|element| element.placement.id == id)
			.expect("the element draws")
			.placement
			.opacity
	};
	assert_eq!([opacity(2), opacity(4), opacity(5)], [0.125, 0.0, 1.0]);

	engine.pointer_pressed(UiPoint::new(0.0, 0.0));
	engine.pointer_released(UiPoint::new(0.0, 0.0));
	engine.evaluate(Size::new(100, 100), &frame_allocator);
	assert_eq!(*engine.ctx(), 1);
}

#[test]
pub(super) fn input_asks_for_a_tick_and_an_edit_made_for_it_for_one_more_to_lay_it_out() {
	let allocator = bumpalo::Bump::new();
	let size = Size::new(100, 100);
	let mut engine = Engine::new();
	engine.mount(async move |ctx| {
		let mut button = ctx
			.element("button")
			.container(|c| c.size(100.into()).hit_testable(true))
			.await;
		button.on(Events::Actuated).await;
		button.update_container(|c| c.opacity(0.5)).await;
		std::future::pending::<()>().await;
	});
	engine.evaluate(size, &allocator);
	assert_eq!(engine.next_tick(), None, "An idle interface asked for a tick.");

	engine.pointer_pressed(UiPoint::new(0.0, 0.0));
	engine.pointer_released(UiPoint::new(0.0, 0.0));
	assert!(engine.next_tick().is_some(), "A click didn't ask for a tick.");
	engine.evaluate(size, &allocator);
	assert!(
		engine.next_tick().is_some(),
		"The edit the click's handler made after the layout didn't ask for a tick to lay it out."
	);
	engine.evaluate(size, &allocator);
	assert_eq!(
		engine.next_tick(),
		None,
		"The interface didn't go idle once the edit was laid out."
	);
}

/// Mounts a container, text, curve, and image, and applies the edit selected by `edit` on every frame.
pub(super) fn mount_edited_elements(engine: &mut Engine<u8>) {
	engine.mount(async move |ctx| {
		let mut frame = ctx
			.element("frame")
			.container(|c| {
				c.size(40.into())
					.style(ConcreteLayer::default().color(RGBA::new(0.1, 0.2, 0.3, 1.0).into()))
			})
			.await;
		let mut label = ctx.element("label").text("Hello", |t| t).await;
		let mut wire = ctx
			.element("wire")
			.curve(|c| {
				c.size(100.into())
					.line((0.0, 0.0), (10.0, 10.0))
					.style(ConcreteLayer::default().stroke(2.0))
			})
			.await;
		let mut picture = ctx.element("picture").image(1, 1, vec![255; 4], |i| i).await;
		loop {
			ctx.render().await;
			match ctx.with(|edit| std::mem::replace(edit, 0)).await {
				// Write the values already present.
				1 => {
					frame
						.update_container(|c| {
							c.width(Sizing::pixels(40))
								.opacity(1.0)
								.style(ConcreteLayer::default().color(RGBA::new(0.1, 0.2, 0.3, 1.0).into()))
						})
						.await;
					label.update_text(|t| t.content("Hello").opacity(1.0)).await;
					wire.update_curve(|c| c.clear_segments().line((0.0, 0.0), (10.0, 10.0))).await;
					picture.update_image(|i| i.opacity(1.0)).await;
				}
				// Change a value and restore it within the same edit.
				2 => {
					label.update_text(|t| t.content("Changed").content("Hello")).await;
				}
				3 => {
					frame
						.update_container(|c| c.style(ConcreteLayer::default().color(RGBA::new(0.9, 0.2, 0.3, 1.0).into())))
						.await;
				}
				4 => {
					picture.update_image(|i| i.source(1, 1, vec![255; 4])).await;
				}
				_ => {}
			}
		}
	});
}

#[test]
pub(super) fn updates_that_change_nothing_keep_the_render_revision() {
	let allocator = bumpalo::Bump::new();
	let mut engine = Engine::with_context(0);
	mount_edited_elements(&mut engine);
	engine.evaluate(Size::new(100, 100), &allocator);
	let first = engine.render().revision();

	for step in [1, 2] {
		*engine.ctx_mut() = step;
		engine.evaluate(Size::new(100, 100), &allocator);
		assert_eq!(engine.render().revision(), first, "Edit {step} changed the render revision.");
	}
}

/// Typed characters and deletions reach only the focused text field, in the order they arrived; a deletion carries
/// the field's last character.
#[test]
pub(super) fn text_edits_reach_only_the_focused_field_in_order() {
	let frame_allocator = bumpalo::Bump::new();
	let mut engine = Engine::with_context(Vec::<(&'static str, TextEdit)>::new());

	engine.mount(async move |ctx| {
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

	let _ = engine.evaluate(Size::new(100, 100), &frame_allocator);
	for character in "ab".chars() {
		engine.input_character(character);
	}
	engine.evaluate(Size::new(100, 100), &frame_allocator);
	engine.delete_text_backward();
	engine.evaluate(Size::new(100, 100), &frame_allocator);

	assert_eq!(
		*engine.ctx(),
		[
			("field", TextEdit::Inserted('a')),
			("field", TextEdit::Inserted('b')),
			("field", TextEdit::Deleted('é'))
		]
	);
}

#[test]
pub(super) fn app_owned_string_update_changes_later_text_field_render() {
	let frame_allocator = bumpalo::Bump::new();
	let mut engine = Engine::with_context(String::from("a"));

	engine.mount(async move |ctx| {
		let initial = ctx.with(|content| content.clone()).await;
		let mut field = ctx.element("field").text_field(initial, |f| f).await;
		field.request_focus().await;
		let event = field.on_text_edit().await;
		let updated = ctx
			.with(|content| {
				event.edit.apply_to(content);
				content.clone()
			})
			.await;
		field.update_text(|f| f.content(updated)).await;
		field.render().await;
	});

	let _ = engine.evaluate(Size::new(100, 100), &frame_allocator);
	engine.input_character('b');
	engine.evaluate(Size::new(100, 100), &frame_allocator);
	engine.evaluate(Size::new(100, 100), &frame_allocator);
	let content = engine.ctx().clone();
	let render = engine.render();
	let text = render.texts().next().expect("expected test value");

	assert_eq!(content, "ab");
	assert_eq!(text.content, "ab");
}

#[test]
pub(super) fn removing_an_element_drops_its_subtree_and_ends_components_declared_under_it() {
	let allocator = bumpalo::Bump::new();
	/// The `Removal` struct carries what the test drives and observes through the engine context.
	#[derive(Default)]
	struct Removal {
		ticks: u32,
		/// 0 idle, 1 remove the node, 2 declare it again.
		stage: u8,
		ids: Option<(Id, Id, Id)>,
	}
	let mut engine = Engine::with_context(Removal::default());
	engine.mount(async move |ctx| {
		let mut root = ctx.element("root").container(|c| c).await;
		let mut node = root.element("node").container(|c| c.size(10.into())).await;
		let label = node.element("label").text("node", |t| t).await;
		node.element("ticker")
			.component(async move |ctx| {
				loop {
					ctx.with(|state| state.ticks += 1).await;
					ctx.render().await;
				}
			})
			.await;
		let keep = root.element("keep").container(|c| c.size(10.into())).await;
		let ids = (node.id(), label.id(), keep.id());
		ctx.with(|state| state.ids = Some(ids)).await;
		loop {
			ctx.render().await;
			match ctx.with(|state| std::mem::replace(&mut state.stage, 0)).await {
				1 => {
					assert!(node.geometry().await.is_some());
					node.remove().await;
					// Removing twice and editing a removed element change nothing.
					node.remove().await;
					node.update_container(|c| c.opacity(1.0)).await;
					// The next frame lays the tree out without the node.
					ctx.render().await;
					assert!(node.geometry().await.is_none());
				}
				2 => {
					let again = root.element("node").container(|c| c.size(10.into())).await;
					assert_eq!(again.id(), node.id(), "Declaring the name again did not reuse its id.");
				}
				_ => {}
			}
		}
	});
	// Runs `count` frames and returns the ids the last one laid out.
	let frames = |engine: &mut Engine<Removal>, count: usize| {
		for _ in 1..count {
			engine.evaluate(Size::new(100, 100), &allocator);
		}
		let snapshot = engine.evaluate(Size::new(100, 100), &allocator);
		snapshot.elements.iter().map(|element| element.id).collect::<Vec<_>>()
	};
	let contains = |ids: &Vec<Id>, id: Id| ids.contains(&id);

	let snapshot = frames(&mut engine, 3);
	let (node, label, keep) = engine.ctx().ids.expect("expected test value");
	assert!(contains(&snapshot, node) && contains(&snapshot, label) && contains(&snapshot, keep));
	assert!(engine.ctx().ticks > 0);

	engine.ctx_mut().stage = 1;
	let snapshot = frames(&mut engine, 2);
	assert!(!contains(&snapshot, node) && !contains(&snapshot, label));
	assert!(contains(&snapshot, keep), "Removing one element removed its sibling.");
	let closed = engine.ctx().ticks;
	frames(&mut engine, 3);
	assert_eq!(
		engine.ctx().ticks,
		closed,
		"A component kept running after its element was removed."
	);

	engine.ctx_mut().stage = 2;
	let snapshot = frames(&mut engine, 2);
	assert!(
		contains(&snapshot, node),
		"A removed element declared again was not laid out."
	);
}

#[test]
pub(super) fn update_curve_repaints_segments_without_replaying_placement() {
	let allocator = bumpalo::Bump::new();
	let mut engine = Engine::with_context(false);
	engine.mount(async move |ctx| {
		let mut root = ctx.element("root").container(|c| c).await;
		let mut wire = root
			.element("wire")
			.curve(|c| {
				c.size(100.into())
					.line((0.0, 0.0), (10.0, 10.0))
					.style(ConcreteLayer::default().stroke(2.0))
			})
			.await;
		loop {
			ctx.render().await;
			if ctx.with(|reroute| std::mem::replace(reroute, false)).await {
				wire.update_curve(|c| c.clear_segments().cubic((0.0, 0.0), (5.0, 0.0), (5.0, 10.0), (10.0, 10.0)))
					.await;
			}
		}
	});
	engine.evaluate(Size::new(100, 100), &allocator);
	let render = engine.render();
	let first = render.revision();
	let curve = render.curves().next().unwrap();
	assert!(matches!(curve.segments.as_slice(), [CurveSegment::Line { .. }]));
	let placement = engine.core.tree.revisions.placement;

	*engine.ctx_mut() = true;
	engine.evaluate(Size::new(100, 100), &allocator);
	let render = engine.render();
	assert_ne!(render.revision(), first);
	let curve = render.curves().next().unwrap();
	assert!(matches!(curve.segments.as_slice(), [CurveSegment::Cubic { .. }]));
	assert_eq!(
		engine.core.tree.revisions.placement, placement,
		"Re-routing a curve replayed placement."
	);
}

#[test]
pub(super) fn a_zoomed_rounded_clip_masks_its_children_with_scaled_corners() {
	let allocator = bumpalo::Bump::new();
	let mut engine = Engine::new();
	engine.mount(async move |ctx| {
		let mut card = ctx
			.element("zoom")
			.container(|c| c.transform(Transform::identity().origin(UiPoint::zero()).scale(2.0)))
			.await
			.element("card")
			.container(|c| {
				c.size(40.into())
					.corner_radius(6.0)
					.style(ConcreteLayer::default().stroke(1.0))
			})
			.await;
		card.element("child").container(|c| c.size(10.into())).await;
	});
	engine.evaluate(Size::new(200, 200), &allocator);
	let render = engine.render();
	let child = render.elements().last().unwrap();
	let mask = child.placement.clip_mask.expect("A rounded clip masks its children.");
	// The radius, 6, and the border inside it, 1, both doubled.
	assert_eq!(mask.corners, [[10.0, 10.0]; 4]);
	assert_eq!(mask.geometry.position.x(), 2.0, "the clip insets by the doubled border");
}

/// The engine context of the hover tests: every hover event a surface received, in order.
pub(super) type HoverLog = std::vec::Vec<(&'static str, Events)>;

/// Records every hover event a surface receives, in order, into the engine's [`HoverLog`].
pub(super) async fn hover_log(ctx: &mut EvaluationContext<HoverLog>, name: &'static str) {
	ctx.element("hover")
		.component(async move |ctx| {
			loop {
				let event = utils::r#async::select! {
					event = ctx.on(Events::PointerEntered) => event,
					event = ctx.on(Events::PointerExited) => event,
				};
				ctx.with(|log| log.push((name, event.kind))).await;
			}
		})
		.await;
}
