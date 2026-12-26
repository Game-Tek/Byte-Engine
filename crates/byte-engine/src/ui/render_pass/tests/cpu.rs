//! CPU preparation contracts across changing content, clipping, and painter order.

use super::super::*;
use super::{blur_draw_element, blurs_list, draw_element, elements_list, render_draw_list};
use crate::ui::{ConcreteLayer, ConcreteStyle, CurvePath, CurveSegment, Engine, Size, Transform, UiPoint, flow};

fn changing_render(count: usize, phase: usize) -> engine::Render {
	let mut engine = Engine::new();
	engine.mount(async move |ctx| {
		let mut root = ctx.element("root").container(|c| c).await;
		for index in 0..count {
			let color = RGBA::new(0.2, 0.4, 0.6, if (index + phase).is_multiple_of(3) { 0.0 } else { 1.0 });
			root.element(("label", index)).text(format!("{phase}: {}", "label".repeat(index + 1)), |t| {
				t.font_size(10.0 + phase as f32).style(ConcreteLayer::default().color(color.into()))
			}).await;
			root.element(("curve", index)).curve(|c| {
				c.width(40.into()).height(30.into()).line((0.0, phase as f32), (30.0, 20.0)).style(ConcreteStyle::from_layers([
					ConcreteLayer::default().color(color.into()).stroke(1.0 + phase as f32),
					ConcreteLayer::default().color(color.into()).stroke(if phase.is_multiple_of(2) { 2.0 } else { 0.0 }),
				]))
			}).await;
		}
	});
	let arena = bumpalo::Bump::new();
	engine.evaluate(Size::new(800, 800), &arena);
	engine.render().clone()
}

fn primitives(data: &UiDrawList, viewport: Extent, arena: &bumpalo::Bump) -> UiBuilt {
	build_ui_primitives_uncached(data, viewport, arena, &mut UiMaskTable::default(), &mut UiPaintTable::default())
}

#[test]
fn reused_adoption_and_cached_primitives_match_fresh_preparation() {
	let (mut reused, mut caches, mut arena) = (UiDrawList::default(), UiGeometryCaches::default(), bumpalo::Bump::new());
	for (count, phase) in [(6, 0), (6, 0), (2, 1), (5, 2), (0, 3), (4, 4)] {
		arena.reset();
		let render = changing_render(count, phase);
		let mut fresh = UiDrawList::default();
		update_from_render(&render, &mut fresh);
		update_from_render(&render, &mut reused);
		assert_eq!(reused.texts, fresh.texts);
		let expected = primitives(&fresh, Extent::square(800), &arena);
		let mut actual = UiBuilt::default();
		build_ui_primitives(&reused, Extent::square(800), &arena, &mut actual, Some(&mut caches), &mut UiMaskTable::default(), &mut UiPaintTable::default(), None, None, None);
		assert_eq!((actual.primitives, actual.steps), (expected.primitives, expected.steps));
	}
}

#[test]
fn primitives_preserve_painter_order_for_equal_keys() {
	let rect = |depth, order, color: f32| UiDrawElement {
		place: UiDrawPlace { depth, order, size: [10.0; 2], ..Default::default() },
		paint: UiPaint::flat([color, 0.0, 0.0, 1.0]),
		..draw_element(0.0, 2.0)
	};
	let curve = |depth, order, color: f32| UiCurveDrawElement {
		place: UiDrawPlace { depth, order, size: [10.0; 2], ..Default::default() },
		paint: UiPaint::flat([color, 0.0, 0.0, 1.0]),
		stroke_width: 1.0,
		segments: vec![CurveSegment::Line { from: (0.0, 0.0).into(), to: (10.0, 10.0).into() }],
		bends: false,
	};
	let data = UiDrawList {
		layout_size: [100.0; 2],
		elements: vec![rect(1, 2, 0.0), rect(1, 3, 1.0), rect(2, 4, 4.0)],
		curves: vec![curve(1, 3, 2.0), curve(2, 0, 3.0)],
		..Default::default()
	};
	let arena = bumpalo::Bump::new();
	let output = primitives(&data, Extent::square(100), &arena);
	let order: Vec<_> = output.primitives[1..].iter().map(|p| p.color[0]).collect();
	assert_eq!(order, [0.0, 1.0, 2.0, 3.0, 4.0]);
	assert_eq!(output.steps.as_slice(), [UiStep::Draw { first: 1, count: 5 }]);
}

#[test]
fn image_primitives_resolve_visible_sources_and_versions() {
	let images = [(42, 0, 0.0, 10), (7, 2, 1.0, 30), (8, 1, 1.0, 40), (7, 1, 1.0, 50)].map(|(image_id, version, opacity, value)| {
		UiImageDrawElement {
			place: UiDrawPlace { size: [10.0; 2], ..Default::default() },
			image_id,
			version,
			opacity,
			source_width: 1,
			source_height: 1,
			source: ImageSource::Pixels(vec![value; 4].into()),
		}
	});
	let mut clipped = images[1].clone();
	clipped.image_id = 99;
	clipped.place.clip = Some(DrawClip { position: [20.0; 2], size: [10.0; 2] });
	let mut data = UiDrawList { layout_size: [100.0; 2], images: images.into(), ..Default::default() };
	data.images.insert(2, clipped);
	let arena = bumpalo::Bump::new();
	let output = primitives(&data, Extent::square(100), &arena);
	let sources: Vec<_> = output.images.iter().map(|&(prim, src)| {
		assert_eq!(output.primitives[prim as usize].kind(), UI_KIND_IMAGE);
		let img = &data.images[src as usize];
		(img.image_id, img.version, img.source.pixels().unwrap()[0])
	}).collect();
	assert_eq!(sources, [(7, 2, 30), (8, 1, 40), (7, 1, 50)]);
}

#[test]
fn blur_kernels_match_independent_items_after_radius_and_scale_changes() {
	let data = blurs_list(
		[100.0; 2],
		[8.0, 8.0, 16.0, 8.0, 4.0, 4.0]
			.map(|r| UiBlurDrawElement { corner_radii: [4.0; 4], ..blur_draw_element([10.0; 2], [20.0; 2], r) })
			.into(),
	);
	for viewport in [Extent::square(100), Extent::square(200)] {
		let arena = bumpalo::Bump::new();
		let blurs = |d: &UiDrawList| -> Vec<UiBlurDispatch> {
			primitives(d, viewport, &arena).steps.iter().filter_map(|s| match s { UiStep::Blur(b) => Some(*b), _ => None }).collect()
		};
		let combined = blurs(&data);
		assert_eq!(combined.len(), data.blurs.len());
		for (blur, actual) in data.blurs.iter().zip(&combined) {
			let expected = blurs(&blurs_list(data.layout_size, vec![blur.clone()]));
			assert_eq!((actual.full_kernel, actual.half_kernel, actual.resolution_mix), (expected[0].full_kernel, expected[0].half_kernel, expected[0].resolution_mix));
		}
	}
}

#[test]
fn adoption_applies_inherited_scale_to_curve_points_stroke_and_font_size() {
	let draw_list = render_draw_list(Size::new(400, 400), async move |ctx| {
		let mut canvas = ctx.element("canvas").container(|c| {
			c.size(100.into()).flow(flow::center).transform(Transform::identity().origin(UiPoint::zero()).scale_xy(2.0, 3.0))
		}).await;
		canvas.element("wire").curve(|c| {
			c.size(100.into()).cubic((0.0, 0.0), (5.0, 0.0), (5.0, 10.0), (10.0, 10.0)).style(ConcreteLayer::default().color(RGBA::white().into()).stroke(1.5))
		}).await;
		canvas.element("label").text("node", |t| t.font_size(10.0)).await;
	});
	let wire = &draw_list.curves[0];
	assert_eq!(wire.stroke_width, 3.0);
	let [CurveSegment::Cubic { from, control0, control1, to }] = wire.segments.as_slice() else { panic!("expected cubic") };
	assert_eq!([(from.x, from.y), (control0.x, control0.y), (control1.x, control1.y), (to.x, to.y)], [(0.0, 0.0), (10.0, 0.0), (10.0, 30.0), (20.0, 30.0)]);
	assert_eq!(draw_list.texts[0].font_size, 20.0);
}

#[test]
fn a_wire_routed_after_its_first_frame_reaches_the_draw_list() {
	let mut engine = Engine::new();
	engine.mount(async move |ctx| {
		let mut root = ctx.element("root").container(|c| c).await;
		let mut viewport = root.element("viewport").container(|c| c.absolute_position(100, 100).width(400.into()).height(300.into())).await;
		let mut content = viewport.element("content").container(|c| {
			c.absolute_position(0, 0).width(400.into()).height(300.into()).clip(false).transform(Transform::identity().origin(UiPoint::zero()))
		}).await;
		let mut wires = content.element("wires").container(|c| c.absolute_position(0, 0).width(400.into()).height(300.into()).clip(false)).await;
		wires.element("wire-1").component(async move |ctx| {
			let mut curve = ctx.element("curve").curve(|c| {
				c.width(400.into()).height(300.into()).style(ConcreteLayer::default().color(RGBA::white().into()).stroke(3.0)).hit_width(12.0)
			}).await;
			let mut routed = false;
			loop {
				crate::utils::r#async::select! {
					_ = curve.on(crate::ui::Events::PointerEntered) => {},
					_ = curve.on(crate::ui::Events::Actuated) => {},
					_ = ctx.render() => {},
				}
				if !routed {
					routed = true;
					curve.update_curve(|c| c.clear_segments().cubic((20.0, 20.0), (80.0, 20.0), (120.0, 200.0), (200.0, 200.0))).await;
				}
			}
		}).await;
	});
	let arena = bumpalo::Bump::new();
	let mut draw_list = UiDrawList::default();
	for _ in 0..3 {
		engine.evaluate(Size::new(800, 600), &arena);
		update_from_render(&engine.render().clone(), &mut draw_list);
	}
	assert_eq!((draw_list.curves.len(), draw_list.curves[0].segments.len()), (1, 1));
	assert!(primitives(&draw_list, Extent::square(800), &arena).primitives.iter().any(|p| p.kind() == UI_KIND_CURVE));
}

#[test]
fn root_transform_preserves_viewport_units() {
	let data = render_draw_list(Size::new(100, 100), async move |ctx| {
		let mut root = ctx.element("root").container(|c| {
			c.transform(Transform::identity().origin(UiPoint::zero()).translate(10., 20.).scale(2.))
		}).await;
		root.element("child").container(|c| c.size(10.into()).style(ConcreteStyle::default())).await;
	});
	let arena = bumpalo::Bump::new();
	let output = primitives(&data, Extent::square(100), &arena);
	assert_eq!((output.primitives.len(), output.primitives[1].bounds), (2, [10., 20., 30., 40.]));
}

#[test]
fn path_blur_from_a_real_tree_merges_under_its_fill_and_before_later_siblings() {
	let data = render_draw_list(Size::new(100, 100), async move |ctx| {
		let mut frame = ctx.element("frame").container(|c| c.size(40.into()).clip(false).flow(flow::center).style(ConcreteStyle::default())).await;
		let square = || {
			let mut s = CurvePath::new(40.into(), 40.into());
			s.push_line((0.0, 0.0), (20.0, 0.0));
			s.push_line((20.0, 0.0), (20.0, 20.0));
			s.push_line((20.0, 20.0), (0.0, 20.0));
			s
		};
		frame.element("body").path(|p| p.outline(square())).await;
		frame.element("glass").path(|p| {
			p.outline(square()).style(ConcreteStyle::new().layer(ConcreteLayer::default().backdrop_blur(8.0)).layer(ConcreteLayer::default()))
		}).await;
		frame.element("highlight").path(|p| p.outline(square())).await;
		frame.element("pill").container(|c| c.size(10.into()).style(ConcreteLayer::default().backdrop_blur(4.0))).await;
	});
	assert_eq!((data.blurs.len(), data.paths.len()), (2, 3));
	assert!(data.blurs[0].path.is_some());
	let keys: Vec<_> = data.paths.iter().map(|p| (p.place.depth, p.place.order)).collect();
	assert_eq!((data.blurs[0].place.depth, data.blurs[0].place.order), keys[1]);
	assert!(keys[0] < keys[1] && keys[1] < keys[2]);

	let arena = bumpalo::Bump::new();
	let mut masks = UiMaskTable::default();
	let mut curves = UiPathCurves::new(UI_SLUG_CURVE_CAPACITY, UI_SLUG_BAND_CAPACITY);
	let paths = build_ui_path_geometry(&data, Extent::square(100), &mut curves, &mut masks, &mut UiPaintTable::default(), &arena, None);
	let mut output = UiBuilt::default();
	build_ui_primitives(&data, Extent::square(100), &arena, &mut output, None, &mut masks, &mut UiPaintTable::default(), None, Some(&paths), None);
	let kinds: Vec<_> = output.primitives[1..].iter().map(|p| p.kind()).collect();
	assert_eq!(kinds, [UI_KIND_RECT, UI_KIND_PATH, UI_KIND_PATH_BLUR, UI_KIND_PATH, UI_KIND_PATH, UI_KIND_BLUR]);
}

fn shadow_element(shadow: crate::ui::Shadow) -> UiDrawElement {
	UiDrawElement {
		place: UiDrawPlace { position: [20.0; 2], size: [20.0, 10.0], ..Default::default() },
		paint: UiPaint::flat([0.0, 0.0, 0.0, 0.5]),
		layer_kind: LayerKind::Shadow(shadow),
		..draw_element(4.0, 2.0)
	}
}

#[test]
fn shadow_primitives_cover_their_blur_reach() {
	let arena = bumpalo::Bump::new();
	let data = elements_list([100.0; 2], vec![
		shadow_element(crate::ui::Shadow::new([2.0, 4.0], 3.0).spread(1.0)),
		shadow_element(crate::ui::Shadow::new([0.0, 0.0], 2.0).spread(-6.0)),
		shadow_element(crate::ui::Shadow::new([2.0, 4.0], 3.0).inset()),
	]);
	let output = primitives(&data, Extent::square(100), &arena);
	let [_, outer, inset] = output.primitives[..] else { panic!("expected clear + 2 shadows") };
	let reach = 1.0 + 9.0 + 1.0;
	assert_eq!((outer.kind(), outer.bounds, outer.a), (UI_KIND_SHADOW, [22.0 - reach, 24.0 - reach, 42.0 + reach, 34.0 + reach], [21.0, 23.0, 22.0, 12.0]));
	assert_eq!((outer.radii, outer.sides, outer.data0), ([5.0; 4], [3.0, 0.0, 0.0, 0.0], shape_bits(2.0, true, false)));
	assert_eq!((inset.kind(), inset.bounds, inset.a, inset.sides), (UI_KIND_INSET_SHADOW, [20.0, 20.0, 40.0, 30.0], [20.0, 20.0, 20.0, 10.0], [3.0, 0.0, 2.0, 4.0]));
}

fn sector_shadow(sigma: f32) -> UiBlurDrawElement {
	UiBlurDrawElement {
		color: [0.0, 0.0, 0.0, 0.5],
		shape: Some(ContainerShape::Sector(Sector { start: 0.0, sweep: std::f32::consts::PI, inner: 0.5, inset: 0.0 })),
		shadow: Some(UiShapeShadow { offset: [2.0, 5.0], sigma }),
		..blur_draw_element([20.0; 2], [20.0; 2], 0.0)
	}
}

#[test]
fn shadows_redraw_only_where_damaged() {
	let arena = bumpalo::Bump::new();
	let element = elements_list([100.0; 2], vec![shadow_element(crate::ui::Shadow::new([0.0, 8.0], 4.0))]);
	let sector = blurs_list([100.0; 2], vec![sector_shadow(3.0)]);
	let drawn = |data: &UiDrawList, bounds| {
		let damage = [UiPixelRegion::from_bounds(bounds, 0.0, Extent::square(100)).unwrap()];
		let mut output = UiBuilt::default();
		build_ui_primitives(data, Extent::square(100), &arena, &mut output, None, &mut UiMaskTable::default(), &mut UiPaintTable::default(), None, None, Some(&damage));
		output.primitives[1..].iter().map(|p| p.kind()).collect::<Vec<_>>()
	};
	assert_eq!(drawn(&element, [28.0, 44.0, 32.0, 48.0]), [UI_KIND_SHADOW]);
	assert!(drawn(&sector, [80.0, 80.0, 90.0, 90.0]).is_empty());
	let mut footprints = Vec::new();
	blur_footprints(&sector, Extent::square(100), Some(&Default::default()), &mut footprints);
	assert!(footprints.is_empty());
}

#[test]
fn sector_shadow_blurs_a_moved_white_caster() {
	let arena = bumpalo::Bump::new();
	let output = primitives(&blurs_list([100.0; 2], vec![sector_shadow(3.0)]), Extent::square(100), &arena);
	let (caster, composite) = (output.primitives[1], output.primitives[2]);
	assert_eq!((caster.kind(), caster.color, caster.a, caster.sides[3]), (UI_KIND_SECTOR, [1.0; 4], [22.0, 25.0, 20.0, 20.0], 0.0));
	assert_eq!((composite.kind(), composite.bounds), (UI_KIND_SAMPLED_SHADOW, [12.0, 15.0, 52.0, 55.0]));
	assert!(matches!(
		output.steps.as_slice(),
		[UiStep::Draw { first: 1, count: 0 }, UiStep::Blur(UiBlurDispatch { source: UiBlurSource::Shape { first: 1, count: 1 }, .. }), UiStep::Draw { first: 2, count: 1 }]
	));
}
