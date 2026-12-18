//! A camera-controlled canvas beside stationary labels and images.

use super::super::*;
use crate::ui::{ConcreteLayer, ConcreteStyle, Engine, Size, Transform};

fn graph_engine(count: usize) -> Engine<(f32, f32)> {
	let mut engine = Engine::with_context((0.0, 1.0));
	engine.mount(async move |ctx| {
		let mut root = ctx.element("root").container(|c| c.style(ConcreteStyle::new())).await;
		let mut viewport = root.element("viewport").container(|c| c.size(900.into()).style(ConcreteStyle::new())).await;
		let mut content = viewport.element("content").container(|c| c.size(900.into()).clip(false).style(ConcreteStyle::new())).await;
		for index in 0..count {
			let mut node = content.element(("node", index)).container(|c| {
				c.absolute_position((index % 8 * 100) as i32, (index / 8 * 90) as i32).width(90.into()).height(65.into())
			}).await;
			node.element("label").text(format!("Node {index}"), |t| t.font_size(12.)).await;
			node.element("wire").curve(|c| {
				c.width(80.into()).height(30.into()).cubic((0., 0.), (25., 30.), (50., 0.), (80., 30.)).style(ConcreteLayer::default().stroke(2.)).hit_width(6.)
			}).await;
		}
		for index in 0..32 {
			let mut card = root.element(("toolbar", index as usize)).container(|c| {
				c.absolute_position(1000 + (index % 4 * 180), index / 4 * 100).width(170.into()).height(90.into())
			}).await;
			card.element("label").text(format!("Stationary card {index}"), |t| t).await;
			card.element("image").image(2, 2, vec![255; 16], |i| i).await;
		}
		let mut applied = (0.0, 1.0);
		loop {
			let camera = ctx.with(|c| *c).await;
			if camera != applied {
				content.update_container(|c| c.transform(Transform::identity().translate(camera.0, 13.25).scale(camera.1))).await;
				applied = camera;
			}
			ctx.render().await;
		}
	});
	engine
}

#[test]
fn camera_primitives_match_fresh_preparation() {
	let (mut engine, mut caches, mut data, mut arena) = (graph_engine(64), UiGeometryCaches::default(), UiDrawList::default(), bumpalo::Bump::new());
	for (pan, scale, width) in [
		(0., 1., 1920),
		(12.25, 1., 1920),
		(-130., 1.5, 1920),
		(1500., 0.75, 1920),
		(0., 1., 1920),
		(-12.5, 1.25, 1440),
		(0., 1., 1920),
	] {
		arena.reset();
		*engine.ctx_mut() = (pan, scale);
		engine.evaluate(Size::new(1920, 1080), &arena);
		update_from_render(engine.render(), &mut data);
		let extent = Extent::rectangle(width, 1080);
		let (mut masks, mut fresh_masks) = (UiMaskTable::default(), UiMaskTable::default());
		let actual = build_ui_primitives(&data, extent, &arena, Vec::new(), Some(&mut caches), &mut masks, &mut UiPaintTable::default(), None, None, None);
		let expected = build_ui_primitives_uncached(&data, extent, &arena, Vec::new(), &mut fresh_masks, &mut UiPaintTable::default());
		assert_eq!((actual.primitives, actual.steps, actual.images, actual.truncated), (expected.primitives, expected.steps, expected.images, expected.truncated));
		assert_eq!(masks.entries(), fresh_masks.entries());
	}
}

#[cfg(feature = "ui-render-bench")]
#[divan::bench(args = [false, true])]
fn graph_camera_evaluate_render(bencher: divan::Bencher, zoom: bool) {
	let (mut engine, mut arena, mut frame) = (graph_engine(64), bumpalo::Bump::new(), 0);
	bencher.bench_local(|| {
		arena.reset();
		frame += 1;
		*engine.ctx_mut() = (
			if frame % 2 == 0 { 12.25 } else { -12.25 },
			if zoom && frame % 2 == 0 { 1.125 } else { 1.0 },
		);
		engine.evaluate(Size::new(1920, 1080), &arena);
		divan::black_box(engine.render().revision());
	});
}

#[cfg(feature = "ui-render-bench")]
#[divan::bench(args = [false, true])]
fn graph_camera_prepare(bencher: divan::Bencher, zoom: bool) {
	let (mut engine, mut arena) = (graph_engine(64), bumpalo::Bump::new());
	let frames = [(-12.25, 1.0), (12.25, if zoom { 1.125 } else { 1.0 })].map(|camera| {
		*engine.ctx_mut() = camera;
		engine.evaluate(Size::new(1920, 1080), &arena);
		engine.render().clone()
	});
	let (mut data, mut caches, mut masks, mut text) = (UiDrawList::default(), UiGeometryCaches::default(), UiMaskTable::default(), TextSystem::new());
	let (mut glyphs, mut primitives, mut frame) = (UiGlyphCurves::new(UI_SLUG_CURVE_CAPACITY, UI_SLUG_BAND_CAPACITY), Vec::new(), 0);
	let extent = Extent::rectangle(1920, 1080);
	for _ in 0..4 {
		update_from_render(&frames[frame % 2], &mut data);
		masks.clear();
		let text_geom = build_ui_slug_geometry(&data, extent, &mut text, &mut glyphs, &mut masks, &arena, None);
		primitives = build_ui_primitives(&data, extent, &arena, std::mem::take(&mut primitives), Some(&mut caches), &mut masks, &mut UiPaintTable::default(), Some(&text_geom), None, None).primitives;
		frame += 1;
	}
	bencher.bench_local(|| {
		arena.reset();
		update_from_render(&frames[frame % 2], &mut data);
		masks.clear();
		let text_geom = build_ui_slug_geometry(&data, extent, &mut text, &mut glyphs, &mut masks, &arena, None);
		let output = divan::black_box(build_ui_primitives(&data, extent, &arena, std::mem::take(&mut primitives), Some(&mut caches), &mut masks, &mut UiPaintTable::default(), Some(&text_geom), None, None));
		primitives = output.primitives;
		frame += 1;
	});
}
