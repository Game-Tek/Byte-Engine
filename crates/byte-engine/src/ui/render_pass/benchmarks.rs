//! CPU renderer stages, without a window, device, command recording, or GPU submission.
//!
//! Run `cargo bench -p byte-engine --bench ui_render --features ui-render-bench`.
//! Fixtures use real UI snapshots; layout and font loading happen outside measurement.
//! Warm geometry resets the same frame arena each iteration. Buffer-copy measurements
//! use CPU destinations and exclude GHI mapping, synchronization, and driver costs.

use divan::{Bencher, black_box};

use super::*;
use crate::ui::{ConcreteLayer, ConcreteStyle, Engine, Size};

// ALLOW: A global allocator must be a `static`: Rust installs it by its fixed address, so no owner can hold it.
#[global_allocator]
static ALLOC: divan::AllocProfiler = divan::AllocProfiler::system();

fn viewport() -> Extent {
	Extent::rectangle(1920, 1080)
}

#[derive(Clone, Copy)]
enum Scene {
	Rectangles,
	Text,
	Curves,
	Images,
	Blur,
	Mixed,
}

/// Builds a visible grid and retains its render independently of the layout engine.
fn scene(count: usize, kind: Scene, alternate: bool) -> engine::Render {
	let mut engine = Engine::new();
	engine.mount(async move |ctx| {
		let mut root = ctx.element("root").container(|c| c.style(ConcreteStyle::new())).await;
		for index in 0..count {
			let fill = ConcreteLayer::default().color(RGBA::new(0.2, 0.4, 0.7, if alternate { 0.7 } else { 0.9 }).into());
			let mut card = root
				.element(format!("card{index}"))
				.container(|c| {
					c.absolute_position((index % 40 * 48) as u32, (index / 40 * 40) as u32)
						.width(46.into())
						.height(38.into())
						.depth(crate::ui::Depth::Relative((index % 4) as i32 + 1))
						.corner_radius(4.0)
						.style(if matches!(kind, Scene::Blur | Scene::Mixed) {
							ConcreteStyle::from_layers([fill.clone().backdrop_blur(8.0), fill.clone().stroke(1.0)])
						} else {
							fill.clone().into()
						})
				})
				.await;
			if matches!(kind, Scene::Text | Scene::Mixed) {
				card.element("label")
					.text(format!("{} {index:04}", if alternate { "B" } else { "A" }), |t| {
						t.font_size(10.0)
					})
					.await;
			}
			if matches!(kind, Scene::Curves | Scene::Mixed) {
				card.element("curve")
					.curve(|c| {
						c.width(40.into())
							.height(30.into())
							.cubic((1.0, 25.0), (8.0, 0.0), (32.0, 30.0), (39.0, 5.0))
							.style(fill.stroke(2.0))
					})
					.await;
			}
			if matches!(kind, Scene::Images) {
				card.element("image").image(4, 4, vec![255; 64], |i| i.size(24.into())).await;
			}
		}
	});
	// Mounted elements resolve over several frames, so evaluate until the render settles.
	let mut allocator = bumpalo::Bump::new();
	let mut published = None;
	loop {
		allocator.reset();
		engine.evaluate(Size::new(1920, 1080), &allocator);
		let revision = engine.render().revision();
		if published == Some(revision) {
			break engine.render().clone();
		}
		published = Some(revision);
	}
}

/// Converts a real render once so geometry benchmarks exclude data adoption.
fn draw_list(count: usize, kind: Scene) -> UiDrawList {
	let mut data = UiDrawList::default();
	update_from_render(&scene(count, kind, false), &mut data);
	data
}

/// Reports live output and retained arena bytes outside timing when diagnostics are requested.
fn report_primitives(name: &str, count: usize, arena: &bumpalo::Bump, primitives: usize, draws: usize) {
	if std::env::var_os("UI_RENDER_BENCH_STATS").is_some() {
		eprintln!(
			"{name}/{count}: primitive_bytes={} draws={draws} arena_bytes={}",
			primitives * std::mem::size_of::<UiPrimitive>(),
			arena.allocated_bytes()
		);
	}
}

/// Builds a frame's primitives without caches or text into `output`. The first record is the clear quad.
fn primitives(
	data: &UiDrawList,
	masks: &mut UiMaskTable,
	paints: &mut UiPaintTable,
	arena: &bumpalo::Bump,
	output: &mut UiBuilt,
) {
	masks.clear();
	paints.clear();
	build_ui_primitives(data, viewport(), arena, output, None, masks, paints, None, None, None);
}

/// Times [`primitives`] with the frame arena and `output` reused every iteration, so nothing allocates.
fn bench_primitives(
	bencher: Bencher,
	data: &UiDrawList,
	masks: &mut UiMaskTable,
	paints: &mut UiPaintTable,
	arena: &mut bumpalo::Bump,
	output: &mut UiBuilt,
) {
	bencher.bench_local(|| {
		arena.reset();
		primitives(black_box(data), masks, paints, arena, output);
		black_box(&*output);
	});
}

/// Alternates prepared render snapshots so every adoption represents changed content.
fn transfer(bencher: Bencher, count: usize, kind: Scene) {
	let renders = [scene(count, kind, false), scene(count, kind, true)];
	let mut data = UiDrawList::default();
	for render in &renders {
		update_from_render(render, &mut data);
	}
	let mut index = 0;
	bencher.bench_local(|| {
		index ^= 1;
		update_from_render(black_box(&renders[index]), &mut data);
		black_box(&data);
	});
}

#[divan::bench(args = [100, 1000])]
fn transfer_text(bencher: Bencher, count: usize) {
	transfer(bencher, count, Scene::Text);
}

#[divan::bench(args = [100, 1000])]
fn transfer_curves(bencher: Bencher, count: usize) {
	transfer(bencher, count, Scene::Curves);
}

#[divan::bench(args = [100, 1000])]
fn transfer_images(bencher: Bencher, count: usize) {
	transfer(bencher, count, Scene::Images);
}

#[divan::bench(args = [100, 1000])]
/// Builds rectangle primitives in a reused frame arena.
fn rectangles(bencher: Bencher, count: usize) {
	let data = draw_list(count, Scene::Rectangles);
	let mut arena = bumpalo::Bump::new();
	let mut masks = UiMaskTable::default();
	let mut paints = UiPaintTable::default();
	let mut output = UiBuilt::default();
	primitives(&data, &mut masks, &mut paints, &arena, &mut output);
	assert_eq!(output.primitives.len(), count + 1);
	bench_primitives(bencher, &data, &mut masks, &mut paints, &mut arena, &mut output);
}

#[divan::bench(args = [100, 1000])]
/// Picks piece counts for cubic curves and writes their records in a reused arena.
fn curves(bencher: Bencher, count: usize) {
	let data = draw_list(count, Scene::Curves);
	let mut arena = bumpalo::Bump::new();
	let mut masks = UiMaskTable::default();
	let mut paints = UiPaintTable::default();
	// Bump reset retains its largest chunk; warm through growth before steady measurements.
	let mut output = UiBuilt::default();
	for _ in 0..3 {
		arena.reset();
		primitives(&data, &mut masks, &mut paints, &arena, &mut output);
		black_box(&output);
	}
	arena.reset();
	primitives(&data, &mut masks, &mut paints, &arena, &mut output);
	assert!(!output.truncated && output.primitives.len() > count * 2);
	report_primitives("curves", count, &arena, output.primitives.len(), output.steps.len());
	bench_primitives(bencher, &data, &mut masks, &mut paints, &mut arena, &mut output);
}

#[divan::bench(args = [100, 1000])]
/// Builds image primitives without creating textures or descriptors.
fn images(bencher: Bencher, count: usize) {
	let data = draw_list(count, Scene::Images);
	let mut arena = bumpalo::Bump::new();
	let mut masks = UiMaskTable::default();
	let mut paints = UiPaintTable::default();
	let mut output = UiBuilt::default();
	primitives(&data, &mut masks, &mut paints, &arena, &mut output);
	assert_eq!(output.images.len(), count);
	bench_primitives(bencher, &data, &mut masks, &mut paints, &mut arena, &mut output);
}

#[divan::bench(args = [100, 1000])]
/// Builds blur primitives, dispatch regions, and Gaussian kernels, with the stroke each blurred card also has.
fn blur_regions_and_kernels(bencher: Bencher, count: usize) {
	let data = draw_list(count, Scene::Blur);
	let mut arena = bumpalo::Bump::new();
	let mut masks = UiMaskTable::default();
	let mut paints = UiPaintTable::default();
	let mut output = UiBuilt::default();
	primitives(&data, &mut masks, &mut paints, &arena, &mut output);
	assert_eq!(
		output.steps.iter().filter(|step| matches!(step, UiStep::Blur(_))).count(),
		count
	);
	bench_primitives(bencher, &data, &mut masks, &mut paints, &mut arena, &mut output);
}

#[divan::bench(args = [100, 1000])]
/// Builds Slug text geometry with every glyph's curves and bands already packed.
fn slug_text_warm(bencher: Bencher, count: usize) {
	let data = draw_list(count, Scene::Text);
	let mut arena = bumpalo::Bump::new();
	let mut system = TextSystem::new();
	let mut glyphs = UiGlyphCurves::new(UI_SLUG_CURVE_CAPACITY, UI_SLUG_BAND_CAPACITY);
	let mut masks = UiMaskTable::default();
	let geometry = build_ui_slug_geometry(&data, viewport(), &mut system, &mut glyphs, &mut masks, &arena, None);
	assert!(!geometry.truncated && geometry.dropped_glyphs == 0 && geometry.primitives.len() >= count);
	report_primitives("slug text", count, &arena, geometry.primitives.len(), 0);
	drop(geometry);
	bencher.bench_local(|| {
		arena.reset();
		black_box(build_ui_slug_geometry(
			black_box(&data),
			viewport(),
			&mut system,
			&mut glyphs,
			&mut masks,
			&arena,
			None,
		));
	});
}

#[divan::bench(args = [100, 1000])]
/// Builds Slug text geometry for a one-pixel damaged region, as a caret blink or a small change redraws.
fn slug_text_one_pixel_damage(bencher: Bencher, count: usize) {
	let data = draw_list(count, Scene::Text);
	let mut arena = bumpalo::Bump::new();
	let mut system = TextSystem::new();
	let mut glyphs = UiGlyphCurves::new(UI_SLUG_CURVE_CAPACITY, UI_SLUG_BAND_CAPACITY);
	let mut masks = UiMaskTable::default();
	let damage = [UiPixelRegion {
		origin: [0, 0],
		extent: Extent::rectangle(1, 1),
	}];
	let geometry = slug::build_ui_slug_geometry(&data, viewport(), &mut system, &mut glyphs, &mut masks, &arena, Some(&damage));
	assert!(!geometry.truncated && geometry.dropped_glyphs == 0 && geometry.primitives.len() < count);
	drop(geometry);
	bencher.bench_local(|| {
		arena.reset();
		black_box(slug::build_ui_slug_geometry(
			black_box(&data),
			viewport(),
			&mut system,
			&mut glyphs,
			&mut masks,
			&arena,
			Some(&damage),
		));
	});
}

#[divan::bench(args = [100, 1000])]
/// Includes reading outlines and packing curves and bands, with font loading outside timing.
fn slug_text_cold_glyphs(bencher: Bencher, count: usize) {
	let data = draw_list(count, Scene::Text);
	bencher
		.with_inputs(|| {
			let mut system = TextSystem::new();
			assert!(system.has_font());
			(
				system,
				UiGlyphCurves::new(UI_SLUG_CURVE_CAPACITY, UI_SLUG_BAND_CAPACITY),
				bumpalo::Bump::new(),
			)
		})
		.bench_local_refs(|(system, glyphs, arena)| {
			black_box(build_ui_slug_geometry(
				black_box(&data),
				viewport(),
				system,
				glyphs,
				&mut UiMaskTable::default(),
				arena,
				None,
			));
		});
}

#[divan::bench(args = [100, 1000])]
/// Merges rectangles, blurs, curves, and glyphs into one painter-ordered primitive stream.
fn merge_mixed_frame(bencher: Bencher, count: usize) {
	let data = draw_list(count, Scene::Mixed);
	let mut arena = bumpalo::Bump::new();
	let mut masks = UiMaskTable::default();
	let mut paints = UiPaintTable::default();
	let mut system = TextSystem::new();
	let mut glyphs = UiGlyphCurves::new(UI_SLUG_CURVE_CAPACITY, UI_SLUG_BAND_CAPACITY);
	let text_arena = bumpalo::Bump::new();
	let text = build_ui_slug_geometry(&data, viewport(), &mut system, &mut glyphs, &mut masks, &text_arena, None);
	let mut output = UiBuilt::default();
	build_ui_primitives(
		&data,
		viewport(),
		&arena,
		&mut output,
		None,
		&mut masks,
		&mut paints,
		Some(&text),
		None,
		None,
	);
	report_primitives("mixed", count, &arena, output.primitives.len(), output.steps.len());
	bencher.bench_local(|| {
		arena.reset();
		build_ui_primitives(
			black_box(&data),
			viewport(),
			&arena,
			&mut output,
			None,
			&mut masks,
			&mut paints,
			Some(&text),
			None,
			None,
		);
		black_box(&output);
	});
}

/// The `CpuFrame` struct retains the same CPU caches between changed-frame rebuilds.
struct CpuFrame {
	caches: UiGeometryCaches,
	masks: UiMaskTable,
	paints: UiPaintTable,
	data: UiDrawList,
	system: TextSystem,
	glyphs: UiGlyphCurves,
	arena: bumpalo::Bump,
	/// Retained across rebuilds like the render pass's built geometry storage.
	built: UiBuilt,
	staging: Vec<u8>,
}

impl CpuFrame {
	/// Exercises the real builders together, then copies their output into CPU staging storage.
	fn rebuild(&mut self, render: &engine::Render) {
		self.arena.reset();
		self.staging.clear();
		self.masks.clear();
		self.paints.clear();
		update_from_render(render, &mut self.data);
		let text = build_ui_slug_geometry(
			&self.data,
			viewport(),
			&mut self.system,
			&mut self.glyphs,
			&mut self.masks,
			&self.arena,
			None,
		);
		build_ui_primitives(
			&self.data,
			viewport(),
			&self.arena,
			&mut self.built,
			Some(&mut self.caches),
			&mut self.masks,
			&mut self.paints,
			Some(&text),
			None,
			None,
		);
		assert!(!self.built.truncated && self.built.dropped_glyphs == 0);
		self.staging.extend_from_slice(bytemuck::cast_slice(&self.built.primitives));
		self.staging.extend_from_slice(bytemuck::cast_slice(self.masks.entries()));
		self.staging.extend_from_slice(bytemuck::cast_slice(self.paints.entries()));
		black_box((&self.staging, &self.built.steps));
	}
}

#[divan::bench(args = [100, 1000])]
/// Combines adoption, warm primitive building, and CPU staging copies for changed frames.
fn changed_mixed_frame(bencher: Bencher, count: usize) {
	let renders = [scene(count, Scene::Mixed, false), scene(count, Scene::Mixed, true)];
	let mut frame = CpuFrame {
		caches: UiGeometryCaches::default(),
		masks: UiMaskTable::default(),
		paints: UiPaintTable::default(),
		data: UiDrawList::default(),
		system: TextSystem::new(),
		glyphs: UiGlyphCurves::new(UI_SLUG_CURVE_CAPACITY, UI_SLUG_BAND_CAPACITY),
		arena: bumpalo::Bump::new(),
		built: UiBuilt::default(),
		staging: Vec::new(),
	};
	for render in &renders {
		frame.rebuild(render);
	}
	let mut index = 0;
	bencher.bench_local(|| {
		index ^= 1;
		frame.rebuild(black_box(&renders[index]));
	});
}
