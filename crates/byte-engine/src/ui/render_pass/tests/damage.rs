//! Damage regions, damage-filtered primitives, and the compute shader that composites the layer.

use besl::vm::{Texture, Value};
use utils::Extent;

use super::super::*;
use crate::rendering::{
	render_pass::simple_compute,
	shaders::shader_vm_test::{assert_rgba_close, compile as compile_shader_vm, rgba, run_at},
};
use crate::ui::components::image::ImageSource;
use crate::ui::{Size, flow::Location3, geometry::Geometry};

const UI_COMPOSITE_BESL: &str = include_str!("../../../../assets/rendering/ui/composite.besl");
const UI_LAYER_COMPOSITE_BESL: &str = include_str!("../../../../assets/rendering/ui/layer-composite.besl");

fn region(x: u32, y: u32, width: u32, height: u32) -> UiPixelRegion {
	UiPixelRegion { origin: [x, y], extent: Extent::rectangle(width, height) }
}

fn element(order: u32, position: [f32; 2], size: [f32; 2]) -> UiDrawElement {
	UiDrawElement { place: UiDrawPlace { order, position, size, ..Default::default() }, ..super::draw_element(0.0, 2.0) }
}

#[test]
fn layout_damage_becomes_padded_pixel_regions() {
	let viewport = Extent::rectangle(200, 100);
	let margin = UI_DAMAGE_MARGIN_PIXELS as u32;
	let mut out = Vec::new();
	pixel_damage(&[Geometry::new(Location3::new(10.0, 10.0, 0), Size::new(5.0, 5.0))], [100.0, 50.0], viewport, &mut out);
	assert_eq!(out, [region(20 - margin, 20 - margin, 10 + margin * 2, 10 + margin * 2)]);

	out.clear();
	pixel_damage(&[Geometry::new(Location3::new(-10.0, 0.0, 0), Size::new(200.0, 1.0))], [100.0, 50.0], viewport, &mut out);
	assert_eq!((out[0].origin, out[0].end()), ([0, 0], [200, 2 + margin]));
}

#[test]
fn overlapping_damage_merges_and_large_damage_becomes_full() {
	let viewport = Extent::square(100);
	let mut damage = vec![region(0, 0, 10, 10), region(5, 5, 10, 10), region(50, 50, 5, 5), region(0, 0, 0, 3)];
	merge_damage(&mut damage, viewport);
	assert_eq!(damage, [region(0, 0, 15, 15), region(50, 50, 5, 5)]);

	let inputs: Vec<_> = (0..MAX_UI_DAMAGE_REGIONS as u32 + 1).map(|i| region(i * 10, 0, 5, 5)).collect();
	let mut damage = inputs.clone();
	merge_damage(&mut damage, viewport);
	assert_eq!(damage.len(), MAX_UI_DAMAGE_REGIONS);
	assert!(inputs.iter().all(|input| damage.iter().any(|merged| merged.contains(*input))), "{damage:?}");

	// Distant corners stay separate when only a local pair needs to merge to stay under MAX_UI_DAMAGE_REGIONS.
	let mut spread = vec![
		region(0, 0, 5, 5),
		region(0, 8, 5, 5),
		region(90, 0, 5, 5),
		region(50, 0, 5, 5),
		region(90, 90, 5, 5),
	];
	merge_damage(&mut spread, viewport);
	assert_eq!(spread.len(), MAX_UI_DAMAGE_REGIONS);
	assert!(spread.iter().map(|r| r.area()).sum::<u64>() < 200, "distant corners collapsed: {spread:?}");

	let mut damage = vec![region(0, 0, 80, 80)];
	merge_damage(&mut damage, viewport);
	assert_eq!(damage, [UiPixelRegion::full(viewport)]);
}

fn blur_element(position: [f32; 2], size: [f32; 2], radius: f32) -> UiBlurDrawElement {
	let mut blur = super::blur_draw_element(position, size, radius);
	blur.place.order = 1;
	blur
}

fn blur_list(blurs: Vec<UiBlurDrawElement>) -> UiDrawList {
	super::blurs_list([400.0; 2], blurs)
}

#[test]
fn blur_footprints_over_a_scene_cover_the_kernel_reads_every_frame() {
	let viewport = Extent::square(400);
	let draw_list = blur_list(vec![blur_element([100.0; 2], [50.0; 2], 8.0)]);
	let mut out = Vec::new();
	blur_footprints(&draw_list, viewport, Some(&Default::default()), &mut out);
	let sigma = blur_sigma(8.0);
	let margin = blur_read_margin(sigma);
	assert_eq!(out, [region(100 - margin, 100 - margin, 50 + margin * 2, 50 + margin * 2)]);
	let bounds = [100.0, 100.0, 150.0, 150.0];
	let (full_s, half_s) = (UiBlurKernel::gaussian(sigma).support, UiBlurKernel::gaussian(blur_half_sigma(sigma)).support);
	let reads = blur_backdrop_reads(
		(blur_full_dispatch_regions(bounds, viewport, full_s), full_s),
		blur_half_dispatch_regions(bounds, viewport, half_s),
		blur_resolution_mix(sigma),
		viewport,
	);
	assert!(out[0].contains(reads));
}

#[test]
fn a_blur_whose_whole_footprint_is_over_opaque_ui_does_not_follow_the_scene() {
	let viewport = Extent::square(400);
	let draw_list = blur_list(vec![blur_element([100.0; 2], [50.0; 2], 8.0)]);
	let margin = blur_read_margin(blur_sigma(8.0));
	let footprint = region(100 - margin, 100 - margin, 50 + margin * 2, 50 + margin * 2);
	let damage = |panel: [f32; 4], damage: &[UiPixelRegion]| {
		let mut damage = damage.to_vec();
		let coverage = crate::rendering::ScreenCoverage::default().with_opaque(panel.map(|edge| edge / 400.0));
		blur_footprints(&draw_list, viewport, Some(&coverage), &mut damage);
		damage
	};
	assert!(damage([0.0, 0.0, 300.0, 300.0], &[]).is_empty());
	// A panel that ends inside the kernel's reach lets the scene into the blur.
	assert_eq!(damage([0.0, 0.0, 150.0, 300.0], &[]), [footprint]);
	// Damage to the panel itself still redoes the blur.
	let touch = region(120, 120, 1, 1);
	assert_eq!(damage([0.0, 0.0, 300.0, 300.0], &[touch]), [touch, footprint]);

	// Two overlapping opaque bands (as a rounded drawer emits) also hide the scene together.
	let mut split = Vec::new();
	let two_bands = crate::rendering::ScreenCoverage::default()
		.with_opaque([0.0, 0.0, 130.0 / 400.0, 300.0 / 400.0])
		.with_opaque([120.0 / 400.0, 0.0, 300.0 / 400.0, 300.0 / 400.0]);
	blur_footprints(&draw_list, viewport, Some(&two_bands), &mut split);
	assert!(split.is_empty(), "two overlapping opaque rects should cover footprint: {split:?}");
}

#[test]
fn undamaged_backdrop_blurs_do_not_emit_blur_steps_or_primitives() {
	let arena = bumpalo::Bump::new();
	let draw_list = blur_list(vec![
		blur_element([10.0, 10.0], [30.0, 30.0], 8.0),
		blur_element([300.0, 300.0], [30.0, 30.0], 8.0),
	]);
	let mut output = UiBuilt::default();
	let damage = [region(290, 290, 50, 50)];
	build_ui_primitives(
		&draw_list,
		Extent::square(400),
		&arena,
		&mut output,
		None,
		&mut UiMaskTable::default(),
		&mut UiPaintTable::default(),
		None,
		None,
		Some(&damage),
	);
	let blur_steps = output.steps.iter().filter(|step| matches!(step, UiStep::Blur(_))).count();
	assert_eq!(blur_steps, 1, "only the damaged blur should emit a blur step");
	assert_eq!(output.primitives.len(), 2, "clear quad + 1 damaged blur primitive");
	assert_eq!(output.primitives[1].bounds[0], 300.0);
}

#[test]
fn damage_a_blur_reads_redoes_it_and_every_blur_its_footprint_reaches() {
	let viewport = Extent::square(400);
	let draw_list = blur_list(vec![
		blur_element([180.0, 100.0], [50.0; 2], 8.0),
		blur_element([100.0, 320.0], [40.0; 2], 8.0),
		blur_element([100.0, 100.0], [50.0; 2], 8.0),
	]);
	let margin = blur_read_margin(blur_sigma(8.0));
	let touch = region(100 - margin, 120, 1, 1);
	let mut damage = vec![touch];
	blur_footprints(&draw_list, viewport, None, &mut damage);
	assert_eq!(damage, [
		touch,
		region(100 - margin, 100 - margin, 50 + margin * 2, 50 + margin * 2),
		region(180 - margin, 100 - margin, 50 + margin * 2, 50 + margin * 2),
	]);

	let far = region(300, 300, 20, 20);
	let mut damage = vec![far];
	blur_footprints(&draw_list, viewport, None, &mut damage);
	assert_eq!(damage, [far]);
	damage.clear();
	blur_footprints(&draw_list, viewport, None, &mut damage);
	assert!(damage.is_empty());
}

#[test]
fn only_elements_touching_damage_get_primitives() {
	let arena = bumpalo::Bump::new();
	let draw_list = UiDrawList {
		layout_size: [100.0; 2],
		elements: vec![element(1, [0.0; 2], [10.0; 2]), element(2, [50.0; 2], [10.0; 2])],
		..Default::default()
	};
	let drawn = |damage: Option<&[UiPixelRegion]>| -> Vec<f32> {
		let mut output = UiBuilt::default();
		build_ui_primitives(&draw_list, Extent::square(100), &arena, &mut output, None, &mut UiMaskTable::default(), &mut UiPaintTable::default(), None, None, damage);
		output.primitives[1..].iter().map(|p| p.bounds[0]).collect()
	};
	assert_eq!(drawn(None), [0.0, 50.0]);
	assert_eq!(drawn(Some(&[region(55, 55, 2, 2)])), [50.0]);
	assert_eq!(drawn(Some(&[region(12, 12, 2, 2)])), [0.0]);
	assert!(drawn(Some(&[])).is_empty());
	assert!(damage_intersects(None, [1000.0, 1000.0, 1001.0, 1001.0]));
}

fn run_composite(source: &str, mut scene: Option<&mut Texture>, images: &mut [(&str, &mut Texture)], region: UiPixelRegion, target: Option<[u32; 2]>, threads: u32) {
	let builtins = besl::Builtins::new();
	let program = compile_shader_vm(&simple_compute::compile_test_program(&builtins, source));
	let mut push = program.push_constant_buffer();
	push.write("origin", Value::Vec2U(region.origin)).unwrap();
	push.write("extent", Value::Vec2U(region.push_extent())).unwrap();
	if let Some(target) = target {
		push.write("target", Value::Vec2U(target)).unwrap();
	}
	for x in 0..threads {
		let mut desc = program.bindings();
		if let Some(scene) = scene.as_deref_mut() {
			desc.bind_texture("scene", scene);
		}
		for (name, image) in images.iter_mut() {
			desc.bind_image(*name, image);
		}
		desc.bind_push_constant(&mut push);
		run_at(&program, &mut desc, [x, 0]);
	}
}

#[test]
fn composite_besl_vm_places_the_premultiplied_layer_inside_the_region() {
	let layer = || Texture::from_texels(3, 1, &[[0.0, 0.5, 0.0, 0.5], [0.0; 4], [0.0, 0.5, 0.0, 0.5]]);
	let unwritten = || Texture::from_texels(3, 1, &[[9.0; 4]; 3]);

	let mut scene = Texture::from_texels(3, 1, &[[1.0, 0.0, 0.0, 1.0], [0.0, 0.0, 1.0, 1.0], [1.0, 0.0, 0.0, 1.0]]);
	let (mut over, mut result) = (layer(), unwritten());
	run_composite(UI_COMPOSITE_BESL, Some(&mut scene), &mut [("layer", &mut over), ("result", &mut result)], region(0, 0, 2, 1), None, 3);
	assert_rgba_close(rgba(&result, [0, 0]), [0.5, 0.5, 0.0, 1.0], 0.0001);
	assert_rgba_close(rgba(&result, [1, 0]), [0.0, 0.0, 1.0, 1.0], 0.0001);
	assert_rgba_close(rgba(&result, [2, 0]), [9.0; 4], 0.0);

	let (mut over, mut result) = (layer(), unwritten());
	run_composite(UI_LAYER_COMPOSITE_BESL, None, &mut [("layer", &mut over), ("result", &mut result)], region(0, 0, 2, 1), None, 3);
	assert_rgba_close(rgba(&result, [0, 0]), [0.0, 0.5, 0.0, 1.0], 0.0001);
	assert_rgba_close(rgba(&result, [1, 0]), [0.0, 0.0, 0.0, 1.0], 0.0001);
	assert_rgba_close(rgba(&result, [2, 0]), [9.0; 4], 0.0);
}

#[test]
fn composite_besl_vm_writes_a_blur_backdrop_where_its_window_starts() {
	let mut scene = Texture::from_texels(4, 1, &[[1.0, 0.0, 0.0, 1.0]; 4]);
	let mut layer = Texture::from_texels(4, 1, &[[0.0; 4], [0.0; 4], [0.0, 0.5, 0.0, 0.5], [0.0; 4]]);
	let mut result = Texture::from_texels(2, 1, &[[9.0; 4]; 2]);
	run_composite(UI_COMPOSITE_BESL, Some(&mut scene), &mut [("layer", &mut layer), ("result", &mut result)], region(2, 0, 2, 1), Some([2, 0]), 2);
	assert_rgba_close(rgba(&result, [0, 0]), [0.5, 0.5, 0.0, 1.0], 0.0001);
	assert_rgba_close(rgba(&result, [1, 0]), [1.0, 0.0, 0.0, 1.0], 0.0001);
}

#[allow(unsafe_code, clippy::undocumented_unsafe_blocks, reason = "UI tests manufacture an opaque GHI handle without exposing a production constructor.")]
fn gpu_image(value: u64) -> ghi::ImageHandle {
	assert_ne!(value, 0);
	// SAFETY: `ImageHandle` is a transparent wrapper over the nonzero opaque `u64` handle representation GHI uses.
	unsafe { std::mem::transmute(value) }
}

fn image_element(order: u32, position: [f32; 2], size: [f32; 2], source: ImageSource) -> UiImageDrawElement {
	UiImageDrawElement {
		place: UiDrawPlace { order, position, size, ..Default::default() },
		image_id: u64::from(order),
		version: 0,
		source_width: 1,
		source_height: 1,
		source,
		opacity: 1.0,
	}
}

#[test]
fn gpu_images_are_redrawn_every_frame_and_bitmaps_only_when_they_change() {
	let viewport = Extent::square(400);
	let draw_list = UiDrawList {
		layout_size: [400.0; 2],
		images: vec![
			image_element(1, [100.0; 2], [50.0, 40.0], ImageSource::Gpu(gpu_image(7))),
			image_element(2, [200.0; 2], [50.0; 2], ImageSource::Pixels(vec![255; 4].into())),
		],
		..Default::default()
	};
	let mut out = Vec::new();
	gpu_image_footprints(&draw_list, viewport, &mut out);
	let margin = UI_DAMAGE_MARGIN_PIXELS as u32;
	assert_eq!(out, [region(100 - margin, 100 - margin, 50 + margin * 2, 40 + margin * 2)]);
}

#[test]
fn blur_images_grow_in_steps_with_the_viewports_parity_and_never_shrink() {
	let viewport = Extent::rectangle(1920, 1081);
	let first = blur_image_extent(Extent::square(0), [70, 30], viewport);
	assert_eq!(first, Extent::rectangle(128, 65));
	assert_eq!(blur_image_extent(first, [10, 10], viewport), first);
	assert_eq!(blur_image_extent(first, [130, 64], viewport), Extent::rectangle(192, 129));
	assert_eq!(blur_image_extent(first, [4000, 4000], viewport), viewport);
}

#[test]
fn a_blur_window_starts_even_and_ends_on_the_far_edge_it_reaches() {
	let viewport = Extent::rectangle(400, 301);
	let inside = region(101, 50, 60, 40);
	let image = blur_image_extent(Extent::square(0), [60, 40], viewport);
	assert_eq!(blur_window(inside, viewport, image), [100, 50]);

	let corner = region(331, 250, 69, 51);
	let image = blur_image_extent(Extent::square(0), [69, 51], viewport);
	let window = blur_window(corner, viewport, image);
	assert_eq!([window[0] + image.width(), window[1] + image.height()], [400, 301]);
	assert!(window.iter().all(|origin| origin % 2 == 0));
}

#[test]
fn cached_static_scene_skips_follows_scene_blur_redamage_until_scene_or_ui_changes() {
	let viewport = Extent::square(400);
	let mut engine = engine::Engine::new();
	let allocator = bumpalo::Bump::new();
	engine.evaluate(Size::new(400.0, 400.0), &allocator);
	let revision = Some(engine.render().revision());
	let mut adopted = AdoptedRender {
		data: blur_list(vec![blur_element([40.0, 40.0], [80.0, 50.0], 10.0)]),
		revision,
		damage_base: revision,
		..AdoptedRender::default()
	};
	let mut damage = Vec::new();

	// When the underlying scene changed, the floating blur over the scene is re-damaged every frame.
	compute_frame_damage(&adopted, revision, Some(viewport), viewport, true, true, &mut damage);
	assert!(!damage.is_empty());

	// When the renderer restored an unchanged cached scene, the idle floating blur produces zero damage.
	compute_frame_damage(&adopted, revision, Some(viewport), viewport, true, false, &mut damage);
	assert!(damage.is_empty());

	// UI damage overlapping the blur still re-damages its footprint even while the scene is cached.
	adopted.damage_rects = vec![Geometry::new(Location3::new(50.0, 50.0, 0), Size::new(10.0, 10.0))];
	compute_frame_damage(&adopted, revision, Some(viewport), viewport, true, false, &mut damage);
	assert!(!damage.is_empty());
}
