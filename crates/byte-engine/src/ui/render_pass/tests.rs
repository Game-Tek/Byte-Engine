use std::mem::{align_of, offset_of, size_of};

use besl::vm::{Buffer, ExecutableProgram, Place, Texture, Value};
use utils::{Extent, RGBA};

use super::Rotation;
use super::{
	CURVE_QUADRATIC_TOLERANCE_PIXELS, ContainerShape, DrawClip, DrawClipMask, MAX_CURVE_PIECES, MAX_UI_PRIMITIVES,
	SECTOR_FULL_TURN, SHAPE_STROKED, Sector, TRAPEZOID_VERTICAL, Trapezoid, UI_BLUR_GAUSSIAN_PAIR_COUNT,
	UI_BLUR_GAUSSIAN_SUPPORT, UI_BLUR_HALF_DOWNSCALE, UI_CURVE_CAP_END, UI_CURVE_CAP_START, UI_KIND_BLUR,
	UI_KIND_CURVE, UI_KIND_IMAGE, UI_KIND_INSET_SHADOW, UI_KIND_RECT, UI_KIND_SAMPLED_SHADOW, UI_KIND_SECTOR, UI_KIND_SHADOW,
	UI_KIND_TRAPEZOID, UI_SLUG_BAND_CAPACITY, UI_SLUG_CURVE_CAPACITY, UiBlurDrawElement, UiBlurFilterPush,
	UiBlurHalfPathRegions, UiBlurKernel, UiBlurPathRegions, UiClipMaskEntry, UiCurveDrawElement, UiDrawElement, UiDrawList,
	UiDrawMotion, UiDrawPlace, UiGlyphCurves, UiImageDrawElement, UiMaskTable, UiMotionBlur, UiPaint, UiPaintEntry,
	UiPaintTable, UiPixelRegion, UiPrimitive, UiPrimitives, UiStep, UiTextDrawElement, blur_backdrop_reads,
	blur_full_dispatch_regions, blur_half_dispatch_regions, blur_half_extent, blur_half_sigma, blur_image_extent,
	blur_resolution_mix, blur_sigma, blur_uses_full_resolution, blur_uses_half_resolution, blur_window,
	build_ui_primitives_uncached, build_ui_slug_geometry, clear_primitive, curve_bits, curve_piece_count,
	draw_clip_mask_from_layout, half, largest, shape_bits, update_from_render,
};
use crate::rendering::{
	render_pass::simple_compute,
	shaders::shader_vm_test::{assert_rgba_close, compile as compile_shader_vm, empty_image, link_program, rgba, run_at},
};
use crate::ui::components::image::ImageSource;
use crate::ui::{
	EvaluationContext,
	components::curve::{CurvePoint, CurveSegment},
	flow::Size,
	font::TextSystem,
	layout::engine::Engine,
	style::{ConcreteLayer, ConcreteStyle, EdgeFeather, LayerKind},
};

const UI_BLUR_DOWNSAMPLE_BESL: &str = include_str!("../../../assets/rendering/ui/backdrop-blur-downsample.besl");
const UI_BLUR_FILTER_BESL: &str = include_str!("../../../assets/rendering/ui/backdrop-blur-filter.besl");
const UI_VERTEX_BESL: &str = include_str!("../../../assets/rendering/ui/ui-vertex.besl");
const UI_FRAGMENT_BESL: &str = include_str!("../../../assets/rendering/ui/ui-fragment.besl");
const UI_MOVING_FRAGMENT_BESL: &str = include_str!("../../../assets/rendering/ui/ui-moving-fragment.besl");

fn assert_vec2_close(actual: [f32; 2], expected: [f32; 2]) {
	assert!((actual[0] - expected[0]).abs() < 0.0001 && (actual[1] - expected[1]).abs() < 0.0001, "{actual:?} != {expected:?}");
}

fn assert_vec4_close(actual: [f32; 4], expected: [f32; 4]) {
	for (a, e) in actual.into_iter().zip(expected) {
		assert!((a - e).abs() < 0.0001, "expected {e}, found {a}");
	}
}

fn compile_ui_blur_shader(source: &str) -> ExecutableProgram {
	let builtins = besl::Builtins::new();
	compile_shader_vm(&simple_compute::compile_test_program(&builtins, source))
}

#[derive(Debug, Clone, Copy, Default)]
struct UiVaryings {
	primitive: u32,
	pixel_position: [f32; 2],
	uv: [f32; 2],
	curve_from: [f32; 4],
	curve_to: [f32; 2],
	backdrop_position: Option<[f32; 2]>,
}

fn masked(mut primitive: UiPrimitive, mask: u32) -> UiPrimitive {
	primitive.set_mask(mask);
	primitive
}

fn vm_array(executable: &ExecutableProgram, name: &str, count: usize) -> Buffer {
	executable.array_buffer(name, count.max(1))
}

fn vm_half(values: [f16; 4]) -> [half::f16; 4] {
	values.map(|value| half::f16::from_bits(value.to_bits()))
}

fn vm_masks(executable: &ExecutableProgram, masks: &[UiClipMaskEntry]) -> Buffer {
	let mut buf = vm_array(executable, "masks", masks.len());
	for (i, m) in masks.iter().enumerate() {
		for (name, val) in [
			("clip", m.clip),
			("rect", m.rect),
			("edges", m.edges),
			("corner", m.corner),
			("corners_across", m.corners_across),
			("corners_down", m.corners_down),
			("rotation", m.rotation),
		] {
			buf.write(Place::from(i).member(name), Value::Vec4F(val)).unwrap();
		}
	}
	buf
}

fn vm_primitives(executable: &ExecutableProgram, primitives: &[UiPrimitive]) -> Buffer {
	let mut buf = vm_array(executable, "primitives", primitives.len());
	for (i, p) in primitives.iter().enumerate() {
		for (name, val) in [
			("bounds", Value::Vec4F(p.bounds)),
			("color", Value::Vec4F16(vm_half(p.color))),
			("a", Value::Vec4F(p.a)),
			("radii", Value::Vec4F16(vm_half(p.radii))),
			("sides", Value::Vec4F16(vm_half(p.sides))),
			("header", Value::U32(p.header)),
			("data0", Value::U32(p.data0)),
		] {
			buf.write(Place::from(i).member(name), val).unwrap();
		}
	}
	buf
}

fn vm_paints(executable: &ExecutableProgram, paints: &[UiPaintEntry]) -> Buffer {
	let mut buf = vm_array(executable, "paints", paints.len());
	for (i, p) in paints.iter().enumerate() {
		for (name, val) in [
			("axis", Value::Vec4F(p.axis)),
			("color_end", Value::Vec4F16(vm_half(p.color_end))),
			("unused", Value::Vec4F16(vm_half(p.unused))),
		] {
			buf.write(Place::from(i).member(name), val).unwrap();
		}
	}
	buf
}

struct UiFragmentVm {
	executable: ExecutableProgram,
	primitives: Buffer,
	masks: Buffer,
	paints: Buffer,
	glyph_curves: Buffer,
	glyph_bands: Buffer,
}

impl UiFragmentVm {
	fn new(primitives: &[UiPrimitive], masks: &[UiClipMaskEntry], glyphs: Option<&UiGlyphCurves>) -> Self {
		Self::with_source(UI_FRAGMENT_BESL, primitives, masks, glyphs)
	}

	fn moving(primitives: &[UiPrimitive], masks: &[UiClipMaskEntry], glyphs: Option<&UiGlyphCurves>) -> Self {
		Self::with_source(UI_MOVING_FRAGMENT_BESL, primitives, masks, glyphs)
	}

	fn with_source(source: &str, primitives: &[UiPrimitive], masks: &[UiClipMaskEntry], glyphs: Option<&UiGlyphCurves>) -> Self {
		let builtins = besl::Builtins::new();
		let executable = compile_shader_vm(&link_program(&builtins, source, "UI fragment shader"));
		let primitives = vm_primitives(&executable, primitives);
		let masks = vm_masks(&executable, masks);
		let paints = vm_paints(&executable, UiPaintTable::default().entries());
		let (curves, bands) = glyphs.map_or((&[][..], &[][..]), |g| (g.curves(), g.bands()));
		let mut glyph_curves = vm_array(&executable, "glyph_curves", curves.len());
		for (i, &pts) in curves.iter().enumerate() {
			glyph_curves.write(Place::from(i).member("points"), Value::Vec4F(pts)).unwrap();
		}
		let mut glyph_bands = vm_array(&executable, "glyph_bands", bands.len());
		for (i, &val) in bands.iter().enumerate() {
			glyph_bands.write(Place::from(i).member("value"), Value::U32(val)).unwrap();
		}
		Self { executable, primitives, masks, paints, glyph_curves, glyph_bands }
	}

	fn with_paints(mut self, paints: &UiPaintTable) -> Self {
		self.paints = vm_paints(&self.executable, paints.entries());
		self
	}

	fn at(&mut self, primitive: u32, pixel_position: [f32; 2]) -> [f32; 4] {
		self.run(UiVaryings { primitive, pixel_position, ..UiVaryings::default() }, &mut [])
	}

	fn run(&mut self, varyings: UiVaryings, textures: &mut [(&str, u32, &mut Texture)]) -> [f32; 4] {
		let inputs = [
			Value::Vec2F(varyings.backdrop_position.unwrap_or(varyings.pixel_position)),
			Value::Vec4F(varyings.curve_from),
			Value::Vec2F(varyings.curve_to),
			Value::Vec2F(varyings.pixel_position),
			Value::U32(varyings.primitive),
			Value::Vec2F(varyings.uv),
		];
		let mut desc = self.executable.bindings();
		desc.bind_buffer("primitives", &mut self.primitives);
		desc.bind_buffer("masks", &mut self.masks);
		desc.bind_buffer("paints", &mut self.paints);
		desc.bind_buffer("glyph_curves", &mut self.glyph_curves);
		desc.bind_buffer("glyph_bands", &mut self.glyph_bands);
		for (name, elem, tex) in textures.iter_mut() {
			desc.bind_texture((*name, *elem), tex);
		}
		for (loc, input) in inputs.into_iter().enumerate() {
			desc.set_input(loc as u8, input);
		}
		self.executable.run_main(&mut desc).unwrap();
		desc.output(0).unwrap().try_into().unwrap()
	}
}

struct UiVertexVm {
	executable: ExecutableProgram,
	primitives: Buffer,
	masks: Buffer,
	viewport: [f32; 2],
}

impl UiVertexVm {
	fn new(primitives: &[UiPrimitive], masks: &[UiClipMaskEntry], viewport: [f32; 2]) -> Self {
		let builtins = besl::Builtins::new();
		let executable = compile_shader_vm(&link_program(&builtins, UI_VERTEX_BESL, "UI vertex shader"));
		let primitives = vm_primitives(&executable, primitives);
		let masks = vm_masks(&executable, masks);
		Self { executable, primitives, masks, viewport }
	}

	fn run(&mut self, first: u32, vertex_index: u32) -> ([f32; 4], UiVaryings) {
		let mut push = self.executable.push_constant_buffer();
		push.write("viewport", Value::Vec2F(self.viewport)).unwrap();
		push.write("first", Value::U32(first)).unwrap();
		let mut desc = self.executable.bindings();
		desc.bind_buffer("primitives", &mut self.primitives);
		desc.bind_buffer("masks", &mut self.masks);
		desc.bind_push_constant(&mut push);
		desc.set_vertex_index(vertex_index);
		self.executable.run_main(&mut desc).unwrap();
		let vec2 = |loc: u8| -> [f32; 2] { desc.output(loc).unwrap().try_into().unwrap() };
		let vec4 = |loc: u8| -> [f32; 4] { desc.output(loc).unwrap().try_into().unwrap() };
		let primitive: u32 = desc.output(4).unwrap().try_into().unwrap();
		(
			desc.position().unwrap(),
			UiVaryings {
				primitive,
				pixel_position: vec2(3),
				uv: vec2(5),
				backdrop_position: Some(vec2(0)),
				curve_from: vec4(1),
				curve_to: vec2(2),
			},
		)
	}

	fn quad(&mut self, primitive: u32) -> ([[f32; 2]; 4], UiVaryings) {
		let corners = [0, 1, 2, 4].map(|v| self.run(primitive, v).1.pixel_position);
		(corners, self.run(primitive, 0).1)
	}
}

fn rasterize_primitive(
	vertex: &mut UiVertexVm,
	fragment: &mut UiFragmentVm,
	primitive: u32,
	mut shade: impl FnMut([i32; 2], [f32; 4]),
) {
	let (corners, varyings) = vertex.quad(primitive);
	let min = |axis: usize| corners.iter().map(|c| c[axis]).fold(f32::INFINITY, f32::min);
	let max = |axis: usize| corners.iter().map(|c| c[axis]).fold(f32::NEG_INFINITY, f32::max);
	for y in min(1).floor() as i32..max(1).ceil() as i32 {
		for x in min(0).floor() as i32..max(0).ceil() as i32 {
			let center = [x as f32 + 0.5, y as f32 + 0.5];
			let inside = (0..4).all(|edge| {
				let (from, to) = (corners[edge], corners[(edge + 1) % 4]);
				(to[0] - from[0]) * (center[1] - from[1]) - (to[1] - from[1]) * (center[0] - from[0]) >= 0.0
			});
			if inside {
				shade([x, y], fragment.run(UiVaryings { pixel_position: center, backdrop_position: None, ..varyings }, &mut []));
			}
		}
	}
}

fn blur_region_push_constant(executable: &ExecutableProgram, origin: [u32; 2], extent: [u32; 2]) -> Buffer {
	let mut push = executable.push_constant_buffer();
	push.write("origin", Value::Vec2U(origin)).unwrap();
	push.write("extent", Value::Vec2U(extent)).unwrap();
	push
}

fn blur_draw_element(position: [f32; 2], size: [f32; 2], radius: f32) -> UiBlurDrawElement {
	UiBlurDrawElement {
		place: UiDrawPlace { position, size, ..Default::default() },
		color: [1.0; 4],
		corner_radii: [0.0; 4],
		corner_exponent: 2.0,
		shape: None,
		fade: EdgeFeather::none(),
		radius,
		path: None,
		shadow: None,
	}
}

fn blurs_list(layout_size: [f32; 2], blurs: Vec<UiBlurDrawElement>) -> UiDrawList {
	UiDrawList { layout_size, blurs, ..UiDrawList::default() }
}

fn draw_element(corner_radius: f32, corner_exponent: f32) -> UiDrawElement {
	UiDrawElement {
		place: UiDrawPlace { size: [50.0, 50.0], ..Default::default() },
		paint: UiPaint::flat([1.0; 4]),
		corner_radii: [corner_radius; 4],
		corner_exponent,
		shape: None,
		fade: EdgeFeather::none(),
		layer_kind: LayerKind::Fill,
		stroke_widths: [0.0; 4],
	}
}

fn elements_list(layout_size: [f32; 2], elements: Vec<UiDrawElement>) -> UiDrawList {
	UiDrawList { layout_size, elements, ..UiDrawList::default() }
}

fn curve_element(segments: Vec<CurveSegment>) -> UiCurveDrawElement {
	UiCurveDrawElement {
		place: UiDrawPlace { size: [100.0, 100.0], ..Default::default() },
		paint: UiPaint::flat([1.0; 4]),
		stroke_width: 4.0,
		segments,
	}
}

fn image_pixels(width: u32, height: u32) -> Vec<u8> {
	vec![255; width as usize * height as usize * 4]
}

fn build<'a>(
	draw_list: &UiDrawList,
	viewport: Extent,
	arena: &'a bumpalo::Bump,
) -> (Vec<UiPrimitive>, UiPrimitives<'a>, UiMaskTable, UiPaintTable) {
	let (mut masks, mut paints) = (UiMaskTable::default(), UiPaintTable::default());
	let output = build_ui_primitives_uncached(draw_list, viewport, arena, Vec::new(), &mut masks, &mut paints);
	assert_eq!(output.primitives[0], clear_primitive(viewport));
	(output.primitives[1..].to_vec(), output, masks, paints)
}

fn render_draw_list(size: Size, root: impl AsyncFnOnce(&mut EvaluationContext) + 'static) -> UiDrawList {
	let mut engine = Engine::new();
	engine.mount(root);
	let arena = bumpalo::Bump::new();
	engine.evaluate(size, &arena);
	let mut draw_list = UiDrawList::default();
	update_from_render(engine.render(), &mut draw_list);
	draw_list
}

struct UiRectFragment {
	color: [f32; 4],
	gradient: Option<([f32; 4], [f32; 4])>,
	pixel_position: [f32; 2],
	rect: [f32; 4],
	corner_radius: f32,
	corner_exponent: f32,
	stroke_width: f32,
	corner_radii: Option<[f32; 4]>,
	stroke_sides: Option<[f32; 4]>,
	mask: Option<UiClipMaskEntry>,
}

impl Default for UiRectFragment {
	fn default() -> Self {
		Self {
			color: [0.2, 0.4, 0.6, 0.8],
			gradient: None,
			pixel_position: [50.0, 50.0],
			rect: [0.0, 0.0, 100.0, 100.0],
			corner_radius: 12.0,
			corner_exponent: 2.0,
			stroke_width: 0.0,
			corner_radii: None,
			stroke_sides: None,
			mask: None,
		}
	}
}

fn run_ui_rect_fragment_vm(values: UiRectFragment) -> [f32; 4] {
	let radii = values.corner_radii.unwrap_or([values.corner_radius; 4]);
	let sides = values.stroke_sides.unwrap_or([values.stroke_width; 4]);
	let mut paints = UiPaintTable::default();
	let mut rectangle = UiPrimitive {
		bounds: [values.rect[0], values.rect[1], values.rect[0] + values.rect[2], values.rect[1] + values.rect[3]],
		color: half(values.color),
		a: values.rect,
		radii: half(radii),
		sides: half(sides),
		header: UI_KIND_RECT,
		data0: shape_bits(values.corner_exponent, largest(radii) >= 0.0001, largest(sides) > 0.0),
	};
	rectangle.set_mask(values.mask.is_some() as u32);
	if let Some((color_end, axis)) = values.gradient {
		rectangle.set_paint(paints.push(UiPaintEntry { axis, color_end: half(color_end), ..UiPaintEntry::default() }));
	}
	let masks = [UiClipMaskEntry::NONE, values.mask.unwrap_or(UiClipMaskEntry::NONE)];
	UiFragmentVm::new(&[rectangle], &masks, None).with_paints(&paints).at(0, values.pixel_position)
}

mod blur;
mod cpu;
mod damage;
mod draw_list;
mod motion;
mod records;
mod shapes;
mod subtree;

#[test]
fn adopted_coverage_is_given_in_fractions_of_the_frame() {
	let frame_allocator = bumpalo::Bump::new();
	let mut engine = Engine::new();
	engine.mount(async |ctx| {
		let mut root = ctx.element("root").container(|c| c.clip(false)).await;
		root.element("panel").container(|c| {
			c.size(21.into()).absolute_position(10, 10).style(ConcreteLayer::default().color(RGBA::new(0.1, 0.1, 0.1, 1.0).into()))
		}).await;
		root.element("glass").container(|c| {
			c.size(21.into()).absolute_position(51, 51).style(ConcreteLayer::default().backdrop_blur(8.0))
		}).await;
	});
	engine.evaluate(Size::new(100, 100), &frame_allocator);
	let mut adopted = super::AdoptedRender::default();
	assert!(adopted.adopt(engine.render()));
	assert_eq!(adopted.coverage().opaque(), [[0.1, 0.1, 0.31, 0.31]]);
	assert_eq!(adopted.coverage().blurred(), [[0.51, 0.51, 0.72, 0.72]]);
}
