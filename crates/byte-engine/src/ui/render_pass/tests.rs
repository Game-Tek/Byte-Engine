use std::mem::{align_of, offset_of, size_of};

use besl::vm::{Buffer, ExecutableProgram, Place, Texture, Value};
use utils::{Extent, RGBA};

use super::Rotation;
use super::{
	CURVE_QUADRATIC_TOLERANCE_PIXELS, DrawClip, DrawClipMask, MAX_CURVE_PIECES, MAX_UI_PRIMITIVES, SECTOR_FULL_TURN,
	SHAPE_STROKED, Sector, TRAPEZOID_VERTICAL, Trapezoid, UI_ATLAS_TEXTURE_SLOT, UI_BLUR_GAUSSIAN_PAIR_COUNT,
	UI_BLUR_GAUSSIAN_SUPPORT, UI_BLUR_HALF_DOWNSCALE, UI_CURVE_CAP_END, UI_CURVE_CAP_START, UI_KIND_ATLAS_GLYPH, UI_KIND_BLUR,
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
	components::curve::{CurvePoint, CurveSegment},
	flow::Size,
	font::TextSystem,
	layout::engine::{Context, ElementContext, Engine},
	style::{ConcreteLayer, ConcreteStyle, EdgeFeather, LayerKind},
};

const UI_BLUR_DOWNSAMPLE_BESL: &str = include_str!("../../../assets/rendering/ui/backdrop-blur-downsample.besl");
const UI_BLUR_FILTER_BESL: &str = include_str!("../../../assets/rendering/ui/backdrop-blur-filter.besl");
const UI_VERTEX_BESL: &str = include_str!("../../../assets/rendering/ui/ui-vertex.besl");
const UI_FRAGMENT_BESL: &str = include_str!("../../../assets/rendering/ui/ui-fragment.besl");
const UI_MOVING_FRAGMENT_BESL: &str = include_str!("../../../assets/rendering/ui/ui-moving-fragment.besl");

fn assert_vec2_close(actual: [f32; 2], expected: [f32; 2]) {
	assert!((actual[0] - expected[0]).abs() < 0.0001);
	assert!((actual[1] - expected[1]).abs() < 0.0001);
}

fn assert_vec4_close(actual: [f32; 4], expected: [f32; 4]) {
	for (actual, expected) in actual.into_iter().zip(expected) {
		assert!((actual - expected).abs() < 0.0001, "Expected {expected}, found {actual}");
	}
}

// Compiles one checked-in UI blur shader through the same shared scope used
// by production standalone compute shaders.
fn compile_ui_blur_shader(source: &str) -> ExecutableProgram {
	let builtins = besl::Builtins::new();
	compile_shader_vm(&simple_compute::compile_test_program(&builtins, source))
}

/// The `UiVaryings` struct is what the vertex stage hands one fragment.
#[derive(Debug, Clone, Copy, Default)]
struct UiVaryings {
	primitive: u32,
	pixel_position: [f32; 2],
	uv: [f32; 2],
	curve_from: [f32; 4],
	curve_to: [f32; 2],
	/// Where the blur images hold the pixel the quad's turn drew. `None` is an unrotated quad, with the images at
	/// the screen's origin, so it reads at `pixel_position`.
	backdrop_position: Option<[f32; 2]>,
}

fn vm_masks(executable: &ExecutableProgram, masks: &[UiClipMaskEntry]) -> Buffer {
	let mut mask_buffer = vm_array(executable, "masks", masks.len());
	for (index, mask) in masks.iter().enumerate() {
		for (name, value) in [
			("clip", mask.clip),
			("rect", mask.rect),
			("edges", mask.edges),
			("corner", mask.corner),
			("corners_across", mask.corners_across),
			("corners_down", mask.corners_down),
			("rotation", mask.rotation),
		] {
			mask_buffer
				.write(Place::from(index).member(name), Value::Vec4F(value))
				.expect("Failed to write a clip mask. The most likely cause is a changed clip mask layout.");
		}
	}
	mask_buffer
}

/// Returns `primitive` naming entry `mask` of the frame's mask table.
fn masked(mut primitive: UiPrimitive, mask: u32) -> UiPrimitive {
	primitive.set_mask(mask);
	primitive
}

/// Allocates at least one element so an empty upload still binds a valid VM buffer, as the render pass does.
fn vm_array(executable: &ExecutableProgram, name: &str, count: usize) -> Buffer {
	executable.array_buffer(name, count.max(1))
}

/// Converts four halves to the `half` crate's type, which the VM holds them as, with the same bits.
fn vm_half(values: [f16; 4]) -> [half::f16; 4] {
	values.map(|value| half::f16::from_bits(value.to_bits()))
}

// Mirrors primitive records into a VM buffer the way the render pass uploads them.
fn vm_primitives(executable: &ExecutableProgram, primitives: &[UiPrimitive]) -> Buffer {
	let mut buffer = vm_array(executable, "primitives", primitives.len());
	for (index, primitive) in primitives.iter().enumerate() {
		for (name, value) in [
			("bounds", Value::Vec4F(primitive.bounds)),
			("color", Value::Vec4F16(vm_half(primitive.color))),
			("a", Value::Vec4F(primitive.a)),
			("radii", Value::Vec4F16(vm_half(primitive.radii))),
			("sides", Value::Vec4F16(vm_half(primitive.sides))),
			("header", Value::U32(primitive.header)),
			("data0", Value::U32(primitive.data0)),
		] {
			buffer
				.write(Place::from(index).member(name), value)
				.expect("Failed to write a primitive. The most likely cause is a changed primitive record layout.");
		}
	}
	buffer
}

// Mirrors paint table entries into a VM buffer the way the render pass uploads them.
fn vm_paints(executable: &ExecutableProgram, paints: &[UiPaintEntry]) -> Buffer {
	let mut buffer = vm_array(executable, "paints", paints.len());
	for (index, paint) in paints.iter().enumerate() {
		for (name, value) in [
			("axis", Value::Vec4F(paint.axis)),
			("color_end", Value::Vec4F16(vm_half(paint.color_end))),
			("unused", Value::Vec4F16(vm_half(paint.unused))),
		] {
			buffer
				.write(Place::from(index).member(name), value)
				.expect("Failed to write a paint. The most likely cause is a changed paint entry layout.");
		}
	}
	buffer
}

/// The `UiFragmentVm` struct runs the production UI fragment shader on the records of one frame.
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

	/// Runs the fragment stage moving primitives draw with.
	fn moving(primitives: &[UiPrimitive], masks: &[UiClipMaskEntry], glyphs: Option<&UiGlyphCurves>) -> Self {
		Self::with_source(UI_MOVING_FRAGMENT_BESL, primitives, masks, glyphs)
	}

	fn with_source(
		source: &str,
		primitives: &[UiPrimitive],
		masks: &[UiClipMaskEntry],
		glyphs: Option<&UiGlyphCurves>,
	) -> Self {
		let builtins = besl::Builtins::new();
		let executable = compile_shader_vm(&link_program(&builtins, source, "UI fragment shader"));
		let primitives = vm_primitives(&executable, primitives);
		let mask_buffer = vm_masks(&executable, masks);
		let paints = vm_paints(&executable, UiPaintTable::default().entries());
		let (curves, bands) = glyphs.map_or((&[][..], &[][..]), |glyphs| (glyphs.curves(), glyphs.bands()));
		let mut glyph_curves = vm_array(&executable, "glyph_curves", curves.len());
		for (index, points) in curves.iter().enumerate() {
			glyph_curves
				.write(Place::from(index).member("points"), Value::Vec4F(*points))
				.expect("Failed to write a glyph curve. The most likely cause is a changed curve element layout.");
		}
		let mut glyph_bands = vm_array(&executable, "glyph_bands", bands.len());
		for (index, value) in bands.iter().enumerate() {
			glyph_bands
				.write(Place::from(index).member("value"), Value::U32(*value))
				.expect("Failed to write a glyph band. The most likely cause is a changed band element layout.");
		}
		Self {
			executable,
			primitives,
			masks: mask_buffer,
			paints,
			glyph_curves,
			glyph_bands,
		}
	}

	/// Binds the frame's paint table, which records with a gradient or a material name.
	fn with_paints(mut self, paints: &UiPaintTable) -> Self {
		self.paints = vm_paints(&self.executable, paints.entries());
		self
	}

	/// Shades the fragment at `pixel_position` of record `primitive`, with no textures bound.
	fn at(&mut self, primitive: u32, pixel_position: [f32; 2]) -> [f32; 4] {
		let varyings = UiVaryings {
			primitive,
			pixel_position,
			..UiVaryings::default()
		};
		self.run(varyings, &mut [])
	}

	/// Shades one fragment. `textures` pairs a texture descriptor name and array element with the texture bound there.
	fn run(&mut self, varyings: UiVaryings, textures: &mut [(&str, u32, &mut Texture)]) -> [f32; 4] {
		// Interface fields take their locations in name order.
		let inputs = [
			Value::Vec2F(varyings.backdrop_position.unwrap_or(varyings.pixel_position)),
			Value::Vec4F(varyings.curve_from),
			Value::Vec2F(varyings.curve_to),
			Value::Vec2F(varyings.pixel_position),
			Value::U32(varyings.primitive),
			Value::Vec2F(varyings.uv),
		];
		let mut descriptors = self.executable.bindings();
		descriptors.bind_buffer("primitives", &mut self.primitives);
		descriptors.bind_buffer("masks", &mut self.masks);
		descriptors.bind_buffer("paints", &mut self.paints);
		descriptors.bind_buffer("glyph_curves", &mut self.glyph_curves);
		descriptors.bind_buffer("glyph_bands", &mut self.glyph_bands);
		for (name, element, texture) in textures.iter_mut() {
			descriptors.bind_texture((*name, *element), texture);
		}
		// A run ignores an input its stage never reads, such as the moving stage's interpolated texture coordinate.
		for (location, input) in inputs.into_iter().enumerate() {
			descriptors.set_input(location as u8, input);
		}
		self.executable
			.run_main(&mut descriptors)
			.expect("Failed to execute the UI fragment shader. The most likely cause is incomplete BESL VM support.");
		descriptors
			.output(0)
			.expect("Missing UI fragment output. The most likely cause is an unresolved shader output.")
			.try_into()
			.expect("Invalid UI fragment output type. The most likely cause is a BESL VM interface type mismatch.")
	}
}

/// The `UiVertexVm` struct runs the production UI vertex shader, which pulls its quads from the primitive records.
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
		Self {
			executable,
			primitives,
			masks,
			viewport,
		}
	}

	/// Returns the clip space position and the varyings of one vertex of a draw that starts at record `first`.
	fn run(&mut self, first: u32, vertex_index: u32) -> ([f32; 4], UiVaryings) {
		let mut push_constant = self.executable.push_constant_buffer();
		push_constant.write("viewport", Value::Vec2F(self.viewport)).unwrap();
		push_constant.write("first", Value::U32(first)).unwrap();
		let mut descriptors = self.executable.bindings();
		descriptors.bind_buffer("primitives", &mut self.primitives);
		descriptors.bind_buffer("masks", &mut self.masks);
		descriptors.bind_push_constant(&mut push_constant);
		descriptors.set_vertex_index(vertex_index);
		self.executable
			.run_main(&mut descriptors)
			.expect("Failed to execute the UI vertex shader. The most likely cause is incomplete BESL VM support.");
		let output = |location: u8| {
			descriptors.output(location).unwrap_or_else(|| {
				panic!("Missing UI vertex output {location}. The most likely cause is a changed vertex shader interface.")
			})
		};
		let vec2 = |location: u8| -> [f32; 2] {
			output(location)
				.try_into()
				.unwrap_or_else(|error| panic!("Invalid UI vertex output {location}: {error}"))
		};
		let vec4 = |location: u8| -> [f32; 4] {
			output(location)
				.try_into()
				.unwrap_or_else(|error| panic!("Invalid UI vertex output {location}: {error}"))
		};
		let primitive: u32 = output(4)
			.try_into()
			.expect("Invalid UI vertex primitive output. The most likely cause is a changed vertex shader interface.");
		(
			descriptors
				.position()
				.expect("Missing UI vertex position. The most likely cause is a changed vertex shader interface."),
			// Interface fields take their locations in name order: backdrop_position, curve_from, curve_to,
			// pixel_position, primitive, uv.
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

	/// Returns the corners of one primitive's quad, clockwise from the top left, and its flat varyings.
	fn quad(&mut self, primitive: u32) -> ([[f32; 2]; 4], UiVaryings) {
		let corners = [0, 1, 2, 4].map(|vertex| self.run(primitive, vertex).1.pixel_position);
		(corners, self.run(primitive, 0).1)
	}
}

/// Shades every pixel whose center is inside a primitive's quad, as the rasterizer would.
fn rasterize_primitive(
	vertex: &mut UiVertexVm,
	fragment: &mut UiFragmentVm,
	primitive: u32,
	mut shade: impl FnMut([i32; 2], [f32; 4]),
) {
	let (corners, varyings) = vertex.quad(primitive);
	let min = |axis: usize| corners.iter().map(|corner| corner[axis]).fold(f32::INFINITY, f32::min);
	let max = |axis: usize| corners.iter().map(|corner| corner[axis]).fold(f32::NEG_INFINITY, f32::max);
	for y in min(1).floor() as i32..max(1).ceil() as i32 {
		for x in min(0).floor() as i32..max(0).ceil() as i32 {
			let center = [x as f32 + 0.5, y as f32 + 0.5];
			// The quad is convex and clockwise, so its inside is to the right of every edge.
			let inside = (0..4).all(|edge| {
				let (from, to) = (corners[edge], corners[(edge + 1) % 4]);
				(to[0] - from[0]) * (center[1] - from[1]) - (to[1] - from[1]) * (center[0] - from[0]) >= 0.0
			});
			if inside {
				let varyings = UiVaryings {
					pixel_position: center,
					backdrop_position: None,
					..varyings
				};
				shade([x, y], fragment.run(varyings, &mut []));
			}
		}
	}
}

// Initializes the shared origin/extent contract used by regional compute stages.
fn blur_region_push_constant(executable: &ExecutableProgram, origin: [u32; 2], extent: [u32; 2]) -> Buffer {
	let mut push_constant = executable.push_constant_buffer();
	push_constant
		.write("origin", Value::Vec2U(origin))
		.expect("Failed to initialize the blur region origin. The most likely cause is a changed push constant type.");
	push_constant
		.write("extent", Value::Vec2U(extent))
		.expect("Failed to initialize the blur region extent. The most likely cause is a changed push constant type.");
	push_constant
}

/// Builds a backdrop blur of `radius` over a `size`-pixel quad at `position`.
fn blur_draw_element(position: [f32; 2], size: [f32; 2], radius: f32) -> UiBlurDrawElement {
	UiBlurDrawElement {
		place: UiDrawPlace {
			position,
			size,
			..Default::default()
		},
		color: [1.0; 4],
		corner_radii: [0.0; 4],
		corner_exponent: 2.0,
		sector: None,
		trapezoid: None,
		fade: EdgeFeather::none(),
		radius,
		path: None,
		shadow: None,
	}
}

fn blurs_list(layout_size: [f32; 2], blurs: Vec<UiBlurDrawElement>) -> UiDrawList {
	UiDrawList {
		layout_size,
		blurs,
		..UiDrawList::default()
	}
}

mod blur;
mod cpu;
mod damage;
mod draw_list;
mod motion;
mod records;
mod shapes;
mod subtree;

use draw_list::*;
use shapes::*;

/// An adopted render keeps its coverage as fractions of the frame, so the scene's shading rate can place it at any
/// extent.
#[test]
fn adopted_coverage_is_given_in_fractions_of_the_frame() {
	let frame_allocator = bumpalo::Bump::new();
	let mut engine = Engine::new();
	engine.mount(async |ctx| {
		let mut root = ctx.element("root").container(|c| c.clip(false)).await;
		root.element("panel")
			.container(|c| {
				c.size(21.into())
					.absolute_position(10, 10)
					.style(ConcreteLayer::default().color(RGBA::new(0.1, 0.1, 0.1, 1.0).into()))
			})
			.await;
		root.element("glass")
			.container(|c| {
				c.size(21.into())
					.absolute_position(51, 51)
					.style(ConcreteLayer::default().backdrop_blur(8.0))
			})
			.await;
	});
	engine.evaluate(Size::new(100, 100), &frame_allocator);
	let mut adopted = super::AdoptedRender::default();
	assert!(adopted.adopt(engine.render()));

	// The panel spans units 10 to 31 of 100, and the glass 51 to 72.
	let coverage = adopted.coverage();
	assert_eq!(coverage.opaque(), [[0.1, 0.1, 0.31, 0.31]]);
	assert_eq!(coverage.blurred(), [[0.51, 0.51, 0.72, 0.72]]);
}
