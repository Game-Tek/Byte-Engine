use ghi::submission::command_buffer::RasterizationRenderPassMode;

use super::common::*;
use super::*;

/// The push constants of [`pushed_color_shader`]: the color it returns, then the bits it marks its pixels with.
type Pushed = ([f32; 4], [u32; 4]);

/// Creates a screen shader that returns the pushed color and combines the pushed bits into the storage image `marks`,
/// after the depth test.
fn pushed_color_shader(device: &mut impl ghi::context::Context, marks: ghi::ShaderDescriptorSet) -> ShaderHandle {
	shader(
		device,
		"Pushed Color",
		ShaderTypes::Screen,
		ShaderSource::PlatformNative {
			glsl: "
				#version 450
				#pragma shader_stage(fragment)
				#extension GL_EXT_descriptor_heap : require
				#extension GL_EXT_nonuniform_qualifier : require
				layout(early_fragment_tests) in;
				layout(constant_id = 1984) const uint SET0 = 0u;
				layout(push_constant) uniform PushConstants {
					uvec2 sets[15];
					layout(offset = 128) vec4 color;
					uvec4 bits;
				} push_constants;
				layout(descriptor_heap, descriptor_stride = 64, r32ui) uniform uimage2D images[];
				layout(location = 0) out vec4 out_color;
				void main() {
					imageAtomicOr(images[push_constants.sets[SET0].x], ivec2(gl_FragCoord.xy), push_constants.bits.x);
					out_color = push_constants.color;
				}
			",
			msl: r#"
				#include <metal_stdlib>
				using namespace metal;
				struct Resources { texture2d<uint, access::read_write> marks [[id(0)]]; };
				struct Pushed { float4 color; uint4 bits; };
				[[early_fragment_tests]] fragment float4 screen_main(
					float4 position [[position]],
					constant Resources& resources [[buffer(16)]],
					constant Pushed& pushed [[buffer(15)]]
				) {
					resources.marks.atomic_fetch_or(uint2(position.xy), pushed.bits.x);
					return pushed.color;
				}
			"#,
			msl_entry_point: "screen_main",
			hlsl: r#"
				cbuffer _BeslSets : register(b1, space0) { uint4 _besl_sets[1]; };
				struct Pushed { float4 color; uint4 bits; };
				ConstantBuffer<Pushed> pushed : register(b0, space0);
				static RWTexture2D<uint> marks = ResourceDescriptorHeap[_besl_sets[0].x];
				[earlydepthstencil]
				float4 screen_main(float4 position : SV_Position) : SV_TARGET0 {
					uint previous;
					InterlockedOr(marks[uint2(position.xy)], pushed.bits.x, previous);
					return pushed.color;
				}
			"#,
			hlsl_entry_point: "screen_main",
		},
		[marks],
	)
}

/// The `ScreenTargets` struct holds the images the scenarios draw to, and the shader and set that mark drawn pixels.
struct ScreenTargets {
	extent: Extent,
	color: ImageHandle,
	depth: ImageHandle,
	marks: ImageHandle,
	marks_set: ghi::DescriptorSetHandle,
	shader: ShaderHandle,
}

impl ScreenTargets {
	fn new(device: &mut impl ghi::context::Context, extent: Extent) -> Self {
		let resource = ghi::resources::shader::ShaderResourceDescriptor::single(
			ghi::resources::shader::ResourceSlot::new(0),
			ghi::resources::shader::ResourceKind::StorageImage,
			ghi::AccessPolicies::READ_WRITE,
		);
		let layout = ghi::DescriptorSetLayout::new("Screen Marks", [resource]);
		let shader = pushed_color_shader(device, ghi::ShaderDescriptorSet::new(layout.clone()));
		let image = |device: &mut _, name, format, uses| {
			ghi::context::ContextCreate::build_image(
				device,
				ghi::resources::image::Builder::new(format, uses).name(name).extent(extent),
			)
		};
		let color = image(
			device,
			"Screen Color",
			Formats::RGBA8UNORM,
			Uses::RenderTarget | Uses::TransferSource,
		);
		let depth = image(device, "Screen Depth", Formats::Depth32, Uses::DepthStencil);
		let marks = image(
			device,
			"Screen Marks",
			Formats::U32,
			Uses::Storage | Uses::Atomic | Uses::TransferSource | Uses::Clear,
		);
		let marks_set = device.create_descriptor_set(None, &layout);
		device.write(&[ghi::DescriptorWrite::image(
			marks_set,
			resource.slot(),
			marks,
			Layouts::General,
		)]);
		Self {
			extent,
			color,
			depth,
			marks,
			marks_set,
			shader,
		}
	}

	/// Creates a screen pipeline over the color attachment `color` and the depth attachment, with `state` applied.
	fn pipeline(
		&self,
		device: &mut impl ghi::context::Context,
		color: AttachmentDescriptor,
		state: impl FnOnce(pipelines::screen::Builder) -> pipelines::screen::Builder,
	) -> PipelineHandle {
		let attachments = [color, AttachmentDescriptor::new(Formats::Depth32)];
		device.create_screen_pipeline(state(pipelines::screen::Builder::new(
			&[PushConstantRange::new(0, 32)],
			ShaderParameter::new(&self.shader, ShaderTypes::Screen),
			&attachments,
		)))
	}

	/// Returns the pass's attachments: black color, and depth cleared to `depth`.
	fn attachments(&self, depth: f32) -> [AttachmentInformation; 2] {
		[
			AttachmentInformation::color(
				self.color,
				Layouts::RenderTarget,
				LoadOp::Clear(clear_color(BLACK)),
				StoreOp::Store,
			),
			AttachmentInformation::depth(
				self.depth,
				Layouts::RenderTarget,
				LoadOp::Clear(ClearValue::Depth(depth)),
				StoreOp::Store,
			),
		]
	}

	/// Draws the screen with `pipeline`, pushing `pushed`.
	fn draw<'p>(
		&self,
		pass: &mut impl RasterizationRenderPassMode<'p>,
		marks_set: PassDescriptorSet<'p>,
		pipeline: PipelineHandle,
		(color, bits): Pushed,
	) {
		let bound = pass.bind_screen_pipeline(pipeline);
		bound.bind_descriptor_sets(&[marks_set]);
		bound.write_push_constant(0, color);
		bound.write_push_constant(16, bits);
		bound.draw_screen();
	}
}

const WHOLE_GREEN: [f32; 4] = [0.0, 1.0, 0.0, 1.0];
const WHOLE_BLUE: [f32; 4] = [0.0, 0.0, 1.0, 1.0];
const WHOLE_RED: [f32; 4] = [1.0, 0.0, 0.0, 1.0];

/// Draws a triangle, then shades the pixels it left at the far plane and the ones it covered with two screen draws of
/// the same pass. Each pixel must run exactly one of them, so a rejected draw must not write its storage image either.
pub(super) fn screen_draws_select_pixels_by_depth(device: &mut impl ghi::context::Context, queue_handle: QueueHandle) {
	let targets = ScreenTargets::new(device, Extent::rectangle(33, 17));
	let color = AttachmentDescriptor::new(Formats::RGBA8UNORM);
	let background = targets.pipeline(device, color, |builder| builder.depth_compare(DepthCompare::Equal));
	let covered = targets.pipeline(device, color, |builder| builder.depth_compare(DepthCompare::NotEqual));
	let mut vertices = TRIANGLE;
	for vertex in vertices.chunks_exact_mut(7) {
		vertex[2] = 0.5;
	}
	let triangle = mesh(device, &vertices);
	let (vertex_shader, fragment_shader) = triangle_shaders(device, false);
	let geometry = device.create_raster_pipeline(pipelines::raster::Builder::new(
		&[],
		&VERTEX_LAYOUT,
		&[
			ShaderParameter::new(&vertex_shader, ShaderTypes::Vertex),
			ShaderParameter::new(&fragment_shader, ShaderTypes::Fragment),
		],
		&[color, AttachmentDescriptor::new(Formats::Depth32)],
	));

	let attachments = targets.attachments(0.0);
	let (pixels, marks) = device.record(queue_handle, None, |recording| {
		recording.clear_images(&[(targets.marks.into(), ClearValue::Integer(0, 0, 0, 0))]);
		let mut pass = recording.render_pass(targets.extent, &attachments);
		let triangle = triangle.use_in(&mut pass);
		let marks_set = pass.use_set(targets.marks_set);
		let pass = pass.begin();
		triangle.draw(pass.bind_raster_pipeline(geometry));
		targets.draw(pass, marks_set, background, (WHOLE_GREEN, [1, 0, 0, 0]));
		targets.draw(pass, marks_set, covered, (WHOLE_BLUE, [2, 0, 0, 0]));
		pass.end_render_pass();
		(transfer(recording, targets.color), transfer(recording, targets.marks))
	});
	assert!(!device.has_errors());

	let marks = device
		.get_image_data(marks)
		.expect("the marks were transferred")
		.bytes
		.to_vec();
	let pixels = read_pixels(device, pixels);
	for (index, (pixel, mark)) in pixels.iter().zip(marks.chunks_exact(4)).enumerate() {
		let mark = u32::from_ne_bytes(mark.try_into().unwrap());
		assert!(
			(*pixel, mark) == (GREEN, 1) || (*pixel, mark) == (BLUE, 2),
			"Pixel {index} is {pixel:?} and ran the draws {mark:#b}. The most likely cause is a screen draw off the far plane or a storage write from a rejected pixel."
		);
	}
	let width = targets.extent.width() as usize;
	assert_eq!(pixels[width * 8 + width / 2], BLUE);
	assert_eq!(pixels[0], GREEN);
	assert_eq!(pixels[width - 1], GREEN);
}

/// Checks that a screen draw reaches every pixel of an odd-sized target whatever its depth, that the scissor clips it,
/// that it blends, and that it writes depth only when its pipeline does.
pub(super) fn screen_draws_cover_the_scissor(device: &mut impl ghi::context::Context, queue_handle: QueueHandle) {
	let targets = ScreenTargets::new(device, Extent::rectangle(1921, 1081));
	let opaque = AttachmentDescriptor::new(Formats::RGBA8UNORM);
	let additive = opaque.blend(ghi::resources::pipelines::raster::BlendMode::Additive);
	let fill = targets.pipeline(device, opaque, |builder| builder);
	let far = targets.pipeline(device, additive, |builder| builder.depth_write(true));
	let on_far = targets.pipeline(device, additive, |builder| builder.depth_compare(DepthCompare::Equal));
	let unwritten = targets.pipeline(device, opaque.unwritten(), |builder| builder);

	let ([left, top], scissor) = ([1000, 500], Extent::rectangle(921, 100));
	// Every pixel starts nearer than the far plane, where the first draw must leave it.
	let attachments = targets.attachments(1.0);
	let pixels = device.record(queue_handle, None, |recording| {
		recording.clear_images(&[(targets.marks.into(), ClearValue::Integer(0, 0, 0, 0))]);
		let mut pass = recording.render_pass(targets.extent, &attachments);
		let marks_set = pass.use_set(targets.marks_set);
		let pass = pass.begin();
		targets.draw(pass, marks_set, fill, (WHOLE_RED, [0; 4]));
		pass.set_scissor([left, top], scissor);
		targets.draw(pass, marks_set, far, (WHOLE_GREEN, [0; 4]));
		pass.set_scissor([0, 0], targets.extent);
		targets.draw(pass, marks_set, on_far, (WHOLE_BLUE, [0; 4]));
		targets.draw(pass, marks_set, unwritten, (WHOLE_BLUE, [0; 4]));
		pass.end_render_pass();
		transfer(recording, targets.color)
	});
	assert!(!device.has_errors());

	let white = RGBAu8 {
		r: 255,
		g: 255,
		b: 255,
		a: 255,
	};
	let width = targets.extent.width();
	for (index, pixel) in read_pixels(device, pixels).iter().enumerate() {
		let (x, y) = (index as u32 % width, index as u32 / width);
		let inside = (left..left + scissor.width()).contains(&x) && (top..top + scissor.height()).contains(&y);
		assert_eq!(*pixel, if inside { white } else { RED }, "Unexpected color at ({x}, {y}).");
	}
}
