use super::common::*;
use super::*;

/// Clears a storage-backed window through a raster attachment and reads the final frame as the inspector does.
#[cfg(target_os = "windows")]
pub(super) fn storage_swapchain_keeps_raster_writes(device: &mut impl ghi::context::Context, queue: QueueHandle) {
	use ghi::platform::window::{App, Features};

	let extent = Extent::square(64);
	let mut app = App::new("GHI presentation test").unwrap();
	let window = app.create_window("Raster overlay", extent, Features::BACKGROUND, None).unwrap();
	let swapchain = device.bind(
		ghi::context::SwapchainTarget::Window {
			handles: &app.os_handles(window).unwrap(),
			presentation_mode: PresentationModes::Inmediate,
			desired_image_count: None,
			fallback_extent: extent,
		},
		Uses::RenderTarget | Uses::Storage | Uses::TransferSource,
	);
	let frames = Frames::new(device, queue);
	let frame = FrameRequest::new(0, frames.synchronizer);
	let acquired = device.acquire_swapchain_image(frame, swapchain).unwrap();
	let keys = [acquired.present_key()];
	// A midtone distinguishes the default UNORM view from an sRGB view. Green occupies the same byte in BGRA and RGBA.
	let color = RGBAu8 { g: 64, ..BLACK };
	let mut copy = None;
	device.queue(queue).execute(Some(frame), &[], frames.synchronizer, |execution| {
		execution.record_with_present_keys(frames.commands, &keys, |recording| {
			let attachment = AttachmentInformation::color(
				swapchain,
				Layouts::RenderTarget,
				LoadOp::Clear(clear_color(color)),
				StoreOp::Store,
			);
			recording.render_pass(acquired.extent(), &[attachment]).begin().end_render_pass();
			copy = Some(recording.transfer_texture(swapchain.into()).unwrap());
		});
		keys
	});
	let pixels = read_pixels(device, copy.unwrap());
	assert_eq!(pixels.len(), (acquired.extent().width() * acquired.extent().height()) as usize);
	assert!(pixels.iter().all(|pixel| *pixel == color));
	device.destroy_swapchain(swapchain);
}

/// The `TriangleDraw` enum selects the draw command a reference-triangle test records.
pub(super) enum TriangleDraw {
	/// Draws an indexed mesh.
	Mesh,
	/// Draws bound vertices with counts read from the second record of an indirect buffer.
	Indirect,
}

/// Draws the reference triangle with the selected draw command and checks the rendered pixels.
pub(super) fn render_triangle(device: &mut impl ghi::context::Context, queue_handle: QueueHandle, command: TriangleDraw) {
	/// The `Geometry` enum holds the uploads one draw command reads.
	enum Geometry {
		Mesh(MeshBuffers),
		Indirect(BufferHandle<[f32; 21]>, BufferHandle<[[u32; 4]; 2]>),
	}

	let geometry = match command {
		TriangleDraw::Mesh => Geometry::Mesh(mesh(device, &TRIANGLE)),
		TriangleDraw::Indirect => {
			let vertex_buffer = device.build_buffer::<[f32; 21]>(
				ghi::resources::buffer::Builder::new(Uses::Vertex)
					.name("Indirect Triangle Vertices")
					.host_access(HostAccess::Write),
			);
			*buffer_contents(device, vertex_buffer) = TRIANGLE;

			// The first record draws no instances, so a triangle only appears if the draw reads the selected entry.
			let indirect_buffer = device.build_buffer::<[[u32; 4]; 2]>(
				ghi::resources::buffer::Builder::new(Uses::Indirect)
					.name("Indirect Triangle Draws")
					.host_access(HostAccess::Write),
			);
			*buffer_contents(device, indirect_buffer) = [[3, 0, 0, 0], [3, 1, 0, 0]];
			Geometry::Indirect(vertex_buffer, indirect_buffer)
		}
	};
	let pipeline = triangle_pipeline(device, false);

	// Use and odd width to make sure there is a middle/center pixel
	let extent = Extent::rectangle(1921, 1080);
	let render_target = device
		.build_image(ghi::resources::image::Builder::new(Formats::RGBA8UNORM, Uses::RenderTarget | Uses::TransferSource).extent(extent));

	let texture_copy_handle = device.record(queue_handle, None, |recording| match geometry {
		Geometry::Mesh(triangle) => draw(recording, render_target, extent, pipeline, &triangle, None),
		Geometry::Indirect(vertex_buffer, indirect_buffer) => {
			let attachments = [AttachmentInformation::color(
				render_target,
				Layouts::RenderTarget,
				ghi::LoadOp::Clear(ClearValue::Color(RGBA::black())),
				ghi::StoreOp::Store,
			)];
			let mut pass = recording.render_pass(extent, &attachments);
			let vertex_buffer = pass.use_vertex_buffer(BufferDescriptor::new(vertex_buffer));
			let indirect_buffer = pass.use_indirect(indirect_buffer);
			let render_pass = pass.begin();
			render_pass.bind_vertex_buffers(&[vertex_buffer]);
			render_pass.bind_raster_pipeline(pipeline).draw_indirect(indirect_buffer, 1);
			render_pass.end_render_pass();
			transfer(recording, render_target)
		}
	});
	assert!(!device.has_errors());
	check_triangle(&read_pixels(device, texture_copy_handle), extent);
}

#[cfg(target_os = "macos")]
/// Uploads one overlapping triangle with a constant depth and color for native Metal depth-state validation.
fn add_depth_state_test_triangle(
	device: &mut impl ghi::context::Context,
	depth: f32,
	color: [f32; 4],
	scale: f32,
) -> MeshBuffers {
	let vertices: [f32; 21] = [
		0.0, scale, depth, color[0], color[1], color[2], color[3], scale, -scale, depth, color[0], color[1], color[2],
		color[3], -scale, -scale, depth, color[0], color[1], color[2], color[3],
	];
	mesh(device, &vertices)
}

#[cfg(target_os = "macos")]
/// Verifies that a Metal raster pipeline can depth-test without replacing the retained reverse-Z depth.
pub(super) fn render_without_depth_writes(device: &mut impl ghi::context::Context, queue_handle: QueueHandle) {
	let first = add_depth_state_test_triangle(device, 0.8, [1.0, 0.0, 0.0, 1.0], 1.0);
	let no_write = add_depth_state_test_triangle(device, 0.9, [0.0, 1.0, 0.0, 1.0], 1.0);
	let last = add_depth_state_test_triangle(device, 0.85, [0.0, 0.0, 1.0, 1.0], 0.5);
	let behind = add_depth_state_test_triangle(device, 0.7, [1.0, 1.0, 0.0, 1.0], 1.0);

	let (vertex_shader, fragment_shader) = triangle_shaders(device, false);
	let shaders = [
		ShaderParameter::new(&vertex_shader, ShaderTypes::Vertex),
		ShaderParameter::new(&fragment_shader, ShaderTypes::Fragment),
	];
	let attachment_descriptors = [
		AttachmentDescriptor::new(Formats::RGBA8UNORM),
		AttachmentDescriptor::new(Formats::Depth32),
	];
	let depth_write_pipeline = device.create_raster_pipeline(pipelines::raster::Builder::new(
		&[],
		&VERTEX_LAYOUT,
		&shaders,
		&attachment_descriptors,
	));
	let no_depth_write_pipeline = device.create_raster_pipeline(
		pipelines::raster::Builder::new(&[], &VERTEX_LAYOUT, &shaders, &attachment_descriptors).depth_write(false),
	);

	let extent = Extent::rectangle(9, 9);
	let render_target = device
		.build_image(ghi::resources::image::Builder::new(Formats::RGBA8UNORM, Uses::RenderTarget | Uses::TransferSource).extent(extent));
	let depth_target = device.build_image(
		ghi::resources::image::Builder::new(Formats::Depth32, Uses::DepthStencil)
			.extent(extent)
			.optimized_clear_value(ClearValue::Depth(0.0)),
	);
	let copy_handle = device.record(queue_handle, None, |recording| {
		let attachments = [
			AttachmentInformation::color(
				render_target,
				Layouts::RenderTarget,
				ghi::LoadOp::Clear(ClearValue::Color(RGBA::black())),
				ghi::StoreOp::Store,
			),
			AttachmentInformation::depth(
				depth_target,
				Layouts::RenderTarget,
				ghi::LoadOp::Clear(ClearValue::Depth(0.0)),
				ghi::StoreOp::Store,
			),
		];
		let mut pass = recording.render_pass(extent, &attachments);
		let first = first.use_in(&mut pass);
		let no_write = no_write.use_in(&mut pass);
		let last = last.use_in(&mut pass);
		let behind = behind.use_in(&mut pass);
		let render_pass = pass.begin();

		// With reverse-Z, the middle draw passes at 0.9 but must leave the first draw's 0.8 depth intact.
		first.draw(render_pass.bind_raster_pipeline(depth_write_pipeline));
		no_write.draw(render_pass.bind_raster_pipeline(no_depth_write_pipeline));
		last.draw(render_pass.bind_raster_pipeline(depth_write_pipeline));
		// A later no-write draw behind retained opaque depth must still be rejected by the depth test.
		behind.draw(render_pass.bind_raster_pipeline(no_depth_write_pipeline));
		render_pass.end_render_pass();
		transfer(recording, render_target)
	});

	assert!(
		!device.has_errors(),
		"Metal depth-state rendering failed. The most likely cause is an invalid pipeline or render-pass attachment configuration.",
	);
	let pixels = read_pixels(device, copy_handle);
	let width = extent.width() as usize;
	assert_eq!(
		pixels[width * (width / 2) + width / 2],
		BLUE,
		"Unexpected center color after disabling depth writes. The most likely cause is that Metal replaced retained depth or stopped depth-testing the no-write pipeline.",
	);
	assert_eq!(
		pixels[width * (width - 2) + width / 2],
		GREEN,
		"Unexpected color outside the final triangle. The most likely cause is that the visible no-write draw was skipped or the behind draw bypassed depth testing.",
	);
}

/// Draws two overlapping triangles in a render pass without attachments, whose fragment shader keeps each pixel's
/// largest depth in an unsigned storage image with an image atomic, and checks every pixel holds the depth of the
/// nearest triangle covering it, or nothing.
pub(super) fn render_without_attachments_through_image_atomics(
	device: &mut impl ghi::context::Context,
	queue_handle: QueueHandle,
) {
	// The reference triangle's winding, at reversed depths: the small triangle in front of the large one.
	let triangle = |scale: f32, depth: f32| -> [f32; 21] {
		[
			0.0, scale, depth, 1.0, 1.0, 1.0, 1.0, scale, -scale, depth, 1.0, 1.0, 1.0, 1.0, -scale, -scale, depth, 1.0, 1.0,
			1.0, 1.0,
		]
	};
	let large = mesh(device, &triangle(1.0, 0.25));
	let small = mesh(device, &triangle(0.5, 0.75));

	let depths_resource = ghi::resources::shader::ShaderResourceDescriptor::single(
		ghi::resources::shader::ResourceSlot::new(0),
		ghi::resources::shader::ResourceKind::StorageImage,
		ghi::AccessPolicies::READ_WRITE,
	);
	let layout = ghi::DescriptorSetLayout::new("Atomic Depths", [depths_resource]);
	let (vertex_shader, _) = triangle_shaders(device, false);
	let fragment_shader = shader(
		device,
		"Attachment-less Atomic Depth",
		ShaderTypes::Fragment,
		ShaderSource::PlatformNative {
			glsl: "
				#version 450
				#pragma shader_stage(fragment)
				#extension GL_EXT_descriptor_heap : require
				#extension GL_EXT_nonuniform_qualifier : require
				layout(constant_id = 1984) const uint SET0 = 0u;
				layout(push_constant) uniform PushConstants { uvec2 sets[15]; } push_constants;
				layout(descriptor_heap, descriptor_stride = 64, r32ui) uniform uimage2D images[];
				void main() {
					imageAtomicMax(images[push_constants.sets[SET0].x], ivec2(gl_FragCoord.xy), floatBitsToUint(gl_FragCoord.z));
				}
			",
			msl: r#"
				#include <metal_stdlib>
				using namespace metal;
				struct Resources {
					texture2d<uint, access::read_write> depths [[id(0)]];
				};
				fragment void fragment_main(float4 position [[position]], constant Resources& resources [[buffer(16)]]) {
					resources.depths.atomic_fetch_max(uint2(position.xy), as_type<uint>(position.z));
				}
			"#,
			msl_entry_point: "fragment_main",
			hlsl: r#"
				cbuffer _BeslSets : register(b1, space0) { uint4 _besl_sets[1]; };
				static RWTexture2D<uint> depths = ResourceDescriptorHeap[_besl_sets[0].x];
				void fragment_main(float4 position : SV_Position) {
					uint previous;
					InterlockedMax(depths[uint2(position.xy)], asuint(position.z), previous);
				}
			"#,
			hlsl_entry_point: "fragment_main",
		},
		[ghi::ShaderDescriptorSet::new(layout.clone())],
	);
	let pipeline = device.create_raster_pipeline(pipelines::raster::Builder::new(
		&[],
		&VERTEX_LAYOUT,
		&[
			ShaderParameter::new(&vertex_shader, ShaderTypes::Vertex),
			ShaderParameter::new(&fragment_shader, ShaderTypes::Fragment),
		],
		&[],
	));

	let extent = Extent::square(9);
	let depths = device.build_image(
		ghi::resources::image::Builder::new(
			Formats::U32,
			Uses::Storage | Uses::Atomic | Uses::TransferSource | Uses::Clear,
		)
		.name("Atomic Depths")
		.extent(extent),
	);
	let descriptor_set = device.create_descriptor_set(None, &layout);
	device.write(&[ghi::DescriptorWrite::image(
		descriptor_set,
		depths_resource.slot(),
		depths,
		Layouts::General,
	)]);

	let copy_handle = device.record(queue_handle, None, |recording| {
		recording.clear_images(&[(depths.into(), ClearValue::Integer(0, 0, 0, 0))]);
		let mut pass = recording.render_pass(extent, &[]);
		let descriptor_set = pass.use_set(descriptor_set);
		let small = small.use_in(&mut pass);
		let large = large.use_in(&mut pass);
		let render_pass = pass.begin();
		// The nearer triangle draws first, so the far one's smaller depths must not replace it.
		let bound = render_pass.bind_raster_pipeline(pipeline);
		bound.bind_descriptor_sets(&[descriptor_set]);
		small.draw(bound);
		large.draw(bound);
		render_pass.end_render_pass();
		transfer(recording, depths)
	});
	assert!(
		!device.has_errors(),
		"The attachment-less render pass failed. The most likely cause is a backend that requires an attachment to rasterize."
	);

	let bytes = device
		.get_image_data(copy_handle)
		.expect("Texture mapping failed. The most likely cause is that the transfer handle was not recorded by this context.")
		.bytes;
	let texel = |x: u32, y: u32| {
		let index = ((y * extent.width() + x) * 4) as usize;
		f32::from_bits(u32::from_ne_bytes(bytes[index..index + 4].try_into().unwrap()))
	};
	// The center lies in both triangles, a pixel near the bottom corners only in the large one, and the top corners
	// in neither.
	assert_eq!(texel(4, 4), 0.75);
	assert_eq!(texel(1, 7), 0.25);
	assert_eq!(texel(0, 0), 0.0);
}

/// The `AttachmentReads` enum selects the draw that reads what earlier draws of its render pass wrote.
#[derive(Clone, Copy)]
pub(super) enum AttachmentReads {
	/// Draws a smaller triangle.
	Raster,
	/// Draws the screen.
	Screen,
}

/// Draws a large triangle that writes two transient attachments, reads them back after an attachment read in a
/// draw `reads` selects of the same render pass, and checks that the pixels both cover show what the large one
/// wrote, while the stored attachment keeps its clear color wherever only the large triangle, which marks it
/// unwritten, drew.
pub(super) fn render_pass_draws_read_earlier_draws_attachments(
	device: &mut impl ghi::context::Context,
	queue_handle: QueueHandle,
	reads: AttachmentReads,
) {
	// A white triangle over most of the target and a smaller one at its center.
	let triangle = |scale: f32| -> [f32; 21] {
		[
			0.0, scale, 0.5, 1.0, 1.0, 1.0, 1.0, scale, -scale, 0.5, 1.0, 1.0, 1.0, 1.0, -scale, -scale, 0.5, 1.0, 1.0, 1.0,
			1.0,
		]
	};
	let large = mesh(device, &triangle(1.0));
	let small = mesh(device, &triangle(0.5));

	let color_resource = ghi::resources::shader::ShaderResourceDescriptor::single(
		ghi::resources::shader::ResourceSlot::new(0),
		ghi::resources::shader::ResourceKind::InputAttachment,
		ghi::AccessPolicies::READ,
	);
	let marker_resource = ghi::resources::shader::ShaderResourceDescriptor::single(
		ghi::resources::shader::ResourceSlot::new(1),
		ghi::resources::shader::ResourceKind::InputAttachment,
		ghi::AccessPolicies::READ,
	);
	let layout = ghi::DescriptorSetLayout::new("Transient Attachments", [color_resource, marker_resource]);
	let (vertex_shader, _) = triangle_shaders(device, false);
	let reader_stage = match reads {
		AttachmentReads::Raster => ShaderTypes::Fragment,
		AttachmentReads::Screen => ShaderTypes::Screen,
	};
	// Attachment 0 is the stored result, 1 a transient color, and 2 a transient unsigned marker.
	let writer = shader(
		device,
		"Transient Attachment Writer",
		ShaderTypes::Fragment,
		ShaderSource::PlatformNative {
			glsl: "#version 450
				#pragma shader_stage(fragment)
				layout(location = 0) in vec4 in_color;
				layout(location = 0) out vec4 out_result;
				layout(location = 1) out vec4 out_color;
				layout(location = 2) out uint out_marker;
				void main() { out_result = vec4(0.0, 0.0, 0.0, 1.0); out_color = in_color; out_marker = 7u; }",
			msl: r#"
				#include <metal_stdlib>
				using namespace metal;
				struct VertexOutput { float4 position [[position]]; float4 color; };
				struct Attachments { float4 result [[color(0)]]; float4 color [[color(1)]]; uint marker [[color(2)]]; };
				fragment Attachments fragment_main(VertexOutput input [[stage_in]]) {
					return Attachments { float4(0.0, 0.0, 0.0, 1.0), input.color, 7u };
				}
			"#,
			msl_entry_point: "fragment_main",
			hlsl: r#"
				struct VertexOutput { float4 position : SV_POSITION; float4 color : COLOR0; };
				struct Attachments { float4 result : SV_TARGET0; float4 color : SV_TARGET1; uint marker : SV_TARGET2; };
				Attachments fragment_main(VertexOutput input) {
					Attachments attachments;
					attachments.result = float4(0.0, 0.0, 0.0, 1.0);
					attachments.color = input.color;
					attachments.marker = 7u;
					return attachments;
				}
			"#,
			hlsl_entry_point: "fragment_main",
		},
		[],
	);
	let reader = shader(
		device,
		"Transient Attachment Reader",
		reader_stage,
		ShaderSource::PlatformNative {
			// An input attachment's index decorates its variable, which a heap access has none of, so it's a
			// `set`/`binding` declaration that the pipeline maps to the set's heap range: `set` is the set's position
			// among the shader's sets and `binding` the resource's first descriptor in the set.
			glsl: "#version 450
				#pragma shader_stage(fragment)
				layout(set = 0, binding = 0, input_attachment_index = 1) uniform subpassInput color;
				layout(set = 0, binding = 1, input_attachment_index = 2) uniform usubpassInput marker;
				layout(location = 0) out vec4 out_result;
				void main() {
					vec4 value = subpassLoad(color);
					uint flag = subpassLoad(marker).x;
					out_result = vec4(0.0, value.g, flag == 7u ? 1.0 : 0.0, 1.0);
				}",
			msl: r#"
				#include <metal_stdlib>
				using namespace metal;
				struct Result { float4 result [[color(0)]]; };
				fragment Result fragment_main(float4 color [[color(1)]], uint marker [[color(2)]]) {
					return Result { float4(0.0, color.g, marker == 7u ? 1.0 : 0.0, 1.0) };
				}
			"#,
			msl_entry_point: "fragment_main",
			hlsl: r#"
				cbuffer _BeslSets : register(b1, space0) { uint4 _besl_sets[1]; };
				static Texture2D<float4> colors = ResourceDescriptorHeap[_besl_sets[0].x];
				static Texture2D<uint> markers = ResourceDescriptorHeap[_besl_sets[0].x + 1];
				float4 fragment_main(float4 position : SV_Position) : SV_TARGET0 {
					int3 pixel = int3(int2(position.xy), 0);
					float4 color = colors.Load(pixel);
					uint marker = markers.Load(pixel);
					return float4(0.0, color.g, marker == 7u ? 1.0 : 0.0, 1.0);
				}
			"#,
			hlsl_entry_point: "fragment_main",
		},
		[ghi::ShaderDescriptorSet::new(layout.clone())],
	);
	let formats = [Formats::RGBA8UNORM, Formats::RGBA8UNORM, Formats::U32];
	// Every pipeline of the pass lists all three attachments; each leaves the ones it must not write unwritten.
	let writer_targets = [
		AttachmentDescriptor::new(formats[0]).unwritten(),
		AttachmentDescriptor::new(formats[1]),
		AttachmentDescriptor::new(formats[2]),
	];
	let reader_targets = [
		AttachmentDescriptor::new(formats[0]),
		AttachmentDescriptor::new(formats[1]).unwritten(),
		AttachmentDescriptor::new(formats[2]).unwritten(),
	];
	let pipeline = |device: &mut _, fragment: &ShaderHandle, targets: &[AttachmentDescriptor]| {
		ghi::context::ContextCreate::create_raster_pipeline(
			device,
			pipelines::raster::Builder::new(
				&[],
				&VERTEX_LAYOUT,
				&[
					ShaderParameter::new(&vertex_shader, ShaderTypes::Vertex),
					ShaderParameter::new(fragment, ShaderTypes::Fragment),
				],
				targets,
			),
		)
	};
	let writer_pipeline = pipeline(device, &writer, &writer_targets);
	let reader_pipeline = match reads {
		AttachmentReads::Raster => pipeline(device, &reader, &reader_targets),
		AttachmentReads::Screen => device.create_screen_pipeline(pipelines::screen::Builder::new(
			&[],
			ShaderParameter::new(&reader, reader_stage),
			&reader_targets,
		)),
	};

	let extent = Extent::square(9);
	let result = device.build_image(
		ghi::resources::image::Builder::new(formats[0], Uses::RenderTarget | Uses::TransferSource)
			.name("Attachment Read Result")
			.extent(extent),
	);
	let transient = |device: &mut _, name, format| {
		ghi::context::ContextCreate::build_image(
			device,
			ghi::resources::image::Builder::new(format, Uses::RenderTarget | Uses::InputAttachment | Uses::Transient)
				.name(name)
				.extent(extent),
		)
	};
	let color = transient(device, "Transient Color", formats[1]);
	let marker = transient(device, "Transient Marker", formats[2]);
	let descriptor_set = device.create_descriptor_set(None, &layout);
	device.write(&[
		ghi::DescriptorWrite::image(descriptor_set, color_resource.slot(), color, Layouts::Read),
		ghi::DescriptorWrite::image(descriptor_set, marker_resource.slot(), marker, Layouts::Read),
	]);

	let copy_handle = device.record(queue_handle, None, |recording| {
		let discard = |image| AttachmentInformation::color(image, Layouts::RenderTarget, ghi::LoadOp::Discard, ghi::StoreOp::Discard);
		let attachments = [
			AttachmentInformation::color(
				result,
				Layouts::RenderTarget,
				ghi::LoadOp::Clear(ClearValue::Color(RGBA::new(1.0, 0.0, 0.0, 1.0))),
				ghi::StoreOp::Store,
			),
			discard(color),
			discard(marker),
		];
		let mut pass = recording.render_pass(extent, &attachments);
		let large = large.use_in(&mut pass);
		let small = small.use_in(&mut pass);
		let descriptor_set = pass.use_set(descriptor_set);
		let render_pass = pass.begin();
		large.draw(render_pass.bind_raster_pipeline(writer_pipeline));
		render_pass.read_attachments(&[1, 2]);
		match reads {
			AttachmentReads::Raster => {
				let bound = render_pass.bind_raster_pipeline(reader_pipeline);
				bound.bind_descriptor_sets(&[descriptor_set]);
				small.draw(bound);
			}
			AttachmentReads::Screen => {
				let bound = render_pass.bind_screen_pipeline(reader_pipeline);
				bound.bind_descriptor_sets(&[descriptor_set]);
				bound.draw_screen();
			}
		}
		render_pass.end_render_pass();
		transfer(recording, result)
	});
	assert!(
		!device.has_errors(),
		"The render pass with attachment reads failed. The most likely cause is a backend that doesn't order a draw's attachment reads after the earlier draws' writes."
	);

	let pixels = read_pixels(device, copy_handle);
	let pixel = |x: usize, y: usize| pixels[y * extent.width() as usize + x];
	// The center lies in both triangles: green from the transient color and blue from the marker. A pixel near a
	// bottom corner lies only in the large triangle, which left the result unwritten, so it keeps the clear color.
	let read = RGBAu8 { r: 0, g: 255, b: 255, a: 255 };
	assert_eq!(pixel(4, 5), read);
	match reads {
		AttachmentReads::Raster => {
			assert_eq!(pixel(1, 7), RED);
			assert_eq!(pixel(0, 0), RED);
		}
		// The screen draw reads every pixel, but the ones outside the large triangle hold nothing defined.
		AttachmentReads::Screen => assert_eq!(pixel(1, 7), read),
	}
}
