use super::common::*;
use super::*;

fn render_target(device: &mut impl ghi::context::Context, extent: Extent, copies: ghi::Copies) -> ImageHandle {
	device.build_image(
		ghi::resources::image::Builder::new(Formats::RGBA8UNORM, Uses::RenderTarget | Uses::TransferSource)
			.extent(extent)
			.copies(copies),
	)
}

fn staging_bytes(device: &mut impl ghi::context::Context, len: usize) -> BufferHandle<[u8]> {
	device.build_buffer::<[u8]>(
		ghi::resources::buffer::Builder::new(Uses::TransferSource)
			.host_access(HostAccess::Write)
			.length(len),
	)
}

fn copy_buffer(
	context: &mut impl ghi::context::Context,
	queue_handle: QueueHandle,
	src: impl Into<ghi::BaseBufferHandle>,
	dst: impl Into<ghi::BaseBufferHandle>,
	dst_offset: usize,
	size: usize,
) {
	let copy = ghi::BufferCopyDescriptor::new(src.into(), 0, dst.into(), dst_offset, size);
	context.record(queue_handle, None, |r| r.copy_buffers(&[copy]));
}

fn storage_image_slot(slot: u32, access: ghi::AccessPolicies) -> ghi::ShaderResourceDescriptor {
	ghi::ShaderResourceDescriptor::single(ghi::ResourceSlot::new(slot), ghi::ResourceKind::StorageImage, access)
}

fn compute_pipeline(
	device: &mut impl ghi::context::Context,
	name: &str,
	(glsl, msl, hlsl): (&str, &str, &str),
	layout: &ghi::DescriptorSetLayout,
	push_constant_bytes: u32,
) -> PipelineHandle {
	let compute = shader(
		device,
		name,
		ShaderTypes::Compute,
		ShaderSource::PlatformNative { glsl, msl, msl_entry_point: "compute_main", hlsl, hlsl_entry_point: "compute_main" },
		[ghi::ShaderDescriptorSet::new(layout.clone())],
	);
	let ranges = [PushConstantRange::new(0, push_constant_bytes)];
	let push = if push_constant_bytes > 0 { &ranges[..] } else { &[] };
	device.create_compute_pipeline(pipelines::compute::Builder::new(push, ShaderParameter::new(&compute, ShaderTypes::Compute)))
}

fn create_loader_context(device: &BackendDevice) -> BackendContext {
	use ghi::device::Device as _;
	device.create_context().unwrap()
}

pub(super) fn resize(device: &mut impl ghi::context::Context, queue_handle: QueueHandle, copies: ghi::Copies) {
	let triangle = mesh(device, &TRIANGLE);
	let pipeline = triangle_pipeline(device, false);
	let mut extent = Extent::rectangle(1280, 720);
	let target = render_target(device, extent, copies);
	let frames = Frames::new(device, queue_handle);

	for i in 0..30 {
		if i == 2 {
			device.set_frames_in_flight(3);
		}
		let transfer = record_frame!(
			device,
			frames,
			i,
			frame |frame| if i == 5 {
				extent = Extent::rectangle(1920, 1080);
				frame.resize_image(target.into(), extent);
			},
			|recording| draw(recording, target, extent, pipeline, &triangle, None)
		);
		device.wait();
		assert!(!device.has_errors());
		check_triangle(&read_pixels(device, transfer), extent);
	}
}

pub(super) fn resize_layers(device: &mut impl ghi::context::Context, queue_handle: QueueHandle) {
	let extent = Extent::square(16);
	let target = device.build_image(
		ghi::resources::image::Builder::new(Formats::RGBA8UNORM, Uses::RenderTarget | Uses::TransferSource)
			.extent(extent)
			.array_layers(std::num::NonZeroU32::new(2)),
	);
	let frames = Frames::new(device, queue_handle);

	for (frame_index, (layers, layer)) in [(4, 3), (1, 0)].into_iter().enumerate() {
		let transfer = record_frame!(
			device,
			frames,
			frame_index as u64,
			frame |frame| frame.resize_image_layers(target.into(), extent, std::num::NonZeroU32::new(layers).unwrap()),
			|recording| {
				let attachments = [AttachmentInformation::color(
					target,
					Layouts::RenderTarget,
					ghi::LoadOp::Clear(clear_color(RED)),
					ghi::StoreOp::Store,
				)
				.layer(layer)];
				recording.render_pass(extent, &attachments).begin().end_render_pass();
				(layers == 1).then(|| transfer(recording, target))
			}
		);
		device.wait();
		assert!(!device.has_errors());
		if let Some(transfer) = transfer {
			assert!(read_pixels(device, transfer).iter().all(|p| *p == RED));
		}
	}
}

pub(super) fn resize_render_target_in_flight(device: &mut impl ghi::context::Context, queue_handle: QueueHandle) {
	let triangle = mesh(device, &TRIANGLE);
	let pipeline = triangle_pipeline(device, false);
	let mut extent = Extent::rectangle(640, 360);
	let target = render_target(device, extent, ghi::Copies::One);
	let frames = Frames::new(device, queue_handle);

	for i in 0..12 {
		record_frame!(
			device,
			frames,
			i,
			frame |frame| if i == 4 || i == 7 {
				extent = Extent::rectangle(extent.width() + 320, extent.height() + 180);
				frame.resize_image(target.into(), extent);
			},
			|recording| draw(recording, target, extent, pipeline, &triangle, None)
		);
	}
	device.wait();
	assert!(!device.has_errors());
}

pub(super) fn resize_dynamic_buffer(device: &mut impl ghi::context::Context, queue_handle: QueueHandle) {
	let buffer = device.build_buffer::<[u8]>(
		ghi::resources::buffer::Builder::new(Uses::Storage)
			.host_access(HostAccess::Write)
			.copies(ghi::Copies::PerFrame)
			.length(64),
	);
	let frames = Frames::new(device, queue_handle);

	for i in 0..12 {
		if i == 4 {
			device.resize_buffer(buffer, 4096);
		}
		record_frame!(device, frames, i, frame |frame| frame.map(buffer).fill(i as u8), |_r| {});
	}
	device.wait();
	assert!(!device.has_errors());
}

pub(super) fn array_buffer_round_trip(device: &mut impl ghi::context::Context, queue_handle: QueueHandle) {
	const LENGTH: usize = 5;
	let builder = || {
		ghi::resources::buffer::Builder::new(Uses::Storage | Uses::TransferSource | Uses::TransferDestination)
			.length(LENGTH)
			.host_access(HostAccess::Write)
	};
	let source = device.build_buffer::<[u32]>(builder());
	let destination = device.build_buffer::<[u32]>(builder());

	let values = buffer_contents(device, source);
	assert_eq!(values.len(), LENGTH);
	values.copy_from_slice(&[3, 1, 4, 1, 5]);
	copy_buffer(device, queue_handle, source, destination, 0, LENGTH * std::mem::size_of::<u32>());
	assert!(!device.has_errors());
	assert_eq!(buffer_contents(device, destination), &[3, 1, 4, 1, 5]);
}

pub(super) fn dynamic_data(device: &mut impl ghi::context::Context, queue_handle: QueueHandle) {
	let triangle = mesh(device, &TRIANGLE);
	let pipeline = triangle_pipeline(device, true);
	let extent = Extent::rectangle(1920, 1080);
	let (w, h) = (extent.width() as usize, extent.height() as usize);
	let target = render_target(device, extent, ghi::Copies::One);
	let frames = Frames::new(device, queue_handle);
	let corners = [w * h - 1, w * (h - 1), 0, w - 1];

	for i in 0..20 {
		let (sin, cos) = ((i as f32) * std::f32::consts::FRAC_PI_2).sin_cos();
		let matrix = [cos, -sin, 0.0, 0.0, sin, cos, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0];
		let transfer = record_frame!(device, frames, i, |r| draw(r, target, extent, pipeline, &triangle, Some(matrix)));
		device.wait();
		assert!(!device.has_errors());
		assert_eq!(read_pixels(device, transfer)[corners[i as usize % 4]], GREEN, "frame {i}");
	}
}

pub(super) fn previous_frame_transfers(device: &mut impl ghi::context::Context, queue_handle: QueueHandle) {
	let extent = Extent::square(2);
	let upload = device.build_image(
		ghi::resources::image::Builder::new(Formats::RGBA8UNORM, Uses::Image | Uses::TransferSource | Uses::Clear)
			.extent(extent)
			.copies(ghi::Copies::PerFrame),
	);
	let history = device.build_image(
		ghi::resources::image::Builder::new(Formats::RGBA8UNORM, Uses::Image | Uses::TransferSource | Uses::TransferDestination)
			.extent(extent)
			.copies(ghi::Copies::PerFrame),
	);
	let frames = Frames::new(device, queue_handle);

	let mut transfers = Vec::new();
	for (frame_index, color) in [RED, GREEN].into_iter().enumerate() {
		record_frame!(device, frames, frame_index as u64, |recording| {
			recording.clear_images(&[(upload.into(), clear_color(color))]);
			recording.blit_image(upload.into(), Layouts::Transfer, history.into(), Layouts::Transfer);
			if frame_index == 1 {
				transfers.push(transfer(recording, history));
				transfers.push(recording.transfer_texture_with_frame(history.into(), -1).unwrap());
			}
		});
	}
	device.wait();

	let [current, previous] = transfers[..] else { panic!("expected 2 transfers") };
	assert!(read_pixels(device, current).iter().all(|p| *p == GREEN));
	assert!(read_pixels(device, previous).iter().all(|p| *p == RED));
	assert!(!device.has_errors());
}

pub(super) fn multiframe_resources(device: &mut impl ghi::context::Context, queue_handle: QueueHandle) {
	device.set_frames_in_flight(3);
	let layout = ghi::DescriptorSetLayout::new(
		"Multiframe Images",
		[storage_image_slot(0, ghi::AccessPolicies::WRITE), storage_image_slot(1, ghi::AccessPolicies::READ)],
	);
	let pipeline = compute_pipeline(
		device,
		"Multiframe Resources",
		(
			"#version 450\n#pragma shader_stage(compute)\n#extension GL_EXT_descriptor_heap : require\n#extension GL_EXT_nonuniform_qualifier : require\n\
			layout(constant_id = 1984) const uint SET0 = 0u;\n\
			layout(push_constant) uniform PushConstants { uvec2 sets[15]; layout(offset = 128) float value; } push_constants;\n\
			layout(descriptor_heap, descriptor_stride = 64, rgba8) uniform image2D images[];\n\
			layout(descriptor_heap, descriptor_stride = 64, rgba8) uniform readonly image2D read_images[];\n\
			layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;\n\
			void main() { uint base = push_constants.sets[SET0].x; imageStore(images[base], ivec2(0, 0), vec4(vec3(push_constants.value), 1)); imageStore(images[base], ivec2(1, 0), imageLoad(read_images[base + 1], ivec2(0, 0))); }",
			"#include <metal_stdlib>\nusing namespace metal;\n\
			struct Resources { texture2d<float, access::write> image [[id(0)]]; texture2d<float, access::read> last_frame_image [[id(1)]]; };\n\
			kernel void compute_main(uint2 gid [[thread_position_in_grid]], constant Resources& resources [[buffer(16)]], constant float& value [[buffer(15)]]) {\n\
				resources.image.write(float4(value, value, value, 1.0), uint2(0, 0));\n\
				resources.image.write(resources.last_frame_image.read(uint2(0, 0)), uint2(1, 0));\n\
			}",
			"cbuffer _BeslSets : register(b1, space0) { uint4 _besl_sets[1]; };\n\
			static RWTexture2D<float4> image = ResourceDescriptorHeap[_besl_sets[0].x];\n\
			static RWTexture2D<float4> last_frame_image = ResourceDescriptorHeap[_besl_sets[0].x+1u];\n\
			struct PushConstant { float value; }; ConstantBuffer<PushConstant> push_constant : register(b0, space0);\n\
			[numthreads(1, 1, 1)] void compute_main(uint3 gid : SV_DispatchThreadID) {\n\
				image[uint2(0, 0)] = float4(push_constant.value.xxx, 1.0); image[uint2(1, 0)] = last_frame_image[uint2(0, 0)];\n\
			}",
		),
		&layout,
		4,
	);
	let image = device.build_image(
		ghi::resources::image::Builder::new(Formats::RGBA8UNORM, Uses::Storage | Uses::TransferSource)
			.extent(Extent::square(2))
			.copies(ghi::Copies::PerFrame),
	);
	let set = device.create_descriptor_set(None, &layout);
	device.write(&[
		ghi::DescriptorWrite::image(set, ghi::ResourceSlot::new(0), image, Layouts::General),
		ghi::DescriptorWrite::image(set, ghi::ResourceSlot::new(1), image, Layouts::General).with_frame_offset(-1),
	]);
	let frames = Frames::new(device, queue_handle);

	let gray = [127, 128].map(|v| RGBAu8 { r: v, g: v, b: v, a: 255 });
	let empty = RGBAu8 { r: 0, g: 0, b: 0, a: 0 };
	let white = RGBAu8 { r: 255, g: 255, b: 255, a: 255 };
	let expectations: [(Option<f32>, &[RGBAu8], &[RGBAu8]); 4] = [
		(Some(0.5), &gray, &[empty]),
		(Some(1.0), &[white], &gray),
		(None, &[empty], &[empty]),
		(None, &gray, &[empty]),
	];
	for (frame_index, (value, first, second)) in expectations.into_iter().enumerate() {
		let transfer = record_frame!(device, frames, frame_index as u64, |recording| {
			if let Some(value) = value {
				let bound = recording.bind_compute_pipeline(pipeline);
				bound.write_push_constant(0, [value]);
				bound.bind_descriptor_sets(&[set]).dispatch(DispatchExtent::new(Extent::square(1), Extent::square(1)));
			}
			transfer(recording, image)
		});
		device.wait();
		let pixels = read_pixels(device, transfer);
		assert!(first.contains(&pixels[0]), "frame {frame_index}: {:?}", pixels[0]);
		assert!(second.contains(&pixels[1]), "frame {frame_index}: {:?}", pixels[1]);
		assert!(!device.has_errors());
	}
}

fn volume_round_trip(
	device: &mut impl ghi::context::Context,
	queue_handle: QueueHandle,
	name: &str,
	source_format: Formats,
	extent: Extent,
	source_bytes: &[u8],
	expected: &[u8],
	shaders: (&str, &str, &str),
) {
	let source = device.build_image(
		ghi::resources::image::Builder::new(source_format, Uses::Image | Uses::TransferDestination).extent(extent),
	);
	let copy_layout = ghi::ImageCopyLayout::new(source_format, extent, extent.depth() as usize).unwrap();
	let staging = staging_bytes(device, copy_layout.padded_size);
	copy_layout.write_rows(buffer_contents(device, staging), source_bytes, copy_layout.compact_bytes_per_row);
	device.record(queue_handle, None, |r| {
		r.copy_buffer_to_images(&[copy_layout.copy(staging.into(), 0, source.into(), 0)]);
	});
	let destination = device.build_image(
		ghi::resources::image::Builder::new(Formats::RGBA8UNORM, Uses::Storage | Uses::TransferSource).extent(extent),
	);
	let layout = ghi::DescriptorSetLayout::new(
		name,
		[
			ghi::ShaderResourceDescriptor::single(ghi::ResourceSlot::new(0), ghi::ResourceKind::SampledImage, ghi::AccessPolicies::READ)
				.texture_view_type(ghi::TextureViewTypes::Texture3D),
			storage_image_slot(1, ghi::AccessPolicies::WRITE).texture_view_type(ghi::TextureViewTypes::Texture3D),
		],
	);
	let pipeline = compute_pipeline(device, name, shaders, &layout, 0);
	let set = device.create_descriptor_set(Some(name), &layout);
	device.write(&[
		ghi::DescriptorWrite::image(set, ghi::ResourceSlot::new(0), source, Layouts::Read),
		ghi::DescriptorWrite::image(set, ghi::ResourceSlot::new(1), destination, Layouts::General),
	]);

	let transfer = record_frame!(device, Frames::new(device, queue_handle), 0, |recording| {
		recording
			.bind_compute_pipeline(pipeline)
			.bind_descriptor_sets(&[set])
			.dispatch(DispatchExtent::new(extent, Extent::new(1, 1, 1)));
		transfer(recording, destination)
	});
	device.wait();

	let readback = device.get_image_data(transfer).unwrap();
	assert_eq!((readback.extent, readback.bytes_per_row, readback.bytes_per_image), (extent, 12, 24));
	assert_eq!(readback.bytes, expected);
	assert!(!device.has_errors());
}

pub(super) fn texture3d_lut_round_trip(device: &mut impl ghi::context::Context, queue_handle: QueueHandle) {
	let extent = Extent::new(3, 2, 2);
	let mut expected = vec![0u8; (extent.width() * extent.height() * extent.depth() * 4) as usize];
	for z in 0..extent.depth() {
		for y in 0..extent.height() {
			for x in 0..extent.width() {
				let offset = (((z * extent.height() + y) * extent.width() + x) * 4) as usize;
				expected[offset..offset + 4].copy_from_slice(&[(17 + x * 29) as u8, (31 + y * 53) as u8, (47 + z * 71) as u8, 255]);
			}
		}
	}
	volume_round_trip(
		device,
		queue_handle,
		"Texture3D LUT round trip",
		Formats::RGBA8UNORM,
		extent,
		&expected,
		&expected,
		(
			"#version 450\n#pragma shader_stage(compute)\n#extension GL_EXT_descriptor_heap : require\n#extension GL_EXT_nonuniform_qualifier : require\n#extension GL_EXT_samplerless_texture_functions : require\n\
			layout(constant_id = 1984) const uint SET0 = 0u;\n\
			layout(push_constant) uniform Sets { uvec2 sets[15]; } push_constants;\n\
			layout(descriptor_heap, descriptor_stride = 64) uniform texture3D source_textures[];\n\
			layout(descriptor_heap, descriptor_stride = 64, rgba8) uniform writeonly image3D destination_textures[];\n\
			layout(local_size_x=1, local_size_y=1, local_size_z=1) in;\n\
			void main() { uint base = push_constants.sets[SET0].x; ivec3 p = ivec3(gl_GlobalInvocationID); imageStore(destination_textures[base + 1], p, texelFetch(source_textures[base], p, 0)); }",
			"#include <metal_stdlib>\nusing namespace metal;\n\
			struct Resources { texture3d<float, access::read> src [[id(0)]]; texture3d<float, access::write> dst [[id(1)]]; };\n\
			kernel void compute_main(uint3 gid [[thread_position_in_grid]], constant Resources& r [[buffer(16)]]) { r.dst.write(r.src.read(gid), gid); }",
			"cbuffer _BeslSets : register(b1, space0) { uint4 _besl_sets[1]; };\n\
			static Texture3D<float4> src = ResourceDescriptorHeap[_besl_sets[0].x];\n\
			static RWTexture3D<float4> dst = ResourceDescriptorHeap[_besl_sets[0].x+1u];\n\
			[numthreads(1, 1, 1)] void compute_main(uint3 gid : SV_DispatchThreadID) { dst[gid] = src.Load(int4(gid, 0)); }",
		),
	);
}

pub(super) fn unsigned_volume_round_trip(device: &mut impl ghi::context::Context, queue_handle: QueueHandle) {
	let extent = Extent::new(3, 2, 2);
	let texels: Vec<u16> = (0..(extent.width() * extent.height() * extent.depth()) as u16)
		.map(|i| 0x8421u16.rotate_left(u32::from(i)) ^ i)
		.collect();
	let source_bytes: Vec<u8> = texels.iter().flat_map(|t| t.to_le_bytes()).collect();
	let expected: Vec<u8> = texels.iter().flat_map(|t| [t.to_le_bytes()[0], t.to_le_bytes()[1], 0, 255]).collect();

	volume_round_trip(
		device,
		queue_handle,
		"Unsigned volume round trip",
		Formats::U16,
		extent,
		&source_bytes,
		&expected,
		(
			"#version 450\n#pragma shader_stage(compute)\n#extension GL_EXT_descriptor_heap : require\n#extension GL_EXT_nonuniform_qualifier : require\n#extension GL_EXT_samplerless_texture_functions : require\n\
			layout(constant_id = 1984) const uint SET0 = 0u;\n\
			layout(push_constant) uniform Sets { uvec2 sets[15]; } push_constants;\n\
			layout(descriptor_heap, descriptor_stride = 64) uniform utexture3D source_textures[];\n\
			layout(descriptor_heap, descriptor_stride = 64, rgba8) uniform writeonly image3D destination_textures[];\n\
			layout(local_size_x=1, local_size_y=1, local_size_z=1) in;\n\
			void main() { uint base = push_constants.sets[SET0].x; ivec3 p = ivec3(gl_GlobalInvocationID); uint t = texelFetch(source_textures[base], p, 0).x; imageStore(destination_textures[base + 1], p, vec4(float(t & 255u), float(t >> 8u), 0.0, 255.0) / 255.0); }",
			"#include <metal_stdlib>\nusing namespace metal;\n\
			struct Resources { texture3d<uint, access::read> src [[id(0)]]; texture3d<float, access::write> dst [[id(1)]]; };\n\
			kernel void compute_main(uint3 gid [[thread_position_in_grid]], constant Resources& r [[buffer(16)]]) { uint t = r.src.read(gid).x; r.dst.write(float4(float(t & 255u), float(t >> 8u), 0.0, 255.0) / 255.0, gid); }",
			"cbuffer _BeslSets : register(b1, space0) { uint4 _besl_sets[1]; };\n\
			static Texture3D<uint> src = ResourceDescriptorHeap[_besl_sets[0].x];\n\
			static RWTexture3D<float4> dst = ResourceDescriptorHeap[_besl_sets[0].x+1u];\n\
			[numthreads(1, 1, 1)] void compute_main(uint3 gid : SV_DispatchThreadID) { uint t = src.Load(int4(gid, 0)); dst[gid] = float4(float(t & 255u), float(t >> 8u), 0.0, 255.0) / 255.0; }",
		),
	);
}

pub(super) fn texture_region_uploads(device: &mut impl ghi::context::Context, queue_handle: QueueHandle) {
	const WIDTH: usize = 37;
	const HEIGHT: usize = 29;
	let extent = Extent::rectangle(WIDTH as u32, HEIGHT as u32);
	let image = device.build_image(
		ghi::resources::image::Builder::new(Formats::R8UNORM, Uses::Image | Uses::TransferSource | Uses::TransferDestination)
			.extent(extent),
	);
	let readback = device.build_image(
		ghi::resources::image::Builder::new(Formats::R8UNORM, Uses::TransferSource | Uses::TransferDestination).extent(extent),
	);
	let staging = device.build_buffer::<[u8]>(
		ghi::resources::buffer::Builder::new(Uses::TransferSource)
			.host_access(HostAccess::Write)
			.copies(ghi::Copies::PerFrame)
			.length(ghi::ImageCopyLayout::new(Formats::R8UNORM, extent, 1).unwrap().padded_size),
	);
	let frames = Frames::new(device, queue_handle);
	let mut expected = vec![17u8; WIDTH * HEIGHT];
	let patches = [([0, 0], [WIDTH as u32, HEIGHT as u32]), ([3, 5], [7, 9]), ([31, 24], [6, 5])]
		.map(|(offset, size)| ghi::resources::image::Region { offset, size });

	for (index, patch) in patches.into_iter().enumerate() {
		let start = patch.offset[1] as usize * WIDTH + patch.offset[0] as usize;
		if index > 0 {
			for row in 0..patch.size[1] as usize {
				expected[start + row * WIDTH..][..patch.size[0] as usize].fill(40 + index as u8);
			}
		}
		let layout = ghi::ImageCopyLayout::new(Formats::R8UNORM, Extent::rectangle(patch.size[0], patch.size[1]), 1).unwrap();
		let copy = layout.copy(staging.into(), 0, image.into(), 0).region(patch);
		let transfer = record_frame!(
			device,
			frames,
			index as u64,
			frame |frame| layout.write_rows(frame.map(staging), &expected[start..], WIDTH),
			|recording| {
				recording.copy_buffer_to_images(&[copy]);
				recording.blit_image(image.into(), Layouts::Transfer, readback.into(), Layouts::Transfer);
				transfer(recording, readback)
			}
		);
		device.wait();
		assert_eq!(device.get_image_data(transfer).unwrap().bytes, expected);
		assert!(!device.has_errors());
	}
}

pub(super) fn exported_image_keeps_contents_and_mips(
	device: &BackendDevice,
	context: &mut BackendContext,
	queue_handle: QueueHandle,
) {
	const MIP_LEVELS: u32 = 3;
	const SIDE: usize = 4;
	const ROW_BYTES: usize = SIDE * 4;
	let expected: Vec<u8> = (0..SIDE * ROW_BYTES).map(|i| i as u8).collect();
	let mut loader = create_loader_context(device);
	let image = loader.build_image(
		ghi::resources::image::Builder::new(Formats::RGBA8UNORM, Uses::Image | Uses::TransferDestination | Uses::TransferSource)
			.extent(Extent::square(SIDE as u32))
			.mip_levels(MIP_LEVELS),
	);
	let base = ghi::ImageCopyLayout::new(Formats::RGBA8UNORM, Extent::square(SIDE as u32), 1).unwrap();
	let staging = staging_bytes(&mut loader, base.padded_size);
	base.write_rows(buffer_contents(&mut loader, staging), &expected, ROW_BYTES);
	loader.record(queue_handle, None, |r| {
		r.copy_buffer_to_images(&[base.copy(staging.into(), 0, image.into(), 0)]);
	});
	let image = context.intern_image(loader.export_image(image));

	let last_mip_layout = ghi::ImageCopyLayout::new(Formats::RGBA8UNORM, Extent::square(1), 1).unwrap();
	let last_mip = staging_bytes(context, last_mip_layout.padded_size);
	let transfer = record_frame!(context, Frames::new(context, queue_handle), 0, |recording| {
		recording.copy_buffer_to_images(&[last_mip_layout.copy(last_mip.into(), 0, image.into(), MIP_LEVELS - 1)]);
		transfer(recording, image)
	});
	context.wait();

	let readback = context.get_image_data(transfer).unwrap();
	for (row, texels) in expected.chunks(ROW_BYTES).enumerate() {
		assert_eq!(&readback.bytes[row * readback.bytes_per_row..][..ROW_BYTES], texels);
	}
	assert!(!ghi::context::Context::has_errors(context));
}

pub(super) fn imported_buffer_receives_copies(device: &BackendDevice, context: &mut BackendContext, queue_handle: QueueHandle) {
	let expected: [u8; 64] = std::array::from_fn(|i| (i * 3) as u8);
	let destination = context.build_buffer::<[u8; 64]>(
		ghi::resources::buffer::Builder::new(Uses::TransferDestination).host_access(HostAccess::Write),
	);
	let mut loader = create_loader_context(device);
	let imported = loader.import_buffer(context.share_buffer(destination));
	let staging = loader.build_buffer_with::<[u8; 64]>(
		ghi::resources::buffer::Builder::new(Uses::TransferSource).host_access(HostAccess::Write),
		|b| *b = expected,
	);
	copy_buffer(&mut loader, queue_handle, staging, imported, 0, 64);
	assert_eq!(buffer_contents(context, destination), &expected);
	assert!(!ghi::context::Context::has_errors(&loader));
}

pub(super) fn imported_private_buffer_keeps_copies_made_before_its_owner_records(
	device: &BackendDevice,
	context: &mut BackendContext,
	queue_handle: QueueHandle,
) {
	let expected: [u8; 64] = std::array::from_fn(|i| (i * 3 + 1) as u8);
	let destination = context.build_buffer::<[u8; 64]>(
		ghi::resources::buffer::Builder::new(Uses::TransferDestination | Uses::TransferSource),
	);
	let mut loader = create_loader_context(device);
	let imported = loader.import_buffer(context.share_buffer(destination));
	let staging = loader.build_buffer_with::<[u8; 64]>(
		ghi::resources::buffer::Builder::new(Uses::TransferSource).host_access(HostAccess::Write),
		|b| *b = expected,
	);
	copy_buffer(&mut loader, queue_handle, staging, imported, 0, 64);

	let readback = context.build_buffer::<[u8; 64]>(
		ghi::resources::buffer::Builder::new(Uses::TransferDestination).host_access(HostAccess::Read),
	);
	copy_buffer(context, queue_handle, destination, readback, 0, 64);
	assert_eq!(buffer_contents(context, readback), &expected);
	assert!(!ghi::context::Context::has_errors(&loader));
	assert!(!ghi::context::Context::has_errors(context));
}

pub(super) fn imported_private_buffer_keeps_copies_made_while_its_zero_fill_runs(
	device: &BackendDevice,
	context: &mut BackendContext,
	queue_handle: QueueHandle,
) {
	const SIZE: usize = 256 << 20;
	let expected = [42u8; 64];
	let destination = context.build_buffer::<[u8]>(
		ghi::resources::buffer::Builder::new(Uses::TransferDestination | Uses::TransferSource).length(SIZE),
	);
	let mut loader = create_loader_context(device);
	let staging = loader.build_buffer_with::<[u8; 64]>(
		ghi::resources::buffer::Builder::new(Uses::TransferSource).host_access(HostAccess::Write),
		|b| *b = expected,
	);
	let readback = context.build_buffer::<[u8; 64]>(
		ghi::resources::buffer::Builder::new(Uses::TransferDestination).host_access(HostAccess::Read),
	);
	let frames = Frames::new(context, queue_handle);
	record_frame!(context, frames, 0, |_r| {});
	let imported = loader.import_buffer(context.share_buffer(destination));
	copy_buffer(&mut loader, queue_handle, staging, imported, 0, 64);

	context.wait();
	copy_buffer(context, queue_handle, destination, readback, 0, 64);
	assert_eq!(buffer_contents(context, readback), &expected);
	assert!(!ghi::context::Context::has_errors(&loader));
	assert!(!ghi::context::Context::has_errors(context));
}

pub(super) fn transferred_mapping_feeds_every_later_copy(context: &mut BackendContext, queue_handle: QueueHandle) {
	let staging = context.build_buffer::<[u8; 64]>(
		ghi::resources::buffer::Builder::new(Uses::TransferSource).host_access(HostAccess::Write),
	);
	let destination = context.build_buffer::<[u8; 128]>(
		ghi::resources::buffer::Builder::new(Uses::TransferDestination).host_access(HostAccess::Write),
	);
	let (address, byte_count) = unsafe { context.map_unsynchronized(staging) }.into_raw_parts();
	assert_eq!(byte_count, 64);
	for (batch, value) in [3u8, 7].into_iter().enumerate() {
		unsafe { std::slice::from_raw_parts_mut(address as *mut u8, 64) }.fill(value);
		copy_buffer(context, queue_handle, staging, destination, batch * 64, 64);
	}
	let contents = buffer_contents(context, destination);
	assert_eq!((&contents[..64], &contents[64..]), (&[3; 64][..], &[7; 64][..]));
	assert!(!ghi::context::Context::has_errors(context));
}

pub(super) fn dynamic_buffer_created_in_a_frame_has_a_copy_per_frame(context: &mut BackendContext, queue_handle: QueueHandle) {
	context.set_frames_in_flight(2);
	let signal = context.create_synchronizer(None, true);
	let mut buffer = None;

	for frame_index in 0..4u64 {
		context
			.queue(queue_handle)
			.execute(Some(FrameRequest::new(frame_index, signal)), &[], signal, |execution| {
				let frame = execution.frame().unwrap();
				match frame_index {
					1 => {
						let created = frame.build_buffer::<[u32; 4]>(
							ghi::resources::buffer::Builder::new(Uses::Storage)
								.host_access(HostAccess::Write)
								.copies(ghi::Copies::PerFrame),
						);
						*frame.map(created) = [1; 4];
						buffer = Some(created);
					}
					2 => assert_eq!(*frame.map(buffer.unwrap()), [0; 4]),
					3 => assert_eq!(*frame.map(buffer.unwrap()), [1; 4]),
					_ => {}
				}
				[]
			});
	}
	context.wait();
	assert!(!ghi::context::Context::has_errors(context));
}

pub(super) fn mip_chains_stop_at_one_texel(device: &mut impl ghi::context::Context, queue_handle: QueueHandle) {
	const VIEWS: [u32; 8] = [0, 1, 2, 3, 4, 5, 6, 10];
	const PAST_CHAIN: u32 = 10;
	let value = |view: u32| if view == PAST_CHAIN { 250 } else { (view as u8 + 1) * 20 };

	let fill_layout = ghi::DescriptorSetLayout::new("Mip Chain Fill", [storage_image_slot(0, ghi::AccessPolicies::WRITE)]);
	let probe_layout = ghi::DescriptorSetLayout::new(
		"Mip Chain Probe",
		[storage_image_slot(0, ghi::AccessPolicies::READ), storage_image_slot(1, ghi::AccessPolicies::WRITE)],
	);
	let fill = compute_pipeline(
		device,
		"Mip Chain Fill",
		(
			"#version 450\n#pragma shader_stage(compute)\n#extension GL_EXT_descriptor_heap : require\n#extension GL_EXT_nonuniform_qualifier : require\n\
			layout(constant_id = 1984) const uint SET0 = 0u;\n\
			layout(push_constant) uniform PushConstants { uvec2 sets[15]; layout(offset = 128) float value; } push_constants;\n\
			layout(descriptor_heap, descriptor_stride = 64, rgba8) uniform image2D images[];\n\
			layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;\n\
			void main() { imageStore(images[push_constants.sets[SET0].x], ivec2(gl_GlobalInvocationID.xy), vec4(push_constants.value, 0.0, 0.0, 1.0)); }",
			"#include <metal_stdlib>\nusing namespace metal;\n\
			struct Resources { texture2d<float, access::write> image [[id(0)]]; };\n\
			kernel void compute_main(uint2 gid [[thread_position_in_grid]], constant Resources& r [[buffer(16)]], constant float& value [[buffer(15)]]) { r.image.write(float4(value, 0.0, 0.0, 1.0), gid); }",
			"cbuffer _BeslSets : register(b1, space0) { uint4 _besl_sets[1]; };\n\
			static RWTexture2D<float4> image = ResourceDescriptorHeap[_besl_sets[0].x];\n\
			struct PushConstant { float value; }; ConstantBuffer<PushConstant> push_constant : register(b0, space0);\n\
			[numthreads(1, 1, 1)] void compute_main(uint3 gid : SV_DispatchThreadID) { image[gid.xy] = float4(push_constant.value, 0.0, 0.0, 1.0); }",
		),
		&fill_layout,
		4,
	);
	let probe = compute_pipeline(
		device,
		"Mip Chain Probe",
		(
			"#version 450\n#pragma shader_stage(compute)\n#extension GL_EXT_descriptor_heap : require\n#extension GL_EXT_nonuniform_qualifier : require\n\
			layout(constant_id = 1984) const uint SET0 = 0u;\n\
			layout(push_constant) uniform PushConstants { uvec2 sets[15]; layout(offset = 128) uint index; } push_constants;\n\
			layout(descriptor_heap, descriptor_stride = 64, rgba8) uniform image2D images[];\n\
			layout(descriptor_heap, descriptor_stride = 64, rgba8) uniform readonly image2D read_images[];\n\
			layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;\n\
			void main() { uint base = push_constants.sets[SET0].x; imageStore(images[base + 1], ivec2(push_constants.index, 0), imageLoad(read_images[base], ivec2(0, 0))); }",
			"#include <metal_stdlib>\nusing namespace metal;\n\
			struct Resources { texture2d<float, access::read> probed [[id(0)]]; texture2d<float, access::write> results [[id(1)]]; };\n\
			kernel void compute_main(constant Resources& r [[buffer(16)]], constant uint& index [[buffer(15)]]) { r.results.write(r.probed.read(uint2(0, 0)), uint2(index, 0)); }",
			"cbuffer _BeslSets : register(b1, space0) { uint4 _besl_sets[1]; };\n\
			static RWTexture2D<float4> probed = ResourceDescriptorHeap[_besl_sets[0].x];\n\
			static RWTexture2D<float4> results = ResourceDescriptorHeap[_besl_sets[0].x + 1u];\n\
			struct PushConstant { uint index; }; ConstantBuffer<PushConstant> push_constant : register(b0, space0);\n\
			[numthreads(1, 1, 1)] void compute_main() { results[uint2(push_constant.index, 0)] = probed[uint2(0, 0)]; }",
		),
		&probe_layout,
		4,
	);

	let image = device.build_image(
		ghi::resources::image::Builder::new(Formats::RGBA8UNORM, Uses::Storage)
			.extent(Extent::rectangle(8, 4))
			.mip_levels(16),
	);
	let results = device.build_image(
		ghi::resources::image::Builder::new(Formats::RGBA8UNORM, Uses::Storage | Uses::TransferSource)
			.extent(Extent::rectangle(VIEWS.len() as u32, 1)),
	);
	let sets = VIEWS.map(|view| {
		let fill_set = device.create_descriptor_set(None, &fill_layout);
		let probe_set = device.create_descriptor_set(None, &probe_layout);
		device.write(&[
			ghi::DescriptorWrite::image_mip(fill_set, ghi::ResourceSlot::new(0), image, Layouts::General, view),
			ghi::DescriptorWrite::image_mip(probe_set, ghi::ResourceSlot::new(0), image, Layouts::General, view),
			ghi::DescriptorWrite::image(probe_set, ghi::ResourceSlot::new(1), results, Layouts::General),
		]);
		(view, fill_set, probe_set)
	});
	let frames = Frames::new(device, queue_handle);

	for (frame_index, (extent, mips)) in [(Extent::rectangle(8, 4), 4), (Extent::square(32), 6)].into_iter().enumerate() {
		let transfer = record_frame!(
			device,
			frames,
			frame_index as u64,
			frame |frame| frame.resize_image(image.into(), extent),
			|recording| {
				for &(view, fill_set, _) in sets.iter().filter(|(v, ..)| *v < mips || *v == PAST_CHAIN) {
					let bound = recording.bind_compute_pipeline(fill);
					bound.bind_descriptor_sets(&[fill_set]);
					bound.write_push_constant(0, [f32::from(value(view)) / 255.0]);
					bound.dispatch(DispatchExtent::new(extent.mip(view.min(mips - 1)), Extent::square(1)));
				}
				for (index, &(_, _, probe_set)) in sets.iter().enumerate() {
					let bound = recording.bind_compute_pipeline(probe);
					bound.bind_descriptor_sets(&[probe_set]);
					bound.write_push_constant(0, [index as u32]);
					bound.dispatch(DispatchExtent::new(Extent::square(1), Extent::square(1)));
				}
				transfer(recording, results)
			}
		);
		device.wait();
		assert!(!device.has_errors());
		let probed: Vec<_> = read_pixels(device, transfer).iter().map(|p| p.r).collect();
		let expected = VIEWS.map(|v| value(if v < mips - 1 { v } else { PAST_CHAIN })).to_vec();
		assert_eq!(probed, expected, "extent {extent:?}");
	}
}
