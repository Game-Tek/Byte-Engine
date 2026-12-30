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

/// Verifies that a 1,024-element combined image-sampler table fits across 3 frames in flight without exhausting
/// sampler descriptor limits and reflects streamed image updates each frame.
pub(super) fn large_combined_image_sampler_table_works_across_frames(
	device: &mut BackendContext,
	queue_handle: QueueHandle,
) {
	const TABLE_SIZE: u32 = 1024;
	device.set_frames_in_flight(3);

	let slot = ghi::ResourceSlot::new(0);
	let table_resource = ghi::ShaderResourceDescriptor::new(
		slot,
		ghi::ResourceKind::CombinedImageSampler,
		TABLE_SIZE,
		ghi::AccessPolicies::READ,
	);
	let layout = ghi::DescriptorSetLayout::new("Large Combined Table", [table_resource]);

	let vertex = shader(
		device,
		"Fullscreen Triangle",
		ShaderTypes::Vertex,
		ShaderSource::PlatformNative {
			glsl: "#version 450\n#pragma shader_stage(vertex)\nvoid main() { vec2 p[3] = vec2[](vec2(-1,-1),vec2(-1,3),vec2(3,-1)); gl_Position = vec4(p[gl_VertexIndex], 0, 1); }",
			msl: "#include <metal_stdlib>\nusing namespace metal; vertex float4 vertex_main(uint id [[vertex_id]]) { float2 p[3] = {float2(-1,-1),float2(-1,3),float2(3,-1)}; return float4(p[id], 0, 1); }",
			msl_entry_point: "vertex_main",
			hlsl: "float4 vertex_main(uint id : SV_VertexID) : SV_POSITION { float2 p[3] = {float2(-1,-1),float2(-1,3),float2(3,-1)}; return float4(p[id], 0, 1); }",
			hlsl_entry_point: "vertex_main",
		},
		[],
	);
	let fragment = shader(
		device,
		"Large Table Sample",
		ShaderTypes::Fragment,
		ShaderSource::PlatformNative {
			glsl: "#version 450\n#pragma shader_stage(fragment)\n#extension GL_EXT_descriptor_heap : require\n#extension GL_EXT_nonuniform_qualifier : require\nlayout(constant_id = 1984) const uint SET0 = 0u; layout(push_constant) uniform Sets { uvec2 sets[15]; } push_constants; layout(descriptor_heap, descriptor_stride = 64) uniform texture2D textures[]; layout(descriptor_heap) uniform sampler samplers[]; layout(location=0) out vec4 output_color; void main() { uvec2 base = push_constants.sets[SET0]; output_color = texture(sampler2D(textures[base.x], samplers[base.y]), vec2(0.5)); }",
			msl: "#include <metal_stdlib>\nusing namespace metal; struct Table { texture2d<float> textures [[id(0)]][1024]; sampler samplers [[id(1024)]][1024]; }; fragment float4 fragment_main(constant Table& t [[buffer(16)]]) { return t.textures[0].sample(t.samplers[0], float2(0.5)); }",
			msl_entry_point: "fragment_main",
			hlsl: "cbuffer _BeslSets : register(b1, space0) { uint4 _besl_sets[1]; }; static Texture2D<float4> t = ResourceDescriptorHeap[_besl_sets[0].x]; static SamplerState s = SamplerDescriptorHeap[_besl_sets[0].y]; float4 fragment_main() : SV_TARGET0 { return t.Sample(s, float2(0.5, 0.5)); }",
			hlsl_entry_point: "fragment_main",
		},
		[ghi::ShaderDescriptorSet::new(layout.clone())],
	);
	let pipeline = ghi::ContextCreate::create_raster_pipeline(
		device,
		pipelines::raster::Builder::new(
			&[],
			&[],
			&[
				ShaderParameter::new(&vertex, ShaderTypes::Vertex),
				ShaderParameter::new(&fragment, ShaderTypes::Fragment),
			],
			&[AttachmentDescriptor::new(Formats::RGBA8UNORM)],
		),
	);

	let red_img = device.build_image(
		ghi::resources::image::Builder::new(Formats::RGBA8UNORM, Uses::Image | Uses::RenderTarget)
			.extent(Extent::square(1)),
	);
	let green_img = device.build_image(
		ghi::resources::image::Builder::new(Formats::RGBA8UNORM, Uses::Image | Uses::RenderTarget)
			.extent(Extent::square(1)),
	);
	let target = device.build_image(
		ghi::resources::image::Builder::new(Formats::RGBA8UNORM, Uses::RenderTarget | Uses::TransferSource)
			.extent(Extent::square(2)),
	);
	let sampler = device.build_sampler(ghi::resources::sampler::Builder::new());
	let set = device.create_descriptor_set(None, &layout);

	let initial: Vec<_> = (0..TABLE_SIZE)
		.map(|element| ghi::DescriptorWrite::combined_image_sampler_array(set, slot, red_img, sampler, Layouts::Read, element))
		.collect();
	device.write(&initial);

	// Seed both source images with distinct colors.
	device.record(queue_handle, None, |recording| {
		for (image, color) in [(red_img, RGBA::new(1.0, 0.0, 0.0, 1.0)), (green_img, RGBA::new(0.0, 1.0, 0.0, 1.0))] {
			let attachments = [AttachmentInformation::color(
				image,
				Layouts::RenderTarget,
				ghi::LoadOp::Clear(ClearValue::Color(color)),
				ghi::StoreOp::Store,
			)];
			let pass = recording.render_pass(Extent::square(1), &attachments).begin();
			pass.end_render_pass();
		}
	});

	let frames = Frames::new(device, queue_handle);
	for frame_index in 0..6u64 {
		let (chosen, expected) = if frame_index % 2 == 0 { (red_img, RED) } else { (green_img, GREEN) };
		let copy_handle = record_frame!(
			device,
			frames,
			frame_index,
			frame |frame| frame.write(&[ghi::DescriptorWrite::combined_image_sampler_array(
				set,
				slot,
				chosen,
				sampler,
				Layouts::Read,
				0,
			)]),
			|recording| {
				let attachments = [AttachmentInformation::color(
					target,
					Layouts::RenderTarget,
					ghi::LoadOp::Clear(ClearValue::Color(RGBA::black())),
					ghi::StoreOp::Store,
				)];
				let mut pass = recording.render_pass(Extent::square(2), &attachments);
				let pass_set = pass.use_set(set);
				let pass = pass.begin();
				pass.bind_raster_pipeline(pipeline)
					.bind_descriptor_sets(&[pass_set])
					.draw(3, 1, 0, 0);
				pass.end_render_pass();
				transfer(recording, target)
			}
		);
		device.wait();
		assert!(!device.has_errors());
		assert_eq!(read_pixels(device, copy_handle)[0], expected, "frame {frame_index}");
	}
}

/// Verifies that binding vertex buffers between switching to a pipeline with a different descriptor layout and calling
/// `bind_descriptor_sets` does not prematurely validate the previous pipeline's descriptor sets.
pub(super) fn bind_vertex_buffer_between_pipeline_switch_and_descriptor_bind(
	device: &mut BackendContext,
	queue_handle: QueueHandle,
) {
	let extent = Extent::square(4);
	let target = device.build_image(
		ghi::resources::image::Builder::new(Formats::RGBA8UNORM, Uses::RenderTarget | Uses::TransferSource)
			.extent(extent),
	);
	let vertex_buffer = device.build_buffer_with::<[f32; 21]>(
		ghi::resources::buffer::Builder::new(Uses::Vertex).host_access(HostAccess::Write),
		|b| *b = TRIANGLE,
	);

	let layout_a = ghi::DescriptorSetLayout::new(
		"Layout A",
		[ghi::ShaderResourceDescriptor::new(
			ghi::ResourceSlot::new(0),
			ghi::ResourceKind::UniformBuffer,
			1,
			ghi::AccessPolicies::READ,
		)],
	);
	let layout_b = ghi::DescriptorSetLayout::new(
		"Layout B",
		[ghi::ShaderResourceDescriptor::new(
			ghi::ResourceSlot::new(0),
			ghi::ResourceKind::StorageBuffer,
			1,
			ghi::AccessPolicies::READ,
		)
		.buffer_stride(16)],
	);

	let (vertex, _) = triangle_shaders(device, false);
	let frag_a = shader(
		device,
		"Frag A",
		ShaderTypes::Fragment,
		ShaderSource::PlatformNative {
			glsl: "#version 450\n#pragma shader_stage(fragment)\nlayout(location=0) in vec4 in_color; layout(set=0, binding=0) uniform ColorA { vec4 c; } color_a; layout(location=0) out vec4 out_color; void main() { out_color = color_a.c; }",
			msl: "#include <metal_stdlib>\nusing namespace metal; struct ColorA { float4 c; }; struct SetA { constant ColorA* a [[id(0)]]; }; fragment float4 fragment_main(constant SetA& s [[buffer(16)]]) { return s.a->c; }",
			msl_entry_point: "fragment_main",
			hlsl: "cbuffer _BeslSets : register(b1, space0) { uint4 _besl_sets[1]; }; struct ColorA { float4 c; }; float4 fragment_main() : SV_TARGET0 { ConstantBuffer<ColorA> cb = ResourceDescriptorHeap[_besl_sets[0].x]; return cb.c; }",
			hlsl_entry_point: "fragment_main",
		},
		[ghi::ShaderDescriptorSet::new(layout_a.clone())],
	);
	let frag_b = shader(
		device,
		"Frag B",
		ShaderTypes::Fragment,
		ShaderSource::PlatformNative {
			glsl: "#version 450\n#pragma shader_stage(fragment)\nlayout(location=0) in vec4 in_color; layout(set=0, binding=0) readonly buffer ColorB { vec4 c[]; } color_b; layout(location=0) out vec4 out_color; void main() { out_color = color_b.c[0]; }",
			msl: "#include <metal_stdlib>\nusing namespace metal; struct SetB { const device float4* b [[id(0)]]; }; fragment float4 fragment_main(constant SetB& s [[buffer(16)]]) { return s.b[0]; }",
			msl_entry_point: "fragment_main",
			hlsl: "cbuffer _BeslSets : register(b1, space0) { uint4 _besl_sets[1]; }; float4 fragment_main() : SV_TARGET0 { StructuredBuffer<float4> sb = ResourceDescriptorHeap[_besl_sets[0].x]; return sb[0]; }",
			hlsl_entry_point: "fragment_main",
		},
		[ghi::ShaderDescriptorSet::new(layout_b.clone())],
	);
	let make_pipeline = |device: &mut BackendContext, frag| {
		ghi::ContextCreate::create_raster_pipeline(
			device,
			pipelines::raster::Builder::new(
				&[],
				&VERTEX_LAYOUT,
				&[
					ShaderParameter::new(&vertex, ShaderTypes::Vertex),
					ShaderParameter::new(&frag, ShaderTypes::Fragment),
				],
				&[AttachmentDescriptor::new(Formats::RGBA8UNORM)],
			),
		)
	};
	let pipeline_a = make_pipeline(device, frag_a);
	let pipeline_b = make_pipeline(device, frag_b);

	let buf_a = device.build_buffer_with::<[f32; 4]>(
		ghi::resources::buffer::Builder::new(Uses::Uniform).host_access(HostAccess::Write),
		|b| *b = [1.0, 0.0, 0.0, 1.0],
	);
	let buf_b = device.build_buffer_with::<[f32; 4]>(
		ghi::resources::buffer::Builder::new(Uses::Storage).host_access(HostAccess::Write),
		|b| *b = [0.0, 0.0, 1.0, 1.0],
	);
	let set_a = device.create_descriptor_set(None, &layout_a);
	let set_b = device.create_descriptor_set(None, &layout_b);
	device.write(&[
		ghi::DescriptorWrite::buffer(set_a, ghi::ResourceSlot::new(0), buf_a.into()),
		ghi::DescriptorWrite::buffer(set_b, ghi::ResourceSlot::new(0), buf_b.into()),
	]);

	let copy_handle = device.record(queue_handle, None, |recording| {
		let attachments = [AttachmentInformation::color(
			target,
			Layouts::RenderTarget,
			ghi::LoadOp::Clear(ClearValue::Color(RGBA::black())),
			ghi::StoreOp::Store,
		)];
		let mut pass = recording.render_pass(extent, &attachments);
		let pass_vb = pass.use_vertex_buffer(BufferDescriptor::new(vertex_buffer));
		let pass_a = pass.use_set(set_a);
		let pass_b = pass.use_set(set_b);
		let render_pass = pass.begin();

		// Draw 1 with pipeline A + set A.
		let bound_a = render_pass.bind_raster_pipeline(pipeline_a);
		bound_a.bind_vertex_buffers(&[pass_vb]);
		bound_a.bind_descriptor_sets(&[pass_a]);
		bound_a.draw(3, 1, 0, 0);

		// Switch to pipeline B, bind vertex buffers BEFORE binding set B, then draw.
		let bound_b = render_pass.bind_raster_pipeline(pipeline_b);
		bound_b.bind_vertex_buffers(&[pass_vb]);
		bound_b.bind_descriptor_sets(&[pass_b]);
		bound_b.draw(3, 1, 0, 0);

		render_pass.end_render_pass();
		transfer(recording, target)
	});
	assert!(!device.has_errors());
	let pixels = read_pixels(device, copy_handle);
	assert_eq!(pixels[2 * extent.width() as usize + 2], BLUE);
}

/// Verifies that resizing a bound storage buffer to zero length and back to non-zero writes a valid null descriptor
/// while empty and then reads fresh values after regrowth without validation errors.
pub(super) fn zero_length_resized_buffer_in_descriptor_set_recovers_on_grow(
	device: &mut BackendContext,
	queue_handle: QueueHandle,
) {
	let layout = ghi::DescriptorSetLayout::new(
		"Resizable Storage",
		[
			ghi::ShaderResourceDescriptor::new(
				ghi::ResourceSlot::new(0),
				ghi::ResourceKind::StorageBuffer,
				1,
				ghi::AccessPolicies::READ,
			)
			.buffer_stride(4),
			ghi::ShaderResourceDescriptor::new(
				ghi::ResourceSlot::new(1),
				ghi::ResourceKind::StorageBuffer,
				1,
				ghi::AccessPolicies::WRITE,
			)
			.buffer_stride(4),
		],
	);
	let pipeline = compute_pipeline(
		device,
		"Read Optional Storage",
		(
			"#version 450\n#pragma shader_stage(compute)\nlayout(local_size_x = 1) in;\n\
			layout(set = 0, binding = 0) readonly buffer Src { uint v[]; } src;\n\
			layout(set = 0, binding = 1) writeonly buffer Dst { uint v[]; } dst;\n\
			layout(push_constant) uniform P { uint has_data; } pc;\n\
			void main() { dst.v[0] = pc.has_data != 0u ? src.v[0] : 99u; }",
			"#include <metal_stdlib>\nusing namespace metal;\n\
			struct Set { const device uint* src [[id(0)]]; device uint* dst [[id(1)]]; };\n\
			kernel void compute_main(constant Set& s [[buffer(16)]], constant uint& has_data [[buffer(15)]]) { s.dst[0] = has_data != 0u ? s.src[0] : 99u; }",
			"cbuffer _BeslSets : register(b1, space0) { uint4 _besl_sets[1]; };\n\
			struct P { uint has_data; }; ConstantBuffer<P> pc : register(b0, space0);\n\
			[numthreads(1, 1, 1)] void compute_main() {\n\
				StructuredBuffer<uint> src = ResourceDescriptorHeap[_besl_sets[0].x];\n\
				RWStructuredBuffer<uint> dst = ResourceDescriptorHeap[_besl_sets[0].x + 1u];\n\
				dst[0] = pc.has_data != 0u ? src[0] : 99u;\n\
			}",
		),
		&layout,
		4,
	);

	let src = device.build_buffer::<[u32]>(
		ghi::resources::buffer::Builder::new(Uses::Storage)
			.host_access(HostAccess::Write)
			.length(1),
	);
	let dst = device.build_buffer::<[u32; 1]>(
		ghi::resources::buffer::Builder::new(Uses::Storage).host_access(HostAccess::Read),
	);
	let set = device.create_descriptor_set(None, &layout);
	device.write(&[
		ghi::DescriptorWrite::buffer(set, ghi::ResourceSlot::new(0), src.into()),
		ghi::DescriptorWrite::buffer(set, ghi::ResourceSlot::new(1), dst.into()),
	]);

	// First shrink to 0 (must write null descriptor without dangling GPU VA), then regrow and verify readback.
	device.resize_buffer(src, 0);
	device.record(queue_handle, None, |recording| {
		let bound = recording.bind_compute_pipeline(pipeline);
		bound.bind_descriptor_sets(&[set]);
		bound.write_push_constant(0, 0u32);
		bound.dispatch(DispatchExtent::new(Extent::square(1), Extent::square(1)));
	});
	assert!(!device.has_errors());
	assert_eq!(buffer_contents(device, dst)[0], 99);

	device.resize_buffer(src, 1);
	buffer_contents(device, src)[0] = 777;
	device.record(queue_handle, None, |recording| {
		let bound = recording.bind_compute_pipeline(pipeline);
		bound.bind_descriptor_sets(&[set]);
		bound.write_push_constant(0, 1u32);
		bound.dispatch(DispatchExtent::new(Extent::square(1), Extent::square(1)));
	});
	assert!(!device.has_errors());
	assert_eq!(buffer_contents(device, dst)[0], 777);
}
