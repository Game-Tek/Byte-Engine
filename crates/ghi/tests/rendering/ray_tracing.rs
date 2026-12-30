//! Ray tracing scenarios: BLAS/TLAS lifecycle, compaction, destruction, and ray tracing pipelines with hit groups.

use super::common::{Frames, buffer_contents};
use super::*;

const HLSL_ENTRY_POINT: &str = "besl_main";

pub(super) fn native_shader(
	device: &mut impl ghi::context::Context,
	name: &str,
	stage: ShaderTypes,
	(glsl, msl, msl_entry_point, hlsl): (&str, &str, &str, &str),
	sets: impl IntoIterator<Item = ghi::ShaderDescriptorSet>,
) -> ShaderHandle {
	let source = ShaderSource::PlatformNative {
		glsl,
		msl,
		msl_entry_point,
		hlsl,
		hlsl_entry_point: HLSL_ENTRY_POINT,
	};
	super::common::shader(device, name, stage, source, sets)
}

fn tagged_hit(device: &mut BackendContext, tags: &[u32]) -> ShaderHandle {
	#[cfg(target_os = "windows")]
	{
		let mut compile = |defines: &str| {
			device
				.compile_hlsl(Some("Tagged Hit"), &format!("{defines}{TAGGED_HIT_HLSL}"), HLSL_ENTRY_POINT, ShaderTypes::ClosestHit)
				.unwrap()
		};
		let base = compile("");
		let owned: Vec<_> = tags
			.iter()
			.map(|&tag| ([pipelines::SpecializationMapEntry::new(0, tag)], compile(&format!("#define SPEC_CONSTANT_0 {tag}u\n"))))
			.collect();
		let variants: Vec<_> = owned.iter().map(|(map, code)| (map.as_slice(), code.as_slice())).collect();
		device
			.create_shader(
				Some("Tagged Hit"),
				ghi::resources::shader::Sources::DXIL { code: &base, variants: &variants },
				ShaderTypes::ClosestHit,
				[],
			)
			.unwrap()
	}
	#[cfg(not(target_os = "windows"))]
	{
		let _ = tags;
		native_shader(device, "Tagged Hit", ShaderTypes::ClosestHit, (TAGGED_HIT_GLSL, TAGGED_HIT, "closest_hit", TAGGED_HIT_HLSL), [])
	}
}

type ProbeWords = [u32; 8];

const PROBE_GLSL: &str = r#"#version 460
#pragma shader_stage(compute)
#extension GL_EXT_ray_query : require
#extension GL_EXT_descriptor_heap : require
#extension GL_EXT_nonuniform_qualifier : require
layout(local_size_x = 1) in;
layout(constant_id = 1984) const uint SET0 = 0u;
layout(push_constant) uniform Sets { uvec2 sets[15]; } push_constants;
layout(set = 0, binding = 0) uniform accelerationStructureEXT scene;
layout(descriptor_heap, descriptor_stride = 64, std430) readonly buffer Origins { vec4 origins[]; } origin_buffers[];
layout(descriptor_heap, descriptor_stride = 64, std430) writeonly buffer Hits { uint hits[]; } hit_buffers[];
#define origins origin_buffers[push_constants.sets[SET0].x + 1].origins
#define hits hit_buffers[push_constants.sets[SET0].x + 2].hits
void main() {
	uint index = gl_GlobalInvocationID.x;
	rayQueryEXT query;
	rayQueryInitializeEXT(query, scene, gl_RayFlagsOpaqueEXT, 0xFF, origins[index].xyz, 0.0, vec3(0.0, 0.0, 1.0), 100.0);
	while (rayQueryProceedEXT(query)) {}
	bool hit = rayQueryGetIntersectionTypeEXT(query, true) != gl_RayQueryCommittedIntersectionNoneEXT;
	uint base = index * 8u;
	hits[base + 0u] = hit ? 1u : 0u;
	hits[base + 1u] = floatBitsToUint(-1.0);
	hits[base + 7u] = 0u;
	if (hit) {
		uint geometry = uint(rayQueryGetIntersectionGeometryIndexEXT(query, true));
		hits[base + 1u] = floatBitsToUint(rayQueryGetIntersectionTEXT(query, true));
		hits[base + 2u] = uint(rayQueryGetIntersectionInstanceCustomIndexEXT(query, true));
		hits[base + 3u] = uint(rayQueryGetIntersectionInstanceIdEXT(query, true));
		hits[base + 4u] = geometry;
		hits[base + 5u] = uint(rayQueryGetIntersectionPrimitiveIndexEXT(query, true));
		hits[base + 6u] = rayQueryGetIntersectionInstanceShaderBindingTableRecordOffsetEXT(query, true) + geometry;
	}
}"#;

const PROBE_HLSL: &str = r#"cbuffer _BeslSets : register(b1, space0) { uint4 _besl_sets[1]; };
[numthreads(1, 1, 1)]
void besl_main(uint3 id : SV_DispatchThreadID) {
	RaytracingAccelerationStructure scene = ResourceDescriptorHeap[_besl_sets[0].x];
	StructuredBuffer<uint> origins = ResourceDescriptorHeap[_besl_sets[0].x + 1];
	RWStructuredBuffer<uint> hits = ResourceDescriptorHeap[_besl_sets[0].x + 2];
	uint index = id.x;
	RayDesc ray;
	ray.Origin = asfloat(uint3(origins[index * 4], origins[index * 4 + 1], origins[index * 4 + 2]));
	ray.Direction = float3(0.0, 0.0, 1.0); ray.TMin = 0.0; ray.TMax = 100.0;
	RayQuery<RAY_FLAG_FORCE_OPAQUE> query;
	query.TraceRayInline(scene, RAY_FLAG_NONE, 0xFF, ray);
	while (query.Proceed()) {}
	bool hit = query.CommittedStatus() == COMMITTED_TRIANGLE_HIT;
	uint base = index * 8;
	hits[base + 0] = hit ? 1u : 0u; hits[base + 1] = asuint(-1.0); hits[base + 7] = 0u;
	if (hit) {
		uint geometry = query.CommittedGeometryIndex();
		hits[base + 1] = asuint(query.CommittedRayT());
		hits[base + 2] = query.CommittedInstanceID();
		hits[base + 3] = query.CommittedInstanceIndex();
		hits[base + 4] = geometry;
		hits[base + 5] = query.CommittedPrimitiveIndex();
		hits[base + 6] = query.CommittedInstanceContributionToHitGroupIndex() + geometry;
	}
}"#;

const PROBE_SHADER: &str = r#"#include <metal_stdlib>
#include <metal_raytracing>
using namespace metal;
using namespace raytracing;
struct Resources { instance_acceleration_structure scene [[id(0)]]; device const float4* origins [[id(1)]]; device uint* hits [[id(2)]]; };
kernel void probe_main(uint index [[thread_position_in_grid]], constant Resources& resources [[buffer(16)]]) {
	intersector<instancing, triangle_data, intersection_function_buffer> trace;
	const auto result = trace.intersect(ray(resources.origins[index].xyz, float3(0.0, 0.0, 1.0), 0.0, 100.0), resources.scene, intersection_function_buffer_arguments());
	const bool hit = result.type != intersection_type::none;
	device uint* words = resources.hits + index * 8;
	words[0] = hit ? 1u : 0u;
	words[1] = as_type<uint>(hit ? result.distance : -1.0f);
	words[2] = result.user_instance_id; words[3] = result.instance_id;
	words[4] = result.geometry_id; words[5] = result.primitive_id;
	words[6] = hit ? result.function_id : 0u; words[7] = 0u;
}"#;

#[derive(Clone, Copy, Debug, PartialEq)]
struct Hit {
	distance: f32,
	custom_index: u32,
	instance: u32,
	geometry: u32,
	primitive: u32,
	record: u32,
}

impl Hit {
	fn decode(words: ProbeWords) -> Option<Self> {
		(words[0] == 1).then(|| Self {
			distance: f32::from_bits(words[1]),
			custom_index: words[2],
			instance: words[3],
			geometry: words[4],
			primitive: words[5],
			record: words[6],
		})
	}
}

fn slot(index: u32, kind: ghi::ResourceKind, access: ghi::AccessPolicies) -> ghi::ShaderResourceDescriptor {
	ghi::ShaderResourceDescriptor::single(ghi::ResourceSlot::new(index), kind, access)
}

fn storage_buffer<T: Pod>(device: &mut impl ghi::context::Context, len: usize, access: HostAccess) -> BufferHandle<[T]> {
	device.build_buffer::<[T]>(ghi::resources::buffer::Builder::new(Uses::Storage).length(len).host_access(access))
}

fn ray_batch_layout(name: &str) -> ghi::DescriptorSetLayout {
	ghi::DescriptorSetLayout::new(
		name,
		[
			slot(0, ghi::ResourceKind::AccelerationStructure, ghi::AccessPolicies::READ),
			slot(1, ghi::ResourceKind::StorageBuffer, ghi::AccessPolicies::READ),
			slot(2, ghi::ResourceKind::StorageBuffer, ghi::AccessPolicies::WRITE),
		],
	)
}

fn ray_batch<T: Pod>(
	device: &mut impl ghi::context::Context,
	layout: &ghi::DescriptorSetLayout,
	structure: TopLevelAccelerationStructureHandle,
	origins: &[[f32; 3]],
) -> (DescriptorSetHandle, BufferHandle<[T]>) {
	let origin_buffer = storage_buffer::<[f32; 4]>(device, origins.len(), HostAccess::Write);
	for (padded, origin) in buffer_contents(device, origin_buffer).iter_mut().zip(origins) {
		*padded = [origin[0], origin[1], origin[2], 0.0];
	}
	let results = storage_buffer::<T>(device, origins.len(), HostAccess::Read);
	let set = device.create_descriptor_set(None, layout);
	device.write(&[
		ghi::DescriptorWrite::acceleration_structure(set, ghi::ResourceSlot::new(0), structure),
		ghi::DescriptorWrite::buffer(set, ghi::ResourceSlot::new(1), origin_buffer.into()),
		ghi::DescriptorWrite::buffer(set, ghi::ResourceSlot::new(2), results.into()),
	]);
	(set, results)
}

fn build_acceleration_structures(
	recording: &mut impl CommandBufferRecording,
	bottom_levels: &[BottomLevelAccelerationStructureHandle],
	top_level: Option<(TopLevelAccelerationStructureHandle, &[rt::Instance])>,
) {
	recording.build_bottom_level_acceleration_structures(bottom_levels);
	if let Some((structure, instances)) = top_level {
		recording.build_top_level_acceleration_structure(structure, instances);
	}
}

struct Rays {
	set: DescriptorSetHandle,
	hits: BufferHandle<[ProbeWords]>,
	count: u32,
}

impl Rays {
	fn read(&self, device: &mut impl ghi::context::Context) -> Vec<Option<Hit>> {
		buffer_contents(device, self.hits).iter().map(|w| Hit::decode(*w)).collect()
	}
}

struct Tracer {
	pipeline: PipelineHandle,
	layout: ghi::DescriptorSetLayout,
	frames: Frames,
}

impl Tracer {
	fn new(device: &mut impl ghi::context::Context, queue_handle: QueueHandle) -> Self {
		let layout = ray_batch_layout("Ray Probe");
		let shader = native_shader(
			device,
			"Ray Probe",
			ShaderTypes::Compute,
			(PROBE_GLSL, PROBE_SHADER, "probe_main", PROBE_HLSL),
			[ghi::ShaderDescriptorSet::new(layout.clone())],
		);
		let pipeline = device.create_compute_pipeline(pipelines::compute::Builder::new(
			&[],
			ShaderParameter::new(&shader, ShaderTypes::Compute),
		));
		Self { pipeline, layout, frames: Frames::new(device, queue_handle) }
	}

	fn rays(&self, device: &mut impl ghi::context::Context, structure: TopLevelAccelerationStructureHandle, origins: &[[f32; 3]]) -> Rays {
		let (set, hits) = ray_batch(device, &self.layout, structure, origins);
		Rays { set, hits, count: origins.len() as u32 }
	}

	fn frame(
		&self,
		device: &mut impl ghi::context::Context,
		index: u64,
		bottom_levels: &[BottomLevelAccelerationStructureHandle],
		top_level: Option<(TopLevelAccelerationStructureHandle, &[rt::Instance])>,
		batches: &[&Rays],
	) {
		record_frame!(device, self.frames, index, |recording| {
			build_acceleration_structures(recording, bottom_levels, top_level);
			for rays in batches {
				recording
					.bind_compute_pipeline(self.pipeline)
					.bind_descriptor_sets(&[rays.set])
					.dispatch(DispatchExtent::new(Extent::line(rays.count), Extent::line(1)));
			}
		});
	}
}

fn geometry_buffer<T: Pod>(device: &mut impl ghi::context::Context, values: &[T]) -> BufferHandle<[T]> {
	let buffer = device.build_buffer::<[T]>(
		ghi::resources::buffer::Builder::new(Uses::AccelerationStructureBuild)
			.length(values.len())
			.host_access(HostAccess::Write),
	);
	buffer_contents(device, buffer).copy_from_slice(values);
	buffer
}

fn triangle_at(x: f32) -> [[f32; 3]; 3] {
	[[x - 1.0, -1.0, 5.0], [x + 1.0, -1.0, 5.0], [x, 1.0, 5.0]]
}

fn triangles(device: &mut impl ghi::context::Context, centers: &[f32]) -> rt::TriangleGeometry {
	let positions: Vec<_> = centers.iter().flat_map(|&x| triangle_at(x)).collect();
	let indices: Vec<_> = (0..positions.len() as u16).collect();
	rt::TriangleGeometry {
		positions: BufferStridedRange::new(geometry_buffer(device, &positions).into(), 0, 12, positions.len() * 12),
		indices: geometry_buffer(device, &indices).into(),
		index_format: DataTypes::U16,
		triangle_count: centers.len() as u32,
	}
}

fn single_triangle_scene(
	device: &mut impl ghi::context::Context,
	max_instances: u32,
) -> (BottomLevelAccelerationStructureHandle, TopLevelAccelerationStructureHandle) {
	let geometry = triangles(device, &[0.0]);
	let blas = device.create_bottom_level_acceleration_structure(None, &[geometry]);
	let tlas = device.create_top_level_acceleration_structure(None, max_instances);
	(blas, tlas)
}

fn instance(
	bottom_level: BottomLevelAccelerationStructureHandle,
	offset: [f32; 3],
	custom_index: u32,
	hit_group_offset: u32,
) -> rt::Instance {
	rt::Instance {
		transform: [[1.0, 0.0, 0.0, offset[0]], [0.0, 1.0, 0.0, offset[1]], [0.0, 0.0, 1.0, offset[2]]],
		custom_index,
		mask: 0xFF,
		hit_group_offset,
		bottom_level,
	}
}

fn assert_distance(hit: Option<Hit>, distance: f32) {
	let hit = hit.unwrap_or_else(|| panic!("missed where hit expected at {distance}"));
	assert!((hit.distance - distance).abs() < 1e-4, "hit at {}, expected {distance}", hit.distance);
}

fn assert_stale(result: std::thread::Result<()>) {
	let payload = result.expect_err("stale acceleration structure handle was accepted");
	let message = payload
		.downcast_ref::<String>()
		.map(String::as_str)
		.or_else(|| payload.downcast_ref::<&str>().copied())
		.unwrap_or_default();
	assert!(message.contains("is stale"), "unexpected panic: {message}");
}

pub(super) fn traced_structures_stay_resident_without_rebuilds(
	device: &mut impl ghi::context::Context,
	queue_handle: QueueHandle,
) {
	let tracer = Tracer::new(device, queue_handle);
	let (bottom_level, top_level) = single_triangle_scene(device, 1);
	let instances = [instance(bottom_level, [0.0; 3], 0, 0)];
	let rays = tracer.rays(device, top_level, &[[0.0; 3]]);

	for index in 0..4 {
		let bottom_levels: &[_] = if index == 0 {
			&[bottom_level]
		} else {
			std::thread::sleep(std::time::Duration::from_millis(300));
			&[]
		};
		tracer.frame(device, index, bottom_levels, Some((top_level, &instances)), &[&rays]);
		device.wait();
		assert_distance(rays.read(device)[0], 5.0);
	}
	assert!(!device.has_errors());
}

pub(super) fn counters_time_bottom_level_builds(device: &mut impl ghi::context::Context, queue_handle: QueueHandle) {
	let triangle_count = 1u32 << 17;
	let positions: Vec<[f32; 3]> = (0..triangle_count)
		.flat_map(|i| {
			let (x, y) = ((i % 512) as f32 * 2.0, (i / 512) as f32 * 2.0);
			[[x, y, 5.0], [x + 1.0, y, 5.0], [x, y + 1.0, 5.0]]
		})
		.collect();
	let indices: Vec<u32> = (0..positions.len() as u32).collect();
	let geometry = rt::TriangleGeometry {
		positions: BufferStridedRange::new(geometry_buffer(device, &positions).into(), 0, 12, positions.len() * 12),
		indices: geometry_buffer(device, &indices).into(),
		index_format: DataTypes::U32,
		triangle_count,
	};
	let image = device.build_image(
		ghi::resources::image::Builder::new(Formats::RGBA8UNORM, Uses::Clear).extent(Extent::square(16)),
	);
	let builds = device.create_counter(Some("Builds"), ghi::CounterKind::Timing);
	let after = device.create_counter(Some("After"), ghi::CounterKind::Timing);
	let frames = Frames::new(device, queue_handle);

	for frame_index in 0..MAX_FRAMES_IN_FLIGHT as u64 + 1 {
		let bottom_level = device.create_bottom_level_acceleration_structure(None, &[geometry]);
		record_frame!(device, frames, frame_index, |recording| {
			recording.clear_images(&[(image.into(), ClearValue::Color(RGBA::black()))]);
			recording.counter(builds, |r| r.build_bottom_level_acceleration_structures(&[bottom_level]));
			recording.counter(after, |r| r.clear_images(&[(image.into(), ClearValue::Color(RGBA::black()))]));
		});
		assert!(!device.has_errors());
	}
	let builds = device.counter_duration(builds).unwrap();
	let after = device.counter_duration(after).unwrap();
	assert!(builds > after, "builds {builds:?} <= after {after:?}");
	device.wait();
}

pub(super) fn top_level_structures_have_a_copy_per_frame(device: &mut impl ghi::context::Context, queue_handle: QueueHandle) {
	device.set_frames_in_flight(2);
	let tracer = Tracer::new(device, queue_handle);
	let (bottom_level, top_level) = single_triangle_scene(device, 1);
	let first = [instance(bottom_level, [0.0; 3], 100, 0)];
	let second = [instance(bottom_level, [10.0, 0.0, 0.0], 200, 0)];
	let rays: Vec<_> = (0..4)
		.map(|_| tracer.rays(device, top_level, &[[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]]))
		.collect();

	tracer.frame(device, 0, &[bottom_level], Some((top_level, &first)), &[&rays[0]]);
	tracer.frame(device, 1, &[], Some((top_level, &second)), &[&rays[1]]);
	tracer.frame(device, 2, &[], None, &[&rays[2]]);
	tracer.frame(device, 3, &[], None, &[&rays[3]]);
	device.wait();

	let custom_indices: Vec<Vec<_>> = rays
		.iter()
		.map(|r| r.read(device).into_iter().map(|h| h.map(|h| h.custom_index)).collect())
		.collect();
	assert_eq!(custom_indices, [[Some(100), None], [None, Some(200)], [Some(100), None], [None, Some(200)]]);
	assert!(!device.has_errors());
}

pub(super) fn instances_report_custom_indices_beyond_16_bits(
	device: &mut impl ghi::context::Context,
	queue_handle: QueueHandle,
) {
	let tracer = Tracer::new(device, queue_handle);
	let (bottom_level, top_level) = single_triangle_scene(device, 2);
	let largest = rt::INSTANCE_INDEX_LIMIT - 1;
	let instances = [
		instance(bottom_level, [0.0; 3], 70_000, 65_536),
		instance(bottom_level, [10.0, 0.0, 2.0], largest, largest),
	];
	let rays = tracer.rays(device, top_level, &[[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]]);

	tracer.frame(device, 0, &[bottom_level], Some((top_level, &instances)), &[&rays]);
	device.wait();

	let hits = rays.read(device);
	assert_eq!(
		hits.iter().map(|h| h.map(|h| (h.instance, h.custom_index, h.record))).collect::<Vec<_>>(),
		[Some((0, 70_000, 65_536)), Some((1, largest, largest))]
	);
	assert_distance(hits[0], 5.0);
	assert_distance(hits[1], 7.0);
	assert!(!device.has_errors());
}

pub(super) fn bottom_level_structures_hold_several_geometries(
	device: &mut impl ghi::context::Context,
	queue_handle: QueueHandle,
) {
	let tracer = Tracer::new(device, queue_handle);
	let first = triangles(device, &[0.0]);
	let positions: Vec<[f32; 4]> = std::iter::once([0.0; 4])
		.chain([10.0, 20.0].into_iter().flat_map(triangle_at).map(|[x, y, z]| [x, y, z, 0.0]))
		.collect();
	let second = rt::TriangleGeometry {
		positions: BufferStridedRange::new(geometry_buffer(device, &positions).into(), 16, 16, 6 * 16),
		indices: BufferDescriptor::from(geometry_buffer(device, &[5u32, 0, 1, 2, 3, 4, 5])).offset(4),
		index_format: DataTypes::U32,
		triangle_count: 2,
	};
	let third = triangles(device, &[30.0]);
	let bottom_level = device.create_bottom_level_acceleration_structure(None, &[first, second, third]);
	let top_level = device.create_top_level_acceleration_structure(None, 1);
	let instances = [instance(bottom_level, [0.0; 3], 3, 7)];
	let rays = tracer.rays(device, top_level, &[0.0, 10.0, 20.0, 30.0, 40.0].map(|x| [x, 0.0, 0.0]));

	tracer.frame(device, 0, &[bottom_level], Some((top_level, &instances)), &[&rays]);
	device.wait();

	let hits = rays.read(device);
	assert_eq!(
		hits.iter().map(|h| h.map(|h| (h.geometry, h.primitive, h.record))).collect::<Vec<_>>(),
		[Some((0, 0, 7)), Some((1, 0, 8)), Some((1, 1, 8)), Some((2, 0, 9)), None]
	);
	for &hit in &hits[..4] {
		assert_distance(hit, 5.0);
	}
	assert!(!device.has_errors());
}

pub(super) fn compacted_structures_trace_like_the_original(device: &mut impl ghi::context::Context, queue_handle: QueueHandle) {
	const QUADS: u32 = 32;
	let tracer = Tracer::new(device, queue_handle);
	let positions: Vec<_> = (0..=QUADS)
		.flat_map(|y| (0..=QUADS).map(move |x| [x as f32 - 16.0, y as f32 - 16.0, 5.0]))
		.collect();
	let indices: Vec<_> = (0..QUADS)
		.flat_map(|y| (0..QUADS).map(move |x| y * (QUADS + 1) + x))
		.flat_map(|c| {
			let above = c + QUADS + 1;
			[c, c + 1, above + 1, c, above + 1, above]
		})
		.collect();
	let geometry = rt::TriangleGeometry {
		positions: BufferStridedRange::new(geometry_buffer(device, &positions).into(), 0, 12, positions.len() * 12),
		indices: geometry_buffer(device, &indices).into(),
		index_format: DataTypes::U32,
		triangle_count: indices.len() as u32 / 3,
	};
	let bottom_level = device.create_bottom_level_acceleration_structure(Some("Grid"), &[geometry]);
	let built_size = device.bottom_level_acceleration_structure_size(bottom_level);
	let top_level = device.create_top_level_acceleration_structure(None, 1);
	let instances = [instance(bottom_level, [0.0; 3], 0, 0)];
	let origins: Vec<_> = (0..64)
		.map(|ray| [(ray % 8) as f32 * 4.0 - 15.25, (ray / 8) as f32 * 4.0 - 15.75, 0.0])
		.collect();
	let rays = tracer.rays(device, top_level, &origins);

	tracer.frame(device, 0, &[bottom_level], Some((top_level, &instances)), &[&rays]);
	device.wait();
	let original = rays.read(device);
	assert!(original.iter().all(Option::is_some), "missed grid: {original:?}");

	let mut index = 1;
	loop {
		let compacted = device.bottom_level_acceleration_structure_size(bottom_level) < built_size;
		tracer.frame(device, index, &[], Some((top_level, &instances)), &[&rays]);
		device.wait();
		assert_eq!(rays.read(device), original, "frame {index} differs");
		if compacted {
			break;
		}
		assert!(index < 8, "did not compact within {index} frames");
		index += 1;
	}
	assert!(!device.has_errors());
}

pub(super) fn destroyed_structures_stay_valid_for_frames_in_flight(
	device: &mut impl ghi::context::Context,
	queue_handle: QueueHandle,
) {
	device.set_frames_in_flight(2);
	let tracer = Tracer::new(device, queue_handle);
	let (bottom_level, top_level) = single_triangle_scene(device, 1);
	let instances = [instance(bottom_level, [0.0; 3], 0, 0)];
	let traced = tracer.rays(device, top_level, &[[0.0; 3]]);
	let emptied = tracer.rays(device, top_level, &[[0.0; 3]]);

	tracer.frame(device, 0, &[bottom_level], Some((top_level, &instances)), &[&traced]);
	device.destroy_bottom_level_acceleration_structure(bottom_level);
	tracer.frame(device, 1, &[], Some((top_level, &[])), &[&emptied]);
	device.destroy_top_level_acceleration_structure(top_level);
	device.wait();

	assert_distance(traced.read(device)[0], 5.0);
	assert_eq!(emptied.read(device), [None]);
	assert!(!device.has_errors());
}

pub(super) fn stale_structure_handles_are_rejected(device: &mut impl ghi::context::Context, _: QueueHandle) {
	use std::panic::{AssertUnwindSafe, catch_unwind};

	let geometry = triangles(device, &[0.0]);
	let destroyed = device.create_bottom_level_acceleration_structure(None, &[geometry]);
	device.destroy_bottom_level_acceleration_structure(destroyed);
	let replacement = device.create_bottom_level_acceleration_structure(None, &[geometry]);
	assert_ne!(replacement, destroyed);
	assert!(device.bottom_level_acceleration_structure_size(replacement) > 0);

	assert_stale(catch_unwind(AssertUnwindSafe(|| { device.bottom_level_acceleration_structure_size(destroyed); })));
	assert_stale(catch_unwind(AssertUnwindSafe(|| { device.destroy_bottom_level_acceleration_structure(destroyed); })));

	let top_level = device.create_top_level_acceleration_structure(None, 1);
	device.destroy_top_level_acceleration_structure(top_level);
	assert_stale(catch_unwind(AssertUnwindSafe(|| { device.destroy_top_level_acceleration_structure(top_level); })));
}

macro_rules! pipeline_prelude {
	() => {
		r#"#include <metal_stdlib>
#include <metal_raytracing>
using namespace metal;
using namespace raytracing;
struct Payload { uint group; uint value; };
struct HitAttributes { uint record; uint custom_index; uint geometry; uint primitive; };
struct SetAddresses { constant void* sets[2]; };
using ClosestHit = void(thread Payload&, thread const HitAttributes&, thread const SetAddresses&);
struct Rays { instance_acceleration_structure scene [[id(0)]]; device const float4* origins [[id(1)]]; device Payload* payloads [[id(2)]]; };
struct Materials { device const uint* values [[id(0)]]; };
"#
	};
}

macro_rules! glsl_pipeline_prelude {
	($stage:literal) => {
		concat!(
			"#version 460\n#pragma shader_stage(", $stage, ")\n",
			r#"#extension GL_EXT_ray_tracing : require
#extension GL_EXT_ray_query : require
#extension GL_EXT_descriptor_heap : require
#extension GL_EXT_nonuniform_qualifier : require
layout(push_constant) uniform Sets { uvec2 sets[15]; } push_constants;
struct Payload { uint group; uint value; };
struct HitAttributes { uint record; uint custom_index; uint geometry; uint primitive; };
struct Call { Payload payload; HitAttributes hit; };
"#
		)
	};
}

macro_rules! hlsl_pipeline_prelude {
	() => {
		r#"cbuffer _BeslSets : register(b1, space0) { uint4 _besl_sets[1]; };
struct Payload { uint group; uint value; };
struct HitAttributes { uint record; uint custom_index; uint geometry; uint primitive; };
struct Call { Payload payload; HitAttributes hit; };
"#
	};
}

const RAY_GENERATION_GLSL: &str = concat!(
	glsl_pipeline_prelude!("raygen"),
	r#"layout(constant_id = 1984) const uint SET0 = 0u;
layout(set = 0, binding = 0) uniform accelerationStructureEXT scene;
layout(descriptor_heap, descriptor_stride = 64, std430) readonly buffer Origins { vec4 origins[]; } origin_buffers[];
layout(descriptor_heap, descriptor_stride = 64, std430) writeonly buffer Payloads { Payload payloads[]; } payload_buffers[];
#define origins origin_buffers[push_constants.sets[SET0].x + 1].origins
#define payloads payload_buffers[push_constants.sets[SET0].x + 2].payloads
layout(location = 0) callableDataEXT Call call;
void main() {
	uint index = gl_LaunchIDEXT.x;
	rayQueryEXT query;
	rayQueryInitializeEXT(query, scene, gl_RayFlagsOpaqueEXT, 0xFF, origins[index].xyz, 0.0, vec3(0.0, 0.0, 1.0), 100.0);
	while (rayQueryProceedEXT(query)) {}
	Payload payload = Payload(0xffffffffu, 0u);
	if (rayQueryGetIntersectionTypeEXT(query, true) != gl_RayQueryCommittedIntersectionNoneEXT) {
		uint geometry = uint(rayQueryGetIntersectionGeometryIndexEXT(query, true));
		uint record = rayQueryGetIntersectionInstanceShaderBindingTableRecordOffsetEXT(query, true) + geometry;
		call.payload = payload;
		call.hit = HitAttributes(record, uint(rayQueryGetIntersectionInstanceCustomIndexEXT(query, true)), geometry, uint(rayQueryGetIntersectionPrimitiveIndexEXT(query, true)));
		executeCallableEXT(record, 0);
		payload = call.payload;
	}
	payloads[index].group = payload.group;
	payloads[index].value = payload.value;
}"#
);

const TAGGED_HIT_GLSL: &str = concat!(
	glsl_pipeline_prelude!("callable"),
	r#"layout(constant_id = 0) const uint tag = 0u;
layout(location = 0) callableDataInEXT Call call;
void main() { call.payload.group = tag; call.payload.value = call.hit.record; }"#
);

const OTHER_HIT_GLSL: &str = concat!(
	glsl_pipeline_prelude!("callable"),
	r#"layout(location = 0) callableDataInEXT Call call;
void main() { call.payload.group = 30u; call.payload.value = call.hit.record; }"#
);

const MATERIAL_HIT_GLSL: &str = concat!(
	glsl_pipeline_prelude!("callable"),
	r#"layout(constant_id = 1985) const uint SET1 = 1u;
layout(descriptor_heap, descriptor_stride = 64, std430) readonly buffer Materials { uint values[]; } materials[];
#define values materials[push_constants.sets[SET1].x].values
layout(location = 0) callableDataInEXT Call call;
void main() { call.payload.group = 40u; call.payload.value = values[call.hit.record]; }"#
);

const LAUNCH_GLSL: &str = r#"#version 460
#pragma shader_stage(raygen)
#extension GL_EXT_ray_tracing : require
#extension GL_EXT_descriptor_heap : require
#extension GL_EXT_nonuniform_qualifier : require
layout(constant_id = 1984) const uint SET0 = 0u;
layout(push_constant) uniform Sets { uvec2 sets[15]; } push_constants;
layout(descriptor_heap, descriptor_stride = 64, std430) buffer Count { uint count; } counts[];
layout(descriptor_heap, descriptor_stride = 64, std430) writeonly buffer Size { uvec4 size; } sizes[];
layout(descriptor_heap, descriptor_stride = 64, std430) writeonly buffer Points { uvec4 points[]; } point_buffers[];
#define count counts[push_constants.sets[SET0].x].count
#define size sizes[push_constants.sets[SET0].x + 1].size
#define points point_buffers[push_constants.sets[SET0].x + 2].points
void main() {
	atomicAdd(count, 1u);
	uvec3 index = gl_LaunchIDEXT; uvec3 launch = gl_LaunchSizeEXT;
	points[index.x + launch.x * (index.y + launch.y * index.z)] = uvec4(index, 1u);
	if (all(equal(index, uvec3(0u)))) { size = uvec4(launch, 0u); }
}"#;

const RAY_GENERATION_HLSL: &str = concat!(
	hlsl_pipeline_prelude!(),
	r#"[shader("raygeneration")]
void besl_main() {
	RaytracingAccelerationStructure scene = ResourceDescriptorHeap[_besl_sets[0].x];
	StructuredBuffer<uint> origins = ResourceDescriptorHeap[_besl_sets[0].x + 1];
	RWStructuredBuffer<uint> payloads = ResourceDescriptorHeap[_besl_sets[0].x + 2];
	uint index = DispatchRaysIndex().x;
	RayDesc ray;
	ray.Origin = asfloat(uint3(origins[index * 4], origins[index * 4 + 1], origins[index * 4 + 2]));
	ray.Direction = float3(0.0, 0.0, 1.0); ray.TMin = 0.0; ray.TMax = 100.0;
	RayQuery<RAY_FLAG_FORCE_OPAQUE> query;
	query.TraceRayInline(scene, RAY_FLAG_NONE, 0xFF, ray);
	while (query.Proceed()) {}
	Payload payload; payload.group = 0xffffffffu; payload.value = 0u;
	if (query.CommittedStatus() == COMMITTED_TRIANGLE_HIT) {
		uint geometry = query.CommittedGeometryIndex();
		Call call; call.payload = payload;
		call.hit.record = query.CommittedInstanceContributionToHitGroupIndex() + geometry;
		call.hit.custom_index = query.CommittedInstanceID();
		call.hit.geometry = geometry; call.hit.primitive = query.CommittedPrimitiveIndex();
		CallShader(call.hit.record, call);
		payload = call.payload;
	}
	payloads[index * 2] = payload.group; payloads[index * 2 + 1] = payload.value;
}"#
);

const TAGGED_HIT_HLSL: &str = concat!(
	hlsl_pipeline_prelude!(),
	r#"#ifndef SPEC_CONSTANT_0
#define SPEC_CONSTANT_0 0u
#endif
static const uint tag = SPEC_CONSTANT_0;
[shader("callable")]
void besl_main(inout Call call) { call.payload.group = tag; call.payload.value = call.hit.record; }"#
);

const OTHER_HIT_HLSL: &str = concat!(
	hlsl_pipeline_prelude!(),
	r#"[shader("callable")]
void besl_main(inout Call call) { call.payload.group = 30u; call.payload.value = call.hit.record; }"#
);

const MATERIAL_HIT_HLSL: &str = concat!(
	hlsl_pipeline_prelude!(),
	r#"[shader("callable")]
void besl_main(inout Call call) {
	StructuredBuffer<uint> values = ResourceDescriptorHeap[_besl_sets[0].z];
	call.payload.group = 40u; call.payload.value = values[call.hit.record];
}"#
);

const LAUNCH_HLSL: &str = r#"cbuffer _BeslSets : register(b1, space0) { uint4 _besl_sets[1]; };
[shader("raygeneration")]
void besl_main() {
	RWStructuredBuffer<uint> count = ResourceDescriptorHeap[_besl_sets[0].x];
	RWStructuredBuffer<uint> size = ResourceDescriptorHeap[_besl_sets[0].x + 1];
	RWStructuredBuffer<uint> points = ResourceDescriptorHeap[_besl_sets[0].x + 2];
	uint previous; InterlockedAdd(count[0], 1u, previous);
	uint3 index = DispatchRaysIndex(); uint3 launch = DispatchRaysDimensions();
	uint position = (index.x + launch.x * (index.y + launch.y * index.z)) * 4;
	points[position] = index.x; points[position + 1] = index.y; points[position + 2] = index.z; points[position + 3] = 1u;
	if (all(index == uint3(0, 0, 0))) { size[0] = launch.x; size[1] = launch.y; size[2] = launch.z; size[3] = 0u; }
}"#;

const RAY_GENERATION: &str = concat!(
	pipeline_prelude!(),
	r#"kernel void ray_generation(
	uint index [[thread_position_in_grid]],
	visible_function_table<ClosestHit> hits [[buffer(14)]],
	constant Rays& rays [[buffer(16)]],
	constant Materials& materials [[buffer(17)]]) {
	intersector<instancing, triangle_data, intersection_function_buffer> trace;
	const auto result = trace.intersect(ray(rays.origins[index].xyz, float3(0.0, 0.0, 1.0), 0.0, 100.0), rays.scene, intersection_function_buffer_arguments());
	Payload payload = { 0xffffffffu, 0u };
	if (result.type != intersection_type::none) {
		const HitAttributes hit = { result.function_id, result.user_instance_id, result.geometry_id, result.primitive_id };
		const SetAddresses sets = { { &rays, &materials } };
		hits[result.function_id](payload, hit, sets);
	}
	rays.payloads[index] = payload;
}"#
);

const TAGGED_HIT: &str = concat!(
	pipeline_prelude!(),
	r#"constant uint tag [[function_constant(0)]];
[[visible]] void closest_hit(thread Payload& payload, thread const HitAttributes& hit, thread const SetAddresses& sets) {
	payload.group = tag; payload.value = hit.record;
}"#
);

const OTHER_HIT: &str = concat!(
	pipeline_prelude!(),
	r#"[[visible]] void closest_hit(thread Payload& payload, thread const HitAttributes& hit, thread const SetAddresses& sets) {
	payload.group = 30u; payload.value = hit.record;
}"#
);

const MATERIAL_HIT: &str = concat!(
	pipeline_prelude!(),
	r#"[[visible]] void closest_hit(thread Payload& payload, thread const HitAttributes& hit, thread const SetAddresses& sets) {
	constant Materials& materials = *static_cast<constant Materials*>(sets.sets[1]);
	payload.group = 40u; payload.value = materials.values[hit.record];
}"#
);

const LAUNCH: &str = concat!(
	pipeline_prelude!(),
	r#"struct Launches { device atomic_uint* count [[id(0)]]; device uint4* size [[id(1)]]; device uint4* points [[id(2)]]; };
kernel void launch(uint3 index [[thread_position_in_grid]], uint3 size [[threads_per_grid]], constant Launches& launches [[buffer(16)]]) {
	atomic_fetch_add_explicit(launches.count, 1u, memory_order_relaxed);
	launches.points[index.x + size.x * (index.y + size.y * index.z)] = uint4(index, 1u);
	if (all(index == 0u)) { *launches.size = uint4(size, 0u); }
}"#
);

type Payload = [u32; 2];
const MISS: u32 = u32::MAX;

struct Shading {
	rays_layout: ghi::DescriptorSetLayout,
	materials_layout: ghi::DescriptorSetLayout,
	ray_generation: ShaderHandle,
	frames: Frames,
}

struct ShadedRays {
	sets: [DescriptorSetHandle; 2],
	payloads: BufferHandle<[Payload]>,
	count: u32,
}

impl ShadedRays {
	fn read(&self, device: &mut impl ghi::context::Context) -> Vec<Payload> {
		buffer_contents(device, self.payloads).to_vec()
	}
}

impl Shading {
	fn new(device: &mut impl ghi::context::Context, queue_handle: QueueHandle) -> Self {
		let rays_layout = ray_batch_layout("Shaded Rays");
		let materials_layout = ghi::DescriptorSetLayout::new(
			"Materials",
			[slot(0, ghi::ResourceKind::StorageBuffer, ghi::AccessPolicies::READ)],
		);
		let ray_generation = native_shader(
			device,
			"Ray Generation",
			ShaderTypes::RayGen,
			(RAY_GENERATION_GLSL, RAY_GENERATION, "ray_generation", RAY_GENERATION_HLSL),
			[
				ghi::ShaderDescriptorSet::new(rays_layout.clone()),
				ghi::ShaderDescriptorSet::with_used(materials_layout.clone(), 0),
			],
		);
		Self { rays_layout, materials_layout, ray_generation, frames: Frames::new(device, queue_handle) }
	}

	fn closest_hit(
		&self,
		device: &mut impl ghi::context::Context,
		name: &str,
		sources: (&str, &str, &str),
		reads_materials: bool,
	) -> ShaderHandle {
		let sets = if reads_materials {
			vec![
				ghi::ShaderDescriptorSet::with_used(self.rays_layout.clone(), 0),
				ghi::ShaderDescriptorSet::new(self.materials_layout.clone()),
			]
		} else {
			Vec::new()
		};
		native_shader(device, name, ShaderTypes::ClosestHit, (sources.0, sources.1, "closest_hit", sources.2), sets)
	}

	fn pipeline(&self, device: &mut impl ghi::context::Context, hit_groups: &[ShaderParameter]) -> PipelineHandle {
		device.create_ray_tracing_pipeline(
			pipelines::ray_tracing::Builder::new(&[], ShaderParameter::new(&self.ray_generation, ShaderTypes::RayGen), hit_groups)
				.name("Hit Groups"),
		)
	}

	fn sbt(&self, device: &mut impl ghi::context::Context, pipeline: PipelineHandle, records: &[u32]) -> ShaderBindingTableHandle {
		let table = device.create_shader_binding_table(None);
		device.write_shader_binding_table(table, pipeline, records);
		table
	}

	fn rays(
		&self,
		device: &mut impl ghi::context::Context,
		structure: TopLevelAccelerationStructureHandle,
		origins: &[[f32; 3]],
		material_values: &[u32],
	) -> ShadedRays {
		let (rays_set, payloads) = ray_batch(device, &self.rays_layout, structure, origins);
		let material_buffer = storage_buffer::<u32>(device, material_values.len(), HostAccess::Write);
		buffer_contents(device, material_buffer).copy_from_slice(material_values);
		let materials_set = device.create_descriptor_set(None, &self.materials_layout);
		device.write(&[ghi::DescriptorWrite::buffer(materials_set, ghi::ResourceSlot::new(0), material_buffer.into())]);
		ShadedRays { sets: [rays_set, materials_set], payloads, count: origins.len() as u32 }
	}

	fn frame(
		&self,
		device: &mut impl ghi::context::Context,
		index: u64,
		bottom_levels: &[BottomLevelAccelerationStructureHandle],
		top_level: (TopLevelAccelerationStructureHandle, &[rt::Instance]),
		shading: (PipelineHandle, ShaderBindingTableHandle),
		batches: &[&ShadedRays],
	) {
		let (pipeline, table) = shading;
		record_frame!(device, self.frames, index, |recording| {
			build_acceleration_structures(recording, bottom_levels, Some(top_level));
			for rays in batches {
				recording
					.bind_ray_tracing_pipeline(pipeline)
					.bind_descriptor_sets(&rays.sets)
					.trace_rays(table, Extent::line(rays.count));
			}
		});
	}
}

fn geometry_per_triangle(device: &mut impl ghi::context::Context, centers: &[f32]) -> BottomLevelAccelerationStructureHandle {
	let geometries: Vec<_> = centers.iter().map(|&x| triangles(device, &[x])).collect();
	device.create_bottom_level_acceleration_structure(None, &geometries)
}

pub(super) fn invoke_runs_the_hit_group_of_the_record_the_intersector_reports(
	device: &mut BackendContext,
	queue_handle: QueueHandle,
) {
	let shading = Shading::new(device, queue_handle);
	let tagged = tagged_hit(device, &[10, 20]);
	let other = shading.closest_hit(device, "Other Hit", (OTHER_HIT_GLSL, OTHER_HIT, OTHER_HIT_HLSL), false);
	let ten = [pipelines::SpecializationMapEntry::new(0, 10u32)];
	let twenty = [pipelines::SpecializationMapEntry::new(0, 20u32)];
	let pipeline = shading.pipeline(
		device,
		&[
			ShaderParameter::new(&tagged, ShaderTypes::ClosestHit).with_specialization_map(&ten),
			ShaderParameter::new(&tagged, ShaderTypes::ClosestHit).with_specialization_map(&twenty),
			ShaderParameter::new(&other, ShaderTypes::ClosestHit),
		],
	);
	let bottom_level = geometry_per_triangle(device, &[0.0, 4.0, 8.0]);
	let top_level = device.create_top_level_acceleration_structure(None, 2);
	let instances = [
		instance(bottom_level, [0.0; 3], 0, 0),
		instance(bottom_level, [0.0, 10.0, 0.0], 1, 3),
	];
	let table = shading.sbt(device, pipeline, &[2, 0, 1, 1, 2, 0]);
	let origins = [
		[0.0, 0.0, 0.0], [4.0, 0.0, 0.0], [8.0, 0.0, 0.0],
		[0.0, 10.0, 0.0], [4.0, 10.0, 0.0], [8.0, 10.0, 0.0],
		[20.0, 0.0, 0.0],
	];
	let rays = shading.rays(device, top_level, &origins, &[0]);

	shading.frame(device, 0, &[bottom_level], (top_level, &instances), (pipeline, table), &[&rays]);
	device.wait();
	assert_eq!(rays.read(device), [[30, 0], [10, 1], [20, 2], [20, 3], [30, 4], [10, 5], [MISS, 0]]);
	assert!(!device.has_errors());
}

pub(super) fn closest_hit_reads_sets_the_ray_generation_shader_does_not_use(
	device: &mut impl ghi::context::Context,
	queue_handle: QueueHandle,
) {
	let shading = Shading::new(device, queue_handle);
	let material = shading.closest_hit(device, "Material Hit", (MATERIAL_HIT_GLSL, MATERIAL_HIT, MATERIAL_HIT_HLSL), true);
	let pipeline = shading.pipeline(device, &[ShaderParameter::new(&material, ShaderTypes::ClosestHit)]);
	let bottom_level = geometry_per_triangle(device, &[0.0, 4.0, 8.0]);
	let top_level = device.create_top_level_acceleration_structure(None, 1);
	let instances = [instance(bottom_level, [0.0; 3], 0, 0)];
	let table = shading.sbt(device, pipeline, &[0, 0, 0]);
	let rays = shading.rays(device, top_level, &[0.0, 4.0, 8.0].map(|x| [x, 0.0, 0.0]), &[700, 1100, 1300]);

	shading.frame(device, 0, &[bottom_level], (top_level, &instances), (pipeline, table), &[&rays]);
	device.wait();
	assert_eq!(rays.read(device), [[40, 700], [40, 1100], [40, 1300]]);
	assert!(!device.has_errors());
}

pub(super) fn trace_rays_launches_exactly_the_requested_grid(device: &mut BackendContext, queue_handle: QueueHandle) {
	let layout = ghi::DescriptorSetLayout::new(
		"Launches",
		[
			slot(0, ghi::ResourceKind::StorageBuffer, ghi::AccessPolicies::READ | ghi::AccessPolicies::WRITE),
			slot(1, ghi::ResourceKind::StorageBuffer, ghi::AccessPolicies::WRITE),
			slot(2, ghi::ResourceKind::StorageBuffer, ghi::AccessPolicies::WRITE),
		],
	);
	let launch = native_shader(
		device,
		"Launch",
		ShaderTypes::RayGen,
		(LAUNCH_GLSL, LAUNCH, "launch", LAUNCH_HLSL),
		[ghi::ShaderDescriptorSet::new(layout.clone())],
	);
	let hit = tagged_hit(device, &[0]);
	let tag = [pipelines::SpecializationMapEntry::new(0, 0u32)];
	let pipeline = ContextCreate::create_ray_tracing_pipeline(
		device,
		pipelines::ray_tracing::Builder::new(
			&[],
			ShaderParameter::new(&launch, ShaderTypes::RayGen),
			&[ShaderParameter::new(&hit, ShaderTypes::ClosestHit).with_specialization_map(&tag)],
		),
	);
	let table = device.create_shader_binding_table(None);
	device.write_shader_binding_table(table, pipeline, &[0]);

	let extents = [Extent::line(100), Extent::rectangle(9, 7), Extent::new(5, 3, 2), Extent::line(0)];
	let launches = extents.map(|extent| {
		let points = (extent.width() * extent.height().max(1) * extent.depth().max(1)) as usize;
		let count = storage_buffer::<u32>(device, 1, HostAccess::Read);
		let size = storage_buffer::<[u32; 4]>(device, 1, HostAccess::Read);
		let indices = storage_buffer::<[u32; 4]>(device, points.max(1), HostAccess::Read);
		let set = device.create_descriptor_set(None, &layout);
		device.write(&[
			ghi::DescriptorWrite::buffer(set, ghi::ResourceSlot::new(0), count.into()),
			ghi::DescriptorWrite::buffer(set, ghi::ResourceSlot::new(1), size.into()),
			ghi::DescriptorWrite::buffer(set, ghi::ResourceSlot::new(2), indices.into()),
		]);
		(extent, set, count, size, indices)
	});

	record_frame!(device, Frames::new(device, queue_handle), 0, |recording| {
		for (extent, set, ..) in &launches {
			recording.bind_ray_tracing_pipeline(pipeline).bind_descriptor_sets(&[*set]).trace_rays(table, *extent);
		}
	});
	device.wait();

	for (extent, _, count, size, indices) in launches {
		let (w, h, d) = (extent.width(), extent.height().max(1), extent.depth().max(1));
		let expected = if w == 0 { 0 } else { w * h * d };
		assert_eq!(buffer_contents(device, count)[0], expected, "{extent:?}");
		if expected == 0 {
			assert_eq!(buffer_contents(device, size)[0], [0; 4]);
			continue;
		}
		assert_eq!(buffer_contents(device, size)[0], [w, h, d, 0]);
		let written = buffer_contents(device, indices);
		for z in 0..d {
			for y in 0..h {
				for x in 0..w {
					assert_eq!(written[(x + w * (y + h * z)) as usize], [x, y, z, 1]);
				}
			}
		}
	}
	assert!(!device.has_errors());
}

pub(super) fn rebuilt_pipeline_with_more_hit_groups_invokes_the_new_group(
	device: &mut BackendContext,
	queue_handle: QueueHandle,
) {
	let shading = Shading::new(device, queue_handle);
	let tagged = tagged_hit(device, &[10]);
	let other = shading.closest_hit(device, "Other Hit", (OTHER_HIT_GLSL, OTHER_HIT, OTHER_HIT_HLSL), false);
	let ten = [pipelines::SpecializationMapEntry::new(0, 10u32)];
	let first = shading.pipeline(device, &[ShaderParameter::new(&tagged, ShaderTypes::ClosestHit).with_specialization_map(&ten)]);
	let bottom_level = geometry_per_triangle(device, &[0.0, 4.0]);
	let top_level = device.create_top_level_acceleration_structure(None, 1);
	let instances = [instance(bottom_level, [0.0; 3], 0, 0)];
	let table = shading.sbt(device, first, &[0, 0]);
	let origins = [[0.0, 0.0, 0.0], [4.0, 0.0, 0.0]];
	let before = shading.rays(device, top_level, &origins, &[0]);
	let after = shading.rays(device, top_level, &origins, &[0]);

	shading.frame(device, 0, &[bottom_level], (top_level, &instances), (first, table), &[&before]);
	let second = shading.pipeline(
		device,
		&[
			ShaderParameter::new(&tagged, ShaderTypes::ClosestHit).with_specialization_map(&ten),
			ShaderParameter::new(&other, ShaderTypes::ClosestHit),
		],
	);
	device.write_shader_binding_table(table, second, &[0, 1]);
	shading.frame(device, 1, &[], (top_level, &instances), (second, table), &[&after]);
	device.wait();

	assert_eq!(before.read(device), [[10, 0], [10, 1]]);
	assert_eq!(after.read(device), [[10, 0], [30, 1]]);
	assert!(!device.has_errors());
}
