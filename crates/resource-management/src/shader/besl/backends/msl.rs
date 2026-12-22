use std::fmt::Write as _;

pub use Generator as MSLTranspiler;

use super::{
	IntrinsicRequirements, RAY_TRACING_STAGE_INTRINSICS, any_code_node, descriptor_array_element, invoke_payload,
	prepare_shader_requirements, runtime_buffer_element,
};

/// Names the generated BESL Metal entry point persisted with compiled shader artifacts.
pub const MSL_ENTRY_POINT: &str = "besl_main";

use crate::shader::generator::{
	NodeEmitter, ShaderFormatting, ShaderGenerationSettings, Stages, emit_statement_block, is_integer_besl_type,
	ordered_shader_nodes,
};

mod bindings;
mod emit;
mod facade;
mod generate;
mod node_emitter;
mod raster;
mod ray_tracing;
mod reserved;

pub(crate) use bindings::*;
pub(crate) use emit::*;
pub use facade::Generator;
pub(crate) use facade::*;
pub(crate) use generate::*;
pub(crate) use raster::*;
pub(crate) use ray_tracing::*;
#[cfg(test)]
mod tests {
	use super::*;
	use super::super::*;
	use crate::shader::generator::{self, ShaderGenerationSettings};

	fn generate(settings: &ShaderGenerationSettings, program: &mut besl::Program) -> String {
		let main = program.get_main().expect("Expected fixture main function");
		Generator::new(program).minified(true).generate(settings, &main).expect("Expected MSL generation")
	}

	fn lower_msl(source: &str, settings: &ShaderGenerationSettings) -> String {
		let builtins = besl::Builtins::new();
		generate(settings, &mut link_fixture(&builtins, source))
	}

	async fn compile_natively(shader: &str, name: &str) {
		#[cfg(target_os = "macos")]
		crate::shader::msl_shader_compiler::MetalCompiler::new()
			.compile(shader, name)
			.await
			.unwrap_or_else(|error| panic!("Expected {name} MSL to compile natively. {error}"));
		#[cfg(not(target_os = "macos"))]
		let _ = (shader, name);
	}

	async fn check_msl(
		name: &str,
		source: &str,
		settings: &ShaderGenerationSettings,
		present: &[&str],
		absent: &[&str],
		should_compile: bool,
	) -> String {
		let shader = lower_msl(source, settings);
		assert_fragments("MSL", name, &shader, present, absent);
		if should_compile {
			compile_natively(&shader, name).await;
		}
		shader
	}

	async fn check_compute(name: &str, source: &str, present: &[&str], absent: &[&str], should_compile: bool) {
		check_msl(name, source, &ShaderGenerationSettings::compute(utils::Extent::square(8)), present, absent, should_compile).await;
	}

	async fn check_program(
		name: &str,
		mut program: besl::Program<'_>,
		settings: &ShaderGenerationSettings,
		present: &[&str],
		absent: &[&str],
		should_compile: bool,
	) {
		let shader = generate(settings, &mut program);
		assert_fragments("MSL", name, &shader, present, absent);
		if should_compile {
			compile_natively(&shader, name).await;
		}
	}

	#[compio::test]
	async fn compute_packed_layouts_and_matrices_lower_to_msl() {
		for (name, source, present, absent) in [
			(
				"affine-matrix-array",
				"Palette: struct { matrices: mat4x3f[4] } palette: descriptor<{ type: Palette, binding: 0, access: read_write }>; main: fn (input: StageInput) -> void { let item: u32 = input.thread_id.x; let affine: mat4x3f = palette.matrices[item]; palette.matrices[item + 1] = affine; }",
				&["device _besl_packed_float4x3* palette", "_besl_load_mat4x3(set0.palette[item])", "_besl_store_mat4x3(set0.palette[item+1],affine)"][..],
				&[][..],
			),
			(
				"packed-vector-matrix-products",
				r#"
				Body: struct { velocity: vec3f, color: vec4f }
				Frame: struct { basis: mat4x3f, projection: mat4f }
				bodies: descriptor<{ type: Body[], binding: 0, access: read_write }>;
				frame: descriptor<{ type: Frame, binding: 1, access: read }>;
				push_constant: push_constant { offset: vec3f, scale: f32, }
				main: fn (input: StageInput) -> void {
					let item: u32 = input.thread_id.x;
					let row: vec4f = bodies[item].velocity * frame.basis;
					let offset: vec4f = push_constant.offset * frame.basis;
					let projected: vec4f = frame.projection * bodies[item].color;
					bodies[item].color = projected + row + offset * push_constant.scale;
				}
				"#,
				&[
					"float3(set0.bodies[item].velocity)*_besl_load_mat4x3(",
					"float3(push_constant.offset)*_besl_load_mat4x3(",
					"set0.frame->projection*float4(set0.bodies[item].color)",
				],
				&[],
			),
			(
				"packed-vector-members",
				r#"
				Sprite: struct { depth: f32, uv: vec2f, texel: vec2u, extent: vec2u16, scale: vec2f16, normal: vec3f, tint: vec4f, mask: vec4u }
				sprites: descriptor<{ type: Sprite[], binding: 0, access: read_write }>;
				atlas: descriptor<{ type: Texture2D, binding: 1, access: read }>;
				push_constant: push_constant { offset: f32, jitter: vec2f, }
				main: fn (input: StageInput) -> void {
					let item: u32 = input.thread_id.x;
					let color: vec4f = sample(atlas, sprites[item].uv + push_constant.jitter);
					let texel: vec4f = fetch(atlas, sprites[item].texel);
					sprites[item].uv = sprites[item].uv * push_constant.offset + vec2f(color.x, texel.y);
					sprites[item].texel.x = sprites[item].texel.x + u32(sprites[item].extent.x);
					sprites[item].depth = f32(sprites[item].scale.y) + length(sprites[item].uv) + dot(sprites[item].tint, color);
					sprites[item].tint = sprites[item].tint * f32(sprites[item].mask.w);
					sprites[item].normal = normalize(cross(sprites[item].normal, vec3f(0.0, 1.0, 0.0)));
				}
				"#,
				&[
					"struct Sprite{float depth;packed_float2 uv;packed_uint2 texel;packed_ushort2 extent;packed_half2 scale;packed_float3 normal;packed_float4 tint;packed_uint4 mask;};",
					"struct PushConstant{float offset;packed_float2 jitter;};",
				],
				&[],
			),
			(
				"scalar-runtime-array",
				SCALAR_RUNTIME_ARRAY_COMPUTE,
				&["const device packed_float3* positions", "const device ushort* indices", "const device uchar* corners", "device uint* results"],
				&[],
			),
			(
				"buffer-memory-classes",
				r#"
				DispatchValues: struct { value: u32, }
				Vertices: struct { values: u32[1024], }
				Counters: struct { values: u32[1024], }
				dispatch_values: descriptor<{ type: DispatchValues, binding: 0, access: read, memory: constant }>;
				vertices: descriptor<{ type: Vertices, binding: 1, access: read, memory: device }>;
				counters: descriptor<{ type: Counters, binding: 2, access: read_write, memory: device }>;
				main: fn () -> void { let index: u32 = thread_id().x; counters.values[index] = vertices.values[index] + dispatch_values.value; }
				"#,
				&["constant _dispatch_values* dispatch_values [[id(0)]];", "const device uint* vertices [[id(1)]];", "device uint* counters [[id(2)]];"],
				&[],
			),
			(
				"packed-mat4x3",
				r#"
				Transform: struct { model: mat4x3f, tag: u32, }
				Transforms: struct { values: Transform[2], direct: mat4x3f[2], }
				transforms: descriptor<{ type: Transforms, binding: 0, access: read_write, memory: device }>;
				main: fn() -> void {
					let model: mat4x3f = transforms.values[0].model;
					let position: vec3f = model * vec4f(1.0, 2.0, 3.0, 1.0);
					let local: Transform = Transform(model, 7);
					local.model = transforms.direct[0];
					let local_position: vec3f = local.model * vec4f(4.0, 5.0, 6.0, 1.0);
					transforms.values[1].model = local.model;
					transforms.direct[1] = transforms.direct[0];
					position; local_position;
				}
				"#,
				&[
					"struct _besl_packed_float4x3 { packed_float3 columns[4]; };",
					"struct Transform{_besl_packed_float4x3 model;uint tag;};",
					"_besl_packed_float4x3 direct[2]",
					"float4x3 model=_besl_load_mat4x3(",
					"float3 position=(model*float4(1.0,2.0,3.0,1.0));",
					"float3 local_position=(_besl_load_mat4x3(local.model)*float4(4.0,5.0,6.0,1.0));",
					"Transform local=Transform{_besl_pack_mat4x3(model),7};",
					"_besl_store_mat4x3(",
				],
				&["mul("],
			),
		] {
			check_compute(name, source, present, absent, true).await;
		}
	}

	#[compio::test]
	async fn compute_images_and_samplers_lower_to_msl() {
		for (name, source, present, absent) in [
			(
				"layered-storage-image",
				LAYERED_STORAGE_IMAGE_COMPUTE,
				&[
					"texture2d_array<float, access::write>",
					"texture2d_array<float, access::read>",
					"set0.source.read(gid.xy,face)",
					"set0.faces.write(texel*float(extent.x),gid.xy,face)",
					"uint2(set0.faces.get_width(),set0.faces.get_height())",
				][..],
				&[][..],
			),
			(
				"volume-storage-image",
				VOLUME_STORAGE_IMAGE_COMPUTE,
				&[
					"texture3d<float, access::write>",
					"texture3d<float, access::read>",
					"set0.source.read(cell)",
					"set0.cells.write(texel*float(extent.z),cell)",
					"uint3(set0.cells.get_width(),set0.cells.get_height(),set0.cells.get_depth())",
				],
				&[],
			),
			(
				"texture-lod-level-shadowing",
				"depth_texture: descriptor<{ type: Texture2D, binding: 0, access: read }>; sample_depth: fn (uv: vec2f, level: u32) -> f32 { return texture_lod(depth_texture, uv, f32(level)).x; } main: fn () -> void { sample_depth(vec2f(0.5, 0.5), 1); }",
				&["metal::level(float(level))"],
				&[],
			),
			(
				"gather",
				"depth_texture: descriptor<{ type: Texture2D, binding: 0, access: read }>; array_depth_texture: descriptor<{ type: Texture2DArray, binding: 1, access: read }>; main: fn () -> void { let quad: vec4f = gather(depth_texture, vec2f(0.5, 0.5)); let layer_quad: vec4f = gather(array_depth_texture, vec2f(0.5, 0.5), 1); quad; layer_quad; }",
				&["set0.depth_texture.gather(set0.depth_texture_sampler, ", "set0.array_depth_texture.gather(set0.array_depth_texture_sampler, ", ", int2(0), component::x)"],
				&[],
			),
			(
				"texture-parameter-sampler",
				TEXTURE_PARAMETER_SAMPLER,
				&[
					"float quad_maximum(texture2d_array<float> depth_map,sampler depth_map_sampler,float2 uv,uint layer)",
					"quad_maximum(depth_map,depth_map_sampler,uv,0)",
					"depth_map.gather(depth_map_sampler, uv, layer, int2(0), component::x)",
					"first_layer_maximum(set0.array_depth_texture,set0.array_depth_texture_sampler,",
				],
				&[],
			),
			(
				"downsample-gather",
				"depth_texture: descriptor<{ type: Texture2D, binding: 0, access: read }>; array_depth_texture: descriptor<{ type: Texture2DArray, binding: 1, access: read }>; main: fn () -> void { let minimum: f32 = downsample_min(depth_texture, vec2f(0.5, 0.5), 0.0); let maximum: f32 = downsample_max(depth_texture, vec2f(0.5, 0.5), 0.0); let array_maximum: f32 = downsample_max(array_depth_texture, vec2f(0.5, 0.5), 1, 0.0); minimum; maximum; array_maximum; }",
				&[
					"_besl_downsample_min(set0.depth_texture, set0.depth_texture_sampler",
					"_besl_downsample_max(set0.depth_texture, set0.depth_texture_sampler",
					".gather(texture_sampler, uv, int2(0), component::x)",
					".gather(texture_sampler, uv, layer, int2(0), component::x)",
					"texture.read(a, level).x",
				],
				&[],
			),
			(
				"fixed-samplers",
				FIXED_SAMPLERS,
				&[
					"constexpr sampler _besl_tiles_sampler(coord::normalized, filter::nearest, mip_filter::nearest, address::repeat);",
					"texture2d<float> tiles [[id(0)]];texture2d<float> albedo [[id(1)]];sampler albedo_sampler [[id(2)]];",
					"set0.tiles.sample(_besl_tiles_sampler,",
					"set0.albedo.sample(set0.albedo_sampler,",
				],
				&[],
			),
			(
				"reducing-samplers",
				r#"
				farthest_depth: sampler<{ mip_filter: nearest, reduction: min }>;
				nearest_occluder: sampler<{ mip_filter: nearest, reduction: max }>;
				pyramid: descriptor<{ type: Texture2D, binding: 0, access: read, sampler: farthest_depth }>;
				occluders: descriptor<{ type: Texture2D, binding: 1, access: read, sampler: nearest_occluder }>;
				result: descriptor<{ type: f32[], binding: 2, access: write }>;
				main: fn () -> void {
					result[0] = texture_lod(pyramid, vec2f(0.5, 0.5), 2.0).x;
					result[1] = downsample_max(occluders, vec2f(0.5, 0.5), 0.0);
				}
				"#,
				&[
					"constexpr sampler _besl_pyramid_sampler(coord::normalized, filter::linear, mip_filter::nearest, address::clamp_to_edge);",
					"float4(_besl_downsample_min(set0.pyramid, _besl_pyramid_sampler, float2(0.5,0.5), 2.0), 0.0, 0.0, 1.0)",
					"_besl_downsample_max(set0.occluders, _besl_occluders_sampler,",
					"uint(lod + 0.5), texture.get_num_mip_levels() - 1",
				],
				&["reduction::"],
			),
			(
				"integer-textures",
				INTEGER_TEXTURES,
				&["texture2d<uint>", "texture3d<uint>", ".sample(", ".gather(", ".read(", "popcount(mask)", "as_type<uint>(depth)", "as_type<float>("],
				&[],
			),
			(
				"besl-fixed-slot-array",
				"textures: descriptor<{ type: Texture2D, binding: 0, access: read, count: 4 }>; main: fn () -> void { sample(textures[0], vec2f(0.0, 0.0)); }",
				&["texture2d<float> textures [[id(0)]][4];", "sampler textures_sampler [[id(4)]][4];", "set0.textures[0].sample(set0.textures_sampler[0]"],
				&[],
			),
		] {
			check_compute(name, source, present, absent, true).await;
		}
	}

	#[compio::test]
	async fn compute_atomics_and_subgroups_lower_to_msl() {
		for (name, source, present) in [
			(
				"subgroup-lane-id",
				"lane: fn () -> u32 { return subgroup_lane_index(); } ordinary: fn () -> u32 { return 1; } main: fn () -> void { let lane_index: u32 = lane(); when lane_index == ordinary() { true => { lane_index; } false => {} } }",
				&[
					"uint lane(uint3 gid,uint thread_index,uint3 threadgroup_position,uint simd_lane_id)",
					"lane(gid,thread_index,threadgroup_position,simd_lane_id)",
					"uint ordinary()",
					"uint simd_lane_id [[thread_index_in_simdgroup]]",
				][..],
			),
			(
				"atomic-images-and-push-constants",
				r#"
				Counters: struct { values: atomicu32[8], }
				counters: descriptor<{ type: Counters, binding: 0, access: read_write }>;
				index_image: descriptor<{ type: StorageImage<r32ui>, binding: 1, access: read }>;
				shared_keys: workgroup<atomicu32, 8>;
				push_constant: push_constant { base: u32, }
				main: fn () -> void {
					let coord: vec2u = thread_id();
					let index: u32 = image_load_u32(index_image, coord) + push_constant.base;
					let old: u32 = atomic_add(counters.values[index], 1);
					let claimed: u32 = atomic_compare_exchange(counters.values[index], old, 7);
					let shared_claimed: u32 = atomic_compare_exchange(shared_keys[index % 8], 4294967295, index);
					atomic_store(counters.values[index], atomic_load(counters.values[old]));
				}
				"#,
				&[
					"device atomic_uint* counters",
					"texture2d<uint, access::read> index_image",
					"constant PushConstant& push_constant [[buffer(15)]]",
					".read(coord).x",
					"atomic_fetch_add_explicit(&",
					"_besl_atomic_compare_exchange(set0.counters[index],old,7)",
					"_besl_atomic_compare_exchange(shared_keys[index%8],4294967295,index)",
					"while (!atomic_compare_exchange_weak_explicit(&value, &expected, desired",
					"atomic_load_explicit(&",
					"atomic_store_explicit(&",
				],
			),
			(
				"image-atomics",
				IMAGE_ATOMICS,
				&["texture2d<uint, access::read_write> flags", ".atomic_fetch_or(coord,4).x", ".atomic_fetch_max(coord,previous_flags+1).x", ".write(uint4(previous_depth),coord)"],
			),
			(
				"modern-half-atomics",
				MODERN_HALF_ATOMICS,
				&[
					"threadgroup atomic_uint unsigned_value;",
					"threadgroup atomic_int signed_value;",
					"atomic_store_explicit(&",
					"atomic_load_explicit(&",
					"atomic_exchange_explicit(&",
					"atomic_fetch_add_explicit(&",
					"atomic_fetch_sub_explicit(&",
					"atomic_fetch_min_explicit(&",
					"atomic_fetch_max_explicit(&",
					"atomic_fetch_and_explicit(&",
					"atomic_fetch_or_explicit(&",
					"atomic_fetch_xor_explicit(&",
					"_besl_atomic_compare_exchange(",
					"memory_order_relaxed",
					"half fused=fma(",
					"half3 fused_vector=fma(",
					"isnan(",
					"isinf(",
					"isfinite(",
					"isnormal(",
				],
			),
			(
				"compute-workgroup",
				"scratch: workgroup<f32, 64>; store_scratch: fn (value: f32) -> void { scratch[thread_idx()] = value; workgroup_barrier(); } main: fn () -> void { store_scratch(f32(thread_idx())); let value: f32 = scratch[thread_idx()]; value; }",
				&[
					"uint thread_index [[thread_index_in_threadgroup]]",
					"threadgroup float scratch[64];",
					"threadgroup float* scratch",
					"threadgroup_barrier(mem_flags::mem_threadgroup)",
					"store_scratch(float(thread_index),gid,thread_index,threadgroup_position,scratch)",
				],
			),
			(
				"compute-subgroup",
				r#"
				scratch: workgroup<u32, 1>;
				main: fn () -> void {
					let mask: vec4u = subgroup_ballot(thread_idx() < 4);
					let leader: u32 = subgroup_ballot_find_lsb(mask);
					let value: u32 = subgroup_broadcast_u32(thread_idx(), leader);
					let neighbor: f32 = subgroup_shuffle_xor_f32(f32(value), 1);
					when subgroup_ballot_any(mask) {
						true => {
							scratch[0] = subgroup_ballot_count(subgroup_ballot_and_not(mask, subgroup_ballot(value == 0))) + u32(neighbor);
							scratch[0] = subgroup_exclusive_count(value == 0);
						}
						false => {}
					}
				}
				"#,
				&[
					"simd_ballot(predicate)",
					"simd_broadcast(value, ushort(source_lane))",
					"simd_shuffle_xor(value, ushort(mask))",
					"_besl_subgroup_shuffle_xor_f32(float(value),1)",
					"_besl_subgroup_ballot_find_lsb(mask)",
					"_besl_subgroup_ballot_count(",
					"simd_prefix_exclusive_sum(predicate ? 1u : 0u)",
					"threadgroup uint scratch[1]",
				],
			),
		] {
			check_compute(name, source, present, &[], true).await;
		}
	}

	#[compio::test]
	async fn compute_control_flow_and_expressions_lower_to_msl() {
		for (name, source, present) in [
			(
				"prefix-operators-and-if-values",
				PREFIX_OPERATORS_AND_IF_VALUES,
				&[
					"((~set0.bodies[item].bits)^(flag?1:2))",
					"((-(-set0.bodies[item].velocity))-(-set0.bodies[item].velocity))",
					"((!flag)?set0.bodies[item].weight:half(1.0))",
					"set0.frame->projection*float4(-set0.bodies[item].color)",
					"set0.frame->projection*float4(flag?set0.bodies[item].color:set0.bodies[item].color)",
				][..],
			),
			("else-chain", ELSE_CHAIN, &["if(n<1){n=2;}else if(n<4){n=3;}else{n=4;}"]),
			("grouped-accessor-bases", GROUPED_ACCESSOR_BASES, &["float sum_y=(v+w).y;", "uint picked=(values)[i];"]),
			(
				"branch-values",
				BRANCH_VALUES,
				&[
					"_besl_value_1=scale;float _besl_value_0;switch(n){",
					"float weight=(_besl_value_1*_besl_value_0);",
					"float _besl_value_2;if(n>1){float lit=(weight*weight);_besl_value_2=lit;}else{_besl_value_2=0.0;}",
				],
			),
			(
				"match",
				MATCH_IN_LOOP,
				&[
					"{bool besl_when_break_0=false;switch(i){case 0u:{n=1;break;}case 1u:case 2u:{besl_when_break_0=true;break;break;}default:{break;}}if(besl_when_break_0){break;}}",
					"switch(uint(small)){case 65535u:{n=2;break;}default:{n=3;break;}}",
				],
			),
		] {
			check_compute(name, source, present, &[], true).await;
		}
	}

	#[compio::test]
	async fn compute_arrays_intrinsics_and_names_lower_to_msl() {
		for (name, source, present, absent, should_compile) in [
			(
				"local-array",
				r#"
				first: fn (values: vec4f[3], count: u32) -> vec4f { let copy: vec4f[3] = values; copy[0] = copy[min(count, 2)]; return copy[0]; }
				main: fn () -> void {
					let positions: vec4f[3] = vec4f[3](vec4f(0.0, 0.0, 0.0, 1.0), vec4f(1.0, 0.0, 0.0, 1.0), vec4f(0.0, 1.0, 0.0, 1.0));
					positions[0] = positions[1];
					let index: u32 = clamp(max(thread_idx(), 1), 0, 2);
					first(positions, index);
				}
				"#,
				&["metal::array<float4, 3> positions=metal::array<float4, 3>{", "float4 first(metal::array<float4, 3> values,", "metal::array<float4, 3> copy=values;", "min(uint(count),uint(2))"][..],
				&["float4[3]"][..],
				true,
			),
			(
				"find-lsb",
				"result: descriptor<{ type: u32[], binding: 0, access: read_write }>; main: fn () -> void { let bits: u32 = 40; result[0] = find_lsb(bits); }",
				&["value == 0u ? 0xffffffffu : ctz(value)", "_besl_find_lsb(bits)"],
				&[],
				true,
			),
			(
				"short-scalar-arrays",
				SHORT_SCALAR_ARRAYS,
				&["float3 scalar_f32()", "ushort3 scalar_u16()", "uint3 scalar_u32()", "uint3 mirror_indices(uint3 indices)", "float3 floats=scalar_f32();", "ushort3 shorts=scalar_u16();", "uint3 indices=mirror_indices(scalar_u32());"],
				&[],
				true,
			),
			(
				"intrinsics",
				"main: fn () -> void { let toward: vec3f = vec3f(1.0, -2.0, 0.0); let signs: vec3f = sign(toward); let gap: f32 = distance(toward, vec3f(0.0, 0.0, 0.0)); let doubled: vec2f = exp2(vec2f(1.0, 2.0)); let angle: f32 = radians(180.0); let inverse: f32 = inversesqrt(4.0); let trigonometry: vec2f = sincos(angle); let fused: vec2f = fma(vec2f(2.0, 3.0), vec2f(4.0, 5.0), vec2f(1.0, 2.0)); let rounded: vec2i = round_to_i32(vec2f(0.0 - 1.6, 2.4)); let full: f32 = pow(2.0, 3.0); let half: f16 = pow(f16(2.0), f16(3.0)); signs; gap; doubled; inverse; trigonometry; fused; rounded; full; half; }",
				&[
					"float3 signs=sign(toward);",
					"float gap=distance(toward,float3(0.0,0.0,0.0));",
					"float2 doubled=exp2(float2(1.0,2.0));",
					"float angle=(180.0*(PI/180.0));",
					"rsqrt(4.0)",
					"float2 trigonometry=_besl_sincos(angle);",
					"float2 fused=fma(float2(2.0,3.0),float2(4.0,5.0),float2(1.0,2.0));",
					"int2 rounded=int2(round(float2(0.0-1.6,2.4)));",
				],
				&["pow("],
				true,
			),
			("const-array", CONST_ARRAY, &["constant float3 WEIGHTS = float3(0.5,0.25,0.125);", "float value=WEIGHTS[1];"], &[], true),
			(
				"reserved-names",
				r#"
				half: struct { float3: f32, }
				thread: descriptor<{ type: half, binding: 0, access: write }>;
				constant: descriptor<{ type: Texture2D, binding: 1, access: read }>;
				scale: fn (sampler: f32) -> half { let device: half = half(sampler); return device; }
				main: fn () -> void { let kernel: vec4f = sample(constant, vec2f(0.0, 0.0)); thread.float3 = scale(kernel.x).float3; }
				"#,
				&[
					"struct besl_half{float besl_float3;};",
					"struct _thread{",
					"device _thread* besl_thread [[id(0)]];",
					"texture2d<float> besl_constant [[id(1)]];",
					"sampler besl_constant_sampler [[id(2)]];",
					"besl_half scale(float besl_sampler",
					"besl_half besl_device=besl_half{besl_sampler};",
					"return besl_device;",
					"float4 besl_kernel=set0.besl_constant.sample(set0.besl_constant_sampler, float2(0.0,0.0))",
					"set0.besl_thread->besl_float3=scale(besl_kernel.x",
				],
				&[],
				false,
			),
			(
				"besl-stdlib-function-name",
				"result: descriptor<{ type: u32[], binding: 0, access: write }>; reverse_bits: fn (value: u32) -> u32 { return (value << 16) | (value >> 16); } main: fn () -> void { let rotate: u32 = 3; result[0] = reverse_bits(rotate); }",
				&["uint besl_reverse_bits(uint value)", "besl_reverse_bits(besl_rotate)"],
				&[],
				true,
			),
			(
				"besl-compute-stage-inputs",
				"main: fn (input: StageInput) -> void { let coord: vec2u = input.thread_id; let local: u32 = input.thread_idx; let workgroup: u32 = input.threadgroup_position; let lane: u32 = input.subgroup_lane_index; coord; local; workgroup; lane; }",
				&[
					"// besl-threadgroup-size:8,8,1",
					"uint3 gid [[thread_position_in_grid]]",
					"uint simd_lane_id [[thread_index_in_simdgroup]]",
					"uint thread_index [[thread_index_in_threadgroup]]",
					"uint3 threadgroup_position [[threadgroup_position_in_grid]]",
				],
				&[],
				true,
			),
			(
				"besl-compute-ray-queries",
				r#"
				scene: descriptor<{ type: AccelerationStructure, binding: 0, access: read }>;
				hits: descriptor<{ type: Hit[], binding: 1, access: write }>;
				occluded: descriptor<{ type: u32[], binding: 2, access: write }>;
				main: fn (input: StageInput) -> void {
					let item: u32 = input.thread_id.x;
					let origin: vec3f = vec3f(f32(item), 0.0, 0.0);
					let hit: Hit = intersect(scene, 1, origin, vec3f(0.0, 0.0, 1.0), 0.0, 100.0);
					hits[item] = Hit(hit.record, hit.distance, hit.custom_index, hit.geometry_index, hit.primitive_index, hit.barycentrics, hit.origin, hit.direction);
					occluded[item] = 0;
					when trace_occlusion(scene, 255, origin, vec3f(0.0, 0.0, 1.0), 0.0, hit.distance) { true => { occluded[item] = 1; } false => {} }
				}
				"#,
				&[
					"struct Hit{uint record;float besl_distance;uint custom_index;uint geometry_index;uint primitive_index;packed_float2 barycentrics;packed_float3 origin;packed_float3 direction;};",
					"Hit hit=_besl_intersect(set0.scene,1,origin,",
					"set0.hits[item]=Hit{hit.record,hit.besl_distance,",
				],
				&[],
				true,
			),
		] {
			check_compute(name, source, present, absent, should_compile).await;
		}
	}

	#[compio::test]
	async fn fragment_textures_and_attachments_lower_to_msl() {
		let frag = ShaderGenerationSettings::fragment();
		for (name, source, present, absent) in [
			(
				"runtime-array-texture-layer",
				RUNTIME_ARRAY_FRAGMENT,
				&["const device Instance* instances [[id(2)]];", "texture2d_array<float> sprites [[id(0)]];", "Instance instance=set0.instances[", "set0.sprites.sample(set0.sprites_sampler, ", ", instance.sprite_id)"][..],
				&[][..],
			),
			(
				"descriptor-array-intrinsics",
				DESCRIPTOR_ARRAY_FRAGMENT,
				&[
					"uint2(set0.textures[set0.items[index].slot].get_width(),set0.textures[set0.items[index].slot].get_height())",
					"set0.textures[index+1].sample(set0.textures_sampler[index+1], uv, metal::level(0.0))",
					"set0.textures[set0.items[index].slot].sample(set0.textures_sampler[set0.items[index].slot], uv)",
				],
				&[],
			),
			(
				"texture-array-layer",
				TEXTURE_ARRAY_LAYER_FRAGMENT,
				&[
					"texture2d_array<float> sprite_textures [[id(0)]][8];",
					"set0.sprite_textures[_besl_interface_texture_index].sample(set0.sprite_textures_sampler[_besl_interface_texture_index], _besl_interface_uv, _besl_interface_layer)",
				],
				&[],
			),
			(
				"input-attachments",
				INPUT_ATTACHMENT_FRAGMENT,
				&[
					"struct _set0{texture2d<float> _besl_unused_albedo [[id(0)]];texture2d<float> _besl_unused_packed [[id(1)]];};",
					"constant _set0& set0 [[buffer(16)]],float4 besl_binding_albedo [[color(0)]],uint besl_binding_packed [[color(1)]])",
					"float4 shade(float scale,constant _set0& set0,float4 besl_binding_albedo,uint besl_binding_packed)",
					"shade(0.5,set0,besl_binding_albedo,besl_binding_packed)",
					"return besl_binding_albedo*scale;",
					"uint4(besl_binding_packed,0u,0u,0u).x",
					"uint2 _besl_stage_pixel=uint2(_besl_fragment_position.xy);",
				],
				&["set0.albedo", "set0.packed"],
			),
			(
				"input-attachment-namesakes",
				INPUT_ATTACHMENT_NAMESAKES_FRAGMENT,
				&[
					"float4 besl_binding_albedo [[color(0)]],uint besl_binding_packed [[color(1)]])",
					"float4 shade(uint packed,constant _set0& set0,float4 besl_binding_albedo,uint besl_binding_packed)",
					"return besl_binding_albedo*float(packed);",
				],
				&[],
			),
			(
				"besl-sample-intrinsic",
				"image_texture: descriptor<{ type: Texture2D, binding: 0, access: read }>; in_uv: input<vec2f, 0>; out_color_attachment: output<vec4f, 0>; main: fn() -> void { out_color_attachment = sample(image_texture, in_uv); }",
				&["set0.image_texture.sample(set0.image_texture_sampler, in_uv)"],
				&[],
			),
		] {
			check_msl(name, source, &frag, present, absent, true).await;
		}
	}

	#[compio::test]
	async fn fragment_stage_io_and_control_flow_lower_to_msl() {
		let frag = ShaderGenerationSettings::fragment();
		for (name, source, present, absent, should_compile) in [
			(
				"primitive-index",
				PRIMITIVE_INDEX_FRAGMENT,
				&["uint _besl_stage_primitive_index [[primitive_id]]", "float(_besl_stage_primitive_index)"][..],
				&["primitive_index [[user(", "_besl_stage_primitive_index=_besl_stage_primitive_index;"][..],
				true,
			),
			(
				"bail-out",
				BAIL_OUT_FRAGMENT,
				&["discard_fragment(); return out;", "discard_fragment(); return;", "discard_fragment(); return float{};", "discard_fragment(); return Shade{};"],
				&["?"],
				true,
			),
			("fragment-pixel", FRAGMENT_PIXEL_FRAGMENT, &["uint2(_besl_fragment_position.xy)"], &[], true),
			("fragment-depth-output", FRAGMENT_DEPTH_OUTPUT_FRAGMENT, &["float _besl_output_depth [[depth(any)]];", "float4 _besl_output_color [[color(0)]];"], &["[[color(1)]]"], true),
			("screen-derivatives", SCREEN_DERIVATIVES_FRAGMENT, &["dfdx(", "dfdy("], &[], false),
			(
				"fragment-builtin-stage-io",
				"front_facing: input<bool, 0>; stencil: output<u32, 1>; sample_mask: output<u32, 2>; main: fn () -> void { front_facing; stencil; sample_mask; }",
				&["struct FragmentInput{};", "uint stencil [[stencil]];", "uint sample_mask [[sample_mask]];", "bool front_facing [[front_facing]]"],
				&["bool front_facing=front_facing;"],
				false,
			),
			(
				"besl-explicit-fragment-output",
				"FragmentOutput: struct { color: vec4f, } main: fn () -> FragmentOutput { return FragmentOutput(vec4f(1.0, 0.0, 0.0, 1.0)); }",
				&[
					"fragment FragmentOutput besl_main(FragmentInput in [[stage_in]],float4 _besl_fragment_position [[position]])",
					"struct FragmentOutput{float4 color;};",
					"return FragmentOutput{float4(1.0,0.0,0.0,1.0)};",
				],
				&[],
				true,
			),
		] {
			check_msl(name, source, &frag, present, absent, should_compile).await;
		}
	}

	#[compio::test]
	async fn vertex_stage_io_and_helpers_lower_to_msl() {
		let vertex = ShaderGenerationSettings::vertex();
		for (name, source, present, absent, should_compile) in [
			(
				"structural-position",
				STRUCTURAL_POSITION_VERTEX,
				&["struct VertexOutput{float4 position [[position, invariant]];float2 _besl_interface_uv", "float4 position=float4(float(_besl_stage_vertex_index),0.0,0.0,1.0);", "out.position=_besl_interface_position;"][..],
				&["_besl_interface_position [[user("][..],
				true,
			),
			(
				"render-target-array-index",
				LAYERED_VERTEX,
				&["uint render_target_array_index [[render_target_array_index]];", "out.render_target_array_index=_besl_interface_render_target_array_index;"],
				&["_besl_interface_render_target_array_index [[user("],
				true,
			),
			(
				"vertex-invocation-indices",
				STAGE_INPUT_NAMESAKES_VERTEX,
				&["struct VertexInput{};", "uint _besl_stage_vertex_index [[vertex_id]],uint _besl_stage_instance_index [[instance_id]]", "uint vertex_index=_besl_stage_vertex_index;", "uint instance_index=_besl_stage_instance_index;"],
				&[],
				true,
			),
			(
				"vertex-entry-point",
				r#"
				Camera: struct { view_projection: mat4f, }
				Cameras: struct { cameras: Camera[8], }
				cameras: descriptor<{ type: Cameras, binding: 0, access: read, memory: constant }>;
				in_position: input<vec3f, 0>;
				position: output<vec4f, 255>;
				out_instance_index: output<u32, 0>;
				main: fn () -> void { position = cameras.cameras[0].view_projection * vec4f(in_position.x, in_position.y, in_position.z, 1.0); out_instance_index = 0; }
				"#,
				&[
					"struct _set0{constant Camera* cameras [[id(0)]];};",
					"struct VertexInput{float3 in_position [[attribute(0)]];};",
					"struct VertexOutput{float4 position [[position, invariant]];uint out_instance_index [[flat]] [[user(locn0)]];};",
					"vertex VertexOutput besl_main(VertexInput in [[stage_in]],constant _set0& set0 [[buffer(16)]])",
					"position=(set0.cameras[0].view_projection*float4(in_position.x,in_position.y,in_position.z,1.0))",
					"return out;",
				],
				&[],
				false,
			),
			(
				"raster-helpers",
				r#"
				Camera: struct { view_projection: mat4f, }
				Cameras: struct { cameras: Camera[1], }
				cameras: descriptor<{ type: Cameras, binding: 0, access: read, memory: constant }>;
				in_position: input<vec3f, 0>;
				position: output<vec4f, 0>;
				camera_matrix: fn () -> mat4f { return cameras.cameras[0].view_projection; }
				main: fn () -> void { position = camera_matrix() * vec4f(in_position.x, in_position.y, in_position.z, 1.0); }
				"#,
				&[
					"float4x4 camera_matrix(constant _set0& set0);",
					"float4x4 camera_matrix(constant _set0& set0){return set0.cameras[0].view_projection;}",
					"position=(camera_matrix(set0)*float4(in_position.x,in_position.y,in_position.z,1.0));",
				],
				&[],
				false,
			),
			(
				"besl-raster-push-constant",
				r#"
				push_constant: push_constant { transform: mat4f, color: vec4f, }
				in_position: input<vec3f, 0>;
				transform_position: fn (position: vec3f) -> vec4f { return push_constant.transform * vec4f(position.x, position.y, position.z, 1.0); }
				main: fn () -> interface { position: vec4f, color: vec4f } { return { position: transform_position(in_position), color: push_constant.color }; }
				"#,
				&["struct PushConstant{", "constant PushConstant& push_constant [[buffer(15)]]"],
				&[],
				true,
			),
		] {
			check_msl(name, source, &vertex, present, absent, should_compile).await;
		}
	}

	#[compio::test]
	async fn program_bindings_and_storage_lower_to_msl() {
		let b = &besl::Builtins::new();
		let compute1 = ShaderGenerationSettings::compute(utils::Extent::line(1));
		let compute8 = ShaderGenerationSettings::compute(utils::Extent::square(8));
		let vertex = ShaderGenerationSettings::vertex();

		check_program(
			"bindings",
			generator::tests::bindings(b),
			&vertex,
			&[
				"struct _buff{float member;};",
				"device _buff* buff [[buffer(0)]];",
				"texture2d<float, access::write> image [[texture(1)]];",
				"texture2d<float> texture [[texture(2)]];",
				"sampler texture_sampler [[sampler(2)]];",
				"void main(){buff;image;texture;}",
			],
			&[],
			false,
		)
		.await;
		check_program(
			"compute-bindings",
			generator::tests::bindings(b),
			&compute8,
			&[
				"struct _set0{device _buff* buff [[id(0)]];texture2d<float, access::write> image [[id(1)]];texture2d<float> texture [[id(2)]];sampler texture_sampler [[id(3)]];};",
				"kernel void besl_main(uint3 gid [[thread_position_in_grid]],uint thread_index [[thread_index_in_threadgroup]],uint3 threadgroup_position [[threadgroup_position_in_grid]],constant _set0& set0 [[buffer(16)]])",
				"set0.buff;set0.image;set0.texture;",
			],
			&[],
			false,
		)
		.await;
		check_program("vec2u16-array", generator::tests::vec2u16_array_binding(b), &compute1, &["device packed_ushort2* buff"], &[], false).await;
		check_program("mixed-vec4u16", generator::tests::mixed_vec4u16_binding(b), &compute1, &["struct _buff{packed_ushort4 value;ushort tail;};"], &[], false).await;
		check_program(
			"besl-f16-storage",
			generator::tests::mixed_f16_storage_binding(b),
			&compute1,
			&[
				"struct _buff{half scalar;packed_half2 uv;packed_half3 normal;packed_half4 color;};",
				"half2(uv32)",
				"float2(uv16)",
				"half(0.5)",
				"float(weight16)",
				"half literal=half(0.25);",
				"weight16*half(2.0)",
				"uv16*half(2.0)",
			],
			&["struct vec2f16"],
			true,
		)
		.await;
		check_program("besl-fetch", generator::tests::texel_fetch(b), &compute8, &["float4 texel=set0.texture.read(coord);"], &[], true).await;
	}

	#[compio::test]
	async fn program_metadata_lowers_to_msl() {
		let b = &besl::Builtins::new();
		let vertex = ShaderGenerationSettings::vertex();
		check_program(
			"specializations",
			generator::tests::specializations(b),
			&vertex,
			&[
				"constant bool enabled [[function_constant(0)]];",
				"constant uint count [[function_constant(1)]];",
				"constant float scale [[function_constant(2)]];",
				"constant float color_x [[function_constant(4)]];",
				"constant float color_y [[function_constant(5)]];",
				"constant float color_z [[function_constant(6)]];",
				"constant float3 color=float3(color_x,color_y,color_z);",
				"void main(){enabled;count;scale;color;}",
			],
			&[],
			false,
		)
		.await;
		check_program(
			"push-constant",
			generator::tests::push_constant(b),
			&vertex,
			&["struct PushConstant{uint material_id;};", "constant PushConstant& push_constant [[buffer(15)]];", "void main(){push_constant;}"],
			&[],
			false,
		)
		.await;
		check_program("const-variable", generator::tests::const_variable(b), &vertex, &["constant float besl_PI = 3.14;", "void main(){besl_PI;}"], &[], false).await;
	}

	#[compio::test]
	async fn task_shaders_lower_to_msl() {
		let task = ShaderGenerationSettings::task(utils::Extent::line(32), 32);
		check_msl(
			"besl-task-payload-fixture",
			TASK_PAYLOAD_FIXTURE,
			&task,
			&[
				"// besl-threadgroup-size:32,1,1",
				"struct ObjectPayload{uint visible_meshlets[32];};",
				"[[object, max_total_threadgroups_per_mesh_grid(32)]] void besl_main(",
				"uint thread_position [[thread_position_in_grid]]",
				"uint thread_index [[thread_index_in_threadgroup]]",
				"object_data ObjectPayload& payload [[payload]]",
				"mesh_grid_properties mesh_grid",
				"threadgroup atomic_uint visible_count;",
				"threadgroup_barrier(mem_flags::mem_threadgroup)",
				"payload.visible_meshlets[payload_index]",
				"mesh_grid.set_threadgroups_per_grid(uint3(",
			],
			&[],
			true,
		)
		.await;
		check_msl("task-subgroups", TASK_SUBGROUP_FIXTURE, &task, &["uint simd_lane_id [[thread_index_in_simdgroup]]"], &[], false).await;
	}

	#[compio::test]
	async fn mesh_shaders_lower_to_msl() {
		let mesh_full = ShaderGenerationSettings::mesh(64, 126, utils::Extent::line(128));
		let mesh_small = ShaderGenerationSettings::mesh(3, 1, utils::Extent::line(32));

		for (name, source, settings, present, should_compile) in [
			(
				"besl-mesh-payload-fixture",
				MESH_PAYLOAD_FIXTURE,
				&mesh_full,
				&[
					"struct ObjectPayload{uint visible_meshlets[32];};",
					"const object_data ObjectPayload& payload [[payload]]",
					"uint meshlet_index=payload.visible_meshlets[threadgroup_position];",
					"out_mesh.set_vertex(",
					"out_mesh.set_index(",
					"out_mesh.set_primitive(0, PrimitiveOutput{",
					".render_target_array_index = 2",
					".instance_index = meshlet_index",
					".primitive_index = meshlet_index",
				][..],
				true,
			),
			(
				"besl-mesh-vertex-output-fixture",
				r#"
				out_primitive_index: output<u32, 1, 126>;
				out_uv: vertex_output<vec2f, 2, 64>;
				main: fn () -> void {
					let index: u32 = thread_idx();
					set_mesh_output_counts(3, 1);
					set_mesh_vertex_position(index, vec4f(f32(index), 0.0, 0.0, 1.0));
					out_uv[index] = vec2f(f32(index), 1.0);
					out_primitive_index[index] = index;
					set_mesh_triangle(index, vec3u(0, 1, 2));
				}
				"#,
				&mesh_full,
				&[
					"struct VertexOutput{float4 position [[position, invariant]];float2 uv [[user(locn2)]];};",
					"struct PrimitiveOutput{uint primitive_index [[flat]] [[user(locn1)]];};",
					"out_mesh.set_vertex(index, VertexOutput{.position = float4(float(index),0.0,0.0,1.0), .uv = float2(float(index),1.0)})",
					"out_mesh.set_primitive(index, PrimitiveOutput{.primitive_index = index})",
				],
				true,
			),
			(
				"mesh-entry-and-push-constants",
				"push_constant: push_constant { instance_index: u32, } main: fn () -> void { set_mesh_output_counts(3, 1); set_mesh_vertex_position(0, vec4f(f32(push_constant.instance_index), 0.0, 0.0, 1.0)); set_mesh_triangle(0, vec3u(0, 1, 2)); }",
				&mesh_full,
				&[
					"// besl-threadgroup-size:128,1,1",
					"[[mesh]] void besl_main(",
					"constant PushConstant& push_constant [[buffer(15)]]",
					"uint threadgroup_position [[threadgroup_position_in_grid]]",
					"uint thread_index [[thread_index_in_threadgroup]]",
					"metal::mesh<VertexOutput, PrimitiveOutput, 64, 126, topology::triangle> out_mesh",
				],
				false,
			),
			(
				"mesh-intrinsics",
				"main: fn () -> void { set_mesh_output_counts(4, 2); set_mesh_vertex_position(0, vec4f(1.0, 2.0, 3.0, 1.0)); set_mesh_triangle(0, vec3u(0, 1, 2)); }",
				&mesh_full,
				&[
					"if(thread_index==0){out_mesh.set_primitive_count(2);}",
					"out_mesh.set_vertex(0, VertexOutput{.position = float4(1.0,2.0,3.0,1.0)})",
					"uint _besl_triangle_index=0;uint3 _besl_triangle=uint3(0,1,2)",
					"out_mesh.set_index(_besl_triangle_index*3+0,_besl_triangle.x);out_mesh.set_index(_besl_triangle_index*3+1,_besl_triangle.y);out_mesh.set_index(_besl_triangle_index*3+2,_besl_triangle.z)",
				],
				false,
			),
			("mesh-workgroup", MESH_WORKGROUP_FIXTURE, &mesh_full, &["threadgroup uint cached[8];"], false),
			("mesh-subgroups", MESH_SUBGROUP_FIXTURE, &mesh_small, &["uint simd_lane_id [[thread_index_in_simdgroup]]"], false),
		] {
			let shader = check_msl(name, source, settings, present, &[], should_compile).await;
			if name == "mesh-intrinsics" {
				assert_eq!(shader.matches("uint3(0,1,2)").count(), 1, "{shader}");
			}
		}
	}

	#[compio::test]
	async fn tile_fixtures_lower_to_msl() {
		for (name, source, settings, present, absent, should_compile) in [
			(
				"besl-tile-fixture",
				r#"
				source: descriptor<{ type: Texture2D, binding: 0, access: read }>;
				color: output<vec4f, 0>;
				glow: output<vec4f, 1>;
				shared_texels: workgroup<vec4f, 64>;
				write_glow: fn (pixel: vec2u, value: vec4f) -> void { write(glow, pixel, value); }
				main: fn (input: StageInput) -> void {
					let extent: vec2u = input.extent;
					let uv: vec2f = vec2f(f32(input.thread_id.x), f32(input.thread_id.y)) / vec2f(f32(extent.x), f32(extent.y));
					shared_texels[input.thread_idx] = texture_lod(source, uv);
					workgroup_barrier();
					let pixel: vec2u = input.thread_id * vec2u(2, 2);
					write(color, pixel, shared_texels[input.thread_idx]);
					write(color, pixel + vec2u(1, 1), shared_texels[63 - input.thread_idx]);
					write_glow(pixel, vec4f(f32(input.thread_idx), 0.0, 0.0, 1.0));
				}
				"#,
				ShaderGenerationSettings::tile(16, utils::Extent::square(8)),
				&[
					"struct _besl_tile_outputs{float4 color [[color(0)]];float4 glow [[color(1)]];}",
					"kernel void besl_main(imageblock<_besl_tile_outputs, imageblock_layout_implicit> tile_block",
					"constant uint2& output_extent [[buffer(13)]]",
					"uint3 gid=uint3(_besl_tile_group*8u+uint2(_besl_tile_thread),0u)",
					"threadgroup float4* shared_texels [[threadgroup(0)]]",
					"_besl_offset=_besl_pixel-threadgroup_position.xy*16u",
					"_besl_outputs=tile_block.read(ushort2(_besl_offset))",
					"imageblock<_besl_tile_outputs, imageblock_layout_implicit> tile_block,uint2 output_extent)",
				][..],
				&[][..],
				true,
			),
			(
				"tile-input-attachments-and-subgroups",
				r#"
				albedo: descriptor<{ type: InputAttachment, binding: 0, access: read, attachment: 1 }>;
				vis: descriptor<{ type: InputAttachment<r32ui>, binding: 1, access: read, attachment: 2 }>;
				lighting: output<vec4f, 0>;
				read_albedo: fn () -> vec4f { return load(albedo); }
				main: fn (input: StageInput) -> void {
					let pixel: vec2u = input.thread_id;
					let lane: u32 = subgroup_lane_index();
					let vis_val: vec4u = load(vis);
					let mask: vec4u = subgroup_ballot(vis_val.x != 0 && lane < 32);
					let base: vec4f = read_albedo();
					write(lighting, pixel, base + vec4f(f32(mask.x), 0.0, 0.0, 0.0));
				}
				"#,
				ShaderGenerationSettings::tile(16, utils::Extent::square(16)),
				&[
					"struct _besl_tile_outputs{float4 lighting [[color(0)]];float4 besl_binding_albedo [[color(1)]];uint besl_binding_vis [[color(2)]];};",
					"uint simd_lane_id [[thread_index_in_simdgroup]]",
					"_besl_subgroup_ballot(",
					"tile_block.read(ushort2(gid.xy-threadgroup_position.xy*16u)).besl_binding_albedo",
					"uint4(tile_block.read(ushort2(gid.xy-threadgroup_position.xy*16u)).besl_binding_vis,0u,0u,0u)",
					"_besl_outputs=tile_block.read(ushort2(_besl_offset))",
					"float4 read_albedo(uint3 gid,uint thread_index,uint3 threadgroup_position,constant _set0& set0,imageblock<_besl_tile_outputs, imageblock_layout_implicit> tile_block,uint2 output_extent)",
				],
				&[],
				false,
			),
			(
				"tile-deduplicates-shared-slot",
				"previous: descriptor<{ type: InputAttachment, binding: 0, access: read, attachment: 0 }>; lighting: output<vec4f, 0>; main: fn (input: StageInput) -> void { let prev: vec4f = load(previous); write(lighting, input.thread_id, prev + vec4f(1.0, 0.0, 0.0, 0.0)); }",
				ShaderGenerationSettings::tile(16, utils::Extent::square(16)),
				&[
					"struct _besl_tile_outputs{float4 lighting [[color(0)]];};",
					"tile_block.read(ushort2(gid.xy-threadgroup_position.xy*16u)).lighting",
				],
				&["besl_binding_previous"],
				false,
			),
		] {
			check_msl(name, source, &settings, present, absent, should_compile).await;
		}
	}

	#[compio::test]
	async fn ray_tracing_fixtures_lower_to_msl() {
		let builtins = besl::Builtins::new();
		for (name, source, settings, present, absent) in [
			(
				"besl-ray-generation",
				RAY_GENERATION_FIXTURE,
				ShaderGenerationSettings::ray_generation(),
				&[
					"#include <metal_raytracing>",
					"kernel void besl_main(uint3 _besl_launch_index [[thread_position_in_grid]],uint3 _besl_launch_size [[threads_per_grid]],visible_function_table<_besl_closest_hit> _besl_hits [[buffer(14)]],constant PushConstant& push_constant [[buffer(15)]],constant _set0& set0 [[buffer(16)]],constant _set1& set1 [[buffer(17)]]){",
					"const _besl_ray_context _besl_context={&push_constant,{&set0,&set1}};",
					"SurfaceHit shade(Hit hit,uint3 _besl_launch_index,uint3 _besl_launch_size,visible_function_table<_besl_closest_hit> _besl_hits,thread const _besl_ray_context& _besl_context,constant PushConstant& push_constant,constant _set0& set0,constant _set1& set1)",
					"return _besl_invoke(_besl_hits,_besl_context,hit,SurfaceHit{",
					"_besl_trace_occlusion(set0.scene,255,",
				][..],
				&[][..],
			),
			(
				"besl-closest-hit",
				CLOSEST_HIT_FIXTURE,
				ShaderGenerationSettings::closest_hit(),
				&[
					"[[visible]] void besl_main(thread SurfaceHit& _besl_payload,thread const Hit& _besl_hit,thread const _besl_ray_context& _besl_context){",
					"constant _set1& set1=*static_cast<constant _set1*>(_besl_context.sets[1]);",
					"_besl_payload=_besl_closest_hit_main(_besl_payload,_besl_hit,push_constant,set0,set1);",
					"float2 weights=float2(_besl_hit.barycentrics);",
					"(_besl_hit.besl_distance*push_constant.scale)+float3(_besl_hit.direction).z",
					"albedo_of(_besl_hit.geometry_index,_besl_hit,push_constant,set0,set1)",
				],
				&["kernel "],
			),
		] {
			let mut program = link_ray_tracing_fixture(&builtins, source);
			let shader = Generator::new(&mut program).minified(true).generate_program(&settings).expect("Expected ray tracing MSL generation");
			assert_fragments("MSL", name, &shader, present, absent);
			compile_natively(&shader, name).await;
		}
	}

	#[compio::test]
	async fn specialization_branch_compiles_natively() {
		let builtins = besl::Builtins::new();
		let mut root = besl::Program::new(&builtins);
		for (name, ty, id) in [("transparent", "bool", 0), ("fallback", "u32", 1)] {
			let ty = root.get_child(root.root(), ty).unwrap();
			let name = root.intern(name);
			root.add_to_root(besl::Node::specialization(name, ty, id));
		}
		let program = besl::compile_to_besl(
			"Output: struct { values: u32[1] } output: descriptor<{ type: Output, binding: 0, access: read_write }>; main: fn () -> void { when transparent { true => { output.values[0] = 1; } false => { output.values[0] = fallback; } } }",
			root,
		)
		.unwrap();
		check_program(
			"besl-specialization-branch",
			program,
			&ShaderGenerationSettings::compute(utils::Extent::line(1)),
			&["constant bool transparent [[function_constant(0)]];", "constant uint fallback [[function_constant(1)]];"],
			&[],
			true,
		)
		.await;
	}

	#[compio::test]
	async fn each_used_layout_becomes_one_argument_buffer() {
		let builtins = besl::Builtins::new();
		let mut program = link_fixture(&builtins, LAYOUT_SETS);
		let shader = Generator::new(&mut program)
			.minified(true)
			.generate_program(&ShaderGenerationSettings::compute(utils::Extent::line(1)))
			.unwrap();
		assert_fragments(
			"MSL",
			"besl-layout-sets",
			&shader,
			&[
				"struct _set0{const device float* views [[id(0)]];texture2d<float> shadow_map [[id(1)]];sampler shadow_map_sampler [[id(2)]];const device float* meshes [[id(3)]];};",
				"struct _set2{device float* result [[id(0)]];};",
				"constant _set0& set0 [[buffer(16)]],constant _set2& set2 [[buffer(18)]])",
				"constant _set0& set0,constant _set2& set2){return set0.meshes[0];}",
				"set2.result[0]=scale(",
			],
			&["history"],
		);
		compile_natively(&shader, "besl-layout-sets").await;
	}

	#[test]
	fn a_descriptor_set_keeps_the_bindings_its_shader_does_not_reach() {
		let builtins = besl::Builtins::new();
		let mut program = link_fixture(
			&builtins,
			"Payload: struct { value: f32, } Unused: struct { payload: Payload, } unused: descriptor<{ type: Unused, binding: 0, access: read, memory: constant }>; Used: struct { value: u32, } used: descriptor<{ type: Used, binding: 1, access: write, memory: device }>; main: fn () -> void { used.value = 7; }",
		);
		let shader = Generator::new(&mut program)
			.minified(true)
			.generate_program(&ShaderGenerationSettings::compute(utils::Extent::line(1)))
			.unwrap();
		assert_fragments(
			"MSL",
			"full-program-abi",
			&shader,
			&["struct Payload", "constant _unused* unused [[id(0)]];", "device _used* used [[id(1)]];", "set0.used->value=7;"],
			&["set0.unused"],
		);
	}

	#[test]
	fn generating_the_same_program_twice_produces_identical_output() {
		let builtins = besl::Builtins::new();
		let build = || {
			let mut program = link_fixture(&builtins, crate::resources::image::mips::bc7::BC7_ENCODER);
			Generator::new(&mut program).generate_program(&ShaderGenerationSettings::compute(utils::Extent::square(8))).unwrap()
		};
		let first = build();
		for _ in 0..4 {
			assert_eq!(first, build());
		}
	}

	#[test]
	fn metal_argument_ids_cannot_overflow() {
		let builtins = besl::Builtins::new();
		let mut root = besl::Program::new(&builtins);
		let name = root.intern("textures");
		root.add_to_root(besl::Node::binding_array(
			name,
			besl::BindingTypes::CombinedImageSampler { format: String::new(), texels: None, sampler: None },
			0,
			true,
			false,
			u32::MAX as usize,
		));
		let mut program = besl::compile_to_besl("main: fn () -> void { textures; }", root).unwrap();
		assert!(Generator::new(&mut program).generate_program(&ShaderGenerationSettings::compute(utils::Extent::line(1))).is_err());
	}

	#[compio::test]
	async fn vec4f_meshlet_record_keeps_its_52_byte_stride() {
		let builtins = besl::Builtins::new();
		let mut shader = generate(&ShaderGenerationSettings::compute(utils::Extent::line(1)), &mut generator::tests::vec4f_meshlet_binding(&builtins));
		assert_string_contains!(shader, "packed_float4 center_radius;packed_float4 cone_apex_cutoff;");
		shader.push_str("\nstatic_assert(sizeof(Meshlet) == 52, \"Packed Meshlet stride must match the host\");\n");
		compile_natively(&shader, "besl-vec4f-meshlet").await;
	}

	#[compio::test]
	async fn anisotropic_fixed_sampler_arrays_sample_through_one_constexpr_sampler() {
		let builtins = besl::Builtins::new();
		check_program(
			"besl-anisotropic-fixed-sampler-array",
			link_with_sample_grad(&builtins, ANISOTROPIC_FIXED_SAMPLER_ARRAY),
			&ShaderGenerationSettings::compute(utils::Extent::line(1)),
			&[
				"constexpr sampler _besl_textures_sampler(coord::normalized, filter::linear, mip_filter::linear, address::repeat, max_anisotropy(16));",
				"set0.textures[2].sample(_besl_textures_sampler,",
			],
			&[],
			true,
		)
		.await;
	}

	#[test]
	fn subgroup_intrinsics_are_limited_to_compute_stages() {
		let builtins = besl::Builtins::new();
		let mut program = link_fixture(&builtins, "main: fn () -> void { let mask: vec4u = subgroup_ballot(true); mask; }");
		let main = program.get_main().unwrap();
		assert!(Generator::new(&mut program).generate(&ShaderGenerationSettings::vertex(), &main).is_err());
	}

	#[test]
	#[should_panic(expected = "Metal mesh vertex outputs must be written next to `set_mesh_vertex_position`")]
	fn vertex_mesh_output_without_its_position_is_rejected() {
		lower_msl(
			"out_uv: vertex_output<vec2f, 2, 64>; main: fn () -> void { let index: u32 = thread_idx(); out_uv[index] = vec2f(0.0, 1.0); }",
			&ShaderGenerationSettings::mesh(64, 126, utils::Extent::line(128)),
		);
	}

	#[test]
	fn matrix_multiplication_preserves_operand_order_for_msl() {
		let shader = lower_msl(
			"main: fn (projection: mat4f, model: mat4f, position: vec4f) -> vec4f { return projection * model * position; }",
			&ShaderGenerationSettings::vertex(),
		);
		assert_string_contains!(shader, "float4 main(float4x4 projection,float4x4 model,float4 position){return (projection*model)*position;}");
	}

	#[test]
	fn early_fragment_tests_mark_only_the_fragments_that_ask_for_them() {
		let early = lower_msl(FRAGMENT_PIXEL_FRAGMENT, &ShaderGenerationSettings::fragment_with_early_tests());
		assert_string_contains!(early, "[[early_fragment_tests]] fragment ");
		let late = lower_msl(FRAGMENT_PIXEL_FRAGMENT, &ShaderGenerationSettings::fragment());
		assert_string_does_not_contain!(late, "[[early_fragment_tests]] fragment ");
	}
}
