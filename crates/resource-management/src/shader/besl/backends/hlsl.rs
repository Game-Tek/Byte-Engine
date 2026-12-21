use std::fmt::Write as _;

use super::{
	IntrinsicRequirements, any_code_node, descriptor_array_element, is_descriptor_array, prepare_shader_requirements,
	ray_tracing_payload_name, runtime_buffer_element, uses_ray_tracing,
};
use crate::shader::generator::{
	NodeEmitter, ShaderFormatting, ShaderGenerationSettings, Stages, emit_statement_block, is_integer_besl_type,
	ordered_shader_nodes,
};

mod analysis;
mod byte_windows;
mod emit;
mod facade;
mod generate;
mod node_emitter;
mod ray_tracing;
mod reserved;

pub(crate) use analysis::*;
pub(crate) use emit::*;
pub use facade::Generator;
pub(crate) use facade::HlslBufferBindingSource;
pub(crate) use generate::*;
pub(crate) use node_emitter::specialization_defines;

pub(crate) use crate::shader::besl::evaluation::hlsl_narrow_element;

/// Replaces fragment varying parameters with the producer's complete signature in register packing order.
pub(crate) fn link_fragment_inputs(
	source: &mut String,
	inputs: &[crate::resources::shading::material::RasterVarying],
	outputs: &[crate::resources::shading::material::RasterVarying],
) {
	const BEGIN: &str = "/*_besl_varying_begin*/";
	const END: &str = "/*_besl_varying_end*/";
	let Some(first) = source.find(BEGIN) else { return };
	while let Some(start) = source.find(BEGIN) {
		let end = start + source[start..].find(END).expect("Generated varying has an end marker.") + END.len();
		source.replace_range(start..end, "");
	}
	let mut outputs: Vec<_> = outputs.iter().collect();
	outputs.sort_by_key(|output| (output.per_primitive, output.location));
	let mut parameters = String::new();
	for output in outputs {
		parameters.push_str(", ");
		if output.per_primitive || is_integer_besl_type(&output.format) {
			parameters.push_str("nointerpolation ");
		}
		let _ = write!(parameters, "{} ", Generator::translate_type(&output.format));
		let input = inputs.iter().find(|input| input.link_name() == output.link_name());
		Generator::identifier(input.map_or(output.name.as_str(), |input| input.name.as_str())).push_to(&mut parameters);
		let _ = write!(parameters, " : TEXCOORD{}", output.location);
	}
	source.insert_str(first, &parameters);
}

/// Returns the array element DX12 can't store as a native structured-buffer element: a narrow element, which
/// [`hlsl_narrow_element`] packs into words, or a `mat4x3f`, which needs row-major packing that a `StructuredBuffer`
/// template argument doesn't carry, so it is wrapped in a struct with one `row_major` member named `value`.
pub(crate) fn hlsl_wrapped_element(element_type: &str) -> Option<&'static str> {
	hlsl_narrow_element(element_type).or((element_type == "mat4x3f").then_some("mat4x3f"))
}

#[cfg(test)]
mod tests {
	use super::*;
	use super::super::{assert_fragments, link_fixture, link_ray_tracing_fixture, link_with_sample_grad};
	use crate::{
		shader::generator::{self, ShaderGenerationSettings},
		types::ShaderTypes,
	};

	fn generate(settings: &ShaderGenerationSettings, program: &mut besl::Program) -> String {
		let main = program.get_main().expect("Expected fixture main function");
		Generator::new(program).minified(true).generate(settings, &main).expect("Expected HLSL generation")
	}

	fn lower_fixture(source: &str, settings: &ShaderGenerationSettings) -> String {
		let builtins = besl::Builtins::new();
		generate(settings, &mut link_fixture(&builtins, source))
	}

	fn compile_dxil(shader: &str, name: &str, stage: ShaderTypes) {
		#[cfg(target_os = "windows")]
		crate::shader::hlsl_shader_compiler::compile_hlsl_source_to_dxil(shader, name, "besl_main", stage)
			.unwrap_or_else(|error| panic!("Expected {name} HLSL to compile to DXIL. {error}"));
		#[cfg(not(target_os = "windows"))]
		let _ = (shader, name, stage);
	}

	#[test]
	fn compute_fixtures_lower_to_hlsl() {
		use super::super::*;
		let cases: &[(&str, &str, &[&str], &[&str])] = &[
			(
				"locals-named-like-bindings",
				"Scene: layer { positions: descriptor<{ type: vec4f[], binding: 0, access: read }>; } result: descriptor<{ type: StorageImage<rgba16f>, binding: 0, access: write }>; main: fn (input: StageInput, scene: Scene) -> void { let positions: vec4f = scene.positions[input.thread_id.x]; write(result, input.thread_id, positions * scene.positions[input.thread_id.y].w); }",
				&[
					"float4 positions=besl_binding_positions[dispatch_thread_id.xy.x];",
					"positions*besl_binding_positions[dispatch_thread_id.xy.y].w",
					"besl_binding_result[dispatch_thread_id.xy]",
				],
				&[],
			),
			(
				"matrix-array-elements",
				"Mesh: struct { model: mat4x3f, } Scene: layer { meshes: descriptor<{ type: Mesh[], binding: 0, access: read }>; previous_models: descriptor<{ type: mat4x3f[], binding: 1, access: read_write }>; } main: fn (input: StageInput, scene: Scene) -> void { scene.previous_models[input.thread_id.x] = scene.meshes[input.thread_id.x].model; }",
				&["besl_binding_previous_models[dispatch_thread_id.xy.x].value=besl_binding_meshes[dispatch_thread_id.xy.x].model;"],
				&[],
			),
			(
				"vector-intrinsics",
				"main: fn () -> void { let toward: vec3f = vec3f(1.0, -2.0, 0.0); let signs: vec3f = sign(toward); let gap: f32 = distance(toward, vec3f(0.0, 0.0, 0.0)); let doubled: vec2f = exp2(vec2f(1.0, 2.0)); let lowest: vec3f = min(abs(toward), floor(toward)); let texel: vec2u = clamp(vec2u(7, 2), vec2u(3, 3), vec2u(5, 5)); let value: f32 = mix(0.0, 1.0, 0.5); let full: f32 = pow(2.0, 3.0); let half: f16 = pow(f16(2.0), f16(3.0)); signs; gap; doubled; lowest; texel; value; full; half; }",
				&[
					"float3 signs=((float3)sign(toward));",
					"float gap=distance(toward,float3(0.0,0.0,0.0));",
					"float2 doubled=exp2(float2(1.0,2.0));",
					"min(abs(toward),floor(toward))",
					"clamp(uint2(7,2),uint2(3,3),uint2(5,5))",
					"float value=lerp(0.0,1.0,0.5);",
				],
				&["pow(", "mix("],
			),
			(
				"prefix-operators-and-if-values",
				PREFIX_OPERATORS_AND_IF_VALUES,
				&[
					"((~besl_binding_bodies[item].bits)^(flag?1:2))",
					"((-(-besl_binding_bodies[item].velocity))-(-besl_binding_bodies[item].velocity))",
					"((!flag)?besl_binding_bodies[item].weight:float16_t(1.0))",
					"mul(besl_binding_frame[0].projection, -besl_binding_bodies[item].color)",
				],
				&[],
			),
			(
				"gather-and-unorm-images",
				GATHER_AND_UNORM_IMAGES,
				&[
					"besl_binding_depth_texture.Gather(besl_binding_depth_texture_sampler, ",
					"besl_binding_array_depth_texture.Gather(besl_binding_array_depth_texture_sampler, float3(",
					"RWTexture2D<unorm float4> besl_binding_cells",
				],
				&[],
			),
			(
				"atomic-evaluation-order",
				r#"
				counter: workgroup<atomicu32>;
				main: fn () -> void {
					let n: u32 = 0;
					when n == 1 { true => { n = 2; } false => when atomic_load(counter) == 0 { true => { n = 3; } false => {} } }
					when thread_idx() == 0 && atomic_add(counter, 1) == 0 { true => { n = 4; } false => {} }
					for (atomic_store(counter, 0); atomic_load(counter) < 4; atomic_store(counter, n)) { n = n + 1; }
				}
				"#,
				&[
					"}else if(_besl_atomic_0()==0){n=3;}",
					"&&(_besl_atomic_1(1)==0)",
					"for(_besl_atomic_2(0);_besl_atomic_3()<4;_besl_atomic_4(n))",
					"void _besl_atomic_2(uint32_t _besl_p0){uint32_t _besl_replaced;InterlockedExchange(counter,_besl_p0,_besl_replaced);}",
					"uint32_t _besl_atomic_1(uint32_t _besl_p0){uint32_t _besl_previous;InterlockedAdd(counter,_besl_p0,_besl_previous);return _besl_previous;}",
				],
				&[],
			),
			(
				"signed-atomic-sub",
				"signed_value: workgroup<atomici32>; main: fn () -> void { let minimum: i32 = 0 - 2147483647 - 1; let previous: i32 = atomic_sub(signed_value, minimum); previous; }",
				&[
					"InterlockedAdd(signed_value,asint(0u-asuint(_besl_p0)),_besl_previous);",
					"int32_t previous=_besl_atomic_0(minimum);",
				],
				&["InterlockedAdd(signed_value,-("],
			),
			(
				"atomic-compare-exchange",
				"shared_keys: workgroup<atomicu32, 8>; main: fn () -> void { let previous: u32 = atomic_compare_exchange(shared_keys[thread_idx()], 4294967295, 7); atomic_compare_exchange(shared_keys[thread_idx()], 7, 9); }",
				&[
					"uint32_t _besl_atomic_0(uint32_t _besl_p0,uint32_t _besl_p1,uint32_t _besl_p2){uint32_t _besl_previous;InterlockedCompareExchange(shared_keys[_besl_p0],_besl_p1,_besl_p2,_besl_previous);return _besl_previous;}",
					"uint32_t previous=_besl_atomic_0(group_thread_index,4294967295,7);",
					"_besl_atomic_1(group_thread_index,7,9);",
				],
				&[],
			),
			(
				"workgroup-matrix-array",
				"cache: workgroup<mat4f, 8>; matrices: descriptor<{ type: mat4f[], binding: 0, access: read }>; results: descriptor<{ type: vec4f[], binding: 1, access: write }>; main: fn () -> void { let slot: u32 = thread_idx() % 8; cache[slot] = matrices[slot]; results[slot] = cache[slot][2]; }",
				&["cache[slot]=besl_binding_matrices[slot];", "transpose(cache[slot])[2]"],
				&[],
			),
			(
				"size-query-expressions",
				r#"
				Shadows: layer { cascades: descriptor<{ type: Texture2DArray, binding: 0, access: read }>; }
				depth: descriptor<{ type: Texture2D, binding: 0, access: read }>;
				result: descriptor<{ type: StorageImage<rgba16f>, binding: 1, access: write }>;
				texel_size: fn (extent: vec2u) -> f32 { return 1.0 / f32(extent.x); }
				main: fn (shadows: Shadows) -> void {
					let layered: vec2u = texture_size(shadows.cascades);
					let spacing: f32 = texel_size(texture_size(depth)) + f32(image_size(result).y);
					let last: vec2u = texture_size(depth) - vec2u(1, 1);
					write(result, last, vec4f(spacing, f32(layered.x), 0.0, 1.0));
				}
				"#,
				&[
					"template<typename T> uint2 _besl_array_texture_size(T texture)",
					"uint2 layered=_besl_array_texture_size(besl_binding_cascades);",
					"texel_size(_besl_texture_size(besl_binding_depth))",
					"_besl_texture_size(besl_binding_result).y",
					"(_besl_texture_size(besl_binding_depth)-uint2(1,1))",
				],
				&[],
			),
			(
				"user-struct-constructors",
				"Pair: struct { left: vec4f, right: vec4f, } main: fn () -> void { let pair: Pair = Pair(vec4f(1.0, 1.0, 1.0, 1.0), vec4f(2.0, 2.0, 2.0, 2.0)); pair; }",
				&["Pair pair=besl_construct_Pair(float4(1.0,1.0,1.0,1.0),float4(2.0,2.0,2.0,2.0));"],
				&["Pair pair=Pair("],
			),
			(
				"local-arrays",
				r#"
				first: fn (values: vec4f[3], count: u32) -> vec4f { let copy: vec4f[3] = values; copy[0] = copy[min(count, 2)]; return copy[0]; }
				main: fn () -> void {
					let positions: vec4f[3] = vec4f[3](vec4f(0.0, 0.0, 0.0, 1.0), vec4f(1.0, 0.0, 0.0, 1.0), vec4f(0.0, 1.0, 0.0, 1.0));
					positions[0] = positions[1];
					first(positions, thread_idx());
				}
				"#,
				&["float4 positions[3]={float4(", "float4 first(float4 values[3],", "float4 copy[3]=values;"],
				&["float4[3]"],
			),
			("else-chain", ELSE_CHAIN, &["if(n<1){n=2;}else if(n<4){n=3;}else{n=4;}"], &[]),
			("grouped-accessor-bases", GROUPED_ACCESSOR_BASES, &["float sum_y=(v+w).y;", "uint32_t picked=(values)[i];"], &[]),
			(
				"branch-values",
				BRANCH_VALUES,
				&[
					"_besl_value_1=scale;float _besl_value_0;switch(n){",
					"float weight=(_besl_value_1*_besl_value_0);",
					"float _besl_value_2;if(n>1){float lit=(weight*weight);_besl_value_2=lit;}else{_besl_value_2=0.0;}",
				],
				&[],
			),
			(
				"match",
				MATCH_IN_LOOP,
				&[
					"{bool besl_when_break_0=false;switch(i){case 0u:{n=1;break;}case 1u:case 2u:{besl_when_break_0=true;break;break;}default:{break;}}if(besl_when_break_0){break;}}",
					"switch(uint(small)){case 65535u:{n=2;break;}default:{n=3;break;}}",
				],
				&[],
			),
			(
				"short-scalar-arrays",
				SHORT_SCALAR_ARRAYS,
				&[
					"float3 scalar_f32()",
					"uint16_t3 scalar_u16()",
					"uint3 scalar_u32()",
					"uint3 mirror_indices(uint3 indices)",
					"float3 floats=scalar_f32();",
					"uint16_t3 shorts=scalar_u16();",
					"uint3 indices=mirror_indices(scalar_u32());",
				],
				&[],
			),
			("find-lsb", FIND_LSB, &["firstbitlow(bits)"], &[]),
			(
				"integer-textures",
				INTEGER_TEXTURES,
				&["Texture2D<uint4>", "Texture3D<uint4>", ".SampleLevel(", ".Gather(", ".Load(", "countbits(mask)", "asuint(depth)", "asfloat("],
				&[],
			),
			("const-array", CONST_ARRAY, &["static const float3 WEIGHTS = float3(0.5,0.25,0.125);", "float value=WEIGHTS[1];"], &[]),
			(
				"image-atomics",
				IMAGE_ATOMICS,
				&["InterlockedOr(besl_binding_flags[", "InterlockedMax(besl_binding_depths[", "] = previous_depth"],
				&[],
			),
			(
				"layered-storage-image",
				LAYERED_STORAGE_IMAGE_COMPUTE,
				&[
					"RWTexture2DArray<float4>",
					"Texture2DArray<float4>",
					"besl_binding_faces[uint3(dispatch_thread_id.xy, face)] = ",
					"besl_binding_source[uint3(dispatch_thread_id.xy, face)]",
					"_besl_array_texture_size(besl_binding_faces)",
					"besl_binding_faces.GetDimensions(_besl_image_size.x, _besl_image_size.y, _besl_image_size.z)",
				],
				&[],
			),
			(
				"volume-storage-image",
				VOLUME_STORAGE_IMAGE_COMPUTE,
				&[
					"RWTexture3D<float4>",
					"Texture3D<float4>",
					"besl_binding_cells[cell] = ",
					"besl_binding_source[cell]",
					"_besl_volume_size(besl_binding_cells)",
				],
				&[],
			),
			(
				"scalar-runtime-arrays",
				SCALAR_RUNTIME_ARRAY_COMPUTE,
				&[
					"static StructuredBuffer<float3> besl_binding_positions = ResourceDescriptorHeap[_besl_sets[0].x];",
					"static StructuredBuffer<uint> besl_binding_indices = ResourceDescriptorHeap[_besl_sets[0].x+1u];",
					"static StructuredBuffer<uint> besl_binding_corners = ResourceDescriptorHeap[_besl_sets[0].x+2u];",
					"static RWStructuredBuffer<uint32_t> besl_binding_results = ResourceDescriptorHeap[_besl_sets[0].x+3u];",
					"((besl_binding_indices[(item) / 2u] >> (((item) % 2u) * 16u)) & 0xffffu)",
					"((besl_binding_corners[(item) / 4u] >> (((item) % 4u) * 8u)) & 0xffu)",
				],
				&[],
			),
			(
				"texture-parameter-sampler",
				TEXTURE_PARAMETER_SAMPLER,
				&[
					"float quad_maximum(Texture2DArray<float4> depth_map,SamplerState depth_map_sampler,float2 uv,uint32_t layer)",
					"quad_maximum(depth_map,depth_map_sampler,uv,0)",
					"depth_map.Gather(depth_map_sampler, float3(",
					"first_layer_maximum(besl_binding_array_depth_texture,besl_binding_array_depth_texture_sampler,",
				],
				&[],
			),
			(
				"layout-sets",
				LAYOUT_SETS,
				&[
					"cbuffer _BeslSets : register(b1, space0) { uint4 _besl_sets[2]; };",
					"static StructuredBuffer<float> besl_binding_meshes = ResourceDescriptorHeap[_besl_sets[0].x+2u];",
					"static RWStructuredBuffer<float> besl_binding_result = ResourceDescriptorHeap[_besl_sets[1].x];",
				],
				&["views", "history"],
			),
			(
				"fixed-samplers",
				FIXED_SAMPLERS,
				&[
					"static SamplerState besl_binding_tiles_sampler = SamplerDescriptorHeap[12u];",
					"static Texture2D<float4> besl_binding_albedo = ResourceDescriptorHeap[_besl_sets[0].x+1u];static SamplerState besl_binding_albedo_sampler = SamplerDescriptorHeap[_besl_sets[0].y];",
				],
				&[],
			),
			(
				"byte-member-windows",
				r#"
				Record: struct { index: u32, ready: bool, visible: bool, mode: u8, layer: u16 }
				records: descriptor<{ type: Record[], binding: 0, access: read_write }>;
				push_constant: push_constant { count: u32, show: bool, level: u8 }
				main: fn () -> void {
					let local: Record = Record(1, true, false, u8(3), u16(4));
					records[0].mode = local.mode; records[1].ready = push_constant.show; records[2].mode = push_constant.level;
				}
				"#,
				&[
					"uint16_t _besl_bytes2;",
					"besl_value._besl_bytes2=uint16_t(((besl_argument__besl_bits1&0xFFu)<<0u)|((besl_argument_mode&0xFFu)<<8u))",
					"((uint(local._besl_bytes2)>>8u)&0xFFu)",
					"besl_binding_records[2]._besl_bytes2=uint16_t((uint(besl_binding_records[2]._besl_bytes2)&255u)|((uint(",
					"besl_binding_records[1]._besl_bytes2=uint16_t((uint(besl_binding_records[1]._besl_bytes2)&65280u)|((uint(",
					"((uint(push_constant._besl_bytes2)>>8u)&0xFFu)",
				],
				&["uint mode;"],
			),
			(
				"subgroup-waves",
				SUBGROUP_COMPUTE,
				&[
					"WaveActiveBallot(group_thread_index<4)",
					"WaveReadLaneAt(group_thread_index,leader)",
					"WaveReadLaneAt(value, WaveGetLaneIndex() ^ mask)",
					"_besl_subgroup_shuffle_xor_f32(float(value),1)",
					"_besl_subgroup_ballot_find_lsb(mask)",
					"_besl_subgroup_ballot_count(remaining)",
					"WavePrefixCountBits(value==0)",
				],
				&[],
			),
			(
				"modern-half-atomic-regression",
				MODERN_HALF_ATOMICS,
				&[
					"// Shader Model 6.9",
					"groupshared uint32_t unsigned_value;",
					"groupshared int32_t signed_value;",
					"InterlockedExchange(",
					"InterlockedAdd(",
					"InterlockedMin(",
					"InterlockedMax(",
					"InterlockedAnd(",
					"InterlockedOr(",
					"InterlockedXor(",
					"InterlockedCompareExchange(",
					"InterlockedAdd(unsigned_value,-(",
					"uint16_t narrowed=uint16_t(7);",
					"float16_t fused=_besl_fma_f16(",
					"float16_t3 fused_vector=_besl_fma_f16(",
					"precise float residual =",
					"isnan(",
					"isinf(",
					"isfinite(",
					"isnormal(",
				],
				&["double", "mad("],
			),
			(
				"vector-access-regression",
				r#"
				main: fn() -> void {
					let vector: vec4f = vec4f(1.0, 2.0, 3.0, 4.0);
					let component: f32 = vector.x; let indexed_component: f32 = vector[1];
					let joints: vec4u16 = vec4u16(0, 1, 2, 3);
					let joint_component: u16 = joints.x; let indexed_joint: u16 = joints[1];
					when component > indexed_component { true => { return; } false => {} }
					when joint_component > indexed_joint { true => { return; } false => {} }
				}
				"#,
				&[
					"float component=besl_vector.x;",
					"float indexed_component=besl_vector[1];",
					"uint16_t joint_component=joints.x;",
					"uint16_t indexed_joint=joints[1];",
				],
				&["vector[x]", "joints[x]"],
			),
			(
				"affine-matrix-semantics-regression",
				r#"
				Results: struct { values: vec4f[4] }
				results: descriptor<{ type: Results, binding: 0, access: write }>;
				extend_vec3f: fn (value: vec3f, w: f32) -> vec4f { return vec4f(value.x, value.y, value.z, w); }
				expand_affine: fn (model: mat4x3f) -> mat4f { return mat4f(extend_vec3f(model[0], 0.0), extend_vec3f(model[1], 0.0), extend_vec3f(model[2], 0.0), extend_vec3f(model[3], 1.0)); }
				transform_affine: fn (model: mat4x3f, position: vec4f) -> vec3f { return model * position; }
				componentwise_affine: fn (left: mat4x3f, right: mat4x3f) -> mat4x3f { return left * right; }
				main: fn () -> void {
					let model: mat4x3f = mat4x3f(vec3f(1.0, 0.0, 0.0), vec3f(0.0, 1.0, 0.0), vec3f(0.0, 0.0, 1.0), vec3f(10.0, 20.0, 30.0));
					let position: vec4f = vec4f(2.0, 3.0, 4.0, 1.0);
					let compact_result: vec3f = transform_affine(model, position);
					let expanded_model: mat4f = expand_affine(model);
					let expanded_result: vec4f = expanded_model * position;
					let componentwise_result: mat4x3f = componentwise_affine(model, model);
					results.values[0] = extend_vec3f(compact_result, 1.0);
					results.values[1] = expanded_result;
					results.values[2] = expanded_model[3];
					results.values[3] = extend_vec3f(componentwise_result[3], 1.0);
				}
				"#,
				&[
					"return mul(position, model);",
					"return transpose(float4x4(extend_vec3f(model[0],0.0),extend_vec3f(model[1],0.0),extend_vec3f(model[2],0.0),extend_vec3f(model[3],1.0)));",
					"float4x3 model=float4x3(float3(1.0,0.0,0.0),float3(0.0,1.0,0.0),float3(0.0,0.0,1.0),float3(10.0,20.0,30.0));",
					"return left*right;",
					"results[2]=transpose(expanded_model)[3];",
					"float4x3 componentwise_result=componentwise_affine(model,model);",
					"model[3]",
				],
				&["mul(model, position)", "mul(left, right)", "return float4x4(extend_vec3f(model[0]", "transpose(model)[3]"],
			),
			(
				"buffered-matrix-column-regression",
				r#"
				Wrapped: struct { matrix: mat4f }
				wrapped: descriptor<{ type: Wrapped, binding: 0, access: read }>;
				Matrices: struct { values: mat4f[2] }
				matrices: descriptor<{ type: Matrices, binding: 1, access: read }>;
				Results: struct { values: vec4f[6] }
				results: descriptor<{ type: Results, binding: 2, access: write }>;
				copy_matrix_columns: fn (matrix: mat4f) -> mat4f { return mat4f(matrix[0], matrix[1], matrix[2], matrix[3]); }
				direct_constructed_column: fn (matrix: mat4f) -> vec4f { return mat4f(matrix[0], matrix[1], matrix[2], matrix[3])[2]; }
				matrix_arithmetic_columns: fn (matrix: mat4f, scale: f32) -> vec4f {
					return (matrix * 2.0)[0] + (matrix + scale)[1] + (matrix / scale)[2] + (scale - matrix)[3] + (matrix % scale)[0];
				}
				main: fn () -> void {
					results.values[0] = wrapped.matrix[1];
					results.values[1] = matrices.values[0][2];
					results.values[2] = (wrapped.matrix + matrices.values[0])[3];
					results.values[3] = copy_matrix_columns(wrapped.matrix)[2];
					results.values[4] = direct_constructed_column(matrices.values[1]);
					results.values[5] = matrix_arithmetic_columns(wrapped.matrix, 2.0);
				}
				"#,
				&[
					"besl_binding_results[0]=transpose(besl_binding_wrapped[0].besl_matrix)[1];",
					"besl_binding_results[1]=transpose(besl_binding_matrices[0])[2];",
					"besl_binding_results[2]=transpose(besl_binding_wrapped[0].besl_matrix+besl_binding_matrices[0])[3];",
					"return transpose(float4x4(transpose(besl_matrix)[0],transpose(besl_matrix)[1],transpose(besl_matrix)[2],transpose(besl_matrix)[3]));",
					"return transpose(transpose(float4x4(transpose(besl_matrix)[0],transpose(besl_matrix)[1],transpose(besl_matrix)[2],transpose(besl_matrix)[3])))[2];",
					"besl_binding_results[3]=transpose(copy_matrix_columns(besl_binding_wrapped[0].besl_matrix))[2];",
					"besl_binding_results[4]=direct_constructed_column(besl_binding_matrices[1]);",
					"transpose(mul(besl_matrix, 2.0))[0]",
					"transpose(besl_matrix+scale)[1]",
					"transpose(besl_matrix/scale)[2]",
					"transpose(scale-besl_matrix)[3]",
					"transpose(besl_matrix%scale)[0]",
				],
				&[],
			),
			(
				"storage-image-intrinsics",
				r#"
				image: descriptor<{ type: StorageImage<r32ui>, binding: 0, access: read_write }>;
				color_image: descriptor<{ type: StorageImage, binding: 1, access: read }>;
				main: fn () -> void {
					let coord: vec2u = vec2u(1, 2);
					guard_image_bounds(image, coord);
					let texel: u32 = image_load_u32(image, coord);
					let color: vec4f = image_load(color_image, coord);
					texel; color;
				}
				"#,
				&[
					"static RWTexture2D<uint> besl_binding_image = ResourceDescriptorHeap[_besl_sets[0].x];",
					"static Texture2D<float4> besl_binding_color_image = ResourceDescriptorHeap[_besl_sets[0].x+1u];",
					"uint2 _besl_image_size;",
					"besl_binding_image.GetDimensions(_besl_image_size.x, _besl_image_size.y);",
					"if (any(coord >= _besl_image_size)) { return; }",
					"uint32_t texel=besl_binding_image[coord];",
					"float4 color=besl_binding_color_image[coord];",
				],
				&["imagecoord", "color_imagecoord", "besl_binding_image[coord].x"],
			),
			(
				"structured-buffers-atomics-and-image-math",
				r#"
				Item: struct { counter_index: u32 }
				ItemData: struct { items: Item[8] }
				CounterBuffer: struct { count: atomicu32[8] }
				item_data: descriptor<{ type: ItemData, binding: 0, access: read }>;
				counter_buffer: descriptor<{ type: CounterBuffer, binding: 1, access: read_write }>;
				index_image: descriptor<{ type: StorageImage<r32ui>, binding: 2, access: read }>;
				output_image: descriptor<{ type: StorageImage<rgba16f>, binding: 3, access: read_write }>;
				main: fn () -> void {
					let coord: vec2u = thread_id();
					let item_index: u32 = image_load_u32(index_image, coord);
					let extent: vec2u = image_size(output_image);
					let noise: f32 = fract(1.25);
					let counter_index: u32 = item_data.items[item_index].counter_index;
					write(output_image, coord, vec4f(1.0, 1.0, 1.0, 1.0));
					atomic_store(counter_buffer.count[counter_index], 2);
					atomic_add(counter_buffer.count[counter_index], 1);
					let previous_count: u32 = atomic_add(counter_buffer.count[counter_index], 1);
					extent; noise; previous_count;
				}
				"#,
				&[
					"[numthreads(8, 8, 1)]void besl_main(",
					"static StructuredBuffer<Item> besl_binding_item_data = ResourceDescriptorHeap[_besl_sets[0].x];",
					"static RWStructuredBuffer<uint32_t> besl_binding_counter_buffer = ResourceDescriptorHeap[_besl_sets[0].x+1u];",
					"uint32_t item_index=besl_binding_index_image[coord];",
					"uint2 extent=_besl_texture_size(besl_binding_output_image);",
					"float noise=frac(1.25);",
					"uint32_t counter_index=besl_binding_item_data[item_index].counter_index;",
					"besl_binding_output_image[coord] = float4(1.0,1.0,1.0,1.0);",
					"InterlockedExchange(besl_binding_counter_buffer[_besl_p0],_besl_p1,_besl_replaced)",
					"InterlockedAdd(besl_binding_counter_buffer[_besl_p0],_besl_p1,_besl_previous);",
					"_besl_atomic_0(counter_index,2);",
					"_besl_atomic_1(counter_index,1);",
					"uint32_t previous_count=_besl_atomic_2(counter_index,1);",
				],
				&[
					"fract(",
					"RWStructuredBuffer<Item> besl_binding_item_data",
					"besl_binding_item_data.items",
					"besl_binding_counter_buffer.count",
					"struct _counter_buffer",
					"besl_binding_index_image[coord].x",
					"_besl_atomic_add",
				],
			),
			(
				"parameter-buffer-and-texture-lod",
				r#"
				depth_texture: descriptor<{ type: Texture2D, binding: 0, access: read }>;
				Parameters: struct { inverse_view_projection: mat4f, sun_direction: vec4f }
				parameters: descriptor<{ type: Parameters, binding: 1, access: read }>;
				main: fn () -> void {
					let uv: vec2f = vec2f(0.5, 0.5);
					let texel: vec4f = texture_lod(depth_texture, uv);
					let projected: vec4f = parameters.inverse_view_projection * texel;
					let sun: vec4f = parameters.sun_direction;
					projected; sun;
				}
				"#,
				&[
					"struct _parameters{float4x4 inverse_view_projection;float4 sun_direction;};",
					"static StructuredBuffer<_parameters> besl_binding_parameters = ResourceDescriptorHeap[_besl_sets[0].x+1u];",
					"float4 texel=besl_binding_depth_texture.SampleLevel(besl_binding_depth_texture_sampler, uv, 0.0);",
					"float4 projected=(mul(besl_binding_parameters[0].inverse_view_projection, texel));",
					"float4 sun=besl_binding_parameters[0].sun_direction;",
				],
				&["cbuffer besl_binding_parameters", "depth_textureuv", "besl_binding_parameters.inverse_view_projection"],
			),
			(
				"push-constants-b0-sets-b1",
				"push_constant: push_constant { material_id: u32 } Values: struct { items: u32[4] } values: descriptor<{ type: Values, binding: 0, access: read }>; main: fn () -> void { push_constant; values; }",
				&[
					"ConstantBuffer<PushConstant> push_constant : register(b0, space0);",
					"cbuffer _BeslSets : register(b1, space0) { uint4 _besl_sets[1]; };",
					"static StructuredBuffer<uint32_t> besl_binding_values = ResourceDescriptorHeap[_besl_sets[0].x];",
				],
				&["vk::push_constant"],
			),
		];

		for (name, source, present, absent) in cases {
			let shader = lower_fixture(source, &ShaderGenerationSettings::compute(utils::Extent::square(8)));
			assert_fragments("HLSL", name, &shader, present, absent);
			compile_dxil(&shader, name, ShaderTypes::Compute);
		}
	}

	#[test]
	fn raster_fixtures_lower_to_hlsl() {
		use super::super::*;
		let cases: &[(&str, ShaderTypes, &str, &[&str], &[&str], Option<(&str, &str)>)] = &[
			(
				"runtime-array-texture-layer",
				ShaderTypes::Fragment,
				RUNTIME_ARRAY_FRAGMENT,
				&[
					"static StructuredBuffer<Instance> besl_binding_instances = ResourceDescriptorHeap[_besl_sets[0].x+1u];",
					"static Texture2DArray<float4> besl_binding_sprites = ResourceDescriptorHeap[_besl_sets[0].x];",
					"Instance instance=besl_binding_instances[",
					"besl_binding_sprites.Sample(besl_binding_sprites_sampler, float3(",
					"float(instance.sprite_id)",
				],
				&[],
				None,
			),
			(
				"descriptor-array-intrinsics",
				ShaderTypes::Fragment,
				DESCRIPTOR_ARRAY_FRAGMENT,
				&[
					"uint2 size=_besl_texture_size(besl_binding_textures[NonUniformResourceIndex(besl_binding_items[index].slot)]);",
					"besl_binding_textures[NonUniformResourceIndex(index+1)].SampleLevel(besl_binding_textures_sampler[NonUniformResourceIndex(index+1)], uv, 0.0)",
					"besl_binding_textures[NonUniformResourceIndex(besl_binding_items[index].slot)].Sample(besl_binding_textures_sampler[NonUniformResourceIndex(besl_binding_items[index].slot)], uv)",
					"besl_binding_textures[NonUniformResourceIndex(index)].Load(int3(",
					"besl_binding_textures[NonUniformResourceIndex(index)].Gather(besl_binding_textures_sampler[NonUniformResourceIndex(index)], uv)",
				],
				&[],
				None,
			),
			(
				"texture-array-layer",
				ShaderTypes::Fragment,
				TEXTURE_ARRAY_LAYER_FRAGMENT,
				&[
					"Texture2DArray<float4> operator[](uint i)",
					"besl_binding_sprite_textures[NonUniformResourceIndex(_besl_interface_texture_index)].Sample(besl_binding_sprite_textures_sampler[NonUniformResourceIndex(_besl_interface_texture_index)], float3(_besl_interface_uv, float(_besl_interface_layer)))",
				],
				&[],
				None,
			),
			(
				"input-attachments",
				ShaderTypes::Fragment,
				INPUT_ATTACHMENT_FRAGMENT,
				&[
					"static Texture2D<float4> besl_binding_albedo = ResourceDescriptorHeap[_besl_sets[0].x];",
					"static Texture2D<uint> besl_binding_packed = ResourceDescriptorHeap[_besl_sets[0].x+1u];",
					"static float4 _besl_fragment_position;",
					"float4 _besl_fragment_position_input : SV_Position",
					"_besl_fragment_position=_besl_fragment_position_input;",
					"return besl_binding_albedo.Load(int3(int2(_besl_fragment_position.xy), 0))*scale;",
					"uint4(besl_binding_packed.Load(int3(int2(_besl_fragment_position.xy), 0)), 0u, 0u, 0u).x",
					"uint2 pixel=uint2(_besl_fragment_position.xy);",
				],
				&["_besl_stage_pixel"],
				None,
			),
			("fragment-pixel", ShaderTypes::Fragment, FRAGMENT_PIXEL_FRAGMENT, &["uint2(_besl_fragment_position.xy)"], &[], None),
			(
				"fragment-depth-output",
				ShaderTypes::Fragment,
				FRAGMENT_DEPTH_OUTPUT_FRAGMENT,
				&["out float _besl_output_depth : SV_Depth", "out float4 _besl_output_color : SV_Target0"],
				&["SV_Target1"],
				None,
			),
			(
				"bail-out",
				ShaderTypes::Fragment,
				BAIL_OUT_FRAGMENT,
				&["discard; return;", "discard; return (float)0;", "discard; return (Shade)0;"],
				&["?"],
				None,
			),
			(
				"primitive-index",
				ShaderTypes::Fragment,
				PRIMITIVE_INDEX_FRAGMENT,
				&["uint32_t _besl_stage_primitive_index : SV_PrimitiveID", "float(_besl_stage_primitive_index)"],
				&["primitive_index : TEXCOORD"],
				Some((": TEXCOORD0", ": SV_PrimitiveID")),
			),
			("screen-derivatives", ShaderTypes::Fragment, SCREEN_DERIVATIVES_FRAGMENT, &["ddx(", "ddy("], &[], None),
			(
				"reserved-names",
				ShaderTypes::Fragment,
				r#"
				BufferData: struct { min: f32 }
				Buffer: descriptor<{ type: BufferData, binding: 0, access: read_write }>;
				half: struct { float3: vec3f, }
				Wrapper: struct { value: half, }
				lerp: fn (sampler: f32) -> f32 { return sampler; }
				texture: descriptor<{ type: Texture2D, binding: 1, access: read }>;
				main: fn () -> void {
					let float4: half = half(vec3f(1.0, 2.0, 3.0));
					let wrapper: Wrapper = Wrapper(float4);
					let mul: f32 = lerp(wrapper.value.float3.x);
					let color: vec4f = sample(texture, vec2f(0.0, 0.0));
					Buffer.min = mul; color;
				}
				"#,
				&[
					"struct besl_half{float3 besl_float3;};",
					"struct Wrapper{besl_half value;};",
					"besl_half besl_construct_half(float3 besl_argument_float3)",
					"besl_value.besl_float3=besl_argument_float3;",
					"float besl_lerp(float besl_sampler){return besl_sampler;}",
					"struct _Buffer{float besl_min;};",
					"static RWStructuredBuffer<_Buffer> besl_binding_Buffer = ResourceDescriptorHeap[_besl_sets[0].x];",
					"static Texture2D<float4> besl_binding_texture = ResourceDescriptorHeap[_besl_sets[0].x+1u];",
					"static SamplerState besl_binding_texture_sampler = SamplerDescriptorHeap[_besl_sets[0].y];",
					"besl_half besl_float4=besl_construct_half(float3(1.0,2.0,3.0));",
					"float besl_mul=besl_lerp(wrapper.value.besl_float3.x);",
					"besl_binding_texture.Sample(besl_binding_texture_sampler, float2(0.0,0.0))",
					"besl_binding_Buffer[0].besl_min=besl_mul;",
					"void besl_main(",
				],
				&[],
				None,
			),
			(
				"structural-position",
				ShaderTypes::Vertex,
				STRUCTURAL_POSITION_VERTEX,
				&[
					"out precise float4 _besl_interface_position : SV_Position",
					"float4 position=float4(float(_besl_stage_vertex_index),0.0,0.0,1.0);",
					"_besl_interface_position=position;",
				],
				&["_besl_interface_position : TEXCOORD"],
				None,
			),
			(
				"render-target-array-index",
				ShaderTypes::Vertex,
				LAYERED_VERTEX,
				&[
					"out uint32_t _besl_interface_render_target_array_index : SV_RenderTargetArrayIndex",
					"_besl_interface_render_target_array_index=layer;",
					"_besl_interface_uv : TEXCOORD0",
				],
				&[
					"_besl_interface_render_target_array_index : TEXCOORD",
					"nointerpolation out uint32_t _besl_interface_render_target_array_index",
				],
				Some((": TEXCOORD0", ": SV_RenderTargetArrayIndex")),
			),
			(
				"stage-input-namesakes",
				ShaderTypes::Vertex,
				STAGE_INPUT_NAMESAKES_VERTEX,
				&[
					"uint32_t _besl_stage_vertex_index : SV_VertexID",
					"uint32_t _besl_stage_instance_index : SV_InstanceID",
					"uint32_t vertex_index=_besl_stage_vertex_index;",
					"uint32_t instance_index=_besl_stage_instance_index;",
				],
				&["vertex_index : TEXCOORD", "instance_index : TEXCOORD"],
				None,
			),
		];

		for (name, stage, source, present, absent, order) in cases {
			let settings = match stage {
				ShaderTypes::Vertex => ShaderGenerationSettings::vertex(),
				_ => ShaderGenerationSettings::fragment(),
			};
			let shader = lower_fixture(source, &settings);
			assert_fragments("HLSL", name, &shader, present, absent);
			if let Some((before, after)) = order {
				assert!(shader.find(before).unwrap() < shader.find(after).unwrap(), "{name}: {shader}");
			}
			compile_dxil(&shader, name, *stage);
		}
	}

	#[test]
	fn generator_program_fixtures_lower_to_hlsl() {
		let b = &besl::Builtins::new();
		let compute1 = ShaderGenerationSettings::compute(utils::Extent::line(1));
		let compute8 = ShaderGenerationSettings::compute(utils::Extent::square(8));
		let vertex = ShaderGenerationSettings::vertex();
		let mesh = ShaderGenerationSettings::mesh(3, 1, utils::Extent::line(32));

		let cases: [(&str, besl::Program<'_>, &ShaderGenerationSettings, &[&str], &[&str], Option<ShaderTypes>); 8] = [
			(
				"bindings",
				generator::tests::bindings(b),
				&vertex,
				&[
					"struct _buff{float member;};",
					"cbuffer _BeslSets : register(b1, space0) { uint4 _besl_sets[1]; };",
					"static RWStructuredBuffer<_buff> besl_binding_buff = ResourceDescriptorHeap[_besl_sets[0].x];",
					"static RWTexture2D<float4> besl_binding_image = ResourceDescriptorHeap[_besl_sets[0].x+1u];",
					"static Texture2D<float4> besl_binding_texture = ResourceDescriptorHeap[_besl_sets[0].x+2u];",
					"static SamplerState besl_binding_texture_sampler = SamplerDescriptorHeap[_besl_sets[0].y];",
					"void besl_main(){besl_binding_buff;besl_binding_image;besl_binding_texture;}",
				],
				&[],
				None,
			),
			(
				"vec4f-meshlet",
				generator::tests::vec4f_meshlet_binding(b),
				&compute1,
				&["float4 center_radius;float4 cone_apex_cutoff;"],
				&[],
				None,
			),
			(
				"vec2u16-array",
				generator::tests::vec2u16_array_binding(b),
				&compute1,
				&["static RWStructuredBuffer<uint16_t2> besl_binding_buff = ResourceDescriptorHeap[_besl_sets[0].x];"],
				&["RWStructuredBuffer<uint2> besl_binding_buff"],
				None,
			),
			(
				"f16-storage",
				generator::tests::mixed_f16_storage_binding(b),
				&compute1,
				&[
					"float16_t scalar;",
					"float16_t2 uv;",
					"float16_t3 normal;",
					"float16_t4 color;",
					"float16_t2(uv32)",
					"float2(uv16)",
					"float16_t(0.5)",
					"float(weight16)",
					"float16_t literal=float16_t(0.25);",
					"weight16*float16_t(2.0)",
					"uv16*float16_t(2.0)",
				],
				&["struct vec2f16"],
				None,
			),
			(
				"vertex-mesh-outputs",
				generator::tests::vertex_and_primitive_mesh_outputs(b),
				&mesh,
				&[
					"struct VertexOutput{precise float4 position : SV_Position;float2 out_uv : TEXCOORD2;};",
					"struct PrimitiveOutput{nointerpolation uint32_t out_primitive_index : TEXCOORD1;};",
					"besl_vertices[lane].out_uv=float2(float(lane),1.0)",
					"besl_primitives[0].out_primitive_index=lane",
				],
				&[],
				None,
			),
			(
				"const-variable",
				generator::tests::const_variable(b),
				&vertex,
				&["static const float besl_PI = 3.14;", "void besl_main(){besl_PI;}"],
				&[],
				None,
			),
			(
				"specializations",
				generator::tests::specializations(b),
				&vertex,
				&[
					"#ifndef SPEC_CONSTANT_0\n#define SPEC_CONSTANT_0 false\n#endif\nstatic const bool enabled=SPEC_CONSTANT_0;",
					"#define SPEC_CONSTANT_1 0u\n#endif\nstatic const uint32_t count=SPEC_CONSTANT_1;",
					"#define SPEC_CONSTANT_2 0.0\n#endif\nstatic const float scale=SPEC_CONSTANT_2;",
					"static const float color_x=SPEC_CONSTANT_4;",
					"static const float color_z=SPEC_CONSTANT_6;",
					"static const float3 color=float3(color_x,color_y,color_z);",
				],
				&["vk::constant_id"],
				None,
			),
			(
				"besl-fetch",
				generator::tests::texel_fetch(b),
				&compute8,
				&["float4 texel=besl_binding_texture.Load(int3(coord, 0));"],
				&[],
				Some(ShaderTypes::Compute),
			),
		];

		for (name, mut program, settings, present, absent, stage) in cases {
			let shader = generate(settings, &mut program);
			assert_fragments("HLSL", name, &shader, present, absent);
			if let Some(stage) = stage {
				compile_dxil(&shader, name, stage);
			}
		}
	}

	#[test]
	fn sample_grad_descriptor_arrays_lower_to_hlsl() {
		let builtins = besl::Builtins::new();
		let compute = ShaderGenerationSettings::compute(utils::Extent::line(1));
		for (name, source, present) in [
			(
				"besl-anisotropic-fixed-sampler-array",
				super::super::ANISOTROPIC_FIXED_SAMPLER_ARRAY,
				&["struct _besl_array_besl_binding_textures_sampler { SamplerState operator[](uint i) { return SamplerDescriptorHeap[46u]; } };"][..],
			),
			(
				"descriptor-array-sample-grad-regression",
				"textures: descriptor<{ type: Texture2D, binding: 0, access: read, count: 4 }>; main: fn () -> void { let color: vec4f = sample_texture_2d_array_grad(textures, 2, vec2f(0.0, 0.0), vec2f(0.0, 0.0), vec2f(0.0, 0.0)); color; }",
				&[
					"struct _besl_array_besl_binding_textures { Texture2D<float4> operator[](uint i) { return ResourceDescriptorHeap[NonUniformResourceIndex(_besl_sets[0].x+i)]; } };static _besl_array_besl_binding_textures besl_binding_textures;",
					"struct _besl_array_besl_binding_textures_sampler { SamplerState operator[](uint i) { return SamplerDescriptorHeap[NonUniformResourceIndex(_besl_sets[0].y+i)]; } };static _besl_array_besl_binding_textures_sampler besl_binding_textures_sampler;",
					"besl_binding_textures[NonUniformResourceIndex(2)].SampleGrad(besl_binding_textures_sampler[NonUniformResourceIndex(2)],float2(0.0,0.0),float2(0.0,0.0),float2(0.0,0.0))",
				],
			),
		] {
			let shader = generate(&compute, &mut link_with_sample_grad(&builtins, source));
			assert_fragments("HLSL", name, &shader, present, &[]);
			compile_dxil(&shader, name, ShaderTypes::Compute);
		}
	}

	#[test]
	fn task_and_mesh_fixtures_lower_to_hlsl() {
		use super::super::*;
		let task = ShaderGenerationSettings::task(utils::Extent::line(32), 32);
		let mesh_small = ShaderGenerationSettings::mesh(3, 1, utils::Extent::line(32));
		let mesh_full = ShaderGenerationSettings::mesh(64, 126, utils::Extent::line(128));

		let cases: [(&str, ShaderTypes, &str, &ShaderGenerationSettings, &[&str], bool); 6] = [
			(
				"task-payload-regression",
				ShaderTypes::Task,
				r#"
				meshlet_indices: task_payload<u32, 32>;
				visible_count: workgroup<atomicu32>;
				main: fn () -> void {
					let lane: u32 = thread_idx();
					when lane == 0 { true => { atomic_store(visible_count, 0); } false => {} }
					workgroup_barrier();
					when thread_position() < 32 { true => { let payload_index: u32 = atomic_add(visible_count, 1); meshlet_indices[payload_index] = thread_position(); } false => {} }
					workgroup_barrier();
					when lane == 0 { true => { set_task_mesh_output_count(atomic_load(visible_count)); } false => {} }
				}
				"#,
				&task,
				&[
					"struct ObjectPayload{uint32_t meshlet_indices[32];};",
					"groupshared uint32_t visible_count;",
					"[numthreads(32, 1, 1)]",
					"groupshared ObjectPayload payload;",
					"groupshared uint32_t besl_payload_meshlet_indices[32];",
					"besl_payload_meshlet_indices[payload_index]=",
					"payload.meshlet_indices[besl_payload_index]=besl_payload_meshlet_indices[besl_payload_index];",
					"InterlockedOr(visible_count,0,_besl_previous)",
					"besl_mesh_output_count = _besl_atomic_",
					"DispatchMesh(besl_mesh_output_count, 1, 1, payload);",
				],
				true,
			),
			(
				"task-early-return",
				ShaderTypes::Task,
				r#"
				meshlet_indices: task_payload<u32, 32>;
				visible_count: workgroup<atomicu32>;
				main: fn () -> void {
					let lane: u32 = thread_idx();
					when thread_position() >= 64 {
						true => { when lane == 0 { true => { set_task_mesh_output_count(0); } false => {} } return; }
						false => {}
					}
					when lane == 0 { true => { atomic_store(visible_count, 1); meshlet_indices[0] = lane; set_task_mesh_output_count(atomic_load(visible_count)); } false => {} }
				}
				"#,
				&task,
				&[
					"void besl_task_body(uint3 dispatch_thread_id,uint3 group_thread_id,uint3 group_id,uint group_thread_index){",
					"besl_task_body(dispatch_thread_id,group_thread_id,group_id,group_thread_index);GroupMemoryBarrierWithGroupSync();for(uint besl_payload_index=group_thread_index;besl_payload_index<32;besl_payload_index+=32){payload.meshlet_indices[besl_payload_index]=besl_payload_meshlet_indices[besl_payload_index];}GroupMemoryBarrierWithGroupSync();DispatchMesh(besl_mesh_output_count, 1, 1, payload);",
				],
				true,
			),
			(
				"mesh-output-regression",
				ShaderTypes::Mesh,
				r#"
				meshlet_indices: task_payload<u32, 32>;
				out_instance_index: output<u32, 0, 1>;
				out_primitive_index: output<u32, 1, 1>;
				main: fn () -> void {
					let lane: u32 = thread_idx();
					let meshlet_index: u32 = meshlet_indices[threadgroup_position()];
					set_mesh_output_counts(3, 1);
					when lane < 3 { true => { set_mesh_vertex_position(lane, vec4f(f32(lane), 0.0, 0.0, 1.0)); } false => {} }
					when lane < 1 {
						true => {
							set_mesh_triangle(0, vec3u(0, 1, 2));
							set_mesh_primitive_render_target_array_index(0, 2);
							out_instance_index[0] = meshlet_index;
							out_primitive_index[0] = meshlet_index;
						}
						false => {}
					}
				}
				"#,
				&mesh_small,
				&[
					"struct ObjectPayload{uint32_t meshlet_indices[32];};",
					"struct VertexOutput{precise float4 position : SV_Position;};",
					"struct PrimitiveOutput{",
					"uint32_t render_target_array_index : SV_RenderTargetArrayIndex;",
					"nointerpolation uint32_t out_instance_index : TEXCOORD0;",
					"nointerpolation uint32_t out_primitive_index : TEXCOORD1;",
					"[outputtopology(\"triangle\")][numthreads(32, 1, 1)]",
					"in payload ObjectPayload payload",
					"SetMeshOutputCounts(3,1);",
					"besl_vertices[lane].position = float4(float(lane),0.0,0.0,1.0)",
					"besl_triangles[0] = uint3(0,1,2)",
					"besl_primitives[0].render_target_array_index = 2",
					"besl_primitives[0].out_instance_index=meshlet_index",
				],
				true,
			),
			("mesh-workgroup", ShaderTypes::Mesh, MESH_WORKGROUP_FIXTURE, &mesh_full, &["groupshared uint32_t cached[8];"], false),
			("task-subgroups", ShaderTypes::Task, TASK_SUBGROUP_FIXTURE, &task, &["WaveActiveBallot("], false),
			("mesh-subgroups", ShaderTypes::Mesh, MESH_SUBGROUP_FIXTURE, &mesh_small, &["WavePrefixCountBits("], false),
		];

		for (name, stage, source, settings, present, should_compile) in cases {
			let shader = lower_fixture(source, settings);
			assert_fragments("HLSL", name, &shader, present, &[]);
			if should_compile {
				compile_dxil(&shader, name, stage);
			}
		}
	}

	#[test]
	fn array_texture_binding_declares_single_hlsl_template_argument() {
		let builtins = besl::Builtins::new();
		let mut root = besl::parse("main: fn () -> void { shadow_map; }").unwrap();
		root.add(vec![besl::parser::Node::binding(
			"shadow_map",
			besl::parser::Node::combined_array_image_sampler(),
			0,
			true,
			false,
		)]);
		let mut program = besl::lex(&builtins, root).unwrap();
		let shader = generate(&ShaderGenerationSettings::compute(utils::Extent::line(1)), &mut program);
		assert_string_contains!(shader, "static Texture2DArray<float4> besl_binding_shadow_map = ResourceDescriptorHeap[_besl_sets[0].x];");
		assert_string_does_not_contain!(shader, "Texture2DArray<float4><float4>");
	}

	#[test]
	fn pixel_inputs_line_up_with_the_vertex_outputs_they_read() {
		let vertex = lower_fixture(
			"main: fn (input: StageInput) -> interface { uv: vec2f, position: vec4f, normal: vec3f } { let position: vec4f = vec4f(f32(input.vertex_index), 0.0, 0.0, 1.0); return { uv: vec2f(0.0, 0.0), position, normal: vec3f(0.0, 0.0, 1.0) }; }",
			&ShaderGenerationSettings::vertex(),
		);
		let pixel = lower_fixture(
			"main: fn (input: interface { uv: vec2f, normal: vec3f }) -> output { color: vec4f } { return { color: vec4f(input.uv.x, input.normal.z, 0.0, 1.0) }; }",
			&ShaderGenerationSettings::fragment(),
		);
		for shader in [&vertex, &pixel] {
			let pos = shader.find(": SV_Position").unwrap();
			let first = shader.find(": TEXCOORD0").unwrap();
			let second = shader.find(": TEXCOORD1").unwrap();
			assert!(pos < first && first < second, "{shader}");
		}
		assert_string_contains!(pixel, "(float4 _besl_fragment_position_input : SV_Position");
		compile_dxil(&vertex, "linked-vertex", ShaderTypes::Vertex);
		compile_dxil(&pixel, "linked-pixel", ShaderTypes::Fragment);
	}

	#[test]
	fn packed_integer_vector_stage_io_uses_nointerpolation_only_across_rasterization() {
		let builtins = besl::Builtins::new();
		let mut program = generator::tests::packed_u16_stage_io(&builtins);
		let vertex = generate(&ShaderGenerationSettings::vertex(), &mut program);
		let fragment = generate(&ShaderGenerationSettings::fragment(), &mut program);
		assert_fragments("HLSL", "packed-vertex", &vertex, &["uint16_t2 packed_input : TEXCOORD0", "nointerpolation out uint16_t4 packed_output : TEXCOORD1"], &["nointerpolation uint16_t2 packed_input"]);
		assert_fragments("HLSL", "packed-fragment", &fragment, &["nointerpolation uint16_t2 packed_input : TEXCOORD0", "out uint16_t4 packed_output : SV_Target1"], &["nointerpolation uint16_t4 packed_output"]);
	}

	#[test]
	fn packed_narrow_buffer_writes_use_atomic_word_updates() {
		let shader = lower_fixture(
			r#"
			Bytes: struct { values: u8[8] }
			bytes: descriptor<{ type: Bytes, binding: 0, access: read_write }>;
			Shorts: struct { values: u16[8] }
			shorts: descriptor<{ type: Shorts, binding: 1, access: read_write }>;
			next_index: fn () -> u32 { return 5; }
			main: fn () -> void { bytes.values[next_index()] = bytes.values[5]; shorts.values[3] = shorts.values[3]; }
			"#,
			&ShaderGenerationSettings::compute(utils::Extent::line(1)),
		);
		assert_fragments(
			"HLSL",
			"packed-narrow-buffer-write-regression",
			&shader,
			&[
				"static RWStructuredBuffer<uint> besl_binding_bytes = ResourceDescriptorHeap[_besl_sets[0].x];",
				"static RWStructuredBuffer<uint> besl_binding_shorts = ResourceDescriptorHeap[_besl_sets[0].x+1u];",
				"besl_binding_bytes[(5) / 4u] >> (((5) % 4u) * 8u)) & 0xffu",
				"besl_binding_shorts[(3) / 2u] >> (((3) % 2u) * 16u)) & 0xffffu",
				"uint besl_packed_index_",
				"uint besl_packed_value_",
				"InterlockedOr(besl_binding_bytes[besl_packed_index_",
				"InterlockedCompareExchange(besl_binding_bytes[besl_packed_index_",
				"InterlockedOr(besl_binding_shorts[besl_packed_index_",
				"InterlockedCompareExchange(besl_binding_shorts[besl_packed_index_",
				"for(;;){uint besl_packed_desired_",
			],
			&[],
		);
		assert_eq!(shader.matches("=next_index();").count(), 1);
		assert!(shader.find("uint besl_packed_value_").unwrap() < shader.find("InterlockedOr(besl_binding_bytes").unwrap());
		compile_dxil(&shader, "packed-narrow-buffer-write-regression", ShaderTypes::Compute);
	}

	#[test]
	fn array_constructors_inside_expressions_call_a_constructor_function() {
		let shader = lower_fixture(
			"sum: fn (values: u32[5]) -> u32 { return values[0] + values[4]; } main: fn () -> void { let total: u32 = sum(u32[5](1, 2, 3, 4, 5)); let values: u32[5] = u32[5](0, 0, 0, 0, 0); values = u32[5](total, 1, 2, 3, 4); }",
			&ShaderGenerationSettings::compute(utils::Extent::line(1)),
		);
		assert_fragments(
			"HLSL",
			"besl-array-constructors",
			&shader,
			&[
				"struct _besl_array_u32_5{uint32_t v[5];};",
				"uint32_t total=sum(_besl_array_u32_5_make(1,2,3,4,5).v);",
				"uint32_t values[5]={0,0,0,0,0};",
				"values=_besl_array_u32_5_make(total,1,2,3,4).v;",
			],
			&[],
		);
		assert_eq!(shader.matches("struct _besl_array_u32_5").count(), 1, "{shader}");
		compile_dxil(&shader, "besl-array-constructors", ShaderTypes::Compute);
	}

	#[test]
	fn ray_tracing_fixtures_lower_to_hlsl() {
		let builtins = besl::Builtins::new();
		use super::super::*;
		let cases: [(&str, ShaderTypes, &str, ShaderGenerationSettings, &[&str], &[&str]); 3] = [
			(
				"besl-ray-generation",
				ShaderTypes::RayGen,
				RAY_GENERATION_FIXTURE,
				ShaderGenerationSettings::ray_generation(),
				&[
					"// #pragma shader_stage(raygeneration)",
					"static RaytracingAccelerationStructure besl_binding_scene = ResourceDescriptorHeap[_besl_sets[0].x];",
					"struct _besl_call{_besl_call_payload payload;Hit hit;};",
					"data.payload=_besl_widen_payload(value);data.hit=hit;CallShader(hit.record,data);return _besl_narrow_payload(data.payload);",
					"RayQuery<RAY_FLAG_FORCE_OPAQUE> query;",
					"query.CommittedInstanceContributionToHitGroupIndex()+query.CommittedGeometryIndex()",
					"return _besl_invoke(hit,",
					"_besl_trace_occlusion(besl_binding_scene,255,",
					"DispatchRaysIndex().x",
					"DispatchRaysDimensions().x",
					"[shader(\"raygeneration\")]void besl_main(){",
				],
				&[],
			),
			(
				"besl-closest-hit",
				ShaderTypes::ClosestHit,
				CLOSEST_HIT_FIXTURE,
				ShaderGenerationSettings::closest_hit(),
				&[
					"// #pragma shader_stage(callable)",
					"static _besl_call _besl_call_data;",
					"_besl_call_data.hit.besl_distance",
					"_besl_call_data.hit.barycentrics",
					"SurfaceHit _besl_closest_hit_main(SurfaceHit besl_payload)",
					"[shader(\"callable\")]void besl_main(inout _besl_call data){_besl_call_data=data;_besl_call_data.payload=_besl_widen_payload(_besl_closest_hit_main(_besl_narrow_payload(_besl_call_data.payload)));data=_besl_call_data;}",
				],
				&[],
			),
			(
				"besl-ray-queries",
				ShaderTypes::Compute,
				RAY_QUERY_COMPUTE_FIXTURE,
				ShaderGenerationSettings::compute(utils::Extent::line(64)),
				&[
					"// #pragma shader_stage(compute)",
					"Hit hit=_besl_intersect(besl_binding_scene,1,origin,",
					"rebuilt.besl_distance",
				],
				&["[shader("],
			),
		];

		for (name, stage, source, settings, present, absent) in cases {
			let shader = generate(&settings, &mut link_ray_tracing_fixture(&builtins, source));
			assert_fragments("HLSL", name, &shader, present, absent);
			if stage == ShaderTypes::ClosestHit {
				assert_eq!(shader.matches("struct Hit{").count(), 1, "{shader}");
			}
			compile_dxil(&shader, name, stage);
		}
	}

	#[test]
	fn call_data_carries_16_bit_payload_members_widened() {
		let prelude = "Shaded: struct { albedo: vec3f16, front_face: u32, emission: vec3f, roughness: f16, } Scene: layer { scene: descriptor<{ type: AccelerationStructure, binding: 0, access: read }>; shaded: descriptor<{ type: Shaded[], binding: 1, access: write }>; }";
		for (name, stage, settings, body) in [
			(
				"besl-16-bit-call-ray-generation",
				ShaderTypes::RayGen,
				ShaderGenerationSettings::ray_generation(),
				"main: fn (input: StageInput, scene: Scene) -> void { let hit: Hit = intersect(scene.scene, 255, vec3f(0.0, 0.0, 0.0), vec3f(0.0, 0.0, 1.0), 0.0, 100.0); scene.shaded[input.launch_index.x] = invoke(hit, Shaded(vec3f16(0.0, 0.0, 0.0), 0, vec3f(0.0, 0.0, 0.0), f16(1.0))); }",
			),
			(
				"besl-16-bit-call-closest-hit",
				ShaderTypes::ClosestHit,
				ShaderGenerationSettings::closest_hit(),
				"main: fn (input: StageInput, payload: Shaded, scene: Scene) -> Shaded { let shaded: Shaded = payload; shaded.albedo = vec3f16(input.hit_barycentrics.x, 0.5, 0.25); shaded.front_face = 1; shaded.roughness = f16(0.5); return shaded; }",
			),
		] {
			let shader = lower_fixture(&format!("{prelude}{body}"), &settings);
			assert_fragments(
				"HLSL",
				name,
				&shader,
				&[
					"struct _besl_call_payload{float3 albedo;uint32_t front_face;float3 emission;float roughness;};",
					"struct _besl_call{_besl_call_payload payload;Hit hit;};",
					"value.albedo=(float16_t3)wire.albedo;",
					"value.roughness=(float16_t)wire.roughness;",
				],
				&[],
			);
			compile_dxil(&shader, name, stage);
		}
	}

	#[test]
	fn block_encoder_kernels_lower_to_hlsl() {
		use crate::resources::image::mips::{bc5::BC5_ENCODER, bc7::BC7_ENCODER};
		for (name, source) in [("bc5-encoder", BC5_ENCODER), ("bc7-encoder", BC7_ENCODER)] {
			compile_dxil(&lower_fixture(source, &ShaderGenerationSettings::compute(utils::Extent::square(8))), name, ShaderTypes::Compute);
		}
	}

	#[test]
	fn specialization_defines_give_each_value_its_define() {
		use crate::resources::shading::material::{SpecializationConstant, SpecializationValue};
		let defines = specialization_defines(&[
			SpecializationConstant { id: 0, value: SpecializationValue::Bool(true) },
			SpecializationConstant { id: 1, value: SpecializationValue::U32(64) },
			SpecializationConstant { id: 2, value: SpecializationValue::F32(1.0f32.to_bits()) },
		]);
		assert_eq!(defines, "#define SPEC_CONSTANT_0 true\n#define SPEC_CONSTANT_1 64u\n#define SPEC_CONSTANT_2 asfloat(0x3f800000u)\n");
	}

	#[test]
	fn early_fragment_tests_mark_only_the_fragments_that_ask_for_them() {
		let early = lower_fixture(super::super::FRAGMENT_PIXEL_FRAGMENT, &ShaderGenerationSettings::fragment_with_early_tests());
		assert_string_contains!(early, "[earlydepthstencil]");
		let late = lower_fixture(super::super::FRAGMENT_PIXEL_FRAGMENT, &ShaderGenerationSettings::fragment());
		assert_string_does_not_contain!(late, "[earlydepthstencil]");
	}
}

pub use Generator as HLSLTranspiler;
