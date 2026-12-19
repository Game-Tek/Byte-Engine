mod generator;

pub use Generator as GLSLTranspiler;
pub use generator::Generator;

#[cfg(test)]
mod tests {
	use super::*;
	use super::super::{assert_fragments, link_fixture, link_ray_tracing_fixture};
	use crate::shader::generator::{self, ShaderGenerationSettings};

	fn generate(settings: &ShaderGenerationSettings, program: &mut besl::Program) -> String {
		let main = program.get_main().expect("Expected fixture main function");
		Generator::new(program).minified(true).generate(settings, &main).expect("Expected GLSL generation")
	}

	fn lower_fixture(source: &str, settings: &ShaderGenerationSettings) -> String {
		let builtins = besl::Builtins::new();
		generate(settings, &mut link_fixture(&builtins, source))
	}

	fn compile(shader: &str, name: &str) {
		#[cfg(target_os = "linux")]
		crate::shader::besl::backends::spirv::SpirvCompiler::new()
			.compile(shader, name)
			.unwrap_or_else(|error| panic!("Expected {name} GLSL to compile to SPIR-V. {error}"));
		#[cfg(not(target_os = "linux"))]
		let _ = (shader, name);
	}

	#[test]
	fn compute_fixtures_lower_to_glsl() {
		use super::super::*;
		let sets = "push_constant._besl_sets[_besl_set0]";
		let body = "besl_binding_bodies.bodies[item]";
		let ids = format!("besl_binding_ids[{sets}.x+0u]");
		let cases: Vec<(&str, &str, Vec<String>, &[&str])> = vec![
			(
				"vector-intrinsics",
				"main: fn () -> void { let toward: vec3f = vec3f(1.0, -2.0, 0.0); let signs: vec3f = sign(toward); let gap: f32 = distance(toward, vec3f(0.0, 0.0, 0.0)); let doubled: vec2f = exp2(vec2f(1.0, 2.0)); let full: f32 = pow(2.0, 3.0); let half: f16 = pow(f16(2.0), f16(3.0)); signs; gap; doubled; full; half; }",
				vec![
					"vec3 signs=sign(toward);".into(),
					"float gap=distance(toward,vec3(0.0,0.0,0.0));".into(),
					"vec2 doubled=exp2(vec2(1.0,2.0));".into(),
				],
				&["pow("],
			),
			(
				"local-named-like-binding",
				"Scene: layer { albedo: descriptor<{ type: Texture2D, binding: 0, access: read }>; } result: descriptor<{ type: StorageImage<rgba16f>, binding: 0, access: write }>; main: fn (input: StageInput, scene: Scene) -> void { let albedo: vec4f = fetch(scene.albedo, input.thread_id); write(result, input.thread_id, albedo * fetch(scene.albedo, input.thread_id).w); }",
				vec![],
				&[],
			),
			(
				"scalar-runtime-arrays",
				SCALAR_RUNTIME_ARRAY_COMPUTE,
				vec![
					"layout(set=0,binding=0,scalar) readonly buffer _positions{vec3 positions[];}besl_binding_positions;".into(),
					"layout(set=0,binding=1,scalar) readonly buffer _indices{uint16_t indices[];}besl_binding_indices;".into(),
					"layout(set=0,binding=2,scalar) readonly buffer _corners{uint8_t corners[];}besl_binding_corners;".into(),
					"layout(set=0,binding=3,scalar) writeonly buffer _results{uint32_t results[];}besl_binding_results;".into(),
				],
				&[],
			),
			(
				"gather-and-unorm-images",
				GATHER_AND_UNORM_IMAGES,
				vec![
					format!("textureGather(sampler2D(besl_binding_depth_texture[{sets}.x+0u],_besl_samplers[{sets}.y+0u]),"),
					format!("textureGather(sampler2DArray(besl_binding_array_depth_texture[{sets}.x+1u],_besl_samplers[{sets}.y+1u]),vec3("),
					"layout(descriptor_heap,descriptor_stride=64,r16) writeonly uniform image2D besl_binding_cells[]".into(),
				],
				&[],
			),
			(
				"read-only-storage-images",
				r#"
				ids: descriptor<{ type: StorageImage<r32ui>, binding: 0, access: read }>;
				layers: descriptor<{ type: StorageImage, binding: 1, access: read, count: 2 }>;
				result: descriptor<{ type: StorageImage, binding: 2, access: write }>;
				main: fn () -> void {
					let coord: vec2u = vec2u(1, 2);
					guard_image_bounds(ids, coord);
					let extent: vec2u = image_size(ids);
					let id: u32 = image_load_u32(ids, coord);
					let color: vec4f = image_load(layers[id % 2], coord);
					write(result, coord, color * f32(extent.x));
				}
				"#,
				vec![
					"layout(descriptor_heap,descriptor_stride=64) uniform utexture2D besl_binding_ids[];".into(),
					"layout(descriptor_heap,descriptor_stride=64) uniform texture2D besl_binding_layers[];".into(),
					"layout(descriptor_heap,descriptor_stride=64) writeonly uniform image2D besl_binding_result[];".into(),
					format!(".x>=uint(textureSize({ids},0).x)"),
					format!("uvec2(textureSize({ids},0))"),
					format!("texelFetch({ids},ivec2(coord),0).x"),
					format!("texelFetch(besl_binding_layers[nonuniformEXT({sets}.x+1u+(id%2))],"),
					format!("imageStore(besl_binding_result[{sets}.x+3u],"),
				],
				&[],
			),
			(
				"reserved-names",
				r#"
				sampler: struct { half: f32, output: u32 }
				Wrapper: struct { value: sampler }
				buffer: descriptor<{ type: sampler, binding: 0, access: read_write }>;
				texture: fn (input: f32, besl_float: f32) -> f32 { let min: f32 = min(input, besl_float); return min; }
				main: fn () -> void {
					let wrapper: Wrapper = Wrapper(sampler(buffer.half, buffer.output));
					let float: f32 = texture(wrapper.value.half, 2.0);
					buffer.half = float; buffer.output = 1;
				}
				"#,
				vec![
					"buffer _buffer{float besl_half;uint32_t besl_output;}besl_binding_buffer;".into(),
					"besl_binding_buffer.besl_half=besl_float;".into(),
					"float besl_texture(float besl_input,float besl_besl_float)".into(),
					"float besl_min=min(besl_input,besl_besl_float);".into(),
					"struct besl_sampler{float besl_half;uint32_t besl_output;};".into(),
					"struct Wrapper{besl_sampler value;};".into(),
					"float besl_float=besl_texture(wrapper.value.besl_half,2.0);".into(),
				],
				&[],
			),
			(
				"layered-descriptors",
				r#"
				nearest_texel: sampler<{ filter: nearest, mip_filter: nearest, address: repeat }>;
				Scene: layer {
					positions: descriptor<{ type: vec2f[], binding: 0, access: read }>;
					albedo: descriptor<{ type: Texture2D, binding: 1, access: read }>;
					tiles: descriptor<{ type: Texture2D, binding: 2, access: read, sampler: nearest_texel }>;
					constants: push_constant { scale: f32 };
				}
				result: descriptor<{ type: StorageImage<rgba16f>, binding: 0, access: write }>;
				main: fn (input: StageInput, scene: Scene) -> void {
					let uv: vec2f = scene.positions[input.thread_id.x];
					write(result, input.thread_id, sample(scene.albedo, uv) * sample(scene.tiles, uv) * scene.constants.scale);
				}
				"#,
				vec![
					"layout(push_constant,scalar)uniform PushConstant{uvec2 _besl_sets[15];layout(offset=128)float scale;}push_constant;".into(),
					"layout(constant_id=1984)const uint _besl_set0=0u;".into(),
					"layout(constant_id=1985)const uint _besl_set1=1u;".into(),
					format!("texture(sampler2D(besl_binding_albedo[{sets}.x+1u],_besl_samplers[{sets}.y+0u]),uv)"),
					format!("texture(sampler2D(besl_binding_tiles[{sets}.x+2u],_besl_samplers[12u]),uv)"),
					"imageStore(besl_binding_result[push_constant._besl_sets[_besl_set1].x+0u],".into(),
				],
				&[],
			),
			(
				"texture-parameter",
				TEXTURE_PARAMETER_SAMPLER,
				vec![
					"layout(descriptor_heap,descriptor_stride=64) uniform texture2DArray _besl_texture2DArray[];".into(),
					"float quad_maximum(uint depth_map,uint depth_map_sampler,vec2 uv,uint32_t layer)".into(),
					"textureGather(sampler2DArray(_besl_texture2DArray[nonuniformEXT(depth_map)],_besl_samplers[nonuniformEXT(depth_map_sampler)]),vec3(uv,float(layer)))".into(),
					"return quad_maximum(depth_map,depth_map_sampler,uv,0);".into(),
					format!("first_layer_maximum({sets}.x+0u,{sets}.y+0u,vec2("),
				],
				&[],
			),
			(
				"subgroup-compute",
				SUBGROUP_COMPUTE,
				[
					"#extension GL_KHR_shader_subgroup_basic:require",
					"#extension GL_KHR_shader_subgroup_ballot:require",
					"#extension GL_KHR_shader_subgroup_shuffle:require",
					"subgroupShuffleXor(float(value),1)",
					"subgroupBallot(uint(gl_LocalInvocationIndex)<4)",
					"subgroupBroadcast(uint(gl_LocalInvocationIndex),leader)",
					"subgroupBallotFindLSB(mask)",
					"subgroupBallotBitCount(remaining)",
					"subgroupBallotExclusiveBitCount(subgroupBallot(value==0))",
				]
				.map(String::from)
				.to_vec(),
				&[],
			),
			(
				"narrow-constants",
				"Result: struct { value: f32 } result: descriptor<{ type: Result, binding: 0, access: write }>; SCALE: const f16 = 0.8281; main: fn () -> void { result.value = f32(SCALE); }",
				vec!["float16_t(0.8281)".into()],
				&[],
			),
			("else-chain", ELSE_CHAIN, vec!["if(n<1){n=2;}else if(n<4){n=3;}else{n=4;}".into()], &[]),
			(
				"grouped-accessor-bases",
				GROUPED_ACCESSOR_BASES,
				vec!["float sum_y=(v+w).y;".into(), "uint32_t picked=(values)[i];".into()],
				&[],
			),
			(
				"branch-values",
				BRANCH_VALUES,
				vec![
					"_besl_value_1=scale;float _besl_value_0;switch(n){".into(),
					"float weight=(_besl_value_1*_besl_value_0);".into(),
					"float _besl_value_2;if(n>1){float lit=(weight*weight);_besl_value_2=lit;}else{_besl_value_2=0.0;}".into(),
				],
				&[],
			),
			(
				"when",
				r#"
				main: fn () -> void {
					let n: u32 = 0; let flag: bool = n < 1; let signed: i32 = 0;
					for (let i: u32 = 0; i < 4; i = i + 1) {
						when i { 0 => n = 1, 1 | 2 => { when flag { true => break, false => continue, } } _ => {} }
					}
					when signed { -2147483648 => n = 2, _ => n = 3, }
				}
				"#,
				vec![
					"{bool besl_when_break_0=false;switch(i){case 0u:{n=1;break;}case 1u:case 2u:{if(flag){besl_when_break_0=true;break;}else{continue;};break;}default:{break;}}if(besl_when_break_0){break;}}".into(),
					"switch(signed){case (-2147483647-1):{n=2;break;}default:{n=3;break;}}".into(),
				],
				&[],
			),
			(
				"prefix-operators-and-if-values",
				PREFIX_OPERATORS_AND_IF_VALUES,
				vec![
					format!("((~{body}.bits)^(flag?1:2))"),
					format!("((-(-{body}.velocity))-(-{body}.velocity))"),
					format!("((!flag)?{body}.weight:float16_t(1.0))"),
				],
				&[],
			),
			(
				"image-atomics",
				IMAGE_ATOMICS,
				vec!["imageAtomicOr(".into(), "imageAtomicMax(".into(), "uvec4(previous_depth))".into()],
				&[],
			),
			(
				"layered-storage-image",
				LAYERED_STORAGE_IMAGE_COMPUTE,
				vec![
					"uniform image2DArray".into(),
					"uniform texture2DArray".into(),
					format!("texelFetch(besl_binding_source[{sets}.x+0u],ivec3(ivec2(uvec2(gl_GlobalInvocationID.xy)),int(face)),0)"),
					format!("imageStore(besl_binding_faces[{sets}.x+1u],ivec3(ivec2(uvec2(gl_GlobalInvocationID.xy)),int(face)),"),
					format!("uvec2(imageSize(besl_binding_faces[{sets}.x+1u]).xy)"),
				],
				&[],
			),
			(
				"volume-storage-image",
				VOLUME_STORAGE_IMAGE_COMPUTE,
				vec![
					"uniform image3D".into(),
					"uniform texture3D".into(),
					format!("texelFetch(besl_binding_source[{sets}.x+0u],ivec3(cell),0)"),
					format!("imageStore(besl_binding_cells[{sets}.x+1u],ivec3(cell),"),
					format!("uvec3(imageSize(besl_binding_cells[{sets}.x+1u]))"),
				],
				&[],
			),
			("find-lsb", FIND_LSB, vec!["uint(findLSB(bits))".into()], &[]),
			(
				"integer-textures",
				INTEGER_TEXTURES,
				[
					"uniform utexture2D",
					"uniform utexture3D",
					"textureLod(usampler2D(",
					"textureLod(usampler3D(",
					"textureGather(usampler2D(",
					"texelFetch(usampler2D(",
					"uint(bitCount(mask))",
					"floatBitsToUint(depth)",
					"uintBitsToFloat(",
				]
				.map(String::from)
				.to_vec(),
				&[],
			),
			(
				"atomic-compare-exchange",
				"shared_keys: workgroup<atomicu32, 8>; main: fn () -> void { let previous: u32 = atomic_compare_exchange(shared_keys[thread_idx()], 4294967295, 7); }",
				vec!["atomicCompSwap(shared_keys[uint(gl_LocalInvocationIndex)],4294967295,7)".into()],
				&[],
			),
			(
				"const-array",
				CONST_ARRAY,
				vec!["const vec3 WEIGHTS = vec3(0.5,0.25,0.125);".into(), "float value=WEIGHTS[1];".into()],
				&[],
			),
			(
				"short-scalar-arrays",
				SHORT_SCALAR_ARRAYS,
				[
					"vec3 scalar_f32()",
					"u16vec3 scalar_u16()",
					"uvec3 scalar_u32()",
					"uvec3 mirror_indices(uvec3 indices)",
					"vec3 floats=scalar_f32();",
					"u16vec3 shorts=scalar_u16();",
					"uvec3 indices=mirror_indices(scalar_u32());",
				]
				.map(String::from)
				.to_vec(),
				&[],
			),
			(
				"dead-locals",
				"expensive: fn() -> f32 { return 42.0; } main: fn() -> void { let x: f32 = expensive(); return; }",
				vec!["void main(){return;}".into()],
				&["expensive", "float x"],
			),
			(
				"modern-half-atomics",
				MODERN_HALF_ATOMICS,
				[
					"shared uint32_t unsigned_value;",
					"shared int32_t signed_value;",
					"atomicAdd(besl_binding_counters.buffer_value,0u)",
					"atomicAdd(unsigned_value,-(",
					"atomicExchange(",
					"atomicMin(",
					"atomicMax(",
					"atomicAnd(",
					"atomicOr(",
					"atomicXor(",
					"atomicCompSwap(",
					"float16_t fused=fma(",
					"f16vec3 fused_vector=fma(",
					"isnan(",
					"isinf(",
					"_besl_is_finite(",
					"_besl_is_normal(",
				]
				.map(String::from)
				.to_vec(),
				&[],
			),
		];

		for (name, source, present, absent) in &cases {
			let shader = lower_fixture(source, &ShaderGenerationSettings::compute(utils::Extent::square(8)));
			assert_fragments("GLSL", name, &shader, present, absent);
			compile(&shader, name);
		}
	}

	#[test]
	fn raster_fixtures_lower_to_glsl() {
		use super::super::*;
		let sets = "push_constant._besl_sets[_besl_set0]";
		let element = |index: &str| {
			format!("sampler2D(besl_binding_textures[nonuniformEXT({sets}.x+1u+({index}))],_besl_samplers[nonuniformEXT({sets}.y+0u+({index}))])")
		};
		let slot = "besl_binding_items.items[index].slot";
		let cases: Vec<(&str, bool, &str, Vec<String>, &[&str])> = vec![
			(
				"runtime-array-texture-layer",
				false,
				RUNTIME_ARRAY_FRAGMENT,
				vec![
					"layout(set=0,binding=1,scalar) readonly buffer _instances{Instance instances[];}besl_binding_instances;".into(),
					"layout(descriptor_heap,descriptor_stride=64) uniform texture2DArray besl_binding_sprites[];".into(),
					"Instance instance=besl_binding_instances.instances[".into(),
					format!("texture(sampler2DArray(besl_binding_sprites[{sets}.x+0u],_besl_samplers[{sets}.y+0u]),vec3("),
					"float(instance.sprite_id)".into(),
				],
				&[],
			),
			(
				"descriptor-array-intrinsics",
				false,
				DESCRIPTOR_ARRAY_FRAGMENT,
				vec![
					format!("uvec2(textureSize({},0))", element(slot)),
					format!("textureLod({},uv,0.0)", element("index+1")),
					format!("texture({},uv)", element(slot)),
				],
				&[],
			),
			(
				"texture-array-layer",
				false,
				TEXTURE_ARRAY_LAYER_FRAGMENT,
				vec![
					"uniform texture2DArray besl_binding_sprite_textures[];".into(),
					"texture(sampler2DArray(besl_binding_sprite_textures[nonuniformEXT(".into(),
					",vec3(_besl_interface_uv,float(_besl_interface_layer)))".into(),
				],
				&[],
			),
			(
				"input-attachments",
				false,
				INPUT_ATTACHMENT_FRAGMENT,
				vec![
					"layout(set=0,binding=0,input_attachment_index=0) uniform subpassInput besl_binding_albedo;".into(),
					"layout(set=0,binding=1,input_attachment_index=1) uniform usubpassInput besl_binding_packed;".into(),
					"return subpassLoad(besl_binding_albedo)*scale;".into(),
					"uvec4(subpassLoad(besl_binding_packed).x,0u,0u,0u).x".into(),
					"uvec2 pixel=uvec2(gl_FragCoord.xy);".into(),
				],
				&["_besl_stage_pixel", "descriptor_heap,descriptor_stride=64) uniform subpassInput"],
			),
			("fragment-pixel", false, FRAGMENT_PIXEL_FRAGMENT, vec!["uvec2(gl_FragCoord.xy)".into()], &[]),
			(
				"fragment-depth-output",
				false,
				FRAGMENT_DEPTH_OUTPUT_FRAGMENT,
				vec!["gl_FragDepth=0.25;".into(), "layout(location=0)out vec4 _besl_output_color;".into()],
				&["out float _besl_output_depth"],
			),
			(
				"bail-out",
				false,
				BAIL_OUT_FRAGMENT,
				vec![
					"if(_besl_interface_uv.x<0.0){discard; return;}".into(),
					"discard; return float(0);".into(),
					"discard; return Shade(vec3(0),float(0));".into(),
				],
				&["?"],
			),
			(
				"primitive-index",
				false,
				PRIMITIVE_INDEX_FRAGMENT,
				vec!["float(uint(gl_PrimitiveID))".into(), "layout(location=0)in vec2 _besl_interface_uv;".into()],
				&["in uint32_t primitive_index"],
			),
			(
				"primitive-fragment-inputs",
				false,
				"main: fn (pipeline_input: interface { instance_index: primitive<u32>, uv: vec2f }) -> output { color: vec4f } { return { color: vec4f(pipeline_input.uv.x, f32(pipeline_input.instance_index), 0.0, 1.0) }; }",
				vec![
					"#extension GL_EXT_mesh_shader:require".into(),
					"layout(location=0)flat perprimitiveEXT in uint32_t _besl_interface_instance_index;".into(),
					"layout(location=1)in vec2 _besl_interface_uv;".into(),
				],
				&[],
			),
			(
				"screen-derivatives",
				false,
				SCREEN_DERIVATIVES_FRAGMENT,
				vec!["dFdx(".into(), "dFdy(".into()],
				&[],
			),
			(
				"structural-position",
				true,
				STRUCTURAL_POSITION_VERTEX,
				vec![
					"invariant gl_Position;".into(),
					"vec4 position=vec4(float(uint(gl_VertexIndex)),0.0,0.0,1.0);".into(),
					"gl_Position=position;".into(),
				],
				&["out vec4 _besl_interface_position"],
			),
			(
				"render-target-array-index",
				true,
				LAYERED_VERTEX,
				vec![
					"#extension GL_ARB_shader_viewport_layer_array:require".into(),
					"gl_Layer=int(layer);".into(),
					"layout(location=0)out vec2 _besl_interface_uv;".into(),
				],
				&["_besl_interface_render_target_array_index"],
			),
			(
				"stage-input-namesakes",
				true,
				STAGE_INPUT_NAMESAKES_VERTEX,
				vec!["uint(gl_VertexIndex)".into(), "uint(gl_InstanceIndex)".into()],
				&["layout(location=254)", "layout(location=255)"],
			),
		];

		for (name, vertex, source, present, absent) in &cases {
			let settings = if *vertex { ShaderGenerationSettings::vertex() } else { ShaderGenerationSettings::fragment() };
			let shader = lower_fixture(source, &settings);
			assert_fragments("GLSL", name, &shader, present, absent);
			compile(&shader, name);
		}
	}

	#[test]
	fn generator_program_fixtures_lower_to_glsl() {
		let b = &besl::Builtins::new();
		let compute1 = ShaderGenerationSettings::compute(utils::Extent::line(1));
		let compute8 = ShaderGenerationSettings::compute(utils::Extent::square(8));
		let vertex = ShaderGenerationSettings::vertex();
		let mesh = ShaderGenerationSettings::mesh(3, 1, utils::Extent::line(32));

		let cases: [(&str, besl::Program<'_>, &ShaderGenerationSettings, &[&str], &[&str], bool); 10] = [
			(
				"bindings",
				generator::tests::bindings(b),
				&vertex,
				&[
					"#extension GL_EXT_descriptor_heap:require",
					"layout(push_constant,scalar)uniform PushConstant{uvec2 _besl_sets[15];}push_constant;",
					"layout(descriptor_heap)uniform sampler _besl_samplers[];",
					"layout(constant_id=1984)const uint _besl_set0=0u;",
					"layout(set=0,binding=0,scalar) buffer _buff{float member;}besl_binding_buff;",
					"layout(descriptor_heap,descriptor_stride=64,r8) writeonly uniform image2D besl_binding_image[];",
					"layout(descriptor_heap,descriptor_stride=64) uniform texture2D besl_binding_texture[];",
					"void main(){besl_binding_buff;besl_binding_image[push_constant._besl_sets[_besl_set0].x+1u];sampler2D(besl_binding_texture[push_constant._besl_sets[_besl_set0].x+2u],_besl_samplers[push_constant._besl_sets[_besl_set0].y+0u]);}",
				],
				&["GL_EXT_shader_explicit_arithmetic_types_float16"],
				false,
			),
			(
				"vec4f-meshlet",
				generator::tests::vec4f_meshlet_binding(b),
				&compute1,
				&["vec4 center_radius;vec4 cone_apex_cutoff;", ",scalar) readonly buffer"],
				&[],
				false,
			),
			(
				"same-named-buffer-members",
				generator::tests::same_named_buffer_member_access(b),
				&compute8,
				&["besl_binding_pixel_mapping.pixel_mapping[0]=besl_binding_meshes.meshes[1];"],
				&[],
				false,
			),
			(
				"specializations",
				generator::tests::specializations(b),
				&vertex,
				&["layout(constant_id=0)const bool enabled=false;layout(constant_id=1)const uint32_t count=0u;layout(constant_id=2)const float scale=0.0;layout(constant_id=4)const float color_x=0.0;layout(constant_id=5)const float color_y=0.0;layout(constant_id=6)const float color_z=0.0;const vec3 color=vec3(color_x,color_y,color_z);void main(){enabled;count;scale;color;}"],
				&[],
				false,
			),
			(
				"cull-unused-functions",
				generator::tests::cull_unused_functions(b),
				&vertex,
				&["void used_by_used(){}void used(){used_by_used();}void main(){used();}"],
				&[],
				false,
			),
			(
				"push-constant",
				generator::tests::push_constant(b),
				&vertex,
				&["layout(push_constant,scalar)uniform PushConstant{uvec2 _besl_sets[15];layout(offset=128)uint32_t material_id;}push_constant;void main(){push_constant;}"],
				&[],
				false,
			),
			(
				"const-variable",
				generator::tests::const_variable(b),
				&vertex,
				&["const float besl_PI = 3.14;", "void main(){besl_PI;}"],
				&[],
				false,
			),
			(
				"vertex-mesh-outputs",
				generator::tests::vertex_and_primitive_mesh_outputs(b),
				&mesh,
				&[
					"layout(location=2)out vec2 out_uv[3];",
					"layout(location=1)perprimitiveEXT out uint32_t out_primitive_index[1];",
					"out_uv[lane]=vec2(float(lane),1.0);",
				],
				&[],
				false,
			),
			(
				"f16-storage",
				generator::tests::mixed_f16_storage_binding(b),
				&compute1,
				&[
					"#extension GL_EXT_shader_explicit_arithmetic_types_float16:require",
					"float16_t scalar;",
					"f16vec2 uv;",
					"f16vec3 normal;",
					"f16vec4 color;",
					"_besl_f16vec2(uv32)",
					"vec2(uv16)",
					"float16_t(0.5)",
					"float(weight16)",
					"float16_t literal=float16_t(0.25);",
					"weight16*float16_t(2.0)",
					"uv16*float16_t(2.0)",
				],
				&["struct vec2f16"],
				false,
			),
			(
				"besl-fetch",
				generator::tests::texel_fetch(b),
				&compute8,
				&["vec4 texel=texelFetch(sampler2D(besl_binding_texture[push_constant._besl_sets[_besl_set0].x+0u],_besl_samplers[push_constant._besl_sets[_besl_set0].y+0u]),ivec2(coord),0);"],
				&[],
				true,
			),
		];

		for (name, mut program, settings, present, absent, should_compile) in cases {
			let shader = generate(settings, &mut program);
			assert_fragments("GLSL", name, &shader, present, absent);
			if should_compile {
				compile(&shader, name);
			}
		}
	}

	#[test]
	fn raster_builtins_are_rejected_outside_their_stage() {
		let builtins = besl::Builtins::new();
		for (source, settings) in [
			("main: fn (input: StageInput) -> interface { position: vec4f } { return { position: vec4f(f32(input.primitive_index), 0.0, 0.0, 1.0) }; }", ShaderGenerationSettings::vertex()),
			("main: fn () -> interface { render_target_array_index: u32 } { let layer: u32 = 1; return { render_target_array_index: layer }; }", ShaderGenerationSettings::fragment()),
			("main: fn (input: StageInput) -> output { color: vec4f } { let color: vec4f = vec4f(f32(input.vertex_index), 0.0, 0.0, 1.0); return { color }; }", ShaderGenerationSettings::fragment()),
			("main: fn (input: StageInput) -> interface { position: vec4f } { return { position: vec4f(f32(input.pixel.x), 0.0, 0.0, 1.0) }; }", ShaderGenerationSettings::vertex()),
		] {
			let mut program = link_fixture(&builtins, source);
			let main = program.get_main().expect("Expected fixture main function");
			Generator::new(&mut program)
				.minified(true)
				.generate(&settings, &main)
				.expect_err("Expected a raster builtin outside its stage to fail generation");
		}
	}

	#[test]
	fn specializations_narrow_to_f16_vectors_at_run_time() {
		let builtins = besl::Builtins::new();
		let mut root = besl::Program::new(&builtins);
		let vec3f = root.get_child(root.root(), "vec3f").unwrap();
		let color_name = root.intern("color");
		root.add_to_root(besl::Node::specialization(color_name, vec3f, 1));
		let mut program = besl::compile_to_besl(
			"Result: struct { value: vec4f16 } result: descriptor<{ type: Result, binding: 0, access: write }>; main: fn () -> void { result.value = vec4f16(vec4f(color.x, color.y, color.z, 1.0)); }",
			root,
		)
		.unwrap();
		let shader = generate(&ShaderGenerationSettings::compute(utils::Extent::line(1)), &mut program);

		#[cfg(target_os = "linux")]
		{
			const OP_SPEC_CONSTANT_OP: u32 = 52;
			const OP_F_CONVERT: u32 = 115;
			let spirv = crate::shader::besl::backends::spirv::SpirvCompiler::new()
				.compile(&shader, "f16-specialization")
				.unwrap_or_else(|error| panic!("Expected the GLSL to compile to SPIR-V. {error}"));
			let words: Vec<u32> = spirv.chunks_exact(4).map(|w| u32::from_le_bytes(w.try_into().unwrap())).collect();
			let mut at = 5;
			while at < words.len() {
				let (count, opcode) = ((words[at] >> 16) as usize, words[at] & 0xffff);
				assert!(!(opcode == OP_SPEC_CONSTANT_OP && words[at + 3] == OP_F_CONVERT));
				at += count.max(1);
			}
		}
		#[cfg(not(target_os = "linux"))]
		let _ = shader;
	}

	#[test]
	fn packed_integer_vector_stage_io_travels_widened_and_flat_only_across_rasterization() {
		let builtins = besl::Builtins::new();
		let mut program = generator::tests::packed_u16_stage_io(&builtins);
		let vertex = generate(&ShaderGenerationSettings::vertex(), &mut program);
		let fragment = generate(&ShaderGenerationSettings::fragment(), &mut program);
		assert_fragments("GLSL", "packed-vertex", &vertex, &["layout(location=0)in uvec2 packed_input;", "layout(location=1)flat out uvec4 packed_output;"], &[]);
		assert_fragments("GLSL", "packed-fragment", &fragment, &["layout(location=0)flat in uvec2 packed_input;", "layout(location=1)out uvec4 packed_output;", "u16vec2(packed_input)"], &[]);
		compile(&vertex, "besl-packed-stage-io-vertex");
		compile(&fragment, "besl-packed-stage-io-fragment");
	}

	#[test]
	fn task_and_mesh_fixtures_lower_to_glsl() {
		use super::super::*;
		let task = ShaderGenerationSettings::task(utils::Extent::line(32), 32);
		let mesh_full = ShaderGenerationSettings::mesh(64, 126, utils::Extent::line(128));
		let mesh_small = ShaderGenerationSettings::mesh(3, 1, utils::Extent::line(32));

		let cases: [(&str, &str, &ShaderGenerationSettings, &[&str], bool); 6] = [
			(
				"mesh-intrinsics",
				"main: fn () -> void { set_mesh_output_counts(4, 2); set_mesh_vertex_position(0, vec4f(1.0, 2.0, 3.0, 1.0)); set_mesh_triangle(0, vec3u(0, 1, 2)); set_mesh_primitive_render_target_array_index(0, 3); }",
				&mesh_full,
				&[
					"SetMeshOutputsEXT(4,2);",
					"out gl_MeshPerVertexEXT{invariant vec4 gl_Position;}gl_MeshVerticesEXT[];",
					"gl_MeshVerticesEXT[0].gl_Position = vec4(1.0,2.0,3.0,1.0);",
					"gl_PrimitiveTriangleIndicesEXT[0] = uvec3(0,1,2);",
					"gl_MeshPrimitivesEXT[0].gl_Layer = int(3);",
				],
				false,
			),
			(
				"besl-task-payload",
				TASK_PAYLOAD_FIXTURE,
				&task,
				&[
					"#pragma shader_stage(task)\n",
					"#extension GL_EXT_mesh_shader:require",
					"layout(local_size_x=32,local_size_y=1,local_size_z=1) in;",
					"struct _BeslTaskPayload{uint32_t visible_meshlets[32];};",
					"taskPayloadSharedEXT _BeslTaskPayload _besl_task_payload;",
					"shared uint32_t visible_count;",
					"uint32_t position=uint(gl_GlobalInvocationID.x);",
					"_besl_task_payload.visible_meshlets[payload_index]=",
					"_besl_task_mesh_count=atomicAdd(visible_count,0u)",
					"void main(){if(gl_LocalInvocationIndex==0u){_besl_task_mesh_count=0u;}barrier();_besl_task_main();barrier();EmitMeshTasksEXT(_besl_task_mesh_count,1u,1u);}",
				],
				true,
			),
			(
				"besl-mesh-payload",
				MESH_PAYLOAD_FIXTURE,
				&mesh_full,
				&[
					"struct _BeslTaskPayload{uint32_t visible_meshlets[32];};",
					"taskPayloadSharedEXT _BeslTaskPayload _besl_task_payload;",
					"uint32_t meshlet_index=_besl_task_payload.visible_meshlets[uint(gl_WorkGroupID.x)];",
					"SetMeshOutputsEXT(3,1);",
				],
				true,
			),
			("mesh-workgroup", MESH_WORKGROUP_FIXTURE, &mesh_full, &["shared uint32_t cached[8];"], false),
			("task-subgroups", TASK_SUBGROUP_FIXTURE, &task, &["subgroupBallot("], false),
			("mesh-subgroups", MESH_SUBGROUP_FIXTURE, &mesh_small, &["subgroupBallotExclusiveBitCount("], false),
		];

		for (name, source, settings, present, should_compile) in cases {
			let shader = lower_fixture(source, settings);
			assert_fragments("GLSL", name, &shader, present, &[]);
			if should_compile {
				compile(&shader, name);
			}
		}
	}

	#[test]
	fn ray_tracing_fixtures_lower_to_glsl() {
		let builtins = besl::Builtins::new();
		use super::super::*;
		let cases: [(&str, &str, ShaderGenerationSettings, &[&str], &[&str]); 3] = [
			(
				"besl-ray-generation",
				RAY_GENERATION_FIXTURE,
				ShaderGenerationSettings::ray_generation(),
				&[
					"#version 460 core\n#pragma shader_stage(raygen)\n",
					"#extension GL_EXT_ray_tracing:require",
					"#extension GL_EXT_ray_query:require",
					"layout(set=0,binding=0) uniform accelerationStructureEXT besl_binding_scene;",
					"struct _besl_call{SurfaceHit payload;Hit hit;};",
					"layout(location=0) callableDataEXT _besl_call _besl_call_data;",
					"executeCallableEXT(hit.record,0)",
					"return _besl_invoke(hit,SurfaceHit(",
					"_besl_trace_occlusion(besl_binding_scene,255,",
					"gl_LaunchIDEXT.x",
					"gl_LaunchSizeEXT.x",
				],
				&[],
			),
			(
				"besl-closest-hit",
				CLOSEST_HIT_FIXTURE,
				ShaderGenerationSettings::closest_hit(),
				&[
					"#pragma shader_stage(callable)",
					"layout(location=0) callableDataInEXT _besl_call _besl_call_data;",
					"_besl_call_data.hit.besl_distance",
					"_besl_call_data.hit.barycentrics",
					"SurfaceHit _besl_closest_hit_main(SurfaceHit payload)",
					"void main(){_besl_call_data.payload=_besl_closest_hit_main(_besl_call_data.payload);}",
				],
				&[],
			),
			(
				"besl-ray-queries",
				RAY_QUERY_COMPUTE_FIXTURE,
				ShaderGenerationSettings::compute(utils::Extent::line(64)),
				&[
					"#version 460 core\n#pragma shader_stage(compute)\n",
					"Hit hit=_besl_intersect(besl_binding_scene,1,origin,",
					"rebuilt.besl_distance",
				],
				&["GL_EXT_ray_tracing"],
			),
		];

		for (name, source, settings, present, absent) in cases {
			let shader = generate(&settings, &mut link_ray_tracing_fixture(&builtins, source));
			assert_fragments("GLSL", name, &shader, present, absent);
			compile(&shader, name);
		}
	}

	#[test]
	fn block_encoder_kernels_lower_to_glsl() {
		use crate::resources::image::mips::{bc5::BC5_ENCODER, bc7::BC7_ENCODER};
		for (name, source) in [("bc5-encoder", BC5_ENCODER), ("bc7-encoder", BC7_ENCODER)] {
			compile(&lower_fixture(source, &ShaderGenerationSettings::compute(utils::Extent::square(8))), name);
		}
	}

	#[test]
	fn early_fragment_tests_mark_only_the_fragments_that_ask_for_them() {
		let early = lower_fixture(super::super::FRAGMENT_PIXEL_FRAGMENT, &ShaderGenerationSettings::fragment_with_early_tests());
		assert_string_contains!(early, "layout(early_fragment_tests) in;");
		let late = lower_fixture(super::super::FRAGMENT_PIXEL_FRAGMENT, &ShaderGenerationSettings::fragment());
		assert_string_does_not_contain!(late, "layout(early_fragment_tests) in;");
	}
}
