#[cfg(test)]
macro_rules! assert_string_contains {
	($haystack:expr, $needle:expr) => {
		assert!($haystack.contains($needle), "Expected string to contain '{}', got: '{}'", $needle, $haystack);
	};
}

#[cfg(test)]
macro_rules! assert_string_does_not_contain {
	($haystack:expr, $needle:expr) => {
		assert!(!$haystack.contains($needle), "Expected string not to contain '{}', got: '{}'", $needle, $haystack);
	};
}

pub mod glsl;
pub mod hlsl;
pub mod msl;
pub mod platform;
pub mod spirv;
mod stage_rules;
pub mod tile;

pub(crate) use stage_rules::{returns_depth, validate_stage};

#[cfg(test)]
mod fixtures {
	pub(super) fn link_fixture<'a>(builtins: &'a besl::Builtins, source: &str) -> besl::Program<'a> {
		besl::compile_to_besl(source, besl::Program::new(builtins)).expect("Expected fixture source to link")
	}

	pub(super) fn link_ray_tracing_fixture<'a>(builtins: &'a besl::Builtins, source: &str) -> besl::Program<'a> {
		besl::compile_to_besl(&format!("{RAY_TRACING_PRELUDE}{source}"), besl::Program::new(builtins))
			.expect("Expected the ray tracing fixture to link")
	}

	pub(super) fn assert_fragments<S: AsRef<str>>(
		backend: &str,
		name: &str,
		shader: &str,
		present: &[S],
		absent: &[&str],
	) {
		for needle in present {
			let needle = needle.as_ref();
			assert!(
				shader.contains(needle),
				"Expected {name} {backend} to contain '{needle}'. {backend}: '{shader}'"
			);
		}
		for needle in absent {
			assert!(
				!shader.contains(needle),
				"Expected {name} {backend} not to contain '{needle}'. {backend}: '{shader}'"
			);
		}
	}

	pub(super) fn link_with_sample_grad<'a>(builtins: &'a besl::Builtins, source: &str) -> besl::Program<'a> {
		use besl::parser::Node;
		let mut root = besl::parse(source).expect("Expected the fixture source to parse");
		root.add(vec![Node::intrinsic_with_parameters(
			"sample_texture_2d_array_grad",
			vec![
				Node::parameter("texture_array", "Texture2D"),
				Node::parameter("texture_index", "u32"),
				Node::parameter("uv", "vec2f"),
				Node::parameter("uv_derivative_x", "vec2f"),
				Node::parameter("uv_derivative_y", "vec2f"),
			],
			Node::sentence(vec![Node::member_expression("texture_array")]),
			"vec4f",
		)]);
		besl::lex(builtins, root).expect("Expected the fixture source to link")
	}

	pub(super) const RAY_TRACING_PRELUDE: &str = r#"
		SurfaceHit: struct { albedo: vec3f, distance: f32, }
		Scene: layer {
			scene: descriptor<{ type: AccelerationStructure, binding: 0, access: read }>;
			surfaces: descriptor<{ type: SurfaceHit[], binding: 1, access: write }>;
		}
		Materials: layer { albedos: descriptor<{ type: vec4f[], binding: 0, access: read }>; }
		Constants: layer { push_constant: push_constant { scale: f32, } }
	"#;

	pub(super) const RAY_GENERATION_FIXTURE: &str = r#"
		shade: fn (hit: Hit) -> SurfaceHit { return invoke(hit, SurfaceHit(vec3f(0.0, 0.0, 0.0), -1.0)); }
		main: fn (input: StageInput, scene: Scene, materials: Materials, constants: Constants) -> void {
			let origin: vec3f = vec3f(f32(input.launch_index.x) * constants.push_constant.scale, 0.0, 0.0);
			let hit: Hit = intersect(scene.scene, 255, origin, vec3f(0.0, 0.0, 2.0), 0.0, 100.0);
			let surface: SurfaceHit = shade(hit);
			when trace_occlusion(scene.scene, 255, origin, vec3f(0.0, 0.0, 1.0), 0.0, 100.0) {
				true => { surface.distance = surface.distance + f32(input.launch_size.x); }
				false => {}
			}
			scene.surfaces[input.launch_index.x] = surface;
		}
	"#;

	pub(super) const CLOSEST_HIT_FIXTURE: &str = r#"
		albedo_of: fn (materials: Materials, geometry: u32) -> vec3f {
			let albedo: vec4f = materials.albedos[geometry];
			return vec3f(albedo.x, albedo.y, albedo.z) * hit_distance();
		}
		main: fn (input: StageInput, payload: SurfaceHit, scene: Scene, materials: Materials, constants: Constants) -> SurfaceHit {
			let surface: SurfaceHit = payload;
			let weights: vec2f = input.hit_barycentrics;
			surface.albedo = albedo_of(materials, input.hit_geometry_index) + vec3f(weights.x, weights.y, f32(input.hit_primitive_index));
			surface.distance = input.hit_distance * constants.push_constant.scale + input.ray_direction.z;
			return surface;
		}
	"#;

	pub(super) const TASK_PAYLOAD_FIXTURE: &str = r#"
		Meshlets: struct { values: u32[32], }
		meshlets: descriptor<{ type: Meshlets, binding: 0, access: read }>;
		visible_meshlets: task_payload<u32, 32>;
		visible_count: workgroup<atomicu32>;
		push_constant: push_constant { base_meshlet: u32, }
		dispatch_visible_meshlets: fn () -> void {
			let position: u32 = thread_position();
			let lane: u32 = thread_idx();
			when lane == 0 { true => { atomic_store(visible_count, 0); } false => {} }
			workgroup_barrier();
			when position < 32 {
				true => {
					let payload_index: u32 = atomic_add(visible_count, 1);
					visible_meshlets[payload_index] = meshlets.values[push_constant.base_meshlet + position];
				}
				false => {}
			}
			workgroup_barrier();
			when lane == 0 { true => { set_task_mesh_output_count(atomic_load(visible_count)); } false => {} }
		}
		main: fn () -> void { dispatch_visible_meshlets(); }
	"#;

	pub(super) const MESH_PAYLOAD_FIXTURE: &str = r#"
		visible_meshlets: task_payload<u32, 32>;
		out_instance_index: output<u32, 0, 126>;
		out_primitive_index: output<u32, 1, 126>;
		main: fn () -> void {
			let lane: u32 = thread_idx();
			let meshlet_index: u32 = visible_meshlets[threadgroup_position()];
			set_mesh_output_counts(3, 1);
			when lane < 3 { true => { set_mesh_vertex_position(lane, vec4f(f32(lane), 0.0, 0.0, 1.0)); } false => {} }
			when lane < 1 {
				true => {
					set_mesh_triangle(0, vec3u(0, 1, 2));
					out_primitive_index[0] = meshlet_index;
					set_mesh_primitive_render_target_array_index(0, 2);
					out_instance_index[0] = meshlet_index;
				}
				false => {}
			}
		}
	"#;

	pub(super) const RUNTIME_ARRAY_FRAGMENT: &str = r#"
		Instance: struct { position: vec3f, sprite_id: u32 }
		sprites: descriptor<{ type: Texture2DArray, binding: 0, access: read }>;
		instances: descriptor<{ type: Instance[], binding: 1, access: read }>;
		main: fn (input: StageInput, pipeline_input: interface { instance_index: u32, uv: vec2f }) -> output { color: vec4f } {
			let instance: Instance = instances[pipeline_input.instance_index];
			let color: vec4f = sample(sprites, pipeline_input.uv, instance.sprite_id);
			return { color };
		}
	"#;

	pub(super) const SCALAR_RUNTIME_ARRAY_COMPUTE: &str = r#"
		positions: descriptor<{ type: vec3f[], binding: 0, access: read }>;
		indices: descriptor<{ type: u16[], binding: 1, access: read }>;
		corners: descriptor<{ type: u8[], binding: 2, access: read }>;
		results: descriptor<{ type: u32[], binding: 3, access: write }>;
		main: fn (input: StageInput) -> void {
			let item: u32 = input.thread_id.x;
			let index: u32 = u32(indices[item]) + u32(corners[item]);
			let position: vec3f = positions[index];
			results[item] = u32(position.x);
		}
	"#;

	pub(super) const STRUCTURAL_POSITION_VERTEX: &str = r#"
		main: fn (input: StageInput) -> interface { position: vec4f, uv: vec2f } {
			let position: vec4f = vec4f(f32(input.vertex_index), 0.0, 0.0, 1.0);
			let uv: vec2f = vec2f(0.0, 0.0);
			return { position, uv };
		}
	"#;

	pub(super) const LAYERED_VERTEX: &str = r#"
		main: fn (input: StageInput) -> interface { position: vec4f, render_target_array_index: u32, uv: vec2f } {
			let position: vec4f = vec4f(0.0, 0.0, 0.0, 1.0);
			let layer: u32 = input.instance_index;
			let uv: vec2f = vec2f(0.0, 0.0);
			return { position, render_target_array_index: layer, uv };
		}
	"#;

	pub(super) const BAIL_OUT_FRAGMENT: &str = r#"
		Shade: struct { color: vec3f, alpha: f32 }
		shade_or_bail: fn (uv: vec2f) -> Shade | () {
			when uv.y > 1.0 { true => { return (); } false => {} }
			return Shade(vec3f(uv.x, uv.y, 0.0), 1.0);
		}
		coverage: fn (opacity: f32) -> f32 | () {
			when opacity < 0.5 { true => { return (); } false => {} }
			return opacity;
		}
		cutoff: fn (opacity: f32) -> void | () {
			when opacity < 0.25 { true => { return (); } false => {} }
		}
		main: fn (pipeline_input: interface { uv: vec2f }) -> output { color: vec4f } | () {
			when pipeline_input.uv.x < 0.0 { true => { return (); } false => {} }
			cutoff(pipeline_input.uv.y)?;
			let opacity: f32 = coverage(pipeline_input.uv.x)?;
			let shade: Shade = shade_or_bail(pipeline_input.uv)?;
			return { color: vec4f(shade.color.x, shade.color.y, shade.color.z, opacity * shade.alpha) };
		}
	"#;

	pub(super) const PRIMITIVE_INDEX_FRAGMENT: &str = r#"
		main: fn (input: StageInput, pipeline_input: interface { uv: vec2f }) -> output { color: vec4f } {
			let color: vec4f = vec4f(pipeline_input.uv.x, pipeline_input.uv.y, f32(input.primitive_index), 1.0);
			return { color };
		}
	"#;

	pub(super) const INPUT_ATTACHMENT_FRAGMENT: &str = r#"
		albedo: descriptor<{ type: InputAttachment, binding: 0, access: read, attachment: 0 }>;
		packed: descriptor<{ type: InputAttachment<r32ui>, binding: 1, access: read, attachment: 1 }>;
		shade: fn (scale: f32) -> vec4f { return load(albedo) * scale; }
		main: fn (input: StageInput) -> output { color: vec4f } {
			let pixel: vec2u = input.pixel;
			let id: u32 = load(packed).x;
			let color: vec4f = shade(0.5) + vec4f(f32(pixel.x), f32(pixel.y), f32(id), 0.0);
			return { color };
		}
	"#;

	pub(super) const INPUT_ATTACHMENT_NAMESAKES_FRAGMENT: &str = r#"
		albedo: descriptor<{ type: InputAttachment, binding: 0, access: read, attachment: 0 }>;
		packed: descriptor<{ type: InputAttachment<r32ui>, binding: 1, access: read, attachment: 1 }>;
		shade: fn (packed: u32) -> vec4f { return load(albedo) * f32(packed); }
		main: fn (input: StageInput) -> output { color: vec4f } {
			let id: u32 = load(packed).x;
			return { color: shade(id) };
		}
	"#;

	pub(super) const FRAGMENT_PIXEL_FRAGMENT: &str = r#"
		main: fn (input: StageInput) -> output { color: vec4f } {
			let pixel: vec2u = input.thread_id;
			return { color: vec4f(f32(pixel.x), f32(pixel.y), 0.0, 1.0) };
		}
	"#;

	pub(super) const FRAGMENT_DEPTH_OUTPUT_FRAGMENT: &str = r#"
		main: fn (input: StageInput) -> output { depth: f32, color: vec4f } {
			return { depth: 0.25, color: vec4f(1.0, 0.0, 0.0, 1.0) };
		}
	"#;

	pub(super) const LAYERED_STORAGE_IMAGE_COMPUTE: &str = r#"
		source: descriptor<{ type: StorageImageArray<rgba16f>, binding: 0, access: read }>;
		faces: descriptor<{ type: StorageImageArray<rgba16f>, binding: 1, access: write }>;
		main: fn (input: StageInput) -> void {
			let face: u32 = input.thread_layer;
			guard_image_bounds(faces[face], input.thread_id);
			let extent: vec2u = image_size(faces[face]);
			let texel: vec4f = image_load(source[face], input.thread_id);
			write(faces[face], input.thread_id, texel * f32(extent.x));
		}
	"#;

	pub(super) const VOLUME_STORAGE_IMAGE_COMPUTE: &str = r#"
		source: descriptor<{ type: StorageImage3D<rgba16f>, binding: 0, access: read }>;
		cells: descriptor<{ type: StorageImage3D<rgba16f>, binding: 1, access: write }>;
		main: fn (input: StageInput) -> void {
			let cell: vec3u = vec3u(input.thread_id.x, input.thread_id.y, input.thread_layer);
			let extent: vec3u = image_size(cells);
			let texel: vec4f = image_load(source, cell);
			write(cells, cell, texel * f32(extent.z));
		}
	"#;

	pub(super) const DESCRIPTOR_ARRAY_FRAGMENT: &str = r#"
		Item: struct { slot: u32 }
		items: descriptor<{ type: Item[], binding: 0, access: read }>;
		textures: descriptor<{ type: Texture2D, binding: 1, access: read, count: 4 }>;
		shade: fn (index: u32, uv: vec2f) -> vec4f {
			let size: vec2u = texture_size(textures[items[index].slot]);
			let lod: vec4f = texture_lod(textures[index + 1], uv);
			let nested: vec4f = sample(textures[items[index].slot], uv);
			let texel: vec4f = fetch(textures[index], vec2u(0, 0));
			let quad: vec4f = gather(textures[index], uv);
			return (lod + nested + texel + quad) * f32(size.x);
		}
		main: fn (input: StageInput, pipeline_input: interface { index: u32, uv: vec2f }) -> output { color: vec4f } {
			let color: vec4f = shade(pipeline_input.index, pipeline_input.uv);
			return { color };
		}
	"#;

	pub(super) const TEXTURE_ARRAY_LAYER_FRAGMENT: &str = r#"
		SpriteTextures: layer { sprite_textures: descriptor<{ type: Texture2DArray, binding: 0, access: read, count: 8 }>; }
		main: fn (input: StageInput, sprite_textures: SpriteTextures, pipeline_input: interface { texture_index: u32, layer: u32, uv: vec2f }) -> output { color: vec4f } {
			let color: vec4f = sample(sprite_textures.sprite_textures[pipeline_input.texture_index], pipeline_input.uv, pipeline_input.layer);
			return { color };
		}
	"#;

	pub(super) const SUBGROUP_COMPUTE: &str = r#"
		main: fn () -> void {
			let mask: vec4u = subgroup_ballot(thread_idx() < 4);
			let leader: u32 = subgroup_ballot_find_lsb(mask);
			let value: u32 = subgroup_broadcast_u32(thread_idx(), leader);
			let neighbor: f32 = subgroup_shuffle_xor_f32(f32(value), 1);
			let remaining: vec4u = subgroup_ballot_and_not(mask, subgroup_ballot(value == 0));
			when subgroup_ballot_any(remaining) {
				true => {
					let count: u32 = subgroup_ballot_count(remaining) + subgroup_exclusive_count(value == 0);
					count; neighbor;
				}
				false => {}
			}
		}
	"#;

	pub(super) const IMAGE_ATOMICS: &str = r#"
		flags: descriptor<{ type: StorageImage<r32ui>, binding: 0, access: read_write }>;
		depths: descriptor<{ type: StorageImage<r32ui>, binding: 1, access: read_write }>;
		main: fn () -> void {
			let coord: vec2u = thread_id();
			let previous_flags: u32 = image_atomic_or(flags, coord, 4);
			let previous_depth: u32 = image_atomic_max(depths, coord, previous_flags + 1);
			write_u32(flags, coord, previous_depth);
		}
	"#;

	pub(super) const STAGE_INPUT_NAMESAKES_VERTEX: &str = r#"
		invocation_sum: fn (vertex_index: u32, instance_index: u32) -> u32 { return vertex_index + instance_index; }
		main: fn (input: StageInput) -> interface { position: vec4f, value: u32 } {
			let vertex_index: u32 = input.vertex_index;
			let instance_index: u32 = input.instance_index;
			let position: vec4f = vec4f(f32(vertex_index), 0.0, 0.0, 1.0);
			return { position, value: invocation_sum(vertex_index, instance_index) };
		}
	"#;

	pub(super) const SHORT_SCALAR_ARRAYS: &str = r#"
		scalar_f32: fn () -> f32[3] { return f32[3](0.5, 0.25, 0.125); }
		scalar_u16: fn () -> u16[3] { return u16[3](1, 2, 3); }
		scalar_u32: fn () -> u32[3] { return u32[3](4, 5, 6); }
		mirror_indices: fn (indices: u32[3]) -> u32[3] { return indices; }
		main: fn () -> void {
			let floats: f32[3] = scalar_f32();
			let shorts: u16[3] = scalar_u16();
			let indices: u32[3] = mirror_indices(scalar_u32());
			let sum: f32 = floats[1] + f32(u32(shorts[1])) + f32(indices[1]);
			sum;
		}
	"#;

	pub(super) const ELSE_CHAIN: &str = r#"
		main: fn () -> void {
			let n: u32 = 0;
			when n < 1 { true => { n = 2; } false => when n < 4 { true => { n = 3; } false => { n = 4; } } }
		}
	"#;

	pub(super) const FIND_LSB: &str = "main: fn () -> void { let bits: u32 = 40; let lowest: u32 = find_lsb(bits); lowest; }";

	pub(super) const INTEGER_TEXTURES: &str = r#"
		masks_texels: sampler<{ filter: nearest, mip_filter: nearest }>;
		packed: descriptor<{ type: Texture2D<r32ui>, binding: 0, access: read }>;
		masks: descriptor<{ type: Texture3D<r16ui>, binding: 1, access: read, sampler: masks_texels }>;
		result: descriptor<{ type: StorageImage<r32ui>, binding: 2, access: write }>;
		main: fn () -> void {
			let coord: vec2u = thread_id();
			let uv: vec2f = vec2f(0.5, 0.5);
			let texel: vec4u = texture_lod(packed, uv, 1.0);
			let depth: f32 = uint_bits_to_float(texel.x & ~1023);
			let mask: u32 = texture_lod(masks, vec3f(uv.x, uv.y, depth)).x;
			let quad: vec4u = gather(packed, uv);
			let first: vec4u = fetch(packed, coord);
			write_u32(result, coord, bit_count(mask) + quad.x + first.x + float_bits_to_uint(depth));
		}
	"#;

	pub(super) const CONST_ARRAY: &str = "WEIGHTS: const f32[3] = f32[3](0.5, 0.25, 0.125); main: fn () -> void { let value: f32 = WEIGHTS[1]; value; }";

	pub(super) const GROUPED_ACCESSOR_BASES: &str = r#"
		main: fn () -> void {
			let v: vec2f = vec2f(1.0, 2.0);
			let w: vec2f = vec2f(3.0, 4.0);
			let sum_y: f32 = (v + w).y;
			let values: u32[2] = u32[2](1, 2);
			let i: u32 = 1;
			let picked: u32 = (values)[i];
			sum_y; picked;
		}
	"#;

	pub(super) const BRANCH_VALUES: &str = r#"
		main: fn () -> void {
			let n: u32 = 3;
			let scale: f32 = 2.0;
			let weight: f32 = scale * when n {
				0 => 0.5,
				1 | 2 => { let half_scale: f32 = scale * 0.5; half_scale + 1.0 }
				_ => 1.0,
			};
			let shade: f32 = when n > 1 { true => { let lit: f32 = weight * weight; lit } false => { 0.0 } };
			shade;
		}
	"#;

	pub(super) const MATCH_IN_LOOP: &str = r#"
		main: fn () -> void {
			let n: u32 = 0;
			let small: u16 = u16(n);
			for (let i: u32 = 0; i < 4; i = i + 1) { when i { 0 => n = 1, 1 | 2 => break, _ => {} } }
			when small { 65535 => n = 2, _ => n = 3, }
		}
	"#;

	pub(super) const PREFIX_OPERATORS_AND_IF_VALUES: &str = r#"
		Body: struct { velocity: vec3f, color: vec4f, bits: u32, weight: f16 }
		Frame: struct { projection: mat4f }
		bodies: descriptor<{ type: Body[], binding: 0, access: read_write }>;
		frame: descriptor<{ type: Frame, binding: 1, access: read }>;
		main: fn (input: StageInput) -> void {
			let item: u32 = input.thread_id.x;
			let flag: bool = bodies[item].bits > 3;
			bodies[item].bits = ~bodies[item].bits ^ (when flag { true => { 1 } false => { 2 } });
			bodies[item].velocity = - -bodies[item].velocity - -bodies[item].velocity;
			bodies[item].weight = when !flag { true => { bodies[item].weight } false => { 1.0 } };
			bodies[item].color = frame.projection * -bodies[item].color + frame.projection * (when flag { true => { bodies[item].color } false => { bodies[item].color } });
		}
	"#;

	pub(super) const TEXTURE_PARAMETER_SAMPLER: &str = r#"
		array_depth_texture: descriptor<{ type: Texture2DArray, binding: 0, access: read }>;
		quad_maximum: fn (depth_map: ArrayTexture2D, uv: vec2f, layer: u32) -> f32 {
			let quad: vec4f = gather(depth_map, uv, layer);
			return max(max(quad.x, quad.y), max(quad.z, quad.w));
		}
		first_layer_maximum: fn (depth_map: ArrayTexture2D, uv: vec2f) -> f32 { return quad_maximum(depth_map, uv, 0); }
		main: fn () -> void { first_layer_maximum(array_depth_texture, vec2f(0.5, 0.5)); }
	"#;

	pub(super) const GATHER_AND_UNORM_IMAGES: &str = r#"
		depth_texture: descriptor<{ type: Texture2D, binding: 0, access: read }>;
		array_depth_texture: descriptor<{ type: Texture2DArray, binding: 1, access: read }>;
		cells: descriptor<{ type: StorageImage<r16>, binding: 2, access: write }>;
		main: fn () -> void {
			let quad: vec4f = gather(depth_texture, vec2f(0.5, 0.5));
			let layer_quad: vec4f = gather(array_depth_texture, vec2f(0.5, 0.5), 1);
			write(cells, vec2u(0, 0), quad + layer_quad);
		}
	"#;

	pub(super) const FIXED_SAMPLERS: &str = r#"
		nearest_texel: sampler<{ filter: nearest, mip_filter: nearest, address: repeat }>;
		tiles: descriptor<{ type: Texture2D, binding: 0, access: read, sampler: nearest_texel }>;
		albedo: descriptor<{ type: Texture2D, binding: 1, access: read }>;
		result: descriptor<{ type: f32[], binding: 2, access: write }>;
		main: fn () -> void { result[0] = texture_lod(tiles, vec2f(0.5, 0.5), 1.0).x + texture_lod(albedo, vec2f(0.5, 0.5), 0.0).x; }
	"#;

	pub(super) const ANISOTROPIC_FIXED_SAMPLER_ARRAY: &str = r#"
		grazing: sampler<{ address: repeat, anisotropy: 16 }>;
		result: descriptor<{ type: f32[], binding: 0, access: write }>;
		textures: descriptor<{ type: Texture2D, binding: 1, access: read, count: 4, sampler: grazing }>;
		main: fn () -> void { result[0] = sample_texture_2d_array_grad(textures, 2, vec2f(0.5, 0.5), vec2f(0.0, 0.0), vec2f(0.0, 0.0)).x; }
	"#;

	pub(super) const RAY_QUERY_COMPUTE_FIXTURE: &str = r#"
		main: fn (input: StageInput, scene: Scene) -> void {
			let origin: vec3f = vec3f(f32(input.thread_id.x), 0.0, 0.0);
			let hit: Hit = intersect(scene.scene, 1, origin, vec3f(0.0, 0.0, 1.0), 0.0, 10.0);
			let rebuilt: Hit = Hit(hit.record, hit.distance, 0, 0, 0, vec2f(0.0, 0.0), origin, vec3f(0.0, 0.0, 1.0));
			let surface: SurfaceHit = SurfaceHit(vec3f(rebuilt.barycentrics.x, 0.0, 0.0), rebuilt.distance);
			when trace_occlusion(scene.scene, 255, origin, vec3f(0.0, 0.0, 1.0), 0.0, 10.0) { true => { surface.distance = 0.0; } false => {} }
			scene.surfaces[input.thread_id.x] = surface;
		}
	"#;

	pub(super) const MODERN_HALF_ATOMICS: &str = r#"
		Counters: struct { buffer_value: atomicu32, }
		counters: descriptor<{ type: Counters, binding: 0, access: read_write }>;
		unsigned_value: workgroup<atomicu32>;
		signed_value: workgroup<atomici32>;
		main: fn () -> void {
			let signed_one: i32 = 1;
			let signed_two: i32 = 2;
			atomic_store(unsigned_value, 1);
			atomic_load(counters.buffer_value);
			atomic_load(unsigned_value);
			atomic_exchange(unsigned_value, 2);
			atomic_add(unsigned_value, 1);
			atomic_sub(unsigned_value, 1);
			atomic_min(unsigned_value, 1);
			atomic_max(unsigned_value, 2);
			atomic_and(unsigned_value, 3);
			atomic_or(unsigned_value, 4);
			atomic_xor(unsigned_value, 5);
			atomic_compare_exchange(unsigned_value, 1, 2);
			atomic_store(signed_value, signed_one);
			atomic_min(signed_value, signed_one);
			atomic_max(signed_value, signed_two);
			let narrowed: u16 = u16(7);
			let zero: f16 = f16(0.0);
			let one: f16 = f16(1.0);
			let fused: f16 = fma(one, one, one);
			let fused_vector: vec3f16 = fma(vec3f16(one, one, one), vec3f16(one, one, one), vec3f16(one, one, one));
			when is_nan(zero / zero) || is_infinite(one / zero) || is_finite(fused) || is_normal(fused_vector.x) {
				true => { atomic_store(unsigned_value, u32(narrowed)); }
				false => {}
			}
		}
	"#;

	pub(super) const LAYOUT_SETS: &str = "Scene: layer { views: descriptor<{ type: f32[], binding: 0, access: read }>; shadow_map: descriptor<{ type: Texture2D, binding: 1, access: read }>; meshes: descriptor<{ type: f32[], binding: 2, access: read }>; } History: layer { history: descriptor<{ type: Texture2D, binding: 0, access: read }>; } result: descriptor<{ type: f32[], binding: 0, access: write }>; scale: fn (scene: Scene) -> f32 { return scene.meshes[0]; } main: fn (scene: Scene, history: History) -> void { result[0] = scale(scene); }";

	pub(super) const SCREEN_DERIVATIVES_FRAGMENT: &str = "in_pos: input<vec3f, 0>; main: fn () -> output { color: vec4f } { let s: vec3f = dfdx(in_pos) + dfdy(in_pos); return { color: vec4f(s.x, s.y, s.z, 1.0) }; }";

	pub(super) const MESH_WORKGROUP_FIXTURE: &str = r#"
		cached: workgroup<u32, 8>;
		main: fn () -> void {
			let t: u32 = thread_idx();
			when t < 8 { true => { cached[t] = t; } false => {} }
			workgroup_barrier();
			set_mesh_output_counts(3, 1);
			set_mesh_vertex_position(0, vec4f(f32(cached[0]), 0.0, 0.0, 1.0));
			set_mesh_triangle(0, vec3u(0, 1, 2));
		}
	"#;

	pub(super) const TASK_SUBGROUP_FIXTURE: &str = r#"
		payload: task_payload<u32, 32>;
		main: fn () -> void {
			let lane: u32 = subgroup_lane_index();
			let mask: vec4u = subgroup_ballot(lane < 8);
			payload[lane] = subgroup_ballot_find_lsb(mask);
			set_task_mesh_output_count(1);
		}
	"#;

	pub(super) const MESH_SUBGROUP_FIXTURE: &str = r#"
		main: fn () -> void {
			let lane: u32 = subgroup_lane_index();
			let count: u32 = subgroup_exclusive_count(lane < 8);
			set_mesh_output_counts(3, count);
			when lane < 3 { true => { set_mesh_vertex_position(lane, vec4f(0.0, 0.0, 0.0, 1.0)); } false => {} }
			when lane == 0 { true => { set_mesh_triangle(0, vec3u(0, 1, 2)); } false => {} }
		}
	"#;
}

#[cfg(test)]
use fixtures::*;

/// Returns the descriptor array and the element index that `node` selects, as `textures[index]` does, so a backend
/// can index the element's texture and its sampler alike.
fn descriptor_array_element(program: &besl::Program, node: &besl::NodeId) -> Option<(besl::NodeId, besl::NodeId)> {
	let besl::Nodes::Expression(besl::Expressions::Accessor { left, right }) = program[node].node() else {
		return None;
	};
	is_descriptor_array(program, left).then_some((*left, *right))
}

/// Reports whether `node` names a texture descriptor array, through the linked member expression used for an
/// identifier.
fn is_descriptor_array(program: &besl::Program, node: &besl::NodeId) -> bool {
	match program[node].node() {
		besl::Nodes::Binding(binding)
			if matches!(binding.r#type, besl::BindingTypes::CombinedImageSampler { .. }) =>
		{
			binding.count.is_some()
		}
		besl::Nodes::Expression(besl::Expressions::Member { source, .. }) => is_descriptor_array(program, source),
		_ => false,
	}
}

/// Returns the element type when `node` refers to a runtime storage-buffer array.
fn runtime_buffer_element(program: &besl::Program, node: &besl::NodeId) -> Option<besl::NodeId> {
	match program[node].node() {
		besl::Nodes::Binding(binding) => match &binding.r#type {
			besl::BindingTypes::BufferArray { element, .. } => Some(*element),
			_ => None,
		},
		besl::Nodes::Expression(besl::Expressions::Member { source, .. }) => runtime_buffer_element(program, source),
		_ => None,
	}
}

/// Returns whether a linked expression is the scalar value two, optionally wrapped in a scalar cast.
fn is_two(program: &besl::Program, node: &besl::NodeId) -> bool {
	match program[node].node() {
		besl::Nodes::Expression(besl::Expressions::Literal { value }) => program.text(*value).parse::<f64>() == Ok(2.0),
		besl::Nodes::Expression(besl::Expressions::IntrinsicCall(call))
			if call.arguments.len() == 1 && matches!(program.name(call.intrinsic), Some("f16" | "f32")) =>
		{
			is_two(program, &call.arguments[0])
		}
		_ => false,
	}
}

/// Reports whether `predicate` holds for `node` or for any code nested in it, stopping at the first match.
///
/// Backends use it to scan shader code for intrinsics or constructs they must declare, enable, or reject. The walk
/// follows [`besl::Nodes::children`], visits an intrinsic call's arguments but not its expansion, and visits the
/// declaration a member expression reads. Set `follow_calls` to also search the bodies of called functions, for
/// properties a caller inherits from its callees, such as a hidden stage parameter.
fn any_code_node<F: FnMut(&besl::NodeId) -> bool>(
	program: &besl::Program,
	node: &besl::NodeId,
	follow_calls: bool,
	predicate: &mut F,
) -> bool {
	if predicate(node) {
		return true;
	}
	let mut visit = |child: &besl::NodeId| any_code_node(program, child, follow_calls, predicate);
	match program[node].node() {
		besl::Nodes::Expression(besl::Expressions::IntrinsicCall(call)) => call.arguments.iter().any(visit),
		besl::Nodes::Expression(besl::Expressions::Member { source, .. }) => visit(source),
		besl::Nodes::Expression(besl::Expressions::FunctionCall { function, parameters }) => {
			(follow_calls && visit(function)) || parameters.iter().any(visit)
		}
		// A constant's value is compile-time data, not code that runs where the constant is read.
		besl::Nodes::Const { .. } => false,
		other => other.children().any(visit),
	}
}

/// The BESL subgroup operations, which every backend supports only in compute shaders.
const SUBGROUP_INTRINSICS: [&str; 10] = [
	"subgroup_lane_index",
	"subgroup_ballot",
	"subgroup_ballot_any",
	"subgroup_ballot_find_lsb",
	"subgroup_ballot_count",
	"subgroup_ballot_and_not",
	"subgroup_exclusive_count",
	"subgroup_broadcast_u32",
	"subgroup_broadcast_f32",
	"subgroup_shuffle_xor_f32",
];

/// The BESL calls that read a ray tracing stage's own values: the launch point of a ray generation shader, the hit a
/// closest-hit shader shades, and `invoke`, which a ray generation shader calls through its shader binding table.
const RAY_TRACING_STAGE_INTRINSICS: [&str; 10] = [
	"launch_index",
	"launch_size",
	"hit_distance",
	"hit_custom_index",
	"hit_geometry_index",
	"hit_primitive_index",
	"hit_barycentrics",
	"ray_origin",
	"ray_direction",
	"invoke",
];

/// Reports whether `node` declares ray tracing, the `Hit` struct or an acceleration structure binding, which a shader
/// that declares either needs its backend's ray tracing support for.
pub(crate) fn declares_ray_tracing(program: &besl::Program, node: &besl::NodeId) -> bool {
	match program[node].node() {
		besl::Nodes::Struct { name, .. } => program.text(*name) == besl::HIT_STRUCT,
		besl::Nodes::Binding(binding) if matches!(binding.r#type, besl::BindingTypes::AccelerationStructure) => true,
		_ => false,
	}
}

/// Returns the `Hit` member that the closest-hit stage value `name`, such as `hit_distance`, reads.
pub(crate) fn hit_member(name: &str) -> &'static str {
	match name {
		"hit_distance" => "distance",
		"hit_custom_index" => "custom_index",
		"hit_geometry_index" => "geometry_index",
		"hit_primitive_index" => "primitive_index",
		"hit_barycentrics" => "barycentrics",
		"ray_origin" => "origin",
		"ray_direction" => "direction",
		_ => unreachable!("`{name}` isn't a hit value. Add it to `hit_member` with the `Hit` member it reads."),
	}
}

/// Returns the payload type that the `invoke` calls in `order` pass, or `None` when no code calls `invoke`.
///
/// The lexer makes every `invoke` call of a program pass one payload type, so the first call names it.
pub(crate) fn invoke_payload(program: &besl::Program, order: &[besl::NodeId]) -> Option<besl::NodeId> {
	// The walk compares every intrinsic call's name, so it looks the name up once. A program without it calls no `invoke`.
	let invoke = program.find_name("invoke")?;
	let mut payload = None;
	for node in order {
		any_code_node(program, node, false, &mut |node| {
			if let besl::Nodes::Expression(besl::Expressions::IntrinsicCall(call)) = program[node].node()
				&& let besl::Nodes::Intrinsic { name, r#return, .. } = program[call.intrinsic].node()
				&& *name == invoke
			{
				payload = Some(*r#return);
			}
			payload.is_some()
		});
		if payload.is_some() {
			break;
		}
	}
	payload
}

/// The `IntrinsicRequirements` struct records which intrinsics a shader calls, so each backend declares only the
/// helpers, extensions, and builtins the shader needs. Build it with [`intrinsic_requirements`].
#[derive(Default)]
pub(crate) struct IntrinsicRequirements {
	pub(crate) uses_atomic_compare_exchange: bool,
	pub(crate) uses_sincos: bool,
	pub(crate) uses_find_lsb: bool,
	pub(crate) uses_fma: bool,
	/// The shader converts to `f16` or a `vecNf16`.
	pub(crate) uses_f16: bool,
	pub(crate) uses_subgroup_intrinsics: bool,
	pub(crate) uses_simd_lane_id: bool,
	pub(crate) uses_downsample_min: bool,
	pub(crate) uses_downsample_max: bool,
	pub(crate) uses_render_target_array_index: bool,
	pub(crate) uses_intersect: bool,
	pub(crate) uses_trace_occlusion: bool,
	/// The shader reads a texture's or an image's size with `texture_size` or `image_size`.
	pub(crate) uses_texture_size: bool,
}

/// Validates stage-specific storage, raster builtins, and subgroup usage, returning the shader's intrinsic requirements.
pub(crate) fn prepare_shader_requirements(
	program: &besl::Program,
	stage: crate::shader::generator::Stages,
	order: &[besl::NodeId],
	allow_tile_subgroups: bool,
) -> Result<IntrinsicRequirements, ()> {
	crate::shader::generator::validate_workgroup_storage_stage(program, &stage, order)?;
	crate::shader::generator::validate_raster_builtins(program, &stage, order)?;
	let requirements = intrinsic_requirements(program, order);
	let subgroups_allowed = matches!(
		stage,
		crate::shader::generator::Stages::Compute { .. }
			| crate::shader::generator::Stages::Task { .. }
			| crate::shader::generator::Stages::Mesh { .. }
	) || (allow_tile_subgroups && matches!(stage, crate::shader::generator::Stages::Tile { .. }));
	if requirements.uses_subgroup_intrinsics && !subgroups_allowed {
		return Err(());
	}
	Ok(requirements)
}

/// Reports whether the shader needs ray tracing support: it is a ray tracing stage, runs ray queries, or
/// declares a `Hit` or an acceleration structure.
pub(crate) fn uses_ray_tracing(
	program: &besl::Program,
	stage: crate::shader::generator::Stages,
	order: &[besl::NodeId],
	requirements: &IntrinsicRequirements,
) -> bool {
	stage.is_ray_tracing()
		|| requirements.uses_intersect
		|| requirements.uses_trace_occlusion
		|| order.iter().any(|node| declares_ray_tracing(program, node))
}

/// Returns the payload struct name for ray tracing stages (`invoke` payload for ray generation, return type for closest hit).
pub(crate) fn ray_tracing_payload_name(
	program: &besl::Program,
	stage: crate::shader::generator::Stages,
	main: &besl::NodeId,
	order: &[besl::NodeId],
) -> Option<besl::Name> {
	let payload = match stage {
		crate::shader::generator::Stages::RayGeneration => invoke_payload(program, order),
		crate::shader::generator::Stages::ClosestHit => match program[main].node() {
			besl::Nodes::Function(function) => Some(function.return_type),
			_ => None,
		},
		_ => None,
	};
	payload.and_then(|payload| program[payload].get_name())
}

/// Names the struct a ray generation shader and the closest hits it runs exchange: the payload, then the hit.
pub(crate) const CALL_STRUCT: &str = "_besl_call";

/// Names the callable data variable holding one [`CALL_STRUCT`] in GLSL and HLSL ray tracing stages.
pub(crate) const CALL_DATA: &str = "_besl_call_data";

/// Names the function that runs a closest hit's `main`, which the ray tracing entry point calls.
pub(crate) const CLOSEST_HIT_MAIN: &str = "_besl_closest_hit_main";

/// Emits a closest-hit stage value (`hit_distance`, etc.) as a member of [`CALL_DATA`]'s hit.
pub(crate) fn emit_call_data_hit_value<'a, G: crate::shader::generator::NodeEmitter<'a>>(
	string: &mut String,
	name: &str,
) {
	let _ = std::fmt::Write::write_fmt(string, format_args!("{CALL_DATA}.hit.{}", G::identifier(hit_member(name))));
}

/// Emits the ray-tracing `Hit` struct using `emit_member_type` for each field's backend type.
pub(crate) fn emit_hit_struct<'a, G: crate::shader::generator::NodeEmitter<'a>>(
	generator: &G,
	string: &mut String,
	emit_member_type: impl Fn(&mut String, &str),
) {
	generator.emit_named_struct_start(string, besl::HIT_STRUCT);
	for (name, r#type) in besl::HIT_MEMBERS {
		generator.emit_indentation(string, 1);
		emit_member_type(string, r#type);
		string.push(' ');
		G::identifier(name).push_to(string);
		generator.emit_statement_end(string);
	}
	generator.emit_struct_declaration_end(string);
}

/// Emits `VertexOutput` and `PrimitiveOutput` mesh structs, placing `position_field` first, optional `layer_field`
/// first in `PrimitiveOutput`, and delegating each per-vertex / per-primitive output to `emit_field`.
pub(crate) fn emit_mesh_output_structs<'a, 'b, G: crate::shader::generator::NodeEmitter<'a>>(
	generator: &G,
	string: &mut String,
	outputs: impl IntoIterator<Item = &'b besl::NodeId> + Clone,
	position_field: &str,
	layer_field: Option<&str>,
	emit_field: impl Fn(&mut String, &str, &besl::NodeId, u8),
) {
	let program = generator.program();
	let emit_rate = |string: &mut String, vertex_rate: bool| {
		for output in outputs.clone() {
			if let besl::Nodes::Output {
				name,
				location,
				format,
				count: Some(_),
				per_vertex,
			} = program[output].node()
				&& *per_vertex == vertex_rate
			{
				emit_field(string, program.text(*name), format, *location);
			}
		}
	};

	generator.emit_named_struct_start(string, "VertexOutput");
	generator.emit_indentation(string, 1);
	string.push_str(position_field);
	generator.emit_statement_end(string);
	emit_rate(string, true);
	generator.emit_struct_declaration_end(string);

	generator.emit_named_struct_start(string, "PrimitiveOutput");
	if let Some(layer_field) = layer_field {
		generator.emit_indentation(string, 1);
		string.push_str(layer_field);
		generator.emit_statement_end(string);
	}
	emit_rate(string, false);
	generator.emit_struct_declaration_end(string);
}

/// Records the intrinsics that the code of every node in `order` calls, walking each body once.
///
/// It does not search the bodies of called functions, so pass every emitted function, as
/// [`crate::shader::generator::ordered_shader_nodes`] returns them.
fn intrinsic_requirements(program: &besl::Program, order: &[besl::NodeId]) -> IntrinsicRequirements {
	let mut requirements = IntrinsicRequirements::default();
	for node in order {
		any_code_node(program, node, false, &mut |node| {
			if let besl::Nodes::Expression(besl::Expressions::IntrinsicCall(call)) = program[node].node()
				&& let Some(name) = program.name(call.intrinsic)
			{
				let arguments = &call.arguments;
				match name {
					"atomic_compare_exchange" => requirements.uses_atomic_compare_exchange = true,
					"sincos" => requirements.uses_sincos = true,
					"find_lsb" => requirements.uses_find_lsb = true,
					"fma" => requirements.uses_fma = true,
					name if crate::shader::generator::is_f16_besl_type(name) => requirements.uses_f16 = true,
					"subgroup_lane_index" => {
						requirements.uses_subgroup_intrinsics = true;
						requirements.uses_simd_lane_id = true;
					}
					name if SUBGROUP_INTRINSICS.contains(&name) => requirements.uses_subgroup_intrinsics = true,
					"downsample_min" => requirements.uses_downsample_min = true,
					"downsample_max" => requirements.uses_downsample_max = true,
					// A read through a min or max sampler reduces with the same helpers where the platform can't.
					"texture_lod" => match arguments
						.first()
						.and_then(|node| besl::lexer::binding_sampler(program, node))
						.map(|sampler| sampler.reduction)
					{
						Some(besl::sampler::Reduction::Min) => requirements.uses_downsample_min = true,
						Some(besl::sampler::Reduction::Max) => requirements.uses_downsample_max = true,
						_ => {}
					},
					"set_mesh_primitive_render_target_array_index" => requirements.uses_render_target_array_index = true,
					"intersect" => requirements.uses_intersect = true,
					"trace_occlusion" => requirements.uses_trace_occlusion = true,
					"texture_size" | "image_size" => requirements.uses_texture_size = true,
					_ => {}
				}
			}
			false
		});
	}
	requirements
}
