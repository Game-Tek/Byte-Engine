//! The masked raster passes' fragment entry points, which the coverage shaders splice their arms into.
//!
//! Each reads the instance's material word, which the mesh stage passes, its table index, and the vertex UV under the names
//! `CoverageStage` lowers `opacity` against, starts `opacity` at 1, runs the arm of the material's `coverage_arm`, and
//! bails out of the fragment where `opacity` falls below the material's cutoff. The generator inserts the arms' `when`
//! right before the cutoff test. The visibility pass dithers the cutoff in a jittered frame, as the masked cutoff in the
//! rendering reference specifies; the shadow passes keep it fixed.

/// Samples a material texture isotropically via explicit mip LOD so masked alpha-test passes (`coverage_visibility`
/// and `coverage_depth`) bypass the 16x anisotropic sampler on `scene.textures`.
pub(crate) const COVERAGE_SAMPLE_SOURCE: &str = r#"
coverage_sample: fn (scene: Scene, texture_index: u32, uv: vec2f) -> vec4f {
	let tex_size_u: vec2u = texture_size(scene.textures[texture_index]);
	let tex_size: vec2f = vec2f(f32(tex_size_u.x), f32(tex_size_u.y));
	let ddx: vec2f = dfdx(uv) * tex_size;
	let ddy: vec2f = dfdy(uv) * tex_size;
	let lod: f32 = 0.5 * log2(max(max(dot(ddx, ddx), dot(ddy, ddy)), 1.0));
	return texture_lod(scene.textures[texture_index], uv, lod);
}
"#;

/// Samples a material texture isotropically for virtual shadow map alpha testing and compensates for box-filtered
/// mipmap alpha erosion so thin foliage blades (such as grass and ferns) stay visible across coarse shadow levels
/// while zero-alpha background remains strictly 0.0 and discards cleanly.
pub(crate) const COVERAGE_VIRTUAL_SHADOW_SAMPLE_SOURCE: &str = r#"
coverage_sample: fn (scene: Scene, texture_index: u32, uv: vec2f) -> vec4f {
	let tex_size_u: vec2u = texture_size(scene.textures[texture_index]);
	let tex_size: vec2f = vec2f(f32(tex_size_u.x), f32(tex_size_u.y));
	let ddx: vec2f = dfdx(uv) * tex_size;
	let ddy: vec2f = dfdy(uv) * tex_size;
	let lod: f32 = 0.5 * log2(max(max(dot(ddx, ddx), dot(ddy, ddy)), 1.0));
	return texture_lod(scene.textures[texture_index], uv, lod) * (1.0 + lod * 0.75);
}
"#;

/// The masked visibility pass's fragment, which writes the visibility ID of the triangle it keeps.
pub(crate) const COVERAGE_VISIBILITY_SOURCE: &str = r#"
coverage_visibility: fn (
	input: StageInput,
	// The mesh stage writes the instance's material word and the UV once per vertex, and the visibility ID once per
	// primitive.
	pipeline_input: interface {
		material_word: u32,
		uv: vec2f16,
		visibility: primitive<u32>,
	},
) -> output {
	visibility: u32,
} | () {
	let material_word: u32 = pipeline_input.material_word;
	let material_index: u32 = material_word & MESH_INSTANCE_MATERIAL_MASK;
	let coverage_arm: u32 = scene.materials.materials[material_index].coverage_arm;
	let vertex_uv: vec2f = vec2f(pipeline_input.uv);
	let opacity: f32 = 1.0;
	// In a jittered frame the threshold uses temporal Interleaved Gradient Noise (3 ALU ops, zero texture fetches)
	// instead of reading the blue-noise texture per masked fragment.
	let threshold: f32 = 0.5;
	let noise_slice: u32 = scene.frame.noise_slice;
	when noise_slice != 4294967295 {
		true => {
			let offset: f32 = f32(noise_slice) * 5.588238;
			let p: vec2f = vec2f(f32(input.thread_id.x) + offset, f32(input.thread_id.y) + offset);
			threshold = fract(52.9829189 * fract(0.06711056 * p.x + 0.00583715 * p.y));
		}
		false => {}
	}
	when !masked_coverage(opacity, scene.materials.materials[material_index].alpha_cutoff, fwidth(opacity), threshold) {
		true => {
			return ();
		}
		false => {}
	}
	return {
		visibility: pipeline_input.visibility,
	};
}
"#;

/// The masked shadow passes' fragment, which writes only depth.
pub(crate) const COVERAGE_DEPTH_SOURCE: &str = r#"
coverage_depth: fn (
	input: StageInput,
	// The mesh stage writes the instance's material word and the UV once per vertex.
	pipeline_input: interface {
		material_word: u32,
		uv: vec2f16,
	},
) -> void | () {
	let material_word: u32 = pipeline_input.material_word;
	let material_index: u32 = material_word & MESH_INSTANCE_MATERIAL_MASK;
	let coverage_arm: u32 = scene.materials.materials[material_index].coverage_arm;
	let vertex_uv: vec2f = vec2f(pipeline_input.uv);
	let opacity: f32 = 1.0;
	when opacity < scene.materials.materials[material_index].alpha_cutoff {
		true => {
			return ();
		}
		false => {}
	}
}
"#;

/// The masked virtual shadow pass's fragment, which skips clean/unallocated pages before alpha testing (quad-uniform
/// on 128x128 page boundaries), discards fragments below the material's cutoff, and writes depth via atomic max.
pub(crate) const COVERAGE_VIRTUAL_SHADOW_SOURCE: &str = r#"
coverage_virtual_shadow: fn (
	input: StageInput,
	// The mesh stage writes depth, level, material word, and UV once per vertex, sorted alphabetically.
	pipeline_input: interface {
		depth: f32,
		level: u32,
		material_word: u32,
		uv: vec2f16,
	},
) -> void | () {
	let texel: vec2u = input.pixel;
	let page: vec2u = vec2u(texel.x >> 7, texel.y >> 7);
	let slot: u32 = virtual_shadow_slot(pages.page_frame.origin_pages[pipeline_input.level], pipeline_input.level, page);
	let entry: u32 = atomic_load(pages.page_table.entries[slot]);
	when (entry & (PAGE_ALLOCATED | PAGE_DIRTY)) != (PAGE_ALLOCATED | PAGE_DIRTY) {
		true => {
			return ();
		}
		false => {}
	}
	let material_word: u32 = pipeline_input.material_word;
	let material_index: u32 = material_word & MESH_INSTANCE_MATERIAL_MASK;
	let coverage_arm: u32 = scene.materials.materials[material_index].coverage_arm;
	let vertex_uv: vec2f = vec2f(pipeline_input.uv);
	let opacity: f32 = 1.0;
	when opacity < scene.materials.materials[material_index].alpha_cutoff {
		true => {
			return ();
		}
		false => {}
	}
	let physical: vec2u = virtual_shadow_physical_origin(pages.page_frame.pool_pages_per_row, entry & PAGE_PHYSICAL_MASK)
		+ vec2u(texel.x & 127, texel.y & 127);
	let depth_code: u32 = encode_virtual_shadow_depth(pipeline_input.depth);
	when depth_code > image_load_u32(pages.pool, physical) {
		true => {
			image_atomic_max(pages.pool, physical, depth_code);
		}
		false => {}
	}
}
"#;

/// How many statements of [`COVERAGE_VISIBILITY_SOURCE`] or [`COVERAGE_DEPTH_SOURCE`] come before the cutoff test.
pub(crate) const COVERAGE_ARMS_POSITION: usize = 5;
/// How many statements of [`COVERAGE_VIRTUAL_SHADOW_SOURCE`] come before the cutoff test.
pub(crate) const COVERAGE_VIRTUAL_SHADOW_ARMS_POSITION: usize = 10;
