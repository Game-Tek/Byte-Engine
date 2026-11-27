//! MSL names that a BESL identifier must not take after lowering.
//!
//! The MSL [`Generator`](super::Generator) consults [`is_reserved`] through
//! [`NodeEmitter::is_reserved_identifier`](crate::shader::generator::NodeEmitter::is_reserved_identifier) and prefixes
//! matching names with [`RESERVED_IDENTIFIER_PREFIX`](crate::shader::generator::RESERVED_IDENTIFIER_PREFIX).
//! Metal Shading Language is based on C++14 and imports `metal_stdlib` with `using namespace metal`, so C++ keywords,
//! Metal keywords, Metal types, and the standard-library functions the backend calls are all reserved.

/// Reports whether `name` collides with a C++14 or MSL keyword, a Metal built-in type or function, or a name the
/// MSL backend declares itself.
pub(super) fn is_reserved(name: &str) -> bool {
	is_keyword(name) || is_numeric_type(name) || is_builtin_type(name) || is_builtin_function(name) || is_backend_name(name)
}

/// Keywords and alternative tokens from C++14, plus the MSL address spaces, function qualifiers, and namespaces.
fn is_keyword(name: &str) -> bool {
	matches!(
		name,
		// C++14 keywords.
		"alignas" | "alignof" | "asm" | "auto" | "bool" | "break" | "case" | "catch" | "char" | "char16_t" | "char32_t"
			| "class" | "const" | "constexpr" | "const_cast" | "continue" | "decltype" | "default" | "delete" | "do"
			| "double" | "dynamic_cast" | "else" | "enum" | "explicit" | "export" | "extern" | "false" | "float" | "for"
			| "friend" | "goto" | "if" | "inline" | "int" | "long" | "mutable" | "namespace" | "new" | "noexcept"
			| "nullptr" | "operator" | "private" | "protected" | "public" | "register" | "reinterpret_cast" | "return"
			| "short" | "signed" | "sizeof" | "static" | "static_assert" | "static_cast" | "struct" | "switch"
			| "template" | "this" | "thread_local" | "throw" | "true" | "try" | "typedef" | "typeid" | "typename"
			| "union" | "unsigned" | "using" | "virtual" | "void" | "volatile" | "wchar_t" | "while" | "override"
			| "final"
			// C++ alternative operator tokens.
			| "and" | "and_eq" | "bitand" | "bitor" | "compl" | "not" | "not_eq" | "or" | "or_eq" | "xor" | "xor_eq"
			// MSL address spaces and qualifiers.
			| "device" | "constant" | "thread" | "threadgroup" | "threadgroup_imageblock" | "ray_data" | "object_data"
			| "kernel" | "vertex" | "fragment" | "mesh" | "object" | "visible" | "intersection" | "stitchable"
			| "stage_in" | "patch"
			// Namespaces and enumerations the generated source names without a `metal::` qualifier.
			| "metal" | "std" | "access" | "component" | "topology" | "mem_flags" | "memory_order" | "memory_order_relaxed"
			| "raytracing" | "fast" | "precise"
	)
}

/// Scalar, vector, and matrix type names such as `half`, `float3`, `packed_ushort4`, or `float4x3`.
///
/// Metal spells every vector and matrix as a scalar name followed by a size, so this check recognizes the pattern
/// instead of listing each spelling.
fn is_numeric_type(name: &str) -> bool {
	let unpacked = name.strip_prefix("packed_").unwrap_or(name);
	// Split off a vector size `N` or a matrix `CxR` size, with every size in 2 to 4. No scalar name ends in a digit, so
	// the suffix is unambiguous and one lookup checks the rest.
	let is_dimension = |byte: &u8| (b'2'..=b'4').contains(byte);
	let scalar = match unpacked.as_bytes() {
		[.., columns, b'x', rows] if is_dimension(columns) && is_dimension(rows) => &unpacked[..unpacked.len() - 3],
		[.., size] if is_dimension(size) => &unpacked[..unpacked.len() - 1],
		_ => unpacked,
	};

	matches!(
		scalar,
		"bool"
			| "char" | "uchar"
			| "short" | "ushort"
			| "int" | "uint"
			| "long" | "ulong"
			| "half" | "float"
			| "bfloat"
			| "double"
			| "size_t"
			| "ptrdiff_t"
			| "int8_t"
			| "uint8_t"
			| "int16_t"
			| "uint16_t"
			| "int32_t"
			| "uint32_t"
			| "int64_t"
			| "uint64_t"
			| "intptr_t"
			| "uintptr_t"
	)
}

/// Opaque, atomic, and SIMD-group type names from `metal_stdlib`.
fn is_builtin_type(name: &str) -> bool {
	matches!(
		name,
		"texture1d"
			| "texture1d_array"
			| "texture2d"
			| "texture2d_array"
			| "texture2d_ms"
			| "texture2d_ms_array"
			| "texture3d"
			| "texturecube"
			| "texturecube_array"
			| "texture_buffer"
			| "depth2d"
			| "depth2d_array"
			| "depth2d_ms"
			| "depth2d_ms_array"
			| "depthcube"
			| "depthcube_array"
			| "sampler"
			| "array" | "array_ref"
			| "vec" | "matrix"
			| "packed_vec"
			| "atomic"
			| "atomic_int"
			| "atomic_uint"
			| "atomic_bool"
			| "atomic_float"
			| "atomic_ulong"
			| "imageblock"
			| "visible_function_table"
			| "intersection_function_table"
			| "acceleration_structure"
			| "primitive_acceleration_structure"
			| "instance_acceleration_structure"
			| "intersector"
			| "ray" | "simd_vote"
			| "simdgroup_matrix"
			| "simdgroup_float8x8"
			| "simdgroup_half8x8"
			| "mesh_grid_properties"
			| "render_grid_properties"
	)
}

/// The free functions `metal_stdlib` declares, and the member functions the MSL backend calls.
///
/// `using namespace metal` makes every one of them visible to generated code, so a BESL function with one of these
/// names would make the call ambiguous, and a BESL local would shadow the function at the call site. The free
/// functions are those `metal_integer`, `metal_math`, `metal_common`, `metal_geometric`, `metal_relational`,
/// `metal_pack`, `metal_simdgroup`, `metal_quadgroup`, `metal_compute`, `metal_graphics`, `metal_atomic`, and
/// `metal_interpolate` declare, plus the matrix and conversion functions the backend calls.
fn is_builtin_function(name: &str) -> bool {
	matches!(
		name,
		// Integer functions.
		"abs" | "absdiff" | "addsat" | "clamp" | "clz" | "ctz" | "extract_bits" | "hadd" | "insert_bits" | "mad24"
			| "madhi" | "madsat" | "max" | "max3" | "median3" | "min" | "min3" | "mul24" | "mulhi" | "popcount"
			| "reverse_bits" | "rhadd" | "rotate" | "subsat"
			// Math functions.
			| "acos" | "acosh" | "asin" | "asinh" | "atan" | "atan2" | "atanh" | "ceil" | "copysign" | "cos" | "cosh"
			| "cospi" | "divide" | "exp" | "exp2" | "exp10" | "fabs" | "fdim" | "floor" | "fma" | "fmax" | "fmax3"
			| "fmedian3" | "fmin" | "fmin3" | "fmod" | "fract" | "frexp" | "ilogb" | "ldexp" | "log" | "log2" | "log10"
			| "modf" | "nextafter" | "pow" | "powr" | "rint" | "round" | "rsqrt" | "sin" | "sincos" | "sinh" | "sinpi"
			| "sqrt" | "tan" | "tanh" | "tanpi" | "trunc"
			// Common, geometric, matrix, and relational functions.
			| "degrees" | "mix" | "radians" | "saturate" | "sign" | "smoothstep" | "step" | "cross" | "distance"
			| "distance_squared" | "dot" | "faceforward" | "length" | "length_squared" | "normalize" | "reflect"
			| "refract" | "determinant" | "transpose" | "all" | "any" | "isfinite" | "isinf" | "isnan" | "isnormal"
			| "isordered" | "isunordered" | "select" | "signbit" | "as_type"
			// Pack and unpack functions.
			| "pack_float_to_snorm10a2" | "pack_float_to_snorm2x16" | "pack_float_to_snorm4x8"
			| "pack_float_to_srgb_unorm4x8" | "pack_float_to_unorm10a2" | "pack_float_to_unorm2x16"
			| "pack_float_to_unorm4x8" | "pack_float_to_unorm565" | "pack_half_to_snorm10a2" | "pack_half_to_snorm2x16"
			| "pack_half_to_snorm4x8" | "pack_half_to_srgb_unorm4x8" | "pack_half_to_unorm10a2"
			| "pack_half_to_unorm2x16" | "pack_half_to_unorm4x8" | "pack_half_to_unorm565" | "unpack_snorm10a2_to_float"
			| "unpack_snorm10a2_to_half" | "unpack_snorm2x16_to_float" | "unpack_snorm2x16_to_half"
			| "unpack_snorm4x8_to_float" | "unpack_snorm4x8_to_half" | "unpack_unorm10a2_to_float"
			| "unpack_unorm10a2_to_half" | "unpack_unorm2x16_to_float" | "unpack_unorm2x16_to_half"
			| "unpack_unorm4x8_srgb_to_float" | "unpack_unorm4x8_srgb_to_half" | "unpack_unorm4x8_to_float"
			| "unpack_unorm4x8_to_half" | "unpack_unorm565_to_float" | "unpack_unorm565_to_half"
			// Graphics and interpolation functions.
			| "dfdx" | "dfdy" | "fwidth" | "discard_fragment" | "get_num_samples" | "get_sample_position"
			| "interpolate_at_center" | "interpolate_at_centroid" | "interpolate_at_offset" | "interpolate_at_sample"
			| "map_physical_to_screen_coordinates" | "map_screen_to_physical_coordinates"
			// Synchronization and atomic functions.
			| "threadgroup_barrier" | "simdgroup_barrier" | "atomic_thread_fence" | "yield_simdgroup"
			| "atomic_load_explicit" | "atomic_store_explicit" | "atomic_exchange_explicit"
			| "atomic_compare_exchange_weak_explicit" | "atomic_fetch_add_explicit" | "atomic_fetch_sub_explicit"
			| "atomic_fetch_min_explicit" | "atomic_fetch_max_explicit" | "atomic_fetch_and_explicit"
			| "atomic_fetch_or_explicit" | "atomic_fetch_xor_explicit"
			// SIMD-group functions.
			| "simd_active_threads_mask" | "simd_all" | "simd_and" | "simd_any" | "simd_ballot" | "simd_broadcast"
			| "simd_broadcast_first" | "simd_is_first" | "simd_is_helper_thread" | "simd_max" | "simd_min" | "simd_or"
			| "simd_prefix_exclusive_product" | "simd_prefix_exclusive_sum" | "simd_prefix_inclusive_product"
			| "simd_prefix_inclusive_sum" | "simd_product" | "simd_shuffle" | "simd_shuffle_and_fill_down"
			| "simd_shuffle_and_fill_up" | "simd_shuffle_down" | "simd_shuffle_rotate_down" | "simd_shuffle_rotate_up"
			| "simd_shuffle_up" | "simd_shuffle_xor" | "simd_sum" | "simd_xor"
			// Quad-group functions.
			| "quad_active_threads_mask" | "quad_all" | "quad_and" | "quad_any" | "quad_ballot" | "quad_broadcast"
			| "quad_broadcast_first" | "quad_is_first" | "quad_is_helper_thread" | "quad_max" | "quad_min" | "quad_or"
			| "quad_prefix_exclusive_product" | "quad_prefix_exclusive_sum" | "quad_prefix_inclusive_product"
			| "quad_prefix_inclusive_sum" | "quad_product" | "quad_shuffle" | "quad_shuffle_and_fill_down"
			| "quad_shuffle_and_fill_up" | "quad_shuffle_down" | "quad_shuffle_rotate_down" | "quad_shuffle_rotate_up"
			| "quad_shuffle_up" | "quad_shuffle_xor" | "quad_sum" | "quad_vote" | "quad_xor"
			// Texture and mesh member functions.
			| "sample" | "read" | "write" | "gather" | "get_width" | "get_height" | "get_depth" | "get_num_mip_levels"
			| "set_vertex" | "set_primitive" | "set_index" | "set_primitive_count" | "set_threadgroups_per_grid"
	)
}

/// Names the MSL backend declares next to user code: helpers, interface structs, and entry-point parameters.
///
/// Some backend names are absent on purpose because BESL code must reach them by the same name:
/// - `main`: the backend renames the BESL entry point to [`MSL_ENTRY_POINT`](super::MSL_ENTRY_POINT) itself.
/// - `push_constant`: the BESL push-constant block lowers to the backend parameter of that name.
/// - `FragmentOutput`: a fragment `main` may return a BESL struct of that name as its explicit output.
/// - `front_facing`: the backend binds this raster builtin by its BESL name. The other raster builtins lower to
///   `_besl_stage_` symbols, such as [`besl::INSTANCE_INDEX_BUILTIN`], which no shader name can take.
///
/// `level` and `gradient2d` are absent because the backend always writes them as `metal::level` and
/// `metal::gradient2d`.
fn is_backend_name(name: &str) -> bool {
	matches!(
		name,
		"PI" | "PushConstant"
			| "ObjectPayload"
			| "payload"
			| "VertexInput"
			| "VertexOutput"
			| "FragmentInput"
			| "PrimitiveOutput"
			| "_resources"
			| "resources"
			| "in" | "out"
			| "gid" | "thread_index"
			| "thread_position"
			| "threadgroup_position"
			| "simd_lane_id"
			| "mesh_grid"
			| "out_mesh"
			| "_besl_downsample_min"
			| "_besl_downsample_max"
			| "_besl_packed_float4x3"
			| "_besl_load_mat4x3"
			| "_besl_pack_mat4x3"
			| "_besl_store_mat4x3"
			| "_besl_atomic_compare_exchange"
			| "_besl_sincos"
			| "_besl_find_lsb"
			| "_besl_subgroup_ballot"
			| "_besl_subgroup_ballot_any"
			| "_besl_subgroup_ballot_find_lsb"
			| "_besl_subgroup_ballot_count"
			| "_besl_subgroup_ballot_and_not"
			| "_besl_subgroup_exclusive_count"
			| "_besl_subgroup_broadcast_u32"
			| "_besl_subgroup_broadcast_f32"
			| "_besl_subgroup_shuffle_xor_f32"
			| "_besl_triangle_index"
			| "_besl_triangle"
			| "_besl_intersect"
			| "_besl_trace_occlusion"
			| "_besl_invoke"
			| "_besl_ray_context"
			| "_besl_closest_hit"
			| "_besl_closest_hit_main"
			| "_besl_launch_index"
			| "_besl_launch_size"
			| "_besl_hits"
			| "_besl_context"
			| "_besl_hit"
			| "_besl_payload"
	)
}
