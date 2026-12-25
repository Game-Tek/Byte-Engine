//! Adversarial black-box tests verifying parser, lexer, signature, module loader, and VM hardening limits.

use besl::vm::{
	ExecutableProgram, ExecutionConfig, Lane, Sampler, Texture, TileInvocation, Value, VmError,
};
use besl::{Builtins, CompilationError, ModuleLoader, Program, compile_to_besl, lex, parse};

fn compile_vm(source: &str) -> Result<ExecutableProgram, String> {
	let builtins = Builtins::new();
	let program = compile_to_besl(source, Program::new(&builtins)).map_err(|e| format!("compile: {e:?}"))?;
	ExecutableProgram::compile(&program).map_err(|e| format!("vm: {e}"))
}

// 1. `::root: mod {}` and reserved segments in root module paths.
#[test]
fn reserved_root_module_segments_are_rejected_without_panicking() {
	for source in [
		"::root: mod {}",
		"::foo::root: mod {}",
		"::crate: mod {}",
		"::foo::super: mod {}",
		"::foo::self: mod {}",
	] {
		assert!(parse(source).is_err(), "expected parser rejection for `{source}`");
	}

	// Manually constructed inner `root` scope must also return a LexError rather than panicking.
	let builtins = Builtins::new();
	let inner_root = besl::parser::Node::scope("root", Vec::new());
	let root = besl::parser::Node::root_with_children(vec![inner_root]);
	assert!(lex(&builtins, root).is_err());
}

// 2. Unbounded fixed-array expansion OOM and zero-length fixed arrays.
#[test]
fn zero_and_oversized_fixed_value_arrays_are_rejected() {
	for source in [
		"main: fn () -> void { let a: f32[0] = f32[1](0.0); }",
		"main: fn () -> void { let a: f32[4097] = f32[1](0.0); }",
		"main: fn () -> void { let a: f32[4294967295] = f32[1](0.0); }",
		"f: fn (a: f32[0]) -> void {}",
		"f: fn (a: f32[1000000]) -> void {}",
	] {
		let builtins = Builtins::new();
		assert!(
			compile_to_besl(source, Program::new(&builtins)).is_err(),
			"expected rejection for `{source}`"
		);
	}

	// Boundary check: maximum allowed length (4096) still compiles.
	let builtins = Builtins::new();
	assert!(compile_to_besl("f: fn (a: f32[4096]) -> void {}", Program::new(&builtins)).is_ok());
}

// 3. VM struct array layout OOM and overflow.
#[test]
fn oversized_vm_struct_and_buffer_array_layouts_return_errors() {
	// Nested struct containing a huge array (would expand into millions of value fields).
	let nested_huge = r#"
		Inner: struct { data: u32[100000000] }
		Outer: struct { inner: Inner }
		buf: descriptor<{ type: Outer, binding: 0, access: read }>;
		main: fn () -> void { let v: u32 = buf.inner.data[0]; }
	"#;
	let builtins = Builtins::new();
	let program = compile_to_besl(nested_huge, Program::new(&builtins)).expect("lexes");
	assert!(matches!(
		ExecutableProgram::compile(&program),
		Err(VmError::UnsupportedBufferLayout { .. })
	));

	// Fixed buffer array exceeding 64 MiB byte cap or overflowing u32/usize multiplication.
	let huge_buffer = r#"
		Huge: struct { data: u32[1000000000] }
		buf: descriptor<{ type: Huge, binding: 0, access: read }>;
		main: fn () -> void { let v: u32 = buf.data[0]; }
	"#;
	let program = compile_to_besl(huge_buffer, Program::new(&builtins)).expect("lexes");
	assert!(matches!(
		ExecutableProgram::compile(&program),
		Err(VmError::UnsupportedBufferLayout { .. })
	));
}

// 4. Descriptor array OOM in VM compiler.
#[test]
fn oversized_descriptor_arrays_return_vm_error_without_oom() {
	let builtins = Builtins::new();
	let huge_textures = r#"
		textures: descriptor<{ type: Texture2D, binding: 0, access: read, count: 4294967295 }>;
		main: fn () -> void {
			let c: vec4f = sample(textures[0], vec2f(0.5, 0.5));
		}
	"#;
	let program = compile_to_besl(huge_textures, Program::new(&builtins)).expect("lexes");
	assert!(matches!(
		ExecutableProgram::compile(&program),
		Err(VmError::UnsupportedDescriptor { .. })
	));

	let huge_images = r#"
		images: descriptor<{ type: StorageImage<rgba16f>, binding: 0, access: write, count: 4294967295 }>;
		main: fn () -> void {
			write(images[0], vec2u(0, 0), vec4f(1.0, 0.0, 0.0, 1.0));
		}
	"#;
	let program = compile_to_besl(huge_images, Program::new(&builtins)).expect("lexes");
	assert!(matches!(
		ExecutableProgram::compile(&program),
		Err(VmError::UnsupportedDescriptor { .. })
	));
}

// 5. Exponential CPU hang in signature expansion (diamond DAG + glob `use` cycles).
#[test]
fn diamond_signature_dag_and_glob_use_cycles_terminate_quickly() {
	let builtins = Builtins::new();

	// 50-level diamond signature DAG (2^50 paths without memoization).
	let mut diamond = String::from("S0: fn () -> void;\n");
	for level in 1..=50 {
		diamond.push_str(&format!("S{level}: S{prev} + S{prev};\n", prev = level - 1));
	}
	diamond.push_str("main: S50 {}\n");
	let program = compile_to_besl(&diamond, Program::new(&builtins)).expect("memoized diamond signature should succeed");
	ExecutableProgram::compile(&program).expect("VM compile should succeed");

	// Cyclic signatures must fail cleanly.
	let cyclic = "A: B;\nB: A;\nmain: A {}\n";
	assert!(compile_to_besl(cyclic, Program::new(&builtins)).is_err());

	// Adversarial cyclic/missing glob `use` chain in signature resolution must terminate quickly.
	let glob_cycle = r#"
		a: mod {
			use b::*;
			use c::*;
		}
		b: mod {
			use a::*;
			use c::*;
		}
		c: mod {
			use a::*;
			use b::*;
		}
		use a::*;
		use b::*;
		main: MissingSignature {}
	"#;
	assert!(compile_to_besl(glob_cycle, Program::new(&builtins)).is_err());
}

// 6. Const chains (diamond blowup, deep chain stack overflow, and const calling a user function).
#[test]
fn const_calling_user_function_compiles_and_runs() {
	let source = r#"
		Result: struct { value: u32 }
		result: descriptor<{ type: Result, binding: 0, access: write }>;

		helper: fn (x: u32) -> u32 {
			return x + 10;
		}
		BASE: const u32 = helper(5);

		main: fn () -> void {
			result.value = BASE;
		}
	"#;
	let executable = compile_vm(source).expect("const calling user function should compile");
	let mut result = executable.buffer("result");
	let mut descriptors = executable.bindings();
	descriptors.bind_buffer("result", &mut result);
	executable.run_main(&mut descriptors).expect("should execute");
	assert_eq!(result.read("value"), Ok(Value::U32(15)));
}

#[test]
fn exponential_and_deep_const_chains_return_vm_error() {
	let builtins = Builtins::new();

	// Exponential diamond: C0..C32 (2^32 expansions without compile budget).
	let mut diamond = String::from("C0: const u32 = 1;\n");
	for i in 1..=32 {
		diamond.push_str(&format!("C{i}: const u32 = C{prev} + C{prev};\n", prev = i - 1));
	}
	diamond.push_str("main: fn () -> void { let x: u32 = C32; }\n");
	let program = compile_to_besl(&diamond, Program::new(&builtins)).expect("lexes");
	assert!(matches!(
		ExecutableProgram::compile(&program),
		Err(VmError::UnsupportedExpression { .. })
	));

	// Deep linear chain: C0..C5000 (would stack-overflow without depth guard & iterative reachability).
	let mut chain = String::from("C0: const u32 = 1;\n");
	for i in 1..=5000 {
		chain.push_str(&format!("C{i}: const u32 = C{prev};\n", prev = i - 1));
	}
	chain.push_str("main: fn () -> void { let x: u32 = C5000; }\n");
	let program = compile_to_besl(&chain, Program::new(&builtins)).expect("lexes");
	assert!(matches!(
		ExecutableProgram::compile(&program),
		Err(VmError::UnsupportedExpression { .. })
	));
}

// 7. Exponential blowup & stack overflow in recursive struct layout.
#[test]
fn exponential_and_deep_struct_layouts_return_vm_error() {
	let builtins = Builtins::new();

	// 30-level diamond struct DAG (2^30 fields without node budget).
	let mut diamond = String::from("S0: struct { x: f32 }\n");
	for i in 1..=30 {
		diamond.push_str(&format!("S{i}: struct {{ a: S{prev}, b: S{prev} }}\n", prev = i - 1));
	}
	diamond.push_str("buf: descriptor<{ type: S30, binding: 0, access: read }>;\n");
	diamond.push_str("main: fn () -> void { let v: S29 = buf.a; }\n");
	let program = compile_to_besl(&diamond, Program::new(&builtins)).expect("lexes");
	assert!(matches!(
		ExecutableProgram::compile(&program),
		Err(VmError::UnsupportedBufferLayout { .. })
	));

	// Deep linear struct chain: S0..S5000 (would stack-overflow without depth guard).
	let mut chain = String::from("S0: struct { x: f32 }\n");
	for i in 1..=5000 {
		chain.push_str(&format!("S{i}: struct {{ a: S{prev} }}\n", prev = i - 1));
	}
	chain.push_str("buf: descriptor<{ type: S5000, binding: 0, access: read }>;\n");
	chain.push_str("main: fn () -> void { let v: S4999 = buf.a; }\n");
	let program = compile_to_besl(&chain, Program::new(&builtins)).expect("lexes");
	assert!(matches!(
		ExecutableProgram::compile(&program),
		Err(VmError::UnsupportedBufferLayout { .. })
	));
}

// 8. Unbounded recursion in parser type parsing (nested anonymous records & chained array dimensions).
#[test]
fn deeply_nested_record_types_and_chained_array_dimensions_are_rejected() {
	// Deeply nested anonymous record type.
	let depth = 300;
	let mut record = String::from("main: fn () -> ");
	for _ in 0..depth {
		record.push_str("output { a: ");
	}
	record.push_str("f32");
	for _ in 0..depth {
		record.push_str(" }");
	}
	record.push_str(" {}");
	assert!(parse(&record).is_err());

	// Chained fixed-array dimensions `f32[1][1]...` past MAX_ARRAY_DIMENSIONS.
	let mut chained = String::from("main: fn () -> void { let a: f32");
	for _ in 0..20 {
		chained.push_str("[1]");
	}
	chained.push_str(" = 0.0; }");
	assert!(parse(&chained).is_err());
}

// 9. Lexer `MAX_NESTING_DEPTH` bypass via nested `when` and parenthesized `lex_value`.
#[test]
fn deeply_nested_when_and_grouped_values_hit_lexer_nesting_limit() {
	let builtins = Builtins::new();

	// Nested `when` statements (80 levels: parses under parser limit 256, hits lexer limit 64).
	let mut when_stmt = String::from("main: fn () -> void { ");
	for _ in 0..80 {
		when_stmt.push_str("when true { true => { ");
	}
	for _ in 0..80 {
		when_stmt.push_str("} false => {} } ");
	}
	when_stmt.push('}');
	assert!(compile_to_besl(&when_stmt, Program::new(&builtins)).is_err());

	// Nested `when` values (80 levels).
	let mut when_val = String::from("main: fn () -> void { let x: u32 = ");
	for _ in 0..80 {
		when_val.push_str("when true { true => ");
	}
	when_val.push('1');
	for _ in 0..80 {
		when_val.push_str(", false => 0 }");
	}
	when_val.push_str("; }");
	assert!(compile_to_besl(&when_val, Program::new(&builtins)).is_err());

	// Deeply parenthesized value in `let` (80 levels: parses, hits lexer `lex_value` nesting limit 64).
	let mut grouped = String::from("main: fn () -> void { let x: u32 = ");
	for _ in 0..80 {
		grouped.push('(');
	}
	grouped.push('1');
	for _ in 0..80 {
		grouped.push(')');
	}
	grouped.push_str("; }");
	assert!(compile_to_besl(&grouped, Program::new(&builtins)).is_err());
}

// 10. Functions with >= 256 parameters return VmError instead of panicking.
#[test]
fn function_with_256_parameters_returns_vm_error() {
	let builtins = Builtins::new();
	let params = (0..256).map(|i| format!("p{i}: u32")).collect::<Vec<_>>().join(", ");
	let args = (0..256).map(|_| "1").collect::<Vec<_>>().join(", ");
	let source = format!(
		"many: fn ({params}) -> u32 {{ return p0; }}\nmain: fn () -> void {{ let x: u32 = many({args}); }}"
	);
	let program = compile_to_besl(&source, Program::new(&builtins)).expect("lexes");
	assert!(matches!(
		ExecutableProgram::compile(&program),
		Err(VmError::UnsupportedExpression { .. })
	));
}

// 11. VM `clamp()` on inverted (min > max) or NaN bounds does not panic.
#[test]
fn clamp_with_inverted_and_nan_bounds_never_panics() {
	let source = r#"
		Result: struct {
			f_inv: f32,
			f_nan: f32,
			u_inv: u32,
			i_inv: i32,
			v_inv: vec2u,
		}
		result: descriptor<{ type: Result, binding: 0, access: write }>;

		main: fn () -> void {
			let zero: f32 = 0.0;
			let nan: f32 = zero / zero;
			result.f_inv = clamp(5.0, 10.0, 2.0);
			result.f_nan = clamp(5.0, nan, 2.0);
			result.u_inv = clamp(5, 10, 2);
			let neg_lo: i32 = 10;
			let neg_hi: i32 = -2;
			let neg_v: i32 = 5;
			result.i_inv = clamp(neg_v, neg_lo, neg_hi);
			result.v_inv = clamp(vec2u(5, 5), vec2u(10, 10), vec2u(2, 2));
		}
	"#;
	let executable = compile_vm(source).expect("compiles");
	let mut result = executable.buffer("result");
	let mut descriptors = executable.bindings();
	descriptors.bind_buffer("result", &mut result);
	executable.run_main(&mut descriptors).expect("should not panic");

	// `min(max(x, lo), hi)` returns `hi` when `lo > hi`.
	assert_eq!(result.read("f_inv"), Ok(Value::F32(2.0)));
	assert_eq!(result.read("u_inv"), Ok(Value::U32(2)));
	assert_eq!(result.read("i_inv"), Ok(Value::I32(-2)));
	assert_eq!(result.read("v_inv"), Ok(Value::Vec2U([2, 2])));
}

// 12. VM linear texture sampling with Inf / huge / NaN UV never overflows i64.
#[test]
fn linear_and_nearest_texture_sampling_with_non_finite_and_huge_uvs_never_panics() {
	let source = r#"
		Result: struct { pos_inf: vec4f, neg_inf: vec4f, nan_uv: vec4f, huge_uv: vec4f }
		tex: descriptor<{ type: Texture2D, binding: 0, access: read }>;
		result: descriptor<{ type: Result, binding: 1, access: write }>;

		main: fn () -> void {
			let zero: f32 = 0.0;
			let pos_inf: f32 = 1.0 / zero;
			let neg_inf: f32 = -1.0 / zero;
			let nan: f32 = zero / zero;
			result.pos_inf = sample(tex, vec2f(pos_inf, pos_inf));
			result.neg_inf = sample(tex, vec2f(neg_inf, neg_inf));
			result.nan_uv = sample(tex, vec2f(nan, nan));
			result.huge_uv = sample(tex, vec2f(1000000000000000000000000000000.0, 0.0));
		}
	"#;
	let executable = compile_vm(source).expect("compiles");
	let mut tex = Texture::from_texels(2, 2, &[[1.0, 0.0, 0.0, 1.0]; 4]);
	let mut result = executable.buffer("result");
	let mut descriptors = executable.bindings();
	descriptors.bind_texture_with_sampler("tex", &mut tex, Sampler::default());
	descriptors.bind_buffer("result", &mut result);
	executable.run_main(&mut descriptors).expect("linear sampling should not panic");
	assert_eq!(result.read("pos_inf"), Ok(Value::Vec4F([1.0, 0.0, 0.0, 1.0])));
	assert_eq!(result.read("huge_uv"), Ok(Value::Vec4F([1.0, 0.0, 0.0, 1.0])));
}

// 13. Runtime OOM via unbounded workgroup, task_payload, and output declarations.
#[test]
fn oversized_workgroup_task_payload_and_output_arrays_are_rejected() {
	let builtins = Builtins::new();
	for source in [
		"shared: workgroup<u32, 100000000>; main: fn () -> void { shared[0] = 1; }",
		"payload: task_payload<u32, 100000000>; main: fn () -> void { payload[0] = 1; }",
		"out_val: output<u32, 0, 100000000>; main: fn () -> void { out_val[0] = 1; }",
	] {
		let program = compile_to_besl(source, Program::new(&builtins)).expect("lexes");
		assert!(
			matches!(
				ExecutableProgram::compile(&program),
				Err(VmError::StorageLimitExceeded { .. })
			),
			"expected StorageLimitExceeded for `{source}`"
		);
	}
}

// 14. `guard_image_bounds` rejected in non-void helpers and closest-hit `main`.
#[test]
fn guard_image_bounds_is_rejected_in_non_void_and_closest_hit_functions() {
	let builtins = Builtins::new();

	let non_void_helper = r#"
		img: descriptor<{ type: StorageImage<rgba16f>, binding: 0, access: write }>;
		helper: fn () -> u32 {
			guard_image_bounds(img, vec2u(99, 99));
			return 42;
		}
		main: fn () -> void {
			let x: u32 = helper();
		}
	"#;
	let program = compile_to_besl(non_void_helper, Program::new(&builtins)).expect("lexes");
	assert!(matches!(
		ExecutableProgram::compile(&program),
		Err(VmError::UnsupportedStatement { .. })
	));

	let closest_hit = r#"
		Payload: struct { value: f32 }
		img: descriptor<{ type: StorageImage<rgba16f>, binding: 0, access: write }>;
		main: fn (payload: Payload) -> Payload {
			guard_image_bounds(img, vec2u(99, 99));
			return payload;
		}
	"#;
	let program = compile_to_besl(closest_hit, Program::new(&builtins)).expect("lexes");
	assert!(matches!(
		ExecutableProgram::compile(&program),
		Err(VmError::UnsupportedStatement { .. })
	));
}

// 15. `run_lane` rejects `subgroup_size == 0` and `subgroup_size > 128` without div-by-zero panic.
#[test]
fn run_lane_validates_subgroup_size() {
	let source = r#"
		Result: struct { lane: u32 }
		result: descriptor<{ type: Result, binding: 0, access: write }>;
		main: fn () -> void {
			result.lane = subgroup_lane_index();
		}
	"#;
	let executable = compile_vm(source).expect("compiles");
	let mut result = executable.buffer("result");
	let mut descriptors = executable.bindings();
	descriptors.bind_buffer("result", &mut result);

	for invalid_size in [0, 129, u32::MAX] {
		let config = ExecutionConfig {
			subgroup_size: invalid_size,
			..ExecutionConfig::default()
		};
		assert_eq!(
			executable.run_lane(&mut descriptors, &config, Lane::default()),
			Err(VmError::InvalidSubgroupSize { size: invalid_size })
		);
	}
}

// 16. Unchecked u32 overflows in `flatten_descriptor_sets` and tile origin.
#[test]
fn flatten_descriptor_sets_and_tile_origin_do_not_overflow() {
	let builtins = Builtins::new();
	let source = r#"
		SetA: layer {
			a: descriptor<{ type: Texture2D, binding: 0, access: read, count: 4000000000 }>;
		}
		SetB: layer {
			b: descriptor<{ type: Texture2D, binding: 0, access: read, count: 4000000000 }>;
		}
		main: fn (a: SetA, b: SetB) -> void {}
	"#;
	let mut program = compile_to_besl(source, Program::new(&builtins)).expect("lexes");
	program.flatten_descriptor_sets();

	// Tile origin multiplication `u32::MAX * 8` must not overflow or panic.
	let tile_source = r#"
		color: output<vec4f, 0>;
		main: fn () -> void {
			write(color, vec2u(0, 0), vec4f(1.0, 0.0, 0.0, 1.0));
		}
	"#;
	let executable = compile_vm(tile_source).expect("compiles");
	let mut image = Texture::new(8, 8).expect("texture");
	let mut descriptors = executable.bindings();
	descriptors.bind_output_image(0, &mut image);
	let config = ExecutionConfig {
		tile: Some(TileInvocation {
			position: [u32::MAX, 0],
			size: 8,
			extent: [8, 8],
		}),
		..ExecutionConfig::default()
	};
	assert!(matches!(
		executable.run_lane(&mut descriptors, &config, Lane::default()),
		Err(VmError::TileWriteOutsideTile { .. })
	));
}

// 17. Unbounded module loading loop in `ModuleLoader::load`.
#[test]
fn module_loader_bounds_nesting_depth_and_total_modules() {
	// Infinite nesting chain: every module declares `child: mod;`.
	let err = ModuleLoader::load("child: mod;\nmain: fn () -> void {}", |file| {
		file.ends_with(".besl")
			.then(|| "child: mod;".to_string())
			.filter(|_| !file.ends_with("/mod.besl"))
	})
	.expect_err("infinite nested modules must fail");
	assert!(matches!(err, CompilationError::Lex(_)));

	// Flat fan-out exceeding MAX_LOADED_MODULES (256).
	let mut root = String::new();
	for i in 0..300 {
		root.push_str(&format!("m{i}: mod;\n"));
	}
	root.push_str("main: fn () -> void {}\n");
	let err = ModuleLoader::load(&root, |file| {
		(!file.ends_with("/mod.besl")).then(|| "X: const u32 = 1;".to_string())
	})
	.expect_err("too many modules must fail");
	assert!(matches!(err, CompilationError::Lex(_)));
}

// 18. Semantic/validation gaps:
// (a) indexing non-array scalar buffer members,
// (b) malformed numeric literals (".", "...", "1.2.3"),
// (c) Value::U8 and Value::U16 comparisons,
// (d) duplicate same-scope struct names.
#[test]
fn indexing_non_array_buffer_scalar_member_is_rejected() {
	let builtins = Builtins::new();
	let source = r#"
		Data: struct { scalar: f32 }
		data: descriptor<{ type: Data, binding: 0, access: read }>;
		main: fn () -> void {
			let v: f32 = data.scalar[0];
		}
	"#;
	let program = compile_to_besl(source, Program::new(&builtins)).expect("lexes");
	assert!(matches!(
		ExecutableProgram::compile(&program),
		Err(VmError::UnsupportedExpression { .. })
	));
}

#[test]
fn malformed_dot_literals_are_rejected_by_parser() {
	for literal in [".", "...", "1.2.3", "..5"] {
		let source = format!("main: fn () -> void {{ let x: f32 = {literal}; }}");
		assert!(parse(&source).is_err(), "expected parser rejection for literal `{literal}`");
	}
}

#[test]
fn u8_and_u16_comparisons_work_in_vm() {
	let source = r#"
		Inputs: struct { a8: u8, b8: u8, a16: u16, b16: u16 }
		Result: struct { lt8: u32, eq8: u32, gt16: u32, le16: u32 }
		inputs: descriptor<{ type: Inputs, binding: 0, access: read }>;
		result: descriptor<{ type: Result, binding: 1, access: write }>;

		main: fn () -> void {
			result.lt8 = when inputs.a8 < inputs.b8 { true => 1, false => 0 };
			result.eq8 = when inputs.a8 == inputs.a8 { true => 1, false => 0 };
			result.gt16 = when inputs.b16 > inputs.a16 { true => 1, false => 0 };
			result.le16 = when inputs.a16 <= inputs.b16 { true => 1, false => 0 };
		}
	"#;
	let executable = compile_vm(source).expect("compiles");
	let mut inputs = executable.buffer("inputs");
	let mut result = executable.buffer("result");
	inputs.write("a8", Value::U8(3)).unwrap();
	inputs.write("b8", Value::U8(9)).unwrap();
	inputs.write("a16", Value::U16(100)).unwrap();
	inputs.write("b16", Value::U16(500)).unwrap();

	let mut descriptors = executable.bindings();
	descriptors.bind_buffer("inputs", &mut inputs);
	descriptors.bind_buffer("result", &mut result);
	executable.run_main(&mut descriptors).expect("runs");

	assert_eq!(result.read("lt8"), Ok(Value::U32(1)));
	assert_eq!(result.read("eq8"), Ok(Value::U32(1)));
	assert_eq!(result.read("gt16"), Ok(Value::U32(1)));
	assert_eq!(result.read("le16"), Ok(Value::U32(1)));
}

#[test]
fn duplicate_same_scope_struct_names_are_rejected() {
	let builtins = Builtins::new();
	let duplicate_root = r#"
		Item: struct { a: f32 }
		Item: struct { b: u32 }
		main: fn () -> void {}
	"#;
	assert!(matches!(
		compile_to_besl(duplicate_root, Program::new(&builtins)),
		Err(CompilationError::Lex(_))
	));

	let duplicate_in_module = r#"
		m: mod {
			Item: struct { a: f32 }
			Item: struct { b: u32 }
		}
		main: fn () -> void {}
	"#;
	assert!(matches!(
		compile_to_besl(duplicate_in_module, Program::new(&builtins)),
		Err(CompilationError::Lex(_))
	));

	// Distinct struct names across scopes remain valid.
	let distinct_names = r#"
		ItemA: struct { a: f32 }
		m: mod {
			ItemB: struct { b: u32 }
		}
		main: fn () -> void {
			let x: ItemA = ItemA(1.0);
			let y: m::ItemB = m::ItemB(2);
		}
	"#;
	assert!(compile_to_besl(distinct_names, Program::new(&builtins)).is_ok());
}
