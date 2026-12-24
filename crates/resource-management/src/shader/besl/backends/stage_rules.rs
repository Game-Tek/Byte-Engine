//! Checks the rules each shader stage sets on the code it runs, before a backend lowers a program.
//!
//! Backends report a failed lowering without saying why, so the rules a shader author can break are checked here
//! first, each with an error that names the rule and how to fix it.

use super::{RAY_TRACING_STAGE_INTRINSICS, SUBGROUP_INTRINSICS, any_code_node, tile::TILE_ENTRY_DOCS_PATH};
use crate::shader::generator::Stages;

const RAY_TRACING_ENTRY_DOCS_PATH: &str = "reference/besl/interface#ray-tracing-entry-points";
const SCREEN_ENTRY_DOCS_PATH: &str = "reference/besl/interface#screen-entry-points";
const RAY_QUERIES_DOCS_PATH: &str = "reference/besl/intrinsics#ray-queries";
const RAY_GENERATION_DOCS_PATH: &str = "reference/besl/intrinsics#ray-generation-stage";
const CLOSEST_HIT_DOCS_PATH: &str = "reference/besl/intrinsics#closest-hit-stage";
const INPUT_ATTACHMENTS_DOCS_PATH: &str = "reference/besl/interface#input-attachments";
const BAIL_OUT_DOCS_PATH: &str = "reference/besl/language#bail-out-of-a-fragment";
const EARLY_FRAGMENT_TESTS_DOCS_PATH: &str = "reference/besl/interface#early-fragment-tests";

/// The calls that read compute invocation values, which ray tracing stages don't have.
const COMPUTE_INVOCATION_INTRINSICS: [&str; 5] = [
	"thread_id",
	"thread_layer",
	"thread_idx",
	"threadgroup_position",
	"thread_position",
];

/// Checks that `program`, lowered for `stage`, follows the rules of its stage. The rules hold on every platform.
///
/// A program that breaks a rule fails with an error that names the rule and the fix, instead of the generic failure
/// a backend reports. `name` names the shader in the errors. Call it before a backend lowers `program`; next, lower
/// the program with [`super::platform::Generator::lower`].
pub(crate) fn validate_stage(stage: Stages, name: &str, program: &besl::Program) -> Result<(), String> {
	let Some(main) = program.get_main() else {
		return Ok(());
	};

	validate_entry_point(program, stage, name, &main)?;
	validate_bail_out(program, stage, name, &main)?;
	if matches!(stage, Stages::ClosestHit) {
		validate_closest_hit_descriptors(name, program)?;
	}
	match stage {
		Stages::Fragment { early_fragment_tests } => {
			if early_fragment_tests {
				validate_early_fragment_tests(name, program, &main)?;
			}
		}
		Stages::Screen => validate_screen_inputs(name, program, &main)?,
		Stages::Tile { tile, local_size } => validate_tile_input_attachments(tile, local_size, name, program)?,
		_ => validate_no_input_attachments(stage, name, program)?,
	}

	// The first rule the code breaks, found by one walk over `main` and every function it calls.
	let mut violation = None;
	any_code_node(program, &main, true, &mut |node| {
		violation = code_violation(program, stage, name, node);
		violation.is_some()
	});
	violation.map_or(Ok(()), Err)
}

/// Rejects a `main` declared `-> T | ()` outside a fragment stage. The lexer lets only bailing functions bail out and
/// call bailing functions, so with a non-bailing `main` no bail-out can run in another stage.
fn validate_bail_out(program: &besl::Program, stage: Stages, name: &str, main: &besl::NodeId) -> Result<(), String> {
	if matches!(stage, Stages::Fragment { .. } | Stages::Screen) || !matches!(program[main].node(), besl::Nodes::Function(f) if f.bails) {
		return Ok(());
	}
	Err(format!(
		"{stage} shader `{name}` returns `| ()` from `main`. The most likely cause is fragment code moved into another stage, which has no fragment to bail out of. Remove `| ()` and the `return ();` statements, and skip the stage's work with a plain `return` instead. See {}.",
		crate::online_docs_url(BAIL_OUT_DOCS_PATH),
		stage = stage_name(stage),
	))
}

/// Checks the signature that normalization leaves on a ray tracing `main`: a closest hit takes its payload and returns
/// it, and a ray generation shader takes and returns nothing.
fn validate_entry_point(program: &besl::Program, stage: Stages, name: &str, main: &besl::NodeId) -> Result<(), String> {
	let main = &program[main];
	let besl::Nodes::Function(main_fn) = main.node() else {
		return Ok(());
	};
	let (params, return_type) = (&main_fn.params, &main_fn.return_type);
	let docs = || crate::online_docs_url(RAY_TRACING_ENTRY_DOCS_PATH);
	match stage {
		Stages::ClosestHit => {
			let takes_payload = matches!(
				params.as_slice(),
				[payload] if matches!(program[payload].node(), besl::Nodes::Parameter { r#type, .. } if r#type == return_type)
			);
			if takes_payload {
				Ok(())
			} else {
				Err(format!(
					"Closest-hit shader `{name}` has a `main` that doesn't take and return its payload. The most likely cause is a `main` without a payload parameter, with a parameter after the payload, or with a return type other than the payload's. Declare `main: fn (input: StageInput, payload: P) -> P`, where `P` is the payload struct. See {}.",
					docs()
				))
			}
		}
		Stages::RayGeneration => {
			if params.is_empty() && program.name(*return_type) == Some("void") {
				Ok(())
			} else {
				Err(format!(
					"Ray generation shader `{name}` has a `main` that takes a parameter or returns a value. The most likely cause is a closest-hit `main` baked with the `RayGeneration` stage. Declare `main: fn (input: StageInput) -> void`, or set `stage` to `ClosestHit` in the shader's `.besl.bead` file. See {}.",
					docs()
				))
			}
		}
		_ => Ok(()),
	}
}

/// Rejects a closest hit that declares descriptors itself. Its sets must be the first sets of the ray generation
/// shader, which only the layers both shaders take can declare.
fn validate_closest_hit_descriptors(name: &str, program: &besl::Program) -> Result<(), String> {
	let sets = crate::shader::besl::evaluation::collect_set_nodes(program, &program.root())?;
	let Some(own) = sets
		.iter()
		.filter(|set| set.layout.is_none())
		.flat_map(|set| &set.nodes)
		.next()
	else {
		return Ok(());
	};
	let own = &program[own];
	let binding = own.get_name().map(|name| program.text(name)).unwrap_or("<unnamed>");
	Err(format!(
		"Closest-hit shader `{name}` declares descriptor `{binding}` itself. The most likely cause is a descriptor declared in the shader instead of in a layer, which gives the closest hit a set that the ray generation shader doesn't have. Move `{binding}` to a layer that the ray generation shader's `main` takes, and take that layer in this shader's `main` too. See {}.",
		crate::online_docs_url(RAY_TRACING_ENTRY_DOCS_PATH)
	))
}

/// Rejects an input attachment in the sets of a shader that isn't a fragment or tile shader, the only stages that
/// run inside a render pass over pixel attachments. The sets are those `main` takes, whether or not code reads the
/// attachment, because the backends declare a set's every binding.
fn validate_no_input_attachments(stage: Stages, name: &str, program: &besl::Program) -> Result<(), String> {
	let sets = crate::shader::besl::evaluation::collect_set_nodes(program, &program.root())?;
	let Some(attachment) = sets.iter().flat_map(|set| &set.nodes).find(|node| {
		matches!(
			program[*node].node(),
			besl::Nodes::Binding(binding) if matches!(binding.r#type, besl::BindingTypes::InputAttachment { .. })
		)
	}) else {
		return Ok(());
	};
	let attachment = program[attachment].get_name().map_or("<unnamed>", |name| program.text(name));
	Err(format!(
		"{stage} shader `{name}` declares input attachment `{attachment}`. The most likely cause is a layer with an input attachment taken by a shader that doesn't shade a pixel, or a `.besl.bead` file with the wrong `stage`. Read the attachment only in a `Fragment` or `Tile` shader: move `{attachment}` to a layer only fragment or tile shaders take, or set `stage` to `Fragment` or `Tile`. See {}.",
		crate::online_docs_url(INPUT_ATTACHMENTS_DOCS_PATH),
		stage = stage_name(stage),
	))
}

/// Reports whether `main` returns a `depth` output, which replaces the draw's depth, so the depth test must wait for it.
pub(crate) fn returns_depth(program: &besl::Program, main: &besl::NodeId) -> bool {
	crate::shader::generator::ordered_shader_nodes(program, main, "BESL")
		.iter()
		.any(|node| matches!(program[node].node(), besl::Nodes::Output { name, .. } if besl::is_fragment_depth_output(program.text(*name))))
}

/// Rejects the inputs a screen shader has no geometry to take: `interface` fields and the primitive index.
fn validate_screen_inputs(name: &str, program: &besl::Program, main: &besl::NodeId) -> Result<(), String> {
	let nodes = crate::shader::generator::ordered_shader_nodes(program, main, "BESL");
	let Some(input) = nodes.iter().find_map(|node| match program[node].node() {
		besl::Nodes::Input { name, .. } => Some(program.text(*name)).filter(|name| *name != besl::PIXEL_BUILTIN),
		_ => None,
	}) else {
		return Ok(());
	};
	// Authors know these inputs by the names they wrote, not by the ones linking gives them.
	let input = match input {
		besl::PRIMITIVE_INDEX_BUILTIN => "primitive_index",
		_ => input.trim_start_matches("_besl_interface_"),
	};
	Err(format!(
		"Screen shader `{name}` reads geometry input `{input}`. The most likely cause is a fragment shader moved to the `Screen` stage, whose draws have no vertices or primitives to supply values. Compute the value from `input.pixel`, or set `stage` to `Fragment` if the shader shades geometry. See {}.",
		crate::online_docs_url(SCREEN_ENTRY_DOCS_PATH),
	))
}

/// Rejects a `depth` output from a fragment stage with early fragment tests: the tests run on the rasterized depth
/// before the shader could replace it.
fn validate_early_fragment_tests(name: &str, program: &besl::Program, main: &besl::NodeId) -> Result<(), String> {
	if !returns_depth(program, main) {
		return Ok(());
	}
	Err(format!(
		"Fragment shader `{name}` returns a `depth` output but runs early fragment tests. The most likely cause is early fragment tests turned on for a shader that replaces its fragments' depth, which the tests compare before the shader runs. Remove the `depth` field from the output record, or turn early fragment tests off for this shader. See {}.",
		crate::online_docs_url(EARLY_FRAGMENT_TESTS_DOCS_PATH),
	))
}

/// Checks the extra rules a tile shader's input attachments must satisfy: one thread per tile pixel so `load` reads
/// the thread's own pixel in the implicit imageblock, and no `r32ui` input attachment sharing a color slot with a
/// `vec4f` output.
fn validate_tile_input_attachments(
	tile: u32,
	local_size: utils::Extent,
	name: &str,
	program: &besl::Program,
) -> Result<(), String> {
	let sets = crate::shader::besl::evaluation::collect_set_nodes(program, &program.root())?;
	let mut input_attachments = Vec::new();
	for node in sets.iter().flat_map(|set| &set.nodes) {
		if let besl::Nodes::Binding(binding) = program[*node].node()
			&& let besl::BindingTypes::InputAttachment { texels, attachment } = binding.r#type
		{
			input_attachments.push((program.text(binding.name), texels, attachment));
		}
	}
	if input_attachments.is_empty() {
		return Ok(());
	}
	if local_size.width() != tile || local_size.height() != tile {
		let (first, _, _) = input_attachments[0];
		return Err(format!(
			"Tile shader `{name}` declares input attachment `{first}` with workgroup {}x{} on a {tile}x{tile} tile. The most likely cause is a workgroup smaller than the tile size, so `load` has no unique pixel per thread. Match `local_size` to `tile` ({tile}x{tile}), or remove the input attachment. See {}.",
			local_size.width(),
			local_size.height(),
			crate::online_docs_url(INPUT_ATTACHMENTS_DOCS_PATH),
		));
	}
	// An implicit imageblock cannot bind both `uint` (`r32ui`) and `float4` (`output<vec4f, N>`) to the same color index.
	let mut output_locations: [Option<&str>; 8] = [None; 8];
	for output in super::tile::collect_outputs(program) {
		if let besl::Nodes::Output {
			name: output_name,
			location,
			..
		} = program[output].node()
			&& let Some(slot) = output_locations.get_mut(usize::from(*location))
		{
			*slot = Some(program.text(*output_name));
		}
	}
	for (binding_name, texels, attachment) in input_attachments {
		if texels.is_some()
			&& let Some(Some(output_name)) = output_locations.get(usize::from(attachment))
		{
			return Err(format!(
				"Tile shader `{name}` reads unsigned input attachment `{binding_name}` and writes `vec4f` output `{output_name}` at attachment {attachment}. The most likely cause is an `r32ui` input attachment sharing a color slot with a floating-point output, which cannot share one imageblock member. Give `{output_name}` a different color attachment location. See {}.",
				crate::online_docs_url(TILE_ENTRY_DOCS_PATH),
			));
		}
	}
	Ok(())
}

/// Returns the error for the stage rule that `node` breaks, or `None` when it breaks none.
fn code_violation(program: &besl::Program, stage: Stages, name: &str, node: &besl::NodeId) -> Option<String> {
	let stage_name = stage_name(stage);
	let ray_tracing_docs = || crate::online_docs_url(RAY_TRACING_ENTRY_DOCS_PATH);
	let tile_docs = || crate::online_docs_url(TILE_ENTRY_DOCS_PATH);
	match program[node].node() {
		besl::Nodes::Expression(besl::Expressions::IntrinsicCall(call)) => {
			let intrinsic = &program[call.intrinsic];
			let call_name = intrinsic.get_name().map(|name| program.text(name))?;
			if call_name == "write" && writes_output_overload(program, &intrinsic) {
				return output_write_violation(program, stage, name, call.arguments.first()?);
			}
			call_violation(stage, name, call_name)
		}
		besl::Nodes::Workgroup {
			name: storage, format, ..
		} if matches!(stage, Stages::Tile { .. })
			&& super::tile::workgroup_bytes(program.name(*format).unwrap_or_default()).is_none() =>
		{
			Some(format!(
				"Tile shader `{name}` declares workgroup storage `{storage}` of type `{format}`. The most likely cause is a struct or matrix shared through workgroup storage, whose size a Metal render pass can't reserve for its tile function. Share scalars or vectors, one `workgroup` declaration per field. See {}.",
				tile_docs(),
				format = program.name(*format).unwrap_or("unnamed"),
				storage = program.text(*storage),
			))
		}
		besl::Nodes::Workgroup { name: storage, .. } if matches!(stage, Stages::Screen) => Some(format!(
			"Screen shader `{name}` uses workgroup storage `{storage}`. The most likely cause is compute code moved into a screen shader, whose pixels share no workgroup. Use a local variable, or set `stage` to `Tile` or `Compute` to share values between pixels. See {}.",
			crate::online_docs_url(SCREEN_ENTRY_DOCS_PATH),
			storage = program.text(*storage),
		)),
		besl::Nodes::Workgroup { name: storage, .. } if stage.is_ray_tracing() => Some(format!(
			"{stage_name} shader `{name}` uses workgroup storage `{storage}`. The most likely cause is compute code moved into a ray tracing shader, whose invocations share no workgroup. Use a local variable or a buffer instead. See {}.",
			ray_tracing_docs(),
			storage = program.text(*storage),
		)),
		_ => None,
	}
}

/// Reports whether `intrinsic` is the `write` overload that takes a tile shader's output instead of a storage image.
fn writes_output_overload(program: &besl::Program, intrinsic: &besl::Node) -> bool {
	let besl::Nodes::Intrinsic { elements, .. } = intrinsic.node() else {
		return false;
	};
	elements
		.first()
		.is_some_and(|parameter| program.name(*parameter) == Some("output"))
}

/// Returns the error for a `write` of a `vec4f` value as a tile output, unless a tile shader writes one of its outputs.
fn output_write_violation(program: &besl::Program, stage: Stages, name: &str, target: &besl::NodeId) -> Option<String> {
	let docs = crate::online_docs_url(TILE_ENTRY_DOCS_PATH);
	if besl::referenced_output(program, target).is_none() {
		return Some(format!(
			"Shader `{name}` calls `write` with a value as its first argument. The most likely cause is a local variable passed where a storage image or tile output belongs. Pass a `StorageImage` descriptor, or in a tile shader one of its `output` declarations. See {docs}."
		));
	}
	if matches!(stage, Stages::Tile { .. }) {
		None
	} else {
		Some(format!(
			"{stage} shader `{name}` writes an `output` with `write`. The most likely cause is tile code in another stage: only tile shaders write outputs at a pixel. Set `stage` to `Tile` in the shader's `.besl.bead` file, or write a `StorageImage` descriptor instead. See {docs}.",
			stage = stage_name(stage)
		))
	}
}

/// Returns the error for a call to the intrinsic named `call` that `stage` doesn't allow, or `None`.
fn call_violation(stage: Stages, name: &str, call: &str) -> Option<String> {
	let stage_name = stage_name(stage);
	let is_tile = matches!(stage, Stages::Tile { .. });
	let tile_docs = || crate::online_docs_url(TILE_ENTRY_DOCS_PATH);
	if call == "output_extent" && !is_tile {
		return Some(format!(
			"{stage_name} shader `{name}` reads `{call}`. The most likely cause is tile code in another stage: only tile shaders have an output extent. Set `stage` to `Tile` in the shader's `.besl.bead` file, or pass the value in a push constant. See {}.",
			tile_docs()
		));
	}
	if is_tile && matches!(call, "fwidth" | "dfdx" | "dfdy" | "sample") {
		return Some(format!(
			"Tile shader `{name}` calls `{call}`. The most likely cause is fragment code moved into a tile shader, which has no screen derivatives. Sample with `texture_lod` instead. See {}.",
			tile_docs()
		));
	}
	// `thread_id` is the exception: it names the pixel, as it does in a fragment shader.
	if matches!(stage, Stages::Screen)
		&& call != "thread_id"
		&& (call == "workgroup_barrier"
			|| SUBGROUP_INTRINSICS.contains(&call)
			|| COMPUTE_INVOCATION_INTRINSICS.contains(&call))
	{
		return Some(format!(
			"Screen shader `{name}` calls `{call}`. The most likely cause is compute code moved into a screen shader, whose pixels share no workgroup or subgroup. Read the pixel from `input.pixel`, or set `stage` to `Tile` or `Compute` if the shader needs a workgroup. See {}.",
			crate::online_docs_url(SCREEN_ENTRY_DOCS_PATH)
		));
	}
	match call {
		"invoke" if !matches!(stage, Stages::RayGeneration) => Some(format!(
			"{stage_name} shader `{name}` calls `invoke`. The most likely cause is shading code outside the ray generation shader, the only stage with a shader binding table to run closest hits from. Call `invoke` only in `RayGeneration` shaders. See {}.",
			crate::online_docs_url(RAY_GENERATION_DOCS_PATH)
		)),
		"intersect" | "trace_occlusion" if !matches!(stage, Stages::Compute { .. } | Stages::RayGeneration) => Some(format!(
			"{stage_name} shader `{name}` calls `{call}`. The most likely cause is a ray query in a stage that can't trace rays: only compute and ray generation shaders can. Trace the ray in a `Compute` or `RayGeneration` shader, and pass the result to this one. See {}.",
			crate::online_docs_url(RAY_QUERIES_DOCS_PATH)
		)),
		"launch_index" | "launch_size" if !matches!(stage, Stages::RayGeneration) => Some(format!(
			"{stage_name} shader `{name}` reads `{call}`. The most likely cause is a launch value read outside a ray generation shader, the only stage that runs on a launch grid. Read it in the `RayGeneration` shader, and pass it on in the payload or a buffer. See {}.",
			crate::online_docs_url(RAY_GENERATION_DOCS_PATH)
		)),
		call if RAY_TRACING_STAGE_INTRINSICS.contains(&call)
			&& !matches!(call, "invoke" | "launch_index" | "launch_size")
			&& !matches!(stage, Stages::ClosestHit) =>
		{
			Some(format!(
				"{stage_name} shader `{name}` reads `{call}`. The most likely cause is a hit value read outside a closest-hit shader, the only stage that shades a hit. Read the matching member of the `Hit` that `intersect` returns instead, such as `hit.distance` for `hit_distance`. See {}.",
				crate::online_docs_url(CLOSEST_HIT_DOCS_PATH)
			))
		}
		call if stage.is_ray_tracing()
			&& (call == "workgroup_barrier"
				|| SUBGROUP_INTRINSICS.contains(&call)
				|| COMPUTE_INVOCATION_INTRINSICS.contains(&call)) =>
		{
			Some(format!(
				"{stage_name} shader `{name}` calls `{call}`. The most likely cause is compute code moved into a ray tracing shader, whose invocations share no workgroup or subgroup. Remove the call, and run the code that needs it in a `Compute` shader. See {}.",
				crate::online_docs_url(RAY_TRACING_ENTRY_DOCS_PATH)
			))
		}
		_ => None,
	}
}

/// Returns the name a `.besl.bead` file gives `stage`.
fn stage_name(stage: Stages) -> &'static str {
	match stage {
		Stages::Vertex => "Vertex",
		Stages::Fragment { .. } => "Fragment",
		Stages::Screen => "Screen",
		Stages::Compute { .. } => "Compute",
		Stages::Tile { .. } => "Tile",
		Stages::Task { .. } => "Task",
		Stages::Mesh { .. } => "Mesh",
		Stages::RayGeneration => "RayGeneration",
		Stages::ClosestHit => "ClosestHit",
	}
}

#[cfg(test)]
mod tests {
	use super::*;
	use super::super::{FRAGMENT_DEPTH_OUTPUT_FRAGMENT, FRAGMENT_PIXEL_FRAGMENT};

	/// The declarations every fixture reads: the payload closest hits take and return, and the layer of the scene ray
	/// queries test, which every fixture's `main` takes as `world`.
	const PRELUDE: &str = "SurfaceHit: struct { albedo: vec3f, distance: f32, }\nWorld: layer { scene: descriptor<{ type: AccelerationStructure, binding: 0, access: read }>; }\n";

	/// Links `source` after [`PRELUDE`], with `world: World` added to its `main`, and checks it for `stage`.
	fn validate(stage: Stages, source: &str) -> Result<(), String> {
		let builtins = besl::Builtins::new();
		let source = source.replacen("main: fn ()", "main: fn (world: World)", 1).replacen(
			"main: fn (input: StageInput)",
			"main: fn (input: StageInput, world: World)",
			1,
		);
		let source = source
			.replacen(
				"main: fn (payload: SurfaceHit)",
				"main: fn (payload: SurfaceHit, world: World)",
				1,
			)
			.replacen(
				"main: fn (input: StageInput, payload: SurfaceHit)",
				"main: fn (input: StageInput, payload: SurfaceHit, world: World)",
				1,
			);
		let program = besl::compile_to_besl(&format!("{PRELUDE}{source}"), besl::Program::new(&builtins))
			.unwrap_or_else(|error| panic!("Expected the fixture to link ({error:?}): {source}"));
		validate_stage(stage, "fixture", &program)
	}

	/// Asserts that checking `source` for `stage` fails with an error that contains `expected` and links to the
	/// rule it breaks.
	fn assert_rejected(stage: Stages, source: &str, expected: &str) {
		let error = validate(stage, source).expect_err(&format!(
			"Expected `{expected}` to be rejected in {}: {source}",
			stage_name(stage)
		));
		assert!(error.contains(expected), "Expected an error about `{expected}`, got: {error}");
		assert!(
			error.contains("The most likely cause"),
			"The error should name its cause: {error}"
		);
		assert!(
			error.contains("reference/besl/"),
			"The error should link to the rule it breaks: {error}"
		);
	}

	#[test]
	fn ray_tracing_shaders_that_follow_their_stage_rules_are_accepted() {
		let compute = Stages::Compute {
			local_size: utils::Extent::line(64),
		};
		let shaders = [
			(
				Stages::RayGeneration,
				"main: fn (input: StageInput) -> void { let hit: Hit = intersect(world.scene, 255, vec3f(f32(input.launch_index.x), 0.0, 0.0), vec3f(0.0, 0.0, 1.0), 0.0, 100.0); let surface: SurfaceHit = invoke(hit, SurfaceHit(vec3f(0.0, 0.0, 0.0), -1.0)); }",
			),
			(
				Stages::ClosestHit,
				"main: fn (input: StageInput, payload: SurfaceHit) -> SurfaceHit { let surface: SurfaceHit = payload; surface.distance = input.hit_distance; return surface; }",
			),
			(
				compute,
				"main: fn () -> void { let blocked: bool = trace_occlusion(world.scene, 255, vec3f(0.0, 0.0, 0.0), vec3f(0.0, 0.0, 1.0), 0.0, 100.0); }",
			),
		];
		for (stage, source) in shaders {
			if let Err(error) = validate(stage, source) {
				panic!("Expected the {} shader to be accepted, got: {error}", stage_name(stage));
			}
		}
	}

	#[test]
	fn shaders_that_break_their_stage_rules_are_rejected() {
		let cases = [
			(
				Stages::Fragment { early_fragment_tests: false },
				"main: fn () -> void { let hit: Hit = intersect(world.scene, 255, vec3f(0.0, 0.0, 0.0), vec3f(0.0, 0.0, 1.0), 0.0, 1.0); }",
				"calls `intersect`",
			),
			(
				Stages::ClosestHit,
				"main: fn (payload: SurfaceHit) -> SurfaceHit { let blocked: bool = trace_occlusion(world.scene, 255, vec3f(0.0, 0.0, 0.0), vec3f(0.0, 0.0, 1.0), 0.0, 1.0); return payload; }",
				"calls `trace_occlusion`",
			),
			(
				Stages::ClosestHit,
				"main: fn (input: StageInput, payload: SurfaceHit) -> SurfaceHit { let hit: Hit = Hit(0, 1.0, 0, 0, 0, vec2f(0.0, 0.0), input.ray_origin, input.ray_direction); return invoke(hit, payload); }",
				"calls `invoke`",
			),
			(
				Stages::Compute {
					local_size: utils::Extent::line(1),
				},
				"main: fn () -> void { let size: vec3u = launch_size(); }",
				"reads `launch_size`",
			),
			(
				Stages::RayGeneration,
				"main: fn () -> void { let distance: f32 = hit_distance(); }",
				"reads `hit_distance`",
			),
			(
				Stages::RayGeneration,
				"main: fn () -> void { workgroup_barrier(); }",
				"calls `workgroup_barrier`",
			),
			(
				Stages::ClosestHit,
				"main: fn (payload: SurfaceHit) -> SurfaceHit { let lane: u32 = subgroup_lane_index(); return payload; }",
				"calls `subgroup_lane_index`",
			),
			(
				Stages::RayGeneration,
				"main: fn () -> void { let id: vec2u = thread_id(); }",
				"calls `thread_id`",
			),
			(
				Stages::RayGeneration,
				"main: fn () -> void | () { return (); }",
				"returns `| ()` from `main`",
			),
			(
				Stages::Tile {
					tile: 16,
					local_size: utils::Extent::square(16),
				},
				"main: fn () -> void | () { return (); }",
				"returns `| ()` from `main`",
			),
			(
				Stages::RayGeneration,
				"scratch: workgroup<f32, 4>; main: fn () -> void { scratch[0] = 1.0; }",
				"uses workgroup storage `scratch`",
			),
			// Ray tracing entry points must match their stage.
			(
				Stages::RayGeneration,
				"main: fn (payload: SurfaceHit) -> SurfaceHit { return payload; }",
				"takes a parameter or returns a value",
			),
			(
				Stages::ClosestHit,
				"main: fn () -> void {}",
				"doesn't take and return its payload",
			),
			(
				Stages::ClosestHit,
				"albedos: descriptor<{ type: vec4f[], binding: 0, access: read }>; main: fn (input: StageInput, payload: SurfaceHit) -> SurfaceHit { let surface: SurfaceHit = payload; surface.distance = albedos[input.hit_geometry_index].x; return surface; }",
				"declares descriptor `",
			),
		];
		for (stage, source, expected) in cases {
			assert_rejected(stage, source, expected);
		}
	}

	/// Verifies an input attachment is allowed in fragment and tile shaders (with matching thread-per-pixel workgroups)
	/// and rejected in compute and vertex shaders, even when never read.
	#[test]
	fn input_attachments_are_declared_only_by_fragment_and_tile_shaders() {
		const ATTACHMENT: &str = "albedo: descriptor<{ type: InputAttachment, binding: 0, access: read, attachment: 0 }>;";
		for stage in [
			Stages::Compute {
				local_size: utils::Extent::line(1),
			},
			Stages::Vertex,
		] {
			assert_rejected(
				stage,
				&format!("{ATTACHMENT} main: fn () -> void {{ let color: vec4f = load(albedo); }}"),
				"declares input attachment `albedo`",
			);
		}
		assert_rejected(
			Stages::Compute {
				local_size: utils::Extent::line(1),
			},
			&format!("{ATTACHMENT} main: fn () -> void {{}}"),
			"declares input attachment `albedo`",
		);
		validate(
			Stages::Fragment { early_fragment_tests: false },
			&format!("{ATTACHMENT} main: fn () -> output {{ color: vec4f }} {{ return {{ color: load(albedo) }}; }}"),
		)
		.expect("Expected a fragment shader to read its input attachment");

		let full_tile = Stages::Tile {
			tile: 16,
			local_size: utils::Extent::square(16),
		};
		let half_tile = Stages::Tile {
			tile: 16,
			local_size: utils::Extent::square(8),
		};
		validate(
			full_tile,
			r#"
			albedo: descriptor<{ type: InputAttachment, binding: 0, access: read, attachment: 1 }>;
			packed: descriptor<{ type: InputAttachment<r32ui>, binding: 1, access: read, attachment: 2 }>;
			lighting: output<vec4f, 0>;
			main: fn (input: StageInput) -> void {
				let a: vec4f = load(albedo);
				let p: vec4u = load(packed);
				write(lighting, input.thread_id, a + vec4f(f32(p.x), 0.0, 0.0, 0.0));
			}
			"#,
		)
		.expect("Expected a 1-thread-per-pixel tile shader to read input attachments");

		// A float input attachment sharing a slot with a vec4f output updates that attachment in-place.
		validate(
			full_tile,
			r#"
			prev: descriptor<{ type: InputAttachment, binding: 0, access: read, attachment: 0 }>;
			lighting: output<vec4f, 0>;
			main: fn (input: StageInput) -> void {
				write(lighting, input.thread_id, load(prev));
			}
			"#,
		)
		.expect("Expected a tile shader to read and write the same float color attachment");

		assert_rejected(
			half_tile,
			r#"
			albedo: descriptor<{ type: InputAttachment, binding: 0, access: read, attachment: 1 }>;
			lighting: output<vec4f, 0>;
			main: fn (input: StageInput) -> void {
				write(lighting, input.thread_id, load(albedo));
			}
			"#,
			"declares input attachment `albedo` with workgroup 8x8 on a 16x16 tile",
		);

		assert_rejected(
			full_tile,
			r#"
			packed: descriptor<{ type: InputAttachment<r32ui>, binding: 0, access: read, attachment: 0 }>;
			lighting: output<vec4f, 0>;
			main: fn (input: StageInput) -> void {
				let p: vec4u = load(packed);
				write(lighting, input.thread_id, vec4f(f32(p.x), 0.0, 0.0, 1.0));
			}
			"#,
			"reads unsigned input attachment `packed` and writes `vec4f` output `lighting` at attachment 0",
		);
	}

	/// Verifies tile shaders allow subgroup intrinsics while still rejecting screen-derivative intrinsics.
	#[test]
	fn tile_shaders_allow_subgroups_and_reject_derivatives() {
		let tile = Stages::Tile {
			tile: 16,
			local_size: utils::Extent::square(16),
		};
		validate(
			tile,
			r#"
			lighting: output<vec4f, 0>;
			main: fn (input: StageInput) -> void {
				let lane: u32 = subgroup_lane_index();
				let mask: vec4u = subgroup_ballot(lane > 0);
				let first: u32 = subgroup_broadcast_u32(mask.x, 0);
				let neighbor: f32 = subgroup_shuffle_xor_f32(f32(first), 1);
				write(lighting, input.thread_id, vec4f(neighbor, 0.0, 0.0, 1.0));
			}
			"#,
		)
		.expect("Expected a tile shader to use subgroup intrinsics");

		assert_rejected(
			tile,
			r#"
			tex: descriptor<{ type: Texture2D, binding: 0, access: read }>;
			lighting: output<vec4f, 0>;
			main: fn (input: StageInput) -> void {
				write(lighting, input.thread_id, sample(tex, vec2f(0.5, 0.5)));
			}
			"#,
			"calls `sample`",
		);
		assert_rejected(
			tile,
			r#"
			lighting: output<vec4f, 0>;
			main: fn (input: StageInput) -> void {
				let d: f32 = fwidth(f32(input.thread_id.x));
				write(lighting, input.thread_id, vec4f(d, 0.0, 0.0, 1.0));
			}
			"#,
			"calls `fwidth`",
		);
		assert_rejected(
			tile,
			r#"
			lighting: output<vec4f, 0>;
			main: fn (input: StageInput) -> void {
				let d: f32 = dfdx(f32(input.thread_id.x));
				write(lighting, input.thread_id, vec4f(d, 0.0, 0.0, 1.0));
			}
			"#,
			"calls `dfdx`",
		);
		assert_rejected(
			tile,
			r#"
			lighting: output<vec4f, 0>;
			main: fn (input: StageInput) -> void {
				let d: f32 = dfdy(f32(input.thread_id.y));
				write(lighting, input.thread_id, vec4f(d, 0.0, 0.0, 1.0));
			}
			"#,
			"calls `dfdy`",
		);
		validate(
			Stages::Fragment { early_fragment_tests: false },
			r#"
			in_pos: input<vec3f, 0>;
			main: fn () -> output { color: vec4f } {
				let s: vec3f = dfdx(in_pos) + dfdy(in_pos);
				return { color: vec4f(s.x, s.y, s.z, 1.0) };
			}
			"#,
		)
		.expect("Expected a fragment shader to call dfdx and dfdy");
	}

	#[test]
	fn screen_shaders_that_follow_their_stage_rules_are_accepted() {
		for source in [
			"Targets: layer { normal: descriptor<{ type: InputAttachment, binding: 0, access: read, attachment: 0 }>; shadow: descriptor<{ type: Texture2D, binding: 1, access: read }>; } main: fn (input: StageInput, targets: Targets) -> output { lit: vec4f } { let far: vec4f = texture_lod(targets.shadow, vec2f(0.9, 0.1), 0.0); return { lit: load(targets.normal) + far + vec4f(f32(input.pixel.x), f32(input.thread_id.y), 0.0, 0.0) }; }",
			"main: fn (input: StageInput) -> output { lit: vec4f, depth: f32 } | () { when input.pixel.x > 4 { true => { return (); } false => {} } return { lit: vec4f(1.0, 0.0, 0.0, 1.0), depth: 0.5 }; }",
		] {
			if let Err(error) = validate(Stages::Screen, source) {
				panic!("Expected the screen shader to be accepted, got: {error}");
			}
		}
	}

	#[test]
	fn screen_shaders_that_need_geometry_or_a_workgroup_are_rejected() {
		const LIT: &str = "return { lit: vec4f(1.0, 0.0, 0.0, 1.0) }; }";
		for (declarations, statement, expected) in [
			("shared_values: workgroup<u32, 64>;", "shared_values[0] = 1;", "workgroup storage `shared_values`"),
			("", "workgroup_barrier();", "calls `workgroup_barrier`"),
			("", "let ballot: vec4u = subgroup_ballot(true);", "calls `subgroup_ballot`"),
			("", "let index: u32 = input.thread_idx;", "calls `thread_idx`"),
			("", "let group: vec2u = input.threadgroup_position;", "calls `threadgroup_position`"),
			("", "let primitive: u32 = input.primitive_index;", "reads geometry input `primitive_index`"),
			("", "let blocked: bool = trace_occlusion(world.scene, 255, vec3f(0.0, 0.0, 0.0), vec3f(0.0, 0.0, 1.0), 0.0, 1.0);", "calls `trace_occlusion`"),
		] {
			assert_rejected(
				Stages::Screen,
				&format!("{declarations} main: fn (input: StageInput) -> output {{ lit: vec4f }} {{ {statement} {LIT}"),
				expected,
			);
		}
		assert_rejected(
			Stages::Screen,
			&format!("main: fn (surface: interface {{ uv: vec2f }}) -> output {{ lit: vec4f }} {{ return {{ lit: vec4f(surface.uv.x, surface.uv.y, 0.0, 1.0) }}; }}"),
			"reads geometry input `uv`",
		);
	}

	/// Rejected pixels must not run a screen shader, so its storage writes land only where the depth test passes. A
	/// shader that returns its depth can't be tested before it runs.
	#[test]
	fn screen_shaders_run_as_fragments_that_test_depth_first_unless_they_return_it() {
		use super::super::platform::PlatformShaderLanguage;
		let builtins = besl::Builtins::new();
		for (outputs, tests_first) in [("{ lit: vec4f }", true), ("{ lit: vec4f, depth: f32 }", false)] {
			let depth = if tests_first { "" } else { ", depth: 0.5" };
			let source = format!("main: fn () -> output {outputs} {{ return {{ lit: vec4f(1.0, 0.0, 0.0, 1.0){depth} }}; }}");
			for language in [PlatformShaderLanguage::Glsl, PlatformShaderLanguage::Hlsl, PlatformShaderLanguage::Msl] {
				let mut program = besl::compile_to_besl(&source, besl::Program::new(&builtins)).expect("the shader should link");
				let lowered = language.lower_stage(Stages::Screen, "fixture", &mut program);
				assert!(
					matches!(lowered, Ok(Stages::Fragment { early_fragment_tests }) if early_fragment_tests == tests_first),
					"{outputs} lowered to {lowered:?}"
				);
			}
		}
	}

	#[test]
	fn early_fragment_tests_reject_a_depth_output() {
		let early = Stages::Fragment {
			early_fragment_tests: true,
		};
		assert_rejected(early, FRAGMENT_DEPTH_OUTPUT_FRAGMENT, "early fragment tests");
		validate(
			Stages::Fragment {
				early_fragment_tests: false,
			},
			FRAGMENT_DEPTH_OUTPUT_FRAGMENT,
		)
		.expect("Expected a fragment without early fragment tests to return its depth");
		validate(early, FRAGMENT_PIXEL_FRAGMENT).expect("Expected a fragment with early fragment tests and no depth output");
	}
}
