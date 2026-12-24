/// The `BESLShaderAssetHandler` struct exists to bake standalone BESL programs into runtime shader resources.
///
/// It applies the asset manager's [`ProgramTransform`] after a shader's modules attach and before it links.
pub struct BESLShaderAssetHandler;

impl AssetHandler for BESLShaderAssetHandler {
	fn can_handle(&self, r#type: &str) -> bool {
		r#type == "besl"
	}

	fn should_discover(&self, _id: ResourceId<'_>, has_sidecar: bool) -> bool {
		has_sidecar
	}

	async fn bake<'a>(&'a self, context: BakeContext<'a>, id: ResourceId<'a>) -> Result<(), LoadErrors> {
		let source = context.resolve(id).await?;
		let spec = context.load_sidecar(id).await?;
		let source = std::str::from_utf8(&source).map_err(|_| LoadErrors::FailedToProcess)?;

		let settings_error = |error: String| {
			log::error!(
				"Failed to read standalone BESL shader settings for '{}': {error} See {}.",
				id.as_ref(),
				online_docs_url(BESL_DOCS_PATH)
			);

			LoadErrors::FailedToProcess
		};

		let settings = parse_shader_settings(spec.as_ref()).map_err(settings_error)?;

		let compile_error = |error: String| {
			log::error!("{}", shader_compilation_error_message(id.as_ref(), &error));

			LoadErrors::FailedToProcess
		};

		// A pixel shader declares `pixel` in place of `main`, so it compiles as a pixel chain of one step.
		if pixel_chain::is_pixel_shader(&parse_besl_source(source).map_err(compile_error)?) {
			if !matches!(settings.stage, Stages::Tile { .. }) {
				return Err(compile_error(
					"A pixel shader has a stage other than `Tile`. The most likely cause is a `.besl.bead` file copied from another shader. Set `stage` to `Tile`.".to_string(),
				));
			}
			let (wrapper, modules) = load_pixel_chain(&context, &[(id, source)]).await.map_err(compile_error)?;
			let program =
				chain_program(&wrapper, &modules, |program| context.transform_program(program)).map_err(compile_error)?;
			let (shader, bytes) = context
				.compile_shader(program, settings.name(id.as_ref().to_string()))
				.await
				.map_err(compile_error)?;
			return context.store_owned(ProcessedAsset::new(id, shader), bytes).await.map(drop);
		}

		let modules = read_module_files(&context, id, source).await.map_err(compile_error)?;

		let program =
			parse_standalone_program(source, &modules, |program| context.transform_program(program)).map_err(compile_error)?;

		// Platform compilation may invoke native shader toolchains, so it must not block the asset executor.
		let (shader, bytes) = context
			.compile_shader(program, settings.name(id.as_ref().to_string()))
			.await
			.map_err(compile_error)?;

		context.store_owned(ProcessedAsset::new(id, shader), bytes).await.map(drop)
	}
}

/// Where one candidate file from a [`besl::ModuleLoader`] query comes from.
enum ModuleSource {
	Inline(String),
	File(String),
	Missing,
}

/// Runs a [`besl::ModuleLoader`] loop against `context`, resolving each candidate file through `locate`.
async fn load_modules_with(
	context: &BakeContext<'_>,
	entry_source: &str,
	owner: &str,
	mut locate: impl FnMut(&str, bool) -> ModuleSource,
) -> Result<Vec<besl::LoadedModule>, String> {
	let failed = |error: besl::CompilationError| format!("Failed to load the {owner}'s BESL modules ({error:?}).");

	let mut loader = besl::ModuleLoader::new(entry_source).map_err(failed)?;
	while let Some(query) = loader.query() {
		let mut sources = [None, None];
		for (file, source) in query.files.iter().zip(&mut sources) {
			let file_id = match locate(file, query.from_root) {
				ModuleSource::Inline(text) => {
					*source = Some(text);
					continue;
				}
				ModuleSource::File(id) => id,
				ModuleSource::Missing => continue,
			};
			let bytes = match context.resolve(ResourceId::new(&file_id)).await {
				Ok(resolved) => resolved,
				Err(LoadErrors::OutOfFileHandles) => return Err(module_out_of_file_handles(&file_id)),
				// The module may live in the other of its two files.
				Err(_) => continue,
			};
			*source = Some(String::from_utf8(bytes.to_vec()).map_err(|_| {
				format!(
					"BESL module file '{file_id}' is not UTF-8 text. The most likely cause is a binary file saved with a `.besl` extension. Save the module as UTF-8 BESL source."
				)
			})?);
		}
		loader.answer(sources).map_err(failed)?;
	}

	Ok(loader.into_modules())
}

/// Reads the modules a pixel chain of `steps` needs, each step an ID and the source read from it, and returns the
/// chain's wrapper source with the modules.
///
/// Files beside a step resolve relative to that step's ID and modules from the asset root from the root. Each file is
/// read through `context`, so it is a bake dependency even when missing. Next, call [`chain_program`].
pub(crate) async fn load_pixel_chain(
	context: &BakeContext<'_>,
	steps: &[(ResourceId<'_>, &str)],
) -> Result<(String, Vec<besl::LoadedModule>), String> {
	let declarations = pixel_chain::declarations(steps.len());
	let modules = load_modules_with(context, &declarations, "pixel chain", |file, from_root| {
		match pixel_chain::locate(file, from_root) {
			pixel_chain::ChainFile::Step(index) => steps
				.get(index)
				.map_or(ModuleSource::Missing, |(_, step)| ModuleSource::Inline((*step).to_string())),
			pixel_chain::ChainFile::BesideStep(index, path) => ModuleSource::File(steps[index].0.resolve_relative(path)),
			pixel_chain::ChainFile::Root(path) => ModuleSource::File(path.to_string()),
			pixel_chain::ChainFile::Missing => ModuleSource::Missing,
		}
	})
	.await?;

	let sources = steps.iter().map(|(_, source)| *source).collect::<Vec<_>>();
	let wrapper = pixel_chain::wrapper(&sources, &modules)?;
	Ok((wrapper, modules))
}

/// Parses a pixel chain's wrapper with its modules and applies `transform`, which a bake runs with
/// [`BakeContext::transform_program`].
pub(crate) fn chain_program<'a>(
	wrapper: &'a str,
	modules: &'a [besl::LoadedModule],
	transform: impl FnOnce(besl::parser::Node<'a>) -> besl::parser::Node<'a>,
) -> Result<besl::parser::Node<'a>, String> {
	let program = pixel_chain::program(wrapper, modules)?;
	Ok(transform(program))
}

/// Parses a standalone shader, attaches its module files, and applies `transform`, which a bake runs with
/// [`BakeContext::transform_program`].
///
/// `modules` holds the module files [`read_module_files`] found.
pub(crate) fn parse_standalone_program<'a>(
	source: &'a str,
	modules: &'a [besl::LoadedModule],
	transform: impl FnOnce(besl::parser::Node<'a>) -> besl::parser::Node<'a>,
) -> Result<besl::parser::Node<'a>, String> {
	let mut parsed = parse_besl_source(source)?;
	besl::attach_modules(&mut parsed, modules)
		.map_err(|error| format!("Failed to attach the shader's BESL modules ({error:?})."))?;

	Ok(transform(parsed))
}

/// Parses BESL source text, reporting a failure the way every shader handler does.
/// Returns the error of a BESL module file that couldn't be opened because the process ran out of file handles, which
/// would otherwise read as a module with no file.
fn module_out_of_file_handles(file_id: &str) -> String {
	format!(
		"BESL module file '{file_id}' could not be opened, because the process ran out of file handles. {}",
		crate::file_handles::CAUSE_AND_FIX
	)
}

pub(crate) fn parse_besl_source(source: &str) -> Result<besl::parser::Node<'_>, String> {
	besl::parse(source)
		.map_err(|error| format!("Failed to parse BESL source ({error:?}). The most likely cause is invalid shader syntax."))
}

/// Reads the module files `source`, the shader `id`, needs, parents before the modules they declare.
///
/// A [`besl::ModuleLoader`] names the files to read: the shader's own modules relative to its directory, and the
/// modules from the asset root relative to the asset root. Every file it names is read through `context`, which records
/// each one as a bake dependency even when it is missing, so editing, creating, or deleting any of them rebakes the
/// shader.
pub(crate) async fn read_module_files(
	context: &BakeContext<'_>,
	id: ResourceId<'_>,
	source: &str,
) -> Result<Vec<besl::LoadedModule>, String> {
	load_modules_with(context, source, "shader", |file, from_root| {
		ModuleSource::File(if from_root {
			file.to_string()
		} else {
			id.resolve_relative(file)
		})
	})
	.await
}

/// Reads the stage contract used to compile one standalone BESL source file.
pub(crate) fn parse_shader_settings(spec: Option<&BEADType>) -> Result<ShaderGenerationSettings, String> {
	let spec = spec.ok_or_else(|| {
		"Missing BESL shader settings. The most likely cause is that the source has no adjacent `.besl.bead` file.".to_string()
	})?;

	let stage = spec.get("stage").and_then(|stage| stage.as_str()).ok_or_else(|| {
		"Missing BESL shader stage. The most likely cause is that `stage` is absent or is not a string.".to_string()
	})?;

	// Only compute, task, and mesh stages read a workgroup, which defaults to one thread.
	let workgroup = || {
		spec.get("workgroup")
			.map_or(Ok(WorkgroupSize::DEFAULT.into()), parse_workgroup_size)
	};

	// Only fragment stages run early fragment tests, which default to off.
	let early_fragment_tests = match spec.get("early_fragment_tests") {
		None => false,
		Some(value) if stage == "Fragment" => value.as_bool().ok_or_else(|| {
			"Invalid early fragment tests setting. The most likely cause is that `early_fragment_tests` is not `true` or `false`. Set it to `true` or `false`.".to_string()
		})?,
		Some(_) => {
			return Err(format!(
				"`early_fragment_tests` is set on a `{stage}` shader. The most likely cause is the setting copied from a fragment shader's `.besl.bead` file. Remove `early_fragment_tests`, which only `Fragment` shaders accept."
			));
		}
	};

	Ok(match stage {
		"Vertex" => ShaderGenerationSettings::vertex(),
		"Fragment" if early_fragment_tests => ShaderGenerationSettings::fragment_with_early_tests(),
		"Fragment" => ShaderGenerationSettings::fragment(),
		"Screen" => ShaderGenerationSettings::screen(),
		"RayGeneration" => ShaderGenerationSettings::ray_generation(),
		"ClosestHit" => ShaderGenerationSettings::closest_hit(),
		"Compute" => ShaderGenerationSettings::compute(workgroup()?),
		"Tile" => {
			let tile = parse_positive_u32_setting(spec, "tile", "tile size")?;
			// One thread per pixel unless the shader asks for fewer.
			let local_size = spec
				.get("workgroup")
				.map_or(Ok(Extent::new(tile, tile, 1)), parse_workgroup_size)?;
			validate_tile_shape(tile, local_size)?;
			ShaderGenerationSettings::tile(tile, local_size)
		}
		"Task" => ShaderGenerationSettings::task(
			workgroup()?,
			parse_positive_u32_setting(spec, "maximum_mesh_threadgroups", "task mesh-threadgroup limit")?,
		),
		"Mesh" => {
			// The workgroup is validated before the mesh limits.
			let local_size = workgroup()?;

			ShaderGenerationSettings::mesh(
				parse_positive_u32_setting(spec, "maximum_vertices", "mesh vertex limit")?,
				parse_positive_u32_setting(spec, "maximum_primitives", "mesh primitive limit")?,
				local_size,
			)
		}
		stage => {
			return Err(format!(
				"Unsupported BESL shader stage '{stage}'. The most likely cause is a misspelled stage name. Set `stage` to `Vertex`, `Fragment`, `Screen`, `Compute`, `Tile`, `Task`, `Mesh`, `RayGeneration`, or `ClosestHit`."
			));
		}
	})
}

fn parse_positive_u32_setting(spec: &BEADType, key: &str, description: &str) -> Result<u32, String> {
	let value = spec
		.get(key)
		.and_then(|value| value.as_u64())
		.and_then(|value| u32::try_from(value).ok())
		.ok_or_else(|| {
			format!(
				"Missing or invalid {description}. The most likely cause is that `{key}` is absent or is not a positive 32-bit integer."
			)
		})?;

	if value == 0 {
		return Err(format!(
			"Invalid zero {description}. The most likely cause is that `{key}` was not configured as at least one."
		));
	}

	Ok(value)
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
/// The `WorkgroupSize` struct exists to deserialize positional or named shader workgroup dimensions.
struct WorkgroupSize([u32; 3]);

impl WorkgroupSize {
	const DEFAULT: Self = Self([1; 3]);
}

impl From<WorkgroupSize> for Extent {
	fn from(WorkgroupSize([width, height, depth]): WorkgroupSize) -> Self {
		Extent::new(width, height, depth)
	}
}

impl<'de> serde::Deserialize<'de> for WorkgroupSize {
	fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
	where
		D: serde::Deserializer<'de>,
	{
		struct WorkgroupSizeVisitor;

		impl<'de> Visitor<'de> for WorkgroupSizeVisitor {
			type Value = WorkgroupSize;

			fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
				formatter.write_str("up to three positive dimensions or an object with width, height, and depth")
			}

			fn visit_seq<A>(self, mut sequence: A) -> Result<Self::Value, A::Error>
			where
				A: SeqAccess<'de>,
			{
				const DIMENSION_NAMES: [&str; 3] = ["0", "1", "2"];

				let mut dimensions = WorkgroupSize::DEFAULT.0;

				for (index, dimension) in dimensions.iter_mut().enumerate() {
					let Some(value) = sequence.next_element::<u64>()? else {
						return Ok(WorkgroupSize(dimensions));
					};

					*dimension = positive_dimension::<A::Error>(value, DIMENSION_NAMES[index])?;
				}

				if sequence.next_element::<de::IgnoredAny>()?.is_some() {
					return Err(de::Error::invalid_length(4, &self));
				}

				Ok(WorkgroupSize(dimensions))
			}

			fn visit_map<A>(self, mut map: A) -> Result<Self::Value, A::Error>
			where
				A: MapAccess<'de>,
			{
				const FIELDS: [&str; 3] = ["width", "height", "depth"];

				let mut dimensions = WorkgroupSize::DEFAULT.0;

				let mut present = [false; 3];

				while let Some(key) = map.next_key::<String>()? {
					let Some(index) = FIELDS.iter().position(|field| *field == key) else {
						return Err(de::Error::unknown_field(&key, &FIELDS));
					};

					if present[index] {
						return Err(de::Error::duplicate_field(FIELDS[index]));
					}

					dimensions[index] = positive_dimension::<A::Error>(map.next_value::<u64>()?, &key)?;

					present[index] = true;
				}

				Ok(WorkgroupSize(dimensions))
			}
		}

		deserializer.deserialize_any(WorkgroupSizeVisitor)
	}
}

/// Rejects zero and values that cannot fit the shader workgroup contract.
fn positive_dimension<E: de::Error>(value: u64, name: &str) -> Result<u32, E> {
	let value = u32::try_from(value).map_err(|_| E::custom(format!("workgroup dimension `{name}` exceeds u32")))?;

	if value == 0 {
		return Err(E::custom(format!("workgroup dimension `{name}` must be at least one")));
	}

	Ok(value)
}

/// Deserializes positional or named workgroup dimensions and defaults omitted dimensions to one.
fn parse_workgroup_size(value: &BEADType) -> Result<Extent, String> {
	WorkgroupSize::deserialize(value).map(Into::into).map_err(|error| {
		format!("Invalid shader workgroup: {error}. The most likely cause is that `workgroup` contains an invalid dimension.")
	})
}

/// Checks that a tile shader's `tile` and `workgroup` follow the stage's rules.
///
/// Tiles are square, 16 or 32 pixels, because those are the tile sizes Metal render passes take. The workgroup is one
/// square of threads per tile that divides it by 1, 2, or 4, so every thread writes the same square block of pixels,
/// and it holds at most 256 threads, so the compute form on other platforms stays within common workgroup limits.
fn validate_tile_shape(tile: u32, local_size: Extent) -> Result<(), String> {
	let docs = || online_docs_url("reference/besl/interface#standalone-stage-metadata");
	if !matches!(tile, 16 | 32) {
		return Err(format!(
			"Unsupported tile size {tile}. The most likely cause is a tile size copied from a compute workgroup. Set `tile` to 16 or 32. See {}.",
			docs()
		));
	}
	let (width, height, depth) = local_size.as_tuple();
	let block = tile / width.max(1);
	if width != height || depth != 1 || block * width != tile || !matches!(block, 1 | 2 | 4) || width * height > 256 {
		return Err(format!(
			"Invalid tile shader workgroup {width}x{height}x{depth} for {tile}x{tile} tiles. The most likely cause is a workgroup copied from a compute shader. Use a square workgroup whose side is the tile size divided by 1, 2, or 4, with at most 256 threads, such as [{half}, {half}] for one thread per 2x2 pixels. See {}.",
			docs(),
			half = tile / 2,
		));
	}
	Ok(())
}

const BESL_DOCS_PATH: &str = "reference/besl";

const MACOS_SETUP_DOCS_PATH: &str = "use/setup/environment#setup-macos";

const WINDOWS_SETUP_DOCS_PATH: &str = "use/setup/environment#setup-windows";

/// Selects recovery documentation only when the compiler error identifies an actionable user configuration problem.
fn shader_compilation_docs_path(error: &str) -> Option<&'static str> {
	if error.contains("missing Metal Toolchain")
		|| error.contains("Metal Toolchain is missing")
		|| error.contains("Failed to invoke the Metal compiler")
		|| error.contains("Failed to invoke metallib")
		|| error.contains("MSL compilation is only supported on macOS")
	{
		Some(MACOS_SETUP_DOCS_PATH)
	} else if error.contains("DirectX Shader Compiler runtime is unavailable")
		|| error.contains("DXIL compilation is only supported on Windows")
	{
		Some(WINDOWS_SETUP_DOCS_PATH)
	} else if error.starts_with("Failed to parse BESL source")
		|| error.starts_with("Failed to link BESL source")
		|| error.starts_with("Missing BESL main function")
	{
		Some(BESL_DOCS_PATH)
	} else {
		None
	}
}

/// Formats a shader compiler failure with recovery documentation when one applies.
///
/// Every handler that bakes through [`PreparedBeslShader::compile`] reports its failures with it, so a recovery link appears
/// only when the error names a problem the reader can fix.
pub(crate) fn shader_compilation_error_message(id: &str, error: &str) -> String {
	let message = format!("Failed to compile BESL shader '{id}': {error}");

	match shader_compilation_docs_path(error) {
		Some(path) => format!("{message} See {}.", online_docs_url(path)),
		None => message,
	}
}

#[cfg(test)]
mod tests {
	use super::{
		BESL_DOCS_PATH, BESLShaderAssetHandler, MACOS_SETUP_DOCS_PATH, PlatformShaderLanguage, ProgramTransform,
		WINDOWS_SETUP_DOCS_PATH, parse_shader_settings, parse_standalone_program, parse_workgroup_size,
		shader_compilation_docs_path, shader_compilation_error_message, tile,
	};
	use crate::shader::program::{LinkingShaderCompiler, prepare_besl_shader, prepare_shader};
	use crate::{
		asset::{
			handler::LoadErrors,
			manager::{AssetManager, LoadMessages, stale_sources},
			storage_backend::tests::TestStorageBackend as AssetTestStorageBackend,
		},
		r#async,
		resource::{ReadStorageBackend, storage_backend::MemoryStorageBackend},
		resources::shading::material::{BindingKind, Shader, ShaderInterface, TextureView},
		shader::generator::{ShaderGenerationSettings, Stages},
		types::ShaderTypes,
	};

	const COMPUTE_BEAD: &str = r#"{ "stage": "Compute", "workgroup": [8, 8, 1] }"#;

	struct TestStandaloneTransform;

	impl ProgramTransform for TestStandaloneTransform {
		fn identity(&self) -> u64 {
			0
		}

		fn transform<'a>(&self, mut node: besl::parser::Node<'a>, _: &mut dyn FnMut(&str)) -> besl::parser::Node<'a> {
			let mut helper_scope = besl::parse("shared_value: fn () -> f32 { return 0.5; }").unwrap();
			let besl::parser::Nodes::Scope { children, .. } = helper_scope.node_mut() else {
				unreachable!("parser root must be a Scope");
			};
			node.add(std::mem::take(children));
			node
		}
	}

	fn manager_with_files(files: &[(&'static str, &str)]) -> AssetManager {
		let assets = AssetTestStorageBackend::new();
		for (path, content) in files {
			assets.add_file(path, content.as_bytes());
		}
		let mut manager = AssetManager::new(assets, MemoryStorageBackend::new());
		manager.set_shader_compiler(LinkingShaderCompiler);
		manager.add_asset_handler(BESLShaderAssetHandler);
		manager
	}

	fn parse_settings(bead: &str) -> Result<ShaderGenerationSettings, String> {
		parse_shader_settings(Some(&crate::asset::parse_json(bead).unwrap()))
	}

	fn reflect_interface(source: &str, name: &str, stage: Stages) -> ShaderInterface {
		let builtins = besl::Builtins::new();
		prepare_shader(&builtins, besl::parse(source).unwrap(), name, stage)
			.expect("fixture should prepare")
			.1
	}

	fn failed_to_process(asset: &str) -> Result<(), LoadMessages> {
		Err(LoadMessages::FailedToBake {
			asset: asset.to_string(),
			error: LoadErrors::FailedToProcess,
		})
	}

	#[test]
	fn compiler_errors_link_only_to_relevant_recovery_documentation() {
		let missing_metal = "Failed to compile MSL shader. The Metal compiler reported an error.\nerror: cannot execute tool 'metal' due to missing Metal Toolchain; use: xcodebuild -downloadComponent MetalToolchain";
		assert_eq!(shader_compilation_docs_path(missing_metal), Some(MACOS_SETUP_DOCS_PATH));

		let message = shader_compilation_error_message("passes/resolve.besl", missing_metal);
		assert!(message.contains("/use/setup/environment#setup-macos"));
		assert!(!message.contains("/reference/besl"));
		assert_eq!(
			shader_compilation_docs_path("Failed to create DXC. The DirectX Shader Compiler runtime is unavailable"),
			Some(WINDOWS_SETUP_DOCS_PATH)
		);
		assert_eq!(
			shader_compilation_docs_path("Failed to parse BESL source (UnexpectedToken)"),
			Some(BESL_DOCS_PATH)
		);

		// Backend source and native compiler errors should not link to BESL docs.
		for error in [
			"Failed to generate MSL shader source. The MSL shader generator returned an error.",
			"Failed to compile MSL shader. The Metal compiler reported an error.\nstderr:\nshader.metal:7:3: error: unknown identifier",
			"Failed to compile HLSL shader. DXC reported an invalid generated expression.",
		] {
			assert_eq!(shader_compilation_docs_path(error), None);
			assert!(!shader_compilation_error_message("passes/resolve.besl", error).contains(" See "));
		}
	}

	#[test]
	fn standalone_besl_discovery_requires_an_adjacent_sidecar() {
		let manager = manager_with_files(&[]);
		assert!(manager.supports("passes/resolve.besl"));
		assert!(!manager.should_discover("passes/resolve.besl", false));
		assert!(manager.should_discover("passes/resolve.besl", true));
	}

	#[r#async::test]
	async fn explicit_bake_without_a_sidecar_still_reaches_the_besl_handler() {
		let manager = manager_with_files(&[("passes/no-settings.besl", "main: fn () -> void {}")]);
		assert_eq!(manager.bake("passes/no-settings.besl").await, failed_to_process("passes/no-settings.besl"));
	}

	#[r#async::test]
	async fn standalone_besl_handler_applies_the_configured_program_transform() {
		let mut manager = manager_with_files(&[
			("passes/resolve.besl", "main: fn () -> void { let value: f32 = shared_value(); value; }"),
			("passes/resolve.besl.bead", COMPUTE_BEAD),
		]);
		manager.set_program_transform(TestStandaloneTransform);

		manager.bake("passes/resolve.besl").await.expect("transformed shader should bake");
		let baked = manager
			.memory_storage()
			.get_resource(crate::ResourceId::new("passes/resolve.besl"))
			.expect("baked standalone shader should be stored");
		let shader: Shader = crate::from_slice(&baked.resource).expect("baked resource should decode as Shader");
		assert_eq!(shader.stage, ShaderTypes::Compute);
		assert_eq!(shader.interface.workgroup_size, Some((8, 8, 1)));
	}

	/// A shader links declared local modules and tracks both candidate paths (`noise.besl` and `noise/mod.besl`).
	#[r#async::test]
	async fn standalone_besl_handler_links_module_files_and_depends_on_them() {
		let source = "results: descriptor<{ type: f32[], binding: 0, access: write }>;\nnoise: mod;\nmain: fn () -> void { results[0] = noise::scaled(1.0); }";
		let noise = "scaled: fn (value: f32) -> f32 { return value * 2.0; }";
		let manager = manager_with_files(&[("passes/resolve.besl", source), ("passes/resolve.besl.bead", COMPUTE_BEAD)]);

		assert_eq!(manager.bake("passes/resolve.besl").await, failed_to_process("passes/resolve.besl"));

		manager.test_sources().add_file("passes/noise.besl", noise.as_bytes());
		manager.bake("passes/resolve.besl").await.expect("shader with module should bake");

		let stored = ReadStorageBackend::read_provenance(manager.memory_storage(), crate::ResourceId::new("passes/resolve.besl"))
			.unwrap()
			.expect("baked shader should record provenance");
		assert!(stale_sources(&stored, manager.test_sources()).await.is_empty());

		manager
			.test_sources()
			.add_file("passes/noise.besl", b"scaled: fn (value: f32) -> f32 { return value * 3.0; }");
		assert_eq!(stale_sources(&stored, manager.test_sources()).await, ["passes/noise.besl"]);

		// Creating the alternate module path also marks the shader stale and makes rebaking fail as ambiguous.
		manager.test_sources().add_file("passes/noise.besl", noise.as_bytes());
		manager.test_sources().add_file("passes/noise/mod.besl", noise.as_bytes());
		assert_eq!(stale_sources(&stored, manager.test_sources()).await, ["passes/noise/mod.besl"]);
		assert_eq!(manager.bake("passes/resolve.besl").await, failed_to_process("passes/resolve.besl"));
	}

	/// A shader links asset-root modules through a layer/signature and depends on every candidate path prefix.
	#[r#async::test]
	async fn standalone_besl_handler_links_modules_from_the_asset_root() {
		let source = "use ::shared::output::Pass;\nmain: Pass { output.results[0] = 2.0; }";
		let shared = "Output: layer { results: descriptor<{ type: f32[], binding: 0, access: write }>; }\nPass: fn (input: StageInput, output: Output) -> void;";
		let manager = manager_with_files(&[
			("passes/resolve.besl", source),
			("passes/resolve.besl.bead", COMPUTE_BEAD),
			("shared/output.besl", shared),
		]);

		manager.bake("passes/resolve.besl").await.expect("shader implementing shared signature should bake");
		let stored = ReadStorageBackend::read_provenance(manager.memory_storage(), crate::ResourceId::new("passes/resolve.besl"))
			.unwrap()
			.expect("baked shader should record provenance");
		assert!(stale_sources(&stored, manager.test_sources()).await.is_empty());

		manager.test_sources().add_file("shared/output.besl", format!("{shared}\n").as_bytes());
		assert_eq!(stale_sources(&stored, manager.test_sources()).await, ["shared/output.besl"]);

		manager.test_sources().add_file("shared/output.besl", shared.as_bytes());
		manager.test_sources().add_file("shared.besl", b"");
		assert_eq!(stale_sources(&stored, manager.test_sources()).await, ["shared.besl"]);
	}

	/// Tile shaders reflect their outputs and compile as Tile on Metal or Compute + outputs set elsewhere.
	#[r#async::test]
	async fn tile_shader_bakes_with_its_outputs_and_platform_stage() {
		let builtins = besl::Builtins::new();
		let source = r#"
			Parameters: struct { scale: vec4f[1] }
			Settings: layer { parameters: descriptor<{ type: Parameters, binding: 0, access: read, memory: constant }>; }
			glow: output<vec4f, 1>;
			color: output<vec4f, 0>;
			shared_values: workgroup<vec4f, 64>;

			main: fn (input: StageInput, settings: Settings) -> void {
				shared_values[input.thread_idx] = settings.parameters.scale[0];
				workgroup_barrier();
				let pixel: vec2u = input.thread_id * vec2u(2, 2);
				let extent: vec2u = input.extent;
				when pixel.x >= extent.x || pixel.y >= extent.y {
					true => { return; }
					false => {}
				}
				write(color, pixel, shared_values[63 - input.thread_idx]);
				write(glow, pixel, vec4f(1.0, 0.0, 0.0, 1.0));
			}
		"#;
		let program = parse_standalone_program(source, &[], |program| program).expect("tile shader should parse");
		let settings = parse_settings(r#"{ "stage": "Tile", "tile": 16, "workgroup": [8, 8, 1] }"#)
			.expect("tile sidecar should parse")
			.name("passes/tile.besl".to_string());

		let (shader, _) = prepare_besl_shader(&builtins, program, &settings)
			.expect("tile shader should link")
			.compile(&crate::shader::besl::backends::platform::PlatformToolchain::new(), &settings.name)
			.await
			.unwrap_or_else(|e| panic!("tile shader should bake: {e}"));

		assert_eq!(shader.interface.workgroup_size, Some((8, 8, 1)));
		let tile = shader.interface.tile.as_ref().expect("tile shader reflects tile interface");
		assert_eq!(tile.size, 16);
		let outputs: Vec<_> = tile.outputs.iter().map(|o| (o.name.as_str(), o.location)).collect();
		assert_eq!(outputs, [("color", 0), ("glow", 1)]);
		if PlatformShaderLanguage::current_platform().is_msl() {
			assert_eq!(shader.stage, ShaderTypes::Tile);
			assert_eq!(tile.threadgroup_memory, [64 * 16]);
		} else {
			assert_eq!(shader.stage, ShaderTypes::Compute);
			assert!(tile.threadgroup_memory.is_empty());
			assert!(shader.interface.sets.iter().any(|s| s.layout == tile::TILE_OUTPUTS_LAYOUT));
		}
	}

	#[test]
	fn shader_settings_default_workgroups_and_validate_stage_limits() {
		for (stage, expected) in [
			("Vertex", ShaderTypes::Vertex),
			("Fragment", ShaderTypes::Fragment),
			("Screen", ShaderTypes::Screen),
			("RayGeneration", ShaderTypes::RayGen),
			("ClosestHit", ShaderTypes::ClosestHit),
		] {
			let settings = parse_settings(&format!(r#"{{ "stage": "{stage}" }}"#)).unwrap();
			assert_eq!(ShaderTypes::from(settings.stage), expected);
			assert_eq!(settings.stage.local_size(), None);
		}

		assert_eq!(
			parse_settings(r#"{ "stage": "Tile", "tile": 16 }"#).unwrap().stage.local_size(),
			Some(utils::Extent::new(16, 16, 1))
		);
		assert_eq!(
			parse_settings(r#"{ "stage": "Compute" }"#).unwrap().stage.local_size(),
			Some(utils::Extent::new(1, 1, 1))
		);
		assert!(parse_settings(r#"{ "stage": "Compute", "workgroup": [8, 0, 1] }"#).is_err());

		assert!(matches!(
			parse_settings(r#"{ "stage": "Task", "workgroup": [32, 1, 1], "maximum_mesh_threadgroups": 32 }"#)
				.unwrap()
				.stage,
			Stages::Task { local_size, maximum_mesh_threadgroups: 32 } if local_size == utils::Extent::new(32, 1, 1)
		));
		assert!(matches!(
			parse_settings(r#"{ "stage": "Mesh", "workgroup": [128, 1, 1], "maximum_vertices": 64, "maximum_primitives": 126 }"#)
				.unwrap()
				.stage,
			Stages::Mesh { maximum_vertices: 64, maximum_primitives: 126, local_size } if local_size == utils::Extent::new(128, 1, 1)
		));

		for invalid in [
			r#"{ "stage": "Task", "workgroup": [32, 1, 1] }"#,
			r#"{ "stage": "Task", "workgroup": [32, 1, 1], "maximum_mesh_threadgroups": 0 }"#,
			r#"{ "stage": "Mesh", "workgroup": [128, 1, 1], "maximum_vertices": 64 }"#,
			r#"{ "stage": "Mesh", "workgroup": [128, 1, 1], "maximum_vertices": 0, "maximum_primitives": 126 }"#,
		] {
			assert!(parse_settings(invalid).is_err(), "should reject {invalid}");
		}
	}

	#[test]
	fn shader_settings_enable_early_fragment_tests_only_for_fragments() {
		let stage = |bead: &str| parse_settings(bead).map(|s| s.stage);
		assert!(matches!(
			stage(r#"{ "stage": "Fragment", "early_fragment_tests": true }"#),
			Ok(Stages::Fragment { early_fragment_tests: true })
		));
		assert!(matches!(
			stage(r#"{ "stage": "Fragment" }"#),
			Ok(Stages::Fragment { early_fragment_tests: false })
		));
		assert!(stage(r#"{ "stage": "Fragment", "early_fragment_tests": "yes" }"#).is_err());
		assert!(stage(r#"{ "stage": "Compute", "early_fragment_tests": true }"#).is_err());
	}

	#[test]
	fn workgroup_dimensions_accept_valid_and_reject_invalid_shapes() {
		for (workgroup, expected) in [
			("[]", (1, 1, 1)),
			("[32]", (32, 1, 1)),
			("[32, 4]", (32, 4, 1)),
			("[32, 4, 2]", (32, 4, 2)),
			("{}", (1, 1, 1)),
			("{ width: 32 }", (32, 1, 1)),
			("{ height: 4 }", (1, 4, 1)),
			("{ depth: 2, width: 32 }", (32, 1, 2)),
		] {
			let value = crate::asset::parse_json(workgroup).unwrap();
			assert_eq!(parse_workgroup_size(&value).map(|e| e.as_tuple()), Ok(expected), "{workgroup}");
		}

		for workgroup in ["[1, 1, 1, 1]", "[0]", "[-1]", "[4294967296]", "{ width: 0 }", "{ x: 1 }", "\"32\""] {
			let value = crate::asset::parse_json(workgroup).unwrap();
			assert!(parse_workgroup_size(&value).is_err(), "accepted invalid workgroup {workgroup}");
		}
	}

	#[test]
	fn cache_key_follows_lowered_source_and_compiler_identity() {
		let builtins = besl::Builtins::new();
		let settings = ShaderGenerationSettings::compute(utils::Extent::line(1)).name("cache_key".to_string());
		let key = |value: u32, compiler_identity: &str| {
			let source = format!(
				"Data: struct {{ value: u32, }} data: descriptor<{{ type: Data, binding: 0, access: read_write }}>; main: fn () -> void {{ data.value = {value}; }}"
			);
			prepare_besl_shader(&builtins, besl::parse(&source).unwrap(), &settings)
				.unwrap()
				.cache_key(compiler_identity)
		};

		assert_eq!(key(1, "compiler 1.0"), key(1, "compiler 1.0"));
		assert_ne!(key(1, "compiler 1.0"), key(1, "compiler 1.1"), "toolchain change should invalidate cache");
		assert_ne!(key(1, "compiler 1.0"), key(2, "compiler 1.0"), "program change should invalidate cache");
	}

	#[test]
	fn shader_interface_reflection_preserves_descriptor_names_and_shapes() {
		let interface = reflect_interface(
			r#"
			Data: struct { value: u32, }
			data: descriptor<{ type: Data, binding: 0, access: read_write }>;
			textures: descriptor<{ type: Texture2DArray, binding: 1, access: read, count: 4 }>;
			main: fn () -> void { data; textures; }
			"#,
			"reflection.besl",
			Stages::Fragment { early_fragment_tests: false },
		);

		let [set] = interface.sets.as_slice() else { panic!("Expected one descriptor set layout") };
		assert_eq!(set.layout, "reflection.besl");
		assert_eq!(set.used, 0b11);
		assert_eq!(set.bindings.len(), 2);
		assert_eq!((set.bindings[0].name.as_str(), set.bindings[0].slot, set.bindings[0].kind, set.bindings[0].read, set.bindings[0].write), ("data", 0, BindingKind::StorageBuffer, true, true));
		assert_eq!(
			(set.bindings[1].name.as_str(), set.bindings[1].slot, set.bindings[1].count, set.bindings[1].kind),
			("textures", 1, 4, BindingKind::CombinedImageSampler { view: TextureView::Texture2DArray, sampler: None })
		);
	}

	#[test]
	fn shader_interface_reflection_preserves_atomic_and_integer_image_access() {
		let interface = reflect_interface(
			r#"
			Counters: struct { values: atomicu32[1024], }
			counters: descriptor<{ type: Counters, binding: 0, access: read_write }>;
			index_image: descriptor<{ type: StorageImage<r32ui>, binding: 1, access: read }>;
			main: fn () -> void {
				let coord: vec2u = thread_id();
				let index: u32 = image_load_u32(index_image, coord);
				atomic_add(counters.values[index], 1);
			}
			"#,
			"atomics.besl",
			Stages::Compute { local_size: utils::Extent::new(32, 32, 1) },
		);

		assert_eq!(interface.workgroup_size, Some((32, 32, 1)));
		let [set] = interface.sets.as_slice() else { panic!("Expected one descriptor set layout") };
		assert_eq!(set.bindings.len(), 2);
		assert_eq!((set.bindings[0].name.as_str(), set.bindings[0].slot, set.bindings[0].kind, set.bindings[0].read, set.bindings[0].write), ("counters", 0, BindingKind::StorageBuffer, true, true));
		assert_eq!(
			(set.bindings[1].name.as_str(), set.bindings[1].slot, set.bindings[1].kind, set.bindings[1].read, set.bindings[1].write),
			("index_image", 1, BindingKind::SampledImage { shape: besl::ImageShape::Flat }, true, false)
		);
	}

	#[test]
	fn layers_reflect_in_order_with_used_bits_and_own_set_last() {
		let interface = reflect_interface(
			r#"
			Scale: struct { value: f32, }
			Scene: layer {
				views: descriptor<{ type: f32[], binding: 0, access: read }>;
				meshes: descriptor<{ type: f32[], binding: 1, access: read }>;
			}
			History: layer { history: descriptor<{ type: Texture2D, binding: 0, access: read }>; }
			result: descriptor<{ type: f32[], binding: 0, access: write }>;
			main: fn (scene: Scene, history: History) -> void { result[0] = scene.meshes[0]; }
			"#,
			"passes/resolve.besl",
			Stages::Fragment { early_fragment_tests: false },
		);

		let sets: Vec<_> = interface
			.sets
			.iter()
			.map(|s| (s.layout.as_str(), s.bindings.iter().map(|b| b.name.as_str()).collect::<Vec<_>>(), s.used))
			.collect();
		assert_eq!(
			sets,
			vec![
				("Scene", vec!["views", "meshes"], 0b10),
				("History", vec!["history"], 0),
				("passes/resolve.besl", vec!["result"], 0b1),
			]
		);
	}

	#[test]
	fn layer_identity_depends_on_bindings_not_shader_usage() {
		let identity = |members: &str, body: &str| {
			let source = format!(
				"Scene: layer {{ views: descriptor<{{ type: f32[], binding: 0, access: read }}>; {members} }}\nmain: fn (scene: Scene) -> void {{ {body} }}"
			);
			reflect_interface(&source, "shader.besl", Stages::Fragment { early_fragment_tests: false }).sets[0].identity()
		};

		let meshes = "meshes: descriptor<{ type: f32[], binding: 1, access: read }>;";
		let reader = identity(meshes, "scene.views[0];");
		let other_reader = identity(meshes, "scene.meshes[0];");
		let renamed = identity("instances: descriptor<{ type: f32[], binding: 1, access: read }>;", "scene.views[0];");

		assert_eq!(reader, other_reader, "shaders sharing a layer should share its set identity");
		assert_ne!(reader, renamed, "changed layer should not match old set identity");
	}
}

use std::fmt;

use serde::Deserialize as _;
use serde::de::{self, MapAccess, SeqAccess, Visitor};
use utils::{
	Extent,
	json::{JsonContainerTrait as _, JsonValueTrait as _},
};

use super::super::{
	BEADType, ResourceId,
	handler::{AssetHandler, BakeContext, LoadErrors},
};
use crate::shader::program::ProgramTransform;
use crate::{
	ProcessedAsset,
	r#async::spawn_cpu_task,
	online_docs_url,
	resources::shading::material::{SetInterface, Shader, ShaderInterface},
	shader::{
		artifact::finalize_platform_shader_artifact,
		besl::{
			backends::{
				platform::{LoweredPlatformShader, PlatformShaderCompiler, PlatformShaderLanguage, PlatformToolchain},
				tile,
			},
			evaluation::ProgramEvaluation,
		},
		generator::{ShaderGenerationSettings, Stages},
		pixel_chain,
	},
	types::ShaderTypes,
};
