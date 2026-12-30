//! Bake-time shader program interfaces: material [`ProgramGenerator`], standalone [`ProgramTransform`], shader compiler, and prepared shaders.

use utils::Extent;

use crate::formats::bemx;
use crate::resource::storage_backend::Query;
use crate::resources::shading::material::{SetInterface, Shader, ShaderInterface, SpecializationConstant, VariantModel};
use crate::shader::artifact::finalize_platform_shader_artifact;
use crate::shader::besl::backends::platform::{
	LoweredPlatformShader, PlatformShaderCompiler, PlatformShaderLanguage, PlatformToolchain,
};
use crate::shader::besl::backends::tile;
use crate::shader::besl::evaluation::ProgramEvaluation;
use crate::shader::generator::{ShaderGenerationSettings, Stages};
use crate::types::{AlphaMode, ShaderTypes};

/// Lowers a material's BEMX graph into renderer-specific BESL (install per domain via `AssetManager::set_program_generator`, using [`bemx::besl::Lowering`]).
/// Methods taking `read` must report every application parameter (e.g. `render.decals.enabled`) that affected their result or [`Self::embedded_domains`]/[`Self::assembles`]/[`Self::assembled_key`] so bakes invalidate accurately.
pub trait ProgramGenerator: Send + Sync {
	/// Returns the producer asset to link against when this generator bakes a raster fragment.
	fn raster_producer(&self) -> Option<&str> {
		None
	}

	/// Fingerprint of generator code/non-parameter config (excluding graph, material/reported params, and modules) recorded to invalidate stale bakes.
	fn identity(&self) -> u64;

	/// Asset-root module sets this generator imports; tracked as bake inputs and passed to `generate` via [`ProgramModules`].
	fn module_sets(&self) -> &[&[&str]] {
		&[]
	}

	/// Domains whose variants are baked, keyed via [`Self::embedded_key`], and passed as `embedded` to [`Self::generate`] (must not cycle).
	fn embedded_domains(&self) -> &[&str] {
		&[]
	}

	/// Runtime-matching arm key for an embedded `material` (`None` to skip); equal programs + static values share a key.
	fn embedded_key(&self, material: &AssembledMaterial<'_>) -> Result<Option<u32>, String> {
		let _ = material;
		Ok(None)
	}

	/// Builds the per-material BESL program and stage settings (or `None` for assembled shaders); [`MaterialProgram`](crate::resources::shading::material::MaterialProgram) is always stored.
	/// `embedded` carries [`Self::embedded_key`] arms in key order; `modules` holds [`Self::module_sets`].
	fn generate<'a>(
		&self,
		graph: &'a bemx::Graph,
		parameters: &'a [MaterialParameter],
		embedded: &'a [AssembledArm<'a>],
		modules: &'a ProgramModules,
		read: &mut dyn FnMut(&str),
	) -> Result<Option<(besl::parser::Node<'a>, ShaderGenerationSettings)>, String>;

	/// Builds the optional closest-hit BESL program stored alongside [`Self::generate`] for ray tracing.
	fn generate_hit<'a>(
		&self,
		graph: &'a bemx::Graph,
		parameters: &'a [MaterialParameter],
		modules: &'a ProgramModules,
		read: &mut dyn FnMut(&str),
	) -> Result<Option<besl::parser::Node<'a>>, String> {
		let _ = (graph, parameters, modules, read);
		Ok(None)
	}

	/// Reports whether this generator contributes its domain's [`Self::assembled_key`] arms to `.uber` shader `id` (first claiming domain builds it).
	fn assembles(&self, id: &str) -> bool {
		let _ = id;
		false
	}

	/// Narrows `query` to variants `id` can evaluate (must be a superset of [`Self::assembled_key`]) so irrelevant edits don't rebake `id`.
	fn assembled_query(&self, id: &str, query: Query) -> Result<Query, String> {
		let _ = id;
		Ok(query)
	}

	/// Arm key for `material` in `.uber` shader `id` (`None` to omit); equal keys must generate identical code and match runtime lookup.
	fn assembled_key(&self, id: &str, material: &AssembledMaterial<'_>) -> Result<Option<u32>, String> {
		let _ = (id, material);
		Err(NO_ASSEMBLED_SHADERS.to_string())
	}

	/// Per-stage specialization constants from [`VariantModel::variable_values`] (used at pipeline creation, or AOT-baked on DX12 via `SHADER_VARIANTS`).
	fn specializations(
		&self,
		variable_values: &[Option<&[f32]>],
		read: &mut dyn FnMut(&str),
	) -> Vec<(ShaderTypes, Vec<SpecializationConstant>)> {
		let _ = (variable_values, read);
		Vec::new()
	}

	/// Builds assembled `.uber` shader `id` from all deduplicated [`Self::assembled_key`] `arms`.
	fn generate_assembled<'a>(
		&self,
		id: &str,
		arms: &'a [AssembledArm<'a>],
		modules: &'a ProgramModules,
		read: &mut dyn FnMut(&str),
	) -> Result<(besl::parser::Node<'a>, ShaderGenerationSettings), String> {
		let _ = (id, arms, modules, read);
		Err(NO_ASSEMBLED_SHADERS.to_string())
	}
}

/// Loaded module files for each set in [`ProgramGenerator::module_sets`], attached via [`besl::attach_modules`] (or built via [`Self::load`]).
#[derive(Default)]
pub struct ProgramModules {
	sets: Vec<(Vec<String>, Vec<besl::LoadedModule>)>,
}

impl ProgramModules {
	/// Loads all `sets` and their transitive imports via `read` (asset-root path -> source).
	pub fn load(sets: &[&[&str]], mut read: impl FnMut(&str) -> Option<String>) -> Result<Self, besl::CompilationError> {
		let mut modules = Self::default();
		for set in sets {
			let files = besl::ModuleLoader::load(&uses(set), &mut read)?;
			modules.add(set, files);
		}
		Ok(modules)
	}

	/// Adds the loaded `files` of the module set `set`, so [`Self::get`] returns them for it.
	pub(crate) fn add(&mut self, set: &[&str], files: Vec<besl::LoadedModule>) {
		self.sets.push((set.iter().map(|module| module.to_string()).collect(), files));
	}

	/// Returns the files of the set `modules` names, or none when the bake loaded no such set.
	pub fn get(&self, modules: &[&str]) -> &[besl::LoadedModule] {
		self.sets
			.iter()
			.find(|(set, _)| set.iter().map(String::as_str).eq(modules.iter().copied()))
			.map_or(&[], |(_, files)| files)
	}
}

/// Returns BESL source that brings in every one of `modules`.
pub(crate) fn uses(modules: &[&str]) -> String {
	modules.iter().map(|module| format!("use {module}::*;")).collect()
}

/// Material variant passed to [`ProgramGenerator::assembled_key`] and [`ProgramGenerator::embedded_key`].
pub struct AssembledMaterial<'a> {
	pub graph: &'a bemx::Graph,
	/// The parameters the program binds, in binding order.
	pub parameters: &'a [MaterialParameter],
	/// See [`MaterialProgram::identity`](crate::resources::shading::material::MaterialProgram::identity).
	pub identity: u64,
	/// The components of every static value parameter of [`Self::parameters`], in their order.
	pub static_values: &'a [Vec<f32>],
	pub alpha_mode: AlphaMode,
	/// The domain of the material, such as `World`, which says what the material's arm reconstructs before its graph.
	pub domain: &'a str,
}

/// One keyed arm for [`ProgramGenerator::generate_assembled`] or [`ProgramGenerator::generate`] (`embedded`).
pub struct AssembledArm<'a> {
	/// The key, as the decimal literal the shader matches.
	pub key: &'a str,
	/// One of the materials the arm evaluates; all of them generate the same code.
	pub material: &'a AssembledMaterial<'a>,
}

/// Material parameter declaration bound into generated programs for graph parameter/image nodes.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct MaterialParameter {
	pub name: String,
	pub kind: ParameterKind,
}

/// The `ParameterKind` enum tells a program generator how a material parameter is bound.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ParameterKind {
	/// A constant of the given type, which [`bemx::Node::Parameter`] reads. Its value is compiled into the program.
	Value(bemx::Type),
	/// Runtime-mutable value read by [`bemx::Node::Parameter`] from renderer-updated memory.
	Dynamic(bemx::Type),
	/// A texture, which [`bemx::Node::Image`] samples.
	Texture,
}

impl ParameterKind {
	/// Parses a `.bema` variable type (`float`, `vec2f`, `vec3f`, `vec4f`, or non-dynamic `Texture2D`).
	pub(crate) fn from_data_type(data_type: &str, dynamic: bool) -> Option<Self> {
		let r#type = match data_type {
			"float" => bemx::Type::Float,
			"vec2f" => bemx::Type::Vector2,
			"vec3f" => bemx::Type::Vector3,
			"vec4f" => bemx::Type::Vector4,
			"Texture2D" if !dynamic => return Some(Self::Texture),
			_ => return None,
		};
		Some(if dynamic { Self::Dynamic(r#type) } else { Self::Value(r#type) })
	}

	/// Returns the `.bema` data type of this kind, which [`Self::from_data_type`] reads back.
	pub(crate) fn data_type(self) -> &'static str {
		match self {
			Self::Value(r#type) | Self::Dynamic(r#type) => match r#type {
				bemx::Type::Float => "float",
				bemx::Type::Vector2 => "vec2f",
				bemx::Type::Vector3 => "vec3f",
				_ => "vec4f",
			},
			Self::Texture => "Texture2D",
		}
	}
}

/// Adapts standalone BESL ASTs before linking (install via `AssetManager::set_program_transform`; materials use [`ProgramGenerator`]).
pub trait ProgramTransform: Send + Sync {
	/// Returns `program` adapted to the renderer, before it links.
	///
	/// Call `read` with the full name of each application parameter that decides the result for this program, such as
	/// `render.gtao.enabled`. The bake records it, so changing the parameter makes only the shaders that depend on it stale.
	fn transform<'a>(&self, program: besl::parser::Node<'a>, read: &mut dyn FnMut(&str)) -> besl::parser::Node<'a>;

	/// Fingerprint of transform code/non-parameter config (excluding reported parameters) recorded with standalone shaders to invalidate stale bakes.
	fn identity(&self) -> u64;
}

/// Compiles linked/lowered shaders via the platform toolchain ([`PlatformShaderCompilerAdapter`]) or a test double.
pub(crate) trait ShaderCompiler: Send + Sync {
	/// Compiles `shader`, already linked and lowered, into the shader `id`.
	fn compile<'a>(
		&'a self,
		shader: PreparedBeslShader,
		id: &'a str,
	) -> crate::r#async::BoxedFuture<'a, Result<(Shader, Box<[u8]>), String>>;

	/// Toolchain version/flags identity for cache invalidation (test doubles keep the default).
	fn identity(&self) -> crate::r#async::BoxedFuture<'_, Result<String, String>> {
		Box::pin(async { Ok("no toolchain".to_string()) })
	}
}

/// Production [`ShaderCompiler`] owning one shared [`PlatformToolchain`] across concurrent bakes.
pub(crate) struct PlatformShaderCompilerAdapter {
	toolchain: PlatformToolchain,
}

impl PlatformShaderCompilerAdapter {
	/// Creates an adapter with a fresh toolchain, which queries the platform compiler on first use.
	pub(crate) fn new() -> Self {
		Self {
			toolchain: PlatformToolchain::new(),
		}
	}
}

impl ShaderCompiler for PlatformShaderCompilerAdapter {
	fn identity(&self) -> crate::r#async::BoxedFuture<'_, Result<String, String>> {
		Box::pin(self.toolchain.identity())
	}

	fn compile<'a>(
		&'a self,
		shader: PreparedBeslShader,
		id: &'a str,
	) -> crate::r#async::BoxedFuture<'a, Result<(Shader, Box<[u8]>), String>> {
		Box::pin(shader.compile(&self.toolchain, id))
	}
}

/// Links a parsed shader, reflects its interface (`name` names its own set layout), and returns its lowered stage.
#[cfg(test)]
pub(crate) fn prepare_shader<'b>(
	builtins: &'b besl::Builtins,
	parsed: besl::parser::Node<'_>,
	name: &str,
	stage: Stages,
) -> Result<(besl::Program<'b>, ShaderInterface, Stages), String> {
	prepare_shader_with_options(builtins, parsed, name, stage, false)
}

fn prepare_shader_with_options<'b>(
	builtins: &'b besl::Builtins,
	parsed: besl::parser::Node<'_>,
	name: &str,
	stage: Stages,
	flatten_sets: bool,
) -> Result<(besl::Program<'b>, ShaderInterface, Stages), String> {
	let mut program = besl::lex(builtins, parsed).map_err(|error| {
		format!("Failed to link BESL source ({error:?}). The most likely cause is an unresolved or invalid shader declaration.")
	})?;

	program.get_main().ok_or_else(|| {
		"Missing BESL main function. The most likely cause is that the shader does not declare `main`.".to_string()
	})?;

	if flatten_sets {
		program.flatten_descriptor_sets();
	}

	// Reflect tile outputs first so non-tile platforms can lower them into an extra storage-image set.
	let tile = match stage {
		Stages::Tile { tile, .. } => Some(tile::reflect(tile, name, &program)?),
		_ => None,
	};
	let stage = PlatformShaderLanguage::current_platform().lower_stage(stage, name, &mut program)?;

	// Reflect the declarations that reach the entry point, using the same dependency walk as the backends.
	let raster_main = matches!(stage, Stages::Vertex | Stages::Mesh { .. } | Stages::Fragment { .. })
		.then(|| program.get_main().unwrap());
	let varyings = raster_main
		.into_iter()
		.flat_map(|main| crate::shader::generator::ordered_shader_nodes(&program, &main, "BESL"))
		.filter_map(|node| {
			let (name, format, location, per_primitive) = match (stage, program[&node].node()) {
				(Stages::Vertex | Stages::Mesh { .. }, besl::Nodes::Output { name, format, location, per_vertex, .. }) =>
					(*name, *format, *location, matches!(stage, Stages::Mesh { .. }) && !*per_vertex),
				(Stages::Fragment { .. }, besl::Nodes::Input { name, format, location, per_primitive }) =>
					(*name, *format, *location, *per_primitive),
				_ => return None,
			};
			let name = program.text(name);
			if besl::is_position_output(name)
				|| besl::is_render_target_array_index_output(name)
				|| matches!(name, besl::PIXEL_BUILTIN | besl::PRIMITIVE_INDEX_BUILTIN)
			{
				return None;
			}
			Some(crate::resources::shading::material::RasterVarying {
				name: name.to_owned(),
				format: program.name(format)?.to_owned(),
				location,
				per_primitive,
			})
		})
		.collect();
	let evaluation = ProgramEvaluation::from_program(&mut program)?;
	let ray_payload = evaluation.ray_payload().cloned();
	let sets = evaluation
		.into_sets()
		.into_iter()
		.map(|set| SetInterface::new(set, name))
		.collect();

	Ok((
		program,
		ShaderInterface {
			varyings,
			workgroup_size: stage.local_size().map(|local_size| local_size.as_tuple()),
			sets,
			ray_payload,
			tile,
		},
		stage,
	))
}

/// Linked and lowered BESL shader awaiting compilation (check [`Self::cache_key`] before [`Self::compile`]).
#[derive(Clone)]
pub(crate) struct PreparedBeslShader {
	stage: ShaderTypes,
	interface: ShaderInterface,
	lowered: LoweredPlatformShader,
	/// The BESL source the shader was prepared from, kept only while a bake interceptor is installed.
	source: Option<String>,
}

/// Links, reflects, and lowers a parsed shader to platform source ready for [`PreparedBeslShader::compile`].
pub(crate) fn prepare_besl_shader(
	builtins: &besl::Builtins,
	parsed: besl::parser::Node<'_>,
	settings: &ShaderGenerationSettings,
) -> Result<PreparedBeslShader, String> {
	// A screen shader lowers to a fragment shader, but keeps its stage so only screen pipelines run it.
	let screen = matches!(settings.stage, Stages::Screen);
	let (mut program, mut interface, stage) =
		prepare_shader_with_options(builtins, parsed, &settings.name, settings.stage, settings.flatten_sets)?;
	let settings = ShaderGenerationSettings {
		stage,
		name: settings.name.clone(),
		flatten_sets: settings.flatten_sets,
	};
	let mut lowered = PlatformShaderCompiler::new().lower(&settings, &mut program)?;
	if let Some(tile) = &mut interface.tile {
		tile.threadgroup_memory = std::mem::take(&mut lowered.threadgroup_memory);
	}

	Ok(PreparedBeslShader {
		stage: if screen { ShaderTypes::Screen } else { stage.into() },
		interface,
		lowered,
		source: None,
	})
}

impl PreparedBeslShader {
	/// Checks a paired fragment against its producer and applies the producer's register layout before DXC runs.
	pub(crate) fn link_fragment(&mut self, producer: &Shader) -> Result<(), String> {
		self.interface.validate_fragment_inputs(producer)?;
		if PlatformShaderLanguage::current_platform().is_hlsl() {
			crate::shader::besl::backends::hlsl::link_fragment_inputs(
				&mut self.lowered.source,
				&self.interface.varyings,
				&producer.interface.varyings,
			);
		}
		Ok(())
	}

	/// Keeps `source`, the BESL the shader was prepared from, so a bake interceptor can receive it with the binary.
	pub(crate) fn keep_source(&mut self, source: Option<String>) {
		self.source = source;
	}

	/// Takes the BESL source [`Self::keep_source`] kept, if any.
	pub(crate) fn take_source(&mut self) -> Option<String> {
		self.source.take()
	}

	/// Returns the platform source the shader lowered to, which the platform compiler compiles.
	pub(crate) fn platform_source(&self) -> &str {
		&self.lowered.source
	}

	/// Returns the stage the shader runs in, for test compilers that build their shader by hand.
	#[cfg(test)]
	pub(crate) fn stage(&self) -> ShaderTypes {
		self.stage
	}

	/// Returns the resource interface semantic reflection found, for bakes that check it before compiling.
	pub(crate) fn interface(&self) -> &ShaderInterface {
		&self.interface
	}

	/// Content hash over platform, stage, [`PlatformToolchain::identity`], diagnostic name, and lowered source.
	pub(crate) fn cache_key(&self, compiler_identity: &str) -> u64 {
		use std::io::Write as _;

		let mut context = md5::Context::new();
		let platform = PlatformShaderLanguage::current_platform();
		let (stage, name, source) = (self.stage, &self.lowered.name, &self.lowered.source);

		// NUL separators keep adjacent fields from running together into an identical byte stream.
		write!(context, "{platform:?}\0{stage:?}\0{compiler_identity}\0{name}\0{source}\0")
			.expect("MD5 context writes should not fail");

		// The low eight digest bytes form the key.
		u128::from_le_bytes(context.finalize().0) as u64
	}

	/// Prepends HLSL `#define`s for `constants` to compile DX12 AOT [`crate::resources::shading::material::ShaderVariants`].
	pub(crate) fn define_hlsl_specialization(&mut self, constants: &[crate::resources::shading::material::SpecializationConstant]) {
		let defines = crate::shader::besl::backends::hlsl::specialization_defines(constants);
		self.lowered.source.insert_str(0, &defines);
	}

	/// Compiles via `toolchain` and verifies compiled workgroup size matches reflection to catch backend drift.
	pub(crate) async fn compile(self, toolchain: &PlatformToolchain, id: &str) -> Result<(Shader, Box<[u8]>), String> {
		let platform = PlatformShaderLanguage::current_platform();
		#[cfg(target_os = "windows")]
		if platform.is_hlsl() {
			let compiled_workgroup = self.lowered.extent().map(|extent| extent.as_tuple());
			if compiled_workgroup != self.interface.workgroup_size {
				return Err(
					"BESL shader workgroup mismatch. The most likely cause is that the active platform compiler did not preserve the configured compute, task, or mesh workgroup."
						.to_string(),
				);
			}
			let bytes = toolchain
				.compile_hlsl(self.lowered.source, id.to_owned(), platform.entry_point(), self.stage)
				.await?;
			return Ok((
				Shader {
					stage: self.stage,
					interface: self.interface,
					artifact: crate::resources::shading::material::ShaderArtifact::Dxil,
				},
				bytes,
			));
		}

		let compiled = self.lowered.compile(toolchain).await?;

		let compiled_workgroup = compiled.extent.map(|extent| extent.as_tuple());

		if compiled_workgroup != self.interface.workgroup_size {
			return Err(
				"BESL shader workgroup mismatch. The most likely cause is that the active platform compiler did not preserve the configured compute, task, or mesh workgroup."
					.to_string(),
			);
		}

		let (artifact, bytes) = finalize_platform_shader_artifact(platform, self.stage, id, compiled.binary)?;

		Ok((
			Shader {
				stage: self.stage,
				interface: self.interface,
				artifact,
			},
			bytes,
		))
	}
}

/// The error [`ProgramGenerator`]'s assembled-shader methods report for a renderer that assembles no shaders.
const NO_ASSEMBLED_SHADERS: &str = "This renderer assembles no evaluation shaders. The most likely cause is a bake of a `.uber` resource in a project whose renderer evaluates each material with its own shader. Bake only the resources the renderer's material evaluation mode names.";

/// Test [`ShaderCompiler`] stub that preserves reflected interfaces without invoking a platform toolchain.
#[cfg(test)]
pub(crate) struct LinkingShaderCompiler;

#[cfg(test)]
impl ShaderCompiler for LinkingShaderCompiler {
	fn compile<'a>(
		&'a self,
		shader: PreparedBeslShader,
		_id: &'a str,
	) -> crate::r#async::BoxedFuture<'a, Result<(Shader, Box<[u8]>), String>> {
		Box::pin(async move {
			Ok((
				Shader {
					stage: shader.stage(),
					interface: shader.interface().clone(),
					artifact: crate::resources::shading::material::ShaderArtifact::Spirv,
				},
				b"compiled-shader".to_vec().into_boxed_slice(),
			))
		})
	}
}
