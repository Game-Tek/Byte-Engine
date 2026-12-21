//! The interfaces a bake builds shader programs through: the generators that turn material graphs into BESL, the
//! transform renderers apply to standalone programs, the shader compiler, and the prepared shaders they exchange.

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

/// The `ProgramGenerator` trait turns a material's BEMX graph into the BESL program its renderer evaluates.
///
/// Each renderer owns how a material reaches its output: the entry point, the bindings, the shader stage, and the code
/// around the surface. Install one per material domain with `AssetManager::set_program_generator`, so
/// every material of that domain, such as every `World` material from `.bema`, glTF, and FBX files, targets its
/// renderer.
/// Generators write node values with [`bemx::besl::Lowering`].
///
/// The methods that take `read` call it with the full name of each application parameter that decided their result, such
/// as `render.decals.enabled`. That includes the parameters that decide what [`Self::embedded_domains`], [`Self::assembles`],
/// and [`Self::assembled_key`] answered for it. The bake records each one, so changing a parameter makes only the
/// materials that depend on it stale. A parameter that isn't reported leaves outdated shaders in the store.
pub trait ProgramGenerator: Send + Sync {
	/// Returns the producer asset to link against when this generator bakes a raster fragment.
	fn raster_producer(&self) -> Option<&str> {
		None
	}

	/// Returns a fingerprint of everything that decides what the generator builds besides a material's graph and
	/// parameters, the module files it brings in, and the parameters it reports: its code and options no parameter sets.
	///
	/// The asset manager records it with every material it bakes, so a changed generator makes them stale.
	fn identity(&self) -> u64;

	/// Returns the sets of modules the generator's programs bring in, each module as a path from the asset root such
	/// as `::byte_engine::rendering::visibility::layouts::scene`.
	///
	/// The bake reads each set's files, and the files of the modules those use, from the assets, and passes them to
	/// the `generate` methods as [`ProgramModules`]. Reading them there records each file as a source of the material,
	/// so editing a module bakes the materials that bring it in again. A generator whose programs bring in no modules
	/// keeps the default.
	fn module_sets(&self) -> &[&[&str]] {
		&[]
	}

	/// Returns the domains whose material variants this generator's per-material programs hold code for, such as the
	/// decals a surface shader blends over its own material.
	///
	/// The bake of each material of this generator's domain finds every variant of these domains among the assets,
	/// bakes it, keys it with [`Self::embedded_key`], and passes one arm per key to [`Self::generate`] as `embedded`.
	/// The material depends on each one, and on the set of them, so adding, removing, or editing one bakes every
	/// material of this domain again. A generator of an embedded domain must not embed this one back. A generator
	/// whose programs hold only their own material keeps the default.
	fn embedded_domains(&self) -> &[&str] {
		&[]
	}

	/// Returns the key this generator's per-material programs match the embedded `material` by, or `None` when they
	/// hold no code for it. Two variants that share a program and static values share a key, and so one arm.
	///
	/// The renderer computes the same key at run time to pick the arm. A generator that names
	/// [`Self::embedded_domains`] implements this.
	fn embedded_key(&self, material: &AssembledMaterial<'_>) -> Result<Option<u32>, String> {
		let _ = material;
		Ok(None)
	}

	/// Builds the BESL program that evaluates `graph` for a material whose parameters are `parameters`, in the order
	/// the renderer binds them, and the settings of the stage it runs in, or `None` when the renderer evaluates its
	/// materials in shaders it assembles after the bake instead. The bake names the settings after the shader it stores
	/// and stores the material's [`MaterialProgram`](crate::resources::shading::material::MaterialProgram) either way.
	///
	/// `embedded` holds one arm per [`Self::embedded_key`] of the stored variants of [`Self::embedded_domains`], in key
	/// order, and is empty for a generator that names none. `modules` holds the files of [`Self::module_sets`]. Returns
	/// the error text to report when the graph needs something the renderer cannot supply, such as a parameter
	/// `parameters` does not declare.
	fn generate<'a>(
		&self,
		graph: &'a bemx::Graph,
		parameters: &'a [MaterialParameter],
		embedded: &'a [AssembledArm<'a>],
		modules: &'a ProgramModules,
		read: &mut dyn FnMut(&str),
	) -> Result<Option<(besl::parser::Node<'a>, ShaderGenerationSettings)>, String>;

	/// Builds the closest-hit BESL program that reports `graph`'s surface to the rays that hit it, or `None` when the
	/// renderer traces no rays.
	///
	/// The bake stores the shader beside the one [`Self::generate`] builds, and the renderer's ray tracing pipelines run
	/// it for hits on surfaces of the material. Returns the error text to report, as [`Self::generate`] does.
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

	/// Returns whether this generator builds the assembled shader `id`, a `.uber` resource ID its renderer names.
	///
	/// The bake asks every installed generator. Every generator that claims the shader adds the materials of its own
	/// domain, keyed by its [`Self::assembled_key`], and the claiming generator of the first domain in name order
	/// builds the shader from all of them. So a renderer that draws several domains, such as `World` and `Impostor`,
	/// installs one generator per domain that claims the same shaders. A generator that assembles no shaders keeps the
	/// default.
	fn assembles(&self, id: &str) -> bool {
		let _ = id;
		false
	}

	/// Narrows `query`, which already asks for the `Variant` resources of this generator's domain, to the variants the
	/// assembled shader `id` can evaluate, by their indexed properties such as `alpha_mode`.
	///
	/// The bake depends on every variant the query matches, so a narrower query keeps edits to variants the shader
	/// never evaluates from rebaking it. It must match every variant [`Self::assembled_key`] keeps. A generator that
	/// assembles no shaders, or whose shaders can evaluate any variant of the domain, keeps the default.
	fn assembled_query(&self, id: &str, query: Query) -> Result<Query, String> {
		let _ = id;
		Ok(query)
	}

	/// Returns the key of the arm that evaluates `material`, a material of this generator's domain, in the assembled
	/// shader `id`, a `.uber` resource ID the renderer names, or `None` when that shader leaves the material out.
	///
	/// Materials with equal keys must generate equal code, because the shader holds one arm per key. The renderer
	/// computes the same key for a material at runtime to find out whether a baked shader evaluates it.
	fn assembled_key(&self, id: &str, material: &AssembledMaterial<'_>) -> Result<Option<u32>, String> {
		let _ = (id, material);
		Err(NO_ASSEMBLED_SHADERS.to_string())
	}

	/// Returns the specialization constants a material variant gives each shader of its material, by the shader's
	/// stage, for every stage whose program declares some.
	///
	/// `variable_values` holds, for each of its variables in declaration order, the components of the value when it is
	/// static, or `None` for a dynamic value or an image, as
	/// [`VariantModel::variable_values`] gives them. The renderer specializes the material's shaders with the same
	/// constants when it draws the variant. On DX12, which has no specialization constants, the bake compiles one
	/// variant of each shader for every distinct set the variants in the store give it; see `SHADER_VARIANTS`. A
	/// generator whose programs declare no specialization constants keeps the default.
	fn specializations(
		&self,
		variable_values: &[Option<&[f32]>],
		read: &mut dyn FnMut(&str),
	) -> Vec<(ShaderTypes, Vec<SpecializationConstant>)> {
		let _ = (variable_values, read);
		Vec::new()
	}

	/// Builds the assembled shader `id`, with one arm for each of `arms`, and the settings to compile it with.
	///
	/// The bake calls it once all materials are baked, with every material [`Self::assembled_key`] keeps.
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

/// The `ProgramModules` struct holds the module files a [`ProgramGenerator`]'s programs bring in, one list per set
/// of [`ProgramGenerator::module_sets`].
///
/// A bake loads them from the asset files and passes them to the generator, which attaches the list of the set a
/// program brings in with [`besl::attach_modules`]. Outside a bake, build one with [`Self::load`].
#[derive(Default)]
pub struct ProgramModules {
	sets: Vec<(Vec<String>, Vec<besl::LoadedModule>)>,
}

impl ProgramModules {
	/// Loads every set of `sets`, and the modules they use, with `read`, which returns the source of a module file
	/// named by its path from the asset root, or `None` when the file doesn't exist.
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

/// The `AssembledMaterial` struct is one material variant an assembled evaluation shader can evaluate, or a
/// per-material program can embed: its program and the values that specialize it.
///
/// The bake reads one for every variant in the store and passes them to [`ProgramGenerator::assembled_key`], and
/// passes the ones of a generator's [`ProgramGenerator::embedded_domains`] to [`ProgramGenerator::embedded_key`].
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

/// The `AssembledArm` struct is one arm of an assembled evaluation shader: the code that evaluates the materials
/// whose key is `key`. Pass every arm to [`ProgramGenerator::generate_assembled`], or the embedded ones to
/// [`ProgramGenerator::generate`].
pub struct AssembledArm<'a> {
	/// The key, as the decimal literal the shader matches.
	pub key: &'a str,
	/// One of the materials the arm evaluates; all of them generate the same code.
	pub material: &'a AssembledMaterial<'a>,
}

/// The `MaterialParameter` struct declares one value or texture a material supplies, so a generated program can bind
/// what a graph's parameter and image nodes name.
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
	/// A value of the given type, which [`bemx::Node::Parameter`] reads, that the application can change while the
	/// material is in use. The program reads it from memory the renderer writes.
	Dynamic(bemx::Type),
	/// A texture, which [`bemx::Node::Image`] samples.
	Texture,
}

impl ParameterKind {
	/// Returns the kind of a `.bema` variable of `data_type` (`float`, `vec2f`, `vec3f`, `vec4f`, or `Texture2D`), or `None`
	/// for a data type no variable can have. A texture is never dynamic.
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

/// The `ProgramTransform` trait lets a renderer adapt standalone BESL programs before they link, such as by adding
/// the helper functions every one of its shaders may call.
///
/// Install one with `AssetManager::set_program_transform`.
/// Materials do not go through it: they are BEMX
/// graphs that a [`ProgramGenerator`] turns into whole programs.
pub trait ProgramTransform: Send + Sync {
	/// Returns `program` adapted to the renderer, before it links.
	///
	/// Call `read` with the full name of each application parameter that decides the result for this program, such as
	/// `render.gtao.enabled`. The bake records it, so changing the parameter makes only the shaders that depend on it stale.
	fn transform<'a>(&self, program: besl::parser::Node<'a>, read: &mut dyn FnMut(&str)) -> besl::parser::Node<'a>;

	/// Returns a fingerprint of everything that decides what [`Self::transform`] returns for a program besides the
	/// parameters it reports: the transform's code and options no parameter sets.
	///
	/// The asset manager records it with every standalone shader it bakes, so a changed transform makes them stale.
	fn identity(&self) -> u64;
}

/// The `ShaderCompiler` trait lets every handler compile shaders through the platform toolchain in production and
/// through a test double in handler tests.
///
/// It covers only the toolchain step: linking and lowering always run, in `BakeContext::prepare_shader`. The asset
/// manager owns one, which handlers reach through `BakeContext::compile_prepared`. A new manager uses
/// [`PlatformShaderCompilerAdapter`]; tests replace it with `AssetManager::set_shader_compiler`.
pub(crate) trait ShaderCompiler: Send + Sync {
	/// Compiles `shader`, already linked and lowered, into the shader `id`.
	fn compile<'a>(
		&'a self,
		shader: PreparedBeslShader,
		id: &'a str,
	) -> crate::r#async::BoxedFuture<'a, Result<(Shader, Box<[u8]>), String>>;

	/// Describes the toolchain, with its version and flags, so a shader compiled by another one is stale. A compiler
	/// that runs no toolchain, such as a test double, keeps the default.
	fn identity(&self) -> crate::r#async::BoxedFuture<'_, Result<String, String>> {
		Box::pin(async { Ok("no toolchain".to_string()) })
	}
}

/// The `PlatformShaderCompilerAdapter` struct keeps asset baking on the platform compiler selected by resource
/// management.
///
/// It owns the [`PlatformToolchain`] every bake of its asset manager compiles with, so concurrent bakes share the
/// toolchain's identity, headers, and in-flight compiles.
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

/// Links a parsed shader and reflects its resource interface before platform lowering starts, and returns the stage the
/// platform runs it as, which differs from `stage` only for a `Tile` shader on a platform without tile functions.
///
/// `name` names the layout of the descriptors the shader declares itself; layers name their own by their paths.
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

	// A tile shader's outputs are reflected first. Platforms without tile functions then turn them into storage images,
	// which the set evaluation below reflects as one more set.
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

/// The `PreparedBeslShader` struct holds a linked and lowered BESL shader whose platform compilation has not run yet.
///
/// Generated material shaders use it to reuse a stored binary when [`Self::cache_key`] matches. Create it with
/// [`prepare_besl_shader`], then call [`Self::compile`] when no stored binary matches.
#[derive(Clone)]
pub(crate) struct PreparedBeslShader {
	stage: ShaderTypes,
	interface: ShaderInterface,
	lowered: LoweredPlatformShader,
	/// The BESL source the shader was prepared from, kept only while a bake interceptor is installed.
	source: Option<String>,
}

/// Links a parsed shader, reflects its resource interface, and lowers it to platform source without compiling it.
///
/// Next, call [`PreparedBeslShader::compile`].
pub(crate) fn prepare_besl_shader(
	builtins: &besl::Builtins,
	parsed: besl::parser::Node<'_>,
	settings: &ShaderGenerationSettings,
) -> Result<PreparedBeslShader, String> {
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
		stage: stage.into(),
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

	/// Returns a key that changes whenever compiling this shader could produce a different binary.
	///
	/// The key covers the lowered platform source, which already reflects the program generator or transform, the BESL backend,
	/// and the generation settings, together with the stage, the compiler diagnostic name, and `compiler_identity`
	/// from [`PlatformToolchain::identity`].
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

	/// Gives the specialization constants of this shader's HLSL the values of `constants`, for the DX12 variants a
	/// bake compiles beside the shader; see [`crate::resources::shading::material::ShaderVariants`].
	///
	/// DX12 has no specialization constants, so each variant compiles the HLSL with the constants defined ahead of it.
	/// Compile the result as any other shader, so it gets the same DXC flags.
	pub(crate) fn define_hlsl_specialization(&mut self, constants: &[crate::resources::shading::material::SpecializationConstant]) {
		let defines = crate::shader::besl::backends::hlsl::specialization_defines(constants);
		self.lowered.source.insert_str(0, &defines);
	}

	/// Compiles this shader with the platform toolchain and returns its resource model and binary payload.
	///
	/// The compiled resource interface and workgroup must match semantic reflection, so a backend that drifts from
	/// BESL fails the bake instead of producing a shader the renderer binds wrongly. Next, store the shader and its
	/// payload with the handler's `BakeContext`.
	pub(crate) async fn compile(self, toolchain: &PlatformToolchain, id: &str) -> Result<(Shader, Box<[u8]>), String> {
		let compiled = self.lowered.compile(toolchain).await?;

		let compiled_workgroup = compiled.extent.map(|extent| extent.as_tuple());

		if compiled_workgroup != self.interface.workgroup_size {
			return Err(
				"BESL shader workgroup mismatch. The most likely cause is that the active platform compiler did not preserve the configured compute, task, or mesh workgroup."
					.to_string(),
			);
		}

		let platform = PlatformShaderLanguage::current_platform();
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

/// The `LinkingShaderCompiler` struct stands in for the platform toolchain in tests and keeps the interface reflection
/// found, so tests depend only on BESL generation, linking, and lowering.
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
