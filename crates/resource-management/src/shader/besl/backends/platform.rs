use super::tile;
#[cfg(target_os = "linux")]
use crate::shader::besl::backends::glsl::GLSLTranspiler;
#[cfg(target_os = "windows")]
use crate::shader::besl::backends::hlsl::HLSLTranspiler;
#[cfg(target_vendor = "apple")]
use crate::shader::besl::backends::msl::MSLTranspiler;
use crate::shader::generator::{CompiledShader, ShaderGenerationSettings, Stages};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PlatformShaderLanguage {
	Glsl,
	Hlsl,
	Msl,
}

impl PlatformShaderLanguage {
	pub const fn current_platform() -> Self {
		if cfg!(target_vendor = "apple") {
			Self::Msl
		} else if cfg!(target_os = "windows") {
			Self::Hlsl
		} else {
			Self::Glsl
		}
	}

	/// Returns the usual file extension of source in this language, which names the lowered source a bake intercepts.
	pub const fn extension(self) -> &'static str {
		match self {
			Self::Glsl => "glsl",
			Self::Hlsl => "hlsl",
			Self::Msl => "msl",
		}
	}

	/// Returns the usual file extension of the binary this language compiles to, or `None` when the platform keeps
	/// the source as the shader's binary, as HLSL does until the device compiles it.
	pub const fn binary_extension(self) -> Option<&'static str> {
		match self {
			Self::Glsl => Some("spv"),
			Self::Hlsl => None,
			Self::Msl => Some("metallib"),
		}
	}

	pub const fn entry_point(self) -> &'static str {
		match self {
			Self::Glsl => "main",
			Self::Hlsl => "besl_main",
			Self::Msl => crate::shader::besl::backends::msl::MSL_ENTRY_POINT,
		}
	}

	/// Returns the stage that this language runs a shader of `stage` as, after rewriting `program` for it.
	///
	/// Metal runs a `Tile` shader as a tile function, unchanged. Other platforms run it as a compute shader: the tile
	/// stage's rules are checked while the program still has its outputs, and [`tile::lower_as_compute`] then rewrites
	/// it. Every platform runs a `Screen` shader as a fragment shader that tests depth first, unless it returns `depth`.
	/// Every other stage runs as itself. `name` names the shader in errors. Call it after [`tile::reflect`] and
	/// before evaluating the program's sets.
	pub(crate) fn lower_stage(self, stage: Stages, name: &str, program: &mut besl::Program) -> Result<Stages, String> {
		match stage {
			Stages::Screen => {
				super::validate_stage(stage, name, program)?;
				let writes_depth = program.get_main().is_some_and(|main| super::returns_depth(program, &main));
				Ok(Stages::Fragment {
					early_fragment_tests: !writes_depth,
				})
			}
			Stages::Tile { local_size, .. } if !self.is_msl() => {
				super::validate_stage(stage, name, program)?;
				tile::lower_as_compute(program)?;
				Ok(Stages::Compute { local_size })
			}
			stage => Ok(stage),
		}
	}

	pub const fn is_glsl(self) -> bool {
		matches!(self, Self::Glsl)
	}

	pub const fn is_msl(self) -> bool {
		matches!(self, Self::Msl)
	}

	pub const fn is_hlsl(self) -> bool {
		matches!(self, Self::Hlsl)
	}
}

/// The `Generator` struct selects the compiled shader backend that matches the current platform.
///
/// Each backend transpiler reads one linked program, so the generator creates one for every program it lowers.
pub struct Generator;

impl Default for Generator {
	fn default() -> Self {
		Self::new()
	}
}

impl Generator {
	pub fn new() -> Self {
		Self
	}

	/// Generates a compiled shader artifact for the current platform.
	///
	/// This is [`Self::lower`] followed by [`LoweredPlatformShader::compile`] on `toolchain`. Call those separately to
	/// skip compilation when a binary for the same [`LoweredPlatformShader::source`] and
	/// [`PlatformToolchain::identity`] is already stored.
	pub async fn generate(
		&mut self,
		toolchain: &PlatformToolchain,
		shader_generation_settings: &ShaderGenerationSettings,
		program: &mut besl::Program<'_>,
	) -> Result<CompiledShader, String> {
		self.lower(shader_generation_settings, program)?.compile(toolchain).await
	}

	/// Lowers a linked BESL program to the source text the current platform compiler consumes.
	///
	/// Lowering is cheap next to compilation. Next, hash the result with [`PlatformToolchain::identity`] to look up a
	/// stored binary, or call [`LoweredPlatformShader::compile`].
	pub fn lower(
		&mut self,
		shader_generation_settings: &ShaderGenerationSettings,
		program: &mut besl::Program,
	) -> Result<LoweredPlatformShader, String> {
		let (source, threadgroup_memory) = self.lower_program(shader_generation_settings, program)?;
		let extent = shader_generation_settings.stage.local_size();

		Ok(LoweredPlatformShader {
			name: shader_generation_settings.name.clone(),
			source,
			extent,
			threadgroup_memory,
		})
	}

	/// Lowers a linked BESL program to the source text the current platform compiler consumes, without reflecting its
	/// bindings.
	///
	/// GPU bake kernels use it on Metal and DX12, where they describe their bindings to GHI themselves. Shaders that
	/// need their bindings use [`Self::lower`].
	#[cfg(feature = "gpu-processing")]
	pub(crate) fn lower_source(
		&mut self,
		shader_generation_settings: &ShaderGenerationSettings,
		program: &mut besl::Program,
	) -> Result<String, String> {
		self.lower_program(shader_generation_settings, program)
			.map(|(source, _)| source)
	}

	/// Lowers `program` with the current platform's transpiler, and returns the source together with the bytes of each
	/// threadgroup argument of a Metal tile function, which is empty for every other shader.
	fn lower_program(
		&mut self,
		shader_generation_settings: &ShaderGenerationSettings,
		program: &mut besl::Program,
	) -> Result<(String, Vec<u32>), String> {
		let language = PlatformShaderLanguage::current_platform();
		super::validate_stage(shader_generation_settings.stage, &shader_generation_settings.name, program)?;

		match language {
			#[cfg(target_os = "linux")]
			PlatformShaderLanguage::Glsl => {
				let main = program.get_main().ok_or_else(missing_main_error)?;
				GLSLTranspiler::new(program)
					.generate(shader_generation_settings, &main)
					.map(|source| (source, Vec::new()))
					.map_err(|_| "Failed to generate initial GLSL shader".to_string())
			}
			#[cfg(target_vendor = "apple")]
			PlatformShaderLanguage::Msl => {
				let mut transpiler = MSLTranspiler::new(program);
				let source = transpiler.generate_program(shader_generation_settings).map_err(|_| {
					"Failed to generate MSL shader source. The most likely cause is a BESL construct the MSL backend can't lower."
						.to_string()
				})?;
				Ok((source, transpiler.tile_threadgroup_memory().to_vec()))
			}
			#[cfg(target_os = "windows")]
			PlatformShaderLanguage::Hlsl => {
				let main = program.get_main().ok_or_else(missing_main_error)?;
				HLSLTranspiler::new(program)
					.generate(shader_generation_settings, &main)
					.map(|source| (source, Vec::new()))
					.map_err(|_| {
						"Failed to generate HLSL shader source. The most likely cause is that the BESL program uses unsupported HLSL constructs."
							.to_string()
					})
			}
			_ => Err(unsupported_language_error()),
		}
	}
}

/// The `PlatformToolchain` struct owns the platform shader compiler and what it keeps between compiles: its identity,
/// and the Metal headers and in-flight compiles or the shaderc compiler.
///
/// Every compile that shares one toolchain reuses that work, so an owner that compiles many shaders, such as the asset
/// manager, keeps one for its lifetime and lends it out. Tests that compile shaders create their own. Next, call
/// [`LoweredPlatformShader::compile`] or [`Generator::generate`] with it.
pub struct PlatformToolchain {
	/// The toolchain description, kept once a query succeeds.
	identity: utils::sync::Mutex<Option<String>>,
	#[cfg(target_vendor = "apple")]
	metal: crate::shader::msl_shader_compiler::MetalCompiler,
	#[cfg(target_os = "linux")]
	spirv: crate::shader::besl::backends::spirv::SpirvCompiler,
	#[cfg(target_os = "windows")]
	dxc: crate::shader::hlsl_shader_compiler::DxcCompiler,
}

impl Default for PlatformToolchain {
	fn default() -> Self {
		Self::new()
	}
}

impl PlatformToolchain {
	/// Compiles the GLSL `source` of the shader `name` to SPIR-V with this toolchain's shaderc compiler.
	#[cfg(target_os = "linux")]
	fn compile_glsl(&self, source: &str, name: &str) -> Result<Box<[u8]>, String> {
		self.spirv.compile(source, name)
	}

	/// Compiles the MSL `source` of the shader `name` to a Metal library with this toolchain's Metal compiler.
	#[cfg(target_vendor = "apple")]
	async fn compile_msl(&self, source: &str, name: &str) -> Result<Box<[u8]>, String> {
		self.metal.compile(source, name).await
	}

	/// Compiles the HLSL `source` of the shader `name` to DXIL on an offloaded worker via this toolchain's DXC compiler.
	#[cfg(target_os = "windows")]
	pub(crate) async fn compile_hlsl(
		&self,
		source: String,
		name: String,
		entry_point: &'static str,
		stage: crate::types::ShaderTypes,
	) -> Result<Box<[u8]>, String> {
		self.dxc.compile(source, name, entry_point, stage).await
	}

	/// Creates a toolchain for the current platform. It queries the compiler only when first asked to.
	pub fn new() -> Self {
		Self {
			identity: utils::sync::Mutex::new(None),
			#[cfg(target_vendor = "apple")]
			metal: crate::shader::msl_shader_compiler::MetalCompiler::new(),
			#[cfg(target_os = "linux")]
			spirv: crate::shader::besl::backends::spirv::SpirvCompiler::new(),
			#[cfg(target_os = "windows")]
			dxc: crate::shader::hlsl_shader_compiler::DxcCompiler::new(),
		}
	}

	/// Describes the platform compiler toolchain, including its version and the flags every compile passes.
	///
	/// Two compiles of the same [`LoweredPlatformShader::source`] under the same identity produce equivalent binaries,
	/// so asset bakers hash both to decide whether a stored binary can be reused. The toolchain query runs once per
	/// toolchain; a failed query runs again on the next call.
	pub async fn identity(&self) -> Result<String, String> {
		if let Some(identity) = self.identity.lock().as_ref() {
			return Ok(identity.clone());
		}

		let identity = match PlatformShaderLanguage::current_platform() {
			#[cfg(target_os = "linux")]
			PlatformShaderLanguage::Glsl => self.spirv.identity()?,
			#[cfg(target_vendor = "apple")]
			PlatformShaderLanguage::Msl => self.metal.identity().await?,
			#[cfg(target_os = "windows")]
			PlatformShaderLanguage::Hlsl => self.dxc.identity()?,
			_ => return Err(unsupported_language_error()),
		};

		*self.identity.lock() = Some(identity.clone());
		Ok(identity)
	}
}

/// The `LoweredPlatformShader` struct holds one shader between cheap lowering and expensive platform compilation.
///
/// Asset bakers use its source as part of the key that decides whether a stored binary is still valid. Create it with
/// [`Generator::lower`], then call [`Self::compile`].
#[derive(Clone)]
pub struct LoweredPlatformShader {
	/// The diagnostic name the platform compiler receives.
	pub name: String,
	/// The GLSL, MSL, or HLSL text the platform compiler consumes.
	pub source: String,
	/// The bytes of each threadgroup argument of a Metal tile function, by index; empty for every other shader.
	pub threadgroup_memory: Vec<u32>,
	extent: Option<utils::Extent>,
}

impl LoweredPlatformShader {
	/// Returns the lowered compute/task/mesh workgroup extent, if any.
	pub(crate) fn extent(&self) -> Option<utils::Extent> {
		self.extent
	}

	/// Runs the platform compiler of `toolchain` on the lowered source.
	///
	/// On Windows the payload stays HLSL text; the asset baker compiles it to DXIL when it finalizes the artifact.
	pub async fn compile(self, toolchain: &PlatformToolchain) -> Result<CompiledShader, String> {
		let binary = match PlatformShaderLanguage::current_platform() {
			// shaderc compiles on the calling thread with the toolchain's compiler, which a blocking worker can't borrow.
			#[cfg(target_os = "linux")]
			PlatformShaderLanguage::Glsl => toolchain.compile_glsl(&self.source, &self.name)?,
			#[cfg(target_vendor = "apple")]
			PlatformShaderLanguage::Msl => toolchain.compile_msl(&self.source, &self.name).await?,
			#[cfg(target_os = "windows")]
			PlatformShaderLanguage::Hlsl => {
				let _ = toolchain;
				self.source.into_bytes().into_boxed_slice()
			}
			_ => return Err(unsupported_language_error()),
		};

		Ok(CompiledShader {
			binary,
			extent: self.extent,
		})
	}
}

fn unsupported_language_error() -> String {
	"Unsupported platform shader language. The most likely cause is that this compiler backend is gated off for the current target platform."
		.to_string()
}

#[cfg(any(target_os = "linux", target_os = "windows"))]
fn missing_main_error() -> String {
	"Main function not found. The program description likely does not define a `main` function.".to_string()
}

#[cfg(test)]
mod tests {
	use super::{Generator, PlatformToolchain};
	use crate::shader::generator::ShaderGenerationSettings;

	/// Verifies bit scans, scalar logarithms, value arrays, array parameters, vector components selected at runtime, and
	/// unsigned `min`, `max`, and `clamp` with literal arguments compile with the real platform shader compiler.
	#[compio::test]
	async fn scalar_and_array_intrinsics_compile_for_the_platform() {
		let builtins = besl::Builtins::new();
		let mut program = besl::compile_to_besl(
			r#"
			Result: struct {
				values: u32[4],
				logarithm: f32,
			}
			result: descriptor<{ type: Result, binding: 0, access: read_write }>;

			sum: fn (values: u32[8], count: u32) -> u32 {
				let copy: u32[8] = values;
				let total: u32 = 0;
				for (let i: u32 = 0; i < min(count, 8); i = i + 1) {
					total = total + copy[i];
				}
				return total;
			}

			main: fn () -> void {
				let empty: u32 = 0;
				let top: u32 = 1;
				top = top << 31;
				result.values[0] = find_lsb(empty);
				result.values[1] = find_lsb(top);
				result.values[2] = find_lsb(40);
				result.values[3] = find_lsb(1);
				result.logarithm = log2(8.0);
				let values: u32[8] = u32[8](1, 2, 3, 4, 5, 6, 7, 8);
				values[result.values[0] % 8] = max(result.values[1], 3);
				let words: vec4u = vec4u(0, 0, 0, 0);
				words[result.values[2] & 3] = clamp(sum(values, result.values[3]), 1, 100);
				result.values[0] = words.x;
			}
			"#,
			besl::Program::new(&builtins),
		)
		.expect("Expected the fixture to link");
		let settings = ShaderGenerationSettings::compute(utils::Extent::line(1)).name("scalar_and_array".to_string());

		Generator::new()
			.generate(&PlatformToolchain::new(), &settings, &mut program)
			.await
			.expect("Expected the intrinsics to compile for the platform shader language");
	}

	/// Verifies lowering reports the stage rule a shader breaks, instead of the backend's generic failure.
	#[test]
	fn lowering_reports_the_stage_rule_a_shader_breaks() {
		let builtins = besl::Builtins::new();
		let mut program = besl::compile_to_besl(
			r#"
			scene: descriptor<{ type: AccelerationStructure, binding: 0, access: read }>;
			out_color: output<vec4f, 0>;

			main: fn () -> void {
				let hit: Hit = intersect(scene, 255, vec3f(0.0, 0.0, 0.0), vec3f(0.0, 0.0, 1.0), 0.0, 1.0);
				out_color = vec4f(hit.distance, 0.0, 0.0, 1.0);
			}
			"#,
			besl::Program::new(&builtins),
		)
		.expect("Expected the fragment fixture to link");
		let settings = ShaderGenerationSettings::fragment().name("traced_fragment".to_string());

		let Err(error) = Generator::new().lower(&settings, &mut program) else {
			panic!("Expected a fragment shader that calls `intersect` to fail lowering");
		};
		assert!(
			error.contains("Fragment shader `traced_fragment` calls `intersect`"),
			"{error}"
		);
	}
}

pub use Generator as PlatformShaderCompiler;
