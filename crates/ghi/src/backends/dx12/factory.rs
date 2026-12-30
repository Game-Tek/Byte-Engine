//! The `factory` module holds the DX12 shader/pipeline compiler and cross-context transfer types.
//!
//! A [`Factory`] compiles shaders and pipelines away from the render thread without allocating command lists or
//! descriptor heaps. [`DetachedImage`] and [`SharedBuffer`] move finished resources between contexts of one device.

use std::sync::atomic::{AtomicU64, Ordering};

use ::utils::hash::HashMap;
use smallvec::SmallVec;
use windows::Win32::Graphics::Direct3D::Dxc::*;
use windows::Win32::Graphics::Direct3D12::{
	self as d3d12, D3D12_MESSAGE, D3D12_MESSAGE_SEVERITY_CORRUPTION, D3D12_MESSAGE_SEVERITY_ERROR, ID3D12Device10,
	ID3D12DeviceConfiguration, ID3D12InfoQueue, ID3D12PipelineState, ID3D12Resource, ID3D12RootSignature,
};
use windows::core::{Interface as _, PCWSTR};

use super::context::{Buffer, BufferHeapKind, BufferMemory, DescriptorReferenceKey, Image, TextureBarrierState};
use crate::{
	BaseBufferHandle, BufferHandle, ImageHandle, ShaderHandle, ShaderTypes, Uses, device::Features,
	resources::pipelines::{self, PushConstantRange},
	resources::shader::Sources,
};

#[path = "factory/pipelines.rs"]
mod factory_pipelines;

/// One descriptor set layout read by a pipeline's stages.
pub(crate) struct PipelineSet {
	pub(crate) layout: crate::resources::shader::DescriptorSetLayout,
	/// The layout's resources any stage uses, as a mask over [`crate::resources::shader::DescriptorSetLayout::resources`].
	pub(crate) used: u64,
}

/// The `StageSets` struct is the root-constant parameter that gives one shader stage the bases of its sets.
pub(crate) struct StageSets {
	pub(crate) root_parameter: u32,
	/// Maps each shader set position to its [`NativePipelineLayout::sets`] index, or `None` if unused.
	pub(crate) sets: SmallVec<[Option<u8>; 8]>,
}

/// The `RootSignatureKey` struct is the shape of a root signature, which is all that tells two apart.
#[derive(Clone, PartialEq, Eq, Hash)]
pub(crate) struct RootSignatureKey {
	pub(crate) push_constant_dwords: u32,
	/// The visibility and root-constant count of each stage's set bases, in root parameter order.
	pub(crate) stages: SmallVec<[(i32, u32); 3]>,
}

/// Pipeline root signature, set layouts, and per-stage root-constant base bindings.
pub(crate) struct NativePipelineLayout {
	pub(crate) root_signature: ID3D12RootSignature,
	pub(crate) sets: SmallVec<[PipelineSet; 4]>,
	pub(crate) stages: SmallVec<[StageSets; 3]>,
	pub(crate) push_constant_root: Option<u32>,
	pub(crate) push_constant_ranges: Box<[PushConstantRange]>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum PipelineKind {
	Raster,
	Compute,
	/// A DXR pipeline, which binds through the compute root signature.
	RayTracing,
}

/// Native pipeline object bound on a command list.
pub(crate) enum NativePipeline {
	/// The pipeline state of a raster, mesh, or compute pipeline.
	State(ID3D12PipelineState),
	/// The state object and shader identifiers of a ray tracing pipeline.
	RayTracing(Box<super::ray_tracing::RayTracingState>),
}

/// Context-independent compiled pipeline ready to be interned by any context of the same device.
pub(crate) struct CompiledPipeline {
	pub(crate) layout: NativePipelineLayout,
	pub(crate) kind: PipelineKind,
	pub(crate) native: NativePipeline,
	pub(crate) has_mesh_shader: bool,
	/// Whether screen draws use the pipeline.
	pub(crate) screen: bool,
	pub(crate) topology: pipelines::raster::PrimitiveTopology,
	pub(crate) vertex_strides: SmallVec<[u32; 4]>,
}

struct Shader {
	/// The name the shader was created with, for errors that concern it.
	name: Option<Box<str>>,
	stage: ShaderTypes,
	dxil: Option<Box<[u8]>>,
	/// The DXIL of each specialization of the shader, by its specialization map; see [`Sources::DXIL`].
	variants: Box<[(Box<[pipelines::SpecializationMapEntry]>, Box<[u8]>)]>,
	/// The sets the shader declares, at the positions its source reads them.
	descriptor_sets: Box<[crate::resources::shader::ShaderDescriptorSet]>,
}

/// Validated DXC compiler and cache identity; cloned factories instantiate their own COM compiler lazily on first HLSL compile.
pub(crate) struct DxcCompiler {
	native: Option<IDxcCompiler3>,
	identity: Box<str>,
}

impl DxcCompiler {
	/// Loads DXC and validates the version that every runtime HLSL compilation will use.
	pub(crate) fn load() -> Result<Self, String> {
		// SAFETY: DXC owns the registered compiler class and returns a typed COM interface on success.
		let native = unsafe { DxcCreateInstance::<IDxcCompiler3>(&CLSID_DxcCompiler) }.map_err(|error| {
			format!(
				"Failed to create the DirectX Shader Compiler. The most likely cause is that dxcompiler.dll is missing or incompatible. Error: {error:?}"
			)
		})?;
		let identity = Factory::dxc_identity(&native)?.into();
		Ok(Self {
			native: Some(native),
			identity,
		})
	}

	/// Returns this factory's COM compiler instance, creating it on first HLSL compilation.
	pub(crate) fn ensure_native(&mut self) -> (&IDxcCompiler3, &str) {
		let native = self.native.get_or_insert_with(|| {
			// SAFETY: DXC owns the registered compiler class and was already validated when the device initialized.
			unsafe { DxcCreateInstance::<IDxcCompiler3>(&CLSID_DxcCompiler) }
				.expect("Failed to create the DirectX Shader Compiler. The most likely cause is that dxcompiler.dll was unloaded.")
		});
		(native, &self.identity)
	}
}

impl Clone for DxcCompiler {
	fn clone(&self) -> Self {
		// Defer COM compiler creation until this factory actually compiles HLSL.
		Self {
			native: None,
			identity: self.identity.clone(),
		}
	}
}

// SAFETY: DXC compilers are free-threaded COM objects and each value owns its own instance (see `Clone`).
unsafe impl Send for DxcCompiler {}

/// The `Factory` struct lets compiler threads build shaders and pipelines without owning render context state.
///
/// Get one from [`Context::create_factory`](super::Context::create_factory), then hand its pipelines to
/// [`Frame::intern_raster_pipeline`](super::Frame::intern_raster_pipeline) or the other `intern_` methods.
pub struct Factory {
	pub(crate) device: ID3D12Device10,
	pub(crate) device_configuration: ID3D12DeviceConfiguration,
	pub(crate) dxc_compiler: DxcCompiler,
	pub(crate) settings: Features,
	pub(crate) info_queue: Option<ID3D12InfoQueue>,
	pub(crate) debug_log_function: fn(&str),
	pub(crate) debug_log_count: AtomicU64,
	pub(crate) ray_tracing_supported: bool,
	shaders: Vec<Shader>,
	root_signatures: HashMap<RootSignatureKey, ID3D12RootSignature>,
	/// The vertex shader of every screen pipeline, created with the first one.
	screen_vertex: Option<ShaderHandle>,
}

/// The `RasterPipeline` struct is a raster pipeline a factory compiled, on its way to the context that binds it.
pub struct RasterPipeline(pub(crate) CompiledPipeline);

/// The `ComputePipeline` struct is a compute pipeline a factory compiled, on its way to the context that binds it.
pub struct ComputePipeline(pub(crate) CompiledPipeline);

/// The `RayTracingPipeline` struct is a ray tracing pipeline a factory linked, on its way to the context that traces
/// with it.
pub struct RayTracingPipeline(pub(crate) CompiledPipeline);

/// The `DetachedImage` struct is an image no context owns, on its way from one context to another.
///
/// A loader context fills an image, then [`Context::export_image`](super::Context::export_image) moves it out and
/// [`Context::intern_image`](super::Context::intern_image) or [`Frame::intern_image`](super::Frame::intern_image)
/// gives it a handle in the context that renders with it. Its native resource is reference counted, so dropping it
/// without interning it frees the image.
pub struct DetachedImage {
	pub(crate) image: Image,
	/// The barrier state the exporting context's last submission left the resource in, or `None` when it never
	/// recorded one.
	pub(crate) state: Option<TextureBarrierState>,
}

/// The `SharedBuffer` struct lets a second context of the same device record copies into a buffer it does not own.
///
/// Get one from [`Context::share_buffer`](super::Context::share_buffer) on the owning context, then pass it to
/// [`Context::import_buffer`](super::Context::import_buffer) on the context that records the copies. The owning
/// context must outlive every context that imported the buffer.
pub struct SharedBuffer<T: ?Sized> {
	pub(crate) resource: ID3D12Resource,
	pub(crate) size: usize,
	pub(crate) uses: Uses,
	pub(crate) heap_kind: BufferHeapKind,
	pub(crate) contents: std::marker::PhantomData<T>,
}

// SAFETY: The shared buffer holds a reference-counted D3D12 resource, which is free-threaded, and plain metadata. `T`
// only types the handle the importing context gets back; no `T` value is stored.
unsafe impl<T: ?Sized> Send for SharedBuffer<T> {}

impl Factory {
	const MINIMUM_DXC_MAJOR_VERSION: u32 = 1;
	const MINIMUM_DXC_MINOR_VERSION: u32 = 9;
	const MINIMUM_DXC_1_9_COMMIT_COUNT: u32 = 5402;

	pub(crate) fn new(
		device: ID3D12Device10,
		device_configuration: ID3D12DeviceConfiguration,
		dxc_compiler: DxcCompiler,
		settings: Features,
		info_queue: Option<ID3D12InfoQueue>,
		debug_log_function: fn(&str),
		ray_tracing_supported: bool,
	) -> Self {
		Self {
			device,
			device_configuration,
			dxc_compiler,
			settings,
			info_queue,
			debug_log_function,
			debug_log_count: AtomicU64::new(0),
			ray_tracing_supported,
			shaders: Vec::new(),
			root_signatures: HashMap::default(),
			screen_vertex: None,
		}
	}

	/// Clones only the device-scoped COM handles and settings for a fresh compiler thread or context.
	pub(crate) fn clone_empty(&self) -> Self {
		Self::new(
			self.device.clone(),
			self.device_configuration.clone(),
			self.dxc_compiler.clone(),
			self.settings,
			self.info_queue.clone(),
			self.debug_log_function,
			self.ray_tracing_supported,
		)
	}

	/// Panics unless the device was created with ray tracing enabled on a DXR tier 1.1 GPU.
	pub(crate) fn require_ray_tracing(&self, operation: &str) {
		assert!(
			self.ray_tracing_supported,
			"DX12 could not {operation}. The most likely cause is that the device was created without the ray tracing feature, or that its GPU doesn't support DXR tier 1.1. Check Context::supports_ray_tracing, and use a technique without rays when it is false."
		);
	}

	/// Returns the name a resource built with `name` keeps for its native copies, which is none unless debug labels are
	/// on.
	pub(crate) fn debug_name(&self, name: Option<&str>) -> Option<Box<str>> {
		name.filter(|_| self.settings.debug_labels).map(Box::from)
	}

	/// Gives `object` the debug name `name`, which the debug layer and GPU captures show, when debug labels are on.
	pub(crate) fn name_object<'a>(&self, object: impl Into<&'a d3d12::ID3D12Object>, name: Option<&str>) {
		if let Some(name) = name.filter(|_| self.settings.debug_labels) {
			// SAFETY: The name is a live wide string for the call, which copies it. A name is only a debugging aid, so
			// failing to set one is ignored.
			let _ = unsafe { object.into().SetName(&windows::core::HSTRING::from(name)) };
		}
	}

	pub(crate) fn has_errors(&self) -> bool {
		self.drain_debug_messages();
		self.debug_log_count.load(Ordering::Relaxed) > 0
	}

	pub(crate) fn log_debug_message(&self, message: impl AsRef<str>) {
		(self.debug_log_function)(message.as_ref());
	}

	pub(crate) fn log_dx12_error(&self, message: impl AsRef<str>) {
		self.log_debug_message(message);
		self.debug_log_count.fetch_add(10, Ordering::Relaxed);
		self.drain_debug_messages();
	}

	pub(crate) fn drain_debug_messages(&self) {
		let Some(info_queue) = &self.info_queue else {
			return;
		};

		let count = unsafe { info_queue.GetNumStoredMessages() };
		for index in 0..count {
			let mut message_byte_len = 0;
			if unsafe { info_queue.GetMessage(index, None, &mut message_byte_len) }.is_err() || message_byte_len == 0 {
				continue;
			}

			// D3D12_MESSAGE storage keeps the header aligned; the description follows it in the same allocation.
			let message_header_size = std::mem::size_of::<D3D12_MESSAGE>();
			let message_units = message_byte_len.div_ceil(message_header_size);
			let mut message_storage = vec![std::mem::MaybeUninit::<D3D12_MESSAGE>::uninit(); message_units];
			let message = message_storage.as_mut_ptr().cast::<D3D12_MESSAGE>();
			if unsafe { info_queue.GetMessage(index, Some(message), &mut message_byte_len) }.is_err() {
				continue;
			}

			// SAFETY: GetMessage initialized the header and its description bytes inside the allocation above.
			let message = unsafe { &*message };
			let description = if message.pDescription.is_null() {
				""
			} else {
				let bytes = unsafe { std::slice::from_raw_parts(message.pDescription, message.DescriptionByteLength) };
				let bytes = bytes.strip_suffix(&[0]).unwrap_or(bytes);
				std::str::from_utf8(bytes).unwrap_or("<non-utf8 D3D12 debug message>")
			};
			self.log_debug_message(format!(
				"DX12 {:?} {:?} #{}: {}",
				message.Severity, message.Category, message.ID.0, description
			));
			if matches!(
				message.Severity,
				D3D12_MESSAGE_SEVERITY_CORRUPTION | D3D12_MESSAGE_SEVERITY_ERROR
			) {
				self.debug_log_count.fetch_add(10, Ordering::Relaxed);
			}
		}

		unsafe { info_queue.ClearStoredMessages() };
	}

	pub(crate) fn create_shader(
		&mut self,
		name: Option<&str>,
		shader_source_type: Sources,
		stage: ShaderTypes,
		descriptor_sets: impl IntoIterator<Item = crate::resources::shader::ShaderDescriptorSet>,
	) -> Result<ShaderHandle, ()> {
		// DX12 consumes only DXIL; a SPIR-V shader keeps its descriptor metadata and has no native bytecode.
		let (dxil, variants) = match shader_source_type {
			Sources::SPIRV(_) | Sources::KeyedSPIRV { .. } => (None, Box::default()),
			Sources::DXIL { code, variants } => (
				Some(Box::from(code)),
				variants
					.iter()
					.map(|(specialization_map, code)| (Box::from(*specialization_map), Box::from(*code)))
					.collect(),
			),
			Sources::HLSL { source, entry_point } => (
				Some(self.compile_hlsl(name, source, entry_point, stage)?.into_boxed_slice()),
				Box::default(),
			),
			Sources::MTL { .. } | Sources::MTLB { .. } => return Err(()),
		};

		self.shaders.push(Shader {
			name: name.map(Box::from),
			stage,
			dxil,
			variants,
			descriptor_sets: descriptor_sets.into_iter().collect(),
		});

		Ok(ShaderHandle::from_index((self.shaders.len() - 1) as u64))
	}

	/// Selects the Shader Model 6.9 DXC profile for a DX12 shader stage.
	fn dxc_target(stage: ShaderTypes) -> &'static str {
		match stage {
			ShaderTypes::Vertex => "vs_6_9",
			ShaderTypes::Fragment | ShaderTypes::Screen => "ps_6_9",
			ShaderTypes::Compute => "cs_6_9",
			ShaderTypes::Task => "as_6_9",
			ShaderTypes::Mesh => "ms_6_9",
			ShaderTypes::RayGen | ShaderTypes::ClosestHit => "lib_6_9",
			ShaderTypes::Tile => crate::resources::pipelines::tile::unsupported("DX12"),
		}
	}

	/// Compiles HLSL to DXIL for one shader stage, reusing the on-disk DXIL cache unless debug artifacts are enabled.
	pub(crate) fn compile_hlsl(
		&mut self,
		name: Option<&str>,
		source: &str,
		entry_point: &str,
		stage: ShaderTypes,
	) -> Result<Vec<u8>, ()> {
		let target = Self::dxc_target(stage);
		let debug_artifacts_enabled = self.settings.validation;
		let dxil_cache_path = (!debug_artifacts_enabled)
			.then(|| Self::hlsl_dxil_cache_path(&self.dxc_compiler.identity, source, entry_point, target))
			.flatten();
		if let Some(cache_path) = &dxil_cache_path {
			if let Ok(bytecode) = std::fs::read(cache_path) {
				return Ok(bytecode);
			}
		}
		let source_buffer = DxcBuffer {
			Ptr: source.as_ptr().cast(),
			Size: source.len(),
			Encoding: DXC_CP_UTF8.0,
		};
		let mut argument_storage = Vec::with_capacity(13);
		if debug_artifacts_enabled {
			let debug_source_path = Self::shader_debug_hlsl_path(name, entry_point, target)
				.map(|path| path.to_string_lossy().into_owned())
				.unwrap_or_else(|| Self::shader_debug_file_name(name, entry_point, target));
			argument_storage.push(wide_null(&debug_source_path));
		}
		argument_storage.push(wide_null("-E"));
		argument_storage.push(wide_null(entry_point));
		argument_storage.push(wide_null("-T"));
		argument_storage.push(wide_null(target));
		// Every declared slot is materialized before binding, so DXC can optimize under the fully-bound resource contract.
		argument_storage.push(wide_null("-all_resources_bound"));
		// Pin modern language semantics and exact-width 16-bit types for every generated HLSL program.
		argument_storage.push(wide_null("-HV"));
		argument_storage.push(wide_null("2021"));
		argument_storage.push(wide_null("-enable-16bit-types"));
		if debug_artifacts_enabled {
			argument_storage.push(wide_null("-Zi"));
			argument_storage.push(wide_null("-Qembed_debug"));
		}
		let arguments = argument_storage
			.iter()
			.map(|argument| PCWSTR(argument.as_ptr()))
			.collect::<Vec<_>>();
		let (compiler, _) = self.dxc_compiler.ensure_native();
		let result = unsafe {
			compiler.Compile::<Option<&IDxcIncludeHandler>, IDxcResult>(&source_buffer, Some(arguments.as_slice()), None)
		}
		.map_err(|error| {
			self.log_hlsl_compile_error(source, entry_point, target, &format!("DXC compile call failed: {error:?}"));
		})?;
		let status = unsafe { result.GetStatus() }.map_err(|error| {
			self.log_hlsl_compile_error(source, entry_point, target, &format!("Failed to read DXC status: {error:?}"));
		})?;
		if status.is_err() {
			self.log_hlsl_compile_error(source, entry_point, target, &Self::dxc_error_output(&result));
			return Err(());
		}
		let mut object = None;
		unsafe { result.GetOutput::<IDxcBlob>(DXC_OUT_OBJECT, std::ptr::null_mut(), &mut object) }.map_err(|error| {
			self.log_hlsl_compile_error(
				source,
				entry_point,
				target,
				&format!("Failed to read DXC object output: {error:?}"),
			);
		})?;
		let Some(object) = object else {
			self.log_hlsl_compile_error(source, entry_point, target, "DXC returned no object bytecode.");
			return Err(());
		};
		if debug_artifacts_enabled {
			self.write_shader_debug_files(name, entry_point, target, source, &result);
		}
		let bytecode = match Self::dxc_blob_bytes(&object) {
			Ok([]) => {
				self.log_hlsl_compile_error(source, entry_point, target, "DXC returned empty object bytecode.");
				return Err(());
			}
			Ok(bytes) => bytes.to_vec(),
			Err(reason) => {
				self.log_hlsl_compile_error(source, entry_point, target, reason);
				return Err(());
			}
		};
		if let Some(cache_path) = &dxil_cache_path {
			Self::write_hlsl_dxil_cache(cache_path, bytecode.as_slice());
		}
		Ok(bytecode)
	}

	pub(crate) fn hlsl_dxil_cache_path(
		dxc_identity: &str,
		source: &str,
		entry_point: &str,
		target: &str,
	) -> Option<std::path::PathBuf> {
		use std::hash::{Hash as _, Hasher as _};
		let mut hasher = ::utils::hash::FxHasher::default();
		("byte-engine-dx12-dxil-cache-v7", dxc_identity, source, entry_point, target).hash(&mut hasher);
		let hash = hasher.finish();

		let mut path = std::env::current_exe().ok()?;
		path.pop();
		path.push("shader-dxil-cache");
		path.push(format!("{hash:016x}.dxil"));
		Some(path)
	}

	/// Reads and validates the version and commit from the DXC object that will compile the shader.
	pub(crate) fn dxc_identity(compiler: &IDxcCompiler3) -> Result<String, String> {
		let version_info = compiler.cast::<IDxcVersionInfo2>().map_err(|error| {
			format!(
				"Failed to query the loaded DirectX Shader Compiler identity. The most likely cause is that dxcompiler.dll predates DXC version metadata support. Error: {error:?}"
			)
		})?;
		let mut major = 0;
		let mut minor = 0;
		// SAFETY: major and minor are valid output slots and version_info remains alive for this COM call.
		unsafe { version_info.GetVersion(&mut major, &mut minor) }.map_err(|error| {
			format!(
				"Failed to read the loaded DirectX Shader Compiler version. The most likely cause is an invalid or incompatible dxcompiler.dll. Error: {error:?}"
			)
		})?;
		let flags = unsafe { version_info.GetFlags() }.map_err(|error| {
			format!(
				"Failed to read the loaded DirectX Shader Compiler build flags. The most likely cause is an invalid or incompatible dxcompiler.dll. Error: {error:?}"
			)
		})?;
		let mut commit_count = 0;
		let mut commit_hash = std::ptr::null_mut();
		// SAFETY: both values are valid output slots. The caller owns the returned string and frees it with CoTaskMemFree.
		unsafe { version_info.GetCommitInfo(&mut commit_count, &mut commit_hash) }.map_err(|error| {
			format!(
				"Failed to read the loaded DirectX Shader Compiler commit. The most likely cause is an invalid or incompatible dxcompiler.dll. Error: {error:?}"
			)
		})?;
		if commit_hash.is_null() {
			return Err(
				"DXC returned no compiler commit identity. The most likely cause is an incomplete or unofficial dxcompiler.dll build."
					.to_string(),
			);
		}
		// SAFETY: GetCommitInfo returned a non-null NUL-terminated string allocated with the COM task allocator.
		let commit_hash = unsafe {
			let owned = std::ffi::CStr::from_ptr(commit_hash).to_string_lossy().into_owned();
			windows::Win32::System::Com::CoTaskMemFree(Some(commit_hash as _));
			owned
		};
		if !Self::dxc_version_supports_shader_model_6_9(major, minor, commit_count) {
			return Err(format!(
				"DirectX Shader Compiler {major}.{minor} commit {commit_count} ({commit_hash}) is too old. The most likely cause is that Windows loaded dxcompiler.dll from an older SDK instead of Microsoft.Direct3D.DXC 1.9.2607.13. See https://github.com/microsoft/DirectXShaderCompiler/releases/tag/v1.9.2607."
			));
		}

		Ok(format!("dxc-{major}.{minor}-{commit_count}-{commit_hash}-flags-{flags:08x}"))
	}

	/// Checks the reported DXC version against the first retail compiler with Shader Model 6.9 support.
	fn dxc_version_supports_shader_model_6_9(major: u32, minor: u32, commit_count: u32) -> bool {
		(major, minor) > (Self::MINIMUM_DXC_MAJOR_VERSION, Self::MINIMUM_DXC_MINOR_VERSION)
			|| ((major, minor) == (Self::MINIMUM_DXC_MAJOR_VERSION, Self::MINIMUM_DXC_MINOR_VERSION)
				&& commit_count >= Self::MINIMUM_DXC_1_9_COMMIT_COUNT)
	}

	fn write_hlsl_dxil_cache(path: &std::path::Path, bytecode: &[u8]) {
		let Some(directory) = path.parent() else {
			return;
		};
		if std::fs::create_dir_all(directory).is_err() {
			return;
		}
		let _ = std::fs::write(path, bytecode);
	}

	fn write_shader_debug_files(
		&self,
		name: Option<&str>,
		entry_point: &str,
		target: &str,
		source: &str,
		result: &IDxcResult,
	) {
		let Some(hlsl_path) = Self::shader_debug_hlsl_path(name, entry_point, target) else {
			return;
		};
		let Some(directory) = hlsl_path.parent() else {
			return;
		};
		if let Err(error) = std::fs::create_dir_all(directory) {
			self.log_dx12_error(format!(
				"Failed to create DX12 shader debug directory '{}': {error}",
				directory.display()
			));
			return;
		}
		if let Err(error) = std::fs::write(&hlsl_path, source) {
			self.log_dx12_error(format!(
				"Failed to write DX12 shader debug source '{}': {error}",
				hlsl_path.display()
			));
		}

		let mut pdb = None;
		let mut pdb_name = None;
		if unsafe { result.GetOutput::<IDxcBlob>(DXC_OUT_PDB, &mut pdb_name, &mut pdb) }.is_err() {
			return;
		}
		let Some(pdb) = pdb else {
			return;
		};
		let pdb_path = hlsl_path.with_extension("pdb");
		let bytes = match Self::dxc_blob_bytes(&pdb) {
			Ok(bytes) => bytes,
			Err(reason) => {
				self.log_dx12_error(reason);
				return;
			}
		};
		if let Err(error) = std::fs::write(&pdb_path, bytes) {
			self.log_dx12_error(format!("Failed to write DX12 shader PDB '{}': {error}", pdb_path.display()));
		}
	}

	fn shader_debug_hlsl_path(name: Option<&str>, entry_point: &str, target: &str) -> Option<std::path::PathBuf> {
		let mut directory = std::env::current_exe().ok()?;
		directory.pop();
		directory.push("shader-pdbs");
		directory.push(Self::shader_debug_file_name(name, entry_point, target));
		Some(directory)
	}

	fn shader_debug_file_name(name: Option<&str>, entry_point: &str, target: &str) -> String {
		format!(
			"{}.{}.{}.hlsl",
			Self::sanitize_shader_debug_name(name.unwrap_or("shader")),
			Self::sanitize_shader_debug_name(entry_point),
			Self::sanitize_shader_debug_name(target)
		)
	}

	fn sanitize_shader_debug_name(name: &str) -> String {
		let sanitized = name
			.chars()
			.map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
			.collect::<String>();
		if sanitized.is_empty() {
			"shader".to_string()
		} else {
			sanitized
		}
	}

	fn dxc_error_output(result: &IDxcResult) -> String {
		let mut errors = None;
		if unsafe { result.GetOutput::<IDxcBlob>(DXC_OUT_ERRORS, std::ptr::null_mut(), &mut errors) }.is_err() {
			return "DXC compilation failed and error output could not be read.".to_string();
		}
		let Some(errors) = errors else {
			return "DXC compilation failed with no error output.".to_string();
		};
		let Ok(bytes) = Self::dxc_blob_bytes(&errors) else {
			return "DXC compilation failed and returned invalid error output.".to_string();
		};
		let message = String::from_utf8_lossy(bytes).trim().to_string();
		if message.is_empty() {
			"DXC compilation failed with empty error output.".to_string()
		} else {
			message
		}
	}

	fn dxc_blob_bytes(blob: &IDxcBlob) -> Result<&[u8], &'static str> {
		let byte_len = unsafe { blob.GetBufferSize() };
		if byte_len == 0 {
			return Ok(&[]);
		}
		let bytes = unsafe { blob.GetBufferPointer() }.cast::<u8>();
		if bytes.is_null() {
			return Err(
				"DXC returned a null pointer for nonempty blob data. The most likely cause is an invalid compiler response.",
			);
		}
		Ok(unsafe { std::slice::from_raw_parts(bytes, byte_len) })
	}

	fn log_hlsl_compile_error(&self, source: &str, entry_point: &str, target: &str, reason: &str) {
		self.log_dx12_error(format!(
			"Failed to compile DX12 HLSL shader. Entry point: {entry_point}. Target: {target}. Reason: {reason}\n--- HLSL source ---\n{source}\n--- End HLSL source ---"
		));
	}
}

fn wide_null(value: &str) -> Vec<u16> {
	value.encode_utf16().chain(std::iter::once(0)).collect()
}

impl crate::device::Device for Factory {
	type Context = super::Context;
	type Allocator = std::alloc::Global;
	type RasterPipeline = RasterPipeline;
	type ComputePipeline = ComputePipeline;
	type RayTracingPipeline = RayTracingPipeline;

	fn allocator(&self) -> &Self::Allocator {
		&std::alloc::Global
	}

	fn has_errors(&self) -> bool {
		Factory::has_errors(self)
	}

	fn create_context(&self) -> Result<Self::Context, &'static str> {
		Err(
			"Detached DX12 factory cannot create a rendering context. The most likely cause is that asynchronous resource construction attempted to become the primary graphics device.",
		)
	}

	fn create_shader(
		&mut self,
		name: Option<&str>,
		shader_source_type: Sources,
		stage: ShaderTypes,
		descriptor_sets: impl IntoIterator<Item = crate::resources::shader::ShaderDescriptorSet>,
	) -> Result<ShaderHandle, ()> {
		Factory::create_shader(self, name, shader_source_type, stage, descriptor_sets)
	}

	fn create_raster_pipeline(&mut self, builder: pipelines::raster::Builder) -> Self::RasterPipeline {
		RasterPipeline(self.compile_raster_pipeline(builder))
	}

	fn create_screen_pipeline(&mut self, builder: pipelines::screen::Builder) -> Self::RasterPipeline {
		RasterPipeline(self.compile_screen_pipeline(builder))
	}

	fn create_compute_pipeline(&mut self, builder: pipelines::compute::Builder) -> Self::ComputePipeline {
		ComputePipeline(self.compile_compute_pipeline(builder))
	}

	fn create_ray_tracing_pipeline(&mut self, builder: pipelines::ray_tracing::Builder) -> Self::RayTracingPipeline {
		RayTracingPipeline(self.compile_ray_tracing_pipeline(builder))
	}
}

/// Cross-context resource exchange and factory creation on [`Context`](super::Context).
impl super::Context {
	/// Creates a [`Factory`] that compiles shaders and pipelines for this context on another thread.
	pub fn create_factory(&self) -> Option<Factory> {
		Some(self.factory.clone_empty())
	}

	/// Moves a finished image out of this context so another context of the same device can intern it.
	///
	/// Wait for every submission that uses the image before exporting it. The handle is invalid in this context
	/// afterwards. Next, pass the image to [`Self::intern_image`] or [`super::Frame::intern_image`] on the receiving
	/// context.
	///
	/// # Panics
	///
	/// Panics when the handle names no image of this context, an image with one representation per frame, or an
	/// image-group member, whose memory belongs to this context's group heap.
	pub fn export_image(&mut self, image_handle: ImageHandle) -> DetachedImage {
		let handle = image_handle.0;
		assert!(
			self.image_groups.member(handle).is_none(),
			"Image export failed. The most likely cause is that the image is an image-group member, whose memory stays with its group."
		);
		let slot = self
			.images
			.get_mut(handle.index() as usize)
			.expect("Image export failed. The most likely cause is that the handle is stale or belongs to another context.");
		assert!(
			slot.frame_resources.is_none() && slot.resource.is_some(),
			"Image export failed. The most likely cause is that the handle names an image with a copy per frame, or one already exported. Export images built with Copies::One, once."
		);
		// The slot stays behind without a resource, so the handle reads as exported instead of naming another image.
		let image = std::mem::replace(
			slot,
			Image {
				extent: slot.extent,
				is_3d: slot.is_3d,
				format: slot.format,
				uses: slot.uses,
				array_layers: slot.array_layers,
				requested_mip_levels: slot.requested_mip_levels,
				resource: None,
				frame_resources: None,
				optimized_clear_value: None,
				name: None,
			},
		);
		let key = image.resource.as_ref().map(Self::native_resource_key);
		// Views cached by resource address would otherwise outlive the resource and match a later one at that address.
		let state = key.and_then(|key| self.image_states.remove(&key));
		self.forget_native_resources(key.as_slice());
		self.invalidate_descriptor_reference(DescriptorReferenceKey::Image(handle));
		DetachedImage { image, state }
	}

	/// Deletes an image once every frame recorded so far has completed. See [`super::Frame::delete_image`].
	pub(crate) fn delete_image(&mut self, image: ImageHandle) {
		if let Some(resource) = self.export_image(image).image.resource {
			self.retire_resource(&resource);
		}
	}

	/// Interns an image another context exported and returns the handle recordings use it with.
	///
	/// The image keeps the barrier state its last submission left it in, so the first barrier here starts from it.
	pub fn intern_image(&mut self, image: DetachedImage) -> ImageHandle {
		let DetachedImage { image, state } = image;
		if let Some(resource) = image.resource.as_ref() {
			if let Some(state) = state {
				self.image_states.insert(Self::native_resource_key(resource), state);
			}
		}
		self.images.push(image);
		ImageHandle(crate::BaseImageHandle::from_index((self.images.len() - 1) as u64))
	}

	/// Shares a buffer this context owns so another context of the same device can record copies into it.
	///
	/// D3D12 zeroes committed resources, so the buffer holds zeros or what this context wrote before any copy the
	/// other context records. Keep this context alive for as long as any context uses the imported buffer. Next, pass
	/// the value to [`Self::import_buffer`] on that context.
	///
	/// # Panics
	///
	/// Panics when the handle names no buffer of this context or a buffer with one representation per frame.
	pub fn share_buffer<T: ?Sized>(&mut self, buffer_handle: BufferHandle<T>) -> SharedBuffer<T> {
		let buffer = self.buffer(buffer_handle.0);
		assert!(
			buffer.copies == crate::Copies::One,
			"Buffer sharing failed. The most likely cause is that the buffer has a copy per frame. Share a buffer built with Copies::One."
		);
		let resource = buffer
			.memory
			.resource
			.clone()
			.expect("Buffer sharing failed. The most likely cause is that the buffer is empty and has no native resource. Share a buffer with a nonzero size.");
		SharedBuffer {
			resource,
			size: buffer.size,
			uses: buffer.uses,
			heap_kind: buffer.memory.heap_kind,
			contents: std::marker::PhantomData,
		}
	}

	/// Imports a buffer another context shared and returns the handle this context records copies with.
	///
	/// This context only records GPU copies with the handle. CPU access stays with the owning context, which also
	/// keeps the buffer alive, so the import has no CPU mapping of its own.
	pub fn import_buffer<T: ?Sized>(&mut self, buffer: SharedBuffer<T>) -> BufferHandle<T> {
		self.buffers.push(Buffer {
			memory: BufferMemory {
				resource: Some(buffer.resource),
				mapped: std::ptr::null_mut(),
				heap_kind: buffer.heap_kind,
			},
			frame_copies: Vec::new(),
			size: buffer.size,
			align: 1,
			uses: buffer.uses,
			host_access: crate::HostAccess::None,
			copies: crate::Copies::One,
			name: None,
		});
		BufferHandle(
			BaseBufferHandle::from_index((self.buffers.len() - 1) as u64),
			std::marker::PhantomData,
		)
	}
}
