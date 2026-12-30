use crate::types::ShaderTypes;

/// Lists the DXC flags every baked shader uses, after its entry point and target profile.
#[cfg(target_os = "windows")]
const DXC_SHARED_ARGUMENTS: [&str; 5] = [
	"-O3",
	// Baked DXIL follows the same fully-bound descriptor contract as runtime DX12 compilation.
	"-all_resources_bound",
	// Pin the same modern HLSL and exact-width 16-bit policy used by runtime compilation.
	"-HV",
	"2021",
	"-enable-16bit-types",
];

/// Caps the in-memory DXIL deduplication cache per [`DxcCompiler`] so long-running editor sessions stay bounded while
/// full BELD bakes reuse every repeated material/variant shader without invoking DXC again.
#[cfg(target_os = "windows")]
const MAX_CACHED_DXIL_BYTES: usize = 32 * 1024 * 1024;

/// The `DxcCompiler` struct owns the shared DXC validation state and in-memory DXIL compile deduplication for one
/// [`PlatformToolchain`](crate::shader::besl::backends::platform::PlatformToolchain).
///
/// One owner keeps it for every compile it runs, so concurrent and repeated bakes of identical lowered HLSL (such as
/// shared container materials and DX12 AOT specialization variants) compile once on offloaded worker threads without
/// blocking compio asset workers.
#[cfg(target_os = "windows")]
pub(crate) struct DxcCompiler {
	/// Verified DXC version and shared argument description, cached once the first query succeeds.
	identity: utils::sync::Mutex<Option<String>>,
	/// In-flight announcements and completed DXIL outputs keyed by `(target, entry_point, source)` digest.
	compiles: utils::sync::Mutex<DxcCompileCache>,
}

#[cfg(target_os = "windows")]
#[derive(Default)]
struct DxcCompileCache {
	in_flight: utils::hash::HashMap<[u8; 16], announcement::Announcement<Result<Box<[u8]>, String>>>,
	completed: utils::hash::HashMap<[u8; 16], Box<[u8]>>,
	completed_bytes: usize,
}

#[cfg(target_os = "windows")]
impl Default for DxcCompiler {
	fn default() -> Self {
		Self::new()
	}
}

#[cfg(target_os = "windows")]
impl DxcCompiler {
	/// Creates a compiler with empty validation and compile caches.
	pub(crate) fn new() -> Self {
		Self {
			identity: utils::sync::Mutex::new(None),
			compiles: utils::sync::Mutex::new(DxcCompileCache::default()),
		}
	}

	/// Describes the loaded DXC runtime and the flags [`Self::compile`] passes, verifying Shader Model 6.9 once.
	pub(crate) fn identity(&self) -> Result<String, String> {
		if let Some(identity) = self.identity.lock().as_ref() {
			return Ok(identity.clone());
		}
		let identity = dxc_compiler_identity()?;
		*self.identity.lock() = Some(identity.clone());
		Ok(identity)
	}

	/// Compiles lowered HLSL into DXIL on a blocking worker thread, coalescing concurrent compiles and reusing
	/// completed DXIL outputs for identical `(target, entry_point, source)` inputs.
	pub(crate) async fn compile(
		&self,
		source: String,
		name: String,
		entry_point: &'static str,
		stage: ShaderTypes,
	) -> Result<Box<[u8]>, String> {
		let target = dxil_target_profile(stage)?;
		// Verify Shader Model 6.9 once per toolchain instead of querying COM version info on every compile.
		let _ = self.identity()?;

		let key = compile_cache_key(target, entry_point, &source);

		let role = {
			let mut cache = self.compiles.lock();
			if let Some(cached) = cache.completed.get(&key) {
				return Ok(cached.clone());
			}
			match cache.in_flight.get(&key) {
				Some(existing) => Err(existing.listener()),
				None => {
					let (announcer, announcement) = announcement::Announcement::new();
					cache.in_flight.insert(key, announcement);
					Ok(announcer)
				}
			}
		};

		match role {
			Ok(announcer) => {
				/// Removes the in-flight entry if this compile is cancelled or panics before finishing.
				struct Cleanup<'a> {
					compiles: &'a utils::sync::Mutex<DxcCompileCache>,
					key: Option<[u8; 16]>,
				}
				impl Drop for Cleanup<'_> {
					fn drop(&mut self) {
						if let Some(key) = self.key.take() {
							self.compiles.lock().in_flight.remove(&key);
						}
					}
				}

				let mut cleanup = Cleanup {
					compiles: &self.compiles,
					key: Some(key),
				};

				let result = compile_hlsl_offloaded(source, name, entry_point, target).await;

				{
					let mut cache = self.compiles.lock();
					cache.in_flight.remove(&key);
					cleanup.key = None;
					if let Ok(dxil) = &result
						&& cache.completed_bytes.saturating_add(dxil.len()) <= MAX_CACHED_DXIL_BYTES
					{
						cache.completed_bytes += dxil.len();
						cache.completed.insert(key, dxil.clone());
					}
				}

				let _ = announcer.announce(result.clone());
				result
			}
			Err(listener) => match listener.listen().await {
				Ok(result) => result,
				Err(_) => compile_hlsl_offloaded(source, name, entry_point, target).await,
			},
		}
	}
}

/// Runs one DXC compile on a blocking worker thread so Compio asset workers stay responsive.
#[cfg(target_os = "windows")]
async fn compile_hlsl_offloaded(
	source: String,
	name: String,
	entry_point: &'static str,
	target: &'static str,
) -> Result<Box<[u8]>, String> {
	match crate::r#async::offload(move || compile_hlsl_sync(&source, &name, entry_point, target, false)).await {
		Ok(result) => result,
		Err(error) => {
			error.resume_unwind();
			Err(
				"DXC shader compilation stopped. The most likely cause is that its blocking worker was cancelled."
					.to_string(),
			)
		}
	}
}

/// Computes the cache key for one DXC compilation over its target profile, entry point, and lowered HLSL text.
#[cfg(target_os = "windows")]
fn compile_cache_key(target: &str, entry_point: &str, source: &str) -> [u8; 16] {
	let mut context = md5::Context::new();
	context.consume(target.as_bytes());
	context.consume(b"\0");
	context.consume(entry_point.as_bytes());
	context.consume(b"\0");
	context.consume(source.as_bytes());
	context.finalize().0
}

/// Describes the loaded DXC runtime and the flags [`compile_hlsl_source_to_dxil`] passes.
///
/// Baked shader reuse hashes this text, so stored DXIL is only reused by the compiler that produced it.
#[cfg(target_os = "windows")]
pub(crate) fn dxc_compiler_identity() -> Result<String, String> {
	use windows::Win32::Graphics::Direct3D::Dxc::{CLSID_DxcCompiler, DxcCreateInstance, IDxcCompiler3};

	// SAFETY: DXC owns the registered compiler class and returns a typed COM interface on success.
	let compiler = unsafe { DxcCreateInstance::<IDxcCompiler3>(&CLSID_DxcCompiler) }.map_err(|error| {
		format!(
			"Failed to create DXC while reading its version. The most likely cause is that the DirectX Shader Compiler runtime is unavailable. Error: {error:?}"
		)
	})?;
	let version = require_shader_model_6_9_dxc(&compiler)?;

	Ok(format!("{version}; arguments={DXC_SHARED_ARGUMENTS:?}"))
}

/// Compiles generated HLSL into the native DXIL payload consumed by DX12.
#[cfg(target_os = "windows")]
pub(crate) fn compile_hlsl_source_to_dxil(
	source: &str,
	name: &str,
	entry_point: &str,
	stage: ShaderTypes,
) -> Result<Box<[u8]>, String> {
	let target = dxil_target_profile(stage)?;
	compile_hlsl_sync(source, name, entry_point, target, true)
}

/// Runs one synchronous DXC compile for `target`, checking the Shader Model 6.9 version when `verify_version` is set.
#[cfg(target_os = "windows")]
fn compile_hlsl_sync(
	source: &str,
	name: &str,
	entry_point: &str,
	target: &str,
	verify_version: bool,
) -> Result<Box<[u8]>, String> {
	use windows::Win32::Graphics::Direct3D::Dxc::{
		CLSID_DxcCompiler, DXC_CP_UTF8, DXC_OUT_OBJECT, DxcBuffer, DxcCreateInstance, IDxcBlob, IDxcCompiler3,
		IDxcIncludeHandler, IDxcResult,
	};
	use windows::core::{PCWSTR, w};

	const WIDE_E: PCWSTR = w!("-E");
	const WIDE_T: PCWSTR = w!("-T");
	const WIDE_SHARED: [PCWSTR; 5] = [
		w!("-O3"),
		w!("-all_resources_bound"),
		w!("-HV"),
		w!("2021"),
		w!("-enable-16bit-types"),
	];

	// SAFETY: DXC owns the registered compiler class and returns a typed COM interface on success.
	let compiler = unsafe { DxcCreateInstance::<IDxcCompiler3>(&CLSID_DxcCompiler) }.map_err(|error| {
		format!(
			"Failed to create DXC while baking HLSL shader '{name}'. The most likely cause is that the DirectX Shader Compiler runtime is unavailable. Error: {error:?}"
		)
	})?;
	if verify_version {
		require_shader_model_6_9_dxc(&compiler)?;
	}
	let source_buffer = DxcBuffer {
		Ptr: source.as_ptr().cast(),
		Size: source.len(),
		Encoding: DXC_CP_UTF8.0,
	};

	let entry_wide = wide_argument(entry_point);
	let target_wide = wide_argument(target);
	let arguments = [
		WIDE_E,
		PCWSTR(entry_wide.as_ptr()),
		WIDE_T,
		PCWSTR(target_wide.as_ptr()),
		WIDE_SHARED[0],
		WIDE_SHARED[1],
		WIDE_SHARED[2],
		WIDE_SHARED[3],
		WIDE_SHARED[4],
	];
	// SAFETY: The source buffer and null-terminated argument storage remain alive for the duration of the synchronous compile call.
	let result = unsafe {
		compiler.Compile::<Option<&IDxcIncludeHandler>, IDxcResult>(&source_buffer, Some(arguments.as_slice()), None)
	}
	.map_err(|error| {
		format!(
			"Failed to invoke DXC while baking HLSL shader '{name}' for entry point '{entry_point}' and target '{target}'. Error: {error:?}"
		)
	})?;
	// SAFETY: The result is a live DXC result interface returned by the completed compile call.
	let status = unsafe { result.GetStatus() }.map_err(|error| {
		format!(
			"Failed to read DXC status while baking HLSL shader '{name}' for entry point '{entry_point}' and target '{target}'. Error: {error:?}"
		)
	})?;
	if status.is_err() {
		return Err(format!(
			"Failed to compile HLSL shader '{name}' for entry point '{entry_point}' and target '{target}'. DXC reported: {}",
			dxc_error_output(&result)
		));
	}

	let mut object = None;
	// SAFETY: object is a valid output slot and remains alive for the duration of this COM call.
	unsafe { result.GetOutput::<IDxcBlob>(DXC_OUT_OBJECT, std::ptr::null_mut(), &mut object) }.map_err(|error| {
		format!(
			"Failed to read DXIL output while baking HLSL shader '{name}' for entry point '{entry_point}' and target '{target}'. Error: {error:?}"
		)
	})?;
	let object = object.ok_or_else(|| {
		format!(
			"DXC returned no DXIL output while baking HLSL shader '{name}' for entry point '{entry_point}' and target '{target}'."
		)
	})?;
	let bytecode = blob_bytes(&object);
	if bytecode.is_empty() {
		return Err(format!(
			"DXC returned empty DXIL output while baking HLSL shader '{name}' for entry point '{entry_point}' and target '{target}'."
		));
	}

	Ok(bytecode.to_vec().into_boxed_slice())
}

/// Verifies that the loaded compiler is the retail DXC generation used for Shader Model 6.9 and returns its version.
#[cfg(target_os = "windows")]
fn require_shader_model_6_9_dxc(compiler: &windows::Win32::Graphics::Direct3D::Dxc::IDxcCompiler3) -> Result<String, String> {
	use windows::Win32::Graphics::Direct3D::Dxc::IDxcVersionInfo2;
	use windows::core::Interface;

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
	// SAFETY: GetCommitInfo returned a non-null NUL-terminated string allocated with the COM task allocator. It is
	// copied before the allocation is freed, and nothing reads the pointer afterwards.
	let commit_hash = unsafe {
		let owned = std::ffi::CStr::from_ptr(commit_hash).to_string_lossy().into_owned();
		windows::Win32::System::Com::CoTaskMemFree(Some(commit_hash as _));
		owned
	};
	if !dxc_version_supports_shader_model_6_9(major, minor, commit_count) {
		return Err(format!(
			"DirectX Shader Compiler {major}.{minor} commit {commit_count} ({commit_hash}) is too old. The most likely cause is that Windows loaded dxcompiler.dll from an older SDK instead of Microsoft.Direct3D.DXC 1.9.2607.13. See https://github.com/microsoft/DirectXShaderCompiler/releases/tag/v1.9.2607."
		));
	}

	Ok(format!("DXC {major}.{minor} commit {commit_count} ({commit_hash})"))
}

/// Checks the reported DXC version against the first retail compiler with Shader Model 6.9 support.
#[cfg(any(target_os = "windows", test))]
fn dxc_version_supports_shader_model_6_9(major: u32, minor: u32, commit_count: u32) -> bool {
	const MINIMUM_MAJOR: u32 = 1;
	const MINIMUM_MINOR: u32 = 9;
	const MINIMUM_1_9_COMMIT_COUNT: u32 = 5402;

	(major, minor) > (MINIMUM_MAJOR, MINIMUM_MINOR)
		|| ((major, minor) == (MINIMUM_MAJOR, MINIMUM_MINOR) && commit_count >= MINIMUM_1_9_COMMIT_COUNT)
}

/// Reports the unsupported host explicitly when tooling calls the compiler outside Windows.
#[cfg(not(target_os = "windows"))]
pub(crate) fn compile_hlsl_source_to_dxil(
	_source: &str,
	_name: &str,
	_entry_point: &str,
	_stage: ShaderTypes,
) -> Result<Box<[u8]>, String> {
	Err(
		"DXIL compilation is only supported on Windows. The most likely cause is that a Windows shader artifact was requested from a non-Windows bake host."
			.to_string(),
	)
}

/// Selects the Shader Model 6.9 DXC profile for one generated shader.
#[cfg(target_os = "windows")]
fn dxil_target_profile(stage: ShaderTypes) -> Result<&'static str, String> {
	match stage {
		ShaderTypes::Vertex => Ok("vs_6_9"),
		ShaderTypes::Fragment | ShaderTypes::Screen => Ok("ps_6_9"),
		// A tile shader is baked as a compute shader outside Metal.
		ShaderTypes::Compute | ShaderTypes::Tile => Ok("cs_6_9"),
		ShaderTypes::Task => Ok("as_6_9"),
		ShaderTypes::Mesh => Ok("ms_6_9"),
		// DXR shaders compile as libraries, which a ray tracing pipeline links by their exports.
		ShaderTypes::RayGen | ShaderTypes::ClosestHit => Ok("lib_6_9"),
	}
}

#[cfg(target_os = "windows")]
fn wide_argument(argument: &str) -> Vec<u16> {
	argument.encode_utf16().chain(std::iter::once(0)).collect()
}

#[cfg(target_os = "windows")]
fn dxc_error_output(result: &windows::Win32::Graphics::Direct3D::Dxc::IDxcResult) -> String {
	use windows::Win32::Graphics::Direct3D::Dxc::{DXC_OUT_ERRORS, IDxcBlob};

	let mut errors = None;
	// SAFETY: errors is a valid output slot and result remains alive for this COM call.
	if unsafe { result.GetOutput::<IDxcBlob>(DXC_OUT_ERRORS, std::ptr::null_mut(), &mut errors) }.is_err() {
		return "DXC compilation failed and error output could not be read.".to_string();
	}

	let Some(errors) = errors else {
		return "DXC compilation failed with no error output.".to_string();
	};
	let message = String::from_utf8_lossy(blob_bytes(&errors)).trim().to_string();
	if message.is_empty() {
		"DXC compilation failed with empty error output.".to_string()
	} else {
		message
	}
}

/// Views the bytes a DXC blob owns, such as compiled DXIL or compiler errors.
#[cfg(target_os = "windows")]
fn blob_bytes(blob: &windows::Win32::Graphics::Direct3D::Dxc::IDxcBlob) -> &[u8] {
	// SAFETY: The blob owns this buffer and keeps it valid while borrowed, and it reports the buffer's exact
	// initialized length.
	unsafe { std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize()) }
}

#[cfg(test)]
mod tests {
	use super::dxc_version_supports_shader_model_6_9;

	#[test]
	fn shader_model_6_9_dxc_policy_rejects_older_compilers() {
		assert!(!dxc_version_supports_shader_model_6_9(1, 8, 9000));
		assert!(!dxc_version_supports_shader_model_6_9(1, 9, 5401));
		assert!(dxc_version_supports_shader_model_6_9(1, 9, 5402));
		assert!(dxc_version_supports_shader_model_6_9(2, 0, 1));
	}

	#[cfg(target_os = "windows")]
	#[crate::r#async::test]
	async fn dxc_compiler_deduplicates_concurrent_and_repeated_compiles() {
		use utils::r#async::StreamExt as _;

		let compiler = super::DxcCompiler::new();
		if compiler.identity().is_err() {
			return;
		}
		let source = "[numthreads(1, 1, 1)] void main() {}".to_string();
		let results: Vec<_> = utils::r#async::stream::iter(["a.hlsl", "b.hlsl"])
			.map(|name| {
				compiler.compile(
					source.clone(),
					name.to_string(),
					"main",
					crate::types::ShaderTypes::Compute,
				)
			})
			.buffer_unordered(2)
			.collect()
			.await;
		let first = results[0].as_ref().expect("first DXC compile should succeed");
		let second = results[1].as_ref().expect("coalesced DXC compile should succeed");
		assert!(!first.is_empty());
		assert_eq!(first, second);

		let third = compiler
			.compile(source, "c.hlsl".to_string(), "main", crate::types::ShaderTypes::Compute)
			.await
			.expect("cached DXC compile should succeed");
		assert_eq!(*first, third);
	}
}
