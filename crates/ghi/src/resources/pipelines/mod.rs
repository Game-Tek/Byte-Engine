use crate::{DataTypes, ShaderHandle, ShaderTypes, pod};

pub mod compute;

pub mod raster;
pub mod ray_tracing;
pub mod screen;
pub mod tile;

/// The `CacheData` struct lends the bytes of a device's pipeline cache to the code that persists them, split so that
/// saving writes only what is new.
///
/// The whole cache is `loaded` followed by `added`. Get one from
/// [`Context::pipeline_cache_data`](crate::context::Context::pipeline_cache_data). To save, append `added` to the
/// file `loaded` was read from. When `loaded` is empty, write `added` over that file instead, because the device
/// kept nothing of it: there was none, it came from another GPU or driver version, or it was cut short. When `added`
/// is empty, the file is already up to date. A file is always a whole cache that
/// [`Context::load_pipeline_cache`](crate::context::Context::load_pipeline_cache) accepts, and one whose last write
/// was interrupted loads up to the interruption.
#[derive(Clone, Copy)]
pub struct CacheData<'a> {
	/// The bytes given to `load_pipeline_cache`, unchanged, or empty when the device kept none of them.
	pub loaded: &'a [u8],
	/// The pipelines compiled since, and the cache's header when nothing was loaded.
	pub added: &'a [u8],
}

#[derive(Clone, Hash)]
pub struct VertexElement<'a> {
	pub(crate) name: &'a str,
	pub(crate) format: DataTypes,
	pub(crate) binding: u32,
}

impl<'a> VertexElement<'a> {
	pub const fn new(name: &'a str, format: DataTypes, binding: u32) -> Self {
		Self { name, format, binding }
	}
}

#[derive(Clone, Copy)]
pub struct ShaderParameter<'a> {
	pub(crate) handle: &'a ShaderHandle,
	pub(crate) stage: ShaderTypes,
	pub(crate) specialization_map: &'a [SpecializationMapEntry],
	/// The shader's code, lent for this pipeline's creation. See [`Self::with_code`].
	pub(crate) code: Option<&'a [u8]>,
}

impl<'a> ShaderParameter<'a> {
	pub fn new(handle: &'a ShaderHandle, stage: ShaderTypes) -> Self {
		Self {
			handle,
			stage,
			specialization_map: &[],
			code: None,
		}
	}

	/// Lends the shader's code for the creation of this pipeline.
	///
	/// A shader created from [`crate::resources::shader::Sources::KeyedSPIRV`] keeps no code, so every pipeline that uses it
	/// needs this. Pass the same bytes the shader was created from. They are read only when the pipeline has to be
	/// compiled, so lending a mapped file costs nothing for a pipeline that comes from the pipeline cache. Shaders
	/// that keep their code ignore it.
	pub fn with_code(mut self, code: &'a [u8]) -> Self {
		self.code = Some(code);
		self
	}

	/// Sets the shader's specialization constants for this pipeline, one [`SpecializationMapEntry`] per constant.
	///
	/// An empty map, the default, runs the shader with the defaults it declares. Metal and Vulkan specialize the
	/// shader with any map when they create the pipeline. DX12 has no specialization constants: it runs the variant of
	/// a [`crate::resources::shader::Sources::DXIL`] shader whose map holds the same entries, in any order, and a map no
	/// variant matches stops the program. An HLSL shader takes only the empty map.
	pub fn with_specialization_map(mut self, specialization_map: &'a [SpecializationMapEntry]) -> Self {
		self.specialization_map = specialization_map;
		self
	}
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct PushConstantRange {
	pub(crate) offset: u32,
	pub(crate) size: u32,
}

impl PushConstantRange {
	pub fn new(offset: u32, size: u32) -> Self {
		Self { offset, size }
	}
}

/// A value a shader can take as a specialization constant, named by its shader type.
pub trait SpecializationConstant: bytemuck::NoUninit {
	const TYPE: &'static str;
}

macro_rules! specialization_constant {
	($($value:ty => $name:literal),+ $(,)?) => {
		$(impl SpecializationConstant for $value {
			const TYPE: &'static str = $name;
		})+
	};
}

// Specialization constants are passed by value rather than read from a buffer, so `bool` travels as Rust's one-byte bool.
specialization_constant!(
	bool => "bool",
	pod::I32 => "i32",
	pod::U32 => "u32",
	pod::F32 => "f32",
	pod::Vec2f => "vec2f",
	pod::Vec3f => "vec3f",
	pod::Vec4f => "vec4f",
);

/// The `SpecializationMapEntry` struct gives one specialization constant of a shader its value for one pipeline, so
/// pipelines can share a shader and still fold their own settings into it.
///
/// The constant is named by its ID, and its value is a [`SpecializationConstant`]. Two entries are equal when their
/// IDs, types, and value bytes are, which is how DX12 picks a baked variant. Pass the entries to
/// [`ShaderParameter::with_specialization_map`].
#[derive(Clone, PartialEq, Eq, Hash)]
pub struct SpecializationMapEntry {
	pub(crate) r#type: &'static str,
	pub(crate) constant_id: u32,
	pub(crate) value: Box<[u8]>,
}

impl SpecializationMapEntry {
	pub fn new<T: SpecializationConstant>(constant_id: u32, value: T) -> Self {
		Self {
			r#type: T::TYPE,
			constant_id,
			value: bytemuck::bytes_of(&value).into(),
		}
	}
}
