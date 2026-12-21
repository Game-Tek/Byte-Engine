use serde::Serialize;

use crate::{
	Link, Reference, Solver, resource,
	resource::solver::SolveError,
	types::{AlphaMode, ShaderTypes},
};

#[derive(Debug, Serialize)]
pub struct Material {
	pub(crate) double_sided: bool,
	pub(crate) alpha_mode: AlphaMode,
	/// See [`Variant::displacement_bound`].
	pub(crate) displacement_bound: f32,

	/// The material's compiled shaders. A consumer requests the one of the stage it draws with by its ID.
	pub shaders: Vec<MaterialShader>,

	/// Renderer domain (e.g. `World`, `UI`); only that domain's renderer draws the material.
	pub domain: String,

	pub parameters: Vec<ParameterModel>,

	/// Source graph and parameter bindings retained for post-bake assembled shaders.
	pub program: MaterialProgram,
}

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
pub struct MaterialModel {
	pub(crate) double_sided: bool,
	pub(crate) alpha_mode: AlphaMode,
	/// See [`Variant::displacement_bound`].
	pub(crate) displacement_bound: f32,

	pub(crate) shaders: Vec<MaterialShader>,

	/// See [`Material::domain`].
	pub domain: String,

	pub parameters: Vec<ParameterModel>,

	/// See [`Material::program`].
	pub program: MaterialProgram,
}

/// Retained BEMX graph and parameter bindings read via [`MaterialProgram::graph`] / [`MaterialProgram::parameters`] by assembled-shader renderers.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
pub struct MaterialProgram {
	/// The graph, as JSON of [`crate::formats::bemx::Graph`].
	pub(crate) graph: String,
	/// The parameters the generated code binds, in the order the renderer binds them.
	pub(crate) parameters: Vec<ProgramParameter>,
	/// Hash of graph + parameters; equal identities + static values generate identical code and can be deduplicated.
	pub identity: u64,
	/// Whether the graph reads the opaque backdrop (blended only; triggers backdrop copy only on frames drawing it).
	pub reads_backdrop: bool,
	/// Whether the graph is translucent ([`crate::formats::bemx::Graph::is_translucent`]), enabling far-side shading.
	pub translucent: bool,
	/// Whether the graph displaces vertices ([`crate::formats::bemx::Graph::displaces`]).
	pub displaces: bool,
	/// Vector field names read by the graph ([`crate::formats::bemx::Graph::fields`]), resolved at draw time.
	pub fields: Vec<String>,
}

/// The `ProgramParameter` struct declares one parameter of a [`MaterialProgram`], as a `.bema` variable declares it.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
pub(crate) struct ProgramParameter {
	pub(crate) name: String,
	/// `float`, `vec2f`, `vec3f`, `vec4f`, or `Texture2D`.
	pub(crate) data_type: String,
	pub(crate) dynamic: bool,
}

/// Stage-tagged link to a compiled [`Shader`] so renderers select the stage they need before loading via [`Link::id`].
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
pub struct MaterialShader {
	pub stage: ShaderTypes,
	pub shader: Link<Shader>,
}

impl Material {
	pub fn shaders(&self) -> &[MaterialShader] {
		&self.shaders
	}

	/// Returns the ID of the material's shader that runs as `stage`, if it has one.
	pub fn shader(&self, stage: ShaderTypes) -> Option<crate::ResourceId<'_>> {
		self.shaders.iter().find(|shader| shader.stage == stage).map(|shader| shader.shader.id())
	}

	pub fn alpha_mode(&self) -> &AlphaMode {
		&self.alpha_mode
	}

	/// Returns whether both faces of the surface are visible, as glTF `doubleSided` requires.
	pub fn double_sided(&self) -> bool {
		self.double_sided
	}
}

super::super::impl_resource_model!(Material, MaterialModel, "Material", references = material_references);

/// Lists the material's shaders, then the images its parameters name.
fn material_references(material: &MaterialModel) -> Vec<&str> {
	material
		.shaders
		.iter()
		.map(|shader| shader.shader.id().as_str())
		.chain(
			material
				.parameters
				.iter()
				.filter_map(|parameter| image_reference(&parameter.value)),
		)
		.collect()
}

/// Returns the ID of the image a value names, if it names one.
fn image_reference(value: &ValueModel) -> Option<&str> {
	match value {
		ValueModel::Image(image) => Some(image.id().as_str()),
		ValueModel::Scalar(_) | ValueModel::Vector2(_) | ValueModel::Vector3(_) | ValueModel::Vector4(_) => None,
	}
}

impl crate::StoredModel for MaterialModel {
	type Resource = Material;

	fn solve_stored<'de>(
		gr: crate::SerializableResource,
		reader: crate::resource::resource_handler::MultiResourceReader,
		_: &'de dyn resource::ReadStorageBackend,
	) -> crate::r#async::BoxedFuture<'de, Result<Reference<Material>, SolveError>> {
		crate::r#async::future(async move {
			let MaterialModel {
				double_sided,
				alpha_mode,
				displacement_bound,
				shaders,
				domain,
				parameters,
				program,
			} = crate::from_slice(&gr.resource).map_err(|e| SolveError::DeserializationFailed(e.to_string()))?;

			Ok(Reference::from_stored(
				gr,
				Material {
					double_sided,
					displacement_bound,
					alpha_mode,
					shaders,
					domain,
					parameters,
					program,
				},
				reader,
			))
		})
	}
}

#[derive(Debug, serde::Serialize, serde::Deserialize, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
pub struct VariantVariableModel {
	pub name: String,
	pub r#type: String,
	pub value: ValueModel,
	/// If `true`, value is a runtime-mutable default; if `false`, compiled statically into the program.
	pub dynamic: bool,
}

#[derive(Debug, serde::Serialize)]
pub struct Variant {
	pub material: Reference<Material>,
	pub variables: Vec<VariantVariableModel>,
	/// How the material's `opacity` covers the surface, which the variant may change from its material's.
	pub alpha_mode: AlphaMode,
	/// Whether both faces of the surface are drawn, which the variant may change from its material's.
	pub double_sided: bool,
	/// Max vertex displacement offset in meters (0 if none) used to expand culling bounds; overridable per variant.
	pub displacement_bound: f32,
}

#[derive(Debug, serde::Serialize, serde::Deserialize, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
pub struct VariantModel {
	pub material: Link<MaterialModel>,
	/// Denormalized [domain](Material::domain) so queries filter variants by domain without loading materials.
	pub domain: String,
	pub variables: Vec<VariantVariableModel>,
	/// See [`Variant::alpha_mode`].
	pub alpha_mode: AlphaMode,
	/// See [`Variant::double_sided`].
	pub double_sided: bool,
	/// See [`Variant::displacement_bound`].
	pub displacement_bound: f32,
}

impl Variant {
	/// Static parameter components in declaration order (matches [`VariantModel::static_values`]) used to key assembled code.
	pub fn static_values(&self) -> impl Iterator<Item = &[f32]> {
		self.variable_values().flatten()
	}

	/// Per-variable static components (`None` for dynamic/image, matches [`VariantModel::variable_values`]) for specialization constants.
	pub fn variable_values(&self) -> impl Iterator<Item = Option<&[f32]>> {
		static_components(&self.variables)
	}
}

impl VariantModel {
	/// Static parameter components in declaration order; see [`Variant::static_values`].
	pub fn static_values(&self) -> impl Iterator<Item = &[f32]> {
		self.variable_values().flatten()
	}

	/// Per-variable static components (`None` for dynamic/image); see [`Variant::variable_values`].
	pub fn variable_values(&self) -> impl Iterator<Item = Option<&[f32]>> {
		static_components(&self.variables)
	}
}

/// Per-variable static components in declaration order (`None` for dynamic values or images).
fn static_components(variables: &[VariantVariableModel]) -> impl Iterator<Item = Option<&[f32]>> {
	variables.iter().map(|variable| {
		if variable.dynamic {
			return None;
		}
		match &variable.value {
			ValueModel::Scalar(value) => Some(std::slice::from_ref(value)),
			ValueModel::Vector2(value) => Some(value.as_slice()),
			ValueModel::Vector3(value) => Some(value.as_slice()),
			ValueModel::Vector4(value) => Some(value.as_slice()),
			ValueModel::Image(_) => None,
		}
	})
}

impl crate::Resource for Variant {
	type Model = VariantModel;
}

impl crate::Model for VariantModel {
	fn get_class() -> &'static str {
		"Variant"
	}

	fn queryable_properties(&self, id: &str) -> Vec<crate::QueryableProperty> {
		variant_queryable_properties(id, &self.domain, self.alpha_mode)
	}

	/// Lists the variant's material, then the images its variables name.
	fn references(&self) -> Vec<&str> {
		std::iter::once(self.material.id().as_str())
			.chain(self.variables.iter().filter_map(|variable| image_reference(&variable.value)))
			.collect()
	}
}

/// Indexes variants by name, domain, and alpha mode so assembled shaders query only their relevant subset.
fn variant_queryable_properties(id: &str, domain: &str, alpha_mode: AlphaMode) -> Vec<crate::QueryableProperty> {
	let property = |name: &str, value: &str| crate::QueryableProperty {
		name: name.to_string(),
		value: crate::QueryableValue::String(value.to_string()),
	};
	vec![
		property("name", id),
		property("alpha_mode", alpha_mode.query_value()),
		property("domain", domain),
	]
}

impl crate::StoredModel for VariantModel {
	type Resource = Variant;

	fn solve_stored<'de>(
		gr: crate::SerializableResource,
		reader: crate::resource::resource_handler::MultiResourceReader,
		storage_backend: &'de dyn resource::ReadStorageBackend,
	) -> crate::r#async::BoxedFuture<'de, Result<Reference<Variant>, SolveError>> {
		crate::r#async::future(async move {
			let VariantModel {
				material,
				domain: _,
				variables,
				alpha_mode,
				double_sided,
				displacement_bound,
			} = crate::from_slice(&gr.resource).map_err(|e| SolveError::DeserializationFailed(e.to_string()))?;

			let material = material.solve(storage_backend).await?;
			
			Ok(Reference::from_stored(
				gr,
				Variant {
					material,
					variables,
					alpha_mode,
					double_sided,
					displacement_bound,
				},
				reader,
			))
		})
	}
}

pub use crate::shader::besl::evaluation::{BindingKind, TextureView};

/// The `Binding` struct preserves one flat shader resource requirement in persisted material artifacts.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
pub struct Binding {
	pub name: String,
	pub slot: u32,
	pub kind: BindingKind,
	pub count: u32,
	pub buffer_stride: Option<u32>,
	pub read: bool,
	pub write: bool,
}

impl Binding {
	/// Builds one validated persisted shader resource requirement.
	pub fn new(slot: u32, kind: BindingKind, count: u32, buffer_stride: Option<u32>, read: bool, write: bool) -> Self {
		assert!(
			count > 0,
			"Invalid resource count. The most likely cause is that a shader interface resource was declared with an empty array."
		);
		assert!(
			slot.checked_add(count).is_some(),
			"Invalid resource slot range. The most likely cause is that a persisted shader resource array extends beyond the flat slot space."
		);
		match (kind, buffer_stride) {
			(BindingKind::StorageBuffer, Some(stride)) => assert!(
				stride > 0,
				"Invalid storage-buffer stride. The most likely cause is that shader reflection produced a zero-byte element."
			),
			(BindingKind::StorageBuffer, None) => panic!(
				"Missing storage-buffer stride. The most likely cause is that shader reflection was not retained in the persisted interface."
			),
			(_, Some(_)) => panic!(
				"Unexpected buffer stride. The most likely cause is that buffer metadata was attached to a non-buffer resource."
			),
			(_, None) => {}
		}
		Self {
			name: String::new(),
			slot,
			kind,
			count,
			buffer_stride,
			read,
			write,
		}
	}

	/// Associates the authored BESL descriptor name with a validated persisted binding.
	pub fn named(
		name: impl Into<String>,
		slot: u32,
		kind: BindingKind,
		count: u32,
		buffer_stride: Option<u32>,
		read: bool,
		write: bool,
	) -> Self {
		Self {
			name: name.into(),
			..Self::new(slot, kind, count, buffer_stride, read, write)
		}
	}
}

impl From<crate::shader::besl::evaluation::BindingUsage> for Binding {
	/// Persists one reflected BESL binding, keeping its authored name for runtime lookups.
	fn from(binding: crate::shader::besl::evaluation::BindingUsage) -> Self {
		Self::named(
			binding.name,
			binding.slot,
			binding.kind,
			binding.count,
			binding.buffer_stride,
			binding.read,
			binding.write,
		)
	}
}

/// Persisted descriptor set layout shared across shaders taking the same layer (compare via [`Self::identity`]).
/// `bindings` holds the full native layout; `used` bitmask marks only bindings this shader actually accesses.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
pub struct SetInterface {
	/// Layer path (or shader name for shader-owned descriptors), used in diagnostics.
	pub layout: String,
	/// Every binding of the layout, ordered by slot.
	pub bindings: Vec<Binding>,
	/// Bit `i` is set when the shader uses `bindings[i]`.
	pub used: u64,
}

impl SetInterface {
	/// Persists one reflected set. `own_layout` names the layout of the descriptors the shader declares itself.
	pub fn new(set: crate::shader::besl::evaluation::SetUsage, own_layout: &str) -> Self {
		Self {
			layout: set.layout.unwrap_or_else(|| own_layout.to_string()),
			bindings: set.bindings.into_iter().map(Binding::from).collect(),
			used: set.used,
		}
	}

	/// Builds a layout named `layout` whose every binding the shader uses.
	pub fn with_bindings(layout: impl Into<String>, bindings: Vec<Binding>) -> Self {
		assert!(
			bindings.len() <= u64::BITS as usize,
			"Too many bindings in one descriptor set layout. The most likely cause is that one layout groups resources that belong to several descriptor sets."
		);
		// One bit per binding, without shifting a whole word out when the layout is full.
		let used = match bindings.len() {
			0 => 0,
			count => u64::MAX >> (u64::BITS as usize - count),
		};
		Self {
			layout: layout.into(),
			bindings,
			used,
		}
	}

	/// Returns whether the shader uses the binding at `index`.
	pub fn is_used(&self, index: usize) -> bool {
		self.used & (1 << index) != 0
	}

	/// Returns the binding named `name`.
	pub fn binding(&self, name: &str) -> Option<&Binding> {
		self.bindings.iter().find(|binding| binding.name == name)
	}

	/// Structural hash of `bindings` (ignoring `layout` name and `used` mask) so compatible descriptor sets can be shared.
	pub fn identity(&self) -> u64 {
		layout_identity(&self.bindings)
	}
}

/// Hashes a layout's bindings with FNV-1a, which is stable across processes and builds.
fn layout_identity(bindings: &[Binding]) -> u64 {
	use crate::shader::besl::evaluation::{FNV1A_OFFSET_BASIS, fnv1a};

	let mut hash = FNV1A_OFFSET_BASIS;
	let mut write = |bytes: &[u8]| hash = fnv1a(hash, bytes);

	for binding in bindings {
		let (kind, view, sampler) = match binding.kind {
			BindingKind::StorageBuffer => (0u8, 0u8, None),
			BindingKind::StorageImage { .. } => (1, 0, None),
			BindingKind::AccelerationStructure => (3, 0, None),
			BindingKind::SampledImage { .. } => (4, 0, None),
			// The attachment index takes the view's byte, so two layouts that read different attachments differ.
			BindingKind::InputAttachment { attachment } => (5, attachment, None),
			BindingKind::CombinedImageSampler { view, sampler } => (
				2,
				match view {
					TextureView::Texture2D => 0,
					TextureView::Texture2DArray => 1,
					TextureView::TextureCube => 2,
					TextureView::TextureCubeArray => 3,
					TextureView::Texture3D => 4,
				},
				sampler,
			),
		};

		write(binding.name.as_bytes());
		// The separator keeps a name from running into the fields after it.
		write(&[0, kind, view, u8::from(binding.read), u8::from(binding.write)]);
		write(&binding.slot.to_le_bytes());
		write(&binding.count.to_le_bytes());
		write(&binding.buffer_stride.unwrap_or(0).to_le_bytes());
		// A layout that fixes a texture's sampler binds differently from one that takes it from the application.
		if let Some(sampler) = sampler {
			write(&[
				1,
				sampler.filter as u8,
				sampler.mip_filter as u8,
				sampler.reduction as u8,
				sampler.address as u8,
			]);
			// Isotropic samplers hash as they did before anisotropy existed, so their layouts keep their identity.
			if sampler.anisotropy != besl::sampler::Anisotropy::Off {
				write(&[sampler.anisotropy.samples()]);
			}
		}
	}

	hash
}

/// Reflected shader metadata (varyings, workgroup, descriptor set layouts, ray payload, tile info) needed by renderers.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
pub struct ShaderInterface {
	/// Named vertex or mesh outputs and fragment inputs, excluding hardware built-ins.
	pub varyings: Vec<RasterVarying>,
	pub workgroup_size: Option<(u32, u32, u32)>,
	/// Descriptor set layouts: one per descriptor-bearing layer `main` takes (in parameter order), then shader-owned.
	pub sets: Vec<SetInterface>,
	/// Ray tracing payload (closest-hit input or raygen `invoke` payload); must match across all shaders in a RT pipeline.
	pub ray_payload: Option<crate::shader::besl::evaluation::RayPayload>,
	/// The tile and the outputs of a `Tile` shader; `None` for every other stage.
	pub tile: Option<TileInterface>,
}

/// The `RasterVarying` struct preserves a named raster interface slot across shader baking.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
pub struct RasterVarying {
	pub name: String,
	pub format: String,
	pub location: u8,
	/// Mesh shaders emit per-primitive outputs after their per-vertex outputs.
	pub per_primitive: bool,
}

/// Tile pass metadata: [`Shader::stage`] `Tile` binds outputs as Metal color attachments; `Compute` fallback binds write-only storage images.
#[derive(
	Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize,
)]
pub struct TileInterface {
	/// Pixels along each edge of a tile.
	pub size: u32,
	/// The outputs in location order.
	pub outputs: Vec<TileOutput>,
	/// Per-argument Metal threadgroup memory bytes (16-byte aligned); empty when lowered to compute.
	pub threadgroup_memory: Vec<u32>,
}

impl TileInterface {
	/// The most outputs a tile shader can write, the color attachments one Metal render pass has.
	pub const MAX_OUTPUTS: usize = 8;
}

/// The `TileOutput` struct names one `output` declaration of a `Tile` shader, so a pass can bind an image to it by name.
#[derive(
	Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize,
)]
pub struct TileOutput {
	/// The output's BESL name.
	pub name: String,
	/// The output's location, which is its color attachment index on Metal.
	pub location: u32,
}

impl ShaderInterface {
	/// Checks that every fragment varying has a same-named output of the same type in the producer.
	pub(crate) fn validate_fragment_inputs(&self, producer: &Shader) -> Result<(), String> {
		for input in &self.varyings {
			if !producer.interface.varyings.iter().any(|output| {
				output.link_name() == input.link_name() && output.format == input.format && output.per_primitive == input.per_primitive
			}) {
				return Err(format!(
					"Fragment input '{}' of type '{}' has no matching output in the vertex or mesh stage. The most likely cause is a missing or incompatible producer output. Declare a matching output in the producer or change the fragment input.",
					input.name, input.format
				));
			}
		}
		Ok(())
	}

	/// Returns every binding of every set, the flat interface a backend without native per-layout sets consumes.
	pub fn bindings(&self) -> impl Iterator<Item = &Binding> {
		self.sets.iter().flat_map(|set| &set.bindings)
	}
}

impl RasterVarying {
	/// Returns the authored varying name, without the prefix BESL adds when flattening an interface.
	pub(crate) fn link_name(&self) -> &str {
		self.name.strip_prefix("_besl_interface_").unwrap_or(&self.name)
	}
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
pub enum ShaderArtifact {
	Spirv,
	Hlsl { entry_point: String },
	Msl { entry_point: String },
	Mtlb { entry_point: String },
	Dxil,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
pub struct Shader {
	/// Effective platform stage (`Tile` lowers to `Compute` without tile functions, while [`ShaderInterface::tile`] stays set).
	pub stage: ShaderTypes,
	pub interface: ShaderInterface,
	pub artifact: ShaderArtifact,
}

super::super::impl_direct_resource!(Shader, "Shader");

/// Uber shader assembled from stored materials; renderers compile [`Self::shader`] and draw materials whose key is in [`Self::keys`].
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
pub struct AssembledShader {
	/// The compiled shader.
	pub shader: Link<Shader>,
	/// The keys of the shader's arms, in ascending order.
	pub keys: Vec<u32>,
}

super::super::impl_direct_resource!(AssembledShader, "AssembledShader", references = assembled_shader_references);

/// Lists the compiled shader an assembled shader names.
fn assembled_shader_references(shader: &AssembledShader) -> Vec<&str> {
	vec![shader.shader.as_str()]
}

/// Specialization constant value from [`crate::shader::program::ProgramGenerator`]; floats store raw bits for exact equality/hashing.
#[derive(
	Clone,
	Copy,
	Debug,
	PartialEq,
	Eq,
	PartialOrd,
	Ord,
	Hash,
	serde::Serialize,
	serde::Deserialize,
	rkyv::Archive,
	rkyv::Serialize,
	rkyv::Deserialize,
)]
pub enum SpecializationValue {
	Bool(bool),
	U32(u32),
	/// The bits of an `f32`.
	F32(u32),
	/// The bits of each component of a `vec3f`.
	Vec3f([u32; 3]),
	/// The bits of each component of a `vec4f`.
	Vec4f([u32; 4]),
}

impl SpecializationValue {
	/// Packs 1, 3, or 4 floats as raw bits (`None` for other lengths).
	pub fn from_components(components: &[f32]) -> Option<Self> {
		Some(match *components {
			[x] => Self::F32(x.to_bits()),
			[x, y, z] => Self::Vec3f([x.to_bits(), y.to_bits(), z.to_bits()]),
			[x, y, z, w] => Self::Vec4f([x.to_bits(), y.to_bits(), z.to_bits(), w.to_bits()]),
			_ => return None,
		})
	}
}

/// ID-tagged specialization value from [`crate::shader::program::ProgramGenerator::specializations`].
#[derive(
	Clone,
	Copy,
	Debug,
	PartialEq,
	Eq,
	PartialOrd,
	Ord,
	Hash,
	serde::Serialize,
	serde::Deserialize,
	rkyv::Archive,
	rkyv::Serialize,
	rkyv::Deserialize,
)]
pub struct SpecializationConstant {
	/// The ID the shader declares the constant with. A vector takes this ID and the ones after it, one per component.
	pub id: u32,
	pub value: SpecializationValue,
}

/// AOT-compiled DXIL variants per specialization set for [`ShaderArtifact::Dxil`] shaders (at [`crate::asset::handler::implementations::shaders::bema::shader_variants_id`]; payload holds concatenated DXIL).
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
pub struct ShaderVariants {
	/// The variants, each with its constants sorted by ID.
	pub variants: Vec<ShaderVariant>,
}

super::super::impl_direct_resource!(ShaderVariants, "ShaderVariants");

/// Index at [`crate::asset::handler::implementations::shaders::bema::SHADER_VARIANTS`] listing shaders with DX12 [`ShaderVariants`] to avoid pointless requests.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
pub struct SpecializedShaders {
	/// The shaders, in ascending order of ID.
	pub shaders: Vec<Link<Shader>>,
}

super::super::impl_direct_resource!(SpecializedShaders, "SpecializedShaders");

/// One compiled DXIL specialization entry inside [`ShaderVariants`] (constants + payload slice).
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
pub struct ShaderVariant {
	/// The constants, sorted by ID.
	pub constants: Vec<SpecializationConstant>,
	/// The byte offset of the variant's DXIL in the payload.
	pub offset: u32,
	/// The byte size of the variant's DXIL.
	pub size: u32,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
pub struct RenderModel {
	/// The name of the model.
	pub name: String,
	/// The render pass of the model.
	pub pass: String,
}

#[derive(Clone, Debug, serde::Deserialize, serde::Serialize, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
pub enum ValueModel {
	Scalar(f32),
	Vector2([f32; 2]),
	Vector3([f32; 3]),
	Vector4([f32; 4]),
	/// The image to sample. It's a [`Link`], so a material doesn't wait for its images to bake.
	Image(Link<crate::resources::image::Image>),
}

#[derive(Clone, Debug, serde::Deserialize, serde::Serialize, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
pub struct ParameterModel {
	pub r#type: String,
	pub name: String,
	pub value: ValueModel,
	/// Whether the application can change the value at runtime; see [`VariantVariableModel::dynamic`].
	pub dynamic: bool,
}

#[derive(Debug, serde::Serialize)]
pub enum Property {
	Factor(ValueModel),
	Texture(String),
}
