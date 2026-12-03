use serde::Serialize;

use crate::{
	Reference, ReferenceModel, Solver, resource,
	resources::image::Image,
	resource::solver::SolveError,
	types::{AlphaMode, ShaderTypes},
};

#[derive(Debug, Serialize)]
pub struct Material {
	pub(crate) double_sided: bool,
	pub(crate) alpha_mode: AlphaMode,
	/// See [`Variant::displacement_bound`].
	pub(crate) displacement_bound: f32,

	pub shaders: Vec<Reference<Shader>>,

	/// The domain the material belongs to, such as `World` for the scene renderer or `UI` for the user interface. Only
	/// the renderer of that domain draws it.
	pub domain: String,

	pub parameters: Vec<Parameter>,

	/// The program the material's surface code is generated from, which the shaders a renderer assembles at the end of
	/// a bake, such as the masked passes' coverage shaders, read.
	pub program: MaterialProgram,
}

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
pub struct MaterialModel {
	pub(crate) double_sided: bool,
	pub(crate) alpha_mode: AlphaMode,
	/// See [`Variant::displacement_bound`].
	pub(crate) displacement_bound: f32,

	pub(crate) shaders: Vec<ReferenceModel<Shader>>,

	/// See [`Material::domain`].
	pub domain: String,

	pub parameters: Vec<ParameterModel>,

	/// See [`Material::program`].
	pub program: MaterialProgram,
}

/// The `MaterialProgram` struct keeps what a material's surface code is generated from: its BEMX graph and the
/// parameters the code binds.
///
/// A renderer that evaluates every material in shaders it assembles once all materials are baked, such as the
/// visibility pipeline's uber material evaluation, reads it back with [`MaterialProgram::graph`] and
/// [`MaterialProgram::parameters`] instead of loading a compiled shader.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
pub struct MaterialProgram {
	/// The graph, as JSON of [`crate::formats::bemx::Graph`].
	pub(crate) graph: String,
	/// The parameters the generated code binds, in the order the renderer binds them.
	pub(crate) parameters: Vec<ProgramParameter>,
	/// A hash of the graph and the parameters. Materials with equal identities generate the same code for equal static
	/// values, so a renderer can share one copy of it.
	pub identity: u64,
	/// Whether the graph reads the scene behind the surface, which only a blended material may. A renderer copies that
	/// scene only for the frames that draw such a material.
	pub reads_backdrop: bool,
	/// Whether the graph sets the surface's translucency, see [`crate::formats::bemx::Graph::is_translucent`]. A renderer
	/// evaluates such a material with code that lights its far side, apart from the materials that carry none.
	pub translucent: bool,
	/// Whether the graph sets the surface's displacement, see [`crate::bemx::Graph::displaces`]. A renderer moves the
	/// vertices of such a material before it draws them.
	pub displaces: bool,
}

/// The `ProgramParameter` struct declares one parameter of a [`MaterialProgram`], as a `.bema` variable declares it.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
pub(crate) struct ProgramParameter {
	pub(crate) name: String,
	/// `float`, `vec2f`, `vec3f`, `vec4f`, or `Texture2D`.
	pub(crate) data_type: String,
	pub(crate) dynamic: bool,
}

impl Material {
	pub fn shaders(&self) -> &[Reference<Shader>] {
		&self.shaders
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
		.map(|shader| shader.id().as_str())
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
		storage_backend: &'de dyn resource::DynReadStorageBackend,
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

			let resolved_shaders = super::super::solve_all(shaders, storage_backend).await?;
			let resolved_parameters = super::super::solve_all(parameters, storage_backend).await?;

			Ok(Reference::from_stored(
				gr,
				Material {
					double_sided,
					displacement_bound,
					alpha_mode,
					shaders: resolved_shaders,
					domain,
					parameters: resolved_parameters,
					program,
				},
				reader,
			))
		})
	}
}

// impl <'a, 'de> Solver<'de, RequestReference<'a, Material<'a>>> for ReferenceModel<MaterialModel> {
// 	async fn solve(self, storage_backend: &dyn StorageBackend) -> Result<RequestReference<'a, Material<'a>>, SolveError> {
// 		let (gr, reader) = storage_backend.read(&self.id).await.ok_or_else(|| SolveError::StorageError)?;
// 		let MaterialModel { double_sided, alpha_mode, shaders, model, parameters } = MaterialModel::deserialize(bson::Deserializer::new(gr.resource.clone().into())).map_err(|e| SolveError::DeserializationFailed(e.to_string()))?;

// 		Ok(RequestReference::new(Reference::new(&self.id, self.hash, gr.size, Material {
// 			double_sided,
// 			alpha_mode,
// 			shaders: try_join_all(shaders.into_iter().map(|s| s.solve(storage_backend))).await?,
// 			model,
// 			parameters: try_join_all(parameters.into_iter().map(|p| p.solve(storage_backend))).await?,
// 		}), reader))
// 	}
// }

#[derive(Debug, serde::Serialize)]
pub struct VariantVariable {
	pub name: String,
	pub r#type: String,
	pub value: Value,
	/// Whether the application can change the value at runtime. A dynamic value is the default the renderer starts
	/// from; a static one is compiled into the material's program.
	pub dynamic: bool,
}

#[derive(Debug, serde::Serialize, serde::Deserialize, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
pub struct VariantVariableModel {
	pub name: String,
	pub r#type: String,
	pub value: ValueModel,
	/// Whether the application can change the value at runtime; see [`VariantVariable::dynamic`].
	pub dynamic: bool,
}

impl<'de> Solver<'de, VariantVariable> for VariantVariableModel {
	fn solve(
		self,
		storage_backend: &'de dyn resource::DynReadStorageBackend,
	) -> crate::r#async::BoxedFuture<'de, Result<VariantVariable, SolveError>> {
		crate::r#async::future(async move {
			Ok(VariantVariable {
				name: self.name,
				r#type: self.r#type,
				value: match self.value {
					ValueModel::Scalar(scalar) => Value::Scalar(scalar),
					ValueModel::Vector2(vector) => Value::Vector2(vector),
					ValueModel::Vector3(vector) => Value::Vector3(vector),
					ValueModel::Vector4(vector) => Value::Vector4(vector),
					ValueModel::Image(image) => Value::Image(image.solve(storage_backend).await?),
				},
				dynamic: self.dynamic,
			})
		})
	}
}

#[derive(Debug, serde::Serialize)]
pub struct Variant {
	pub material: Reference<Material>,
	pub variables: Vec<VariantVariable>,
	/// How the material's `opacity` covers the surface, which the variant may change from its material's.
	pub alpha_mode: AlphaMode,
	/// Whether both faces of the surface are drawn, which the variant may change from its material's.
	pub double_sided: bool,
	/// The longest offset, in meters, that the material's displacement moves a vertex by, or zero for a material that
	/// doesn't displace. A renderer grows the bounds it culls the surface's instances by with it. The variant may
	/// change it from its material's.
	pub displacement_bound: f32,
}

#[derive(Debug, serde::Serialize, serde::Deserialize, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
pub struct VariantModel {
	pub material: ReferenceModel<MaterialModel>,
	pub variables: Vec<VariantVariableModel>,
	/// See [`Variant::alpha_mode`].
	pub alpha_mode: AlphaMode,
	/// See [`Variant::double_sided`].
	pub double_sided: bool,
	/// See [`Variant::displacement_bound`].
	pub displacement_bound: f32,
}

impl Variant {
	/// Returns the components of each static value the variant gives its material, in declaration order. They are the
	/// values a renderer that assembles its evaluation shaders keys the variant's code by, and they equal
	/// [`VariantModel::static_values`] of the stored variant.
	pub fn static_values(&self) -> impl Iterator<Item = &[f32]> {
		self.variable_values().flatten()
	}

	/// Returns, for each variable in declaration order, the components of its value when it is static, or `None` for
	/// a dynamic value or an image. A program generator reads it to list the variant's specialization constants, which
	/// are numbered by the variable's position; it equals [`VariantModel::variable_values`] of the stored variant.
	pub fn variable_values(&self) -> impl Iterator<Item = Option<&[f32]>> {
		self.variables.iter().map(|variable| {
			if variable.dynamic {
				return None;
			}
			match &variable.value {
				Value::Scalar(value) => Some(std::slice::from_ref(value)),
				Value::Vector2(value) => Some(value.as_slice()),
				Value::Vector3(value) => Some(value.as_slice()),
				Value::Vector4(value) => Some(value.as_slice()),
				Value::Image(_) => None,
			}
		})
	}
}

impl VariantModel {
	/// Returns the components of each static value the stored variant gives its material, in declaration order; see
	/// [`Variant::static_values`].
	pub fn static_values(&self) -> impl Iterator<Item = &[f32]> {
		self.variable_values().flatten()
	}

	/// Returns the components of each variable's value when it is static, by variable; see
	/// [`Variant::variable_values`].
	pub fn variable_values(&self) -> impl Iterator<Item = Option<&[f32]>> {
		self.variables.iter().map(|variable| {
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
}

impl crate::Resource for Variant {
	type Model = VariantModel;
}

impl crate::Model for VariantModel {
	fn get_class() -> &'static str {
		"Variant"
	}

	fn queryable_properties(&self, id: &str) -> Vec<crate::QueryableProperty> {
		let material = crate::from_slice::<MaterialModel>(&self.material.resource).ok();
		variant_queryable_properties(
			id,
			material.as_ref().map(|material| material.domain.as_str()),
			self.alpha_mode,
		)
	}

	/// Lists the variant's material, then the images its variables name.
	fn references(&self) -> Vec<&str> {
		std::iter::once(self.material.id().as_str())
			.chain(self.variables.iter().filter_map(|variable| image_reference(&variable.value)))
			.collect()
	}
}

/// Indexes a variant by name, by the domain of its material, so each renderer can query its own materials, and by its
/// own alpha mode, so an assembled shader that evaluates one mode depends only on the variants of that mode.
fn variant_queryable_properties(id: &str, domain: Option<&str>, alpha_mode: AlphaMode) -> Vec<crate::QueryableProperty> {
	let property = |name: &str, value: &str| crate::QueryableProperty {
		name: name.to_string(),
		value: crate::QueryableValue::String(value.to_string()),
	};
	let mut properties = vec![property("name", id), property("alpha_mode", alpha_mode.query_value())];
	if let Some(domain) = domain {
		properties.push(property("domain", domain));
	}
	properties
}

impl crate::StoredModel for VariantModel {
	type Resource = Variant;

	fn solve_stored<'de>(
		gr: crate::SerializableResource,
		reader: crate::resource::resource_handler::MultiResourceReader,
		storage_backend: &'de dyn resource::DynReadStorageBackend,
	) -> crate::r#async::BoxedFuture<'de, Result<Reference<Variant>, SolveError>> {
		crate::r#async::future(async move {
			let VariantModel {
				material,
				variables,
				alpha_mode,
				double_sided,
				displacement_bound,
			} = crate::from_slice(&gr.resource).map_err(|e| SolveError::DeserializationFailed(e.to_string()))?;

			let material = material.solve(storage_backend).await?;
			let resolved_variables = super::super::solve_all(variables, storage_backend).await?;

			Ok(Reference::from_stored(
				gr,
				Variant {
					material,
					variables: resolved_variables,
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

/// The `SetInterface` struct preserves one descriptor set layout a shader declares, so the renderer can create a
/// descriptor set for it, bind resources to it by name, and share it between every shader whose `main` takes the same
/// layer.
///
/// `bindings` holds the whole layout, because the native set must look the same to every shader that shares it.
/// `used` records which bindings this shader can reach; only those are its resource accesses, and only those need a
/// resource before the shader runs. Compare layouts with [`Self::identity`].
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
pub struct SetInterface {
	/// The path of the layer that declares the set, or the shader's own name for the descriptors the shader declares
	/// itself. Diagnostics name the set with it.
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

	/// Returns a value that is equal for two layouts exactly when their bindings are equal: names, slots, kinds,
	/// counts, strides, and access.
	///
	/// A descriptor set created for one layout can be bound wherever a shader declares a layout of the same identity.
	/// The layout's name and the bindings a shader uses are not part of it, so a set built from a layer's source matches
	/// every shader baked from that source, and a shader baked from an older layer does not.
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

/// The `ShaderInterface` struct preserves what a baked shader needs from the renderer: its workgroup and the
/// descriptor set layouts it declares.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
pub struct ShaderInterface {
	/// Named vertex or mesh outputs and fragment inputs, excluding hardware built-ins.
	pub varyings: Vec<RasterVarying>,
	pub workgroup_size: Option<(u32, u32, u32)>,
	/// The descriptor set layouts the shader declares: one per layer with descriptors its `main` takes, in parameter
	/// order, then its own.
	pub sets: Vec<SetInterface>,
	/// The payload the shader passes through ray tracing: the one a closest-hit shader takes, or the one a ray
	/// generation shader's `invoke` calls pass. `None` for every other shader. Ray tracing pipeline assembly requires
	/// every shader of a pipeline to pass the same payload.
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

/// The `TileInterface` struct records what a render pass needs to run a `Tile` shader: the tile it runs on and the
/// outputs it writes.
///
/// A pass binds every output to an image of the outputs' extent. Where [`Shader::stage`] is `Tile`, the shader is a
/// Metal tile function whose outputs are the pass's color attachments, in location order, so their images need
/// render-target usage and never shader-write usage. Where it's `Compute`, the platform has no tile functions, and the
/// outputs are write-only storage images that bind by name.
#[derive(
	Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize,
)]
pub struct TileInterface {
	/// Pixels along each edge of a tile.
	pub size: u32,
	/// The outputs in location order.
	pub outputs: Vec<TileOutput>,
	/// The bytes a render pass reserves for each threadgroup argument of the Metal tile function, a multiple of 16
	/// each, in argument order. Empty where the shader runs as compute, whose workgroup storage needs no reservation.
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
					"Fragment input '{}' of type '{}' cannot link to '{}'. The most likely cause is a missing or incompatible producer output. Declare a matching output in the producer or change the fragment input.",
					input.name, input.format, producer.id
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
	pub id: String,
	/// The stage the platform artifact runs as. It's the stage the source declares in its `.besl.bead` file, except that
	/// a `Tile` shader runs as `Compute` on platforms without tile functions; [`ShaderInterface::tile`] is set either way.
	pub stage: ShaderTypes,
	pub interface: ShaderInterface,
	pub artifact: ShaderArtifact,
}

impl Shader {
	pub fn id(&self) -> &str {
		&self.id
	}
}

super::super::impl_direct_resource!(Shader, "Shader");

/// The `AssembledShader` struct is an evaluation shader a bake assembles from every material the store holds, with
/// the keys of the materials it evaluates.
///
/// A renderer that evaluates materials this way, such as the visibility pipeline's uber material evaluation,
/// requests it by the ID of its asset, compiles [`Self::shader`], and draws a material only once [`Self::keys`] holds
/// the key its program generator gives that material.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
pub struct AssembledShader {
	/// The ID of the compiled shader.
	pub shader: String,
	/// The keys of the shader's arms, in ascending order.
	pub keys: Vec<u32>,
}

super::super::impl_direct_resource!(AssembledShader, "AssembledShader", references = assembled_shader_references);

/// Lists the compiled shader an assembled shader names.
fn assembled_shader_references(shader: &AssembledShader) -> Vec<&str> {
	vec![shader.shader.as_str()]
}

/// The `SpecializationValue` enum is the value a renderer gives one specialization constant of a shader.
///
/// A [`crate::shader::program::ProgramGenerator`] returns these for each material variant, and
/// a renderer converts them to its graphics API's constants. Floats keep their bits, so two values are equal, ordered,
/// and hashed by exactly what a shader would read.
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
	/// Returns the float value of `components`, as wide as their count: one, three, or four components. Returns `None`
	/// for any other count.
	pub fn from_components(components: &[f32]) -> Option<Self> {
		Some(match *components {
			[x] => Self::F32(x.to_bits()),
			[x, y, z] => Self::Vec3f([x.to_bits(), y.to_bits(), z.to_bits()]),
			[x, y, z, w] => Self::Vec4f([x.to_bits(), y.to_bits(), z.to_bits(), w.to_bits()]),
			_ => return None,
		})
	}
}

/// The `SpecializationConstant` struct gives one specialization constant of a shader, named by its ID, a value.
///
/// A program generator lists the constants a material variant specializes each of its shaders with; see
/// [`crate::shader::program::ProgramGenerator::specializations`].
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

/// The `ShaderVariants` struct holds the DXIL of a shader once for each set of specialization constants a material
/// variant in the store gives it.
///
/// DX12 has no specialization constants, so a bake for DX12 compiles every set it gathers ahead of time. The renderer
/// requests it by [`crate::asset::handler::implementations::shaders::bema::shader_variants_id`] for a shader whose artifact is
/// [`ShaderArtifact::Dxil`], and hands the variants to the graphics API with the shader. Its payload is the DXIL of
/// every variant, one after another.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
pub struct ShaderVariants {
	/// The variants, each with its constants sorted by ID.
	pub variants: Vec<ShaderVariant>,
}

super::super::impl_direct_resource!(ShaderVariants, "ShaderVariants");

/// The `SpecializedShaders` struct lists the shaders a DX12 bake stored [`ShaderVariants`] for.
///
/// It is the resource [`crate::asset::handler::implementations::shaders::bema::SHADER_VARIANTS`] names. A renderer reads it to
/// learn whether a shader has variants before requesting them, so a shader no variant specializes costs no request.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
pub struct SpecializedShaders {
	/// The IDs of the shaders, in ascending order.
	pub shaders: Vec<String>,
}

super::super::impl_direct_resource!(SpecializedShaders, "SpecializedShaders");

/// The `ShaderVariant` struct is one compiled specialization of a shader in [`ShaderVariants`]: its constants and
/// where its DXIL sits in the payload.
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

#[derive(Debug, serde::Serialize)]
pub enum Value {
	Scalar(f32),
	Vector2([f32; 2]),
	Vector3([f32; 3]),
	Vector4([f32; 4]),
	Image(Reference<Image>),
}

#[derive(Clone, Debug, serde::Deserialize, serde::Serialize, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
pub enum ValueModel {
	Scalar(f32),
	Vector2([f32; 2]),
	Vector3([f32; 3]),
	Vector4([f32; 4]),
	Image(ReferenceModel<Image>),
}

#[derive(Debug, serde::Serialize)]
pub struct Parameter {
	pub r#type: String,
	pub name: String,
	pub value: Value,
	/// Whether the application can change the value at runtime; see [`VariantVariable::dynamic`].
	pub dynamic: bool,
}

#[derive(Clone, Debug, serde::Deserialize, serde::Serialize, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
pub struct ParameterModel {
	pub r#type: String,
	pub name: String,
	pub value: ValueModel,
	/// Whether the application can change the value at runtime; see [`VariantVariable::dynamic`].
	pub dynamic: bool,
}

impl<'de> Solver<'de, Parameter> for ParameterModel {
	fn solve(
		self,
		storage_backend: &'de dyn resource::DynReadStorageBackend,
	) -> crate::r#async::BoxedFuture<'de, Result<Parameter, SolveError>> {
		crate::r#async::future(async move {
			Ok(Parameter {
				r#type: self.r#type,
				name: self.name,
				value: match self.value {
					ValueModel::Scalar(scalar) => Value::Scalar(scalar),
					ValueModel::Vector2(vector) => Value::Vector2(vector),
					ValueModel::Vector3(vector) => Value::Vector3(vector),
					ValueModel::Vector4(vector) => Value::Vector4(vector),
					ValueModel::Image(image) => Value::Image(image.solve(storage_backend).await?),
				},
				dynamic: self.dynamic,
			})
		})
	}
}

#[derive(Debug, serde::Serialize)]
pub enum Property {
	Factor(Value),
	Texture(String),
}
