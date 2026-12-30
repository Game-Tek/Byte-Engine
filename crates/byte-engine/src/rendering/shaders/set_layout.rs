//! Descriptor set layouts the renderer shares with its shaders, and name-based binding of resources to them.
//!
//! A BESL layer, such as `Scene: layer { ... }` in a module file, is the single declaration of one descriptor set: the
//! shaders whose `main` takes the layer are baked against it, and each baked shader holds the layer's whole layout. The
//! renderer reads its [`SetLayout`] from one of those shaders: name the shader in a [`Layer`], or ask the published
//! pipeline with [`crate::rendering::PipelineManagerClient::layout`]. Resources are bound by the names the layer gives
//! them, so no slot number is repeated in Rust.

#![expect(
	clippy::disallowed_types,
	reason = "Not given one owner yet; see \"Give the remaining shared state one owner\" in todo.md"
)]

use std::sync::Arc;

use ghi::context::ContextCreate;
use ghi::submission::frame::Frame as _;
use resource_management::resources::shading::material::{Binding, BindingKind, SetInterface, TextureView};
use smallvec::SmallVec;
use utils::hash::HashMap;

/// The `SetLayout` struct describes one descriptor set the renderer shares with its shaders: the GHI layout sets are
/// created from, and the name each resource has in BESL.
///
/// Get it from [`SetLayouts::get`] for a [`Layer`] a pass declares, or from
/// [`crate::rendering::PipelineManagerClient::layout`] for a published pipeline. Next, create a set with [`Self::create_set`] and bind resources to it by name through [`Self::binder`]. Cloning is
/// cheap; clones are the same layout.
#[derive(Clone)]
pub struct SetLayout {
	interface: Arc<SetInterface>,
	layout: ghi::DescriptorSetLayout,
}

impl SetLayout {
	/// Builds the layout a baked shader declares.
	pub fn new(interface: &SetInterface) -> Self {
		// The signature makes the names part of the layout's identity, so a set built for one layer is rejected where
		// a shader was baked against another version of it.
		let layout = ghi::DescriptorSetLayout::new(&interface.layout, interface.bindings.iter().map(binding_to_descriptor))
			.with_signature(interface.identity());
		Self {
			interface: Arc::new(interface.clone()),
			layout,
		}
	}

	/// Returns each distinct layout of `sets` once, in first-seen order, with the bindings any of its copies uses
	/// marked as used.
	///
	/// A pipeline's stages each declare the layouts they list; this is the pipeline's view of them.
	pub fn merged<'a>(sets: impl IntoIterator<Item = &'a SetLayout>) -> Arc<[SetLayout]> {
		// A pipeline lists at most MAX_DESCRIPTOR_SETS layouts, so the linear scan over the merged list is a scan of at
		// most fifteen entries.
		let mut merged = Vec::<SetLayout>::new();
		for set in sets {
			match merged
				.iter_mut()
				.find(|existing| existing.layout.identity() == set.layout.identity())
			{
				Some(existing) if existing.interface.used | set.interface.used != existing.interface.used => {
					existing.interface = Arc::new(SetInterface {
						used: existing.interface.used | set.interface.used,
						..(*existing.interface).clone()
					});
				}
				Some(_) => {}
				None => merged.push(set.clone()),
			}
		}
		merged.into()
	}

	/// Returns the GHI layout, which descriptor sets are created from and shaders declare.
	pub fn layout(&self) -> &ghi::DescriptorSetLayout {
		&self.layout
	}

	/// Returns the layout's bindings, with the names BESL gives them.
	pub fn interface(&self) -> &SetInterface {
		&self.interface
	}

	/// Returns the binding BESL names `name`.
	///
	/// # Panics
	///
	/// Panics when the layout declares no such resource.
	pub fn binding(&self, name: &str) -> &Binding {
		self.interface.binding(name).unwrap_or_else(|| {
			panic!(
				"Descriptor set layout `{}` declares no resource named `{name}`. The most likely cause is that the name does not match a descriptor of the BESL layer.",
				self.interface.layout,
			)
		})
	}

	/// Returns the slot of the resource BESL names `name`.
	///
	/// # Panics
	///
	/// Panics when the layout declares no such resource.
	pub fn slot(&self, name: &str) -> ghi::ResourceSlot {
		ghi::ResourceSlot::new(self.binding(name).slot)
	}

	/// Creates an empty descriptor set for this layout. Next, write its resources through [`Self::binder`].
	pub fn create_set(&self, context: &mut impl ContextCreate, name: &str) -> ghi::DescriptorSetHandle {
		context.create_descriptor_set(Some(name), &self.layout)
	}

	/// Returns a binder that builds the writes of `set`, which must have been created from this layout.
	pub fn binder(&self, set: ghi::DescriptorSetHandle) -> SetBinder<'_> {
		SetBinder { layout: self, set }
	}
}

/// The `Layer` struct names a BESL layer and a baked shader whose interface declares it (used by offline bakers and
/// visibility layout reflection).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Layer {
	path: &'static str,
	shader: &'static str,
}

impl Layer {
	/// Names the layer at `path`, a path from the asset root such as
	/// `::byte_engine::rendering::visibility::layouts::scene::Scene`.
	///
	/// `shader` is the resource ID of a shader whose `main` takes the layer, such as `shaders/sprite.vertex.besl`. Any
	/// one does, since each holds the layer's whole layout. Pick one that is baked whenever the set is needed.
	pub const fn new(path: &'static str, shader: &'static str) -> Self {
		Self { path, shader }
	}

	/// Returns the layer's path from the asset root.
	pub const fn path(self) -> &'static str {
		self.path
	}

	/// Returns the resource ID of the shader the layout is read from.
	pub const fn shader(self) -> &'static str {
		self.shader
	}
}

impl AsRef<str> for Layer {
	fn as_ref(&self) -> &str {
		self.path
	}
}

/// The `SetLayouts` struct maps BESL layer paths to their [`SetLayout`]s, populated from compiled pipelines or
/// offline shader reads via `SetLayouts::read`.
#[derive(Default)]
pub struct SetLayouts(HashMap<&'static str, SetLayout>);

impl SetLayouts {
	/// Reads the layout of each of `layers` from its shader's stored interface, without the shader's code.
	///
	/// In development builds each shader is baked first when it is missing or stale, so the layouts match the shaders
	/// the pipelines compile. Fails when a shader can't be read or doesn't take its layer.
	pub(crate) async fn read(
		resources: &resource_management::ResourceManager,
		layers: impl IntoIterator<Item = Layer>,
	) -> Result<Self, String> {
		// Several layers often name one shader, which is read once.
		let mut shaders = HashMap::<&'static str, Vec<&'static str>>::default();
		for layer in layers {
			shaders.entry(layer.shader).or_default().push(layer.path);
		}
		// The requests run together, so a store without the shaders bakes them in parallel.
		let read = utils::r#async::try_join_all(shaders.into_iter().map(|(id, paths)| Self::read_shader(resources, id, paths)))
			.await?;
		let mut layouts = Self::default();
		read.into_iter().for_each(|shader| layouts.extend(shader));
		Ok(layouts)
	}

	/// Reads the layouts of the layers at `paths` from the stored interface of the shader `id`, as [`Self::read`] does.
	///
	/// Use it for a shader whose ID is only known at run time, such as one a bake assembled.
	pub(crate) async fn read_shader(
		resources: &resource_management::ResourceManager,
		id: &str,
		paths: impl IntoIterator<Item = &'static str>,
	) -> Result<Self, String> {
		use resource_management::{Reference, resources::shading::material::Shader};

		let shader: Reference<Shader> = resources.request(id).await.map_err(|error| {
			format!(
				"Descriptor set layouts could not be read from shader '{id}'. The most likely cause is a shader that failed to bake, or a store baked with other `render.` parameters. Fix the shader, or bake the resources again. Request error: {error}"
			)
		})?;
		let sets = &shader.resource().interface.sets;
		paths
			.into_iter()
			.map(|path| {
				let set = sets.iter().find(|set| set.layout == path).ok_or_else(|| {
					format!(
						"Shader '{id}' does not take layer `{path}`. The most likely cause is that the layer was removed from its `main`. Name a shader that takes the layer in the layer's `Layer`."
					)
				})?;
				Ok((path, SetLayout::new(set)))
			})
			.collect::<Result<_, String>>()
			.map(Self)
	}

	/// Returns the layout of `layer`.
	///
	/// # Panics
	///
	/// Panics when `layer` was not inserted or read.
	pub fn get(&self, layer: Layer) -> &SetLayout {
		self.0.get(layer.path).unwrap_or_else(|| {
			panic!(
				"Layer `{}` was not resolved. The most likely cause is that no compiled pipeline providing the layer was added to `SetLayouts`.",
				layer.path
			)
		})
	}

	/// Creates one set of `layer` named `name`, and writes the resources `writes` binds to it by BESL name.
	///
	/// Use it for a set whose resources are all known when it is created; keep the layout from [`Self::get`] instead
	/// when a later frame writes more of them. Next, bind the returned set when recording the pass.
	pub fn create_set<W: AsRef<[ghi::DescriptorWrite]>>(
		&self,
		context: &mut ghi::implementation::Context,
		layer: Layer,
		name: &str,
		writes: impl FnOnce(SetBinder<'_>) -> W,
	) -> ghi::DescriptorSetHandle {
		use ghi::context::Context as _;

		let layout = self.get(layer);
		let set = layout.create_set(context, name);
		context.write(writes(layout.binder(set)).as_ref());
		set
	}

	/// Inserts `layout` under `path`.
	pub(crate) fn insert(&mut self, path: &'static str, layout: SetLayout) {
		self.0.insert(path, layout);
	}

	/// Adds the layouts of `other`.
	pub(crate) fn extend(&mut self, other: Self) {
		self.0.extend(other.0);
	}
}

/// Reflects `layer`, a layer's path, from its module under the crate's `assets/rendering`, so a test checks host records
/// and layers against the source without baking a shader.
#[cfg(test)]
pub(crate) fn reflect(layer: impl AsRef<str>) -> SetLayout {
	let layer = layer.as_ref();
	let set = resource_management::shader::besl::evaluation::reflect_layer(layer, engine_module)
		.unwrap_or_else(|error| panic!("Expected layer `{layer}` to reflect: {error}"));
	SetLayout::new(&SetInterface::new(set, layer))
}

/// Returns the source of the engine module `file`, a path from the asset root, for tests that link modules without a
/// store.
#[cfg(test)]
pub(crate) fn engine_module(file: &str) -> Option<String> {
	let path = file.strip_prefix("byte_engine/")?;
	std::fs::read_to_string(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("assets").join(path)).ok()
}

/// The `SetBinder` struct builds the descriptor writes of one set by BESL resource name.
///
/// Get one from [`SetLayout::binder`], then pass its writes to `ghi::context::Context::write` or
/// `ghi::submission::frame::Frame::write`. Every method panics when the layout declares no resource of that name.
#[derive(Clone, Copy)]
pub struct SetBinder<'a> {
	layout: &'a SetLayout,
	set: ghi::DescriptorSetHandle,
}

impl SetBinder<'_> {
	/// Returns the set the writes target.
	pub fn set(&self) -> ghi::DescriptorSetHandle {
		self.set
	}

	/// Returns the slot of the resource named `name`, for the writes this binder has no method for.
	pub fn slot(&self, name: &str) -> ghi::ResourceSlot {
		self.layout.slot(name)
	}

	/// Returns the slot of `name` after checking its BESL [`BindingKind`] matches `expected`.
	fn checked_slot(
		&self,
		name: &str,
		method: &str,
		expected: impl FnOnce(BindingKind) -> bool,
	) -> ghi::ResourceSlot {
		let binding = self.layout.binding(name);
		if !expected(binding.kind) {
			let suggestion = match binding.kind {
				BindingKind::StorageBuffer => "Call `SetBinder::buffer` instead.",
				BindingKind::StorageImage { .. } | BindingKind::InputAttachment { .. } => {
					"Call `SetBinder::image` (or `image_element`/`image_mip`) instead."
				}
				BindingKind::SampledImage { .. } => {
					"Call `SetBinder::image` or `SetBinder::texture` instead."
				}
				BindingKind::CombinedImageSampler { sampler: Some(_), .. } => {
					"Call `SetBinder::texture` (or `texture_element`/`texture_with_frame`) instead."
				}
				BindingKind::CombinedImageSampler { sampler: None, .. } => {
					"Call `SetBinder::sampled` (or `sampled_element`/`sampled_with_frame`) instead, or declare a fixed sampler in the BESL descriptor."
				}
				BindingKind::AccelerationStructure => {
					"Write the acceleration structure using `SetBinder::slot` instead."
				}
			};
			panic!(
				"Descriptor binding `{name}` in layout `{}` cannot be written with `SetBinder::{method}` (declared as `{:?}`). The most likely cause is a mismatch between the BESL descriptor declaration and the Rust binder call. {suggestion}",
				self.layout.interface.layout, binding.kind,
			);
		}
		ghi::ResourceSlot::new(binding.slot)
	}

	/// Binds a buffer.
	pub fn buffer(&self, name: &str, buffer: impl Into<ghi::BaseBufferHandle>) -> ghi::DescriptorWrite {
		let slot = self.checked_slot(name, "buffer", |kind| matches!(kind, BindingKind::StorageBuffer));
		ghi::DescriptorWrite::buffer(self.set, slot, buffer.into())
	}

	/// Binds a storage image a shader loads or stores.
	pub fn image(&self, name: &str, image: impl Into<ghi::BaseImageHandle>) -> ghi::DescriptorWrite {
		let slot = self.checked_slot(name, "image", |kind| {
			matches!(
				kind,
				BindingKind::StorageImage { .. }
					| BindingKind::SampledImage { .. }
					| BindingKind::InputAttachment { .. }
			)
		});
		ghi::DescriptorWrite::image(self.set, slot, image, ghi::Layouts::General)
	}

	/// Binds one element of an arrayed storage image, such as a debug target pool slot.
	pub fn image_element(&self, name: &str, image: impl Into<ghi::BaseImageHandle>, index: u32) -> ghi::DescriptorWrite {
		let slot = self.checked_slot(name, "image_element", |kind| {
			matches!(kind, BindingKind::StorageImage { .. } | BindingKind::SampledImage { .. })
		});
		ghi::DescriptorWrite::image(self.set, slot, image, ghi::Layouts::General).with_array_element(index)
	}

	/// Binds `images` to the first elements of an arrayed storage image, such as a sink's debug target pool.
	pub fn image_elements<'b>(
		&'b self,
		name: &'b str,
		images: &'b [ghi::BaseImageHandle],
	) -> impl Iterator<Item = ghi::DescriptorWrite> + 'b {
		(0..)
			.zip(images)
			.map(move |(index, image)| self.image_element(name, *image, index))
	}

	/// Binds one mip of a storage image.
	pub fn image_mip(&self, name: &str, image: impl Into<ghi::BaseImageHandle>, mip_level: u32) -> ghi::DescriptorWrite {
		let slot = self.checked_slot(name, "image_mip", |kind| {
			matches!(kind, BindingKind::StorageImage { .. } | BindingKind::SampledImage { .. })
		});
		ghi::DescriptorWrite::image_mip(self.set, slot, image, ghi::Layouts::General, mip_level)
	}

	/// Binds a texture whose sampler the shader fixes with a BESL `sampler` declaration, so the set takes only the image.
	pub fn texture(&self, name: &str, image: impl Into<ghi::BaseImageHandle>) -> ghi::DescriptorWrite {
		let slot = self.checked_slot(name, "texture", |kind| {
			matches!(
				kind,
				BindingKind::CombinedImageSampler { sampler: Some(_), .. } | BindingKind::SampledImage { .. }
			)
		});
		ghi::DescriptorWrite::image(self.set, slot, image, ghi::Layouts::Read)
	}

	/// Binds the copy of a per-frame texture whose sampler the shader fixes that belongs to a relative frame, such as
	/// `-1` for the previous frame.
	pub fn texture_with_frame(&self, name: &str, image: ghi::ImageHandle, frame_offset: i32) -> ghi::DescriptorWrite {
		let slot = self.checked_slot(name, "texture_with_frame", |kind| {
			matches!(
				kind,
				BindingKind::CombinedImageSampler { sampler: Some(_), .. } | BindingKind::SampledImage { .. }
			)
		});
		ghi::DescriptorWrite::image(self.set, slot, image, ghi::Layouts::Read).with_frame_offset(frame_offset)
	}

	/// Binds one element of a texture array whose sampler the shader fixes, so the set takes only the image.
	pub fn texture_element(&self, name: &str, image: impl Into<ghi::BaseImageHandle>, index: u32) -> ghi::DescriptorWrite {
		let slot = self.checked_slot(name, "texture_element", |kind| {
			matches!(
				kind,
				BindingKind::CombinedImageSampler { sampler: Some(_), .. } | BindingKind::SampledImage { .. }
			)
		});
		ghi::DescriptorWrite::image(self.set, slot, image, ghi::Layouts::Read).with_array_element(index)
	}

	/// Binds a texture a shader samples through `sampler`.
	pub fn sampled(
		&self,
		name: &str,
		image: impl Into<ghi::BaseImageHandle>,
		sampler: ghi::SamplerHandle,
	) -> ghi::DescriptorWrite {
		let slot = self.checked_slot(name, "sampled", |kind| {
			matches!(kind, BindingKind::CombinedImageSampler { sampler: None, .. })
		});
		ghi::DescriptorWrite::combined_image_sampler(self.set, slot, image, sampler, ghi::Layouts::Read)
	}

	/// Binds the copy of a per-frame texture that belongs to a relative frame, such as `-1` for the previous frame.
	pub fn sampled_with_frame(
		&self,
		name: &str,
		image: ghi::ImageHandle,
		sampler: ghi::SamplerHandle,
		frame_offset: i32,
	) -> ghi::DescriptorWrite {
		let slot = self.checked_slot(name, "sampled_with_frame", |kind| {
			matches!(kind, BindingKind::CombinedImageSampler { sampler: None, .. })
		});
		ghi::DescriptorWrite::combined_image_sampler(self.set, slot, image, sampler, ghi::Layouts::Read)
			.with_frame_offset(frame_offset)
	}

	/// Binds one element of a texture array.
	pub fn sampled_element(
		&self,
		name: &str,
		image: impl Into<ghi::BaseImageHandle>,
		sampler: ghi::SamplerHandle,
		index: u32,
	) -> ghi::DescriptorWrite {
		let slot = self.checked_slot(name, "sampled_element", |kind| {
			matches!(kind, BindingKind::CombinedImageSampler { sampler: None, .. })
		});
		ghi::DescriptorWrite::combined_image_sampler_array(self.set, slot, image, sampler, ghi::Layouts::Read, index)
	}
}

/// Converts one persisted binding into the GHI resource a layout declares for it.
fn binding_to_descriptor(binding: &Binding) -> ghi::ShaderResourceDescriptor {
	let mut access = ghi::AccessPolicies::empty();
	access.set(ghi::AccessPolicies::READ, binding.read);
	access.set(ghi::AccessPolicies::WRITE, binding.write);
	let descriptor =
		|kind| ghi::ShaderResourceDescriptor::new(ghi::ResourceSlot::new(binding.slot), kind, binding.count, access);
	match binding.kind {
		BindingKind::StorageBuffer => descriptor(ghi::ResourceKind::StorageBuffer).buffer_stride(
			binding
				.buffer_stride
				.expect("Missing persisted storage-buffer stride. The most likely cause is a stale shader interface resource.")
				.get(),
		),
		BindingKind::CombinedImageSampler { view, sampler } => {
			let view = match view {
				TextureView::Texture2D => ghi::TextureViewTypes::Texture2D,
				TextureView::Texture2DArray => ghi::TextureViewTypes::Texture2DArray,
				TextureView::TextureCube => ghi::TextureViewTypes::TextureCube,
				TextureView::TextureCubeArray => ghi::TextureViewTypes::TextureCubeArray,
				TextureView::Texture3D => ghi::TextureViewTypes::Texture3D,
			};
			match sampler {
				// The shader fixes the sampler, so the set holds only the image. Bind it with `SetBinder::texture`.
				Some(_) => descriptor(ghi::ResourceKind::SampledImage).texture_view_type(view),
				None => descriptor(ghi::ResourceKind::CombinedImageSampler).texture_view_type(view),
			}
		}
		BindingKind::StorageImage { shape } => descriptor(ghi::ResourceKind::StorageImage).texture_view_type(image_view(shape)),
		BindingKind::SampledImage { shape } => descriptor(ghi::ResourceKind::SampledImage).texture_view_type(image_view(shape)),
		BindingKind::AccelerationStructure => descriptor(ghi::ResourceKind::AccelerationStructure),
		BindingKind::InputAttachment { .. } => descriptor(ghi::ResourceKind::InputAttachment),
	}
}

/// Returns the view a storage or sampled image binding reads its image through: a 2D view, one 2D-array view of
/// every layer for a `StorageImageArray`, or a 3D view for a `StorageImage3D`.
const fn image_view(shape: besl::ImageShape) -> ghi::TextureViewTypes {
	match shape {
		besl::ImageShape::Flat => ghi::TextureViewTypes::Texture2D,
		besl::ImageShape::Layered => ghi::TextureViewTypes::Texture2DArray,
		besl::ImageShape::Volume => ghi::TextureViewTypes::Texture3D,
	}
}

/// The most descriptor sets [`create_sets`] makes for one pipeline: the shader's own and the layers its `main` takes.
pub const MAX_PIPELINE_SETS: usize = 4;

/// The `PipelineSets` struct holds the descriptor sets [`create_sets`] made for one pipeline, to bind when the
/// pipeline is recorded. A fixed capacity keeps it copyable into render commands.
#[derive(Clone, Copy, Default)]
pub struct PipelineSets {
	/// The set of each layout the pipeline uses, filled from the front.
	sets: [Option<ghi::DescriptorSetHandle>; MAX_PIPELINE_SETS],
}

impl PipelineSets {
	/// Returns the sets to pass to `bind_descriptor_sets`.
	pub fn handles(&self) -> SmallVec<[ghi::DescriptorSetHandle; MAX_PIPELINE_SETS]> {
		self.sets.iter().flatten().copied().collect()
	}
}

/// Creates the descriptor sets a published pipeline reads, one per layout its shaders use, and binds `resources` to
/// them by BESL name.
///
/// Use it for sets whose layout is only known once the pipeline is published, such as a shader's own descriptors.
/// `sets` are the pipeline's layouts and `name` labels the created sets. Every binding the pipeline reaches must take
/// exactly one resource of its kind; a binding it does not reach may be left out. Next, bind
/// [`PipelineSets::handles`] after the pipeline.
pub fn create_sets(
	frame: &mut ghi::implementation::Frame,
	name: &str,
	sets: &[SetLayout],
	resources: &[Resource],
) -> Result<PipelineSets, String> {
	validate_binding_schema(sets)?;
	validate_resources(sets, resources)?;

	let mut pipeline_sets = PipelineSets::default();
	let mut writes = SmallVec::<[ghi::DescriptorWrite; 8]>::new();
	// A layout the pipeline reaches no binding of needs no set.
	for (index, set) in sets.iter().filter(|set| set.interface().used != 0).enumerate() {
		let Some(slot) = pipeline_sets.sets.get_mut(index) else {
			return Err(
				"Too many descriptor sets. The most likely cause is that the shader's `main` takes more layers with descriptors than one pipeline binds by name."
					.to_string(),
			);
		};
		let descriptor_set = set.create_set(frame, name);
		*slot = Some(descriptor_set);
		for binding in &set.interface().bindings {
			// A binding the pipeline does not reach may be left without a resource.
			//
			// The lookup scans the pipeline's own resources, at most MAX_LAYOUT_RESOURCES, and a set is created once per
			// pipeline publish, not per frame.
			if let Some(resource) = resources.iter().find(|resource| resource.name() == binding.name) {
				resource.descriptor_writes(descriptor_set, ghi::ResourceSlot::new(binding.slot), &mut writes);
			}
		}
	}
	frame.write(&writes);

	Ok(pipeline_sets)
}

/// The most elements [`Resource::image_array`] binds, which is the most debug targets a sink's pool holds.
pub const MAX_IMAGE_ARRAY_ELEMENTS: usize = 15;

/// The faces of a cube image, in the native order (+X, −X, +Y, −Y, +Z, −Z), and the layers a [`Resource::cube_mip`]
/// binding selects from.
pub const CUBE_FACES: u32 = 6;

/// The `Resource` enum names one concrete resource for a BESL binding, for [`create_sets`] to bind by name.
#[derive(Clone)]
pub enum Resource {
	Buffer(&'static str, ghi::BaseBufferHandle),
	Image(&'static str, ghi::ImageOrSwapchain),
	/// One mip of every face of a cube, through one 2D-array view; see [`Resource::cube_mip`].
	CubeMip(&'static str, ghi::BaseImageHandle, u32),
	/// The first `count` images of an arrayed storage-image binding, element by element.
	ImageArray(&'static str, Box<[Option<ghi::BaseImageHandle>; MAX_IMAGE_ARRAY_ELEMENTS]>),
	CombinedImageSampler(&'static str, ghi::BaseImageHandle, ghi::SamplerHandle, ghi::Layouts),
	/// The previous frame's copy of a per-frame image, such as a history target, with its sampler; see
	/// [`Resource::previous_frame`].
	PreviousFrame(&'static str, ghi::BaseImageHandle, ghi::SamplerHandle),
}

impl Resource {
	pub fn buffer(name: &'static str, buffer: impl Into<ghi::BaseBufferHandle>) -> Self {
		Self::Buffer(name, buffer.into())
	}

	/// Binds a storage-image destination without exposing whether it is an image or swapchain.
	pub fn image(name: &'static str, image: impl Into<ghi::ImageOrSwapchain>) -> Self {
		Self::Image(name, image.into())
	}

	/// Binds mip `mip_level` of every face of the cube `image` to a `StorageImageArray` binding, so one dispatch fills
	/// a level of every face, picking the face as the layer `name[thread_layer]`. Every backend binds it as one
	/// 2D-array view, which D3D12 needs: it has no 2D view of a single array layer.
	pub fn cube_mip(name: &'static str, image: impl Into<ghi::BaseImageHandle>, mip_level: u32) -> Self {
		Self::CubeMip(name, image.into(), mip_level)
	}

	/// Binds `images` to the first elements of an arrayed storage-image binding, such as the debug target pool a
	/// shader declares as `debug_view_targets`. Elements past them stay unbound, so the shader must not index them.
	///
	/// # Panics
	///
	/// Panics with more than [`MAX_IMAGE_ARRAY_ELEMENTS`] images.
	pub fn image_array(name: &'static str, images: &[ghi::BaseImageHandle]) -> Self {
		assert!(
			images.len() <= MAX_IMAGE_ARRAY_ELEMENTS,
			"Image array binding `{name}` has {} images. The most likely cause is a debug target pool larger than the {MAX_IMAGE_ARRAY_ELEMENTS} slots a shader declares.",
			images.len()
		);
		let mut elements = [None; MAX_IMAGE_ARRAY_ELEMENTS];
		for (element, image) in elements.iter_mut().zip(images) {
			*element = Some(*image);
		}
		Self::ImageArray(name, Box::new(elements))
	}

	pub fn combined_image_sampler(
		name: &'static str,
		image: impl Into<ghi::BaseImageHandle>,
		sampler: ghi::SamplerHandle,
		layout: ghi::Layouts,
	) -> Self {
		Self::CombinedImageSampler(name, image.into(), sampler, layout)
	}

	/// Binds the previous frame's copy of `image`, which needs a copy per frame in flight, such as a target from
	/// `crate::rendering::render_pass::RenderPassBuilder::create_history_target`, sampled through `sampler`. Temporal
	/// passes read what they or an earlier pass wrote one frame before.
	pub fn previous_frame(name: &'static str, image: impl Into<ghi::BaseImageHandle>, sampler: ghi::SamplerHandle) -> Self {
		Self::PreviousFrame(name, image.into(), sampler)
	}

	fn name(&self) -> &str {
		match self {
			Self::Buffer(name, ..)
			| Self::Image(name, ..)
			| Self::CubeMip(name, ..)
			| Self::ImageArray(name, ..)
			| Self::CombinedImageSampler(name, ..)
			| Self::PreviousFrame(name, ..) => name,
		}
	}

	/// Whether this resource can be bound to a binding of `kind` with `count` elements: an image array only to an
	/// arrayed storage image it fits in, and a single resource only to a binding of one element.
	fn matches(&self, kind: BindingKind, count: u32) -> bool {
		match (kind, self) {
			(BindingKind::StorageImage { shape: besl::ImageShape::Flat } | BindingKind::SampledImage { shape: besl::ImageShape::Flat }, Self::ImageArray(_, images)) => {
				count > 1 && images.iter().flatten().count() <= count as usize
			}
			// A storage image the shader only reads binds as a sampled image. A cube's mip binds every face through one
			// `StorageImageArray`.
			(BindingKind::StorageImage { shape: besl::ImageShape::Layered } | BindingKind::SampledImage { shape: besl::ImageShape::Layered }, Self::CubeMip(..)) => count == 1,
			(BindingKind::StorageBuffer, Self::Buffer(..))
			// A texture whose sampler the shader fixes binds only its image. A volume binds the one 3D image.
			| (
				BindingKind::StorageImage { shape: besl::ImageShape::Flat | besl::ImageShape::Volume }
				| BindingKind::SampledImage { shape: besl::ImageShape::Flat | besl::ImageShape::Volume }
				| BindingKind::CombinedImageSampler { sampler: Some(_), .. },
				Self::Image(..),
			)
			| (
				BindingKind::CombinedImageSampler { sampler: None, .. },
				Self::CombinedImageSampler(..) | Self::PreviousFrame(..),
			) => count == 1,
			_ => false,
		}
	}

	/// Adds the writes that bind this resource to `slot` of `set`: one per bound array element.
	fn descriptor_writes(
		&self,
		set: ghi::DescriptorSetHandle,
		slot: ghi::ResourceSlot,
		writes: &mut SmallVec<[ghi::DescriptorWrite; 8]>,
	) {
		match self {
			Self::Buffer(_, buffer) => {
				writes.push(ghi::DescriptorWrite::buffer(set, slot, *buffer));
			}
			Self::Image(_, ghi::ImageOrSwapchain::Image(image)) => {
				writes.push(ghi::DescriptorWrite::image(set, slot, *image, ghi::Layouts::General));
			}
			Self::Image(_, ghi::ImageOrSwapchain::Swapchain(swapchain)) => {
				writes.push(ghi::DescriptorWrite::swapchain(set, slot, *swapchain));
			}
			// One 2D-array view holds the mip of every face, which the shader selects as `name[face]`.
			Self::CubeMip(_, image, mip_level) => {
				writes.push(ghi::DescriptorWrite::image_mip(
					set,
					slot,
					*image,
					ghi::Layouts::General,
					*mip_level,
				));
			}
			Self::ImageArray(_, images) => {
				for (element, image) in images.iter().enumerate() {
					if let Some(image) = image {
						writes.push(
							ghi::DescriptorWrite::image(set, slot, *image, ghi::Layouts::General)
								.with_array_element(element as u32),
						);
					}
				}
			}
			Self::CombinedImageSampler(_, image, sampler, layout) => {
				writes.push(ghi::DescriptorWrite::combined_image_sampler(
					set, slot, *image, *sampler, *layout,
				));
			}
			Self::PreviousFrame(_, image, sampler) => {
				writes.push(
					ghi::DescriptorWrite::combined_image_sampler(set, slot, *image, *sampler, ghi::Layouts::Read)
						.with_frame_offset(-1),
				);
			}
		}
	}
}

/// Returns the bindings the shader reaches, across every descriptor set layout it declares.
fn used_bindings(sets: &[SetLayout]) -> impl Iterator<Item = &Binding> {
	sets.iter().flat_map(|set| {
		let interface = set.interface();
		interface
			.bindings
			.iter()
			.enumerate()
			.filter(|(index, _)| interface.is_used(*index))
			.map(|(_, binding)| binding)
	})
}

/// Returns every binding the shader's layouts declare, whether or not the shader reaches it.
fn declared_bindings(sets: &[SetLayout]) -> impl Iterator<Item = &Binding> {
	sets.iter().flat_map(|set| &set.interface().bindings)
}

fn validate_binding_schema(sets: &[SetLayout]) -> Result<(), &'static str> {
	for binding in used_bindings(sets) {
		// Only images without a sampler come arrayed, through [`Resource::image_array`].
		if binding.count != 1
			&& !matches!(
				binding.kind,
				BindingKind::StorageImage {
					shape: besl::ImageShape::Flat
				} | BindingKind::SampledImage {
					shape: besl::ImageShape::Flat
				}
			) {
			return Err(
				"Descriptor arrays are unsupported in simple compute passes. The most likely cause is that the BESL shader requires multiple resources for one binding.",
			);
		}
		if !binding.read && !binding.write {
			return Err(
				"Inaccessible binding in simple compute pass. The most likely cause is that a BESL binding declares neither read nor write access.",
			);
		}
		if matches!(binding.kind, BindingKind::CombinedImageSampler { .. }) && (!binding.read || binding.write) {
			return Err(
				"Sampled texture access is invalid in a simple compute pass. The most likely cause is that a combined image sampler was declared writable.",
			);
		}
	}
	for (index, binding) in declared_bindings(sets).enumerate() {
		if declared_bindings(sets)
			.take(index)
			.any(|previous| previous.name == binding.name)
		{
			return Err("Duplicate BESL binding name. The most likely cause is that two descriptor slots use the same symbol.");
		}
	}
	Ok(())
}

/// Checks the named resources against the pipeline's layouts: every binding the shader reaches takes exactly one
/// resource of its kind, and every resource names a binding one of the layouts declares.
///
/// A binding the shader does not reach may be left without a resource, which lets shaders that share a layer
/// bind only what each one reads.
fn validate_resources(sets: &[SetLayout], resources: &[Resource]) -> Result<(), String> {
	if let Some(resource) = resources
		.iter()
		.find(|resource| !declared_bindings(sets).any(|binding| binding.name == resource.name()))
	{
		return Err(format!(
			"Unknown compute resource `{}`. The most likely cause is that the resource name does not match a BESL binding of the shader or of a layer its `main` takes.",
			resource.name()
		));
	}
	for binding in declared_bindings(sets) {
		let mut matches = resources.iter().filter(|resource| resource.name() == binding.name);
		let Some(resource) = matches.next() else {
			if used_bindings(sets).any(|used| used.name == binding.name) {
				return Err(format!(
					"Missing compute resource `{}`. The most likely cause is that the caller did not bind every BESL descriptor the shader reaches.",
					binding.name
				));
			}
			continue;
		};
		if matches.next().is_some() {
			return Err(format!(
				"Duplicate compute resource `{}`. The most likely cause is that the same BESL symbol was bound twice.",
				binding.name
			));
		}
		if !resource.matches(binding.kind, binding.count) {
			return Err(format!(
				"Compute resource `{}` has the wrong type. The most likely cause is that an image, sampler, or buffer was bound to an incompatible BESL binding.",
				binding.name
			));
		}
	}
	Ok(())
}

#[cfg(test)]
mod tests {
	use resource_management::resources::shading::material::{Binding, BindingKind, SetInterface, TextureView};

	use super::{Resource, SetLayout, validate_binding_schema, validate_resources};

	/// Builds the layouts of a shader that reaches every binding of its one layout.
	fn layouts(bindings: &[Binding]) -> [SetLayout; 1] {
		[SetLayout::new(&SetInterface::with_bindings("test.besl", bindings.to_vec()))]
	}

	fn binding(name: &str, kind: BindingKind, slot: u32, read: bool, write: bool) -> Binding {
		Binding {
			name: name.to_string(),
			kind,
			count: 1,
			slot,
			buffer_stride: matches!(kind, BindingKind::StorageBuffer).then_some(std::num::NonZeroU32::new(4).unwrap()),
			read,
			write,
		}
	}

	/// An arrayed storage image takes an image array that fits it, and nothing else; a single binding takes no array.
	#[test]
	fn image_arrays_bind_only_arrayed_storage_images_they_fit() {
		let mut device = ghi::debug::Device::new();
		let image: ghi::BaseImageHandle = device
			.build_image(
				ghi::resources::image::Builder::new(ghi::Formats::RGBA16F, ghi::Uses::Storage).copies(ghi::Copies::PerFrame),
			)
			.into();
		let array = Resource::image_array("pool", &[image, image]);
		let single = Resource::image("pool", image);

		assert!(array.matches(
			BindingKind::StorageImage {
				shape: besl::ImageShape::Flat
			},
			15
		));
		assert!(array.matches(
			BindingKind::StorageImage {
				shape: besl::ImageShape::Flat
			},
			2
		));
		assert!(!array.matches(
			BindingKind::StorageImage {
				shape: besl::ImageShape::Flat
			},
			1
		));
		assert!(!single.matches(
			BindingKind::StorageImage {
				shape: besl::ImageShape::Flat
			},
			15
		));
		assert!(single.matches(
			BindingKind::StorageImage {
				shape: besl::ImageShape::Flat
			},
			1
		));
		assert!(!array.matches(BindingKind::StorageBuffer, 15));

		let arrayed = layouts(&[Binding {
			count: 15,
			..binding(
				"pool",
				BindingKind::StorageImage {
					shape: besl::ImageShape::Flat,
				},
				0,
				false,
				true,
			)
		}]);
		assert!(validate_binding_schema(&arrayed).is_ok());
		assert!(validate_resources(&arrayed, &[array]).is_ok());
		assert!(validate_resources(&arrayed, &[single]).is_err());
	}

	/// A cube's mip binds every face through one `StorageImageArray` binding, never through a 2D one or an array of
	/// per-face images.
	#[test]
	fn cube_mips_bind_only_layered_storage_images() {
		let mut device = ghi::debug::Device::new();
		let image: ghi::BaseImageHandle = device
			.build_image(
				ghi::resources::image::Builder::new(ghi::Formats::RGBA16F, ghi::Uses::Storage).copies(ghi::Copies::PerFrame),
			)
			.into();
		let layered = layouts(&[binding(
			"faces",
			BindingKind::StorageImage {
				shape: besl::ImageShape::Layered,
			},
			0,
			false,
			true,
		)]);
		let flat = layouts(&[binding(
			"faces",
			BindingKind::StorageImage {
				shape: besl::ImageShape::Flat,
			},
			0,
			false,
			true,
		)]);
		let per_face = layouts(&[Binding {
			count: super::CUBE_FACES,
			..binding(
				"faces",
				BindingKind::StorageImage {
					shape: besl::ImageShape::Flat,
				},
				0,
				false,
				true,
			)
		}]);

		assert!(validate_resources(&layered, &[Resource::cube_mip("faces", image, 1)]).is_ok());
		assert!(validate_resources(&flat, &[Resource::cube_mip("faces", image, 1)]).is_err());
		assert!(validate_resources(&per_face, &[Resource::cube_mip("faces", image, 1)]).is_err());
		assert!(validate_resources(&layered, &[Resource::image("faces", image)]).is_err());
	}

	#[test]
	fn named_resources_validate_complete_type_safe_order_independent_sets() {
		let bindings = [
			binding("parameters", BindingKind::StorageBuffer, 0, true, false),
			binding(
				"source",
				BindingKind::CombinedImageSampler {
					view: TextureView::Texture2D,
					sampler: None,
				},
				1,
				true,
				false,
			),
			binding(
				"result",
				BindingKind::StorageImage {
					shape: besl::ImageShape::Flat,
				},
				2,
				false,
				true,
			),
		];
		let mut device = ghi::debug::Device::new();
		let buffer = device.build_buffer(ghi::resources::buffer::Builder::new(ghi::Uses::Storage));
		let image = device.build_image(
			ghi::resources::image::Builder::new(ghi::Formats::RGBA16F, ghi::Uses::Image | ghi::Uses::Storage)
				.copies(ghi::Copies::PerFrame),
		);
		let sampler = device.build_sampler(ghi::resources::sampler::Builder::new());
		let resources = [
			Resource::image("result", image),
			Resource::buffer("parameters", buffer),
			Resource::combined_image_sampler("source", image, sampler, ghi::Layouts::Read),
		];
		validate_resources(&layouts(&bindings), &resources).expect("complete resources should validate");

		assert!(bindings[0].read && !bindings[0].write);
		let mut array = bindings[0].clone();
		array.count = 2;

		assert!(validate_binding_schema(&layouts(&[array])).is_err());
		let mut writable_sampler = bindings[1].clone();
		writable_sampler.slot = 0;
		writable_sampler.write = true;

		assert!(validate_binding_schema(&layouts(&[writable_sampler])).is_err());
		assert!(
			validate_resources(&layouts(&bindings), &resources[..2])
				.expect_err("Expected a missing resource")
				.starts_with("Missing compute resource `source`.")
		);
		let duplicate = [
			resources[0].clone(),
			resources[1].clone(),
			resources[2].clone(),
			resources[2].clone(),
		];

		assert!(
			validate_resources(&layouts(&bindings), &duplicate)
				.expect_err("Expected a duplicate resource")
				.starts_with("Duplicate compute resource `source`.")
		);
		let wrong = [resources[0].clone(), resources[2].clone(), Resource::image("parameters", image)];

		assert!(
			validate_resources(&layouts(&bindings), &wrong)
				.expect_err("Expected a resource type mismatch")
				.starts_with("Compute resource `parameters` has the wrong type.")
		);
		let unknown = [
			resources[0].clone(),
			resources[1].clone(),
			resources[2].clone(),
			Resource::image("typo", image),
		];

		assert!(
			validate_resources(&layouts(&bindings), &unknown)
				.expect_err("Expected an unknown resource")
				.starts_with("Unknown compute resource `typo`.")
		);
	}

	#[test]
	#[should_panic(expected = "Call `SetBinder::sampled`")]
	fn set_binder_rejects_texture_on_unsampled_combined_image_sampler() {
		let set_layout = SetLayout::new(&SetInterface::with_bindings(
			"test/unsampled.besl",
			vec![binding(
				"source",
				BindingKind::CombinedImageSampler {
					view: TextureView::Texture2D,
					sampler: None,
				},
				0,
				true,
				false,
			)],
		));
		let mut device = ghi::debug::Device::new();
		let image = device.build_image(ghi::resources::image::Builder::new(ghi::Formats::RGBA16F, ghi::Uses::Image));
		let set = device.create_descriptor_set(Some("Test"), set_layout.layout());
		let _ = set_layout.binder(set).texture("source", image);
	}

	#[test]
	#[should_panic(expected = "Call `SetBinder::texture`")]
	fn set_binder_rejects_sampled_on_fixed_sampler_texture() {
		let set_layout = SetLayout::new(&SetInterface::with_bindings(
			"test/fixed.besl",
			vec![binding(
				"source",
				BindingKind::CombinedImageSampler {
					view: TextureView::Texture2D,
					sampler: Some(besl::SamplerState::default()),
				},
				0,
				true,
				false,
			)],
		));
		let mut device = ghi::debug::Device::new();
		let image = device.build_image(ghi::resources::image::Builder::new(ghi::Formats::RGBA16F, ghi::Uses::Image));
		let sampler = device.build_sampler(ghi::resources::sampler::Builder::new());
		let set = device.create_descriptor_set(Some("Test"), set_layout.layout());
		let _ = set_layout.binder(set).sampled("source", image, sampler);
	}
}
