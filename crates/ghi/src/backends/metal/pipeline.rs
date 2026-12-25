#![expect(
	clippy::disallowed_types,
	reason = "Not given one owner yet; see \"Give the remaining shared state one owner\" in todo.md"
)]
use dispatch2::DispatchData;
use objc2_foundation::{NSArray, NSString};
use objc2_metal::MTL4Compiler as _;
use objc2_metal::MTLComputePipelineState as _;
use objc2_metal::MTLLibrary as _;
use objc2_metal::MTLVisibleFunctionTable as _;

use super::*;

/// MSL 4.1 (macOS 27), encoded manually since `objc2-metal` only names up to 4.0.
const LANGUAGE_VERSION: mtl::MTLLanguageVersion = mtl::MTLLanguageVersion((4 << 16) + 1);
/// The page that specifies samplers a shader fixes in BESL, which Metal builds on every GPU.
const SAMPLERS_DOCS_PATH: &str = "reference/besl/interface#samplers";

/// Updates `layer`'s drawable size only on change because unconditional `setDrawableSize` invalidates Metal's drawable pool.
pub(crate) fn update_layer_extent(layer: &CAMetalLayer, view: &NSView) -> Extent {
	let logical_size = view.frame().size;
	let new_size = view.convertSizeToBacking(logical_size);
	let current_size = layer.drawableSize();

	if (current_size.width - new_size.width).abs() > 0.5 || (current_size.height - new_size.height).abs() > 0.5 {
		let scale_factor = if logical_size.width > 0.0 {
			(new_size.width / logical_size.width).max(1.0)
		} else if logical_size.height > 0.0 {
			(new_size.height / logical_size.height).max(1.0)
		} else {
			1.0
		};
		layer.setContentsScale(scale_factor);
		layer.setDrawableSize(new_size);
	}

	Extent::rectangle(
		new_size.width.round().max(0.0) as u32,
		new_size.height.round().max(0.0) as u32,
	)
}

/// Reports whether a mesh or object shader's threadgroup contains an exact multiple of Apple Silicon's 32-thread SIMD width.
pub(crate) fn threadgroup_size_is_multiple_of_execution_width(size: Option<Extent>) -> bool {
	size.is_some_and(|extent| {
		let threads = extent.width().max(1) * extent.height().max(1) * extent.depth().max(1);
		threads % 32 == 0
	})
}

/// Rejects vertex attributes that overlap the fixed push-constant and nested argument-buffer bindings.
pub(crate) fn validate_vertex_binding(binding: u32) {
	assert!(
		binding < command_buffer::PUSH_CONSTANT_BINDING_INDEX,
		"Metal vertex binding is reserved. The most likely cause is that a vertex attribute uses binding 15 or higher. binding={binding}",
	);
}

/// Builds the Metal vertex descriptor for a raster pipeline, or `None` when the pipeline reads no vertex attributes.
fn build_vertex_descriptor(vertex_elements: &[crate::resources::pipelines::VertexElement]) -> Option<Retained<mtl::MTLVertexDescriptor>> {
	let max_binding = vertex_elements.iter().map(|element| element.binding as usize + 1).max()?;
	let mut strides = vec![0usize; max_binding];
	let vertex_descriptor = mtl::MTLVertexDescriptor::vertexDescriptor();

	for (attribute_index, element) in vertex_elements.iter().enumerate() {
		validate_vertex_binding(element.binding);
		let stride = &mut strides[element.binding as usize];
		// SAFETY: Metal vertex descriptor arrays materialize entries for every valid attribute index.
		let attribute = unsafe { vertex_descriptor.attributes().objectAtIndexedSubscript(attribute_index as _) };
		attribute.setFormat(utils::vertex_format(element.format));
		// SAFETY: The offset is the running size of this binding's earlier attributes, so it stays inside its stride.
		unsafe { attribute.setOffset(*stride as _) };
		// SAFETY: `validate_vertex_binding` excludes Metal's reserved buffer indices.
		unsafe { attribute.setBufferIndex(element.binding as _) };
		*stride += element.format.size();
	}

	for (binding, stride) in strides.into_iter().enumerate() {
		// SAFETY: Each binding came from a vertex element and therefore has a corresponding layout entry.
		let layout = unsafe { vertex_descriptor.layouts().objectAtIndexedSubscript(binding as _) };
		// SAFETY: The stride is the checked sum of this binding's attribute sizes.
		unsafe { layout.setStride(stride as _) };
		// SAFETY: A per-vertex layout advances once for every vertex.
		unsafe { layout.setStepRate(1) };
		layout.setStepFunction(mtl::MTLVertexStepFunction::PerVertex);
	}

	Some(vertex_descriptor)
}

/// Builds a Metal texture descriptor from GHI image creation parameters.
pub(crate) fn build_texture_descriptor(description: ImageDescription) -> Retained<mtl::MTLTextureDescriptor> {
	let mip_levels = description.mip_levels();
	let ImageDescription {
		extent,
		format,
		uses,
		array_layers,
		cube_compatible,
		cube_array_compatible,
		..
	} = description;
	if cube_compatible {
		assert!(
			array_layers == 6 && extent.width() == extent.height() && extent.depth().max(1) == 1,
			"Invalid Metal cubemap image. The most likely cause is that cube compatibility was requested for a non-square image or an image without six faces."
		);
	}
	if cube_array_compatible {
		assert!(
			array_layers > 0
				&& array_layers.is_multiple_of(6)
				&& extent.width() == extent.height()
				&& extent.depth().max(1) == 1,
			"Invalid Metal cubemap-array image. The most likely cause is that cube-array compatibility was requested for a non-square image or an array layer count not divisible by six."
		);
	}
	// SAFETY: The format and nonzero physical dimensions form a valid Metal 2D texture descriptor.
	let descriptor = unsafe {
		mtl::MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(
			utils::to_pixel_format(format),
			extent.width().max(1) as _,
			extent.height().max(1) as _,
			mip_levels > 1,
		)
	};

	// A cube's six faces count as one array element.
	let (texture_type, array_length) = if extent.depth() > 1 {
		(mtl::MTLTextureType::Type3D, array_layers)
	} else if cube_array_compatible {
		(mtl::MTLTextureType::TypeCubeArray, array_layers / 6)
	} else if cube_compatible {
		(mtl::MTLTextureType::TypeCube, 1)
	} else if array_layers > 1 {
		(mtl::MTLTextureType::Type2DArray, array_layers)
	} else {
		(mtl::MTLTextureType::Type2D, array_layers)
	};
	descriptor.setTextureType(texture_type);
	if extent.depth() > 1 {
		// The 2D descriptor starts one slice deep, so a volume must set its depth, or every read clamps to slice 0.
		// SAFETY: The image builder validates the extent, and a 3D texture takes any nonzero depth.
		unsafe { descriptor.setDepth(extent.depth() as _) };
	}
	descriptor.setUsage(utils::texture_usage_from_uses(uses));
	// GPU-only images use private storage; transient images stay memoryless in tile memory.
	descriptor.setResourceOptions(if uses.contains(crate::Uses::Transient) {
		mtl::MTLResourceOptions::StorageModeMemoryless
	} else {
		mtl::MTLResourceOptions::StorageModePrivate
	});
	// SAFETY: Cube validation and the image builder guarantee a valid native array length.
	unsafe { descriptor.setArrayLength(array_length as _) };
	// SAFETY: `mip_count` keeps the count between one and the full chain of the extent.
	unsafe { descriptor.setMipmapLevelCount(mip_levels as _) };

	descriptor
}

/// Creates the Metal sampler state that recordings bind through descriptor writes.
pub(crate) fn build_sampler(
	device: &ProtocolObject<dyn mtl::MTLDevice>,
	builder: &crate::resources::sampler::Builder,
	debug_labels: bool,
) -> Retained<ProtocolObject<dyn mtl::MTLSamplerState>> {
	let descriptor = mtl::MTLSamplerDescriptor::new();
	descriptor.setMinFilter(utils::sampler_min_mag_filter(builder.filtering_mode));
	descriptor.setMagFilter(utils::sampler_min_mag_filter(builder.filtering_mode));
	descriptor.setMipFilter(utils::sampler_mip_filter(builder.mip_map_mode));
	// Hardware sampler reduction requires Apple10; BESL-fixed samplers reduce in shader code on older GPUs.
	assert!(
		builder.reduction_mode == crate::SamplingReductionModes::WeightedAverage
			|| device.supportsFamily(mtl::MTLGPUFamily::Apple10),
		"Unsupported sampler reduction {:?}. The most likely cause is a min or max sampler built at runtime on a GPU older than Apple10, which can't reduce in a sampler. Declare the sampler in the shader's BESL source with `reduction: {}`, which every GPU runs. See {}.",
		builder.reduction_mode,
		if builder.reduction_mode == crate::SamplingReductionModes::Min {
			"min"
		} else {
			"max"
		},
		::utils::online_docs_url(SAMPLERS_DOCS_PATH),
	);
	descriptor.setReductionMode(utils::sampler_reduction_mode(builder.reduction_mode));
	descriptor.setSAddressMode(utils::sampler_address_mode(builder.addressing_mode));
	descriptor.setTAddressMode(utils::sampler_address_mode(builder.addressing_mode));
	descriptor.setRAddressMode(utils::sampler_address_mode(builder.addressing_mode));
	descriptor.setLodMinClamp(builder.min_lod);
	descriptor.setLodMaxClamp(builder.max_lod);
	descriptor.setSupportArgumentBuffers(true);

	if let Some(anisotropy) = builder.anisotropy {
		descriptor.setMaxAnisotropy(anisotropy as _);
	}
	// Samplers carry no name, so the label spells out the state that distinguishes them.
	if debug_labels {
		let label = format!(
			"Sampler: {:?}, mip {:?}, {:?}, {:?}",
			builder.filtering_mode, builder.mip_map_mode, builder.addressing_mode, builder.reduction_mode
		);
		descriptor.setLabel(Some(&NSString::from_str(&label)));
	}

	device
		.newSamplerStateWithDescriptor(&descriptor)
		.expect("Metal sampler creation failed. The most likely cause is that the device is out of sampler resources.")
}

/// Builds a Metal 4 function descriptor and applies any pipeline specialization constants.
fn build_metal4_function_descriptor(
	shader: &Shader,
	specialization_map: &[crate::resources::pipelines::SpecializationMapEntry],
) -> Retained<mtl::MTL4FunctionDescriptor> {
	let library_function = mtl::MTL4LibraryFunctionDescriptor::new();
	library_function.setLibrary(Some(shader.library.as_ref()));
	library_function.setName(Some(&NSString::from_str(&shader.entry_point)));
	// SAFETY: MTL4LibraryFunctionDescriptor conforms to the MTL4FunctionDescriptor protocol consumed by pipeline descriptors.
	let library_function = unsafe { Retained::cast_unchecked::<mtl::MTL4FunctionDescriptor>(library_function) };

	if specialization_map.is_empty() {
		return library_function;
	}

	let constant_values = mtl::MTLFunctionConstantValues::new();
	for entry in specialization_map {
		let (data_type, count) = match entry.r#type {
			"bool" => (mtl::MTLDataType::Bool, 1),
			"i32" => (mtl::MTLDataType::Int, 1),
			"u32" => (mtl::MTLDataType::UInt, 1),
			"f32" => (mtl::MTLDataType::Float, 1),
			"vec2f" => (mtl::MTLDataType::Float, 2),
			"vec3f" => (mtl::MTLDataType::Float, 3),
			"vec4f" => (mtl::MTLDataType::Float, 4),
			_ => panic!(
				"Unsupported Metal specialization constant type. The most likely cause is that the Metal backend was not updated for a new specialization entry type."
			),
		};
		// SAFETY: The specialization entry owns `count` contiguous values of `data_type` for the duration of this call.
		unsafe {
			constant_values.setConstantValues_type_withRange(
				NonNull::from(&*entry.value).cast(),
				data_type,
				NSRange::new(entry.constant_id as usize, count),
			)
		};
	}
	let specialized_function = mtl::MTL4SpecializedFunctionDescriptor::new();
	specialized_function.setFunctionDescriptor(Some(&library_function));
	specialized_function.setConstantValues(Some(&constant_values));
	// SAFETY: MTL4SpecializedFunctionDescriptor conforms to the MTL4FunctionDescriptor protocol.
	unsafe { Retained::cast_unchecked::<mtl::MTL4FunctionDescriptor>(specialized_function) }
}

/// Maps portable blend mode to Metal `(src_rgb, dst)` factors (alpha uses `One` src, matching Vulkan/DX12).
fn blend_factors(
	blend: crate::resources::pipelines::raster::BlendMode,
) -> Option<(mtl::MTLBlendFactor, mtl::MTLBlendFactor)> {
	match blend {
		crate::resources::pipelines::raster::BlendMode::None => None,
		crate::resources::pipelines::raster::BlendMode::Alpha => {
			Some((mtl::MTLBlendFactor::SourceAlpha, mtl::MTLBlendFactor::OneMinusSourceAlpha))
		}
		crate::resources::pipelines::raster::BlendMode::Premultiplied => {
			Some((mtl::MTLBlendFactor::One, mtl::MTLBlendFactor::OneMinusSourceAlpha))
		}
		crate::resources::pipelines::raster::BlendMode::Additive => {
			Some((mtl::MTLBlendFactor::One, mtl::MTLBlendFactor::One))
		}
	}
}

/// Configures the packed color outputs shared by Metal 4 vertex and mesh render descriptors.
fn configure_metal4_render_targets(
	color_attachments: &mtl::MTL4RenderPipelineColorAttachmentDescriptorArray,
	render_targets: &[crate::resources::pipelines::raster::AttachmentDescriptor],
) {
	for (index, attachment) in render_targets
		.iter()
		.filter(|attachment| attachment.format.channel_layout() != crate::ChannelLayout::Depth)
		.enumerate()
	{
		// SAFETY: The index is bounded by the filtered render-target slice and Metal exposes at least that many attachment slots.
		let color_attachment = unsafe { color_attachments.objectAtIndexedSubscript(index as _) };
		color_attachment.setPixelFormat(utils::to_pixel_format(attachment.format));
		if !attachment.writes {
			color_attachment.setWriteMask(mtl::MTLColorWriteMask::empty());
		}
		let Some((source_color_factor, destination_factor)) = blend_factors(attachment.blend) else {
			color_attachment.setBlendingState(mtl::MTL4BlendState::Disabled);
			continue;
		};
		color_attachment.setBlendingState(mtl::MTL4BlendState::Enabled);
		color_attachment.setRgbBlendOperation(mtl::MTLBlendOperation::Add);
		color_attachment.setAlphaBlendOperation(mtl::MTLBlendOperation::Add);
		color_attachment.setSourceRGBBlendFactor(source_color_factor);
		color_attachment.setDestinationRGBBlendFactor(destination_factor);
		color_attachment.setSourceAlphaBlendFactor(mtl::MTLBlendFactor::One);
		color_attachment.setDestinationAlphaBlendFactor(destination_factor);
	}
}

/// Dense argument-buffer ID bases per resource and total IDs (combined samplers allocate textures then samplers, matching MSL codegen).
pub(crate) fn argument_bases(layout: &crate::resources::shader::DescriptorSetLayout) -> (Box<[u32]>, u32) {
	let mut next = 0u32;
	let bases = layout
		.resources()
		.iter()
		.map(|resource| {
			let base = next;
			let ids = match resource.kind() {
				crate::resources::shader::ResourceKind::CombinedImageSampler => resource.count().checked_mul(2),
				_ => Some(resource.count()),
			};
			next = ids.and_then(|ids| next.checked_add(ids)).expect(
				"Metal argument ID overflowed. The most likely cause is a resource array too large for one descriptor set.",
			);
			base
		})
		.collect();
	(bases, next)
}

/// The `PipelineResource` struct is one layout resource a pipeline's shaders use, with the stages that use it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PipelineResource {
	/// The resource's position in its layout.
	pub(crate) resource_index: usize,
	pub(crate) descriptor: crate::resources::shader::ShaderResourceDescriptor,
	pub(crate) stages: crate::Stages,
}

/// The `PipelineSet` struct is one descriptor set layout a pipeline's shaders declare, and where each stage reads it.
#[derive(Clone)]
pub(crate) struct PipelineSet {
	pub(crate) layout: crate::resources::shader::DescriptorSetLayout,
	/// Used resources in layout order; only these participate in hazard tracking and require bound resources.
	pub(crate) resources: Vec<PipelineResource>,
	/// The stages that read the set and the buffer index their argument tables take it at.
	pub(crate) bindings: SmallVec<[(crate::Stages, u32); 3]>,
	/// Hash of used resources + stages so pipelines with identical access patterns share [`SetUses`].
	pub(crate) usage: u64,
}

/// Retained descriptor sets and push-constant size required to bind a pipeline.
#[derive(Clone)]
pub(crate) struct PipelineLayout {
	pub(crate) sets: Vec<PipelineSet>,
	pub(crate) push_constant_size: usize,
}

/// Cache key (`pipeline` + bound set versions) used during recording to skip redundant set binds and hazard plans.
#[derive(Clone, PartialEq)]
pub(crate) struct DescriptorBindingKey {
	pub(crate) pipeline: graphics_hardware_interface::PipelineHandle,
	pub(crate) sets: SmallVec<[(crate::resources::descriptors::DescriptorSetHandle, u64); 4]>,
}

/// Cached per-set resource accesses (valid for one `version`) shared across pipelines with matching [`PipelineSet::usage`].
#[derive(Clone)]
pub(crate) struct SetUses {
	/// The [`PipelineSet::usage`] the uses were resolved for.
	pub(crate) usage: u64,
	/// The set version the uses were resolved from.
	pub(crate) version: u64,
	pub(crate) uses: std::sync::Arc<synchronization::DescriptorUses>,
}

/// The `Shader` struct keeps one loaded Metal library entry point and the resources it declares until pipelines use it.
#[derive(Clone)]
pub(crate) struct Shader {
	pub(crate) name: Option<String>,
	pub(crate) stage: crate::Stages,
	pub(crate) descriptor_sets: Vec<crate::resources::shader::ShaderDescriptorSet>,
	pub(crate) library: Retained<ProtocolObject<dyn mtl::MTLLibrary>>,
	pub(crate) entry_point: String,
	pub(crate) threadgroup_size: Option<Extent>,
	/// Cached compiled closest-hit binary functions per specialization set so adding hit groups only compiles new ones.
	pub(crate) binary_functions: Vec<(Box<[crate::resources::pipelines::SpecializationMapEntry]>, BinaryFunction)>,
}

/// A visible function compiled to machine code, which any ray tracing pipeline of the device can link.
pub(crate) type BinaryFunction = Retained<ProtocolObject<dyn mtl::MTL4BinaryFunction>>;

/// Compiled Metal pipeline + layout built by a [`Factory`]; intern via [`Frame::intern_raster_pipeline`], [`Frame::intern_compute_pipeline`], or [`Frame::intern_ray_tracing_pipeline`].
#[derive(Clone)]
pub struct Pipeline {
	pub(crate) pipeline: PipelineState,
	pub(crate) layout: PipelineLayout,
}

// SAFETY: Metal pipeline states, depth state, and argument encoders are immutable and documented for cross-thread use.
unsafe impl Send for Pipeline {}

impl Pipeline {
	/// Returns the threadgroup size a compute shader declared, or `None` for other pipelines.
	pub(crate) fn compute_threadgroup_size(&self) -> Option<Extent> {
		match &self.pipeline {
			PipelineState::Compute { threadgroup_size, .. } => *threadgroup_size,
			PipelineState::Raster(_) | PipelineState::RayTracing { .. } | PipelineState::Tile(_) => None,
		}
	}

	/// Returns raster state (callers must have bound a raster pipeline first).
	pub(crate) fn raster(&self) -> &RasterState {
		match &self.pipeline {
			PipelineState::Raster(raster) => raster,
			PipelineState::Compute { .. } | PipelineState::RayTracing { .. } | PipelineState::Tile(_) => unreachable!(
				"Metal draw state is missing. The most likely cause is that a draw read its pipeline before binding a raster pipeline."
			),
		}
	}

	/// Returns the tile state a tile pass applies, or `None` for other pipelines.
	pub(crate) fn tile(&self) -> Option<&TileState> {
		match &self.pipeline {
			PipelineState::Tile(tile) => Some(tile),
			_ => None,
		}
	}
}

/// The `PipelineState` enum keeps only the native state each kind of pipeline sets on its encoder.
#[derive(Clone)]
pub(crate) enum PipelineState {
	Raster(RasterState),
	Compute {
		state: Retained<ProtocolObject<dyn mtl::MTLComputePipelineState>>,
		threadgroup_size: Option<Extent>,
	},
	/// Metal emulates RT pipelines as a compute raygen kernel calling closest-hit `hit_groups` via a visible function table.
	RayTracing {
		state: Retained<ProtocolObject<dyn mtl::MTLComputePipelineState>>,
		/// The closest hit of each hit group, as the function a table entry of this pipeline can call.
		hit_groups: Box<[Retained<ProtocolObject<dyn mtl::MTLFunctionHandle>>]>,
	},
	Tile(TileState),
}

/// Render pipeline state, tile dimensions, and threadgroup memory reservations for a tile pass.
#[derive(Clone)]
pub(crate) struct TileState {
	pub(crate) state: Retained<ProtocolObject<dyn mtl::MTLRenderPipelineState>>,
	/// Pixels along each edge of a tile, which the render pass takes as its tile size.
	pub(crate) tile: u32,
	/// The threads that run for each tile.
	pub(crate) threads: Extent,
	/// The bytes of each threadgroup argument, by index, each a multiple of 16.
	pub(crate) threadgroup_memory: Box<[u32]>,
	/// The pixel format of each color attachment, in attachment order.
	pub(crate) outputs: Box<[crate::Formats]>,
}

/// Visible function table backing a ray tracing shader binding table.
pub(crate) struct ShaderBindingTable {
	pub(crate) name: Option<String>,
	/// Latest written `(pipeline, table)`; each write allocates a fresh table so in-flight traces keep prior records.
	pub(crate) written: Option<(
		graphics_hardware_interface::PipelineHandle,
		Retained<ProtocolObject<dyn mtl::MTLVisibleFunctionTable>>,
	)>,
}

/// Allocates a visible function table mapping entry `i` to `hit_groups[i]` (panics on non-RT pipeline or invalid group).
pub(crate) fn build_shader_binding_table(
	pipeline: &Pipeline,
	hit_groups: &[u32],
	label: Option<&str>,
) -> Retained<ProtocolObject<dyn mtl::MTLVisibleFunctionTable>> {
	let PipelineState::RayTracing {
		state,
		hit_groups: functions,
	} = &pipeline.pipeline
	else {
		crate::resources::pipelines::ray_tracing::not_ray_tracing_pipeline("Metal", "write_shader_binding_table");
	};
	crate::resources::pipelines::ray_tracing::check_records("Metal", functions.len(), hit_groups);

	let descriptor = mtl::MTLVisibleFunctionTableDescriptor::new();
	// Metal doesn't define a table without entries, so a write without records still makes one, which no hit indexes.
	// SAFETY: The count is at least one, and every entry the loop below fills is below it.
	unsafe { descriptor.setFunctionCount(hit_groups.len().max(1)) };
	let table = state.newVisibleFunctionTableWithDescriptor(&descriptor).expect(
		"Metal shader binding table creation failed. The most likely cause is that the device ran out of memory for function tables. Release unused shader binding tables, or write fewer records.",
	);
	for (record, &group) in hit_groups.iter().enumerate() {
		// check_records checked that every record names one of the pipeline's hit groups.
		let function = &functions[group as usize];
		// SAFETY: All linked closest-hit functions share the table signature and `record < function_count`.
		unsafe { table.setFunction_atIndex(Some(function), record) };
	}
	if let Some(label) = label {
		table.setLabel(Some(&NSString::from_str(label)));
	}
	table
}

/// The `RasterState` struct keeps the render encoder state a raster pipeline applies before its draws.
#[derive(Clone)]
pub(crate) struct RasterState {
	pub(crate) state: Retained<ProtocolObject<dyn mtl::MTLRenderPipelineState>>,
	pub(crate) depth_stencil_state: Option<Retained<ProtocolObject<dyn mtl::MTLDepthStencilState>>>,
	pub(crate) face_winding: crate::resources::pipelines::raster::FaceWinding,
	pub(crate) cull_mode: crate::resources::pipelines::raster::CullMode,
	pub(crate) fill_mode: crate::resources::pipelines::raster::FillMode,
	pub(crate) topology: crate::resources::pipelines::raster::PrimitiveTopology,
	pub(crate) depth_write: bool,
	/// Whether screen draws use the pipeline.
	pub(crate) screen: bool,
	/// Present only for mesh pipelines with an object stage.
	pub(crate) object_threadgroup_size: Option<Extent>,
	/// Present only for mesh pipelines.
	pub(crate) mesh_threadgroup_size: Option<Extent>,
}

/// Builds [`PipelineLayout`] by merging identical stage descriptor sets and mapping each used set to its MSL buffer index.
fn build_pipeline_layout(
	shaders: &[Shader],
	parameters: &[crate::resources::pipelines::ShaderParameter],
	push_constant_ranges: &[crate::resources::pipelines::PushConstantRange],
) -> PipelineLayout {
	let mut sets = Vec::<PipelineSet>::new();

	for parameter in parameters {
		let Shader {
			stage, descriptor_sets, ..
		} = &shaders[parameter.handle.index() as usize];

		// Bind each used set at its declared position; unused sets have no argument buffer in MSL.
		for (index, shader_set) in descriptor_sets.iter().enumerate() {
			if shader_set.used() == 0 {
				continue;
			}
			let binding = command_buffer::ARGUMENT_BUFFER_BINDING_BASE + index as u32;
			let position = match sets
				.iter()
				.position(|set| set.layout.identity() == shader_set.layout().identity())
			{
				Some(position) => position,
				None => {
					sets.push(PipelineSet {
						layout: shader_set.layout().clone(),
						resources: Vec::new(),
						bindings: SmallVec::new(),
						usage: 0,
					});
					sets.len() - 1
				}
			};
			let set = &mut sets[position];

			match set.bindings.iter_mut().find(|(_, existing)| *existing == binding) {
				Some((stages, _)) => *stages |= *stage,
				None => set.bindings.push((*stage, binding)),
			}
			add_used_resources(set, shader_set, *stage);
		}
	}

	finish_pipeline_layout(sets, push_constant_ranges)
}

/// Builds a ray tracing [`PipelineLayout`]: raygen binds all sets consecutively to forward them to closest hits (panics on mismatch).
fn build_ray_tracing_layout(shaders: &[Shader], builder: &crate::resources::pipelines::ray_tracing::Builder) -> PipelineLayout {
	let ray_generation = &shaders[builder.ray_generation.handle.index() as usize];
	let mut sets: Vec<PipelineSet> = ray_generation
		.descriptor_sets
		.iter()
		.enumerate()
		.map(|(index, shader_set)| {
			let binding = command_buffer::ARGUMENT_BUFFER_BINDING_BASE + index as u32;
			let mut set = PipelineSet {
				layout: shader_set.layout().clone(),
				resources: Vec::new(),
				bindings: SmallVec::from_elem((crate::Stages::RAYGEN, binding), 1),
				usage: 0,
			};
			add_used_resources(&mut set, shader_set, crate::Stages::RAYGEN);
			set
		})
		.collect();

	for hit_group in builder.hit_groups {
		let closest_hit = &shaders[hit_group.handle.index() as usize];
		crate::resources::shader::check_ray_tracing_set_prefix(
			"Metal",
			&ray_generation.descriptor_sets,
			&closest_hit.descriptor_sets,
		);
		for (set, shader_set) in sets.iter_mut().zip(&closest_hit.descriptor_sets) {
			add_used_resources(set, shader_set, crate::Stages::CLOSEST_HIT);
		}
	}

	finish_pipeline_layout(sets, builder.push_constant_ranges)
}

/// Adds the resources `shader_set` uses to the pipeline set `set`, as used from `stage`.
fn add_used_resources(set: &mut PipelineSet, shader_set: &crate::resources::shader::ShaderDescriptorSet, stage: crate::Stages) {
	for (resource_index, descriptor) in shader_set.used_resources() {
		match set
			.resources
			.iter_mut()
			.find(|resource| resource.resource_index == resource_index)
		{
			Some(resource) => resource.stages |= stage,
			None => set.resources.push(PipelineResource {
				resource_index,
				descriptor,
				stages: stage,
			}),
		}
	}
}

/// Orders each set's resources, names the way the pipeline uses each set, and sizes the push constant storage.
fn finish_pipeline_layout(
	mut sets: Vec<PipelineSet>,
	push_constant_ranges: &[crate::resources::pipelines::PushConstantRange],
) -> PipelineLayout {
	for set in &mut sets {
		set.resources.sort_by_key(|resource| resource.resource_index);
		// The layout already fixes each resource's access, so the resources and their stages name the usage.
		set.usage = set.resources.iter().fold(0xcbf2_9ce4_8422_2325, |hash: u64, resource| {
			(hash ^ resource.resource_index as u64).wrapping_mul(0x0000_0100_0000_01b3) ^ resource.stages.bits().rotate_left(17)
		});
	}
	let push_constant_size = crate::resources::shader::push_constant_size(push_constant_ranges) as usize;

	PipelineLayout {
		sets,
		push_constant_size,
	}
}

/// Shared shader/pipeline compiler for detached [`Factory`] instances and [`Context`]-owned factories.
impl crate::device::Device for Factory {
	type Context = crate::backends::metal::context::Context;
	type Allocator = std::alloc::Global;
	type RasterPipeline = Pipeline;
	type ComputePipeline = ComputePipeline;
	type RayTracingPipeline = RayTracingPipeline;

	fn allocator(&self) -> &Self::Allocator {
		&std::alloc::Global
	}

	fn has_errors(&self) -> bool {
		false
	}

	fn create_context(&self) -> Result<Self::Context, &'static str> {
		Err(
			"Detached Metal factory cannot create a rendering context. The most likely cause is that asynchronous resource construction attempted to become the primary graphics device.",
		)
	}

	/// Loads or compiles one Metal shader library and records the resource interface it declares.
	fn create_shader(
		&mut self,
		name: Option<&str>,
		source: crate::resources::shader::Sources,
		stage: crate::ShaderTypes,
		descriptor_sets: impl IntoIterator<Item = crate::resources::shader::ShaderDescriptorSet>,
	) -> Result<graphics_hardware_interface::ShaderHandle, ()> {
		let (library, entry_point, threadgroup_size) = match source {
			crate::resources::shader::Sources::SPIRV(_) | crate::resources::shader::Sources::KeyedSPIRV { .. } => {
				eprintln!(
					"Metal shader creation failed for {:?} shader {:?}. The most likely cause is that SPIR-V was supplied to the Metal backend without translation to MSL or MTLB.",
					stage,
					name.unwrap_or("<unnamed>"),
				);
				return Err(());
			}
			crate::resources::shader::Sources::DXIL { .. } | crate::resources::shader::Sources::HLSL { .. } => return Err(()),
			crate::resources::shader::Sources::MTLB {
				binary,
				entry_point,
				threadgroup_size,
			} => {
				let library = self
					.device
					.newLibraryWithData_error(&DispatchData::from_bytes(binary))
					.map_err(|error| eprintln!("Metal shader library load failed: {}", error.localizedDescription()))?;
				(library, entry_point, threadgroup_size)
			}
			crate::resources::shader::Sources::MTL { source, entry_point } => {
				let threadgroup_size = matches!(
					stage,
					crate::ShaderTypes::Task
						| crate::ShaderTypes::Mesh
						| crate::ShaderTypes::Compute
						| crate::ShaderTypes::Tile
				)
				.then(|| utils::parse_threadgroup_size_metadata(source))
				.flatten();
				let options = mtl::MTLCompileOptions::new();
				options.setLanguageVersion(LANGUAGE_VERSION);
				// Raster positions are `[[invariant]]`, which takes effect only when the library preserves invariance.
				options.setPreserveInvariance(true);
				let library = self
					.device
					.newLibraryWithSource_options_error(&NSString::from_str(source), Some(&options))
					.map_err(|error| eprintln!("Metal shader compilation failed: {}", error.localizedDescription()))?;
				(library, entry_point, threadgroup_size)
			}
		};

		// Every generated entry point is `besl_main`, so the library label is what tells shaders apart in captures.
		if let Some(name) = name.filter(|_| self.settings.debug_labels) {
			library.setLabel(Some(&NSString::from_str(name)));
		}

		self.shaders.push(Shader {
			name: name.map(str::to_owned),
			stage: stage.into(),
			descriptor_sets: descriptor_sets.into_iter().collect(),
			library,
			entry_point: entry_point.to_owned(),
			threadgroup_size,
			binary_functions: Vec::new(),
		});
		Ok(graphics_hardware_interface::ShaderHandle::from_index(
			(self.shaders.len() - 1) as u64,
		))
	}

	/// Compiles a raster pipeline from this factory's shaders, as a vertex or a mesh pipeline.
	fn create_raster_pipeline(&mut self, builder: crate::resources::pipelines::raster::Builder) -> Self::RasterPipeline {
		let mut object_function = None;
		let mut vertex_function = None;
		let mut mesh_function = None;
		let mut fragment_function = None;
		let mut object_threadgroup_size = None;
		let mut mesh_threadgroup_size = None;
		for shader_parameter in builder.shaders.iter() {
			let shader = &self.shaders[shader_parameter.handle.index() as usize];
			let function = Some(build_metal4_function_descriptor(shader, shader_parameter.specialization_map));
			match shader_parameter.stage {
				crate::ShaderTypes::Task => {
					object_function = function;
					object_threadgroup_size = Some(shader.threadgroup_size.unwrap_or(Extent::new(1, 1, 1)));
				}
				crate::ShaderTypes::Vertex => vertex_function = function,
				crate::ShaderTypes::Mesh => {
					mesh_function = function;
					mesh_threadgroup_size = shader.threadgroup_size;
				}
				crate::ShaderTypes::Fragment | crate::ShaderTypes::Screen => fragment_function = function,
				_ => {}
			}
		}

		let render_targets = builder.render_targets;
		let descriptor: Retained<mtl::MTL4PipelineDescriptor> = if let Some(mesh_function) = mesh_function.as_deref() {
			let descriptor = mtl::MTL4MeshRenderPipelineDescriptor::new();
			descriptor.setObjectFunctionDescriptor(object_function.as_deref());
			descriptor.setMeshFunctionDescriptor(Some(mesh_function));
			descriptor.setFragmentFunctionDescriptor(fragment_function.as_deref());
			if threadgroup_size_is_multiple_of_execution_width(object_threadgroup_size) {
				descriptor.setObjectThreadgroupSizeIsMultipleOfThreadExecutionWidth(true);
			}
			if threadgroup_size_is_multiple_of_execution_width(mesh_threadgroup_size) {
				descriptor.setMeshThreadgroupSizeIsMultipleOfThreadExecutionWidth(true);
			}
			configure_metal4_render_targets(&descriptor.colorAttachments(), render_targets);
			Retained::into_super(descriptor)
		} else if let Some(vertex_function) = vertex_function.as_deref() {
			let vertex_descriptor = build_vertex_descriptor(builder.vertex_elements);
			let descriptor = mtl::MTL4RenderPipelineDescriptor::new();
			descriptor.setVertexFunctionDescriptor(Some(vertex_function));
			descriptor.setFragmentFunctionDescriptor(fragment_function.as_deref());
			descriptor.setVertexDescriptor(vertex_descriptor.as_deref());
			descriptor.setInputPrimitiveTopology(utils::primitive_topology_class(builder.topology));
			configure_metal4_render_targets(&descriptor.colorAttachments(), render_targets);
			Retained::into_super(descriptor)
		} else {
			panic!(
				"Metal raster pipeline creation failed because no vertex or mesh shader was supplied. The most likely cause is that the raster pipeline builder received only task or fragment shaders. Pipeline: {:?}",
				builder.name,
			);
		};
		descriptor.setLabel(self.label(builder.name).as_deref());
		let pipeline = self
			.compiler
			.newRenderPipelineStateWithDescriptor_compilerTaskOptions_error(&descriptor, None)
			.unwrap_or_else(|error| {
				panic!(
					"Metal 4 raster pipeline creation failed: {}. The most likely cause is invalid object, mesh, vertex, or fragment shader functions or render-target state in the pipeline descriptor.",
					error.localizedDescription(),
				)
			});

		let has_depth_attachment = render_targets
			.iter()
			.any(|attachment| attachment.format.channel_layout() == crate::ChannelLayout::Depth);
		let depth_stencil_state = has_depth_attachment
			.then(|| {
				let descriptor = mtl::MTLDepthStencilDescriptor::new();
				descriptor.setDepthCompareFunction(utils::depth_compare(builder.depth_compare));
				descriptor.setDepthWriteEnabled(builder.depth_write);
				if self.settings.debug_labels {
					descriptor.setLabel(builder.name.map(NSString::from_str).as_deref());
				}
				self.device.newDepthStencilStateWithDescriptor(&descriptor)
			})
			.flatten();

		Pipeline {
			pipeline: PipelineState::Raster(RasterState {
				state: pipeline,
				depth_stencil_state,
				face_winding: builder.face_winding,
				cull_mode: builder.cull_mode,
				fill_mode: builder.fill_mode,
				topology: builder.topology,
				depth_write: builder.depth_write,
				screen: builder.is_screen(),
				object_threadgroup_size,
				mesh_threadgroup_size,
			}),
			layout: build_pipeline_layout(&self.shaders, builder.shaders, builder.push_constant_ranges),
		}
	}

	fn create_screen_pipeline(&mut self, builder: crate::resources::pipelines::screen::Builder) -> Self::RasterPipeline {
		let vertex = self
			.screen_vertex
			.unwrap_or_else(|| crate::resources::pipelines::screen::create_vertex_shader(self));
		self.screen_vertex = Some(vertex);
		self.create_raster_pipeline(builder.raster(&builder.stages(&vertex)))
	}

	/// Compiles a compute pipeline from one of this factory's compute shaders.
	fn create_compute_pipeline(&mut self, builder: crate::resources::pipelines::compute::Builder) -> Self::ComputePipeline {
		let shader = &self.shaders[builder.shader.handle.index() as usize];
		assert!(
			shader.stage == crate::Stages::COMPUTE,
			"Metal compute pipeline creation requires a compute shader. The most likely cause is that a non-compute shader was passed to compute::Builder.",
		);
		let descriptor = mtl::MTL4ComputePipelineDescriptor::new();
		descriptor.setLabel(self.label(builder.name).as_deref());
		descriptor.setComputeFunctionDescriptor(Some(&build_metal4_function_descriptor(
			shader,
			builder.shader.specialization_map,
		)));
		let state = self
			.compiler
			.newComputePipelineStateWithDescriptor_compilerTaskOptions_error(&descriptor, None)
			.unwrap_or_else(|error| {
				panic!(
					"Metal 4 compute pipeline creation failed: {}. The most likely cause is invalid compute shader state in the pipeline descriptor.",
					error.localizedDescription(),
				)
			});

		Pipeline {
			pipeline: PipelineState::Compute {
				state,
				threadgroup_size: shader.threadgroup_size,
			},
			layout: build_pipeline_layout(
				&self.shaders,
				std::slice::from_ref(&builder.shader),
				builder.push_constant_ranges,
			),
		}
	}

	/// Compiles a tile pipeline; threadgroup may be smaller than the tile when each thread writes multiple pixels.
	fn create_tile_pipeline(&mut self, builder: crate::resources::pipelines::tile::Builder) -> Self::RasterPipeline {
		let shader = &self.shaders[builder.shader.handle.index() as usize];
		assert!(
			shader.stage == crate::Stages::TILE,
			"Metal tile pipeline creation failed because shader {:?} is a {:?} shader. The most likely cause is that a compute or fragment shader was passed to tile::Builder. Pass a shader created with ShaderTypes::Tile.",
			shader.name,
			shader.stage,
		);
		let threads = shader.threadgroup_size.unwrap_or_else(|| {
			panic!(
				"Metal tile pipeline creation failed because shader {:?} has no threadgroup size. The most likely cause is an MTLB artifact created without its workgroup. Pass the shader's workgroup when creating it.",
				shader.name,
			)
		});
		assert!(
			threads.width() <= builder.tile && threads.height() <= builder.tile && threads.depth() <= 1,
			"Metal tile pipeline creation failed because shader {:?} runs {threads:?} threads per {tile} x {tile} tile. The most likely cause is a workgroup larger than the tile. Use a workgroup no larger than the tile.",
			shader.name,
			tile = builder.tile,
		);
		let function = build_metal4_function_descriptor(shader, builder.shader.specialization_map);
		let descriptor = mtl::MTL4TileRenderPipelineDescriptor::new();
		descriptor.setLabel(self.label(builder.name).as_deref());
		descriptor.setTileFunctionDescriptor(Some(&function));
		// The tile function runs fewer threads than the tile has pixels when each thread writes several of them.
		descriptor.setThreadgroupSizeMatchesTileSize(false);
		let color_attachments = descriptor.colorAttachments();
		for (index, format) in builder.outputs.iter().enumerate() {
			// SAFETY: Builders hold at most eight outputs, the attachments Metal's array has.
			let attachment = unsafe { color_attachments.objectAtIndexedSubscript(index as _) };
			attachment.setPixelFormat(utils::to_pixel_format(*format));
		}
		let state = self
			.compiler
			.newRenderPipelineStateWithDescriptor_compilerTaskOptions_error(&descriptor, None)
			.unwrap_or_else(|error| {
				panic!(
					"Metal tile pipeline creation failed for shader {:?}: {}. The most likely cause is a tile function whose outputs don't match the attachment formats, or one that declares threadgroup memory in its body. Match the outputs to the formats, and pass workgroup storage as threadgroup arguments.",
					shader.name,
					error.localizedDescription(),
				)
			});

		Pipeline {
			pipeline: PipelineState::Tile(TileState {
				state,
				tile: builder.tile,
				threads,
				threadgroup_memory: builder.threadgroup_memory.into(),
				outputs: builder.outputs.into(),
			}),
			layout: build_pipeline_layout(
				&self.shaders,
				std::slice::from_ref(&builder.shader),
				builder.push_constant_ranges,
			),
		}
	}

	/// Links a raygen kernel with cached closest-hit binary functions so rebuilding with new hit groups compiles only new ones.
	fn create_ray_tracing_pipeline(&mut self, builder: crate::resources::pipelines::ray_tracing::Builder) -> Self::RayTracingPipeline {
		let ray_generation = &self.shaders[builder.ray_generation.handle.index() as usize];
		crate::resources::pipelines::ray_tracing::check_ray_generation_stage(
			"Metal",
			ray_generation.name.as_deref(),
			ray_generation.stage,
		);
		crate::resources::pipelines::ray_tracing::check_hit_group_count("Metal", builder.hit_groups.len());
		let ray_generation_function =
			build_metal4_function_descriptor(ray_generation, builder.ray_generation.specialization_map);
		let layout = build_ray_tracing_layout(&self.shaders, &builder);
		// GPU capture fails to wrap Metal 4 binary functions, so statically link IR during captures (Xcode may inject without env var).
		// SAFETY: The process-wide capture manager is available on every supported macOS version.
		let capturing = unsafe { mtl::MTLCaptureManager::sharedCaptureManager() }
			.supportsDestination(mtl::MTLCaptureDestination::GPUTraceDocument);
		let mut captured_names = Vec::new();
		let mut captured_functions = Vec::new();
		if capturing {
			for (record, hit_group) in builder.hit_groups.iter().enumerate() {
				let shader = &self.shaders[hit_group.handle.index() as usize];
				let base = build_metal4_function_descriptor(shader, hit_group.specialization_map);
				let function = if hit_group.specialization_map.is_empty() {
					let function = mtl::MTL4SpecializedFunctionDescriptor::new();
					function.setFunctionDescriptor(Some(&base));
					function
				} else {
					// SAFETY: Nonempty constants produce a specialized descriptor in the builder above.
					unsafe { Retained::cast_unchecked::<mtl::MTL4SpecializedFunctionDescriptor>(base) }
				};
				let name = NSString::from_str(&format!("closest_hit_{record}"));
				function.setSpecializedName(Some(&name));
				captured_names.push(name);
				// SAFETY: The specialized descriptor inherits from MTL4FunctionDescriptor.
				captured_functions.push(unsafe { Retained::cast_unchecked::<mtl::MTL4FunctionDescriptor>(function) });
			}
		}
		let functions: Vec<BinaryFunction> = builder
			.hit_groups
			.iter()
			.filter(|_| !capturing)
			.map(|hit_group| self.closest_hit_function(hit_group))
			.collect();

		// Hit groups that share a shader and its constants share one function, which the pipeline links once.
		let mut linked = Vec::<&ProtocolObject<dyn mtl::MTL4BinaryFunction>>::with_capacity(functions.len());
		for function in &functions {
			if !linked.iter().any(|linked| std::ptr::eq(*linked, &**function)) {
				linked.push(function);
			}
		}
		let descriptor = mtl::MTL4ComputePipelineDescriptor::new();
		descriptor.setLabel(self.label(builder.name).as_deref());
		descriptor.setComputeFunctionDescriptor(Some(&ray_generation_function));
		descriptor.setSupportBinaryLinking(true);
		if capturing {
			let static_linking = mtl::MTL4StaticLinkingDescriptor::new();
			static_linking.setFunctionDescriptors(Some(&NSArray::from_retained_slice(&captured_functions)));
			descriptor.setStaticLinkingDescriptor(Some(&static_linking));
		}
		let linking = mtl::MTL4PipelineStageDynamicLinkingDescriptor::new();
		linking.setBinaryLinkedFunctions(Some(&NSArray::from_slice(&linked)));
		// The kernel calls closest hits, and closest hits call nothing.
		linking.setMaxCallStackDepth(1);
		let state = self
			.compiler
			.newComputePipelineStateWithDescriptor_dynamicLinkingDescriptor_compilerTaskOptions_error(
				&descriptor,
				Some(&linking),
				None,
			)
			.unwrap_or_else(|error| {
				panic!(
					"Metal ray tracing pipeline linking failed: {}. The most likely cause is that the ray generation shader calls a function that isn't one of the pipeline's closest hits. Call closest hits only through the visible function table the ray generation shader takes at buffer {}.",
					error.localizedDescription(),
					command_buffer::SHADER_BINDING_TABLE_BINDING_INDEX,
				)
			});
		let hit_groups = if capturing {
			captured_names.iter().map(|name| state.functionHandleWithName(name).expect(
				"Metal capture pipeline has no closest-hit handle. The compiler did not export the linked function. Update Xcode and macOS, then retry the capture."
			)).collect()
		} else {
			functions
			.iter()
			.map(|function| {
				state.functionHandleWithBinaryFunction(function).expect(
					"Metal ray tracing pipeline linking returned no handle for a closest hit it links. The most likely cause is a fault in the Metal compiler. Update macOS, and report the pipeline if the fault persists.",
				)
			})
			.collect()
		};

		Pipeline {
			pipeline: PipelineState::RayTracing { state, hit_groups },
			layout,
		}
	}
}

impl Factory {
	/// Returns the capture label of a pipeline named `name`, or `None` when debug labels are off.
	fn label(&self, name: Option<&str>) -> Option<Retained<NSString>> {
		name.filter(|_| self.settings.debug_labels).map(NSString::from_str)
	}

	/// Returns (compiling once and caching) the closest-hit binary function for `hit_group` to avoid ms-scale recompiles on rebuilds.
	fn closest_hit_function(&mut self, hit_group: &crate::resources::pipelines::ShaderParameter) -> BinaryFunction {
		let index = hit_group.handle.index() as usize;
		let shader = &self.shaders[index];
		crate::resources::pipelines::ray_tracing::check_hit_group_stage("Metal", shader.name.as_deref(), shader.stage);

		if let Some((_, function)) = shader
			.binary_functions
			.iter()
			.find(|(constants, _)| **constants == *hit_group.specialization_map)
		{
			return function.clone();
		}

		let descriptor = mtl::MTL4BinaryFunctionDescriptor::new();
		// Disambiguate shared `besl_main` entry points by shader index and specialization count.
		let name = format!("{}.{index}.{}", shader.entry_point, shader.binary_functions.len());
		descriptor.setName(&NSString::from_str(&name));
		descriptor.setFunctionDescriptor(&build_metal4_function_descriptor(shader, hit_group.specialization_map));
		let function = self
			.compiler
			.newBinaryFunctionWithDescriptor_compilerTaskOptions_error(&descriptor, None)
			.unwrap_or_else(|error| {
				panic!(
					"Metal closest-hit compilation failed for shader {:?}: {}. The most likely cause is that the shader's function isn't declared [[visible]]. Declare the closest-hit function [[visible]] in its source.",
					shader.name,
					error.localizedDescription(),
				)
			});
		self.shaders[index]
			.binary_functions
			.push((hit_group.specialization_map.into(), function.clone()));
		function
	}
}

#[cfg(test)]
mod tests {
	use objc2_metal as mtl;
	use utils::Extent;

	use crate::resources::pipelines::raster::DepthCompare;

	#[test]
	#[should_panic(expected = "Metal vertex binding is reserved")]
	fn vertex_binding_fifteen_is_rejected() {
		super::validate_vertex_binding(15);
	}

	#[test]
	fn execution_width_multiple_check_handles_2d_and_missing_sizes() {
		assert!(!super::threadgroup_size_is_multiple_of_execution_width(None));
		assert!(!super::threadgroup_size_is_multiple_of_execution_width(Some(Extent::new(1, 1, 1))));
		assert!(!super::threadgroup_size_is_multiple_of_execution_width(Some(Extent::new(16, 1, 1))));
		assert!(!super::threadgroup_size_is_multiple_of_execution_width(Some(Extent::new(8, 3, 1))));
		assert!(super::threadgroup_size_is_multiple_of_execution_width(Some(Extent::new(32, 1, 1))));
		assert!(super::threadgroup_size_is_multiple_of_execution_width(Some(Extent::new(8, 4, 1))));
		assert!(super::threadgroup_size_is_multiple_of_execution_width(Some(Extent::new(128, 1, 1))));
	}

	#[test]
	fn depth_compare_maps_every_variant() {
		assert_eq!(super::utils::depth_compare(DepthCompare::GreaterEqual), mtl::MTLCompareFunction::GreaterEqual);
		assert_eq!(super::utils::depth_compare(DepthCompare::Equal), mtl::MTLCompareFunction::Equal);
		assert_eq!(super::utils::depth_compare(DepthCompare::NotEqual), mtl::MTLCompareFunction::NotEqual);
		assert_eq!(super::utils::depth_compare(DepthCompare::Greater), mtl::MTLCompareFunction::Greater);
		assert_eq!(super::utils::depth_compare(DepthCompare::Always), mtl::MTLCompareFunction::Always);
	}

	#[test]
	fn blend_factors_map_every_blend_mode() {
		use crate::resources::pipelines::raster::BlendMode;

		assert_eq!(super::blend_factors(BlendMode::None), None);
		assert_eq!(
			super::blend_factors(BlendMode::Alpha),
			Some((mtl::MTLBlendFactor::SourceAlpha, mtl::MTLBlendFactor::OneMinusSourceAlpha)),
		);
		assert_eq!(
			super::blend_factors(BlendMode::Premultiplied),
			Some((mtl::MTLBlendFactor::One, mtl::MTLBlendFactor::OneMinusSourceAlpha)),
		);
		assert_eq!(
			super::blend_factors(BlendMode::Additive),
			Some((mtl::MTLBlendFactor::One, mtl::MTLBlendFactor::One)),
		);
	}
}
