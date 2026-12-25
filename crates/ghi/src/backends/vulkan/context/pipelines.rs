use super::*;
use crate::backends::vulkan::pipeline_binaries::create_pipeline;

impl Context {
	/// Adds a built pipeline, with the layout its shaders' sets and push constants make, and returns the handle
	/// commands bind it with.
	pub(crate) fn add_pipeline(
		&mut self,
		pipeline: vk::Pipeline,
		layout: PipelineLayout,
	) -> graphics_hardware_interface::PipelineHandle {
		self.pipelines.push(Pipeline {
			pipeline,
			layout,
			screen: false,
			ray_tracing: None,
		});
		graphics_hardware_interface::PipelineHandle::from_index(self.pipelines.len() as u64 - 1)
	}

	/// Adds a built raster or screen pipeline and returns the handle commands bind it with.
	pub(crate) fn add_raster_pipeline(
		&mut self,
		pipeline: crate::backends::vulkan::RasterPipeline,
	) -> graphics_hardware_interface::PipelineHandle {
		let handle = self.add_pipeline(pipeline.pipeline, pipeline.layout);
		self.pipelines[handle.index() as usize].screen = pipeline.screen;
		handle
	}

	/// Adds a linked ray tracing pipeline and returns the handle commands bind it with.
	pub(crate) fn add_ray_tracing_pipeline(
		&mut self,
		pipeline: crate::backends::vulkan::ray_tracing::RayTracingPipeline,
	) -> graphics_hardware_interface::PipelineHandle {
		let handle = self.add_pipeline(pipeline.pipeline, pipeline.layout);
		self.pipelines[handle.index() as usize].ray_tracing = Some(Box::new(pipeline.state));
		handle
	}
}

/// Builds the layout of the sets and push constants that the shaders `parameters` name declare.
pub(super) fn shader_pipeline_layout(
	shaders: &[Shader],
	parameters: &[crate::resources::pipelines::ShaderParameter],
	push_constant_ranges: &[crate::resources::pipelines::PushConstantRange],
	properties: &vk::PhysicalDeviceDescriptorHeapPropertiesEXT<'_>,
) -> PipelineLayout {
	let stage_sets = parameters.iter().map(|parameter| {
		let shader = &shaders[parameter.handle.index() as usize];
		(shader.stage, &*shader.descriptor_sets)
	});
	crate::backends::vulkan::build_pipeline_layout(stage_sets, push_constant_ranges, properties)
}

/// The `StageList` type alias holds one value per shader stage without touching the heap for raster and compute
/// pipelines, which have at most a handful of stages.
pub(super) type StageList<T> = SmallVec<[T; 4]>;

/// Creates a pipeline from its shaders, reading their code only when the pipeline has to be compiled.
///
/// `create` gets the pipeline's stages and creates the pipeline from them with [`create_pipeline`]. Its first
/// argument is the stages that carry each shader's SPIR-V inline, so no shader module exists, and its second is the
/// same stages with each shader named by its identifier instead; pass them on as `compiled` and `identified`.
///
/// When every shader has an identifier, `create` first runs with the identified stages alone, which finds a
/// pipeline the cache holds without touching any code. Only when that reports `VK_PIPELINE_COMPILE_REQUIRED` does
/// `create` run again with the code, which each shader either keeps or was lent through
/// [`crate::resources::pipelines::ShaderParameter::with_code`]. Every stage gets its specialization constants, followed by the
/// pipeline index of each set its shader declares, and everything the stages point at lives until `create` returns.
///
/// # Panics
///
/// Panics when the pipeline has to be compiled and a shader that keeps no code was lent none.
pub(crate) fn with_shader_stages(
	shaders: &[Shader],
	parameters: &[crate::resources::pipelines::ShaderParameter],
	layout: &PipelineLayout,
	create: impl Fn(
		Option<&[vk::PipelineShaderStageCreateInfo<'_>]>,
		Option<&[vk::PipelineShaderStageCreateInfo<'_>]>,
	) -> Result<vk::Pipeline, vk::Result>,
) -> Result<vk::Pipeline, vk::Result> {
	let shaders = parameters.iter().map(|parameter| &shaders[parameter.handle.index() as usize]);

	let specializations = parameters
		.iter()
		.zip(shaders.clone())
		.map(|(parameter, shader)| {
			let (mut data, mut entries) = crate::backends::vulkan::utils::build_specialization_entries(parameter.specialization_map);
			crate::backends::vulkan::push_set_specializations(layout, &shader.descriptor_sets, &mut data, &mut entries);
			(data, entries)
		})
		.collect::<StageList<_>>();
	let specialization_infos = specializations
		.iter()
		.map(|(data, entries)| vk::SpecializationInfo::default().data(data).map_entries(entries))
		.collect::<StageList<_>>();
	let mappings = shaders
		.clone()
		.map(|shader| {
			let mut mappings = SmallVec::new();
			crate::backends::vulkan::push_binding_mappings(layout, &shader.descriptor_sets, &mut mappings);
			mappings
		})
		.collect::<StageList<_>>();
	// Each list of stages chains infos of its own, because chaining an info writes to it.
	let mapping_infos = || {
		mappings
			.iter()
			.map(|mappings| vk::ShaderDescriptorSetAndBindingMappingInfoEXT::default().mappings(mappings))
			.collect::<StageList<_>>()
	};
	let mut identified_mapping_infos = mapping_infos();
	let mut code_mapping_infos = mapping_infos();

	let mut identifiers = shaders
		.clone()
		.map(|shader| {
			let identifier = vk::PipelineShaderStageModuleIdentifierCreateInfoEXT::default();
			Some(identifier.identifier(shader.identifier.as_ref()?.bytes()))
		})
		.collect::<Option<StageList<_>>>();
	let identified_stages = identifiers
		.as_mut()
		.map(|identifiers| shader_stages(parameters, identifiers, &mut identified_mapping_infos, &specialization_infos));
	if let Some(identified_stages) = &identified_stages {
		match create(None, Some(identified_stages)) {
			Err(vk::Result::PIPELINE_COMPILE_REQUIRED) => {}
			result => return result,
		}
	}

	// Viewing lent code as words reads it only when it lies off a word boundary and has to be copied.
	let code = shaders
		.zip(parameters)
		.map(|(shader, parameter)| match &shader.code {
			Some(code) => Some(std::borrow::Cow::Borrowed(code.words())),
			None => parameter.code.and_then(crate::backends::vulkan::spirv_words),
		})
		.collect::<Option<StageList<_>>>()
		.expect("Shader code is unavailable. The most likely cause is that a shader created from a keyed source was used in a pipeline without lending its code through `ShaderParameter::with_code`.");
	let mut code = code
		.iter()
		.map(|code| vk::ShaderModuleCreateInfo::default().code(code))
		.collect::<StageList<_>>();
	let stages = shader_stages(parameters, &mut code, &mut code_mapping_infos, &specialization_infos);
	create(Some(&stages), identified_stages.as_deref())
}

/// Builds the stage create infos of a pipeline, each chained to its entry of `sources`, which tells the driver what
/// the shader is: its SPIR-V or its identifier. A stage whose entry of `mappings` maps any descriptor gets it chained
/// too.
fn shader_stages<'a, 'b: 'a, 'c: 'a, S>(
	parameters: &[crate::resources::pipelines::ShaderParameter],
	sources: &'a mut [S],
	mappings: &'a mut [vk::ShaderDescriptorSetAndBindingMappingInfoEXT<'b>],
	specialization_infos: &'a [vk::SpecializationInfo<'b>],
) -> StageList<vk::PipelineShaderStageCreateInfo<'a>>
where
	S: vk::Extends<vk::PipelineShaderStageCreateInfo<'a>> + vk::TaggedStructure<'c>,
{
	parameters
		.iter()
		.zip(sources)
		.zip(mappings)
		.zip(specialization_infos)
		.map(|(((parameter, source), mapping), specialization_info)| {
			let stage = vk::PipelineShaderStageCreateInfo::default()
				.push(source)
				.stage(parameter.stage.into())
				.name(c"main")
				.specialization_info(specialization_info);
			if mapping.mapping_count == 0 {
				stage
			} else {
				stage.push(mapping)
			}
		})
		.collect()
}

/// Creates a native raster pipeline from the shaders of `factory` and the descriptor-heap layout they need.
///
/// It only reads device state, so factories call it on compiler threads and contexts call it through their own.
pub(crate) fn build_raster_pipeline(
	factory: &crate::backends::vulkan::Device,
	builder: crate::resources::pipelines::raster::Builder,
) -> crate::backends::vulkan::RasterPipeline {
	use crate::resources::pipelines::raster::{BlendMode, CullMode, FaceWinding, FillMode};

	let shaders = &factory.shaders;
	let layout = shader_pipeline_layout(
		shaders,
		builder.shaders,
		builder.push_constant_ranges,
		&factory.descriptor_heap_properties,
	);
	let mut offset_per_binding = [0u32; 8]; // Assume 8 bindings max
	let vertex_input_attribute_descriptions = builder
		.vertex_elements
		.iter()
		.enumerate()
		.map(|(i, vertex_element)| {
			let offset = &mut offset_per_binding[vertex_element.binding as usize];
			let description = vk::VertexInputAttributeDescription::default()
				.binding(vertex_element.binding)
				.location(i as u32)
				.format(vertex_element.format.into())
				.offset(*offset);
			*offset += vertex_element.format.size() as u32;
			description
		})
		.collect::<SmallVec<[_; 16]>>();

	let binding_count = builder
		.vertex_elements
		.iter()
		.map(|vertex_element| vertex_element.binding as usize + 1)
		.max()
		.unwrap_or(0);
	let vertex_binding_descriptions = (0..binding_count)
		.map(|binding| {
			vk::VertexInputBindingDescription::default()
				.binding(binding as u32)
				.stride(offset_per_binding[binding])
				.input_rate(vk::VertexInputRate::VERTEX)
		})
		.collect::<SmallVec<[_; 8]>>();

	let vertex_input_state = vk::PipelineVertexInputStateCreateInfo::default()
		.vertex_attribute_descriptions(&vertex_input_attribute_descriptions)
		.vertex_binding_descriptions(&vertex_binding_descriptions);

	let color_targets = builder.render_targets.iter().filter(|target| !target.format.is_depth());
	let pipeline_color_blend_attachments = color_targets
		.clone()
		.map(|attachment| {
			let (blend_enable, src_color_blend_factor, dst_blend_factor) = match attachment.blend {
				BlendMode::None => (false, vk::BlendFactor::ONE, vk::BlendFactor::ZERO),
				BlendMode::Alpha => (true, vk::BlendFactor::SRC_ALPHA, vk::BlendFactor::ONE_MINUS_SRC_ALPHA),
				BlendMode::Premultiplied => (true, vk::BlendFactor::ONE, vk::BlendFactor::ONE_MINUS_SRC_ALPHA),
				BlendMode::Additive => (true, vk::BlendFactor::ONE, vk::BlendFactor::ONE),
			};
			// An unwritten attachment keeps what earlier draws of the pass wrote, which later draws read back.
			let color_write_mask = if attachment.writes {
				vk::ColorComponentFlags::RGBA
			} else {
				vk::ColorComponentFlags::empty()
			};
			vk::PipelineColorBlendAttachmentState::default()
				.color_write_mask(color_write_mask)
				.blend_enable(blend_enable)
				.src_color_blend_factor(src_color_blend_factor)
				.src_alpha_blend_factor(vk::BlendFactor::ONE)
				.dst_color_blend_factor(dst_blend_factor)
				.dst_alpha_blend_factor(dst_blend_factor)
				.color_blend_op(vk::BlendOp::ADD)
				.alpha_blend_op(vk::BlendOp::ADD)
		})
		.collect::<SmallVec<[_; 8]>>();
	let color_attachment_formats = color_targets
		.map(|target| to_format(target.format))
		.collect::<SmallVec<[_; 8]>>();

	let color_blend_state = vk::PipelineColorBlendStateCreateInfo::default()
		.logic_op(vk::LogicOp::COPY)
		.attachments(&pipeline_color_blend_attachments);

	let depth_attachment = builder.render_targets.iter().find(|target| target.format.is_depth());
	let mut rendering_info = vk::PipelineRenderingCreateInfo::default()
		.color_attachment_formats(&color_attachment_formats)
		.depth_attachment_format(depth_attachment.map_or(vk::Format::UNDEFINED, |target| to_format(target.format)));

	let depth_stencil_state = vk::PipelineDepthStencilStateCreateInfo::default()
		.depth_test_enable(true)
		.depth_write_enable(builder.depth_write)
		.depth_compare_op(match builder.depth_compare {
			crate::resources::pipelines::raster::DepthCompare::GreaterEqual => vk::CompareOp::GREATER_OR_EQUAL,
			crate::resources::pipelines::raster::DepthCompare::Equal => vk::CompareOp::EQUAL,
			crate::resources::pipelines::raster::DepthCompare::NotEqual => vk::CompareOp::NOT_EQUAL,
			crate::resources::pipelines::raster::DepthCompare::Greater => vk::CompareOp::GREATER,
			crate::resources::pipelines::raster::DepthCompare::Always => vk::CompareOp::ALWAYS,
		});

	let input_assembly_state = vk::PipelineInputAssemblyStateCreateInfo::default().topology(match builder.topology {
		crate::resources::pipelines::raster::PrimitiveTopology::TriangleList => vk::PrimitiveTopology::TRIANGLE_LIST,
		crate::resources::pipelines::raster::PrimitiveTopology::LineList => vk::PrimitiveTopology::LINE_LIST,
	});

	let viewports = [vk::Viewport::default().y(9.0).width(16.0).height(9.0).max_depth(1.0)];
	let scissors = [vk::Rect2D::default().extent(vk::Extent2D { width: 16, height: 9 })];
	let viewport_state = vk::PipelineViewportStateCreateInfo::default()
		.viewports(&viewports)
		.scissors(&scissors);

	let dynamic_state =
		vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&[vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR]);

	let rasterization_state = vk::PipelineRasterizationStateCreateInfo::default()
		.polygon_mode(match builder.fill_mode {
			FillMode::Solid => vk::PolygonMode::FILL,
			FillMode::Wireframe => vk::PolygonMode::LINE,
		})
		.cull_mode(match builder.cull_mode {
			CullMode::None => vk::CullModeFlags::NONE,
			CullMode::Front => vk::CullModeFlags::FRONT,
			CullMode::Back => vk::CullModeFlags::BACK,
		})
		.front_face(match builder.face_winding {
			FaceWinding::Clockwise => vk::FrontFace::CLOCKWISE,
			FaceWinding::CounterClockwise => vk::FrontFace::COUNTER_CLOCKWISE,
		})
		.line_width(1.0);

	let multisample_state = vk::PipelineMultisampleStateCreateInfo::default()
		.rasterization_samples(vk::SampleCountFlags::TYPE_1)
		.min_sample_shading(1.0);

	// On a device whose passes take a shading-rate attachment, every raster pipeline may draw in one: it keeps its own
	// 1 × 1 rate against the per-primitive rate, which draws never set, and the attachment's rate replaces the result.
	// A pass without an attachment reads 1 × 1 from it, so the same pipeline shades at full rate there.
	let mut shading_rate_state = vk::PipelineFragmentShadingRateStateCreateInfoKHR::default()
		.fragment_size(vk::Extent2D { width: 1, height: 1 })
		.combiner_ops([
			vk::FragmentShadingRateCombinerOpKHR::KEEP,
			vk::FragmentShadingRateCombinerOpKHR::REPLACE,
		]);
	let shading_rate_flags = if factory.shading_rate.is_some() {
		vk::PipelineCreateFlags2::RENDERING_FRAGMENT_SHADING_RATE_ATTACHMENT_KHR
	} else {
		vk::PipelineCreateFlags2::empty()
	};

	// The render pass and layout stay null because of VK_KHR_dynamic_rendering and descriptor heaps.
	let mut pipeline_create_info = vk::GraphicsPipelineCreateInfo::default()
		.vertex_input_state(&vertex_input_state)
		.color_blend_state(&color_blend_state)
		.input_assembly_state(&input_assembly_state)
		.viewport_state(&viewport_state)
		.dynamic_state(&dynamic_state)
		.rasterization_state(&rasterization_state)
		.multisample_state(&multisample_state)
		.push(&mut rendering_info);
	if depth_attachment.is_some() {
		pipeline_create_info = pipeline_create_info.depth_stencil_state(&depth_stencil_state);
	}
	if factory.shading_rate.is_some() {
		pipeline_create_info = pipeline_create_info.push(&mut shading_rate_state);
	}

	let pipeline = with_shader_stages(shaders, builder.shaders, &layout, |stages, identified_stages| {
		let compiled = stages.map(|stages| pipeline_create_info.stages(stages));
		let identified = identified_stages.map(|stages| pipeline_create_info.stages(stages));
		create_pipeline(
			factory.pipeline_binaries.as_deref(),
			shading_rate_flags,
			compiled.as_ref(),
			identified.as_ref(),
			|create_info| {
				unsafe {
					factory
						.device
						.create_graphics_pipelines(vk::PipelineCache::null(), std::slice::from_ref(create_info), None)
				}
				.map(|pipelines| pipelines[0])
				.map_err(|(_, result)| result)
			},
		)
	})
	.expect(
		"Vulkan raster pipeline creation failed. The most likely cause is a shader interface that does not match the render targets.",
	);

	crate::backends::vulkan::RasterPipeline {
		pipeline,
		layout,
		screen: builder.is_screen(),
	}
}

/// Creates a native compute pipeline that reads its descriptor sets from the descriptor heaps.
///
/// Like [`build_raster_pipeline`], it only reads device state, so factories and contexts share it.
pub(crate) fn build_compute_pipeline(
	factory: &crate::backends::vulkan::Device,
	builder: crate::resources::pipelines::compute::Builder,
) -> crate::backends::vulkan::ComputePipeline {
	let shaders = &factory.shaders;
	let parameters = std::slice::from_ref(&builder.shader);
	let layout = shader_pipeline_layout(
		shaders,
		parameters,
		builder.push_constant_ranges,
		&factory.descriptor_heap_properties,
	);

	let pipeline = with_shader_stages(shaders, parameters, &layout, |stages, identified_stages| {
		let create_info = vk::ComputePipelineCreateInfo::default().layout(vk::PipelineLayout::null());
		let compiled = stages.map(|stages| create_info.stage(stages[0]));
		let identified = identified_stages.map(|stages| create_info.stage(stages[0]));
		create_pipeline(
			factory.pipeline_binaries.as_deref(),
			vk::PipelineCreateFlags2::empty(),
			compiled.as_ref(),
			identified.as_ref(),
			|create_info| {
				unsafe {
					factory
						.device
						.create_compute_pipelines(vk::PipelineCache::null(), std::slice::from_ref(create_info), None)
				}
				.map(|pipelines| pipelines[0])
				.map_err(|(_, result)| result)
			},
		)
	})
	.expect(
		"Vulkan descriptor-heap compute pipeline creation failed. The most likely cause is an invalid specialization constant.",
	);

	crate::backends::vulkan::ComputePipeline { pipeline, layout }
}
