//! DX12 root signatures, pipeline layouts, and graphics/mesh/compute/ray-tracing PSO compilation on [`Factory`].

use ::utils::hash::HashMap;
use smallvec::SmallVec;
use windows::Win32::Graphics::Direct3D12::{self as d3d12, *};
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::{BOOL, HSTRING, PCWSTR};

use super::*;
use crate::backends::dx12::dred::device_removed_report;
use crate::backends::dx12::ray_tracing::{IDENTIFIER_SIZE, RayTracingState};
use crate::DataTypes;

/// The most sets one stage can read. Their bases fill at most eight `uint4` root-constant vectors at `b1, space0`.
const MAX_STAGE_SETS: usize = crate::resources::shader::MAX_DESCRIPTOR_SETS;

/// The most 32-bit values a D3D12 root signature holds.
const MAX_ROOT_SIGNATURE_DWORDS: u32 = 64;

/// The name every generated ray-tracing library's entry point has, which each library export renames.
const RT_ENTRY_POINT: &str = "besl_main";

/// The export name of the ray generation shader.
const RAY_GENERATION_EXPORT: &str = "besl_ray_generation";

#[repr(C, align(8))]
struct PipelineStateStreamSubobject<T> {
	subobject_type: D3D12_PIPELINE_STATE_SUBOBJECT_TYPE,
	value: T,
}

#[repr(C)]
struct MeshPipelineStateStream {
	root_signature: PipelineStateStreamSubobject<Option<ID3D12RootSignature>>,
	amplification_shader: PipelineStateStreamSubobject<D3D12_SHADER_BYTECODE>,
	mesh_shader: PipelineStateStreamSubobject<D3D12_SHADER_BYTECODE>,
	pixel_shader: PipelineStateStreamSubobject<D3D12_SHADER_BYTECODE>,
	blend: PipelineStateStreamSubobject<D3D12_BLEND_DESC>,
	sample_mask: PipelineStateStreamSubobject<u32>,
	rasterizer: PipelineStateStreamSubobject<D3D12_RASTERIZER_DESC>,
	depth_stencil: PipelineStateStreamSubobject<D3D12_DEPTH_STENCIL_DESC>,
	depth_stencil_format: PipelineStateStreamSubobject<DXGI_FORMAT>,
	render_targets: PipelineStateStreamSubobject<D3D12_RT_FORMAT_ARRAY>,
	sample_desc: PipelineStateStreamSubobject<DXGI_SAMPLE_DESC>,
	node_mask: PipelineStateStreamSubobject<u32>,
	flags: PipelineStateStreamSubobject<D3D12_PIPELINE_STATE_FLAGS>,
}

impl Factory {
	/// Returns how many root constants hold the bases of `set_count` sets: two per set, in whole `uint4` vectors, as
	/// the shader declares them.
	pub(crate) fn set_base_dwords(set_count: usize) -> u32 {
		(set_count.div_ceil(2) * 4) as u32
	}

	/// Compiles a raster pipeline from this factory's shaders without adding it to a context.
	pub(crate) fn compile_raster_pipeline(&mut self, builder: pipelines::raster::Builder) -> CompiledPipeline {
		let layout = self.pipeline_layout(builder.shaders, builder.push_constant_ranges);
		let pipeline_state = self.create_graphics_pipeline_state(&layout.root_signature, &builder);
		self.name_object(&pipeline_state, builder.name);
		let mut vertex_strides = SmallVec::<[u32; 4]>::new();
		for element in builder.vertex_elements {
			let slot = element.binding as usize;
			if vertex_strides.len() <= slot {
				vertex_strides.resize(slot + 1, 0);
			}
			vertex_strides[slot] += element.format.size() as u32;
		}
		CompiledPipeline {
			layout,
			kind: PipelineKind::Raster,
			native: NativePipeline::State(pipeline_state),
			has_mesh_shader: builder.shaders.iter().any(|shader| matches!(shader.stage, ShaderTypes::Mesh)),
			screen: builder.is_screen(),
			topology: builder.topology,
			vertex_strides,
		}
	}

	/// Compiles a screen pipeline from this factory's shaders.
	pub(crate) fn compile_screen_pipeline(&mut self, builder: pipelines::screen::Builder) -> CompiledPipeline {
		let vertex = self
			.screen_vertex
			.unwrap_or_else(|| crate::resources::pipelines::screen::create_vertex_shader(self));
		self.screen_vertex = Some(vertex);
		self.compile_raster_pipeline(builder.raster(&builder.stages(&vertex)))
	}

	/// Compiles a compute pipeline from this factory's shaders.
	pub(crate) fn compile_compute_pipeline(&mut self, builder: pipelines::compute::Builder) -> CompiledPipeline {
		let layout = self.pipeline_layout(std::slice::from_ref(&builder.shader), builder.push_constant_ranges);
		let pipeline_state = self.create_compute_pipeline_state(&layout.root_signature, builder.shader);
		self.name_object(&pipeline_state, builder.name);
		CompiledPipeline {
			layout,
			kind: PipelineKind::Compute,
			native: NativePipeline::State(pipeline_state),
			has_mesh_shader: false,
			screen: false,
			topology: pipelines::raster::PrimitiveTopology::TriangleList,
			vertex_strides: SmallVec::new(),
		}
	}

	/// Compiles a ray tracing pipeline from this factory's shaders.
	pub(crate) fn compile_ray_tracing_pipeline(&mut self, builder: pipelines::ray_tracing::Builder) -> CompiledPipeline {
		self.require_ray_tracing("create a ray tracing pipeline");
		crate::resources::pipelines::ray_tracing::check_hit_group_count("DX12", builder.hit_groups.len());
		let layout =
			self.ray_tracing_pipeline_layout(&builder.ray_generation, builder.hit_groups, builder.push_constant_ranges);
		let state = self.create_ray_tracing_state(&layout.root_signature, &builder);
		CompiledPipeline {
			layout,
			kind: PipelineKind::RayTracing,
			native: NativePipeline::RayTracing(Box::new(state)),
			has_mesh_shader: false,
			screen: false,
			topology: pipelines::raster::PrimitiveTopology::TriangleList,
			vertex_strides: SmallVec::new(),
		}
	}

	/// Returns the visibility of a stage's root parameters.
	fn stage_visibility(stage: ShaderTypes) -> D3D12_SHADER_VISIBILITY {
		match stage {
			ShaderTypes::Vertex => D3D12_SHADER_VISIBILITY_VERTEX,
			ShaderTypes::Fragment | ShaderTypes::Screen => D3D12_SHADER_VISIBILITY_PIXEL,
			ShaderTypes::Task => D3D12_SHADER_VISIBILITY_AMPLIFICATION,
			ShaderTypes::Mesh => D3D12_SHADER_VISIBILITY_MESH,
			ShaderTypes::Compute | ShaderTypes::RayGen | ShaderTypes::ClosestHit => D3D12_SHADER_VISIBILITY_ALL,
			ShaderTypes::Tile => crate::resources::pipelines::tile::unsupported("DX12"),
		}
	}

	/// Builds a pipeline's layout from the sets its stages declare: one root-constant parameter per stage that reads a
	/// set, holding a resource and a sampler base for each of its set positions, after the push constants.
	fn pipeline_layout(
		&mut self,
		shaders: &[pipelines::ShaderParameter],
		push_constant_ranges: &[PushConstantRange],
	) -> NativePipelineLayout {
		let push_constant_dwords = Self::push_constant_dwords(push_constant_ranges);
		let mut root_parameter = u32::from(push_constant_dwords != 0);

		let mut sets = SmallVec::<[PipelineSet; 4]>::new();
		let mut stages = SmallVec::<[StageSets; 3]>::new();
		let mut key = RootSignatureKey {
			push_constant_dwords,
			stages: SmallVec::new(),
		};
		for parameter in shaders {
			let shader = &self.shaders[parameter.handle.index() as usize];
			let Some(set_count) = shader
				.descriptor_sets
				.iter()
				.rposition(|set| set.used() != 0)
				.map(|position| position + 1)
			else {
				continue;
			};
			assert!(
				set_count <= MAX_STAGE_SETS,
				"Too many descriptor sets in a DX12 {:?} shader. The most likely cause is that the shader reads a set at position {} where the root constants hold {MAX_STAGE_SETS}. Merge layouts so the shader reads at most {MAX_STAGE_SETS} sets.",
				shader.stage,
				set_count - 1,
			);

			let mut stage_sets = SmallVec::<[Option<u8>; 8]>::with_capacity(set_count);
			for shader_set in &shader.descriptor_sets[..set_count] {
				if shader_set.used() == 0 {
					stage_sets.push(None);
					continue;
				}
				let identity = shader_set.layout().identity();
				let index = match sets.iter().position(|set| set.layout.identity() == identity) {
					Some(index) => {
						sets[index].used |= shader_set.used();
						index
					}
					None => {
						sets.push(PipelineSet {
							layout: shader_set.layout().clone(),
							used: shader_set.used(),
						});
						sets.len() - 1
					}
				};
				stage_sets.push(Some(index as u8));
			}

			let dwords = Self::set_base_dwords(set_count);
			key.stages.push((Self::stage_visibility(shader.stage).0, dwords));
			stages.push(StageSets {
				root_parameter,
				sets: stage_sets,
			});
			root_parameter += 1;
		}

		self.native_pipeline_layout(key, sets, stages, push_constant_ranges)
	}

	/// Builds a ray tracing pipeline's global layout from the ray generation shader and hit-group shader sets.
	fn ray_tracing_pipeline_layout(
		&mut self,
		ray_generation: &pipelines::ShaderParameter,
		hit_groups: &[pipelines::ShaderParameter],
		push_constant_ranges: &[PushConstantRange],
	) -> NativePipelineLayout {
		let push_constant_dwords = Self::push_constant_dwords(push_constant_ranges);
		let declared = &self.shaders[ray_generation.handle.index() as usize].descriptor_sets;
		assert!(
			declared.len() <= MAX_STAGE_SETS,
			"Too many descriptor sets in a DX12 ray generation shader. The most likely cause is that the shader declares {} sets where the root constants hold {MAX_STAGE_SETS}. Merge layouts so the shader declares at most {MAX_STAGE_SETS} sets.",
			declared.len(),
		);
		let mut sets = declared
			.iter()
			.map(|set| PipelineSet {
				layout: set.layout().clone(),
				used: set.used(),
			})
			.collect::<SmallVec<[PipelineSet; 4]>>();
		for hit_group in hit_groups {
			let hit_sets = &self.shaders[hit_group.handle.index() as usize].descriptor_sets;
			crate::resources::shader::check_ray_tracing_set_prefix("DX12", declared, hit_sets);
			for (set, hit_set) in sets.iter_mut().zip(hit_sets) {
				set.used |= hit_set.used();
			}
		}

		let mut key = RootSignatureKey {
			push_constant_dwords,
			stages: SmallVec::new(),
		};
		let mut stages = SmallVec::<[StageSets; 3]>::new();
		if !sets.is_empty() {
			key.stages
				.push((D3D12_SHADER_VISIBILITY_ALL.0, Self::set_base_dwords(sets.len())));
			stages.push(StageSets {
				root_parameter: u32::from(push_constant_dwords != 0),
				sets: (0..sets.len() as u8).map(Some).collect(),
			});
		}
		self.native_pipeline_layout(key, sets, stages, push_constant_ranges)
	}

	fn push_constant_dwords(push_constant_ranges: &[PushConstantRange]) -> u32 {
		crate::resources::shader::push_constant_size(push_constant_ranges).div_ceil(4)
	}

	fn native_pipeline_layout(
		&mut self,
		key: RootSignatureKey,
		sets: SmallVec<[PipelineSet; 4]>,
		stages: SmallVec<[StageSets; 3]>,
		push_constant_ranges: &[PushConstantRange],
	) -> NativePipelineLayout {
		let push_constant_dwords = key.push_constant_dwords;
		let root_signature = match self.root_signatures.get(&key) {
			Some(root_signature) => root_signature.clone(),
			None => {
				let root_signature = self.create_root_signature(&key).expect(
					"Failed to create a DX12 root signature. The most likely cause is an incompatible Agility SDK runtime or a removed device. Check the logged serialization diagnostics.",
				);
				self.root_signatures.insert(key, root_signature.clone());
				root_signature
			}
		};

		NativePipelineLayout {
			root_signature,
			sets,
			stages,
			push_constant_root: (push_constant_dwords != 0).then_some(0),
			push_constant_ranges: push_constant_ranges.into(),
		}
	}

	fn create_root_signature(&self, key: &RootSignatureKey) -> Option<ID3D12RootSignature> {
		let total_dwords = key.push_constant_dwords + key.stages.iter().map(|(_, dwords)| dwords).sum::<u32>();
		assert!(
			total_dwords <= MAX_ROOT_SIGNATURE_DWORDS,
			"DX12 root signature exceeds {MAX_ROOT_SIGNATURE_DWORDS} DWORDs ({total_dwords}). The most likely cause is that the push constants and the set bases of every stage don't fit together. Shrink the push constants or have the stages read fewer sets."
		);

		let root_constants = |register: u32, values: u32, visibility: D3D12_SHADER_VISIBILITY| D3D12_ROOT_PARAMETER1 {
			ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
			Anonymous: D3D12_ROOT_PARAMETER1_0 {
				Constants: D3D12_ROOT_CONSTANTS {
					ShaderRegister: register,
					RegisterSpace: 0,
					Num32BitValues: values,
				},
			},
			ShaderVisibility: visibility,
		};
		let mut parameters = SmallVec::<[D3D12_ROOT_PARAMETER1; 4]>::new();
		if key.push_constant_dwords != 0 {
			parameters.push(root_constants(0, key.push_constant_dwords, D3D12_SHADER_VISIBILITY_ALL));
		}
		for &(visibility, dwords) in &key.stages {
			parameters.push(root_constants(1, dwords, D3D12_SHADER_VISIBILITY(visibility)));
		}

		let desc = D3D12_ROOT_SIGNATURE_DESC2 {
			NumParameters: parameters.len() as u32,
			pParameters: if parameters.is_empty() {
				std::ptr::null()
			} else {
				parameters.as_ptr()
			},
			NumStaticSamplers: 0,
			pStaticSamplers: std::ptr::null(),
			Flags: D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT
				| D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED
				| D3D12_ROOT_SIGNATURE_FLAG_SAMPLER_HEAP_DIRECTLY_INDEXED,
		};
		let versioned_desc = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
			Version: D3D_ROOT_SIGNATURE_VERSION_1_2,
			Anonymous: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 { Desc_1_2: desc },
		};
		let mut blob = None;
		let mut error_blob = None;
		let serialization_result = unsafe {
			self.device_configuration
				.SerializeVersionedRootSignature(&versioned_desc, &mut blob, Some(&mut error_blob))
		};
		if let Err(error) = serialization_result {
			let details = if let Some(error_blob) = error_blob {
				match Self::d3d_blob_bytes(&error_blob) {
					Ok(message) => String::from_utf8_lossy(message).into_owned(),
					Err(reason) => reason.to_string(),
				}
			} else {
				"DX12 returned no serialization diagnostics.".to_string()
			};
			self.log_dx12_error(format!(
				"Failed to serialize DX12 root signature. The most likely cause is an invalid root parameter or an incompatible Agility SDK runtime. Update the Agility SDK to one with root signature 1.2. Error: {error:?}. {details}"
			));
			return None;
		}
		let Some(blob) = blob else {
			self.log_dx12_error(
				"DX12 root-signature serialization returned no data. The most likely cause is an incompatible Agility SDK runtime. Update the Agility SDK to one with root signature 1.2.",
			);
			return None;
		};
		let bytes = match Self::d3d_blob_bytes(&blob) {
			Ok([]) => {
				self.log_dx12_error(
					"DX12 root-signature serialization returned empty data. The most likely cause is an incompatible Agility SDK runtime. Update the Agility SDK to one with root signature 1.2.",
				);
				return None;
			}
			Ok(bytes) => bytes,
			Err(reason) => {
				self.log_dx12_error(reason);
				return None;
			}
		};
		match unsafe { self.device.CreateRootSignature(0, bytes) } {
			Ok(root_signature) => Some(root_signature),
			Err(error) => {
				let removed_reason = unsafe { self.device.GetDeviceRemovedReason() };
				self.log_dx12_error(format!(
					"Failed to create DX12 root signature. The most likely cause is an invalid serialized layout or a removed device. Check the device removed reason. Parameters: {}, error: {error:?}, device removed reason: {removed_reason:?}",
					parameters.len(),
				));
				None
			}
		}
	}

	fn d3d_blob_bytes(blob: &windows::Win32::Graphics::Direct3D::ID3DBlob) -> Result<&[u8], &'static str> {
		let byte_len = unsafe { blob.GetBufferSize() };
		if byte_len == 0 {
			return Ok(&[]);
		}
		let bytes = unsafe { blob.GetBufferPointer() }.cast::<u8>();
		if bytes.is_null() {
			return Err(
				"DX12 returned a null pointer for nonempty serialized root-signature data. The most likely cause is an invalid runtime response. Restart the application, and update the graphics driver if it repeats.",
			);
		}
		Ok(unsafe { std::slice::from_raw_parts(bytes, byte_len) })
	}

	fn create_graphics_pipeline_state(
		&mut self,
		root_signature: &ID3D12RootSignature,
		builder: &pipelines::raster::Builder,
	) -> ID3D12PipelineState {
		if builder.shaders.iter().any(|shader| matches!(shader.stage, ShaderTypes::Mesh)) {
			return self.create_mesh_pipeline_state(root_signature, builder);
		}

		let vertex_shader = self.required_stage_dxil(builder.shaders, ShaderTypes::Vertex, "raster");
		let pixel_stage = if builder.is_screen() {
			ShaderTypes::Screen
		} else {
			ShaderTypes::Fragment
		};
		let fragment_shader = self.required_stage_dxil(builder.shaders, pixel_stage, "raster");

		let mut input_elements = Vec::with_capacity(builder.vertex_elements.len());
		let mut byte_offsets_by_slot = HashMap::<u32, u32>::default();
		for (index, element) in builder.vertex_elements.iter().enumerate() {
			let offset = byte_offsets_by_slot.entry(element.binding).or_insert(0);
			input_elements.push(D3D12_INPUT_ELEMENT_DESC {
				SemanticName: windows::core::s!("TEXCOORD"),
				SemanticIndex: index as u32,
				Format: Self::vertex_format(element.format).unwrap_or_else(|| {
					panic!("Failed to create a DX12 raster pipeline: vertex element {index} has a type DX12 can't read as a vertex attribute. The most likely cause is an 8- or 16-bit element type. Declare the element as a 32-bit type.")
				}),
				InputSlot: element.binding,
				AlignedByteOffset: *offset,
				InputSlotClass: D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA,
				InstanceDataStepRate: 0,
			});
			*offset += element.format.size() as u32;
		}

		let (blend, render_targets, depth_stencil_format) =
			Self::render_target_state(builder, D3D12_RENDER_TARGET_BLEND_DESC::default());

		let mut desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
			pRootSignature: std::mem::ManuallyDrop::new(Some(root_signature.clone())),
			VS: Self::shader_bytecode(vertex_shader),
			PS: Self::shader_bytecode(fragment_shader),
			DS: D3D12_SHADER_BYTECODE::default(),
			HS: D3D12_SHADER_BYTECODE::default(),
			GS: D3D12_SHADER_BYTECODE::default(),
			StreamOutput: Default::default(),
			BlendState: blend,
			SampleMask: u32::MAX,
			RasterizerState: Self::rasterizer_desc(builder),
			DepthStencilState: Self::depth_stencil_desc(depth_stencil_format, builder.depth_write, builder.depth_compare),
			InputLayout: D3D12_INPUT_LAYOUT_DESC {
				pInputElementDescs: if input_elements.is_empty() {
					std::ptr::null()
				} else {
					input_elements.as_ptr()
				},
				NumElements: input_elements.len() as u32,
			},
			IBStripCutValue: D3D12_INDEX_BUFFER_STRIP_CUT_VALUE_DISABLED,
			PrimitiveTopologyType: match builder.topology {
				pipelines::raster::PrimitiveTopology::TriangleList => D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
				pipelines::raster::PrimitiveTopology::LineList => D3D12_PRIMITIVE_TOPOLOGY_TYPE_LINE,
			},
			NumRenderTargets: render_targets.NumRenderTargets,
			RTVFormats: render_targets.RTFormats,
			DSVFormat: depth_stencil_format,
			SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
			NodeMask: 0,
			CachedPSO: D3D12_CACHED_PIPELINE_STATE::default(),
			Flags: D3D12_PIPELINE_STATE_FLAG_NONE,
		};

		let pipeline_state = unsafe { self.device.CreateGraphicsPipelineState::<ID3D12PipelineState>(&desc) };
		unsafe { std::mem::ManuallyDrop::drop(&mut desc.pRootSignature) };
		self.finish_graphics_pipeline_state("graphics", pipeline_state)
	}

	fn create_mesh_pipeline_state(
		&mut self,
		root_signature: &ID3D12RootSignature,
		builder: &pipelines::raster::Builder,
	) -> ID3D12PipelineState {
		let optional_stage = |stage: ShaderTypes| {
			if builder
				.shaders
				.iter()
				.any(|shader| std::mem::discriminant(&shader.stage) == std::mem::discriminant(&stage))
			{
				self.required_stage_dxil(builder.shaders, stage, "mesh")
			} else {
				&[]
			}
		};
		let task_shader = optional_stage(ShaderTypes::Task);
		let fragment_shader = optional_stage(ShaderTypes::Fragment);
		let mesh_shader = self.required_stage_dxil(builder.shaders, ShaderTypes::Mesh, "mesh");

		let (blend, render_targets, depth_stencil_format) =
			Self::render_target_state(builder, Self::render_target_blend_desc(pipelines::raster::BlendMode::None));

		let mut stream = MeshPipelineStateStream {
			root_signature: PipelineStateStreamSubobject {
				subobject_type: D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE,
				value: Some(root_signature.clone()),
			},
			amplification_shader: PipelineStateStreamSubobject {
				subobject_type: D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_AS,
				value: Self::shader_bytecode(task_shader),
			},
			mesh_shader: PipelineStateStreamSubobject {
				subobject_type: D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS,
				value: Self::shader_bytecode(mesh_shader),
			},
			pixel_shader: PipelineStateStreamSubobject {
				subobject_type: D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS,
				value: Self::shader_bytecode(fragment_shader),
			},
			blend: PipelineStateStreamSubobject {
				subobject_type: D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_BLEND,
				value: blend,
			},
			sample_mask: PipelineStateStreamSubobject {
				subobject_type: D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_MASK,
				value: u32::MAX,
			},
			rasterizer: PipelineStateStreamSubobject {
				subobject_type: D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER,
				value: Self::rasterizer_desc(builder),
			},
			depth_stencil: PipelineStateStreamSubobject {
				subobject_type: D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL,
				value: Self::depth_stencil_desc(depth_stencil_format, builder.depth_write, builder.depth_compare),
			},
			depth_stencil_format: PipelineStateStreamSubobject {
				subobject_type: D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL_FORMAT,
				value: depth_stencil_format,
			},
			render_targets: PipelineStateStreamSubobject {
				subobject_type: D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS,
				value: render_targets,
			},
			sample_desc: PipelineStateStreamSubobject {
				subobject_type: D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_DESC,
				value: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
			},
			node_mask: PipelineStateStreamSubobject {
				subobject_type: D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_NODE_MASK,
				value: 0,
			},
			flags: PipelineStateStreamSubobject {
				subobject_type: D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_FLAGS,
				value: D3D12_PIPELINE_STATE_FLAG_NONE,
			},
		};
		let desc = D3D12_PIPELINE_STATE_STREAM_DESC {
			SizeInBytes: std::mem::size_of::<MeshPipelineStateStream>(),
			pPipelineStateSubobjectStream: (&mut stream as *mut MeshPipelineStateStream).cast(),
		};
		let pipeline_state = unsafe { self.device.CreatePipelineState::<ID3D12PipelineState>(&desc) };
		self.finish_graphics_pipeline_state("mesh", pipeline_state)
	}

	fn finish_graphics_pipeline_state(
		&mut self,
		kind: &str,
		pipeline_state: windows::core::Result<ID3D12PipelineState>,
	) -> ID3D12PipelineState {
		match pipeline_state {
			Ok(pipeline_state) => pipeline_state,
			Err(error) => {
				let report = device_removed_report(&self.device);
				self.log_dx12_error(format!("Failed to create DX12 {kind} pipeline state: {error:?}. {report}"));
				panic!(
					"Failed to create a DX12 {kind} pipeline state: {error:?}. The most likely cause is a shader whose interface does not match the pipeline's root signature, vertex layout, or render target formats. Run with validation enabled; the debug layer logs the mismatch."
				);
			}
		}
	}

	fn create_compute_pipeline_state(
		&mut self,
		root_signature: &ID3D12RootSignature,
		shader_parameter: pipelines::ShaderParameter,
	) -> ID3D12PipelineState {
		let dxil = self.required_dxil(&shader_parameter, "compute");
		let mut desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
			pRootSignature: std::mem::ManuallyDrop::new(Some(root_signature.clone())),
			CS: Self::shader_bytecode(dxil),
			NodeMask: 0,
			CachedPSO: D3D12_CACHED_PIPELINE_STATE::default(),
			Flags: D3D12_PIPELINE_STATE_FLAG_NONE,
		};

		let pipeline_state = unsafe { self.device.CreateComputePipelineState::<ID3D12PipelineState>(&desc) };
		unsafe { std::mem::ManuallyDrop::drop(&mut desc.pRootSignature) };
		pipeline_state.unwrap_or_else(|error| {
			let report = device_removed_report(&self.device);
			self.log_dx12_error(format!("Failed to create DX12 compute pipeline state: {error:?}. {report}"));
			panic!(
				"Failed to create a DX12 compute pipeline state: {error:?}. The most likely cause is a shader whose resources do not match the pipeline's root signature. Run with validation enabled; the debug layer logs the mismatch."
			);
		})
	}

	fn create_ray_tracing_state(
		&mut self,
		root_signature: &ID3D12RootSignature,
		builder: &pipelines::ray_tracing::Builder,
	) -> RayTracingState {
		fn library_failure(stage: &str) -> ! {
			panic!(
				"DX12 ray tracing pipeline creation failed because the {stage} shader has no DXIL. The most likely cause is that its HLSL failed to compile, or that it was baked for another platform. Check the logged compiler errors, and bake the shader for DX12."
			)
		}
		// Hit groups that share a shader and its constants share one library.
		let mut libraries = vec![(
			HSTRING::from(RAY_GENERATION_EXPORT),
			self.shader_dxil(&builder.ray_generation)
				.unwrap_or_else(|| library_failure("ray generation")),
		)];
		let mut library_keys = Vec::<(ShaderHandle, &[pipelines::SpecializationMapEntry])>::new();
		let mut hit_group_libraries = Vec::with_capacity(builder.hit_groups.len());
		for hit_group in builder.hit_groups {
			let key = (*hit_group.handle, hit_group.specialization_map);
			let same = |(handle, map): &(ShaderHandle, &[pipelines::SpecializationMapEntry])| {
				*handle == key.0
					&& map.len() == key.1.len()
					&& map
						.iter()
						.zip(key.1)
						.all(|(a, b)| a.constant_id == b.constant_id && a.r#type == b.r#type && a.value == b.value)
			};
			let library = match library_keys.iter().position(same) {
				Some(index) => index + 1,
				None => {
					let dxil = self.shader_dxil(hit_group).unwrap_or_else(|| library_failure("closest-hit"));
					libraries.push((HSTRING::from(format!("besl_closest_hit_{}", library_keys.len())), dxil));
					library_keys.push(key);
					library_keys.len()
				}
			};
			hit_group_libraries.push(library);
		}

		let entry_point = HSTRING::from(RT_ENTRY_POINT);
		let exports = libraries
			.iter()
			.map(|(name, _)| d3d12::D3D12_EXPORT_DESC {
				Name: PCWSTR(name.as_ptr()),
				ExportToRename: PCWSTR(entry_point.as_ptr()),
				Flags: d3d12::D3D12_EXPORT_FLAG_NONE,
			})
			.collect::<Vec<_>>();
		let library_descs = libraries
			.iter()
			.zip(&exports)
			.map(|((_, dxil), export)| d3d12::D3D12_DXIL_LIBRARY_DESC {
				DXILLibrary: Self::shader_bytecode(dxil),
				NumExports: 1,
				pExports: export,
			})
			.collect::<Vec<_>>();
		let shader_config = d3d12::D3D12_RAYTRACING_SHADER_CONFIG {
			MaxPayloadSizeInBytes: 4,
			MaxAttributeSizeInBytes: 8,
		};
		let pipeline_config = d3d12::D3D12_RAYTRACING_PIPELINE_CONFIG {
			MaxTraceRecursionDepth: 0,
		};
		let mut global_root_signature = d3d12::D3D12_GLOBAL_ROOT_SIGNATURE {
			pGlobalRootSignature: std::mem::ManuallyDrop::new(Some(root_signature.clone())),
		};
		let subobject = |r#type, desc: *const std::ffi::c_void| d3d12::D3D12_STATE_SUBOBJECT {
			Type: r#type,
			pDesc: desc,
		};
		let mut subobjects = library_descs
			.iter()
			.map(|desc| {
				subobject(
					d3d12::D3D12_STATE_SUBOBJECT_TYPE_DXIL_LIBRARY,
					(desc as *const d3d12::D3D12_DXIL_LIBRARY_DESC).cast(),
				)
			})
			.collect::<Vec<_>>();
		subobjects.push(subobject(
			d3d12::D3D12_STATE_SUBOBJECT_TYPE_RAYTRACING_SHADER_CONFIG,
			(&shader_config as *const d3d12::D3D12_RAYTRACING_SHADER_CONFIG).cast(),
		));
		subobjects.push(subobject(
			d3d12::D3D12_STATE_SUBOBJECT_TYPE_RAYTRACING_PIPELINE_CONFIG,
			(&pipeline_config as *const d3d12::D3D12_RAYTRACING_PIPELINE_CONFIG).cast(),
		));
		subobjects.push(subobject(
			d3d12::D3D12_STATE_SUBOBJECT_TYPE_GLOBAL_ROOT_SIGNATURE,
			(&global_root_signature as *const d3d12::D3D12_GLOBAL_ROOT_SIGNATURE).cast(),
		));
		let desc = d3d12::D3D12_STATE_OBJECT_DESC {
			Type: d3d12::D3D12_STATE_OBJECT_TYPE_RAYTRACING_PIPELINE,
			NumSubobjects: subobjects.len() as u32,
			pSubobjects: subobjects.as_ptr(),
		};
		// SAFETY: Every subobject points into a value that lives until the call returns, and the call copies them.
		let state_object = unsafe { self.device.CreateStateObject::<d3d12::ID3D12StateObject>(&desc) };
		unsafe { std::mem::ManuallyDrop::drop(&mut global_root_signature.pGlobalRootSignature) };
		let state_object = state_object.unwrap_or_else(|error| {
			self.drain_debug_messages();
			panic!(
				"DX12 ray tracing pipeline creation failed: {error:?}. The most likely cause is a shader that wasn't compiled as a DXIL library, or one whose sets the pipeline layout doesn't match. Check the logged debug layer messages, and bake ray tracing shaders with the lib_6_9 profile."
			)
		});
		self.name_object(&state_object, builder.name);
		let properties = state_object.cast::<d3d12::ID3D12StateObjectProperties>().expect(
			"DX12 ray tracing state object has no properties interface. The most likely cause is an outdated Agility SDK runtime.",
		);
		let identifier = |name: &HSTRING| -> [u8; IDENTIFIER_SIZE] {
			let pointer = unsafe { properties.GetShaderIdentifier(name) };
			assert!(
				!pointer.is_null(),
				"DX12 ray tracing state object exports no shader named {name}. The most likely cause is a library whose entry point isn't named {RT_ENTRY_POINT}. Generate ray tracing shaders with the BESL HLSL generator."
			);
			unsafe { std::ptr::read_unaligned(pointer.cast::<[u8; IDENTIFIER_SIZE]>()) }
		};
		let ray_generation = identifier(&libraries[0].0);
		let library_identifiers = libraries.iter().map(|(name, _)| identifier(name)).collect::<Vec<_>>();
		let stack_size = |name: &HSTRING| unsafe { properties.GetShaderStackSize(name) };
		let largest_hit = libraries[1..].iter().map(|(name, _)| stack_size(name)).max().unwrap_or(0);
		unsafe { properties.SetPipelineStackSize(stack_size(&libraries[0].0) + largest_hit) };
		RayTracingState {
			state_object,
			ray_generation,
			hit_groups: hit_group_libraries
				.into_iter()
				.map(|library| library_identifiers[library])
				.collect(),
		}
	}

	fn render_target_state(
		builder: &pipelines::raster::Builder,
		unused_blend: D3D12_RENDER_TARGET_BLEND_DESC,
	) -> (D3D12_BLEND_DESC, D3D12_RT_FORMAT_ARRAY, DXGI_FORMAT) {
		let attachment_format = |format: crate::Formats| {
			crate::backends::dx12::Context::dxgi_format(format).unwrap_or_else(|| {
				panic!(
					"Failed to create a DX12 raster pipeline: attachment format {format:?} has no DXGI format. The most likely cause is a format only another backend supports. Choose an attachment format that has a DXGI equivalent."
				)
			})
		};
		let mut blend = D3D12_BLEND_DESC {
			AlphaToCoverageEnable: BOOL(0),
			IndependentBlendEnable: BOOL(0),
			RenderTarget: [unused_blend; 8],
		};
		let mut formats = D3D12_RT_FORMAT_ARRAY {
			RTFormats: [DXGI_FORMAT_UNKNOWN; 8],
			NumRenderTargets: 0,
		};
		let mut depth_stencil_format = DXGI_FORMAT_UNKNOWN;
		for attachment in builder.render_targets.iter() {
			if attachment.format.is_depth() {
				depth_stencil_format = attachment_format(attachment.format);
				continue;
			}
			let index = formats.NumRenderTargets as usize;
			if index >= formats.RTFormats.len() {
				break;
			}
			blend.RenderTarget[index] = Self::render_target_blend_desc(attachment.blend);
			if !attachment.writes {
				blend.RenderTarget[index].RenderTargetWriteMask = 0;
			}
			formats.RTFormats[index] = attachment_format(attachment.format);
			formats.NumRenderTargets += 1;
		}
		blend.IndependentBlendEnable = BOOL((formats.NumRenderTargets > 1) as i32);
		(blend, formats, depth_stencil_format)
	}

	fn rasterizer_desc(builder: &pipelines::raster::Builder) -> D3D12_RASTERIZER_DESC {
		D3D12_RASTERIZER_DESC {
			FillMode: match builder.fill_mode {
				pipelines::raster::FillMode::Solid => D3D12_FILL_MODE_SOLID,
				pipelines::raster::FillMode::Wireframe => D3D12_FILL_MODE_WIREFRAME,
			},
			CullMode: match builder.cull_mode {
				pipelines::raster::CullMode::None => D3D12_CULL_MODE_NONE,
				pipelines::raster::CullMode::Front => D3D12_CULL_MODE_FRONT,
				pipelines::raster::CullMode::Back => D3D12_CULL_MODE_BACK,
			},
			FrontCounterClockwise: match builder.face_winding {
				pipelines::raster::FaceWinding::Clockwise => BOOL(0),
				pipelines::raster::FaceWinding::CounterClockwise => BOOL(1),
			},
			DepthBias: 0,
			DepthBiasClamp: 0.0,
			SlopeScaledDepthBias: 0.0,
			DepthClipEnable: BOOL(1),
			MultisampleEnable: BOOL(0),
			AntialiasedLineEnable: BOOL(0),
			ForcedSampleCount: 0,
			ConservativeRaster: D3D12_CONSERVATIVE_RASTERIZATION_MODE_OFF,
		}
	}

	fn depth_stencil_desc(
		depth_stencil_format: DXGI_FORMAT,
		depth_write: bool,
		depth_compare: pipelines::raster::DepthCompare,
	) -> D3D12_DEPTH_STENCIL_DESC {
		let has_depth_attachment = depth_stencil_format != DXGI_FORMAT_UNKNOWN;
		let disabled_stencil = D3D12_DEPTH_STENCILOP_DESC {
			StencilFailOp: D3D12_STENCIL_OP_KEEP,
			StencilDepthFailOp: D3D12_STENCIL_OP_KEEP,
			StencilPassOp: D3D12_STENCIL_OP_KEEP,
			StencilFunc: D3D12_COMPARISON_FUNC_ALWAYS,
		};
		D3D12_DEPTH_STENCIL_DESC {
			DepthEnable: BOOL(has_depth_attachment as i32),
			DepthWriteMask: if has_depth_attachment && depth_write {
				D3D12_DEPTH_WRITE_MASK_ALL
			} else {
				D3D12_DEPTH_WRITE_MASK_ZERO
			},
			DepthFunc: if has_depth_attachment {
				match depth_compare {
					pipelines::raster::DepthCompare::GreaterEqual => D3D12_COMPARISON_FUNC_GREATER_EQUAL,
					pipelines::raster::DepthCompare::Equal => D3D12_COMPARISON_FUNC_EQUAL,
					pipelines::raster::DepthCompare::NotEqual => D3D12_COMPARISON_FUNC_NOT_EQUAL,
					pipelines::raster::DepthCompare::Greater => D3D12_COMPARISON_FUNC_GREATER,
					pipelines::raster::DepthCompare::Always => D3D12_COMPARISON_FUNC_ALWAYS,
				}
			} else {
				D3D12_COMPARISON_FUNC_ALWAYS
			},
			StencilEnable: BOOL(0),
			StencilReadMask: 0xff,
			StencilWriteMask: 0xff,
			FrontFace: disabled_stencil,
			BackFace: disabled_stencil,
		}
	}

	fn shader_bytecode(dxil: &[u8]) -> D3D12_SHADER_BYTECODE {
		D3D12_SHADER_BYTECODE {
			pShaderBytecode: if dxil.is_empty() {
				std::ptr::null()
			} else {
				dxil.as_ptr().cast()
			},
			BytecodeLength: dxil.len(),
		}
	}

	fn required_stage_dxil(&self, shaders: &[pipelines::ShaderParameter], stage: ShaderTypes, pipeline_kind: &str) -> &[u8] {
		let parameter = shaders
			.iter()
			.find(|parameter| std::mem::discriminant(&parameter.stage) == std::mem::discriminant(&stage))
			.unwrap_or_else(|| {
				panic!(
					"Failed to create a DX12 {pipeline_kind} pipeline: it has no {stage:?} shader. The most likely cause is a builder that omits a stage the pipeline requires. Add the {stage:?} shader to the pipeline builder."
				)
			});
		self.required_dxil(parameter, pipeline_kind)
	}

	fn required_dxil(&self, parameter: &pipelines::ShaderParameter, pipeline_kind: &str) -> &[u8] {
		self.shader_dxil(parameter).filter(|dxil| !dxil.is_empty()).unwrap_or_else(|| {
			panic!(
				"Failed to create a DX12 {pipeline_kind} pipeline: its {:?} shader has no DXIL. The most likely cause is a shader created from SPIR-V or MSL, or a stale shader handle. Create the shader from `shader::Sources::DXIL` or HLSL.",
				parameter.stage
			)
		})
	}

	fn shader_dxil(&self, parameter: &pipelines::ShaderParameter) -> Option<&[u8]> {
		let shader = self.shaders.get(parameter.handle.index() as usize)?;
		let map = parameter.specialization_map;
		if map.is_empty() {
			return shader.dxil.as_deref();
		}
		let variant = shader
			.variants
			.iter()
			.find(|(variant, _)| variant.len() == map.len() && map.iter().all(|entry| variant.contains(entry)));
		let Some((_, dxil)) = variant else {
			panic!(
				"No DX12 variant of shader {:?} matches its pipeline's specialization constants {}. The most likely cause is a store baked before these material values existed, or by a bake that did not assemble the shader variants. Bake again with `beld bake --force`. See {}.",
				shader.name.as_deref().unwrap_or("unnamed"),
				specialization_map_text(map),
				::utils::online_docs_url("develop/rendering/shader-variants#specialize-shaders-on-dx12")
			);
		};
		Some(dxil)
	}

	fn vertex_format(data_type: DataTypes) -> Option<DXGI_FORMAT> {
		match data_type {
			DataTypes::Float => Some(DXGI_FORMAT_R32_FLOAT),
			DataTypes::Float2 => Some(DXGI_FORMAT_R32G32_FLOAT),
			DataTypes::Float3 => Some(DXGI_FORMAT_R32G32B32_FLOAT),
			DataTypes::Float4 => Some(DXGI_FORMAT_R32G32B32A32_FLOAT),
			DataTypes::Int => Some(DXGI_FORMAT_R32_SINT),
			DataTypes::Int2 => Some(DXGI_FORMAT_R32G32_SINT),
			DataTypes::Int3 => Some(DXGI_FORMAT_R32G32B32_SINT),
			DataTypes::Int4 => Some(DXGI_FORMAT_R32G32B32A32_SINT),
			DataTypes::UInt | DataTypes::U32 => Some(DXGI_FORMAT_R32_UINT),
			DataTypes::UInt2 => Some(DXGI_FORMAT_R32G32_UINT),
			DataTypes::UInt3 => Some(DXGI_FORMAT_R32G32B32_UINT),
			DataTypes::UInt4 => Some(DXGI_FORMAT_R32G32B32A32_UINT),
			DataTypes::U8 | DataTypes::U16 => None,
		}
	}

	fn render_target_blend_desc(blend: pipelines::raster::BlendMode) -> D3D12_RENDER_TARGET_BLEND_DESC {
		let (blend_enable, source, destination) = match blend {
			pipelines::raster::BlendMode::None => (false, D3D12_BLEND_ONE, D3D12_BLEND_ZERO),
			pipelines::raster::BlendMode::Alpha => (true, D3D12_BLEND_SRC_ALPHA, D3D12_BLEND_INV_SRC_ALPHA),
			pipelines::raster::BlendMode::Premultiplied => (true, D3D12_BLEND_ONE, D3D12_BLEND_INV_SRC_ALPHA),
			pipelines::raster::BlendMode::Additive => (true, D3D12_BLEND_ONE, D3D12_BLEND_ONE),
		};
		D3D12_RENDER_TARGET_BLEND_DESC {
			BlendEnable: BOOL(blend_enable as i32),
			LogicOpEnable: BOOL(0),
			SrcBlend: source,
			DestBlend: destination,
			BlendOp: D3D12_BLEND_OP_ADD,
			SrcBlendAlpha: D3D12_BLEND_ONE,
			DestBlendAlpha: destination,
			BlendOpAlpha: D3D12_BLEND_OP_ADD,
			LogicOp: D3D12_LOGIC_OP_NOOP,
			RenderTargetWriteMask: D3D12_COLOR_WRITE_ENABLE_ALL.0 as u8,
		}
	}
}

fn specialization_map_text(map: &[pipelines::SpecializationMapEntry]) -> String {
	let items = map
		.iter()
		.map(|entry| format!("{}: {} = {:02x?}", entry.constant_id, entry.r#type, entry.value))
		.collect::<Vec<_>>();
	format!("[{}]", items.join(", "))
}
