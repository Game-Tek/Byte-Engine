use ash::vk;

use crate::{Layouts, Stages, Uses, graphics_hardware_interface};

/// Folds the Vulkan flags of every `(ghi, vulkan)` table entry whose GHI flags satisfy `matches`.
fn fold_flags<G: Copy, V: Copy + Default + std::ops::BitOr<Output = V>>(table: &[(G, V)], matches: impl Fn(G) -> bool) -> V {
	table
		.iter()
		.filter(|(ghi, _)| matches(*ghi))
		.fold(V::default(), |flags, &(_, vulkan)| flags | vulkan)
}

/// Returns the Vulkan usage of a buffer with `usage`. `ray_tracing` tells whether the device traces rays.
pub(super) fn uses_to_vk_usage_flags(usage: Uses, ray_tracing: bool) -> vk::BufferUsageFlags {
	use vk::BufferUsageFlags as Flags;

	let flags = fold_flags(
		&[
			(Uses::Vertex, Flags::VERTEX_BUFFER),
			(Uses::Index, Flags::INDEX_BUFFER),
			(Uses::Uniform, Flags::UNIFORM_BUFFER),
			(Uses::Storage, Flags::STORAGE_BUFFER),
			(Uses::TransferSource, Flags::TRANSFER_SRC),
			(Uses::TransferDestination, Flags::TRANSFER_DST),
			(Uses::Indirect, Flags::INDIRECT_BUFFER),
		],
		|uses| usage.contains(uses),
	);
	// The build input usage belongs to `VK_KHR_acceleration_structure`, which only a device that traces rays enables.
	if ray_tracing && usage.contains(Uses::AccelerationStructureBuild) {
		flags | Flags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR
	} else {
		flags
	}
}

pub(super) fn to_clear_value(clear: graphics_hardware_interface::ClearValue) -> vk::ClearValue {
	match clear {
		graphics_hardware_interface::ClearValue::None => vk::ClearValue::default(),
		graphics_hardware_interface::ClearValue::Color(clear) => vk::ClearValue {
			color: vk::ClearColorValue {
				float32: [clear.r, clear.g, clear.b, clear.a],
			},
		},
		// Written as a color, so every byte is set: a depth and stencil reader sees `depth` and 0, and a color reader
		// sees `depth` in the red channel.
		graphics_hardware_interface::ClearValue::Depth(depth) => vk::ClearValue {
			color: vk::ClearColorValue {
				float32: [depth, 0.0, 0.0, 0.0],
			},
		},
		graphics_hardware_interface::ClearValue::Integer(r, g, b, a) => vk::ClearValue {
			color: vk::ClearColorValue { uint32: [r, g, b, a] },
		},
	}
}

pub(super) fn texture_format_and_resource_use_to_image_layout(
	texture_format: crate::Formats,
	layout: Layouts,
	access: Option<crate::AccessPolicies>,
) -> vk::ImageLayout {
	match layout {
		Layouts::Undefined | Layouts::Indirect => vk::ImageLayout::UNDEFINED,
		Layouts::RenderTarget if texture_format.is_depth() => vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
		Layouts::RenderTarget => vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
		Layouts::Transfer => match access {
			Some(access) if access.intersects(crate::AccessPolicies::READ) => vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
			Some(access) if access.intersects(crate::AccessPolicies::WRITE) => vk::ImageLayout::TRANSFER_DST_OPTIMAL,
			_ => vk::ImageLayout::UNDEFINED,
		},
		Layouts::Present => vk::ImageLayout::PRESENT_SRC_KHR,
		Layouts::Read if texture_format.is_depth() => vk::ImageLayout::DEPTH_READ_ONLY_OPTIMAL,
		Layouts::Read => vk::ImageLayout::READ_ONLY_OPTIMAL,
		Layouts::General => vk::ImageLayout::GENERAL,
	}
}

/// Returns the layout a render pass attachment with `role`, of an image with `uses` and `format`, takes in `layout`.
///
/// A read-only depth attachment stays in `DEPTH_STENCIL_READ_ONLY_OPTIMAL` so draws can depth-test and sample it
/// simultaneously without a layout transition. A color attachment that later draws of the pass read back through input
/// attachments stays in the local-read layout for the whole pass: dynamic rendering reads input attachments only in it,
/// and no layout transition may run inside rendering. The input attachment descriptors that read it name the same layout.
/// A shading-rate attachment takes the one layout the rasterizer reads rates in.
pub(super) fn attachment_image_layout(
	uses: Uses,
	format: crate::Formats,
	role: crate::AttachmentRole,
	layout: Layouts,
	read_only: bool,
) -> vk::ImageLayout {
	if role == crate::AttachmentRole::ShadingRate {
		vk::ImageLayout::FRAGMENT_SHADING_RATE_ATTACHMENT_OPTIMAL_KHR
	} else if read_only {
		assert!(
			role == crate::AttachmentRole::Depth,
			"Invalid read-only Vulkan attachment. The most likely cause is marking a color attachment read_only; only depth attachments support read_only."
		);
		vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL
	} else if layout == Layouts::RenderTarget && role == crate::AttachmentRole::Color && uses.contains(Uses::InputAttachment) {
		vk::ImageLayout::RENDERING_LOCAL_READ
	} else {
		texture_format_and_resource_use_to_image_layout(format, layout, None)
	}
}

pub(super) fn filter(mode: crate::FilteringModes) -> vk::Filter {
	match mode {
		crate::FilteringModes::Closest => vk::Filter::NEAREST,
		crate::FilteringModes::Linear => vk::Filter::LINEAR,
	}
}

pub(super) fn mipmap_mode(mode: crate::FilteringModes) -> vk::SamplerMipmapMode {
	match mode {
		crate::FilteringModes::Closest => vk::SamplerMipmapMode::NEAREST,
		crate::FilteringModes::Linear => vk::SamplerMipmapMode::LINEAR,
	}
}

/// Returns the color a sampler of `mode` reads outside the image. Vulkan types the border, so a sampler of integer
/// texels takes an integer border; reading an integer image through a float border is undefined.
pub(super) fn border_color(mode: crate::SamplerAddressingModes) -> vk::BorderColor {
	match mode {
		crate::SamplerAddressingModes::Border { integer: true } => vk::BorderColor::INT_TRANSPARENT_BLACK,
		_ => vk::BorderColor::FLOAT_OPAQUE_BLACK,
	}
}

pub(super) fn address_mode(mode: crate::SamplerAddressingModes) -> vk::SamplerAddressMode {
	match mode {
		crate::SamplerAddressingModes::Repeat => vk::SamplerAddressMode::REPEAT,
		crate::SamplerAddressingModes::Mirror => vk::SamplerAddressMode::MIRRORED_REPEAT,
		crate::SamplerAddressingModes::Clamp => vk::SamplerAddressMode::CLAMP_TO_EDGE,
		crate::SamplerAddressingModes::Border { .. } => vk::SamplerAddressMode::CLAMP_TO_BORDER,
	}
}

pub(super) fn reduction_mode(mode: crate::SamplingReductionModes) -> vk::SamplerReductionMode {
	match mode {
		crate::SamplingReductionModes::WeightedAverage => vk::SamplerReductionMode::WEIGHTED_AVERAGE,
		crate::SamplingReductionModes::Min => vk::SamplerReductionMode::MIN,
		crate::SamplingReductionModes::Max => vk::SamplerReductionMode::MAX,
	}
}

pub(super) fn to_load_operation(value: crate::LoadOp) -> vk::AttachmentLoadOp {
	match value {
		crate::LoadOp::Load => vk::AttachmentLoadOp::LOAD,
		crate::LoadOp::Clear(_) => vk::AttachmentLoadOp::CLEAR,
		crate::LoadOp::Discard => vk::AttachmentLoadOp::DONT_CARE,
	}
}

pub(super) fn to_store_operation(value: crate::StoreOp) -> vk::AttachmentStoreOp {
	match value {
		crate::StoreOp::Store => vk::AttachmentStoreOp::STORE,
		crate::StoreOp::Discard => vk::AttachmentStoreOp::DONT_CARE,
	}
}

/// Selects the aspects a barrier or copy must name for every subresource of an image with `format`.
pub(super) fn image_aspect_mask(format: vk::Format) -> vk::ImageAspectFlags {
	match format {
		vk::Format::D16_UNORM | vk::Format::X8_D24_UNORM_PACK32 | vk::Format::D32_SFLOAT => vk::ImageAspectFlags::DEPTH,
		vk::Format::D16_UNORM_S8_UINT | vk::Format::D24_UNORM_S8_UINT | vk::Format::D32_SFLOAT_S8_UINT => {
			vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL
		}
		vk::Format::S8_UINT => vk::ImageAspectFlags::STENCIL,
		_ => vk::ImageAspectFlags::COLOR,
	}
}

/// Packs specialization constants into one data blob with a 4-byte map entry per scalar component.
pub(super) fn build_specialization_entries(
	specialization_map: &[crate::resources::pipelines::SpecializationMapEntry],
) -> (
	smallvec::SmallVec<[u8; 64]>,
	smallvec::SmallVec<[vk::SpecializationMapEntry; 16]>,
) {
	// A constant takes at most 16 bytes and four map entries, so four constants fit without touching the heap.
	let mut data = smallvec::SmallVec::with_capacity(specialization_map.len() * 16);
	let mut entries = smallvec::SmallVec::with_capacity(specialization_map.len() * 4);

	for specialization_map_entry in specialization_map {
		let value = &specialization_map_entry.value;
		let offset = data.len() as u32;
		let constant_type = specialization_map_entry.r#type;
		let scalar_count = match constant_type {
			"bool" | "i32" | "u32" | "f32" => 1,
			"vec2f" => 2,
			"vec3f" => 3,
			"vec4f" => 4,
			_ => panic!(
				"Unsupported Vulkan specialization constant type. The most likely cause is that the Vulkan backend was not updated for a new specialization entry type."
			),
		};
		if constant_type == "bool" {
			// SPIR-V boolean constants are read as a 4-byte VkBool32, but Rust bools are one byte.
			data.extend_from_slice(&vk::Bool32::from(value.iter().any(|byte| *byte != 0)).to_ne_bytes());
		} else {
			assert!(
				value.len() >= scalar_count as usize * 4,
				"Vulkan specialization constant data is smaller than its type. The most likely cause is that the value's Rust type differs from the declared constant type."
			);
			data.extend_from_slice(value);
		}
		for i in 0..scalar_count {
			entries.push(
				vk::SpecializationMapEntry::default()
					.constant_id(specialization_map_entry.constant_id + i)
					.offset(offset + i * 4)
					.size(4),
			);
		}
	}

	(data, entries)
}

pub(super) fn to_format(format: crate::Formats) -> vk::Format {
	match format {
		crate::Formats::R8F
		| crate::Formats::R16sRGB
		| crate::Formats::R32sRGB
		| crate::Formats::RG8F
		| crate::Formats::RG16sRGB
		| crate::Formats::RGB8F
		| crate::Formats::RGB16sRGB
		| crate::Formats::RGBA8F
		| crate::Formats::RGBA16sRGB => vk::Format::UNDEFINED,
		crate::Formats::R8UNORM => vk::Format::R8_UNORM,
		crate::Formats::R8SNORM => vk::Format::R8_SNORM,
		crate::Formats::R8sRGB => vk::Format::R8_SRGB,
		crate::Formats::R16F => vk::Format::R16_SFLOAT,
		crate::Formats::R16UNORM => vk::Format::R16_UNORM,
		crate::Formats::R16SNORM => vk::Format::R16_SNORM,
		crate::Formats::R32F => vk::Format::R32_SFLOAT,
		crate::Formats::R32UNORM | crate::Formats::U32 => vk::Format::R32_UINT,
		crate::Formats::U16 => vk::Format::R16_UINT,
		crate::Formats::U8 => vk::Format::R8_UINT,
		crate::Formats::R32SNORM => vk::Format::R32_SINT,
		crate::Formats::RG8UNORM => vk::Format::R8G8_UNORM,
		crate::Formats::RG8SNORM => vk::Format::R8G8_SNORM,
		crate::Formats::RG8sRGB => vk::Format::R8G8_SRGB,
		crate::Formats::RG16F => vk::Format::R16G16_SFLOAT,
		crate::Formats::RG16UNORM => vk::Format::R16G16_UNORM,
		crate::Formats::RG16SNORM => vk::Format::R16G16_SNORM,
		crate::Formats::RGB8UNORM => vk::Format::R8G8B8_UNORM,
		crate::Formats::RGB8SNORM => vk::Format::R8G8B8_SNORM,
		crate::Formats::RGB8sRGB => vk::Format::R8G8B8_SRGB,
		crate::Formats::RGB16F => vk::Format::R16G16B16_SFLOAT,
		crate::Formats::RGB16UNORM => vk::Format::R16G16B16_UNORM,
		crate::Formats::RGB16SNORM => vk::Format::R16G16B16_SNORM,
		crate::Formats::RGBA8UNORM => vk::Format::R8G8B8A8_UNORM,
		crate::Formats::RGBA8SNORM => vk::Format::R8G8B8A8_SNORM,
		crate::Formats::RGBA8sRGB => vk::Format::R8G8B8A8_SRGB,
		crate::Formats::RGBA16F => vk::Format::R16G16B16A16_SFLOAT,
		crate::Formats::RGBA16UNORM => vk::Format::R16G16B16A16_UNORM,
		crate::Formats::RGBA16SNORM => vk::Format::R16G16B16A16_SNORM,
		crate::Formats::RGBu11u11u10 => vk::Format::B10G11R11_UFLOAT_PACK32,
		crate::Formats::BGRAu8 => vk::Format::B8G8R8A8_UNORM,
		crate::Formats::BGRAsRGB => vk::Format::B8G8R8A8_SRGB,
		crate::Formats::Depth16 => vk::Format::D16_UNORM,
		crate::Formats::Depth32 => vk::Format::D32_SFLOAT,
		crate::Formats::BC5 => vk::Format::BC5_UNORM_BLOCK,
		crate::Formats::BC5SNORM => vk::Format::BC5_SNORM_BLOCK,
		crate::Formats::BC7 => vk::Format::BC7_UNORM_BLOCK,
		crate::Formats::BC7SRGB => vk::Format::BC7_SRGB_BLOCK,
	}
}

pub(super) fn to_pipeline_stage_flags(
	stages: Stages,
	layout: Option<Layouts>,
	format: Option<crate::Formats>,
) -> vk::PipelineStageFlags2 {
	use vk::PipelineStageFlags2 as Flags;

	let fragment = match layout {
		Some(Layouts::Read) => Flags::FRAGMENT_SHADER,
		Some(Layouts::RenderTarget) => Flags::COLOR_ATTACHMENT_OUTPUT,
		_ => Flags::NONE,
	} | match format {
		Some(format) if format.is_depth() => Flags::EARLY_FRAGMENT_TESTS | Flags::LATE_FRAGMENT_TESTS,
		// Images with a color format and buffers, which have no format, are read and written by the fragment shader.
		_ => Flags::FRAGMENT_SHADER,
	};
	let compute = if layout == Some(Layouts::Indirect) {
		Flags::DRAW_INDIRECT
	} else {
		Flags::COMPUTE_SHADER
	};

	fold_flags(
		&[
			(Stages::VERTEX, Flags::VERTEX_ATTRIBUTE_INPUT | Flags::VERTEX_SHADER),
			(Stages::INDEX, Flags::VERTEX_ATTRIBUTE_INPUT | Flags::INDEX_INPUT),
			(Stages::TASK, Flags::TASK_SHADER_EXT),
			(Stages::MESH, Flags::MESH_SHADER_EXT),
			(Stages::FRAGMENT, fragment),
			(Stages::COMPUTE, compute),
			(Stages::TRANSFER, Flags::TRANSFER),
			// Presentation is external to the pipeline; TOP_OF_PIPE would be NONE in a first scope, leaving the pre-present
			// barrier and semaphore signal unordered with the frame's last write, whichever stage made it.
			(Stages::PRESENTATION, Flags::ALL_COMMANDS),
			(Stages::RAYGEN, Flags::RAY_TRACING_SHADER_KHR),
			(Stages::CLOSEST_HIT, Flags::RAY_TRACING_SHADER_KHR),
			(Stages::LAST, Flags::BOTTOM_OF_PIPE),
		],
		|stage| stages.contains(stage),
	)
}

/// The shader stages whose reads and writes are plain shader accesses in every layout. Each access table holds them in
/// one entry, so the per-draw mapping tests them at once.
const SHADER_STAGES: Stages = Stages::TASK
	.union(Stages::MESH)
	.union(Stages::RAYGEN)
	.union(Stages::CLOSEST_HIT);

pub(super) fn to_access_flags(
	accesses: crate::AccessPolicies,
	stages: Stages,
	layout: Layouts,
	format: Option<crate::Formats>,
) -> vk::AccessFlags2 {
	use vk::AccessFlags2 as Flags;

	let depth = format.map(|format| format.is_depth());
	let render_target = layout == Layouts::RenderTarget;
	let mut access_flags = Flags::NONE;

	if accesses.contains(crate::AccessPolicies::READ) {
		let fragment = match (depth, render_target) {
			(Some(false), true) => Flags::COLOR_ATTACHMENT_READ,
			(Some(true), true) => Flags::DEPTH_STENCIL_ATTACHMENT_READ,
			(Some(_), false) => Flags::SHADER_SAMPLED_READ,
			// A buffer is read through storage or uniform descriptors, which sampled reads do not cover.
			(None, _) => Flags::SHADER_READ,
		};
		let compute = if layout == Layouts::Indirect {
			Flags::INDIRECT_COMMAND_READ
		} else {
			Flags::SHADER_READ
		};
		access_flags |= fold_flags(
			&[
				(Stages::VERTEX, Flags::VERTEX_ATTRIBUTE_READ),
				(Stages::INDEX, Flags::VERTEX_ATTRIBUTE_READ | Flags::INDEX_READ),
				(Stages::TRANSFER, Flags::TRANSFER_READ),
				(Stages::FRAGMENT, fragment),
				(Stages::COMPUTE, compute),
				(SHADER_STAGES, Flags::SHADER_READ),
			],
			|stage| stages.intersects(stage),
		);
	}

	if accesses.contains(crate::AccessPolicies::WRITE) {
		let fragment = match (depth, render_target) {
			(Some(false), true) => Flags::COLOR_ATTACHMENT_WRITE,
			(Some(true), true) => Flags::DEPTH_STENCIL_ATTACHMENT_WRITE,
			// Buffers, which have no format, and images outside a render target are written by the shader.
			(None, _) | (Some(_), false) => Flags::SHADER_WRITE,
		};
		access_flags |= fold_flags(
			&[
				(Stages::TRANSFER, Flags::TRANSFER_WRITE),
				(Stages::COMPUTE, Flags::SHADER_WRITE),
				(Stages::FRAGMENT, fragment),
				(SHADER_STAGES, Flags::SHADER_WRITE),
			],
			|stage| stages.intersects(stage),
		);
	}

	access_flags
}

/// Returns the Vulkan accesses of `accesses` to an acceleration structure, which Vulkan names apart from other memory
/// in every stage: shaders that trace rays through it, and builds and copies.
pub(super) fn acceleration_structure_access(accesses: crate::AccessPolicies) -> vk::AccessFlags2 {
	fold_flags(
		&[
			(crate::AccessPolicies::READ, vk::AccessFlags2::ACCELERATION_STRUCTURE_READ_KHR),
			(
				crate::AccessPolicies::WRITE,
				vk::AccessFlags2::ACCELERATION_STRUCTURE_WRITE_KHR,
			),
		],
		|access| accesses.contains(access),
	)
}

/// A depth of 0 or 1 is one slice, so such extents make 2D images; descriptor views make the same distinction.
pub(super) fn image_type_from_extent(extent: utils::Extent) -> Option<vk::ImageType> {
	if extent.width() == 0 {
		None
	} else if extent.height() == 0 {
		Some(vk::ImageType::TYPE_1D)
	} else if extent.depth() <= 1 {
		Some(vk::ImageType::TYPE_2D)
	} else {
		Some(vk::ImageType::TYPE_3D)
	}
}

/// Selects the view type that matches an image's dimensionality. 3D images cannot be arrayed, so `arrayed` is ignored for them.
pub(super) fn image_view_type(image_type: vk::ImageType, arrayed: bool) -> vk::ImageViewType {
	match (image_type, arrayed) {
		(vk::ImageType::TYPE_1D, false) => vk::ImageViewType::TYPE_1D,
		(vk::ImageType::TYPE_1D, true) => vk::ImageViewType::TYPE_1D_ARRAY,
		(vk::ImageType::TYPE_3D, _) => vk::ImageViewType::TYPE_3D,
		(_, false) => vk::ImageViewType::TYPE_2D,
		(_, true) => vk::ImageViewType::TYPE_2D_ARRAY,
	}
}

pub(super) fn extent_into_vk_extent(extent: utils::Extent) -> vk::Extent3D {
	vk::Extent3D {
		width: extent.width(),
		height: extent.height().max(1),
		depth: extent.depth().max(1),
	}
}

pub(super) fn into_vk_image_usage_flags(uses: Uses, format: crate::Formats) -> vk::ImageUsageFlags {
	use vk::ImageUsageFlags as Flags;

	let mut flags = fold_flags(
		&[
			(Uses::Image, Flags::SAMPLED),
			(Uses::InputAttachment, Flags::INPUT_ATTACHMENT),
			(Uses::Clear, Flags::TRANSFER_DST),
			(Uses::Storage, Flags::STORAGE),
			(Uses::TransferSource, Flags::TRANSFER_SRC),
			(Uses::TransferDestination, Flags::TRANSFER_DST),
			(Uses::ShadingRate, Flags::FRAGMENT_SHADING_RATE_ATTACHMENT_KHR),
		],
		|flag| uses.intersects(flag),
	);
	if uses.intersects(Uses::RenderTarget) && !format.is_depth() {
		flags |= Flags::COLOR_ATTACHMENT;
	}
	if uses.intersects(Uses::DepthStencil) || format.is_depth() {
		flags |= Flags::DEPTH_STENCIL_ATTACHMENT;
	}
	// A transient image's values never leave its render pass, so it lets the driver back it with lazily allocated,
	// tile-local memory. Vulkan allows transient attachments only attachment usages, so it drops the transfer usages
	// every image is created with.
	if uses.contains(Uses::Transient) {
		flags = (flags & (Flags::COLOR_ATTACHMENT | Flags::DEPTH_STENCIL_ATTACHMENT | Flags::INPUT_ATTACHMENT))
			| Flags::TRANSIENT_ATTACHMENT;
	}
	flags
}

impl From<Stages> for vk::ShaderStageFlags {
	fn from(stages: Stages) -> Self {
		fold_flags(
			&[
				(Stages::VERTEX, Self::VERTEX),
				(Stages::FRAGMENT, Self::FRAGMENT),
				(Stages::COMPUTE, Self::COMPUTE),
				(Stages::MESH, Self::MESH_EXT),
				(Stages::TASK, Self::TASK_EXT),
				(Stages::RAYGEN, Self::RAYGEN_KHR),
				// The ray generation shader calls a hit's closest hit through the shader binding table, which on Vulkan
				// makes it a callable shader. See `ray_tracing.rs`.
				(Stages::CLOSEST_HIT, Self::CALLABLE_KHR),
			],
			|stage| stages.intersects(stage),
		)
	}
}

impl From<crate::DataTypes> for vk::Format {
	fn from(data_type: crate::DataTypes) -> Self {
		match data_type {
			crate::DataTypes::Float => Self::R32_SFLOAT,
			crate::DataTypes::Float2 => Self::R32G32_SFLOAT,
			crate::DataTypes::Float3 => Self::R32G32B32_SFLOAT,
			crate::DataTypes::Float4 => Self::R32G32B32A32_SFLOAT,
			crate::DataTypes::U8 => Self::R8_UINT,
			crate::DataTypes::U16 => Self::R16_UINT,
			crate::DataTypes::Int => Self::R32_SINT,
			crate::DataTypes::U32 | crate::DataTypes::UInt => Self::R32_UINT,
			crate::DataTypes::Int2 => Self::R32G32_SINT,
			crate::DataTypes::Int3 => Self::R32G32B32_SINT,
			crate::DataTypes::Int4 => Self::R32G32B32A32_SINT,
			crate::DataTypes::UInt2 => Self::R32G32_UINT,
			crate::DataTypes::UInt3 => Self::R32G32B32_UINT,
			crate::DataTypes::UInt4 => Self::R32G32B32A32_UINT,
		}
	}
}

impl From<crate::ShaderTypes> for vk::ShaderStageFlags {
	fn from(value: crate::ShaderTypes) -> Self {
		Stages::from(value).into()
	}
}

/// Orders the memory types that can back an allocation the CPU reaches with `host_access`, best first.
///
/// Host access requires mapped coherent memory, so host writes need no flush and host reads no invalidate. The GPU
/// accesses every allocation, so device-local memory is preferred, and host reads prefer cached memory. A preference is
/// dropped when no type offers it or its heap is exhausted, such as CPU-writable GPU buffers on devices without
/// resizable BAR.
///
/// Lazily allocated memory ranks first. Vulkan lists it in `memory_type_bits` only for transient attachments, whose
/// values never leave tile memory, so on tilers they take no device memory; elsewhere no type offers it.
pub(super) fn memory_type_candidates(
	memory_properties: &vk::PhysicalDeviceMemoryProperties,
	memory_type_bits: u32,
	host_access: crate::HostAccess,
) -> Vec<u32> {
	let required = if host_access == crate::HostAccess::None {
		vk::MemoryPropertyFlags::empty()
	} else {
		vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT
	};
	// Protected and AMD device-coherent memory need device features this backend does not enable.
	let unsupported = vk::MemoryPropertyFlags::PROTECTED
		| vk::MemoryPropertyFlags::DEVICE_COHERENT_AMD
		| vk::MemoryPropertyFlags::DEVICE_UNCACHED_AMD;
	// Uncached host reads are far slower than a GPU reading host memory, so caching outranks device locality.
	let score = |flags: vk::MemoryPropertyFlags| {
		let cached = host_access == crate::HostAccess::Read && flags.contains(vk::MemoryPropertyFlags::HOST_CACHED);
		let device_local = flags.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL);
		let lazily_allocated = flags.contains(vk::MemoryPropertyFlags::LAZILY_ALLOCATED);
		u8::from(lazily_allocated) * 4 + u8::from(cached) * 2 + u8::from(device_local)
	};

	let mut candidates = memory_properties.memory_types[..memory_properties.memory_type_count as usize]
		.iter()
		.enumerate()
		.filter(|(index, memory_type)| {
			memory_type_bits & (1 << index) != 0
				&& memory_type.property_flags.contains(required)
				&& !memory_type.property_flags.intersects(unsupported)
		})
		.map(|(index, memory_type)| (index as u32, score(memory_type.property_flags)))
		.collect::<Vec<_>>();
	// The stable sort keeps the implementation's order among equal scores, which lists types with fewer extra properties first.
	candidates.sort_by_key(|&(_, score)| std::cmp::Reverse(score));
	candidates.into_iter().map(|(index, _)| index).collect()
}

#[cfg(test)]
mod tests {
	use super::*;

	fn memory_properties(types: &[vk::MemoryPropertyFlags]) -> vk::PhysicalDeviceMemoryProperties {
		let mut properties = vk::PhysicalDeviceMemoryProperties {
			memory_type_count: types.len() as u32,
			..Default::default()
		};
		for (memory_type, &property_flags) in properties.memory_types.iter_mut().zip(types) {
			memory_type.property_flags = property_flags;
		}
		properties
	}

	#[test]
	fn memory_types_fall_back_when_preferences_are_unavailable() {
		// A discrete GPU without resizable BAR.
		type F = vk::MemoryPropertyFlags;
		let properties = memory_properties(&[
			F::DEVICE_LOCAL,
			F::HOST_VISIBLE | F::HOST_COHERENT,
			F::HOST_VISIBLE | F::HOST_COHERENT | F::HOST_CACHED,
			F::DEVICE_LOCAL | F::PROTECTED,
			// Host access never gets non-coherent memory.
			F::DEVICE_LOCAL | F::HOST_VISIBLE | F::HOST_CACHED,
		]);

		// Device memory comes first; host memory remains a fallback for when device memory runs out.
		assert_eq!(
			memory_type_candidates(&properties, !0, crate::HostAccess::None),
			vec![0, 4, 1, 2]
		);
		// No device-local host-visible coherent type exists, so CPU-writable GPU buffers use host memory.
		assert_eq!(memory_type_candidates(&properties, !0, crate::HostAccess::Write), vec![1, 2]);
		assert_eq!(memory_type_candidates(&properties, !0, crate::HostAccess::Read), vec![2, 1]);
		assert_eq!(memory_type_candidates(&properties, 0b0010, crate::HostAccess::Read), vec![1]);
	}

	#[test]
	fn transient_attachments_prefer_lazily_allocated_memory() {
		// A tiler, whose transient attachments may take lazily allocated memory and other images may not.
		type F = vk::MemoryPropertyFlags;
		let properties = memory_properties(&[F::DEVICE_LOCAL, F::DEVICE_LOCAL | F::LAZILY_ALLOCATED]);

		assert_eq!(memory_type_candidates(&properties, 0b11, crate::HostAccess::None), vec![1, 0]);
		assert_eq!(memory_type_candidates(&properties, 0b01, crate::HostAccess::None), vec![0]);
		// Transient images take only attachment usages, so no transfer usage keeps them out of tile memory.
		assert_eq!(
			into_vk_image_usage_flags(
				crate::Uses::RenderTarget | crate::Uses::InputAttachment | crate::Uses::Transient | crate::Uses::TransferSource,
				crate::Formats::RGBA8UNORM,
			),
			vk::ImageUsageFlags::COLOR_ATTACHMENT
				| vk::ImageUsageFlags::INPUT_ATTACHMENT
				| vk::ImageUsageFlags::TRANSIENT_ATTACHMENT
		);
	}

	#[test]
	fn read_only_depth_attachment_uses_depth_stencil_read_only_layout() {
		assert_eq!(
			attachment_image_layout(
				crate::Uses::DepthStencil | crate::Uses::Image,
				crate::Formats::Depth32,
				crate::AttachmentRole::Depth,
				crate::Layouts::RenderTarget,
				true,
			),
			vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL,
		);
	}

	#[test]
	#[should_panic(expected = "Invalid read-only Vulkan attachment")]
	fn read_only_color_attachment_is_rejected() {
		let _ = attachment_image_layout(
			crate::Uses::RenderTarget,
			crate::Formats::RGBA8UNORM,
			crate::AttachmentRole::Color,
			crate::Layouts::RenderTarget,
			true,
		);
	}

	#[test]
	fn specialization_constants_use_four_byte_scalars() {
		let entries = [
			crate::resources::pipelines::SpecializationMapEntry::new(0, true),
			crate::resources::pipelines::SpecializationMapEntry::new(1, crate::pod::Vec2f::new(1.0, 2.0)),
			crate::resources::pipelines::SpecializationMapEntry::new(3, 7u32),
		];

		let (data, map_entries) = build_specialization_entries(&entries);

		assert_eq!(data.len(), 16);
		assert_eq!(&data[0..4], &1u32.to_ne_bytes());
		assert_eq!(&data[12..16], &7u32.to_ne_bytes());
		let layout = map_entries
			.iter()
			.map(|entry| (entry.constant_id, entry.offset, entry.size))
			.collect::<Vec<_>>();
		assert_eq!(layout, vec![(0, 0, 4), (1, 4, 4), (2, 8, 4), (3, 12, 4)]);
	}

	/// Verifies task, mesh, and fragment shader reads and writes make barriers wait at the shader's stage with plain
	/// shader accesses. The visibility pipeline's task stage reads buffers and the depth pyramid that earlier passes
	/// write, and writes the meshlets it found unoccluded; the UI's fragment shader reads its shape buffers, which have
	/// no format.
	#[test]
	fn shader_stage_accesses_name_their_stage() {
		for (stage, vulkan_stage) in [
			(Stages::TASK, vk::PipelineStageFlags2::TASK_SHADER_EXT),
			(Stages::MESH, vk::PipelineStageFlags2::MESH_SHADER_EXT),
			(Stages::FRAGMENT, vk::PipelineStageFlags2::FRAGMENT_SHADER),
		] {
			assert_eq!(to_pipeline_stage_flags(stage, Some(Layouts::General), None), vulkan_stage);
			assert_eq!(
				to_access_flags(
					crate::AccessPolicies::READ | crate::AccessPolicies::WRITE,
					stage,
					Layouts::General,
					None
				),
				vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::SHADER_WRITE
			);
		}
		for stage in [Stages::TASK, Stages::MESH] {
			assert_eq!(
				to_pipeline_stage_flags(stage, Some(Layouts::Read), None),
				to_pipeline_stage_flags(stage, Some(Layouts::General), None)
			);
			assert_eq!(
				to_access_flags(crate::AccessPolicies::READ, stage, Layouts::Read, Some(crate::Formats::R32F)),
				vk::AccessFlags2::SHADER_READ
			);
		}
	}

	#[test]
	fn transfer_image_uses_request_only_transfer_usage() {
		// Blit uses alias transfer uses, and vkCmdBlitImage2 only needs transfer usage; extra bits are invalid for BC formats.
		let value = into_vk_image_usage_flags(
			crate::Uses::Image | crate::Uses::TransferSource | crate::Uses::TransferDestination,
			crate::Formats::BC7,
		);

		assert!(value == vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST);
	}
}
