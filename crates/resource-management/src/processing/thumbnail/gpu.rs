//! The GPU side of thumbnails: one thread-confined processor that draws image, material, and mesh thumbnails and reads
//! them back.
//!
//! GHI can't free images, buffers, or pipelines, so the processor keeps everything it creates for its whole life and
//! reuses it: one output image per path, growable staging, vertex, and index buffers, a pool of source images keyed by
//! format and size, and one kernel per distinct material program.

use utils::hash::HashMap;

use ghi::{
	context::{Context as _, ContextCreate as _},
	device::Device as _,
	submission::command_buffer::{
		BoundComputePipelineMode as _, BoundPassPipelineLayoutMode as _, BoundPipelineLayoutMode as _,
		BoundRasterizationPipelineMode as _, CommandBufferRecording as _, CommonCommandBufferMode as _,
		ComputeRecording as _, RasterizationRenderPassMode as _, TransferRecording as _,
	},
};
use utils::Extent;

use super::{
	MeshCamera, MeshDraw, TextureSource, ThumbnailError, ThumbnailRequest, fill_background,
	material::{COMMON_SOURCE, FIRST_TEXTURE_SLOT, MATERIAL_OUTPUT_SLOT},
};
use crate::{
	processing::gpu_worker::{
		ComputeKernel, GpuProcessor, OUTPUT_SLOT, OwnedContext, SOURCE_SLOT, create_besl_compute_kernel, create_context,
	},
	resources::thumbnail::{THUMBNAIL_EXTENT, THUMBNAIL_RGBA_BYTES},
};

/// The image thumbnail kernel, after [`COMMON_SOURCE`].
const TEXTURE_SOURCE: &str = include_str!("texture.besl");

/// The side of the square workgroup both thumbnail kernels are compiled with and dispatched in.
const WORKGROUP_SIZE: u32 = 8;

/// The alignment of each image's rows in the staging buffer, which every backend accepts as a copy's source offset.
const STAGING_ALIGNMENT: usize = 512;

/// Mirrors the push constants of `texture.besl`.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct TexturePushConstants {
	width: u32,
	height: u32,
	mode: u32,
	flags: u32,
}

/// Mirrors the push constants of `material.besl`.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct MaterialPushConstants {
	time: f32,
}

/// The `PooledImage` struct is a source image the processor uploads levels of the same format and size into.
struct PooledImage {
	format: ghi::Formats,
	extent: [u32; 2],
	image: ghi::ImageHandle,
}

/// The `GPUThumbnailProcessor` struct draws thumbnails on the thread a [`super::ThumbnailRenderer`]'s worker runs on.
///
/// Create it inside the worker's factory with [`Self::try_new`]; every request runs to completion before the next.
pub(crate) struct GPUThumbnailProcessor {
	gpu: OwnedContext,
	queue: ghi::QueueHandle,
	sampler: ghi::SamplerHandle,
	texture_kernel: ComputeKernel,
	texture_set: ghi::DescriptorSetHandle,
	/// What the image and material kernels write.
	storage_output: ghi::ImageHandle,
	/// What the mesh pipeline draws into, with `depth`.
	raster_output: ghi::ImageHandle,
	depth: ghi::ImageHandle,
	mesh_pipeline: ghi::PipelineHandle,
	staging: GrowableBuffer,
	vertices: GrowableBuffer,
	indices: GrowableBuffer,
	images: Vec<PooledImage>,
	/// The kernel and descriptor set of each material program drawn so far, by the hash of its source.
	materials: HashMap<u64, (ComputeKernel, ghi::DescriptorSetHandle)>,
}

impl GPUThumbnailProcessor {
	/// Creates a device whose queue draws and computes, and builds the image kernel and mesh pipeline.
	pub(crate) fn try_new() -> Result<Self, ThumbnailError> {
		let (mut gpu, queue) =
			create_context(ghi::WorkloadTypes::RASTER | ghi::WorkloadTypes::COMPUTE | ghi::WorkloadTypes::TRANSFER)?;
		let context = &mut gpu.context;

		let resources = [
			ghi::ShaderResourceDescriptor::single(
				SOURCE_SLOT,
				ghi::ResourceKind::CombinedImageSampler,
				ghi::AccessPolicies::READ,
			),
			ghi::ShaderResourceDescriptor::single(OUTPUT_SLOT, ghi::ResourceKind::StorageImage, ghi::AccessPolicies::WRITE),
		];
		let texture_kernel = create_besl_compute_kernel(
			context,
			"Image thumbnail",
			&[COMMON_SOURCE, TEXTURE_SOURCE].concat(),
			Extent::square(WORKGROUP_SIZE),
			resources,
			size_of::<TexturePushConstants>(),
		)?;
		let texture_set = context.create_descriptor_set(Some("Image thumbnail"), &texture_kernel.layout);
		let sampler = context.build_sampler(ghi::resources::sampler::Builder::new());

		let extent = Extent::square(THUMBNAIL_EXTENT);
		let storage_output = context.build_image(
			ghi::resources::image::Builder::new(ghi::Formats::RGBA8UNORM, ghi::Uses::Storage | ghi::Uses::TransferSource)
				.name("Thumbnail kernel output")
				.extent(extent),
		);
		let raster_output = context.build_image(
			ghi::resources::image::Builder::new(ghi::Formats::RGBA8UNORM, ghi::Uses::RenderTarget | ghi::Uses::TransferSource)
				.name("Thumbnail mesh output")
				.extent(extent),
		);
		let depth = context.build_image(
			ghi::resources::image::Builder::new(ghi::Formats::Depth32, ghi::Uses::DepthStencil)
				.name("Thumbnail mesh depth")
				.extent(extent)
				.optimized_clear_value(ghi::ClearValue::Depth(0.0)),
		);
		let mesh_pipeline = mesh_pipeline(context)?;

		let staging = GrowableBuffer::new(context, "Thumbnail staging", ghi::Uses::TransferSource);
		let vertices = GrowableBuffer::new(context, "Thumbnail mesh vertices", ghi::Uses::Vertex);
		let indices = GrowableBuffer::new(context, "Thumbnail mesh indices", ghi::Uses::Index);

		Ok(Self {
			gpu,
			queue,
			sampler,
			texture_kernel,
			texture_set,
			storage_output,
			raster_output,
			depth,
			mesh_pipeline,
			staging,
			vertices,
			indices,
			images: Vec::new(),
			materials: HashMap::default(),
		})
	}

	/// Uploads the image levels of `textures` from `input` into pooled images, one each, and returns the images with
	/// the copies that fill them.
	fn stage_textures(
		&mut self,
		textures: &[TextureSource],
		input: &[u8],
	) -> Result<(Vec<ghi::ImageHandle>, Vec<ghi::BufferImageCopyDescriptor>), ThumbnailError> {
		let mut layouts = Vec::with_capacity(textures.len());
		let mut size = 0_usize;
		for texture in textures {
			let layout = ghi::ImageCopyLayout::new(texture.format, Extent::rectangle(texture.extent[0], texture.extent[1]), 1)
				.ok_or_else(|| {
					ThumbnailError::from(
						"A thumbnail's image level is too large to stage. The most likely cause is corrupt image metadata."
							.to_string(),
					)
				})?;
			let offset = size.next_multiple_of(STAGING_ALIGNMENT);
			size = offset + layout.padded_size;
			layouts.push((offset, layout));
		}
		self.staging.reserve(&mut self.gpu.context, size);

		// SAFETY: Every request waits for its submission, so no submitted work reads the staging buffer.
		let mapping = unsafe { self.gpu.context.map_unsynchronized(self.staging.buffer) };
		// SAFETY: The staging buffer stays mapped and unaliased for the slice's lifetime before the GPU copies are recorded.
		let staging = unsafe { mapping.into_bytes() };
		let mut used = Vec::with_capacity(textures.len());
		let mut copies = Vec::with_capacity(textures.len());
		for (texture, (offset, layout)) in textures.iter().zip(&layouts) {
			let source = input.get(texture.bytes.clone()).filter(|bytes| bytes.len() == layout.compact_size).ok_or_else(|| {
				ThumbnailError::from("A thumbnail's image level doesn't match its size. The most likely cause is an image payload of another format.".to_string())
			})?;
			layout.write_rows(
				&mut staging[*offset..*offset + layout.padded_size],
				source,
				layout.compact_bytes_per_row,
			);
			let image = self.pooled_image(texture, &used);
			used.push(image);
			copies.push(layout.copy(self.staging.buffer.into(), *offset, image.into(), 0));
		}
		Ok((used, copies))
	}

	/// Returns a pooled image of the texture's format and size that `taken` doesn't hold, creating one when none is free.
	fn pooled_image(&mut self, texture: &TextureSource, taken: &[ghi::ImageHandle]) -> ghi::ImageHandle {
		if let Some(pooled) = self
			.images
			.iter()
			.find(|pooled| pooled.format == texture.format && pooled.extent == texture.extent && !taken.contains(&pooled.image))
		{
			return pooled.image;
		}
		let image = self.gpu.context.build_image(
			ghi::resources::image::Builder::new(texture.format, ghi::Uses::Image | ghi::Uses::TransferDestination)
				.name("Thumbnail source image")
				.extent(Extent::rectangle(texture.extent[0], texture.extent[1])),
		);
		self.images.push(PooledImage {
			format: texture.format,
			extent: texture.extent,
			image,
		});
		image
	}

	/// Draws an image level into the kernel output and reads it back.
	fn draw_texture(&mut self, texture: &TextureSource, input: &[u8]) -> Result<Vec<u8>, ThumbnailError> {
		let (images, copies) = self.stage_textures(std::slice::from_ref(texture), input)?;
		self.gpu.context.write(&[
			ghi::DescriptorWrite::combined_image_sampler(
				self.texture_set,
				SOURCE_SLOT,
				images[0],
				self.sampler,
				ghi::Layouts::Read,
			),
			ghi::DescriptorWrite::image(self.texture_set, OUTPUT_SLOT, self.storage_output, ghi::Layouts::General),
		]);
		let push_constants = TexturePushConstants {
			width: texture.extent[0],
			height: texture.extent[1],
			mode: texture.mode as u32,
			flags: texture.flags,
		};
		self.dispatch(&copies, self.texture_kernel.pipeline, self.texture_set, push_constants)
	}

	/// Draws a material on a sphere into the kernel output, compiling its program the first time, and reads it back.
	fn draw_material(&mut self, source: &str, textures: &[TextureSource], input: &[u8]) -> Result<Vec<u8>, ThumbnailError> {
		let key = {
			use std::hash::{Hash as _, Hasher as _};
			let mut hasher = utils::hash::FxHasher::with_seed(0x54_48_55_4d_42);
			source.hash(&mut hasher);
			hasher.finish()
		};
		let (kernel, set) = match self.materials.get(&key) {
			Some((kernel, set)) => (kernel.clone(), *set),
			None => {
				let resources = std::iter::once(ghi::ShaderResourceDescriptor::single(
					ghi::ResourceSlot::new(MATERIAL_OUTPUT_SLOT),
					ghi::ResourceKind::StorageImage,
					ghi::AccessPolicies::WRITE,
				))
				.chain((0..textures.len() as u32).map(|index| {
					ghi::ShaderResourceDescriptor::single(
						ghi::ResourceSlot::new(FIRST_TEXTURE_SLOT + index),
						ghi::ResourceKind::CombinedImageSampler,
						ghi::AccessPolicies::READ,
					)
				}));
				let kernel = create_besl_compute_kernel(
					&mut self.gpu.context,
					"Material thumbnail",
					source,
					Extent::square(WORKGROUP_SIZE),
					resources,
					size_of::<MaterialPushConstants>(),
				)?;
				let set = self
					.gpu
					.context
					.create_descriptor_set(Some("Material thumbnail"), &kernel.layout);
				self.materials.insert(key, (kernel.clone(), set));
				(kernel, set)
			}
		};

		let (images, copies) = self.stage_textures(textures, input)?;
		let mut writes = Vec::with_capacity(images.len() + 1);
		writes.push(ghi::DescriptorWrite::image(
			set,
			ghi::ResourceSlot::new(MATERIAL_OUTPUT_SLOT),
			self.storage_output,
			ghi::Layouts::General,
		));
		for (index, image) in images.iter().enumerate() {
			writes.push(ghi::DescriptorWrite::combined_image_sampler(
				set,
				ghi::ResourceSlot::new(FIRST_TEXTURE_SLOT + index as u32),
				*image,
				self.sampler,
				ghi::Layouts::Read,
			));
		}
		self.gpu.context.write(&writes);
		self.dispatch(&copies, kernel.pipeline, set, MaterialPushConstants { time: 0.0 })
	}

	/// Records the uploads in `copies`, one dispatch of a thumbnail kernel over every pixel, and the readback of the
	/// kernel output, then returns its pixels once the GPU finished.
	fn dispatch<P: bytemuck::Pod>(
		&mut self,
		copies: &[ghi::BufferImageCopyDescriptor],
		pipeline: ghi::PipelineHandle,
		set: ghi::DescriptorSetHandle,
		push_constants: P,
	) -> Result<Vec<u8>, ThumbnailError> {
		let output = self.storage_output;
		let copy = self.gpu.context.record(self.queue, Some("Draw thumbnail"), |recording| {
			if !copies.is_empty() {
				recording.copy_buffer_to_images(copies);
			}
			let command = recording.bind_compute_pipeline(pipeline);
			command.bind_descriptor_sets(&[set]);
			command.write_push_constant(0, push_constants);
			command.dispatch(ghi::DispatchExtent::new(
				Extent::square(THUMBNAIL_EXTENT),
				Extent::square(WORKGROUP_SIZE),
			));
			recording.transfer_texture(output.into())
		});
		self.read_back(copy)
	}

	/// Draws a mesh's primitives into the raster output, then reads it back and fills what they left uncovered.
	fn draw_mesh(
		&mut self,
		vertices: std::ops::Range<usize>,
		indices: std::ops::Range<usize>,
		draws: &[MeshDraw],
		camera: MeshCamera,
		input: &[u8],
	) -> Result<Vec<u8>, ThumbnailError> {
		let truncated = || {
			ThumbnailError::from(
				"A mesh thumbnail's streams lie past its input. The most likely cause is a bug in how the mesh was packed."
					.to_string(),
			)
		};
		let vertex_bytes = input.get(vertices).ok_or_else(truncated)?;
		let index_bytes = input.get(indices).ok_or_else(truncated)?;
		self.vertices.write(&mut self.gpu.context, vertex_bytes);
		self.indices.write(&mut self.gpu.context, index_bytes);

		let (pipeline, vertex_buffer, index_buffer) = (self.mesh_pipeline, self.vertices.buffer, self.indices.buffer);
		let (output, depth) = (self.raster_output, self.depth);
		let copy = self.gpu.context.record(self.queue, Some("Draw mesh thumbnail"), |recording| {
			let attachments = [
				ghi::AttachmentInformation::color(
					output,
					ghi::Layouts::RenderTarget,
					ghi::LoadOp::Clear(ghi::ClearValue::Color(utils::RGBA::new(0.0, 0.0, 0.0, 0.0))),
					ghi::StoreOp::Store,
				),
				ghi::AttachmentInformation::depth(
					depth,
					ghi::Layouts::RenderTarget,
					ghi::LoadOp::Clear(ghi::ClearValue::Depth(0.0)),
					ghi::StoreOp::Store,
				),
			];
			let mut pass = recording.render_pass(Extent::square(THUMBNAIL_EXTENT), &attachments);
			let vertex_buffer = pass.use_vertex_buffer(vertex_buffer);
			let index_buffer =
				pass.use_index_buffer(ghi::BufferDescriptor::from(index_buffer).index_type(ghi::DataTypes::U16));
			let render_pass = pass.begin();
			render_pass.bind_vertex_buffers(&[vertex_buffer]);
			render_pass.bind_index_buffer(index_buffer);
			let bound = render_pass.bind_raster_pipeline(pipeline);
			bound.write_push_constant(0, camera);
			for draw in draws {
				bound.draw_indexed(draw.index_count, 1, draw.first_index, draw.vertex_offset, 0);
			}
			render_pass.end_render_pass();
			recording.transfer_texture(output.into())
		});
		let mut pixels = self.read_back(copy)?;
		fill_background(&mut pixels);
		Ok(pixels)
	}

	/// Returns the pixels of a recorded transfer of a thumbnail-sized RGBA8 image.
	fn read_back(
		&mut self,
		copy: Result<ghi::TextureCopyHandle, ghi::TextureTransferError>,
	) -> Result<Vec<u8>, ThumbnailError> {
		let failed = || {
			ThumbnailError::from(
				"GPU thumbnail drawing failed. The most likely cause is a graphics backend validation or command-execution error."
					.to_string(),
			)
		};
		let copy = copy.map_err(|_| failed())?;
		#[cfg(debug_assertions)]
		if self.gpu.context.has_errors() {
			return Err(failed());
		}
		let readback = self.gpu.context.get_image_data(copy).map_err(|_| failed())?;
		let pixels = readback.bytes.get(..THUMBNAIL_RGBA_BYTES).ok_or_else(failed)?;
		Ok(pixels.to_vec())
	}
}

impl GpuProcessor for GPUThumbnailProcessor {
	type Request = ThumbnailRequest;
	type Result = Result<Vec<u8>, ThumbnailError>;

	fn process(&mut self, request: ThumbnailRequest, input: Vec<u8>) -> Self::Result {
		match request {
			ThumbnailRequest::Texture(texture) => self.draw_texture(&texture, &input),
			ThumbnailRequest::Material { source, textures } => self.draw_material(&source, &textures, &input),
			ThumbnailRequest::Mesh {
				vertices,
				indices,
				draws,
				camera,
			} => self.draw_mesh(vertices, indices, &draws, camera, &input),
		}
	}
}

/// The `GrowableBuffer` struct is a host-written buffer that grows to the largest request it served, since GHI can't
/// free a buffer to make a larger one.
struct GrowableBuffer {
	buffer: ghi::BufferHandle<[u8]>,
	length: usize,
}

impl GrowableBuffer {
	/// The bytes a buffer starts with, enough for most thumbnails.
	const INITIAL_LENGTH: usize = 1 << 20;

	fn new(context: &mut ghi::implementation::Context, name: &str, uses: ghi::Uses) -> Self {
		let buffer = context.build_buffer::<[u8]>(
			ghi::resources::buffer::Builder::new(uses)
				.name(name)
				.host_access(ghi::HostAccess::Write)
				.length(Self::INITIAL_LENGTH),
		);
		Self {
			buffer,
			length: Self::INITIAL_LENGTH,
		}
	}

	/// Grows the buffer to hold at least `length` bytes, at least doubling it so repeated growth stays rare.
	fn reserve(&mut self, context: &mut ghi::implementation::Context, length: usize) {
		if length > self.length {
			self.length = length.max(self.length * 2);
			context.resize_buffer(self.buffer, self.length);
		}
	}

	/// Copies `bytes` to the start of the buffer, growing it first when they don't fit.
	fn write(&mut self, context: &mut ghi::implementation::Context, bytes: &[u8]) {
		self.reserve(context, bytes.len());
		// SAFETY: Every request waits for its submission, so no submitted work reads the buffer.
		let mapping = unsafe { context.map_unsynchronized(self.buffer) };
		// SAFETY: The buffer remains mapped and unaliased for the slice's lifetime during the copy below.
		let mapped = unsafe { mapping.into_bytes() };
		mapped[..bytes.len()].copy_from_slice(bytes);
	}
}

/// The vertex layout of a mesh thumbnail: a position and a normal, three floats each, interleaved.
const MESH_VERTEX_LAYOUT: [ghi::resources::pipelines::VertexElement<'static>; 2] = [
	ghi::resources::pipelines::VertexElement::new("POSITION", ghi::DataTypes::Float3, 0),
	ghi::resources::pipelines::VertexElement::new("NORMAL", ghi::DataTypes::Float3, 0),
];

/// The sRGB encoding and the gray shading every mesh fragment shares, in GLSL and HLSL spelling; see the thumbnails
/// reference for the formula.
const MESH_FRAGMENT_GLSL: &str = r#"#version 450
#pragma shader_stage(fragment)
layout(location = 0) in vec3 in_normal;
layout(location = 0) out vec4 out_color;
float encode(float value) {
	return value <= 0.0031308 ? value * 12.92 : 1.055 * pow(value, 1.0 / 2.4) - 0.055;
}
void main() {
	vec3 normal = normalize(in_normal);
	normal = normal.z < 0.0 ? -normal : normal;
	float wrapped = 0.5 * dot(normal, normalize(vec3(-1.0, 1.0, 1.0))) + 0.5;
	float gray = encode(clamp(0.8 * wrapped * wrapped, 0.0, 1.0));
	out_color = vec4(gray, gray, gray, 1.0);
}"#;

const MESH_VERTEX_GLSL: &str = r#"#version 450
#pragma shader_stage(vertex)
layout(location = 0) in vec3 in_position;
layout(location = 1) in vec3 in_normal;
layout(location = 0) out vec3 out_normal;
layout(push_constant) uniform Camera {
	layout(offset = 128) mat4 view_projection;
	vec4 rotation[3];
} camera;
void main() {
	out_normal = vec3(dot(camera.rotation[0].xyz, in_normal), dot(camera.rotation[1].xyz, in_normal), dot(camera.rotation[2].xyz, in_normal));
	gl_Position = camera.view_projection * vec4(in_position, 1.0);
}"#;

const MESH_MSL: &str = r#"#include <metal_stdlib>
using namespace metal;
struct VertexInput { float3 position [[attribute(0)]]; float3 normal [[attribute(1)]]; };
struct VertexOutput { float4 position [[position]]; float3 normal; };
struct Camera { float4x4 view_projection; float4 rotation[3]; };
float encode(float value) {
	return value <= 0.0031308 ? value * 12.92 : 1.055 * pow(value, 1.0 / 2.4) - 0.055;
}
vertex VertexOutput vertex_main(VertexInput input [[stage_in]], constant Camera& camera [[buffer(15)]]) {
	VertexOutput output;
	output.normal = float3(dot(camera.rotation[0].xyz, input.normal), dot(camera.rotation[1].xyz, input.normal), dot(camera.rotation[2].xyz, input.normal));
	output.position = camera.view_projection * float4(input.position, 1.0);
	return output;
}
fragment float4 fragment_main(VertexOutput input [[stage_in]]) {
	float3 normal = normalize(input.normal);
	normal = normal.z < 0.0 ? -normal : normal;
	float wrapped = 0.5 * dot(normal, normalize(float3(-1.0, 1.0, 1.0))) + 0.5;
	float gray = encode(clamp(0.8 * wrapped * wrapped, 0.0, 1.0));
	return float4(gray, gray, gray, 1.0);
}"#;

const MESH_HLSL: &str = r#"struct VertexInput { float3 position : TEXCOORD0; float3 normal : TEXCOORD1; };
struct VertexOutput { float4 position : SV_POSITION; float3 normal : NORMAL0; };
struct Camera { float4x4 view_projection; float4 rotation[3]; };
ConstantBuffer<Camera> push_constant : register(b0, space0);
float encode(float value) {
	return value <= 0.0031308 ? value * 12.92 : 1.055 * pow(value, 1.0 / 2.4) - 0.055;
}
VertexOutput vertex_main(VertexInput input) {
	VertexOutput output;
	output.normal = float3(dot(push_constant.rotation[0].xyz, input.normal), dot(push_constant.rotation[1].xyz, input.normal), dot(push_constant.rotation[2].xyz, input.normal));
	output.position = mul(push_constant.view_projection, float4(input.position, 1.0));
	return output;
}
float4 fragment_main(VertexOutput input) : SV_TARGET0 {
	float3 normal = normalize(input.normal);
	normal = normal.z < 0.0 ? -normal : normal;
	float wrapped = 0.5 * dot(normal, normalize(float3(-1.0, 1.0, 1.0))) + 0.5;
	float gray = encode(clamp(0.8 * wrapped * wrapped, 0.0, 1.0));
	return float4(gray, gray, gray, 1.0);
}"#;

/// Compiles the mesh thumbnail's native shaders and builds its pipeline: both faces drawn, nearest in front.
fn mesh_pipeline(context: &mut ghi::implementation::Context) -> Result<ghi::PipelineHandle, ThumbnailError> {
	let shader = |context: &mut ghi::implementation::Context, name: &str, stage, glsl: &str, entry_point: &str| {
		let compiled = ghi::resources::shader::compile(
			name,
			ghi::resources::shader::ShaderSource::PlatformNative {
				glsl,
				msl: MESH_MSL,
				msl_entry_point: entry_point,
				hlsl: MESH_HLSL,
				hlsl_entry_point: entry_point,
			},
		)
		.map_err(|error| ThumbnailError::from(format!("The mesh thumbnail's {name} shader failed to compile. The most likely cause is unsupported native shader syntax. Error: {error}")))?;
		context
			.create_shader(Some(name), compiled.as_source(), stage, [])
			.map_err(|_| {
				ThumbnailError::from(format!(
					"The mesh thumbnail's {name} shader couldn't be created. The most likely cause is the backend rejected it."
				))
			})
	};
	let vertex = shader(context, "vertex", ghi::ShaderTypes::Vertex, MESH_VERTEX_GLSL, "vertex_main")?;
	let fragment = shader(
		context,
		"fragment",
		ghi::ShaderTypes::Fragment,
		MESH_FRAGMENT_GLSL,
		"fragment_main",
	)?;
	let push_constants = [ghi::resources::pipelines::PushConstantRange::new(
		0,
		size_of::<MeshCamera>() as u32,
	)];
	let shaders = [
		ghi::ShaderParameter::new(&vertex, ghi::ShaderTypes::Vertex),
		ghi::ShaderParameter::new(&fragment, ghi::ShaderTypes::Fragment),
	];
	let attachments = [
		ghi::resources::pipelines::raster::AttachmentDescriptor::new(ghi::Formats::RGBA8UNORM),
		ghi::resources::pipelines::raster::AttachmentDescriptor::new(ghi::Formats::Depth32),
	];
	Ok(ghi::ContextCreate::create_raster_pipeline(
		context,
		ghi::resources::pipelines::raster::Builder::new(&push_constants, &MESH_VERTEX_LAYOUT, &shaders, &attachments)
			.name("Mesh thumbnail")
			.cull_mode(ghi::resources::pipelines::raster::CullMode::None),
	))
}

#[cfg(test)]
mod tests {
	use super::*;
	use crate::processing::thumbnail::{
		TextureMode,
		material::{ParameterValue, material_program},
		mesh_camera,
	};

	/// Returns a processor, or `None` on a machine without a GPU, where the test is skipped.
	fn processor() -> Option<GPUThumbnailProcessor> {
		match GPUThumbnailProcessor::try_new() {
			Ok(processor) => Some(processor),
			Err(error) => {
				eprintln!("Skipping a GPU thumbnail test: {error}");
				None
			}
		}
	}

	/// Returns the RGBA bytes of pixel (x, y) of a thumbnail.
	fn pixel(pixels: &[u8], x: u32, y: u32) -> [u8; 4] {
		let start = ((y * THUMBNAIL_EXTENT + x) * 4) as usize;
		pixels[start..start + 4].try_into().unwrap()
	}

	/// Writes a thumbnail to `THUMBNAIL_TEST_PNG_DIR/<name>.png` when the variable is set, to look at what a test drew.
	fn dump(name: &str, pixels: &[u8]) {
		if let Ok(directory) = std::env::var("THUMBNAIL_TEST_PNG_DIR") {
			image::RgbaImage::from_raw(THUMBNAIL_EXTENT, THUMBNAIL_EXTENT, pixels.to_vec())
				.unwrap()
				.save(std::path::Path::new(&directory).join(format!("{name}.png")))
				.unwrap();
		}
	}

	#[test]
	fn a_wide_image_spans_the_width_centered_over_the_checkerboard() {
		let Some(mut processor) = processor() else { return };
		// A 4x2 image, red on the left half and blue on the right.
		let red = [255, 0, 0, 255];
		let blue = [0, 0, 255, 255];
		let input = [red, red, blue, blue, red, red, blue, blue].concat();
		let texture = TextureSource {
			format: ghi::Formats::RGBA8UNORM,
			extent: [4, 2],
			bytes: 0..input.len(),
			mode: TextureMode::AsStored,
			flags: 0,
		};
		let pixels = processor
			.process(ThumbnailRequest::Texture(texture), input)
			.expect("The image thumbnail should draw.");
		dump("image", &pixels);

		assert_eq!(pixel(&pixels, 16, 64), red);
		assert_eq!(pixel(&pixels, 112, 64), blue);
		// The image is 64 pixels tall, so the top 32 rows show the checkerboard's top-left square.
		assert_pixel_near(pixel(&pixels, 4, 4), [77, 77, 77, 255], 1);
	}

	/// Asserts that `actual` matches `expected` within `tolerance` per RGB channel (for cross-GPU 1-LSB rounding) with
	/// exact alpha.
	fn assert_pixel_near(actual: [u8; 4], expected: [u8; 4], tolerance: u8) {
		assert!(
			actual[0].abs_diff(expected[0]) <= tolerance
				&& actual[1].abs_diff(expected[1]) <= tolerance
				&& actual[2].abs_diff(expected[2]) <= tolerance
				&& actual[3] == expected[3],
			"Expected pixel near {expected:?} (within +/-{tolerance} RGB), got {actual:?}."
		);
	}

	/// Verifies an impostor shows a frame of its atlas the way its mesh looks: a frame's right half is on the viewer's
	/// left, and texels the mesh doesn't cover let the background through.
	#[test]
	fn an_impostor_shows_a_frame_of_its_atlas() {
		let Some(mut processor) = processor() else { return };
		let graph = crate::formats::bemx::json::parse(
			r#"{ nodes: [
				{ name: "color", node: "geompropvalue", geomprop: "impostor_base_color", type: "vector3" },
				{ name: "normal", node: "geompropvalue", geomprop: "impostor_normal", type: "vector3" },
				{ name: "roughness", node: "geompropvalue", geomprop: "impostor_roughness", type: "float" },
				{ name: "coverage", node: "geompropvalue", geomprop: "impostor_coverage", type: "float" },
				{ name: "surface", node: "surface", base_color: "color", normal: "normal", roughness: "roughness", opacity: "coverage" },
			] }"#,
		)
		.expect("The test graph should parse.");
		let image = |name: &str| (name.to_string(), ParameterValue::Image(format!("{name}.png")));
		let parameters = [
			image("albedo"),
			image("normal_depth"),
			image("surface"),
			("frames".to_string(), ParameterValue::Components(vec![4.0])),
			("projection".to_string(), ParameterValue::Components(vec![0.0])),
		];
		let program = material_program(crate::asset::impostor::IMPOSTOR_DOMAIN, &graph, &parameters)
			.expect("The impostor program should be written.");
		assert_eq!(program.images, ["albedo.png", "normal_depth.png", "surface.png"]);

		// Every frame is 16 texels: red in its left half, green in its right, and covered in its middle rows alone.
		const SIDE: u32 = 64;
		let texels = |texel: fn(u32, u32) -> [u8; 4]| {
			(0..SIDE * SIDE).flat_map(move |index| texel(index % SIDE % 16, index / SIDE % 16))
		};
		let mut input = Vec::new();
		let textures = [
			texels(|x, y| {
				[
					if x < 8 { 255 } else { 0 },
					if x < 8 { 0 } else { 255 },
					0,
					if (4..12).contains(&y) { 255 } else { 0 },
				]
			})
			.collect::<Vec<_>>(),
			// The normal points up and toward +X and +Z, where the picture looks from and is lit from.
			texels(|_, _| [201, 201, 201, 128]).collect(),
			texels(|_, _| [255, 0, 255, 0]).collect(),
		]
		.map(|layer| {
			let start = input.len();
			input.extend(layer);
			TextureSource {
				format: ghi::Formats::RGBA8UNORM,
				extent: [SIDE, SIDE],
				bytes: start..input.len(),
				mode: super::super::TextureMode::AsStored,
				flags: 0,
			}
		});
		let request = ThumbnailRequest::Material {
			source: program.source,
			textures: textures.into(),
		};
		let pixels = processor
			.process(request, input)
			.expect("The impostor thumbnail should draw.");
		dump("impostor", &pixels);

		let [r, g, ..] = pixel(&pixels, 40, 64);
		assert!(g > 60 && r < g / 2, "The viewer's left should be green, not {:?}.", [r, g]);
		let [r, g, ..] = pixel(&pixels, 88, 64);
		assert!(r > 60 && g < r / 2, "The viewer's right should be red, not {:?}.", [r, g]);
		assert_eq!(pixel(&pixels, 56, 12), [51, 51, 51, 255]);
	}

	#[test]
	fn a_red_material_shades_a_red_sphere() {
		let Some(mut processor) = processor() else { return };
		let graph = crate::formats::bemx::json::parse(
			r#"{ nodes: [
				{ name: "color", node: "parameter", parameter: "color", type: "color3" },
				{ name: "surface", node: "surface", base_color: "color", roughness: 0.5 },
			] }"#,
		)
		.expect("The test graph should parse.");
		let parameters = [("color".to_string(), ParameterValue::Components(vec![1.0, 0.0, 0.0]))];
		let program = material_program("World", &graph, &parameters).expect("The material program should be written.");
		let request = ThumbnailRequest::Material {
			source: program.source,
			textures: Vec::new(),
		};
		let pixels = processor
			.process(request, Vec::new())
			.expect("The material thumbnail should draw.");
		dump("material", &pixels);

		let [r, g, b, a] = pixel(&pixels, 64, 64);
		assert!(
			r > 100 && g < r / 2 && b < r / 2 && a == 255,
			"The sphere's center should be red, not {:?}.",
			[r, g, b, a]
		);
		assert_pixel_near(pixel(&pixels, 2, 2), [77, 77, 77, 255], 1);
	}

	#[test]
	fn a_cube_fills_the_center_with_gray() {
		let Some(mut processor) = processor() else { return };
		// A unit cube: four vertices per face so each face keeps its own normal, two triangles per face.
		let mut vertices = Vec::new();
		let mut indices = Vec::<u16>::new();
		for axis in 0..3 {
			for sign in [-1.0f32, 1.0] {
				let mut normal = [0.0; 3];
				normal[axis] = sign;
				let (u, v) = ((axis + 1) % 3, (axis + 2) % 3);
				let base = (vertices.len() / 6) as u16;
				for corner in [[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]] {
					let mut position = [0.0; 3];
					position[axis] = sign;
					position[u] = corner[0];
					position[v] = corner[1];
					vertices.extend_from_slice(&position);
					vertices.extend_from_slice(&normal);
				}
				indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
			}
		}
		let mut input = bytemuck::cast_slice::<f32, u8>(&vertices).to_vec();
		let vertex_bytes = 0..input.len();
		input.extend_from_slice(bytemuck::cast_slice(&indices));
		let request = ThumbnailRequest::Mesh {
			vertices: vertex_bytes.clone(),
			indices: vertex_bytes.end..input.len(),
			draws: vec![MeshDraw {
				index_count: indices.len() as u32,
				first_index: 0,
				vertex_offset: 0,
			}],
			camera: mesh_camera([-1.0; 3], [1.0; 3]),
		};
		let pixels = processor.process(request, input).expect("The mesh thumbnail should draw.");
		dump("mesh", &pixels);

		let [r, g, b, a] = pixel(&pixels, 64, 64);
		assert!(
			r == g && g == b && a == 255 && r > 40,
			"The cube's center should be opaque gray, not {:?}.",
			[r, g, b, a]
		);
		assert_eq!(pixel(&pixels, 1, 1), [77, 77, 77, 255]);
	}
}
