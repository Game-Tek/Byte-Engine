//! The GPU half of an impostor bake: it loads one mesh as the renderer loads it, draws every frame of the atlas with the
//! visibility pipelines, captures each covered texel's surface with the material's own generated code, and reads the
//! frames back for [`AtlasBuilder`].
//!
//! The meshes, materials, and textures load through the lightmap bake's [`BakeLoad`]. The draws run the renderer's own
//! `meshlet-task`, visibility, and coverage shaders, dispatched directly instead of from GPU-built work ranges, and the
//! [`IMPOSTOR_BAKE_SHADER`]. The model's bake assembles the coverage and bake shaders from the mesh's own materials
//! and hands them over in the [`ImpostorRequest`]. Only the views and the readback are the bake's own. The [impostor bake note](/docs/develop/rendering/impostors#bake-steps) describes the steps.

use std::time::Duration;

use ghi::context::{Context as _, ContextCreate as _};
use ghi::submission::command_buffer::{
	BoundComputePipelineMode as _, BoundPassPipelineLayoutMode as _, BoundPipelineLayoutMode as _,
	BoundRasterizationPipelineMode as _, BoundScreenPipelineMode as _, RasterizationRenderPassMode as _,
};
use ghi::submission::frame::Frame as _;
use ghi::submission::queue::{FrameRequest, Queue as _, QueueExecution as _};
use math::{Point, Vector};
use resource_management::Reference;
use resource_management::asset::impostor::{ImpostorBaker, ImpostorRequest};
use resource_management::processing::processors::impostor::{ImpostorAtlas, frame_direction};
use resource_management::resource::resource_manager::ResourceManager;
use resource_management::resources::shading::material::Variant as ResourceVariant;
use resource_management::types::AlphaMode;
use utils::Extent;

use crate::core::handle::Handle;
use crate::rendering::baking::{BakeGpu, BakeJob, BakeSession, bake_on};
use crate::rendering::lighting::lightmaps::gpu::{LoadedScene, POLL_INTERVAL, load_scene, upload};
use crate::rendering::pipelines::pipeline_compilation::PipelineManager;
use crate::rendering::pipelines::visibility::geometry::{
	CHUNK_BITS, GeometryHandles, MAX_WORK_ITEMS_PER_INSTANCE, WORK_RANGES,
};
use crate::rendering::pipelines::visibility::layout::set_layouts;
use crate::rendering::pipelines::visibility::layout::shader_data::{
	FIXED_CUTOFF, MESH_INSTANCE_FLAG_DOUBLE_SIDED, MaterialData, MaterialEvaluationPushConstant, ShaderFrame,
	ShaderMeshInstance, ShaderViewData,
};
use crate::rendering::pipelines::visibility::layout::{MAX_MATERIALS, MESHLET_CULLING_TASK_GROUP_SIZE};
use crate::rendering::pipelines::visibility::materials::material_parameters::MaterialParameters;
use crate::rendering::pipelines::visibility::materials::{
	COVERAGE_SHADERS, IMPOSTOR_BAKE_SHADER, MESHLET_DRAW_PUSH_CONSTANT_MEMBERS, impostor_bake_arm_key,
};
use crate::rendering::scene::renderable::mesh::MeshSource;
use crate::rendering::shaders::set_layout::{Layer, SetLayout, SetLayouts};
use crate::rendering::{GraphicsDevice, PipelineManagerClient, PipelineRef, PipelineState, View};

/// The solid and masked visibility pipelines, one-sided then double-sided, in the order of [`WorkRange`].
const VISIBILITY_PIPELINES: [&str; 4] = [
	"byte_engine/rendering/visibility/visibility.pipeline",
	"byte_engine/rendering/visibility/masked-visibility.pipeline",
	"byte_engine/rendering/visibility/double-sided-visibility.pipeline",
	"byte_engine/rendering/visibility/double-sided-masked-visibility.pipeline",
];
/// The layers of the sets the draws read, taken from the task shader every one of [`VISIBILITY_PIPELINES`] runs. The
/// pipelines bake before the bake starts, so a store that holds nothing else holds that shader.
const LAYERS: [Layer; 2] = [
	Layer::new(set_layouts::SCENE.path(), CAMERA_TASK_SHADER),
	Layer::new(set_layouts::OCCLUSION.path(), CAMERA_TASK_SHADER),
];
const CAMERA_TASK_SHADER: &str = "byte_engine/rendering/visibility/camera-meshlet-task.besl";
/// The full-screen pipeline that runs [`IMPOSTOR_BAKE_SHADER`] over the tiled atlas's visibility buffer.
const IMPOSTOR_BAKE_PIPELINE: &str = "byte_engine/rendering/visibility/impostor-bake.pipeline";
/// The tile-clamped Jump Flood Algorithm compute pipeline that dilates uncovered texels on the GPU.
const IMPOSTOR_DILATE_PIPELINE: &str = "byte_engine/rendering/visibility/impostor-dilate.pipeline";
/// The compute pipeline that blends silhouette ring-1 neighbors, resolves JFA seeds, and packs 8-bit sRGB/unorm atlas layers.
const IMPOSTOR_PACK_PIPELINE: &str = "byte_engine/rendering/visibility/impostor-pack.pipeline";
/// Workgroup width and height of [`IMPOSTOR_DILATE_PIPELINE`] and [`IMPOSTOR_PACK_PIPELINE`].
const IMPOSTOR_POST_WORKGROUP: u32 = 8;
/// The pipelines the bake may run, which the asset manager bakes before it.
const BAKE_PIPELINES: [&str; 7] = [
	VISIBILITY_PIPELINES[0],
	VISIBILITY_PIPELINES[1],
	VISIBILITY_PIPELINES[2],
	VISIBILITY_PIPELINES[3],
	IMPOSTOR_BAKE_PIPELINE,
	IMPOSTOR_DILATE_PIPELINE,
	IMPOSTOR_PACK_PIPELINE,
];
/// The words before the first work item of `mesh_dispatch_work`, two per work range of the renderer's. Matches
/// `WORK_HEADER` in `layouts/scene_records.besl`.
const WORK_HEADER: usize = WORK_RANGES * 2;
/// The meshlets one work item names, and the most items one instance names, which the item's low [`CHUNK_BITS`]
/// count, as in the work items `work-scatter.besl` writes.
const CHUNK_MESHLETS: u32 = MESHLET_CULLING_TASK_GROUP_SIZE;
const MAX_INSTANCE_CHUNKS: u32 = MAX_WORK_ITEMS_PER_INSTANCE as u32;
/// A visibility ID no drawn triangle has, as `VISIBILITY_EMPTY` in `layouts/scene_records.besl`.
const VISIBILITY_CLEAR: ghi::LoadOp = ghi::LoadOp::Clear(ghi::ClearValue::Integer(u32::MAX, 0, 0, 0));
/// How far from the bake sphere's center each frame's camera stands, in radii. The task shader drops meshlets that face
/// away from the camera's position, which only agrees with an orthographic view's parallel rays from far away: up close,
/// it drops meshlets on the silhouette that the frame shows. At this distance the two directions differ by at most a
/// thousandth of a radian, and `f32` still resolves the sphere's depth finer than the atlas stores it.
const VIEW_DISTANCE: f32 = 1024.0;
/// How long the pipelines may take to compile before the bake gives up.
const PIPELINE_TIMEOUT: Duration = Duration::from_secs(300);

/// The `VisibilityBaker` struct is the engine's [`ImpostorBaker`]: it draws impostor atlases with the visibility
/// renderer's own shaders, so an impostor looks like the mesh it replaces.
///
/// `configure_default_baking` installs it with
/// [`AssetManager::set_impostor_baker`](resource_management::asset::manager::AssetManager::set_impostor_baker).
pub(crate) struct VisibilityBaker {
	/// Where the bakes run, from [`spawn_bake_worker`](crate::rendering::baking::spawn_bake_worker).
	pub(crate) worker: flume::Sender<BakeJob>,
}

impl ImpostorBaker for VisibilityBaker {
	fn identity(&self) -> u64 {
		// Raise it when a change to the bake changes the atlases it draws.
		3
	}

	fn surface_shader(&self) -> &'static str {
		IMPOSTOR_BAKE_SHADER
	}

	fn coverage_shader(&self) -> Option<&'static str> {
		Some(COVERAGE_SHADERS[0])
	}

	fn pipelines(&self) -> &[&'static str] {
		&BAKE_PIPELINES
	}

	fn bake(&self, request: ImpostorRequest) -> Box<dyn FnOnce(ResourceManager) -> Result<ImpostorAtlas, String> + Send> {
		let worker = self.worker.clone();
		Box::new(move |resources| bake_on(&worker, move |gpu| bake(gpu, resources, request)))
	}
}

/// Strips GPU row pitch padding from an `RGBA8UNORM` readback when needed, returning `readback.bytes` zero-copy when
/// tightly packed (every power-of-two resolution >= 64).
fn readback_rgba8(readback: ghi::TextureReadback, resolution: u32) -> Vec<u8> {
	let row_bytes = (resolution * 4) as usize;
	if readback.bytes_per_row == row_bytes {
		return readback.bytes;
	}
	let mut packed = Vec::with_capacity(row_bytes * resolution as usize);
	for row in 0..resolution as usize {
		let start = row * readback.bytes_per_row;
		packed.extend_from_slice(&readback.bytes[start..start + row_bytes]);
	}
	packed
}

/// Captures, dilates, and 8-bit encodes the entire tiled atlas `request` describes on the GPU in one submission,
/// reading back the three packed `RGBA8UNORM` layers. On failure, returns the most likely cause, worded to follow
/// "The most likely cause is".
fn bake(gpu: &mut BakeGpu, resources: ResourceManager, request: ImpostorRequest) -> Result<ImpostorAtlas, String> {
	let source = MeshSource::Resource(request.mesh.as_str().into());
	gpu.session(resources, [&source], false, async |session| {
		let BakeSession {
			device,
			mut render,
			handles,
			mut client,
			pipelines,
			pipeline_manager,
			resources,
		} = session;
		let mut loaded = load_scene(&mut client, [&source], None).await?;
		let arms = material_arms(&resources, &loaded, &request).await?;
		let layouts_error = |error| format!("that its set layouts couldn't be read ({error})");
		let mut layouts = SetLayouts::read(&resources, LAYERS).await.map_err(layouts_error)?;
		// Only the bake shader takes the visibility buffer.
		layouts.extend(
			SetLayouts::read_shader(
				&resources,
				request.surface_shader.shader.as_str(),
				[set_layouts::VISIBILITY_BUFFER.path()],
			)
			.await
			.map_err(layouts_error)?,
		);
		let mut bake = Bake::new(
			&mut render,
			&layouts,
			device,
			&handles,
			pipelines,
			pipeline_manager,
			&source,
			&mut loaded,
			&arms,
			&request,
		)?;
		let shaders = BakeShaders::request(&request, bake.range_items, &bake.pipelines)?;
		bake.prepare(&mut render, &shaders).await?;
		let resolution = request.settings.resolution;
		let frames = request.settings.frames;
		let copies = bake.draw_atlas(&mut render, &shaders, frames);
		let readback_error = |error| format!("that the atlas surfaces couldn't be read back ({error:?})");
		let albedo = readback_rgba8(render.get_image_data(copies[0]).map_err(readback_error)?, resolution);
		let normal = readback_rgba8(render.get_image_data(copies[1]).map_err(readback_error)?, resolution);
		let surface = readback_rgba8(render.get_image_data(copies[2]).map_err(readback_error)?, resolution);
		Ok(ImpostorAtlas {
			resolution,
			layers: [albedo, normal, surface],
		})
	})
}

/// The `BakeShaders` struct holds the pipelines requested for one impostor bake.
struct BakeShaders {
	/// The pipelines of [`VISIBILITY_PIPELINES`], present only for work ranges with at least one meshlet chunk.
	visibility: [Option<PipelineRef>; 4],
	surface: PipelineRef,
	dilate: PipelineRef,
	pack: PipelineRef,
}

impl BakeShaders {
	/// Requests only the visibility pipelines whose [`WorkRange`] has work items, plus the surface capture, JFA dilation,
	/// and 8-bit pack pipelines.
	fn request(
		request: &ImpostorRequest,
		range_items: [u32; 4],
		pipelines: &PipelineManagerClient,
	) -> Result<Self, String> {
		let coverage = request.coverage_shader.as_ref().map(|shader| shader.shader.as_str());
		let mut visibility = [None; 4];
		for (index, &items) in range_items.iter().enumerate() {
			if items == 0 {
				continue;
			}
			visibility[index] = Some(match index {
				0 | 2 => pipelines.request_pipeline(VISIBILITY_PIPELINES[index]),
				1 | 3 => {
					let shader = coverage.ok_or_else(|| {
						"that the model's bake didn't assemble a coverage shader for its masked materials".to_string()
					})?;
					pipelines.request_pipeline_with_shader(VISIBILITY_PIPELINES[index], shader)
				}
				_ => unreachable!(),
			});
		}
		Ok(Self {
			visibility,
			surface: pipelines.request_pipeline_with_shader(IMPOSTOR_BAKE_PIPELINE, &request.surface_shader.shader),
			dilate: pipelines.request_pipeline(IMPOSTOR_DILATE_PIPELINE),
			pack: pipelines.request_pipeline(IMPOSTOR_PACK_PIPELINE),
		})
	}
}

/// Returns each loaded material's arm in the bake shader, by table slot, and checks the shaders hold every material the
/// mesh draws.
async fn material_arms(
	resources: &ResourceManager,
	loaded: &LoadedScene,
	request: &ImpostorRequest,
) -> Result<Vec<u32>, String> {
	let coverage_keys = request
		.coverage_shader
		.as_ref()
		.map(|shader| shader.keys.as_slice())
		.unwrap_or(&[]);
	let bake_keys = request.surface_shader.keys.as_slice();
	let mut arms = vec![u32::MAX; MAX_MATERIALS];
	for (id, slot, _, description) in &loaded.materials {
		if matches!(description.alpha_mode, AlphaMode::Blend) {
			return Err(format!(
				"that material '{id}' is blended, which an impostor can't show; give the mesh opaque or masked materials"
			));
		}
		if let Some(coverage) = description.coverage_arm
			&& coverage_keys.binary_search(&coverage).is_err()
		{
			return Err(format!(
				"that the coverage shader the model's bake assembled holds no arm for masked material '{id}'"
			));
		}
		let reference: Reference<ResourceVariant> = resources
			.request(id)
			.await
			.map_err(|error| format!("that material '{id}' isn't baked ({error})"))?;
		let variant = reference.resource();
		let key = impostor_bake_arm_key(
			variant.material.resource().program.identity,
			variant.static_values().flatten().copied(),
		);
		if bake_keys.binary_search(&key).is_err() {
			return Err(format!(
				"that the bake shader the model's bake assembled holds no arm for material '{id}'"
			));
		}
		arms[*slot as usize] = key;
	}
	Ok(arms)
}

/// The `WorkRange` enum is one of the visibility pass's dispatches, by how its instances' materials draw.
#[derive(Clone, Copy)]
enum WorkRange {
	Solid,
	Masked,
	DoubleSided,
	DoubleSidedMasked,
}

impl WorkRange {
	fn of(masked: bool, double_sided: bool) -> Self {
		match (masked, double_sided) {
			(false, false) => Self::Solid,
			(true, false) => Self::Masked,
			(false, true) => Self::DoubleSided,
			(true, true) => Self::DoubleSidedMasked,
		}
	}
}

/// The `Bake` struct holds the GPU state of one impostor bake: the scene's sets, the frame targets, and the work items
/// every frame draws.
struct Bake {
	queue: ghi::QueueHandle,
	command_buffer: ghi::CommandBufferHandle,
	synchronizer: ghi::SynchronizerHandle,
	frame: u64,
	pipelines: PipelineManagerClient,
	pipeline_manager: PipelineManager,
	/// The images the loading timeline uploaded, which the first frame interns and binds.
	pending_images: Vec<(u32, ghi::implementation::DetachedImage)>,
	scene_layout: SetLayout,
	scene_set: ghi::DescriptorSetHandle,
	occlusion_set: ghi::DescriptorSetHandle,
	visibility_buffer_set: ghi::DescriptorSetHandle,
	/// How many workgroups each [`WorkRange`] dispatches.
	range_items: [u32; 4],
	targets: FrameTargets,
}

/// The `FrameTargets` struct is the full-atlas images the bake draws, dilates, and packs into before reading back.
struct FrameTargets {
	extent: Extent,
	visibility: ghi::ImageHandle,
	depth: ghi::ImageHandle,
	surfaces: [ghi::ImageHandle; 3],
	/// Ping-pong `U32` seed images for tile-clamped JFA dilation.
	seeds: [ghi::ImageHandle; 2],
	/// Final 8-bit sRGB/unorm atlas layers read back to CPU.
	packed: [ghi::ImageHandle; 3],
}

impl Bake {
	/// Creates the scene's buffers and sets from what loaded: one instance per primitive of the mesh at full detail, a
	/// view per frame, and the work items that draw them.
	#[allow(clippy::too_many_arguments)]
	fn new(
		render: &mut ghi::implementation::Context,
		layouts: &SetLayouts,
		device: &GraphicsDevice,
		handles: &GeometryHandles,
		pipelines: PipelineManagerClient,
		pipeline_manager: PipelineManager,
		source: &MeshSource,
		loaded: &mut LoadedScene,
		arms: &[u32],
		request: &ImpostorRequest,
	) -> Result<Self, String> {
		let queue = device.graphics_queue();
		let Some((mesh, _)) = loaded.meshes.get(&source.key()) else {
			return Err(format!("that mesh '{}' didn't load", request.mesh));
		};

		// Materials: their records, sides, and parameter blocks.
		let mut materials = vec![MaterialData::default(); MAX_MATERIALS];
		let mut masked = vec![false; MAX_MATERIALS];
		let mut double_sided = vec![false; MAX_MATERIALS];
		let mut parameters = MaterialParameters::new();
		for (id, slot, record, description) in &loaded.materials {
			let index = *slot as usize;
			materials[index] = *record;
			masked[index] = description.coverage_arm.is_some();
			double_sided[index] = description.double_sided;
			parameters.adopt_material(*slot, id.as_str().into(), description.parameters.clone());
		}

		// Instances and work items: one record per primitive under the identity transform, and per range, the items
		// that each name 32 of an instance's meshlets.
		let model = math::Matrix::identity().into();
		// The bake sets no parameters; any handle but the reserved zero names the instances' blocks.
		let handle = Handle::from_id(1);
		let mut instances = Vec::with_capacity(mesh.primitives.len());
		let mut ranges: [Vec<u32>; 4] = Default::default();
		for (instance, primitive) in mesh.primitives.iter().enumerate() {
			let material = primitive.material_index as usize;
			let level = primitive
				.lods
				.drawn(0)
				.ok_or_else(|| format!("that mesh '{}' has no full detail level", request.mesh))?;
			let chunks = level.meshlet_count.div_ceil(CHUNK_MESHLETS);
			if chunks > MAX_INSTANCE_CHUNKS {
				return Err(format!(
					"that a primitive of mesh '{}' has {} meshlets, more than the {} one instance draws; split the primitive",
					request.mesh,
					level.meshlet_count,
					MAX_INSTANCE_CHUNKS * CHUNK_MESHLETS
				));
			}
			let mut record = ShaderMeshInstance::new(model, primitive.material_index);
			let flags = if double_sided[material] {
				MESH_INSTANCE_FLAG_DOUBLE_SIDED
			} else {
				0
			};
			record.set_level(level.level, flags);
			record.set_parameter_block(parameters.block(handle, primitive.material_index));
			instances.push(record);
			let range = WorkRange::of(masked[material], double_sided[material]);
			ranges[range as usize].extend((0..chunks).map(|chunk| ((instance as u32) << CHUNK_BITS) | chunk));
		}
		if instances.is_empty() {
			return Err(format!("that mesh '{}' has no primitives", request.mesh));
		}
		// The header names each range's first item and its count; the items follow, range after range.
		let mut work = vec![0u32; WORK_HEADER];
		let mut range_items = [0; 4];
		for (index, items) in ranges.iter().enumerate() {
			work[index * 2] = work.len() as u32;
			work[index * 2 + 1] = items.len() as u32;
			range_items[index] = items.len() as u32;
			work.extend_from_slice(items);
		}

		let views = frame_views(request);
		let (first, values) = parameters.take_changes(0).unwrap_or((0, &[]));
		let mut parameter_values = vec![[0.0f32; 4]; (first + values.len()).max(1)];
		parameter_values[first..first + values.len()].copy_from_slice(values);
		let frame = ShaderFrame {
			time: 0.0,
			texture_footprint: 1.0,
			noise_slice: FIXED_CUTOFF,
			counts_meshlets: 0,
			shadow_level_error: 0.0,
			occlusion_mask: 0,
		};

		let views_buffer = upload(render, "Impostor Bake Views", &views);
		let instances_buffer = upload(render, "Impostor Bake Mesh Instances", &instances);
		let materials_buffer = upload(render, "Impostor Bake Materials", &materials);
		let evaluations_buffer = upload(render, "Impostor Bake Material Evaluations", arms);
		let parameters_buffer = upload(render, "Impostor Bake Material Parameters", &parameter_values);
		let work_buffer = upload(render, "Impostor Bake Work", &work);
		let frame_buffer = upload(render, "Impostor Bake Frame", &[frame]);
		// The occlusion record is keyed by work item, and the fixed cutoff reads no noise, but the sets declare both.
		let occlusion_visibility = upload(render, "Impostor Bake Occlusion Visibility", &vec![0u32; work.len()]);
		let unused = upload(render, "Impostor Bake Unused Records", &[0u32; 1 << 12]);
		let placeholder = render.build_image(
			ghi::resources::image::Builder::new(ghi::Formats::R16F, ghi::Uses::Image)
				.name("Impostor Bake Placeholder")
				.extent(Extent::square(1)),
		);

		let scene_layout = layouts.get(set_layouts::SCENE).clone();
		let scene_set = scene_layout.create_set(render, "Impostor Bake Scene");
		let binder = scene_layout.binder(scene_set);
		render.write(&[
			binder.buffer("views", views_buffer),
			binder.buffer("mesh_instances", instances_buffer),
			binder.buffer("vertex_positions", handles.vertex_positions),
			binder.buffer("vertex_normals", handles.vertex_normals),
			binder.buffer("vertex_uvs", handles.vertex_uvs),
			binder.buffer("vertex_indices", handles.vertex_indices),
			binder.buffer("meshlet_vertices", handles.meshlet_vertices),
			binder.buffer("meshlet_triangles", handles.meshlet_triangles),
			binder.buffer("meshlets", handles.meshlets),
			binder.buffer("primitive_lods", handles.primitive_lods),
			binder.buffer("materials", materials_buffer),
			binder.buffer("mesh_dispatch_work", work_buffer),
			binder.buffer("material_evaluations", evaluations_buffer),
			binder.buffer("material_parameters", parameters_buffer),
			binder.buffer("vertex_lightmap_uvs", handles.vertex_lightmap_uvs),
			binder.buffer("frame", frame_buffer),
			binder.texture("blue_noise", placeholder),
		]);
		let occlusion_set = layouts.create_set(render, set_layouts::OCCLUSION, "Impostor Bake Occlusion", |set| {
			[
				set.texture("occlusion_pyramid", placeholder),
				set.buffer("occlusion_visibility", occlusion_visibility),
				set.buffer("page_hierarchy", unused),
				set.buffer("kept_meshlets", unused),
				set.buffer("occlusion_visibility_next", occlusion_visibility),
			]
		});

		let targets = FrameTargets::new(render, request.settings.resolution);
		let visibility_buffer_set = layouts.create_set(
			render,
			set_layouts::VISIBILITY_BUFFER,
			"Impostor Bake Visibility Buffer",
			|set| {
				[
					set.buffer("material_count", unused),
					set.buffer("material_offset", unused),
					set.buffer("pixel_mapping", unused),
					set.image("visibility", targets.visibility),
					set.buffer("material_claims", unused),
				]
			},
		);

		let command_buffer = render.queue(queue).create_command_buffer(Some("Impostor Bake"));
		let synchronizer = render.create_synchronizer(Some("Impostor Bake"), true);
		Ok(Self {
			queue,
			command_buffer,
			synchronizer,
			frame: 0,
			pipelines,
			pipeline_manager,
			pending_images: std::mem::take(&mut loaded.textures),
			scene_layout,
			scene_set,
			occlusion_set,
			visibility_buffer_set,
			range_items,
			targets,
		})
	}

	/// Runs frames until every pipeline the bake draws with compiled, which the pipeline servers do while this yields to
	/// them.
	async fn prepare(&mut self, render: &mut ghi::implementation::Context, shaders: &BakeShaders) -> Result<(), String> {
		let started = std::time::Instant::now();
		let wanted = || {
			shaders
				.visibility
				.iter()
				.flatten()
				.copied()
				.chain([shaders.surface, shaders.dilate, shaders.pack])
		};
		loop {
			self.run_frame(render, None);
			if wanted().any(|pipeline| matches!(self.pipelines.get(pipeline), PipelineState::Failed)) {
				return Err("that a pipeline the impostor bake draws with failed to compile".to_string());
			}
			if wanted().all(|pipeline| self.pipelines.pipeline(pipeline).is_some()) {
				return Ok(());
			}
			if started.elapsed() > PIPELINE_TIMEOUT {
				return Err("that the impostor bake's pipelines didn't compile in time".to_string());
			}
			compio::time::sleep(POLL_INTERVAL).await;
		}
	}

	/// Draws, GPU-dilates, and 8-bit packs every frame of the `frames × frames` atlas in one GPU submission, returning
	/// the three full-atlas `RGBA8UNORM` readback copy handles.
	fn draw_atlas(
		&mut self,
		render: &mut ghi::implementation::Context,
		shaders: &BakeShaders,
		frames: u32,
	) -> [ghi::TextureCopyHandle; 3] {
		let ranges = std::array::from_fn(|index| {
			let items = self.range_items[index];
			let pipeline = shaders.visibility[index].map(|pipeline| {
				self.pipelines
					.pipeline(pipeline)
					.expect("the bake prepared its pipelines")
			});
			(index as u32, items, pipeline)
		});
		let surface = self
			.pipelines
			.pipeline(shaders.surface)
			.expect("the bake prepared its pipelines");
		let dilate = self
			.pipelines
			.pipeline(shaders.dilate)
			.expect("the bake prepared its pipelines");
		let pack = self
			.pipelines
			.pipeline(shaders.pack)
			.expect("the bake prepared its pipelines");

		let sampler = render.build_sampler(ghi::resources::sampler::Builder::new());
		let dilate_sets_layout = self
			.pipelines
			.sets(shaders.dilate)
			.expect("the prepared dilate pipeline has its set layouts");
		let dilate_layout = &dilate_sets_layout[0];
		let dilate_sets = [
			{
				let set = dilate_layout.create_set(render, "Impostor Bake Dilate 0");
				let binder = dilate_layout.binder(set);
				render.write(&[
					binder.sampled("normal_source", self.targets.surfaces[1], sampler),
					binder.image("seed_in", self.targets.seeds[1]),
					binder.image("seed_out", self.targets.seeds[0]),
				]);
				set
			},
			{
				let set = dilate_layout.create_set(render, "Impostor Bake Dilate 1");
				let binder = dilate_layout.binder(set);
				render.write(&[
					binder.sampled("normal_source", self.targets.surfaces[1], sampler),
					binder.image("seed_in", self.targets.seeds[0]),
					binder.image("seed_out", self.targets.seeds[1]),
				]);
				set
			},
		];

		// Step 0 writes `seeds[0]`; each halving flood pass (`side/2 ..= 1`) flips the active seed image.
		let tile_side = self.targets.extent.width() / frames;
		let mut final_seed = 0usize;
		let mut step = tile_side / 2;
		while step >= 1 {
			final_seed ^= 1;
			step /= 2;
		}
		let pack_sets_layout = self
			.pipelines
			.sets(shaders.pack)
			.expect("the prepared pack pipeline has its set layouts");
		let pack_layout = &pack_sets_layout[0];
		let pack_set = pack_layout.create_set(render, "Impostor Bake Pack");
		let binder = pack_layout.binder(pack_set);
		render.write(&[
			binder.sampled("albedo_in", self.targets.surfaces[0], sampler),
			binder.sampled("normal_in", self.targets.surfaces[1], sampler),
			binder.sampled("surface_in", self.targets.surfaces[2], sampler),
			binder.image("seeds", self.targets.seeds[final_seed]),
			binder.image("albedo_out", self.targets.packed[0]),
			binder.image("normal_out", self.targets.packed[1]),
			binder.image("surface_out", self.targets.packed[2]),
		]);

		self.run_frame(
			render,
			Some(AtlasDraw {
				frames,
				ranges,
				surface,
				dilate,
				pack,
				dilate_sets,
				pack_set,
			}),
		)
		.expect("an atlas draw returns its three packed surface copies")
	}

	/// Records one GPU submission: binds the images that arrived, publishes compiled pipelines, then records `draw`, if
	/// any. Waits for the GPU to finish, and returns the three full-atlas surface copies when drawing.
	fn run_frame(
		&mut self,
		render: &mut ghi::implementation::Context,
		draw: Option<AtlasDraw>,
	) -> Option<[ghi::TextureCopyHandle; 3]> {
		let frame_index = self.frame;
		self.frame += 1;
		let Self {
			queue,
			command_buffer,
			synchronizer,
			pipeline_manager,
			pending_images,
			scene_layout,
			scene_set,
			occlusion_set,
			visibility_buffer_set,
			targets,
			..
		} = self;
		let mut copies = None;
		render.queue(*queue).execute(
			Some(FrameRequest::new(frame_index, *synchronizer)),
			&[],
			*synchronizer,
			|execution| {
				let frame = execution.frame().expect("the bake requests a frame");
				for (slot, image) in pending_images.drain(..) {
					let image = frame.intern_image(image);
					frame.write(&[scene_layout.binder(*scene_set).texture_element("textures", image, slot)]);
				}
				pipeline_manager.publish(frame);
				let Some(draw) = draw else {
					return [];
				};
				execution.record(*command_buffer, |recording| {
					copies = Some(record_atlas_draw(
						recording,
						targets,
						[*scene_set, *occlusion_set, *visibility_buffer_set],
						&draw,
					));
				});
				[]
			},
		);
		render.wait();
		copies
	}
}

/// The `AtlasDraw` struct describes one full-atlas GPU capture, JFA dilation, and 8-bit pack submission.
struct AtlasDraw {
	frames: u32,
	ranges: [(u32, u32, Option<ghi::PipelineHandle>); 4],
	surface: ghi::PipelineHandle,
	dilate: ghi::PipelineHandle,
	pack: ghi::PipelineHandle,
	dilate_sets: [ghi::DescriptorSetHandle; 2],
	pack_set: ghi::DescriptorSetHandle,
}

/// Records all `frames × frames` views into the full-atlas `targets` in one visibility pass and one surface capture
/// pass, runs tile-clamped GPU JFA dilation and 8-bit sRGB/unorm packing, and copies the three packed targets out.
/// `sets` are the scene, occlusion, and visibility buffer sets.
fn record_atlas_draw(
	recording: &mut impl ghi::submission::command_buffer::CommandBufferRecording,
	targets: &FrameTargets,
	[scene, occlusion, visibility_buffer]: [ghi::DescriptorSetHandle; 3],
	draw: &AtlasDraw,
) -> [ghi::TextureCopyHandle; 3] {
	let extent = targets.extent;
	let total_views = draw.frames * draw.frames;
	let tile_side = extent.width() / draw.frames;
	let attachments = [
		ghi::AttachmentInformation::color(
			targets.visibility,
			ghi::Layouts::RenderTarget,
			VISIBILITY_CLEAR,
			ghi::StoreOp::Store,
		),
		ghi::AttachmentInformation::depth(
			targets.depth,
			ghi::Layouts::RenderTarget,
			ghi::LoadOp::Clear(ghi::ClearValue::Depth(0.0)),
			ghi::StoreOp::Store,
		),
	];
	let mut pass = recording.render_pass(extent, &attachments);
	let [scene_pass, occlusion_pass] = pass.use_sets([scene, occlusion]);
	let pass = pass.begin();
	// Each view's orthographic projection maps the mesh's enclosing sphere into its disjoint tile of the atlas, so
	// every view rasterizes inside one render pass without pass switches, clears, or inter-view barriers.
	for &(range, items, pipeline) in &draw.ranges {
		let Some(pipeline) = pipeline else {
			continue;
		};
		if items == 0 {
			continue;
		}
		let bound = pass.bind_raster_pipeline(pipeline);
		bound.bind_descriptor_sets(&[scene_pass, occlusion_pass]);
		let mut push = [0u32; MESHLET_DRAW_PUSH_CONSTANT_MEMBERS.len()];
		push[0] = range;
		push[3] = 1;
		push[8] = (extent.width() as f32).to_bits();
		push[9] = (extent.height() as f32).to_bits();
		for view in 0..total_views {
			push[1] = view;
			bound.write_push_constant(0, push);
			bound.dispatch_meshes(items, 1, 1);
		}
	}
	pass.end_render_pass();

	// Background texels must read back zero in every channel: the normal target's alpha holds the depth, and zero marks
	// a texel no surface covers.
	let clear = ghi::LoadOp::Clear(ghi::ClearValue::Color(utils::RGBA::transparent()));
	let attachments = [
		ghi::AttachmentInformation::color(targets.surfaces[0], ghi::Layouts::RenderTarget, clear, ghi::StoreOp::Store),
		ghi::AttachmentInformation::color(targets.surfaces[1], ghi::Layouts::RenderTarget, clear, ghi::StoreOp::Store),
		ghi::AttachmentInformation::color(targets.surfaces[2], ghi::Layouts::RenderTarget, clear, ghi::StoreOp::Store),
		ghi::AttachmentInformation::depth(
			targets.depth,
			ghi::Layouts::RenderTarget,
			ghi::LoadOp::Load,
			ghi::StoreOp::Discard,
		)
		.format(ghi::Formats::Depth32)
		.read_only(),
	];
	// One full-atlas screen draw evaluates every covered tile texel; `camera_view` passes `frames` so the bake shader
	// resolves each pixel's tile view index from `input.pixel`.
	let mut pass = recording.render_pass(extent, &attachments);
	let [scene_pass, visibility_buffer] = pass.use_sets([scene, visibility_buffer]);
	let pass = pass.begin();
	let bound = pass.bind_screen_pipeline(draw.surface);
	bound.bind_descriptor_sets(&[scene_pass, visibility_buffer]);
	bound.write_push_constant(
		0,
		MaterialEvaluationPushConstant::new(0, [0; 3], draw.frames, 0, 0, false),
	);
	bound.draw_screen();
	pass.end_render_pass();

	// Tile-clamped Jump Flood Algorithm dilation + ring-1 silhouette blend and 8-bit sRGB/unorm packing on the GPU.
	let dispatch = || ghi::DispatchExtent::new(extent, Extent::square(IMPOSTOR_POST_WORKGROUP));
	{
		let bound = recording.bind_compute_pipeline(draw.dilate);
		bound.bind_descriptor_sets(&[draw.dilate_sets[0]]);
		bound.write_push_constant(0, [tile_side, 0u32]);
		bound.dispatch(dispatch());

		let mut dst = 1usize;
		let mut step = tile_side / 2;
		while step >= 1 {
			bound.bind_descriptor_sets(&[draw.dilate_sets[dst]]);
			bound.write_push_constant(0, [tile_side, step]);
			bound.dispatch(dispatch());
			dst ^= 1;
			step /= 2;
		}
	}
	{
		let bound = recording.bind_compute_pipeline(draw.pack);
		bound.bind_descriptor_sets(&[draw.pack_set]);
		bound.write_push_constant(0, [tile_side]);
		bound.dispatch(dispatch());
	}

	targets.packed.map(|image| {
		recording
			.transfer_texture(ghi::ImageOrSwapchain::Image(image.into()))
			.expect("the bake's packed atlas targets are transfer sources")
	})
}

impl FrameTargets {
	/// Creates the full-atlas targets of a `resolution × resolution` impostor bake.
	fn new(render: &mut ghi::implementation::Context, resolution: u32) -> Self {
		let extent = Extent::square(resolution);
		let mut image = |format, uses, name| {
			render.build_image(ghi::resources::image::Builder::new(format, uses).name(name).extent(extent))
		};
		let surfaces = ["Impostor Bake Albedo", "Impostor Bake Normal", "Impostor Bake Surface"].map(|name| {
			image(
				ghi::Formats::RGBA16F,
				ghi::Uses::RenderTarget | ghi::Uses::Image,
				name,
			)
		});
		let seeds = ["Impostor Bake Seeds 0", "Impostor Bake Seeds 1"]
			.map(|name| image(ghi::Formats::U32, ghi::Uses::Storage | ghi::Uses::Image, name));
		let packed = [
			"Impostor Bake Packed Albedo",
			"Impostor Bake Packed Normal",
			"Impostor Bake Packed Surface",
		]
		.map(|name| {
			image(
				ghi::Formats::RGBA8UNORM,
				ghi::Uses::Storage | ghi::Uses::TransferSource,
				name,
			)
		});
		Self {
			extent,
			visibility: image(
				ghi::Formats::U32,
				ghi::Uses::RenderTarget | ghi::Uses::Image,
				"Impostor Bake Visibility",
			),
			depth: image(
				ghi::Formats::Depth32,
				ghi::Uses::DepthStencil | ghi::Uses::Image,
				"Impostor Bake Depth",
			),
			surfaces,
			seeds,
			packed,
		}
	}
}

/// Returns one orthographic view per frame, row after row, as the [impostors reference](/docs/reference/rendering/impostors#frames)
/// places them: looking toward the bake sphere's center from the frame's direction, with near and far planes a radius
/// in front of and behind the center, and orthographic bounds shifted so the sphere projects straight into tile
/// `[column, row]` of the full atlas.
fn frame_views(request: &ImpostorRequest) -> Vec<ShaderViewData> {
	let [x, y, z, radius] = request.sphere;
	let frames = request.settings.frames;
	let mut views = Vec::with_capacity((frames * frames) as usize);
	for row in 0..frames {
		// Row 0 sits at the top of the atlas (`ndc.y = +1`), so tile `row` lies `row` tiles below `top` and
		// `frames - 1 - row` tiles above `bottom`, each tile spanning `2 * radius` in view space.
		let top = ((2 * row + 1) as f32) * radius;
		let bottom = -((2 * (frames - row) - 1) as f32) * radius;
		for column in 0..frames {
			let left = -((2 * column + 1) as f32) * radius;
			let right = ((2 * (frames - column) - 1) as f32) * radius;
			let direction = frame_direction(request.settings.projection, frames, [column, row]);
			let distance = VIEW_DISTANCE * radius;
			let position = Point::new(
				x + direction[0] * distance,
				y + direction[1] * distance,
				z + direction[2] * distance,
			);
			let forward = Vector::new(-direction[0], -direction[1], -direction[2])
				.normalized()
				.expect("frame directions are unit vectors");
			let (near, far) = (distance - radius, distance + radius);
			let view = View::new_orthographic(left, right, bottom, top, near, far, position, forward);
			views.push(view.into());
		}
	}
	views
}

#[cfg(test)]
mod tests {
	use resource_management::Link;
	use resource_management::processing::processors::impostor::{ImpostorProjection, ImpostorSettings};
	use resource_management::resources::shading::material::AssembledShader;

	use super::*;

	/// Runs `impostor-dilate.besl` and `impostor-pack.besl` in the BESL VM on a 2 × 2 grid of 4 × 4 tiles:
	/// verifies covered texels encode sRGB albedo + alpha 1 and `1 - depth`, ring-1 uncovered texels average
	/// covered neighbors with alpha 0, far corners resolve via JFA with alpha 0, and empty tiles stay zero.
	#[test]
	fn gpu_dilation_and_pack_fill_tile_without_raising_coverage() {
		use besl::vm::{Texture, Value};

		use crate::rendering::shaders::shader_vm_test::{asset_source, compile, run_at, with_engine_modules};

		let builtins = besl::Builtins::new();
		let dilate = compile(
			&besl::lex(&builtins, with_engine_modules(&asset_source("visibility/impostor-dilate.besl")))
				.expect("impostor-dilate should link"),
		);
		let pack = compile(
			&besl::lex(&builtins, with_engine_modules(&asset_source("visibility/impostor-pack.besl")))
				.expect("impostor-pack should link"),
		);

		let res = 8u32;
		let side = 4u32;
		let mut albedo_in = Texture::new(res, res).expect("albedo_in");
		let mut normal_in = Texture::new(res, res).expect("normal_in");
		let mut surface_in = Texture::new(res, res).expect("surface_in");
		// Cover two pixels in tile (0, 0): (0, 0) and (1, 0) with distinct colors, leave tile (1, 0) empty.
		albedo_in.write([0, 0], [0.5, 0.25, 1.0, 1.0]).expect("write");
		normal_in.write([0, 0], [0.0, 1.0, 0.0, 0.75]).expect("write");
		surface_in.write([0, 0], [0.25, 0.0, 1.0, 0.0]).expect("write");
		albedo_in.write([1, 0], [0.5, 0.25, 1.0, 1.0]).expect("write");
		normal_in.write([1, 0], [0.0, 1.0, 0.0, 0.75]).expect("write");
		surface_in.write([1, 0], [0.25, 0.0, 1.0, 0.0]).expect("write");

		let mut seeds = [
			Texture::new(res, res).expect("seeds 0"),
			Texture::new(res, res).expect("seeds 1"),
		];
		let mut dilate_push = dilate.push_constant_buffer();
		dilate_push.write("tile_side", Value::U32(side)).expect("tile_side");

		// Seed pass (step = 0 -> seeds[0]), then JFA steps 2 and 1.
		let mut active = 0usize;
		for step in [0u32, 2, 1] {
			dilate_push.write("step", Value::U32(step)).expect("step");
			let dst = if step == 0 { 0 } else { active ^ 1 };
			let [s0, s1] = &mut seeds;
			let (seed_in, seed_out) = if dst == 0 { (s1, s0) } else { (s0, s1) };
			for y in 0..res {
				for x in 0..res {
					let mut bindings = dilate.bindings();
					bindings.bind_push_constant(&mut dilate_push);
					bindings.bind_texture("normal_source", &mut normal_in);
					bindings.bind_image("seed_in", seed_in);
					bindings.bind_image("seed_out", seed_out);
					run_at(&dilate, &mut bindings, [x, y]);
				}
			}
			active = dst;
		}

		let mut albedo_out = Texture::new(res, res).expect("albedo_out");
		let mut normal_out = Texture::new(res, res).expect("normal_out");
		let mut surface_out = Texture::new(res, res).expect("surface_out");
		let mut pack_push = pack.push_constant_buffer();
		pack_push.write("tile_side", Value::U32(side)).expect("tile_side");
		for y in 0..res {
			for x in 0..res {
				let mut bindings = pack.bindings();
				bindings.bind_push_constant(&mut pack_push);
				bindings.bind_texture("albedo_in", &mut albedo_in);
				bindings.bind_texture("normal_in", &mut normal_in);
				bindings.bind_texture("surface_in", &mut surface_in);
				bindings.bind_image("seeds", &mut seeds[active]);
				bindings.bind_image("albedo_out", &mut albedo_out);
				bindings.bind_image("normal_out", &mut normal_out);
				bindings.bind_image("surface_out", &mut surface_out);
				run_at(&pack, &mut bindings, [x, y]);
			}
		}

		let expected_srgb_r = utils::color::linear_to_srgb(0.5);
		let covered_a = albedo_out.fetch([0, 0]).expect("covered albedo");
		assert!((covered_a[0] - expected_srgb_r).abs() < 1e-3);
		assert_eq!(covered_a[3], 1.0);
		let covered_n = normal_out.fetch([0, 0]).expect("covered normal");
		assert_eq!(covered_n, [0.5, 1.0, 0.5, 0.25]);

		// Ring-1 neighbor (0, 1) and far corner (3, 3) get dilated color/normal, but alpha stays 0.
		for coord in [[0, 1], [3, 3]] {
			let a = albedo_out.fetch(coord).expect("dilated albedo");
			assert!((a[0] - expected_srgb_r).abs() < 1e-3, "coord={coord:?} a={a:?}");
			assert_eq!(a[3], 0.0, "dilation must not raise coverage at {coord:?}");
			assert_eq!(normal_out.fetch(coord).expect("dilated normal"), covered_n);
			assert_eq!(surface_out.fetch(coord).expect("dilated surface"), [0.25, 0.0, 1.0, 0.0]);
		}
		// Empty neighboring tile (1, 0) stays completely empty.
		assert_eq!(albedo_out.fetch([4, 0]).expect("empty tile"), [0.0; 4]);
		assert_eq!(normal_out.fetch([4, 0]).expect("empty tile"), [0.0; 4]);
	}

	/// A bake of a fresh store holds only what the bake's own pipelines brought in, so the sets must come from one of
	/// their shaders.
	#[test]
	fn every_visibility_pipeline_bakes_the_shader_the_layouts_come_from() {
		for pipeline in VISIBILITY_PIPELINES {
			let source = crate::rendering::shaders::set_layout::engine_module(pipeline).expect("the pipeline's file");
			for layer in LAYERS {
				assert!(source.contains(layer.shader()), "{pipeline} doesn't run {}", layer.shader());
			}
		}
	}

	/// The task shader culls by the direction from the camera's position, so that direction must match the frame's
	/// parallel rays everywhere in the bake sphere, or the frame loses meshlets on its silhouette.
	#[test]
	fn a_frame_sees_the_whole_sphere_along_its_own_direction() {
		let sphere = [3.0, -1.0, 2.0, 0.5];
		let request = ImpostorRequest {
			mesh: "tree.glb".to_string(),
			settings: ImpostorSettings {
				projection: ImpostorProjection::Octahedral,
				frames: 4,
				..Default::default()
			},
			sphere,
			surface_shader: AssembledShader {
				shader: Link::new(String::new()),
				keys: Vec::new(),
			},
			coverage_shader: None,
		};
		let center = maths_rs::Vec3f::new(sphere[0], sphere[1], sphere[2]);
		for (index, view) in frame_views(&request).iter().enumerate() {
			let index = index as u32;
			let direction = frame_direction(ImpostorProjection::Octahedral, 4, [index % 4, index / 4]);
			let direction = maths_rs::Vec3f::new(direction[0], direction[1], direction[2]);
			let [.., eye] = <[[f32; 3]; 4]>::from(view.inverse_view);
			let eye = maths_rs::Vec3f::new(eye[0], eye[1], eye[2]);
			// A point on the sphere's rim, as far from the frame's axis as a surface can be.
			let side = if direction.y.abs() > 0.9 {
				maths_rs::Vec3f::new(1.0, 0.0, 0.0)
			} else {
				maths_rs::Vec3f::new(0.0, 1.0, 0.0)
			};
			let rim = center + maths_rs::normalize(maths_rs::cross(direction, side)) * sphere[3];
			let seen = maths_rs::normalize(eye - rim);
			assert!(
				maths_rs::length(seen - direction) < 2e-3,
				"frame {index} sees its rim along {seen:?}"
			);
			assert!((view.far - view.near - 2.0 * sphere[3]).abs() < 1e-3);
		}
	}

	/// Each tiled orthographic view must map the mesh's enclosing sphere exactly onto its `[column, row]` tile in
	/// full-atlas NDC (`x` left-to-right, `y` top-to-bottom) while keeping reverse-Z depth in `[0, 1]`.
	#[test]
	fn tiled_frame_views_project_sphere_into_each_tile() {
		let sphere = [1.5, -0.5, 2.0, 0.75];
		let frames = 4u32;
		let request = ImpostorRequest {
			mesh: "tree.glb".to_string(),
			settings: ImpostorSettings {
				projection: ImpostorProjection::Octahedral,
				frames,
				..Default::default()
			},
			sphere,
			surface_shader: AssembledShader {
				shader: Link::new(String::new()),
				keys: Vec::new(),
			},
			coverage_shader: None,
		};
		let center = maths_rs::Vec3f::new(sphere[0], sphere[1], sphere[2]);
		let radius = sphere[3];
		let project = |vp: &ghi::pod::Mat4f, p: maths_rs::Vec3f| -> [f32; 3] {
			let cols = <[[f32; 4]; 4]>::from(*vp);
			let x = cols[0][0] * p.x + cols[1][0] * p.y + cols[2][0] * p.z + cols[3][0];
			let y = cols[0][1] * p.x + cols[1][1] * p.y + cols[2][1] * p.z + cols[3][1];
			let z = cols[0][2] * p.x + cols[1][2] * p.y + cols[2][2] * p.z + cols[3][2];
			let w = cols[0][3] * p.x + cols[1][3] * p.y + cols[2][3] * p.z + cols[3][3];
			[x / w, y / w, z / w]
		};
		let tile_span = 2.0 / frames as f32;
		for (index, view) in frame_views(&request).iter().enumerate() {
			let col = (index as u32) % frames;
			let row = (index as u32) / frames;
			let tile_x_min = -1.0 + col as f32 * tile_span;
			let tile_x_max = tile_x_min + tile_span;
			let tile_y_max = 1.0 - row as f32 * tile_span;
			let tile_y_min = tile_y_max - tile_span;

			let [cx, cy, cz] = project(&view.view_projection, center);
			assert!((cx - 0.5 * (tile_x_min + tile_x_max)).abs() < 1e-4, "tile ({col},{row}) center x={cx}");
			assert!((cy - 0.5 * (tile_y_min + tile_y_max)).abs() < 1e-4, "tile ({col},{row}) center y={cy}");
			assert!((cz - 0.5).abs() < 1e-4, "tile ({col},{row}) center z={cz}");

			let direction = frame_direction(ImpostorProjection::Octahedral, frames, [col, row]);
			let to_camera = maths_rs::Vec3f::new(direction[0], direction[1], direction[2]);
			let [right, up, ..] = <[[f32; 3]; 4]>::from(view.inverse_view);
			let right = maths_rs::Vec3f::new(right[0], right[1], right[2]);
			let up = maths_rs::Vec3f::new(up[0], up[1], up[2]);
			let [lx, ..] = project(&view.view_projection, center - right * radius);
			let [rx, ..] = project(&view.view_projection, center + right * radius);
			let [_, by, _] = project(&view.view_projection, center - up * radius);
			let [_, ty, _] = project(&view.view_projection, center + up * radius);
			let [.., near_z] = project(&view.view_projection, center + to_camera * radius);
			let [.., far_z] = project(&view.view_projection, center - to_camera * radius);
			assert!((lx - tile_x_min).abs() < 1e-4 && (rx - tile_x_max).abs() < 1e-4);
			assert!((by - tile_y_min).abs() < 1e-4 && (ty - tile_y_max).abs() < 1e-4);
			assert!((near_z - 1.0).abs() < 1e-3 && far_z.abs() < 1e-3, "near={near_z} far={far_z}");
		}
	}
}
