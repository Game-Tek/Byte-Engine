//! The GPU half of an impostor bake: it loads one mesh as the renderer loads it, draws every frame of the atlas with the
//! visibility pipelines, captures each covered texel's surface with the material's own generated code, and reads the
//! frames back for [`AtlasBuilder`].
//!
//! The meshes, materials, and textures load through the lightmap bake's [`BakeLoad`]. The draws run the renderer's own
//! `meshlet-task`, visibility, and coverage shaders, dispatched directly instead of from GPU-built work ranges, and the
//! [`IMPOSTOR_BAKE_SHADER`]. The model's bake assembles the coverage and bake shaders from the mesh's own materials
//! and hands them over in the [`ImpostorRequest`]. Only the views and the readback are the bake's own. The [impostor bake note](/docs/develop/rendering/impostors#bake-steps) describes the steps.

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

use crate::core::EntityHandle;
use crate::core::handle::Handle;
use crate::rendering::baking::{BakeGpu, BakeJob, bake_on};
use crate::rendering::lighting::lightmaps::gpu::{
	BACKGROUND_LANE_COUNT, BakeLoad, LANE_COUNT, LoadedScene, RESULT_CAPACITY, load_scene, mesh_capacity, upload,
};
use crate::rendering::pipelines::pipeline_compilation::PipelineManager;
use crate::rendering::pipelines::visibility::geometry::{
	CHUNK_BITS, GeometryBuffers, GeometryCapacity, GeometryHandles, MAX_WORK_ITEMS_PER_INSTANCE, WORK_RANGES,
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
use crate::rendering::resources::loading::{Loader, RunningLoader};
use crate::rendering::scene::renderable::mesh::MeshSource;
use crate::rendering::shaders::set_layout::{Layer, SetLayout, SetLayouts};
use crate::rendering::{GraphicsDevice, PipelineRef, View};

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
/// Maximum number of impostor bakes one persistent [`ImpostorBakeCache`] serves before recycling its context, bounding
/// per-model compiled surface pipeline state retained in the context.
const MAX_CACHED_BAKES: u32 = 64;
/// Staging arena size for the persistent impostor loader unless a single huge mesh needs more.
const IMPOSTOR_STAGING_BYTES: usize = 64 * 1024 * 1024;
/// Fallback staging arena size when a mesh's finest LOD approaches [`IMPOSTOR_STAGING_BYTES`].
const LARGE_IMPOSTOR_STAGING_BYTES: usize = 256 * 1024 * 1024;
/// Default geometry buffer capacities for [`ImpostorBakeCache`] (~10 MiB VRAM), sized to fit typical baked meshes
/// without reallocation across models.
const DEFAULT_IMPOSTOR_GEOMETRY: GeometryCapacity = GeometryCapacity {
	vertices: 262_144,
	deformed_vertices: 0,
	vertex_indices: 524_288,
	triangles: 524_288,
	meshlets: 16_384,
	levels: 1_024,
	skinning_vertices: 1,
	meshlet_vertices: false,
};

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
/// reusing [`BakeGpu::impostor_cache`] across sequential models and reading back the three packed `RGBA8UNORM` layers.
/// On failure, returns the most likely cause, worded to follow "The most likely cause is".
fn bake(gpu: &mut BakeGpu, resources: ResourceManager, request: ImpostorRequest) -> Result<ImpostorAtlas, String> {
	let source = MeshSource::Resource(request.mesh.as_str().into());
	let mut fresh_runtime = None;
	let needed = if let Some(cache) = gpu.impostor_cache.as_ref() {
		cache.runtime.block_on(mesh_capacity(&resources, [&source]))?
	} else {
		let runtime = compio::runtime::Runtime::new()
			.map_err(|error| format!("that the bake's task runtime couldn't start: {error}"))?;
		let needed = runtime.block_on(mesh_capacity(&resources, [&source]))?;
		fresh_runtime = Some(runtime);
		needed
	};

	let needs_rebuild = match gpu.impostor_cache.as_ref() {
		Some(cache) => cache.bakes_served >= MAX_CACHED_BAKES || !cache.fits_geometry(&needed),
		None => true,
	};
	if needs_rebuild {
		if let Some(old) = gpu.impostor_cache.take() {
			gpu.io_queue = old.shutdown();
		}
		let runtime = match fresh_runtime {
			Some(runtime) => runtime,
			None => compio::runtime::Runtime::new()
				.map_err(|error| format!("that the bake's task runtime couldn't start: {error}"))?,
		};
		let cache = ImpostorBakeCache::new(
			&gpu.device,
			runtime,
			gpu.io_queue.take(),
			&resources,
			&request,
			needed,
		)?;
		gpu.impostor_cache = Some(cache);
	}

	let cache = gpu
		.impostor_cache
		.as_mut()
		.expect("impostor cache was initialized above");
	let result = cache.bake(resources, &source, &request);
	cache.bakes_served += 1;
	result
}

/// The `GrowableBuffer` struct tracks a persistently-bound `PerFrame` storage buffer that grows via
/// [`ghi::submission::frame::Frame::resize_buffer`] only when a larger model arrives.
struct GrowableBuffer<T: bytemuck::Pod> {
	handle: ghi::BufferHandle<[T]>,
	capacity: usize,
}

impl<T: bytemuck::Pod> GrowableBuffer<T> {
	/// Allocates a per-frame host-writable storage buffer holding at least `capacity` elements.
	fn new(render: &mut ghi::implementation::Context, name: &str, capacity: usize) -> Self {
		let capacity = capacity.max(1);
		let handle = render.build_buffer::<[T]>(
			ghi::resources::buffer::Builder::new(ghi::Uses::Storage)
				.name(name)
				.length(capacity)
				.host_access(ghi::HostAccess::Write)
				.copies(ghi::Copies::PerFrame),
		);
		Self { handle, capacity }
	}

	/// Grows the underlying buffer if `needed` exceeds current capacity, returning whether it was resized.
	fn ensure_capacity(&mut self, frame: &mut ghi::implementation::Frame, needed: usize) -> bool {
		if needed <= self.capacity {
			return false;
		}
		let new_cap = needed.next_power_of_two().max(self.capacity * 2);
		frame.resize_buffer(self.handle, new_cap);
		self.capacity = new_cap;
		true
	}

	/// Ensures capacity for `values.len()`, rebinding `binding` on `set` if resized, and copies `values` into the buffer.
	fn write_slice(
		&mut self,
		frame: &mut ghi::implementation::Frame,
		layout: &SetLayout,
		set: ghi::DescriptorSetHandle,
		binding: &str,
		values: &[T],
	) {
		if self.ensure_capacity(frame, values.len()) {
			frame.write(&[layout.binder(set).buffer(binding, self.handle)]);
		}
		frame.map(self.handle)[..values.len()].copy_from_slice(values);
	}
}

/// The `CachedStaticPipelines` struct retains compiled handles of the engine-owned pipelines that stay identical
/// across every impostor bake.
#[derive(Default)]
struct CachedStaticPipelines {
	solid: Option<ghi::PipelineHandle>,
	double_sided: Option<ghi::PipelineHandle>,
	dilate: Option<(ghi::PipelineHandle, SetLayout)>,
	pack: Option<(ghi::PipelineHandle, SetLayout)>,
}

/// The `CachedPostSets` struct holds the persistent JFA dilation and pack descriptor sets bound to [`FrameTargets`].
struct CachedPostSets {
	dilate_sets: [ghi::DescriptorSetHandle; 2],
	pack_set: ghi::DescriptorSetHandle,
	pack_seed: usize,
}

/// The `ImpostorBakeCache` struct owns the persistent GPU context, loader, geometry buffers, full-atlas targets,
/// descriptor sets, and static pipelines reused across sequential impostor bakes on the GPU bake worker thread.
///
/// It never retains a [`ResourceManager`] across bakes so each caller's `with_resource_thread` server exits cleanly.
pub(crate) struct ImpostorBakeCache {
	runtime: compio::runtime::Runtime,
	render: ghi::implementation::Context,
	queue: ghi::QueueHandle,
	command_buffer: ghi::CommandBufferHandle,
	synchronizer: ghi::SynchronizerHandle,
	frame: u64,
	handles: GeometryHandles,
	loader_geometry: GeometryBuffers,
	loader: RunningLoader,
	scene_layout: SetLayout,
	occlusion_layout: SetLayout,
	visibility_buffer_layout: SetLayout,
	scene_set: ghi::DescriptorSetHandle,
	occlusion_set: ghi::DescriptorSetHandle,
	visibility_buffer_set: ghi::DescriptorSetHandle,
	sampler: ghi::SamplerHandle,
	placeholder: ghi::ImageHandle,
	views_buffer: GrowableBuffer<ShaderViewData>,
	instances_buffer: GrowableBuffer<ShaderMeshInstance>,
	materials_buffer: GrowableBuffer<MaterialData>,
	evaluations_buffer: GrowableBuffer<u32>,
	parameters_buffer: GrowableBuffer<[f32; 4]>,
	work_buffer: GrowableBuffer<u32>,
	occlusion_visibility: GrowableBuffer<u32>,
	targets: FrameTargets,
	static_pipelines: CachedStaticPipelines,
	post_sets: Option<CachedPostSets>,
	/// Interned textures from the previous bake, overwritten and deleted on the next bake's frame.
	bound_textures: Vec<(u32, ghi::ImageHandle)>,
	bakes_served: u32,
}

impl ImpostorBakeCache {
	/// Creates a persistent impostor bake cache on `device`, borrowing `io_queue` into its running loader until
	/// [`Self::shutdown`] returns it.
	fn new(
		device: &GraphicsDevice,
		runtime: compio::runtime::Runtime,
		io_queue: Option<ghi::implementation::ResourceIoQueue>,
		resources: &ResourceManager,
		request: &ImpostorRequest,
		needed: GeometryCapacity,
	) -> Result<Self, String> {
		let layouts_error = |error| format!("that its set layouts couldn't be read ({error})");
		let layouts = runtime.block_on(async {
			let mut layouts = SetLayouts::read(resources, LAYERS).await.map_err(layouts_error)?;
			// Only the bake shader takes the visibility buffer.
			layouts.extend(
				SetLayouts::read_shader(
					resources,
					request.surface_shader.shader.as_str(),
					[set_layouts::VISIBILITY_BUFFER.path()],
				)
				.await
				.map_err(layouts_error)?,
			);
			Ok::<_, String>(layouts)
		})?;

		let capacity = GeometryCapacity {
			vertices: needed.vertices.max(DEFAULT_IMPOSTOR_GEOMETRY.vertices),
			deformed_vertices: 0,
			vertex_indices: needed.vertex_indices.max(DEFAULT_IMPOSTOR_GEOMETRY.vertex_indices),
			triangles: needed.triangles.max(DEFAULT_IMPOSTOR_GEOMETRY.triangles),
			meshlets: needed.meshlets.max(DEFAULT_IMPOSTOR_GEOMETRY.meshlets),
			levels: needed.levels.max(DEFAULT_IMPOSTOR_GEOMETRY.levels),
			skinning_vertices: needed.skinning_vertices.max(DEFAULT_IMPOSTOR_GEOMETRY.skinning_vertices),
			meshlet_vertices: false,
		};
		let estimated_mesh_bytes = capacity.vertices as usize * 24 + capacity.triangles as usize * 5;
		let staging_bytes = if estimated_mesh_bytes > IMPOSTOR_STAGING_BYTES / 2 {
			LARGE_IMPOSTOR_STAGING_BYTES
		} else {
			IMPOSTOR_STAGING_BYTES
		};

		let mut render = device.create_context();
		// Impostor bakes execute one frame at a time and wait, so 1 frame in flight avoids triple-buffered storage.
		render.set_frames_in_flight(1);
		let queue = device.graphics_queue();
		let handles = GeometryHandles::new(&mut render, capacity, false);
		let mut loader = Loader::with_staging_bytes(device, [].as_slice(), io_queue, staging_bytes);
		let loader_geometry = GeometryBuffers::import(&handles, &mut render, &mut loader);
		let loader = loader.start(&runtime);

		let frame_data = ShaderFrame {
			time: 0.0,
			texture_footprint: 1.0,
			noise_slice: FIXED_CUTOFF,
			counts_meshlets: 0,
			shadow_level_error: 0.0,
			occlusion_mask: 0,
		};
		let views_buffer = GrowableBuffer::new(&mut render, "Impostor Bake Views", 256);
		let instances_buffer = GrowableBuffer::new(&mut render, "Impostor Bake Mesh Instances", 64);
		let materials_buffer = GrowableBuffer::new(&mut render, "Impostor Bake Materials", MAX_MATERIALS);
		let evaluations_buffer = GrowableBuffer::new(&mut render, "Impostor Bake Material Evaluations", MAX_MATERIALS);
		let parameters_buffer = GrowableBuffer::new(&mut render, "Impostor Bake Material Parameters", 64);
		let work_buffer = GrowableBuffer::new(&mut render, "Impostor Bake Work", 1024);
		let frame_buffer = upload(&mut render, "Impostor Bake Frame", &[frame_data]);
		let occlusion_visibility = GrowableBuffer::new(&mut render, "Impostor Bake Occlusion Visibility", 1024);
		let unused = upload(&mut render, "Impostor Bake Unused Records", &[0u32; 1 << 12]);
		let sampler = render.build_sampler(ghi::resources::sampler::Builder::new());
		let placeholder = render.build_image(
			ghi::resources::image::Builder::new(ghi::Formats::R16F, ghi::Uses::Image)
				.name("Impostor Bake Placeholder")
				.extent(Extent::square(1)),
		);

		let scene_layout = layouts.get(set_layouts::SCENE).clone();
		let occlusion_layout = layouts.get(set_layouts::OCCLUSION).clone();
		let visibility_buffer_layout = layouts.get(set_layouts::VISIBILITY_BUFFER).clone();

		let scene_set = scene_layout.create_set(&mut render, "Impostor Bake Scene");
		let binder = scene_layout.binder(scene_set);
		render.write(&[
			binder.buffer("views", views_buffer.handle),
			binder.buffer("mesh_instances", instances_buffer.handle),
			binder.buffer("vertex_positions", handles.vertex_positions),
			binder.buffer("vertex_normals", handles.vertex_normals),
			binder.buffer("vertex_uvs", handles.vertex_uvs),
			binder.buffer("vertex_indices", handles.vertex_indices),
			binder.buffer("meshlet_vertices", handles.meshlet_vertices),
			binder.buffer("meshlet_triangles", handles.meshlet_triangles),
			binder.buffer("meshlets", handles.meshlets),
			binder.buffer("primitive_lods", handles.primitive_lods),
			binder.buffer("materials", materials_buffer.handle),
			binder.buffer("mesh_dispatch_work", work_buffer.handle),
			binder.buffer("material_evaluations", evaluations_buffer.handle),
			binder.buffer("material_parameters", parameters_buffer.handle),
			binder.buffer("vertex_lightmap_uvs", handles.vertex_lightmap_uvs),
			binder.buffer("frame", frame_buffer),
			binder.texture("blue_noise", placeholder),
		]);
		let occlusion_set = occlusion_layout.create_set(&mut render, "Impostor Bake Occlusion");
		let occ_binder = occlusion_layout.binder(occlusion_set);
		render.write(&[
			occ_binder.texture("occlusion_pyramid", placeholder),
			occ_binder.buffer("occlusion_visibility", occlusion_visibility.handle),
			occ_binder.buffer("page_hierarchy", unused),
			occ_binder.buffer("kept_meshlets", unused),
			occ_binder.buffer("occlusion_visibility_next", occlusion_visibility.handle),
		]);

		let targets = FrameTargets::new(&mut render, request.settings.resolution);
		let visibility_buffer_set = visibility_buffer_layout.create_set(&mut render, "Impostor Bake Visibility Buffer");
		let vis_binder = visibility_buffer_layout.binder(visibility_buffer_set);
		render.write(&[
			vis_binder.buffer("material_count", unused),
			vis_binder.buffer("material_offset", unused),
			vis_binder.buffer("pixel_mapping", unused),
			vis_binder.image("visibility", targets.visibility),
			vis_binder.buffer("material_claims", unused),
		]);

		let command_buffer = render.queue(queue).create_command_buffer(Some("Impostor Bake"));
		let synchronizer = render.create_synchronizer(Some("Impostor Bake"), true);
		Ok(Self {
			runtime,
			render,
			queue,
			command_buffer,
			synchronizer,
			frame: 0,
			handles,
			loader_geometry,
			loader,
			scene_layout,
			occlusion_layout,
			visibility_buffer_layout,
			scene_set,
			occlusion_set,
			visibility_buffer_set,
			sampler,
			placeholder,
			views_buffer,
			instances_buffer,
			materials_buffer,
			evaluations_buffer,
			parameters_buffer,
			work_buffer,
			occlusion_visibility,
			targets,
			static_pipelines: CachedStaticPipelines::default(),
			post_sets: None,
			bound_textures: Vec::new(),
			bakes_served: 0,
		})
	}

	/// Returns whether this cache's persistent geometry buffers fit every stream of `needed`.
	fn fits_geometry(&self, needed: &GeometryCapacity) -> bool {
		let cap = self.handles.capacity;
		needed.vertices <= cap.vertices
			&& needed.vertex_indices <= cap.vertex_indices
			&& needed.triangles <= cap.triangles
			&& needed.meshlets <= cap.meshlets
			&& needed.levels <= cap.levels
			&& needed.skinning_vertices <= cap.skinning_vertices
	}

	/// Stops the persistent loader thread and returns the native I/O queue it held.
	pub(crate) fn shutdown(self) -> Option<ghi::implementation::ResourceIoQueue> {
		let Self { loader, runtime, .. } = self;
		let io_queue = loader.shutdown();
		drop(runtime);
		io_queue
	}

	/// Executes one impostor bake on the persistent context, overlapping scene loading with pipeline compilation and
	/// releasing all mesh ranges and [`ResourceManager`] handles before returning.
	fn bake(
		&mut self,
		resources: ResourceManager,
		source: &MeshSource,
		request: &ImpostorRequest,
	) -> Result<ImpostorAtlas, String> {
		let resources = EntityHandle::from(resources);
		let (mut client, lanes) = self.loader.spawn(
			BakeLoad::without_surfaces(resources.clone(), self.loader_geometry.clone()),
			LANE_COUNT,
			BACKGROUND_LANE_COUNT,
			RESULT_CAPACITY,
		);
		let needs_static = self.static_pipelines.dilate.is_none()
			|| self.static_pipelines.pack.is_none()
			|| self.static_pipelines.solid.is_none();
		let server_count = if needs_static || request.coverage_shader.is_some() {
			2
		} else {
			1
		};
		let (pipelines, mut pipeline_manager, servers) = PipelineManager::new(&mut self.render, server_count);

		// Kick off every pipeline known upfront before `load_scene` so DXIL/Metal/Vulkan PSO creation overlaps I/O.
		let mut requested_count = 0usize;
		let surface_ref = pipelines.request_pipeline_with_shader(IMPOSTOR_BAKE_PIPELINE, &request.surface_shader.shader);
		requested_count += 1;
		let solid_ref = if self.static_pipelines.solid.is_none() {
			requested_count += 1;
			Some(pipelines.request_pipeline(VISIBILITY_PIPELINES[0]))
		} else {
			None
		};
		let dilate_ref = if self.static_pipelines.dilate.is_none() {
			requested_count += 1;
			Some(pipelines.request_pipeline(IMPOSTOR_DILATE_PIPELINE))
		} else {
			None
		};
		let pack_ref = if self.static_pipelines.pack.is_none() {
			requested_count += 1;
			Some(pipelines.request_pipeline(IMPOSTOR_PACK_PIPELINE))
		} else {
			None
		};

		let static_double_sided_cached = self.static_pipelines.double_sided.is_some();
		let (step_result, mesh_ranges) = self.runtime.block_on(async {
			let lane_tasks: Vec<_> = lanes.into_iter().map(|lane| self.runtime.spawn(lane.run())).collect();
			let server_tasks: Vec<_> = servers
				.into_iter()
				.map(|server| self.runtime.spawn(server.run(resources.clone(), None)))
				.collect();

			let mut mesh_ranges = Vec::new();
			let step: Result<(PreparedScene, Vec<(u32, ghi::implementation::DetachedImage)>, BakeShaderRefs), String> =
				async {
					let mut loaded = load_scene(&mut client, [source], None).await?;
					mesh_ranges.extend(loaded.meshes.values().map(|(mesh, _)| mesh.ranges.clone()));
					let arms = material_arms(&resources, &loaded, request).await?;
					let scene = prepare_scene(source, &loaded, arms, request)?;
					let mut visibility_refs = [None; 4];
					visibility_refs[0] = solid_ref;
					if scene.range_items[2] > 0 && !static_double_sided_cached {
						visibility_refs[2] = Some(pipelines.request_pipeline(VISIBILITY_PIPELINES[2]));
						requested_count += 1;
					}
					if scene.range_items[1] > 0 || scene.range_items[3] > 0 {
						let coverage = request.coverage_shader.as_ref().map(|s| s.shader.as_str()).ok_or_else(|| {
							"that the model's bake didn't assemble a coverage shader for its masked materials".to_string()
						})?;
						if scene.range_items[1] > 0 {
							visibility_refs[1] =
								Some(pipelines.request_pipeline_with_shader(VISIBILITY_PIPELINES[1], coverage));
							requested_count += 1;
						}
						if scene.range_items[3] > 0 {
							visibility_refs[3] =
								Some(pipelines.request_pipeline_with_shader(VISIBILITY_PIPELINES[3], coverage));
							requested_count += 1;
						}
					}
					if !pipeline_manager.wait_for_completions(requested_count).await {
						return Err("that the impostor bake's pipeline compilers stopped unexpectedly".to_string());
					}
					Ok((
						scene,
						std::mem::take(&mut loaded.textures),
						BakeShaderRefs {
							visibility: visibility_refs,
							surface: surface_ref,
							dilate: dilate_ref,
							pack: pack_ref,
						},
					))
				}
				.await;

			// Close both channels and await every spawned task so every `ResourceManager` clone drops before returning;
			// `pipeline_manager` retains its own shared handle to publish the buffered completions below.
			drop(client);
			drop(pipelines);
			for task in lane_tasks {
				let _ = task.await;
			}
			for task in server_tasks {
				let _ = task.await;
			}
			(step, mesh_ranges)
		});
		drop(resources);

		let draw_result = match step_result {
			Ok((scene, pending_images, refs)) => {
				self.execute_draw(&mut pipeline_manager, scene, pending_images, refs, request)
			}
			Err(error) => Err(error),
		};

		// Always return every mesh's geometry ranges to the shared allocator after the GPU has finished waiting.
		if !mesh_ranges.is_empty() {
			let mut allocator = self
				.handles
				.ranges
				.lock()
				.unwrap_or_else(|error| error.into_inner());
			for range in mesh_ranges {
				allocator.give_back(range);
			}
		}

		draw_result
	}

	/// Runs the single GPU frame that swaps textures, updates scene buffers, publishes newly compiled pipelines,
	/// records visibility + surface + JFA dilation + 8-bit pack, waits, and reads back the three packed layers.
	fn execute_draw(
		&mut self,
		pipeline_manager: &mut PipelineManager,
		scene: PreparedScene,
		pending_images: Vec<(u32, ghi::implementation::DetachedImage)>,
		refs: BakeShaderRefs,
		request: &ImpostorRequest,
	) -> Result<ImpostorAtlas, String> {
		let resolution = request.settings.resolution;
		let frames = request.settings.frames;
		let final_seed = final_jfa_seed(resolution, frames);
		let frame_index = self.frame;
		self.frame += 1;

		let mut copies = None;
		let mut compile_failed = false;

		let Self {
			render,
			queue,
			command_buffer,
			synchronizer,
			scene_layout,
			occlusion_layout,
			visibility_buffer_layout,
			scene_set,
			occlusion_set,
			visibility_buffer_set,
			sampler,
			placeholder,
			views_buffer,
			instances_buffer,
			materials_buffer,
			evaluations_buffer,
			parameters_buffer,
			work_buffer,
			occlusion_visibility,
			targets,
			static_pipelines,
			post_sets,
			bound_textures,
			..
		} = self;

		render.queue(*queue).execute(
			Some(FrameRequest::new(frame_index, *synchronizer)),
			&[],
			*synchronizer,
			|execution| {
				let frame = execution.frame().expect("the bake requests a frame");
				pipeline_manager.publish(frame);

				let resolve = |reference: PipelineRef| -> Option<ghi::PipelineHandle> {
					pipeline_manager.published_pipeline(reference)
				};
				if let Some(solid_ref) = refs.visibility[0] {
					match resolve(solid_ref) {
						Some(handle) => static_pipelines.solid = Some(handle),
						None => {
							compile_failed = true;
							return [];
						}
					}
				}
				if let Some(double_ref) = refs.visibility[2] {
					match resolve(double_ref) {
						Some(handle) => static_pipelines.double_sided = Some(handle),
						None => {
							compile_failed = true;
							return [];
						}
					}
				}
				if let Some(dilate_ref) = refs.dilate {
					match (resolve(dilate_ref), pipeline_manager.published_sets(dilate_ref)) {
						(Some(handle), Some(sets)) => {
							static_pipelines.dilate = Some((handle, sets[0].clone()));
						}
						_ => {
							compile_failed = true;
							return [];
						}
					}
				}
				if let Some(pack_ref) = refs.pack {
					match (resolve(pack_ref), pipeline_manager.published_sets(pack_ref)) {
						(Some(handle), Some(sets)) => {
							static_pipelines.pack = Some((handle, sets[0].clone()));
						}
						_ => {
							compile_failed = true;
							return [];
						}
					}
				}
				let Some(surface) = resolve(refs.surface) else {
					compile_failed = true;
					return [];
				};
				let mut ranges = [(0u32, 0u32, None); 4];
				for index in 0..4 {
					let items = scene.range_items[index];
					let handle = if items == 0 {
						None
					} else {
						match index {
							0 => static_pipelines.solid,
							2 => static_pipelines.double_sided,
							1 | 3 => match refs.visibility[index].and_then(resolve) {
								Some(handle) => Some(handle),
								None => {
									compile_failed = true;
									return [];
								}
							},
							_ => unreachable!(),
						}
					};
					ranges[index] = (index as u32, items, handle);
				}

				// Intern new textures and retire previous model's textures only after overwriting their slots so no
				// descriptor set ever references a deleted image.
				let mut next_textures = Vec::with_capacity(pending_images.len());
				for (slot, image) in pending_images {
					let handle = frame.intern_image(image);
					frame.write(&[scene_layout.binder(*scene_set).texture_element("textures", handle, slot)]);
					next_textures.push((slot, handle));
				}
				for (old_slot, old_handle) in bound_textures.drain(..) {
					if !next_textures.iter().any(|(slot, _)| *slot == old_slot) {
						frame.write(&[scene_layout
							.binder(*scene_set)
							.texture_element("textures", *placeholder, old_slot)]);
					}
					frame.delete_image(old_handle);
				}
				*bound_textures = next_textures;

				// Resize full-atlas targets in place when a model uses a different resolution.
				let resized_targets = targets.extent.width() != resolution;
				if resized_targets {
					targets.resize(frame, resolution);
					frame.write(&[visibility_buffer_layout
						.binder(*visibility_buffer_set)
						.image("visibility", targets.visibility)]);
				}

				let (dilate, dilate_layout) = static_pipelines
					.dilate
					.as_ref()
					.expect("dilate pipeline was compiled");
				let (pack, pack_layout) = static_pipelines.pack.as_ref().expect("pack pipeline was compiled");
				match post_sets {
					None => {
						let (dilate_sets, pack_set) = create_post_sets(frame, dilate_layout, pack_layout);
						frame.write(&post_set_writes(
							targets,
							dilate_layout,
							pack_layout,
							*sampler,
							dilate_sets,
							pack_set,
							final_seed,
						));
						*post_sets = Some(CachedPostSets {
							dilate_sets,
							pack_set,
							pack_seed: final_seed,
						});
					}
					Some(cached) if resized_targets => {
						frame.write(&post_set_writes(
							targets,
							dilate_layout,
							pack_layout,
							*sampler,
							cached.dilate_sets,
							cached.pack_set,
							final_seed,
						));
						cached.pack_seed = final_seed;
					}
					Some(cached) if cached.pack_seed != final_seed => {
						frame.write(&[pack_layout
							.binder(cached.pack_set)
							.image("seeds", targets.seeds[final_seed])]);
						cached.pack_seed = final_seed;
					}
					Some(_) => {}
				}
				let cached_post = post_sets.as_ref().expect("post sets were initialized");

				// Update per-model storage buffers in place, growing and rebinding only when needed.
				views_buffer.write_slice(frame, scene_layout, *scene_set, "views", &scene.views);
				instances_buffer.write_slice(frame, scene_layout, *scene_set, "mesh_instances", &scene.instances);
				materials_buffer.write_slice(frame, scene_layout, *scene_set, "materials", &scene.materials);
				evaluations_buffer.write_slice(frame, scene_layout, *scene_set, "material_evaluations", &scene.arms);
				parameters_buffer.write_slice(
					frame,
					scene_layout,
					*scene_set,
					"material_parameters",
					&scene.parameter_values,
				);
				work_buffer.write_slice(frame, scene_layout, *scene_set, "mesh_dispatch_work", &scene.work);
				if occlusion_visibility.ensure_capacity(frame, scene.work.len()) {
					let binder = occlusion_layout.binder(*occlusion_set);
					frame.write(&[
						binder.buffer("occlusion_visibility", occlusion_visibility.handle),
						binder.buffer("occlusion_visibility_next", occlusion_visibility.handle),
					]);
				}
				frame.map(occlusion_visibility.handle)[..scene.work.len()].fill(0);

				let draw = AtlasDraw {
					frames,
					ranges,
					surface,
					dilate: *dilate,
					pack: *pack,
					dilate_sets: cached_post.dilate_sets,
					pack_set: cached_post.pack_set,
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

		if compile_failed {
			return Err("that a pipeline the impostor bake draws with failed to compile".to_string());
		}
		let copies = copies.expect("an atlas draw returns its three packed surface copies");
		let readback_error = |error| format!("that the atlas surfaces couldn't be read back ({error:?})");
		let albedo = readback_rgba8(render.get_image_data(copies[0]).map_err(readback_error)?, resolution);
		let normal = readback_rgba8(render.get_image_data(copies[1]).map_err(readback_error)?, resolution);
		let surface = readback_rgba8(render.get_image_data(copies[2]).map_err(readback_error)?, resolution);
		Ok(ImpostorAtlas {
			resolution,
			layers: [albedo, normal, surface],
		})
	}
}

/// The `BakeShaderRefs` struct holds the pipeline references requested for one bake.
struct BakeShaderRefs {
	visibility: [Option<PipelineRef>; 4],
	surface: PipelineRef,
	dilate: Option<PipelineRef>,
	pack: Option<PipelineRef>,
}

/// The `PreparedScene` struct holds the CPU-side buffer contents built from one loaded mesh for upload into the
/// persistent impostor bake buffers.
struct PreparedScene {
	views: Vec<ShaderViewData>,
	instances: Vec<ShaderMeshInstance>,
	materials: Vec<MaterialData>,
	arms: Vec<u32>,
	parameter_values: Vec<[f32; 4]>,
	work: Vec<u32>,
	range_items: [u32; 4],
}

/// Builds per-model buffer payloads (`views`, `instances`, `materials`, `work`, `parameter_values`) from `loaded`.
fn prepare_scene(
	source: &MeshSource,
	loaded: &LoadedScene,
	arms: Vec<u32>,
	request: &ImpostorRequest,
) -> Result<PreparedScene, String> {
	let Some((mesh, _)) = loaded.meshes.get(&source.key()) else {
		return Err(format!("that mesh '{}' didn't load", request.mesh));
	};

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

	let model = math::Matrix::identity().into();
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

	Ok(PreparedScene {
		views,
		instances,
		materials,
		arms,
		parameter_values,
		work,
		range_items,
	})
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

/// Returns which ping-pong seed image (`0` or `1`) holds the final JFA pass output for `(resolution, frames)`.
fn final_jfa_seed(resolution: u32, frames: u32) -> usize {
	// Step 0 writes `seeds[0]`; each halving flood pass (`side/2 ..= 1`) flips the active seed image.
	let tile_side = resolution / frames;
	let mut final_seed = 0usize;
	let mut step = tile_side / 2;
	while step >= 1 {
		final_seed ^= 1;
		step /= 2;
	}
	final_seed
}

/// Allocates the two ping-pong JFA dilation sets and the 8-bit pack set on `context`.
fn create_post_sets(
	context: &mut impl ghi::context::ContextCreate,
	dilate_layout: &SetLayout,
	pack_layout: &SetLayout,
) -> ([ghi::DescriptorSetHandle; 2], ghi::DescriptorSetHandle) {
	(
		[
			dilate_layout.create_set(context, "Impostor Bake Dilate 0"),
			dilate_layout.create_set(context, "Impostor Bake Dilate 1"),
		],
		pack_layout.create_set(context, "Impostor Bake Pack"),
	)
}

/// Creates and populates the descriptor sets for the GPU JFA dilation and 8-bit pack passes.
#[cfg(test)]
fn bind_post_sets(
	render: &mut ghi::implementation::Context,
	targets: &FrameTargets,
	dilate_layout: &SetLayout,
	pack_layout: &SetLayout,
	frames: u32,
) -> ([ghi::DescriptorSetHandle; 2], ghi::DescriptorSetHandle) {
	let sampler = render.build_sampler(ghi::resources::sampler::Builder::new());
	let final_seed = final_jfa_seed(targets.extent.width(), frames);
	let (dilate_sets, pack_set) = create_post_sets(render, dilate_layout, pack_layout);
	render.write(&post_set_writes(
		targets,
		dilate_layout,
		pack_layout,
		sampler,
		dilate_sets,
		pack_set,
		final_seed,
	));
	(dilate_sets, pack_set)
}

/// Builds the full list of descriptor writes for the JFA dilation ping-pong sets and 8-bit pack set.
fn post_set_writes(
	targets: &FrameTargets,
	dilate_layout: &SetLayout,
	pack_layout: &SetLayout,
	sampler: ghi::SamplerHandle,
	dilate_sets: [ghi::DescriptorSetHandle; 2],
	pack_set: ghi::DescriptorSetHandle,
	final_seed: usize,
) -> [ghi::DescriptorWrite; 13] {
	let d0 = dilate_layout.binder(dilate_sets[0]);
	let d1 = dilate_layout.binder(dilate_sets[1]);
	let p = pack_layout.binder(pack_set);
	[
		d0.sampled("normal_source", targets.surfaces[1], sampler),
		d0.image("seed_in", targets.seeds[1]),
		d0.image("seed_out", targets.seeds[0]),
		d1.sampled("normal_source", targets.surfaces[1], sampler),
		d1.image("seed_in", targets.seeds[0]),
		d1.image("seed_out", targets.seeds[1]),
		p.sampled("albedo_in", targets.surfaces[0], sampler),
		p.sampled("normal_in", targets.surfaces[1], sampler),
		p.sampled("surface_in", targets.surfaces[2], sampler),
		p.image("seeds", targets.seeds[final_seed]),
		p.image("albedo_out", targets.packed[0]),
		p.image("normal_out", targets.packed[1]),
		p.image("surface_out", targets.packed[2]),
	]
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

	/// Resizes every full-atlas target image in place to `resolution × resolution`.
	fn resize(&mut self, frame: &mut ghi::implementation::Frame, resolution: u32) {
		let extent = Extent::square(resolution);
		frame.resize_image(self.visibility.into(), extent);
		frame.resize_image(self.depth.into(), extent);
		for image in self.surfaces.into_iter().chain(self.seeds).chain(self.packed) {
			frame.resize_image(image.into(), extent);
		}
		self.extent = extent;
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

	/// Verifies the production `FrameTargets` image usages and `bind_post_sets` writes satisfy the real reflected
	/// BESL descriptor layouts of `impostor-dilate.besl` and `impostor-pack.besl` on a headless GHI context.
	#[test]
	fn impostor_post_pass_bindings_match_shader_layouts_and_image_uses() {
		use resource_management::parameters::Parameter;
		use resource_management::resources::shading::material::SetInterface;
		use resource_management::shader::besl::evaluation::ProgramEvaluation;

		use crate::rendering::shaders::shader_vm_test::{asset_source, with_engine_modules};

		let builtins = besl::Builtins::new();
		let reflect_set = |shader: &str| -> SetLayout {
			let mut program = besl::lex(&builtins, with_engine_modules(&asset_source(shader)))
				.unwrap_or_else(|error| panic!("{shader} failed to link: {error:?}"));
			let mut sets = ProgramEvaluation::from_program(&mut program)
				.unwrap_or_else(|error| panic!("{shader} reflection failed: {error}"))
				.into_sets();
			assert_eq!(sets.len(), 1, "{shader} should declare one shader-owned set");
			SetLayout::new(&SetInterface::new(sets.remove(0), shader))
		};
		let dilate_layout = reflect_set("visibility/impostor-dilate.besl");
		let pack_layout = reflect_set("visibility/impostor-pack.besl");

		let Ok(device) = GraphicsDevice::try_new(
			[
				Parameter::new("debug", "false"),
				Parameter::new("ghi.features.counters", "false"),
			]
			.as_slice(),
			true,
		) else {
			return;
		};
		let mut render = device.create_context();
		let targets = FrameTargets::new(&mut render, 16);
		let _ = bind_post_sets(&mut render, &targets, &dilate_layout, &pack_layout, 4);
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
