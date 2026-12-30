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
	BoundPassPipelineLayoutMode as _, BoundRasterizationPipelineMode as _, BoundScreenPipelineMode as _,
	RasterizationRenderPassMode as _,
};
use ghi::submission::frame::Frame as _;
use ghi::submission::queue::{FrameRequest, Queue as _, QueueExecution as _};
use math::{Point, Vector};
use resource_management::Reference;
use resource_management::asset::impostor::{ImpostorBaker, ImpostorRequest};
use resource_management::processing::processors::impostor::{ImpostorAtlas, frame_direction};
use resource_management::resource::resource_manager::ResourceManager;
use resource_management::resources::shading::material::{AssembledShader, Variant as ResourceVariant};
use resource_management::types::AlphaMode;
use utils::Extent;

use super::atlas::{AtlasBuilder, FrameSurfaces};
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
/// The full-screen pipeline that runs [`IMPOSTOR_BAKE_SHADER`] over a frame's visibility buffer.
const IMPOSTOR_BAKE_PIPELINE: &str = "byte_engine/rendering/visibility/impostor-bake.pipeline";
/// The assembled shaders the bake runs, which the model's bake assembles from its own materials, and the pipelines it
/// runs, which the asset manager bakes before it.
const BAKE_SHADERS: [&str; 3] = [COVERAGE_SHADERS[0], COVERAGE_SHADERS[1], IMPOSTOR_BAKE_SHADER];
const BAKE_PIPELINES: [&str; 5] = [
	VISIBILITY_PIPELINES[0],
	VISIBILITY_PIPELINES[1],
	VISIBILITY_PIPELINES[2],
	VISIBILITY_PIPELINES[3],
	IMPOSTOR_BAKE_PIPELINE,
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

	fn shaders(&self) -> &[&'static str] {
		&BAKE_SHADERS
	}

	fn pipelines(&self) -> &[&'static str] {
		&BAKE_PIPELINES
	}

	fn bake(&self, request: ImpostorRequest) -> Box<dyn FnOnce(ResourceManager) -> Result<ImpostorAtlas, String> + Send> {
		let worker = self.worker.clone();
		Box::new(move |resources| bake_on(&worker, move |gpu| bake(gpu, resources, request)))
	}
}

/// Draws the atlas `request` describes: loads its mesh, waits for the pipelines, draws and reads back every frame, and
/// builds the layers. On failure, returns the most likely cause, worded to follow "The most likely cause is".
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
		let shaders = BakeShaders::new(&request.shaders, &pipelines)?;
		let arms = material_arms(&resources, &loaded, &shaders).await?;
		let layouts_error = |error| format!("that its set layouts couldn't be read ({error})");
		let mut layouts = SetLayouts::read(&resources, LAYERS).await.map_err(layouts_error)?;
		// Only the bake shader takes the visibility buffer.
		layouts.extend(
			SetLayouts::read_shader(&resources, &shaders.surface_shader, [set_layouts::VISIBILITY_BUFFER.path()])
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
		bake.prepare(&mut render, &shaders).await?;
		let side = request.settings.frame_resolution();
		let frames = request.settings.frames;
		let mut atlas = AtlasBuilder::new(request.settings.resolution, frames);
		let mut texels = FrameTexels::new(side);
		for row in 0..frames {
			for column in 0..frames {
				let view = row * frames + column;
				let copies = bake.draw_frame(&mut render, &shaders, view);
				texels.read(&mut render, copies)?;
				atlas.write_frame([column, row], &texels.surfaces());
			}
		}
		Ok(atlas.finish())
	})
}

/// The `BakeShaders` struct is the assembled shaders the bake draws with and the pipelines it requested from them.
struct BakeShaders {
	/// The masked materials the coverage shaders test: those both of them hold an arm for, ascending.
	coverage_keys: Box<[u32]>,
	/// The materials the bake shader holds an arm for, ascending.
	bake_keys: Box<[u32]>,
	/// The pipelines of [`VISIBILITY_PIPELINES`], in order.
	visibility: [PipelineRef; 4],
	surface: PipelineRef,
	/// The resource ID of the bake shader, which the model's bake chose.
	surface_shader: Box<str>,
}

impl BakeShaders {
	/// Takes the coverage and bake shaders `assembled` holds, in [`BAKE_SHADERS`] order, and requests every pipeline the
	/// bake draws with.
	fn new(assembled: &[AssembledShader], pipelines: &PipelineManagerClient) -> Result<Self, String> {
		let [coverage, depth_coverage, bake] = assembled else {
			return Err(format!(
				"that the model's bake assembled {} shaders instead of the {} the impostor baker names",
				assembled.len(),
				BAKE_SHADERS.len()
			));
		};
		// The bake tests a material only where both coverage shaders hold its arm, as the renderer does.
		let coverage_keys = coverage
			.keys
			.iter()
			.copied()
			.filter(|key| depth_coverage.keys.binary_search(key).is_ok())
			.collect();
		let visibility = [
			pipelines.request_pipeline(VISIBILITY_PIPELINES[0]),
			pipelines.request_pipeline_with_shader(VISIBILITY_PIPELINES[1], &coverage.shader),
			pipelines.request_pipeline(VISIBILITY_PIPELINES[2]),
			pipelines.request_pipeline_with_shader(VISIBILITY_PIPELINES[3], &coverage.shader),
		];
		Ok(Self {
			coverage_keys,
			bake_keys: bake.keys.clone().into_boxed_slice(),
			visibility,
			surface: pipelines.request_pipeline_with_shader(IMPOSTOR_BAKE_PIPELINE, &bake.shader),
			surface_shader: bake.shader.as_str().into(),
		})
	}
}

/// Returns each loaded material's arm in the bake shader, by table slot, and checks the shaders hold every material the
/// mesh draws.
async fn material_arms(resources: &ResourceManager, loaded: &LoadedScene, shaders: &BakeShaders) -> Result<Vec<u32>, String> {
	let mut arms = vec![u32::MAX; MAX_MATERIALS];
	for (id, slot, _, description) in &loaded.materials {
		if matches!(description.alpha_mode, AlphaMode::Blend) {
			return Err(format!(
				"that material '{id}' is blended, which an impostor can't show; give the mesh opaque or masked materials"
			));
		}
		if let Some(coverage) = description.coverage_arm
			&& shaders.coverage_keys.binary_search(&coverage).is_err()
		{
			return Err(format!(
				"that the coverage shaders the model's bake assembled hold no arm for masked material '{id}'"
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
		if shaders.bake_keys.binary_search(&key).is_err() {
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

/// The `FrameTargets` struct is the images one frame draws into: its visibility IDs and depth, and the three surface
/// targets the bake shader writes, which the bake reads back.
struct FrameTargets {
	extent: Extent,
	visibility: ghi::ImageHandle,
	depth: ghi::ImageHandle,
	surfaces: [ghi::ImageHandle; 3],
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

		let targets = FrameTargets::new(render, request.settings.frame_resolution());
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
		let wanted = || shaders.visibility.iter().copied().chain([shaders.surface]);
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

	/// Draws frame `view` of the atlas: the visibility pass, then the bake shader over every covered texel. Returns the
	/// copies of the three surface targets, ready to read once the frame completed.
	fn draw_frame(
		&mut self,
		render: &mut ghi::implementation::Context,
		shaders: &BakeShaders,
		view: u32,
	) -> [ghi::TextureCopyHandle; 3] {
		let ranges = std::array::from_fn(|index| {
			let pipeline = self
				.pipelines
				.pipeline(shaders.visibility[index])
				.expect("the bake prepared its pipelines");
			(index as u32, self.range_items[index], pipeline)
		});
		let surface = self
			.pipelines
			.pipeline(shaders.surface)
			.expect("the bake prepared its pipelines");
		self.run_frame(render, Some(FrameDraw { view, ranges, surface }))
			.expect("a frame that draws copies its surfaces")
	}

	/// Records one frame: binds the images that arrived, publishes compiled pipelines, then records `draw`, if any. Waits
	/// for the GPU to finish, and returns the draw's surface copies.
	fn run_frame(
		&mut self,
		render: &mut ghi::implementation::Context,
		draw: Option<FrameDraw>,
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
					copies = Some(record_draw(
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

/// The `FrameDraw` struct is what one frame of the atlas draws: its view, each [`WorkRange`]'s index, workgroups, and
/// pipeline, and the bake shader's pipeline.
struct FrameDraw {
	view: u32,
	ranges: [(u32, u32, ghi::PipelineHandle); 4],
	surface: ghi::PipelineHandle,
}

/// Records `draw` into `targets` and copies the surface targets out. `sets` are the scene, occlusion, and visibility
/// buffer sets.
fn record_draw(
	recording: &mut impl ghi::submission::command_buffer::CommandBufferRecording,
	targets: &FrameTargets,
	[scene, occlusion, visibility_buffer]: [ghi::DescriptorSetHandle; 3],
	draw: &FrameDraw,
) -> [ghi::TextureCopyHandle; 3] {
	let extent = targets.extent;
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
	for (range, items, pipeline) in draw.ranges {
		if items == 0 {
			continue;
		}
		// One view, no occlusion test, every instance's workgroups of its own, at the level its record names.
		let mut push = [0u32; MESHLET_DRAW_PUSH_CONSTANT_MEMBERS.len()];
		push[0] = range;
		push[1] = draw.view;
		push[3] = 1;
		push[8] = (extent.width() as f32).to_bits();
		push[9] = (extent.height() as f32).to_bits();
		let bound = pass.bind_raster_pipeline(pipeline);
		bound.bind_descriptor_sets(&[scene_pass, occlusion_pass]);
		bound.write_push_constant(0, push);
		bound.dispatch_meshes(items, 1, 1);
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
	// The pipeline's depth test passes only where the visibility pass drew, so background texels keep their clear.
	let mut pass = recording.render_pass(extent, &attachments);
	let [scene_pass, visibility_buffer] = pass.use_sets([scene, visibility_buffer]);
	let pass = pass.begin();
	let bound = pass.bind_screen_pipeline(draw.surface);
	bound.bind_descriptor_sets(&[scene_pass, visibility_buffer]);
	bound.write_push_constant(0, MaterialEvaluationPushConstant::new(0, [0; 3], draw.view, 0, 0, false));
	bound.draw_screen();
	pass.end_render_pass();

	targets.surfaces.map(|image| {
		recording
			.transfer_texture(ghi::ImageOrSwapchain::Image(image.into()))
			.expect("the bake's surface targets are transfer sources")
	})
}

impl FrameTargets {
	/// Creates the targets of a `side × side` frame.
	fn new(render: &mut ghi::implementation::Context, side: u32) -> Self {
		let extent = Extent::square(side);
		let mut image = |format, uses, name| {
			render.build_image(ghi::resources::image::Builder::new(format, uses).name(name).extent(extent))
		};
		let surfaces = ["Impostor Bake Albedo", "Impostor Bake Normal", "Impostor Bake Surface"].map(|name| {
			image(
				ghi::Formats::RGBA16F,
				ghi::Uses::RenderTarget | ghi::Uses::TransferSource,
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
		}
	}
}

/// Returns one orthographic view per frame, row after row, as the [impostors reference](/docs/reference/rendering/impostors#frames)
/// places them: looking toward the bake sphere's center from the frame's direction, spanning its diameter, with near and
/// far planes a radius in front of and behind the center.
fn frame_views(request: &ImpostorRequest) -> Vec<ShaderViewData> {
	let [x, y, z, radius] = request.sphere;
	let frames = request.settings.frames;
	let mut views = Vec::with_capacity((frames * frames) as usize);
	for row in 0..frames {
		for column in 0..frames {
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
			let view = View::new_orthographic(-radius, radius, -radius, radius, near, far, position, forward);
			views.push(view.into());
		}
	}
	views
}

/// The `FrameTexels` struct holds one frame's read-back surfaces as linear floats, reused frame after frame.
struct FrameTexels {
	albedo: Vec<[f32; 4]>,
	normal: Vec<[f32; 4]>,
	surface: Vec<[f32; 4]>,
}

impl FrameTexels {
	fn new(side: u32) -> Self {
		let texels = (side * side) as usize;
		Self {
			albedo: vec![[0.0; 4]; texels],
			normal: vec![[0.0; 4]; texels],
			surface: vec![[0.0; 4]; texels],
		}
	}

	/// Reads the frame's three surface copies, decoding their half floats. The normal target's alpha holds the depth.
	fn read(&mut self, render: &mut ghi::implementation::Context, copies: [ghi::TextureCopyHandle; 3]) -> Result<(), String> {
		for (copy, texels) in copies
			.into_iter()
			.zip([&mut self.albedo, &mut self.normal, &mut self.surface])
		{
			let readback = render
				.get_image_data(copy)
				.map_err(|error| format!("that a frame's surfaces couldn't be read back ({error:?})"))?;
			let width = readback.extent.width() as usize;
			for (row, texels) in texels.chunks_exact_mut(width).enumerate() {
				let bytes = &readback.bytes[row * readback.bytes_per_row..][..width * 8];
				for (texel, bytes) in texels.iter_mut().zip(bytes.as_chunks::<8>().0) {
					*texel = std::array::from_fn(|channel| {
						half::f16::from_le_bytes([bytes[channel * 2], bytes[channel * 2 + 1]]).to_f32()
					});
				}
			}
		}
		Ok(())
	}

	fn surfaces(&self) -> FrameSurfaces<'_> {
		FrameSurfaces {
			albedo: &self.albedo,
			normal: &self.normal,
			surface: &self.surface,
		}
	}
}

#[cfg(test)]
mod tests {
	use resource_management::processing::processors::impostor::{ImpostorProjection, ImpostorSettings};

	use super::*;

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
			shaders: Vec::new(),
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
}
