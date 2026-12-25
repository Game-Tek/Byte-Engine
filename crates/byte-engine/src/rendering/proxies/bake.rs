//! The GPU half of a proxy surface bake: it loads the meshes a cell's proxy stands for as the renderer loads them,
//! traces rays into them from every texel of the proxy's textures, and reads the rays' sums back for
//! [`resolve`](super::surface::resolve).
//!
//! The meshes, materials, and textures load through the lightmap bake's [`BakeLoad`], into the same [`TracedScene`]
//! the lightmap bake traces, and the proxy's texels come from the lightmap bake's [`TexelRaster`]. The pipeline is the
//! bake's own: [`PROXY_TRANSFER_SHADER`] casts the rays, and every hit record runs one closest-hit shader,
//! [`PROXY_TRANSFER_HIT_SHADER`], which the proxy's bake assembles from the materials of its sources and hands over in
//! the [`ProxySurfaceRequest`]. The renderer's own closest-hit shaders report only what a path of diffuse light
//! reads, so the bake doesn't run them. The [proxy surface note](/docs/develop/rendering/proxies) describes the
//! steps.

use ghi::context::{Context as _, ContextCreate as _};
use ghi::submission::command_buffer::{
	BoundPipelineLayoutMode as _, BoundRayTracingPipelineMode as _, CommonCommandBufferMode as _, ComputeRecording as _,
};
use ghi::submission::frame::Frame as _;
use ghi::submission::queue::{FrameRequest, Queue as _, QueueExecution as _};
use resource_management::Reference;
use resource_management::asset::proxy::{ProxySurface, ProxySurfaceBaker, ProxySurfaceRequest};
use resource_management::resource::resource_manager::ResourceManager;
use resource_management::resources::shading::material::Variant as ResourceVariant;
use utils::Extent;
use utils::hash::HashSet;

use super::surface::{TexelSums, resolve};
use crate::rendering::baking::{BakeGpu, BakeJob, BakeSession, bake_on};
use crate::core::handle::Handle;
use crate::rendering::lighting::lightmaps::atlas::Rectangle;
use crate::rendering::lighting::lightmaps::gpu::{LoadedScene, POLL_INTERVAL, TracedInstance, TracedScene, load_scene, upload};
use crate::rendering::lighting::lightmaps::texels::{LightmapTexel, TexelRaster, TexelSurface};
use crate::rendering::pipelines::pipeline_compilation::{HitGroupShader, PipelineManager, RayTracingPipelineRequest};
use crate::rendering::pipelines::visibility::layout::{MAX_MATERIALS, set_layouts};
use crate::rendering::pipelines::visibility::materials::{PROXY_TRANSFER_HIT_SHADER, proxy_transfer_arm_key};
use crate::rendering::scene::renderable::mesh::MeshSource;
use crate::rendering::shaders::set_layout::{Layer, SetLayouts};
use crate::rendering::{GraphicsDevice, PipelineManagerClient, PipelineRef, PipelineState};

/// The ray generation shader that casts the texels' rays.
const PROXY_TRANSFER_SHADER: &str = "byte_engine/rendering/proxies/proxy-transfer.besl";
/// The layers of the sets the bake creates, all read from the shader that casts the rays.
const LAYERS: [Layer; 3] = [
	Layer::new(set_layouts::SCENE.path(), PROXY_TRANSFER_SHADER),
	Layer::new(set_layouts::RAY_TRACED_SCENE.path(), PROXY_TRANSFER_SHADER),
	TRANSFER_LAYER,
];
const TRANSFER_LAYER: Layer = Layer::new(
	"::byte_engine::rendering::proxies::layouts::proxy_transfer::ProxyTransfer",
	PROXY_TRANSFER_SHADER,
);
/// The material every baked surface's variant is a variant of.
const PROXY_MATERIAL: &str = "byte_engine/rendering/proxy.bema";
/// The most texels one launch traces, so a launch ends well within the GPU's watchdog: each texel casts four rays
/// that mostly stop at their first or second surface.
const TEXELS_PER_LAUNCH: u32 = 1 << 21;

/// The `TransferBaker` struct is the engine's [`ProxySurfaceBaker`]: it records a proxy's surface by tracing rays into
/// the cell's real meshes and reading each stop with the material's own generated code, so a proxy looks like what it
/// stands for.
///
/// `configure_default_baking` installs it with
/// [`AssetManager::set_proxy_surface_baker`](resource_management::asset::manager::AssetManager::set_proxy_surface_baker).
pub(crate) struct TransferBaker {
	/// Where the bakes run, from [`spawn_bake_worker`](crate::rendering::baking::spawn_bake_worker).
	pub(crate) worker: flume::Sender<BakeJob>,
}

impl ProxySurfaceBaker for TransferBaker {
	fn identity(&self) -> u64 {
		// Raise it when a change to the bake changes the textures it draws.
		1
	}

	fn ray_generation(&self) -> &'static str {
		PROXY_TRANSFER_SHADER
	}

	fn hit_shader(&self) -> &'static str {
		PROXY_TRANSFER_HIT_SHADER
	}

	fn material(&self) -> &'static str {
		PROXY_MATERIAL
	}

	fn bake(&self, request: ProxySurfaceRequest) -> Box<dyn FnOnce(ResourceManager) -> Result<ProxySurface, String> + Send> {
		let worker = self.worker.clone();
		Box::new(move |resources| {
			let side = request.sampling.side;
			// Only the tracing waits for the worker's GPU: the texels are drawn before it and resolved after, here.
			let texels = rasterize(&request);
			// A proxy without area has nothing to trace, and every texel stays clear.
			let (texels, [color, normal, surface]) = if texels.is_empty() {
				(texels, Default::default())
			} else {
				bake_on(&worker, move |gpu| {
					let sums = trace(gpu, resources, &request, &texels)?;
					Ok((texels, sums))
				})?
			};
			Ok(resolve(
				side,
				&texels,
				&TexelSums {
					color: &color,
					normal: &normal,
					surface: &surface,
				},
			))
		})
	}
}

/// Traces `texels` of the proxy `request` describes: loads its sources, waits for the pipeline and the acceleration
/// structures, and returns each texel's color, normal, and surface sums, in the order of the texels. On failure,
/// returns the most likely cause, worded to follow "The most likely cause is".
fn trace(
	gpu: &mut BakeGpu,
	resources: ResourceManager,
	request: &ProxySurfaceRequest,
	texels: &[LightmapTexel],
) -> Result<[Vec<[f32; 4]>; 3], String> {
	let sources = request
		.sources
		.iter()
		.map(|source| MeshSource::Resource(source.mesh.as_str().into()))
		.collect::<Vec<_>>();
	gpu.session(resources, &sources, true, async |session| {
		let BakeSession {
			device,
			mut render,
			handles,
			mut client,
			pipelines,
			pipeline_manager,
			resources,
		} = session;
		let mut loaded = load_scene(&mut client, &sources, None).await?;
		let arms = material_arms(&resources, &loaded, &request.hit_shader.keys).await?;
		let layouts = SetLayouts::read(&resources, LAYERS)
			.await
			.map_err(|error| format!("that the bake's set layouts couldn't be read ({error})"))?;
		// One instance per placement of every source. Parameter blocks are kept per instance; the bake sets none, so
		// any handle the instance alone has will do, and zero is reserved.
		let instances = request
			.sources
			.iter()
			.zip(&sources)
			.flat_map(|(source, mesh)| source.placements.iter().map(move |placement| (mesh.key(), placement)))
			.zip(1..)
			.map(|((mesh, placement), id)| TracedInstance {
				mesh,
				model: math::AffineMatrix::from_scale_rotation_translation(
					math::Scale::new(placement.scale[0], placement.scale[1], placement.scale[2]),
					placement.orientation,
					math::Vector::<()>::new(placement.position[0], placement.position[1], placement.position[2]),
				)
				.into_matrix()
				.into(),
				handle: Handle::from_id(id),
			})
			.collect::<Vec<_>>();
		// The closest-hit shader decides where a ray stops, so the rays meet materials of every alpha mode.
		let scene = TracedScene::new(
			&mut render,
			&layouts,
			&handles,
			&mut loaded,
			&instances,
			"Proxy Surface Bake",
			&arms,
			true,
		);
		let mut bake = Bake::new(
			&mut render,
			&layouts,
			device,
			pipelines,
			pipeline_manager,
			scene,
			request,
			texels,
		);
		bake.prepare(&mut render).await?;
		bake.trace(&mut render, request, texels.len() as u32);
		Ok(bake.read(&mut render, texels.len()))
	})
}

/// Draws the proxy's triangles into its textures in texture-coordinate space and returns a texel for each texel of the
/// textures a triangle touches, as the lightmap bake draws a primitive into its rectangle.
fn rasterize(request: &ProxySurfaceRequest) -> Vec<LightmapTexel> {
	let side = request.sampling.side;
	let triangles = request.indices.as_chunks::<3>().0;
	let mut texels = Vec::new();
	let mut pixels = vec![0; (side * side) as usize];
	TexelRaster::default().rasterize(
		&TexelSurface {
			positions: &request.positions,
			normals: Some(&request.normals),
			mirrored: false,
			uvs: &request.uvs,
			triangles,
		},
		Rectangle {
			page: 0,
			x: 0,
			y: 0,
			side,
		},
		side,
		&mut texels,
		&mut pixels,
	);
	texels
}

/// Returns the arm in the transfer shader of each loaded material rays can meet, by table slot, and checks the shader
/// holds them all. Rays never meet a primitive that takes over from others at a distance, such as an impostor.
async fn material_arms(resources: &ResourceManager, loaded: &LoadedScene, keys: &[u32]) -> Result<Vec<u32>, String> {
	let mut arms = vec![u32::MAX; MAX_MATERIALS];
	let met = loaded
		.meshes
		.values()
		.flat_map(|(mesh, _)| &mesh.primitives)
		.filter(|primitive| !primitive.lods.takes_over())
		.map(|primitive| primitive.material_index)
		.collect::<HashSet<_>>();
	for (id, slot, _, _) in loaded.materials.iter().filter(|(_, slot, _, _)| met.contains(slot)) {
		let reference: Reference<ResourceVariant> = resources
			.request(id)
			.await
			.map_err(|error| format!("that material '{id}' isn't baked ({error})"))?;
		let variant = reference.resource();
		let key = proxy_transfer_arm_key(
			variant.material.resource().program.identity,
			variant.static_values().flatten().copied(),
		);
		if keys.binary_search(&key).is_err() {
			return Err(format!(
				"that the transfer shader the proxy's bake assembled holds no arm for material '{id}'"
			));
		}
		arms[*slot as usize] = key;
	}
	Ok(arms)
}

/// The `ProxyTransferParameters` struct is one launch's settings, as the transfer shader reads them.
///
/// Its layout matches `ProxyTransferParameters` in `proxies/layouts/proxy_transfer.besl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub(super) struct ProxyTransferParameters {
	pub(super) texel_count: u32,
	pub(super) launch_offset: u32,
	pub(super) width: f32,
	pub(super) reach: f32,
}

/// The `Bake` struct holds the GPU state of one proxy surface bake: the traced scene, the pipeline and the table that
/// sends every hit to its one closest-hit shader, and the buffers the texels' sums are read back from.
struct Bake {
	queue: ghi::QueueHandle,
	command_buffer: ghi::CommandBufferHandle,
	synchronizer: ghi::SynchronizerHandle,
	frame: u64,
	pipelines: PipelineManagerClient,
	pipeline_manager: PipelineManager,
	scene: TracedScene,
	pipeline: PipelineRef,
	table: ghi::ShaderBindingTableHandle,
	/// The pipeline the table was written for and how many hit records it holds.
	written: Option<(ghi::PipelineHandle, usize)>,
	/// Every hit record's group, which is the pipeline's only one. Kept so writes reuse the allocation.
	record_groups: Vec<u32>,
	transfer_set: ghi::DescriptorSetHandle,
	parameters: ghi::BufferHandle<ProxyTransferParameters>,
	color: ghi::BufferHandle<[[f32; 4]]>,
	normal: ghi::BufferHandle<[[f32; 4]]>,
	surface: ghi::BufferHandle<[[f32; 4]]>,
}

impl Bake {
	/// Creates the transfer set and its buffers for `texels`, and requests the pipeline that runs the request's
	/// closest-hit shader.
	#[allow(clippy::too_many_arguments)]
	fn new(
		render: &mut ghi::implementation::Context,
		layouts: &SetLayouts,
		device: &GraphicsDevice,
		pipelines: PipelineManagerClient,
		pipeline_manager: PipelineManager,
		scene: TracedScene,
		request: &ProxySurfaceRequest,
		texels: &[LightmapTexel],
	) -> Self {
		let queue = device.graphics_queue();
		let pipeline = pipelines.request_ray_tracing_pipeline(RayTracingPipelineRequest::new(
			PROXY_TRANSFER_SHADER,
			vec![HitGroupShader {
				shader_id: request.hit_shader.shader.as_str().to_owned(),
				specialization: Vec::new(),
			}],
		));

		let parameters = render.build_buffer::<ProxyTransferParameters>(
			ghi::resources::buffer::Builder::new(ghi::Uses::Storage)
				.name("Proxy Surface Bake Parameters")
				.host_access(ghi::HostAccess::Write)
				.copies(ghi::Copies::PerFrame),
		);
		let texel_buffer = upload(render, "Proxy Surface Bake Texels", texels);
		// Every traced texel's invocation writes its sums, so none starts cleared.
		let sums = |render: &mut ghi::implementation::Context, name| {
			render.build_buffer::<[[f32; 4]]>(
				ghi::resources::buffer::Builder::new(ghi::Uses::Storage)
					.name(name)
					.length(texels.len())
					.host_access(ghi::HostAccess::Read),
			)
		};
		let color = sums(render, "Proxy Surface Bake Color");
		let normal = sums(render, "Proxy Surface Bake Normal");
		let surface = sums(render, "Proxy Surface Bake Surface");
		let transfer_set = layouts.create_set(render, TRANSFER_LAYER, "Proxy Surface Bake", |set| {
			[
				set.buffer("proxy_transfer_parameters", parameters),
				set.buffer("proxy_transfer_texels", texel_buffer),
				set.buffer("proxy_transfer_color", color),
				set.buffer("proxy_transfer_normal", normal),
				set.buffer("proxy_transfer_surface", surface),
			]
		});

		let command_buffer = render.queue(queue).create_command_buffer(Some("Proxy Surface Bake"));
		let synchronizer = render.create_synchronizer(Some("Proxy Surface Bake"), true);
		Self {
			queue,
			command_buffer,
			synchronizer,
			frame: 0,
			pipelines,
			pipeline_manager,
			scene,
			pipeline,
			table: render.create_shader_binding_table(Some("Proxy Surface Bake hit records")),
			written: None,
			record_groups: Vec::new(),
			transfer_set,
			parameters,
			color,
			normal,
			surface,
		}
	}

	/// Runs frames until every bottom level is built and the pipeline compiled, which the pipeline server does while
	/// this yields to it.
	async fn prepare(&mut self, render: &mut ghi::implementation::Context) -> Result<(), String> {
		loop {
			self.run_frame(render, ProxyTransferParameters::default(), None);
			match self.pipelines.get(self.pipeline) {
				PipelineState::Failed => {
					return Err(
						"that the transfer pipeline failed to compile; the shader compilation errors logged before this one name the material"
							.to_string(),
					);
				}
				PipelineState::Ready(_) if self.scene.structures.built() => return Ok(()),
				_ => compio::time::sleep(POLL_INTERVAL).await,
			}
		}
	}

	/// Traces every texel's rays, in launches of at most [`TEXELS_PER_LAUNCH`] texels.
	fn trace(&mut self, render: &mut ghi::implementation::Context, request: &ProxySurfaceRequest, texel_count: u32) {
		let mut launch_offset = 0;
		while launch_offset < texel_count {
			let launches = TEXELS_PER_LAUNCH.min(texel_count - launch_offset);
			let parameters = ProxyTransferParameters {
				texel_count,
				launch_offset,
				width: request.sampling.width,
				reach: request.sampling.reach,
			};
			self.run_frame(render, parameters, Some(launches));
			launch_offset += launches;
		}
	}

	/// Reads back the color, normal, and surface sums of the first `texel_count` texels.
	fn read(&mut self, render: &mut ghi::implementation::Context, texel_count: usize) -> [Vec<[f32; 4]>; 3] {
		[self.color, self.normal, self.surface].map(|buffer| {
			// SAFETY: `run_frame` waited for the GPU after the last launch, so no submitted command uses the buffer,
			// the slice does not outlive the buffer, and the mapping ends before the next command starts.
			#[allow(unsafe_code)]
			let bytes = unsafe { render.map_unsynchronized(buffer).into_bytes() };
			// A backend may round the allocation up past the texels.
			bytemuck::cast_slice::<u8, [f32; 4]>(bytes)[..texel_count].to_vec()
		})
	}

	/// Records one frame: it binds the images that arrived, publishes the pipeline once compiled, places the instances
	/// and builds what the frame's budget allows, writes `parameters`, then traces `launches` texels, if any. Waits
	/// for the GPU to finish.
	fn run_frame(
		&mut self,
		render: &mut ghi::implementation::Context,
		parameters: ProxyTransferParameters,
		launches: Option<u32>,
	) {
		let bump = bumpalo::Bump::new();
		let frame_index = self.frame;
		self.frame += 1;
		let Self {
			queue,
			command_buffer,
			synchronizer,
			pipelines,
			pipeline_manager,
			scene,
			pipeline,
			table,
			written,
			record_groups,
			transfer_set,
			parameters: parameters_buffer,
			..
		} = self;
		render.queue(*queue).execute(
			Some(FrameRequest::new(frame_index, *synchronizer)),
			&[],
			*synchronizer,
			|execution| {
				let frame = execution.frame().expect("the bake requests a frame");
				pipeline_manager.publish(frame);
				let records = scene.admit(frame).len();
				// Every record runs the pipeline's one hit group, whose shader picks the material's arm by itself.
				let hit = pipelines.pipeline(*pipeline).inspect(|&pipeline| {
					if *written != Some((pipeline, records)) {
						record_groups.clear();
						record_groups.resize(records, 0);
						frame.write_shader_binding_table(*table, pipeline, record_groups);
						*written = Some((pipeline, records));
					}
				});
				let structure_work = scene.structures.prepare(frame, &mut scene.traced, &bump);
				let ray_traced_scene = scene.structures.descriptor_set();
				let scene_set = scene.scene_set;
				*frame.map(*parameters_buffer) = parameters;
				execution.record(*command_buffer, |recording| {
					if !structure_work.builds.is_empty() {
						recording.build_bottom_level_acceleration_structures(structure_work.builds);
					}
					recording.build_top_level_acceleration_structure(structure_work.top_level, structure_work.instances);
					if let (Some(pipeline), Some(launches)) = (hit, launches) {
						recording
							.bind_ray_tracing_pipeline(pipeline)
							.bind_descriptor_sets(&[scene_set, ray_traced_scene, *transfer_set])
							.trace_rays(*table, Extent::line(launches));
					}
				});
				[]
			},
		);
		scene.structures.commit(true);
		render.wait();
	}
}
