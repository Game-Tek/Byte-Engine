use ghi::context::ContextCreate as _;
use ghi::submission::command_buffer::{
	BoundComputePipelineMode as _, BoundPassPipelineLayoutMode as _, BoundPipelineLayoutMode as _,
	BoundRasterizationPipelineMode as _, CommandBufferRecording, CommonCommandBufferMode as _,
	RasterizationRenderPassMode as _,
};
use ghi::submission::frame::Frame as _;
use resource_management::resources::shading::particle_system::ParticleSystem;
use smallvec::SmallVec;
use utils::Extent;
use utils::hash::HashMap;

use super::emitter::ParticleEmitter;
use super::loader::{LoadedParticleSystem, ParticleSystemLoader};
use super::shader_data::{
	MAX_EMITTERS, MAX_PARTICLE_VIEWS, ParticleDrawPushConstants, ParticleFrameData, ParticleViewData, ShaderParticle,
	ShaderSpawn,
};
use crate::core::messaging::listener::{DefaultListener, Listener as _};
use crate::core::messaging::message::DeleteMessage;
use crate::core::messaging::message_bus::MessageScope;
use crate::core::{factory::CreateMessage, handle::Handle};
use crate::rendering::pipelines::pipeline_manager::PipelineManager;
use crate::rendering::pipelines::visibility::VELOCITY_TARGET;
use crate::rendering::render_pass::{RenderPassBuilder, allocate_render_command};
use crate::rendering::resources::loading::{Event, LoaderClient};
use crate::rendering::scene::adoption::PublishedSets;
use crate::rendering::shaders::set_layout::{PipelineSets, Resource};
use crate::rendering::{PipelineManagerClient, PipelineRef, ShownTransforms, Sink, TargetId, View};
use crate::simulation::space::Transform;
use crate::simulation::time::MediaTime;

/// The longest step one frame simulates, in seconds. A longer hitch slows particles down instead of scattering them.
const LONGEST_STEP: f32 = 0.1;

/// The `ParticleManager` struct runs every particle system the world's emitters use: it loads each `.particles`
/// system once, turns emitters into spawn requests, and records the GPU simulation and draw for every camera.
///
/// Register it after the scene pipeline whose `main` color and `depth` it draws into, through
/// `crate::application::graphics::GraphicsApplication::setup_particles`. Emitters arrive as [`ParticleEmitter`] creations on the world
/// it was built from.
pub struct ParticleManager {
	systems_loader: LoaderClient<ParticleSystemLoader>,
	emitter_listener: DefaultListener<CreateMessage<ParticleEmitter>>,
	deletions_listener: DefaultListener<DeleteMessage>,
	emitters: HashMap<Handle, EmitterState>,
	/// Emitters that do not hold a slot yet, so `assign_slots` skips scanning when every emitter is assigned.
	unassigned_emitters: usize,
	/// Every system an emitter asked for, in request order. Emitters refer to their system by index.
	systems: Vec<SystemEntry>,
	pipeline_manager: PipelineManagerClient,
	prepare_pipeline: PipelineRef,
	/// What particles draw into for each sink, in creation order, which is also each sink's index in the views buffer.
	sink_targets: SmallVec<[SinkTargets; 4]>,
	/// What every system reads, made with the first sink. `None` until a sink exists.
	shared: Option<SharedResources>,
	/// Simulated seconds. Retirement and idleness are measured on this clock, which hitches slow down like particles.
	simulated_time: f64,
	last_frame_time: Option<MediaTime>,
	seed: u32,
	scene_dirty: bool,
	adopted_frame: Option<ghi::FrameKey>,
}

/// The `EmitterState` struct is one live emitter's CPU state.
struct EmitterState {
	model: ghi::pod::Mat4x3f,
	/// Particles spawned per second, or `None` for the system's `spawn.rate`.
	rate: Option<f32>,
	/// Particles spawned once each time the emitter is published, or `None` for the system's `spawn.burst`.
	burst: Option<u32>,
	/// Spawn debt carried between frames, so low rates still emit at the right average.
	fractional_spawn: f32,
	/// Publishes whose burst is not spawned yet.
	pending_bursts: u32,
	/// Index into `ParticleManager::systems`.
	system: u32,
	/// The emitter's slot in its system's pool, once the system has loaded and a slot was free.
	slot: Option<u8>,
	/// Whether the emitter already reported that its system had no free slot.
	reported_full: bool,
}

/// The `SystemEntry` struct is one requested system and how far it got loading.
struct SystemEntry {
	id: String,
	load: SystemLoad,
	/// Live emitters targeting this system, kept in sync with `ParticleManager::emitters`.
	emitters: Vec<Handle>,
}

/// The `SystemLoad` enum is where a requested system is in loading. Emitters of a loading system wait for it; emitters
/// of a failed one draw nothing until an emitter created later requests it again.
enum SystemLoad {
	Loading,
	Ready(Box<SystemPool>),
	Failed,
}

impl SystemEntry {
	/// Returns the system's GPU pool once the system has loaded.
	fn pool(&mut self) -> Option<&mut SystemPool> {
		match &mut self.load {
			SystemLoad::Ready(pool) => Some(pool),
			SystemLoad::Loading | SystemLoad::Failed => None,
		}
	}
}

/// The `SystemPool` struct owns one loaded system's GPU state and emitter slots.
struct SystemPool {
	system: ParticleSystem,
	simulate_pipeline: PipelineRef,
	draw_pipeline: PipelineRef,
	/// The draw that also writes motion, for lit systems.
	motion_draw_pipeline: Option<PipelineRef>,
	/// The pool's descriptor sets as the prepare, simulate, draw, and motion draw pipelines each declare them. Each
	/// pipeline reads the pool's buffers through its own shader's descriptors, so its sets exist once it is published.
	prepare_sets: PublishedSets,
	simulate_sets: PublishedSets,
	/// The draw sets of each sink, by its index in the views buffer: emissive draws read that sink's depth; lit draws
	/// use slot 0 for every sink.
	draw_sets: [PublishedSets; MAX_PARTICLE_VIEWS],
	motion_draw_sets: PublishedSets,
	/// The environment cube the draw sets were made with, for lit systems. A different cube makes them again.
	draw_environment: Option<ghi::BaseImageHandle>,
	/// The flipbook's frames, which the draw samples, for systems with a flipbook.
	flipbook: Option<ghi::BaseImageHandle>,
	frame_data: ghi::BufferHandle<ParticleFrameData>,
	particles: ghi::BufferHandle<[ShaderParticle]>,
	draws: ghi::BufferHandle<[[u32; 4]; 2]>,
	dispatch: ghi::BufferHandle<[[u32; 3]; 1]>,
	/// A particle stores its emitter's slot, so a slot stays taken until its last particle dies.
	slots: [Slot; MAX_EMITTERS],
	/// The buffer half the last simulation wrote.
	side: u32,
	/// Whether the buffers hold no particles worth keeping, so the next simulation starts empty.
	reset: bool,
	/// The simulated time after which no particle can still be alive.
	alive_until: f64,
}

#[derive(Clone, Copy, PartialEq)]
enum Slot {
	Free,
	Emitting,
	/// Released by its emitter; free again at the given simulated time, when its last particle has died.
	Retiring(f64),
}

/// The `SinkTargets` struct holds what particles draw into for one sink, and what its motion starts from.
#[derive(Clone, Copy)]
struct SinkTargets {
	sink_id: usize,
	/// The scene's `main` color and `depth`, which lit particles write.
	attachments: [ghi::AttachmentInformation; 2],
	/// The scene's `depth` as emissive particles attach it: tested, never written, so their fragments can also sample
	/// it through `depth`.
	read_only_depth: ghi::AttachmentInformation,
	/// The scene's `depth`, which soft emissive particles fade against.
	depth: ghi::BaseImageHandle,
	/// The sink's `Velocity` and its identity, which [`Sink::reads`] answers for, when the scene pipeline made one.
	velocity: Option<(TargetId, ghi::AttachmentInformation)>,
	/// The view the sink drew particles with in its last frame, which lit particles' motion starts from.
	previous_view: Option<View>,
}

/// The `SharedResources` struct holds what systems read whichever sink draws them.
#[derive(Clone, Copy)]
struct SharedResources {
	/// One [`ParticleViewData`] per sink, which every draw reads at its sink's index.
	views: ghi::BufferHandle<[ParticleViewData; MAX_PARTICLE_VIEWS]>,
	/// The depth of the first sink particles draw for, the collision view, which `collide` modules bounce off.
	collision_depth: ghi::BaseImageHandle,
	/// A black cube that lights lit particles while the scene background generates no environment.
	no_environment: ghi::BaseImageHandle,
	/// Samples the collision depth, the environment, and flipbook frames, through every mip an image has.
	sampler: ghi::SamplerHandle,
}

/// The `PoolFrame` struct is what one system's commands need in a frame.
#[derive(Clone, Copy)]
struct PoolFrame {
	simulate: ghi::PipelineHandle,
	draw: ghi::PipelineHandle,
	/// The motion draw and its sets, once a lit system's motion pipeline is published.
	motion_draw: Option<(ghi::PipelineHandle, PipelineSets)>,
	prepare_sets: PipelineSets,
	simulate_sets: PipelineSets,
	/// The draw sets of each sink drawing this frame, by its index in the views buffer (lit pools use slot 0).
	draw_sets: [PipelineSets; MAX_PARTICLE_VIEWS],
	draws: ghi::BufferHandle<[[u32; 4]; 2]>,
	dispatch: ghi::BufferHandle<[[u32; 3]; 1]>,
	side: u32,
	/// Opaque systems draw before additive ones, so additive light never lands on what a chip later hides.
	lit: bool,
}

impl ParticleManager {
	/// Requests the shared prepare pipeline and subscribes to the world's emitters. Next, register the manager with
	/// [`crate::rendering::Renderer::add_pipeline_manager`].
	pub(crate) fn new(
		world: &MessageScope,
		pipeline_manager: PipelineManagerClient,
		systems_loader: LoaderClient<ParticleSystemLoader>,
	) -> Self {
		Self {
			systems_loader,
			emitter_listener: world.factory::<ParticleEmitter>().listener(),
			deletions_listener: world.channel::<DeleteMessage>().listener(),
			emitters: HashMap::default(),
			unassigned_emitters: 0,
			systems: Vec::new(),
			prepare_pipeline: pipeline_manager.request_pipeline("byte_engine/rendering/particles/prepare.pipeline"),
			pipeline_manager,
			sink_targets: SmallVec::new(),
			shared: None,
			simulated_time: 0.0,
			last_frame_time: None,
			seed: 0,
			scene_dirty: true,
			adopted_frame: None,
		}
	}

	/// Applies emitter creations, replacements, and deletions published since the last call, returning whether any
	/// emitter changed. A new emitter starts where `transforms` shows its handle.
	fn adopt_messages(&mut self, transforms: &ShownTransforms) -> bool {
		let mut changed = false;
		while let Some(message) = self.emitter_listener.read() {
			changed = true;
			let handle = message.handle();
			let emitter = message.into_data();
			let system = self.system_index(&emitter.system);
			match self.emitters.get_mut(&handle) {
				// A replacement keeps the slot, so particles already in flight keep their emitter.
				Some(state) if state.system == system => {
					state.rate = emitter.rate;
					state.burst = emitter.burst;
					state.pending_bursts += 1;
				}
				// A new emitter, or one that switched systems and gives its old slot back.
				_ => {
					let model = transforms
						.get(handle)
						.map_or_else(math::Matrix::identity, Transform::get_matrix)
						.into();
					if let Some(previous) = self.emitters.remove(&handle) {
						remove_system_emitter(&mut self.systems[previous.system as usize].emitters, handle);
						if previous.slot.is_none() {
							self.unassigned_emitters -= 1;
						}
						release(&mut self.systems, previous, self.simulated_time);
					}
					self.emitters.insert(
						handle,
						EmitterState {
							model,
							rate: emitter.rate,
							burst: emitter.burst,
							fractional_spawn: 0.0,
							pending_bursts: 1,
							system,
							slot: None,
							reported_full: false,
						},
					);
					self.systems[system as usize].emitters.push(handle);
					self.unassigned_emitters += 1;
				}
			}
		}
		while let Some(message) = self.deletions_listener.read() {
			let handle = message.into_handle();
			if let Some(state) = self.emitters.remove(&handle) {
				changed = true;
				remove_system_emitter(&mut self.systems[state.system as usize].emitters, handle);
				if state.slot.is_none() {
					self.unassigned_emitters -= 1;
				}
				release(&mut self.systems, state, self.simulated_time);
			}
		}
		changed
	}

	/// Returns the index of the system `id`, requesting it from the loader the first time an emitter names it, and
	/// again for an emitter that names it after it failed.
	fn system_index(&mut self, id: &str) -> u32 {
		if let Some(index) = self.systems.iter().position(|entry| entry.id == id) {
			let entry = &mut self.systems[index];
			if matches!(entry.load, SystemLoad::Failed) {
				self.systems_loader.request(id.to_string());
				entry.load = SystemLoad::Loading;
			}
			return index as u32;
		}
		self.systems_loader.request(id.to_string());
		self.systems.push(SystemEntry {
			id: id.to_string(),
			load: SystemLoad::Loading,
			emitters: Vec::new(),
		});
		(self.systems.len() - 1) as u32
	}

	/// Creates the GPU pools of systems that finished loading, returning whether any system completed.
	fn adopt_loaded_systems(&mut self, frame: &mut ghi::implementation::Frame) -> bool {
		let mut changed = false;
		while let Some(event) = self.systems_loader.poll() {
			changed = true;
			match event {
				Event::Ready { key, resident } => {
					if let Some(entry) = self.systems.iter_mut().find(|entry| entry.id == key) {
						entry.load = SystemLoad::Ready(Box::new(SystemPool::new(frame, &self.pipeline_manager, resident)));
					}
				}
				Event::Failed { key, error } => {
					if let Some(entry) = self.systems.iter_mut().find(|entry| entry.id == key) {
						entry.load = SystemLoad::Failed;
					}
					log::warn!(
						"Particle system '{key}' is not drawn: {error} The most likely cause is a missing or invalid `.particles` asset."
					);
				}
			}
		}
		changed
	}

	/// Frees slots whose last particle has died, then gives slots to emitters whose system is ready.
	fn assign_slots(&mut self) {
		if self.unassigned_emitters == 0 {
			return;
		}
		for pool in self.systems.iter_mut().filter_map(|entry| entry.pool()) {
			for slot in &mut pool.slots {
				if matches!(*slot, Slot::Retiring(free_at) if free_at <= self.simulated_time) {
					*slot = Slot::Free;
				}
			}
		}
		for state in self.emitters.values_mut().filter(|state| state.slot.is_none()) {
			let entry = &mut self.systems[state.system as usize];
			let Some(pool) = entry.pool() else {
				continue;
			};
			state.slot = pool.slots.iter().position(|slot| *slot == Slot::Free).map(|slot| slot as u8);
			if let Some(slot) = state.slot {
				pool.slots[slot as usize] = Slot::Emitting;
				self.unassigned_emitters -= 1;
			}
			crate::rendering::warn_once(&mut state.reported_full, state.slot.is_none(), || {
				format!(
					"Particle emitter waits for a slot: all {MAX_EMITTERS} emitter slots of '{}' are taken. The most likely cause is that too many of its emitters are alive, or were deleted too recently for their particles to have died.",
					entry.id
				)
			});
		}
	}
}

impl SystemPool {
	/// Creates the buffers of one loaded system and requests its generated pipelines.
	fn new(
		frame: &mut ghi::implementation::Frame,
		pipeline_manager: &PipelineManagerClient,
		LoadedParticleSystem { mut system, flipbook }: LoadedParticleSystem,
	) -> Self {
		system.rate = sanitize_rate(system.rate);
		system.longest_life = sanitize_longest_life(system.longest_life);
		let frame_data = frame.build_buffer(
			ghi::resources::buffer::Builder::new(ghi::Uses::Storage)
				.name("Particle Frame")
				.host_access(ghi::HostAccess::Write)
				.copies(ghi::Copies::PerFrame),
		);
		// Two halves: the simulation reads last frame's particles from one and packs the survivors into the other.
		let particles = frame.build_buffer::<[ShaderParticle]>(
			ghi::resources::buffer::Builder::new(ghi::Uses::Storage)
				.name("Particles")
				.length(system.capacity as usize * 2),
		);
		let draws = frame.build_buffer(
			ghi::resources::buffer::Builder::new(ghi::Uses::Storage | ghi::Uses::Indirect).name("Particle Draws"),
		);
		let dispatch = frame.build_buffer(
			ghi::resources::buffer::Builder::new(ghi::Uses::Storage | ghi::Uses::Indirect).name("Particle Simulation Dispatch"),
		);

		Self {
			simulate_pipeline: pipeline_manager.request_pipeline(&system.simulate_pipeline),
			draw_pipeline: pipeline_manager.request_pipeline(&system.draw_pipeline),
			motion_draw_pipeline: system
				.motion_draw_pipeline
				.as_deref()
				.map(|id| pipeline_manager.request_pipeline(id)),
			system,
			prepare_sets: PublishedSets::default(),
			simulate_sets: PublishedSets::default(),
			draw_sets: Default::default(),
			motion_draw_sets: PublishedSets::default(),
			draw_environment: None,
			flipbook: flipbook.map(|image| frame.intern_image(image).into()),
			frame_data,
			particles,
			draws,
			dispatch,
			slots: [Slot::Free; MAX_EMITTERS],
			side: 0,
			reset: true,
			alive_until: f64::NEG_INFINITY,
		}
	}
}

/// Removes `handle` from a system's emitter list when an emitter is deleted or switches systems.
fn remove_system_emitter(list: &mut Vec<Handle>, handle: Handle) {
	if let Some(position) = list.iter().position(|&existing| existing == handle) {
		list.swap_remove(position);
	}
}

/// Sanitizes an emission rate so non-finite or non-positive values cannot produce `Inf - Inf = NaN` spawn latches.
fn sanitize_rate(rate: f32) -> f32 {
	if rate.is_finite() && rate > 0.0 { rate } else { 0.0 }
}

/// Sanitizes a particle lifetime so `NaN` or infinite lifetimes cannot leak retiring emitter slots forever.
fn sanitize_longest_life(longest_life: f32) -> f32 {
	if longest_life.is_finite() && longest_life > 0.0 {
		longest_life
	} else {
		0.0
	}
}

/// Gives back a removed emitter's slot. Its particles keep the slot until the last of them has died.
fn release(systems: &mut [SystemEntry], state: EmitterState, simulated_time: f64) {
	if let (Some(slot), Some(pool)) = (state.slot, systems[state.system as usize].pool()) {
		let longest_life = sanitize_longest_life(pool.system.longest_life);
		pool.slots[slot as usize] = Slot::Retiring(simulated_time + f64::from(longest_life));
	}
}

/// Returns whether any assigned emitter in `system_emitters` will spawn at least one particle this frame.
fn has_spawning_emitter(
	pool: &SystemPool,
	system_emitters: &[Handle],
	emitters: &HashMap<Handle, EmitterState>,
	delta_time: f32,
) -> bool {
	let delta = if delta_time.is_finite() && delta_time > 0.0 {
		delta_time
	} else {
		0.0
	};
	for &handle in system_emitters {
		let Some(state) = emitters.get(&handle) else {
			continue;
		};
		if state.slot.is_none() {
			continue;
		}
		let burst = state.burst.unwrap_or(pool.system.burst);
		if burst > 0 && state.pending_bursts > 0 {
			return true;
		}
		let rate = sanitize_rate(state.rate.unwrap_or(pool.system.rate));
		let base = if state.fractional_spawn.is_finite() && state.fractional_spawn >= 0.0 {
			state.fractional_spawn
		} else {
			0.0
		};
		if rate > 0.0 && base + rate * delta >= 1.0 {
			return true;
		}
	}
	false
}

/// Advances fractional spawn debt for idle emitters whose accumulated spawn stayed below one particle.
fn advance_idle_emitters(
	pool: &SystemPool,
	system_emitters: &[Handle],
	emitters: &mut HashMap<Handle, EmitterState>,
	delta_time: f32,
) {
	let delta = if delta_time.is_finite() && delta_time > 0.0 {
		delta_time
	} else {
		0.0
	};
	for &handle in system_emitters {
		let Some(state) = emitters.get_mut(&handle) else {
			continue;
		};
		if state.slot.is_none() {
			continue;
		}
		let rate = sanitize_rate(state.rate.unwrap_or(pool.system.rate));
		if rate > 0.0 {
			let base = if state.fractional_spawn.is_finite() && state.fractional_spawn >= 0.0 {
				state.fractional_spawn
			} else {
				0.0
			};
			let next = base + rate * delta;
			state.fractional_spawn = if next.is_finite() {
				next.min(pool.system.capacity as f32)
			} else {
				0.0
			};
		}
	}
}

/// Writes one system's spawn runs and spawning emitters into `data` for a simulation that fills `side`, and returns
/// how many particles were requested.
fn write_frame_data(
	pool: &SystemPool,
	system_emitters: &[Handle],
	emitters: &mut HashMap<Handle, EmitterState>,
	data: &mut ParticleFrameData,
	side: u32,
	delta_time: f32,
	seed: u32,
) -> u32 {
	let capacity = pool.system.capacity;
	let delta = if delta_time.is_finite() && delta_time > 0.0 {
		delta_time
	} else {
		0.0
	};
	let mut spawn_total = 0u32;
	let mut spawn_count = 0usize;
	for &handle in system_emitters {
		let Some(state) = emitters.get_mut(&handle) else {
			continue;
		};
		let Some(slot) = state.slot else {
			continue;
		};
		let rate = sanitize_rate(state.rate.unwrap_or(pool.system.rate));
		let base = if state.fractional_spawn.is_finite() && state.fractional_spawn >= 0.0 {
			state.fractional_spawn
		} else {
			0.0
		};
		let spawn = base + rate * delta;
		let (streamed, remainder) = if spawn.is_finite() && spawn >= 0.0 {
			let floored = spawn.floor();
			let rem = spawn - floored;
			(
				floored.min(capacity as f32) as u32,
				if rem.is_finite() && rem >= 0.0 { rem } else { 0.0 },
			)
		} else {
			(0, 0.0)
		};
		state.fractional_spawn = remainder;
		let burst = state.burst.unwrap_or(pool.system.burst);
		let remaining_capacity = capacity.saturating_sub(spawn_total);
		let count = streamed
			.saturating_add(burst.saturating_mul(std::mem::take(&mut state.pending_bursts)))
			.min(remaining_capacity);
		if count == 0 {
			continue;
		}
		// Only spawning emitters need their transform: live particles never read it again.
		data.emitters[slot as usize] = state.model;
		data.spawns[spawn_count] = ShaderSpawn {
			first: spawn_total,
			emitter: u32::from(slot),
		};
		spawn_count += 1;
		spawn_total = spawn_total.saturating_add(count);
	}

	data.delta_time = delta_time;
	data.seed = seed;
	data.spawn_total = spawn_total;
	data.spawn_count = spawn_count as u32;
	data.side = side;
	data.reset = u32::from(pool.reset);
	data.capacity = pool.system.capacity;
	spawn_total
}

impl PipelineManager for ParticleManager {
	/// Drains world messages every tick, so a window that draws no frames never holds back the world's channels.
	fn update(&mut self, transforms: &ShownTransforms) {
		self.scene_dirty |= self.adopt_messages(transforms);
	}

	fn has_in_place_motion(&self) -> bool {
		!self.emitters.is_empty()
	}

	fn adopt_and_check_dirty(
		&mut self,
		frame: &mut ghi::implementation::Frame,
		_sinks: &[Sink],
		transforms: &ShownTransforms,
		_background: &mut crate::rendering::SceneBackgroundFrame<'_>,
		_fields: &crate::rendering::fields::Fields,
	) -> crate::rendering::render_pass::SceneDirty {
		let mut changed = std::mem::take(&mut self.scene_dirty);
		changed |= self.adopt_messages(transforms);
		for (handle, transform) in transforms.changed() {
			if let Some(state) = self.emitters.get_mut(handle) {
				state.model = transform.get_matrix().into();
				changed = true;
			}
		}
		changed |= self.adopt_loaded_systems(frame);
		self.adopted_frame = Some(frame.key());

		let loading = self
			.systems
			.iter()
			.any(|entry| matches!(entry.load, SystemLoad::Loading));
		let waiting_pipeline =
			!self.emitters.is_empty() && self.pipeline_manager.pipeline(self.prepare_pipeline).is_none();
		if changed || loading || waiting_pipeline {
			crate::rendering::render_pass::SceneDirty::Full
		} else {
			crate::rendering::render_pass::SceneDirty::None
		}
	}

	/// Advances the simulation clock, then records every system's simulation once and its draw for every sink.
	fn prepare<'a>(
		&'a mut self,
		frame: &mut ghi::implementation::Frame,
		sinks: &[Sink],
		frame_allocator: &'a bumpalo::Bump,
		transforms: &ShownTransforms,
		_alley: &mut crate::core::execution::alley::Alley,
		time: MediaTime,
		background: &mut crate::rendering::SceneBackgroundFrame<'_>,
		_fields: &crate::rendering::fields::Fields,
	) -> SmallVec<[(usize, crate::rendering::render_pass::FrameSchedule<'a>); 16]> {
		let mut commands = SmallVec::new();
		if self.adopted_frame.take() != Some(frame.key()) {
			self.adopt_messages(transforms);
			// Emitters move with the meshes and cameras of the frame.
			for (handle, transform) in transforms.changed() {
				if let Some(state) = self.emitters.get_mut(handle) {
					state.model = transform.get_matrix().into();
				}
			}
			self.adopt_loaded_systems(frame);
		}

		let delta_time = self.last_frame_time.map_or(0.0, |last| {
			(time.as_seconds_f32() - last.as_seconds_f32()).clamp(0.0, LONGEST_STEP)
		});
		self.last_frame_time = Some(time);
		self.simulated_time += f64::from(delta_time);
		self.assign_slots();

		let Some(prepare) = self.pipeline_manager.pipeline(self.prepare_pipeline) else {
			return commands;
		};
		if sinks.is_empty() {
			return commands;
		}

		self.seed = self.seed.wrapping_add(1);
		let Some(shared) = self.shared else {
			return commands;
		};
		// Lit particles take the environment the scene background generates, such as the atmosphere's.
		let environment = background
			.environment_maps()
			.map_or(shared.no_environment, |maps| maps.irradiance);
		let collision_depth =
			Resource::combined_image_sampler("depth", shared.collision_depth, shared.sampler, ghi::Layouts::Read);
		let irradiance = Resource::combined_image_sampler("irradiance", environment, shared.sampler, ghi::Layouts::Read);
		let views = Resource::buffer("views", shared.views);
		// Sinks with particle attachments this frame, paired with their view index. The first simulates; particles
		// collide only when it is view 0, whose depth the simulation sets were made with.
		let active_sinks: SmallVec<[(usize, &Sink); MAX_PARTICLE_VIEWS]> = sinks
			.iter()
			.filter_map(|sink| {
				let view_index = self.sink_targets.iter().position(|targets| targets.sink_id == sink.index())?;
				Some((view_index, sink))
			})
			.collect();
		let simulating_view = active_sinks.first().map(|&(view_index, _)| view_index);
		let collision = active_sinks
			.first()
			.filter(|&&(view_index, _)| view_index == 0)
			.map(|&(_, sink)| sink);
		let collision_frame = collision_frame(collision);
		let records = !active_sinks.is_empty();
		// The frame arena holds the active pools; it allocates on the first push, so idle frames allocate nothing.
		let mut pools = bumpalo::collections::Vec::new_in(frame_allocator);
		for entry in &mut self.systems {
			let SystemLoad::Ready(pool) = &mut entry.load else {
				continue;
			};
			let (Some(simulate), Some(draw)) = (
				self.pipeline_manager.pipeline(pool.simulate_pipeline),
				self.pipeline_manager.pipeline(pool.draw_pipeline),
			) else {
				continue;
			};
			// Skip descriptor lookups and mapping the 14 KB frame buffer when nothing is alive and nothing spawns.
			if self.simulated_time > pool.alive_until
				&& !has_spawning_emitter(pool, &entry.emitters, &self.emitters, delta_time)
			{
				advance_idle_emitters(pool, &entry.emitters, &mut self.emitters, delta_time);
				pool.reset = true;
				continue;
			}
			// Each pipeline names the pool's buffers as its own shader declares them.
			let (frame_data, particles, draws, dispatch) = (
				Resource::buffer("frame", pool.frame_data),
				Resource::buffer("particles", pool.particles),
				Resource::buffer("draws", pool.draws),
				Resource::buffer("dispatch", pool.dispatch),
			);
			let lit = pool.system.lit;
			// Pipelines reach only what they read: the depth when the system collides, the environment when it is lit. A
			// binding a pipeline doesn't reach may stay unbound.
			let mut simulate_resources = SmallVec::<[Resource; 4]>::new();
			simulate_resources.extend([frame_data.clone(), particles.clone(), draws.clone()]);
			if pool.system.collides {
				simulate_resources.push(collision_depth.clone());
			}
			// Lit systems read the environment. Emissive systems read the drawing sink's depth, then their flipbook's
			// frames when they have one.
			let lit_resources = [frame_data.clone(), particles.clone(), views.clone(), irradiance.clone()];
			let flipbook = pool
				.flipbook
				.map(|image| Resource::combined_image_sampler("flipbook", image, shared.sampler, ghi::Layouts::Read));
			let emissive_resources = |sink_depth: ghi::BaseImageHandle| -> SmallVec<[Resource; 5]> {
				let depth = Resource::combined_image_sampler("depth", sink_depth, shared.sampler, ghi::Layouts::Read);
				let mut resources = SmallVec::new();
				resources.extend([frame_data.clone(), particles.clone(), views.clone(), depth]);
				if let Some(flipbook) = flipbook.as_ref() {
					resources.push(flipbook.clone());
				}
				resources
			};
			// A new environment needs new sets.
			if lit && pool.draw_environment != Some(environment) {
				pool.draw_environment = Some(environment);
				pool.draw_sets[0] = PublishedSets::default();
				pool.motion_draw_sets = PublishedSets::default();
			}
			// Sinks that read no motion draw without it, so a motion pipeline that isn't published yet holds nothing back.
			let motion_draw = pool.motion_draw_pipeline.and_then(|motion_pipeline| {
				let pipeline = self.pipeline_manager.pipeline(motion_pipeline)?;
				// Lit draws read no sink's depth, so one set serves every sink.
				let sets = pool.motion_draw_sets.get(
					frame,
					&self.pipeline_manager,
					motion_pipeline,
					"Particle Motion Draw Descriptor Set",
					&lit_resources,
				)?;
				Some((pipeline, sets))
			});
			// Every sink drawing this frame needs its draw sets; lit pools share slot 0 across all sinks.
			let mut draw_sets = [PipelineSets::default(); MAX_PARTICLE_VIEWS];
			let drawn = if !records {
				true
			} else if lit {
				pool.draw_sets[0]
					.get(
						frame,
						&self.pipeline_manager,
						pool.draw_pipeline,
						"Particle Draw Descriptor Set",
						&lit_resources,
					)
					.map(|sets| draw_sets[0] = sets)
					.is_some()
			} else {
				active_sinks.iter().all(|&(view_index, _)| {
					let resources = emissive_resources(self.sink_targets[view_index].depth);
					pool.draw_sets[view_index]
						.get(
							frame,
							&self.pipeline_manager,
							pool.draw_pipeline,
							"Particle Draw Descriptor Set",
							&resources,
						)
						.map(|sets| draw_sets[view_index] = sets)
						.is_some()
				})
			};
			let (true, Some(prepare_sets), Some(simulate_sets)) = (
				drawn,
				pool.prepare_sets.get(
					frame,
					&self.pipeline_manager,
					self.prepare_pipeline,
					"Particle Prepare Descriptor Set",
					&[frame_data, draws, dispatch],
				),
				pool.simulate_sets.get(
					frame,
					&self.pipeline_manager,
					pool.simulate_pipeline,
					"Particle Simulate Descriptor Set",
					&simulate_resources,
				),
			) else {
				continue;
			};
			// The simulation reads the half the last one filled and packs survivors into the other.
			let side = pool.side ^ 1;
			let data = frame.map(pool.frame_data);
			(data.world_to_pixel, data.pixel_to_world, data.camera_position) = collision_frame;
			let spawn_total =
				write_frame_data(pool, &entry.emitters, &mut self.emitters, data, side, delta_time, self.seed);
			// New particles keep the system busy until the longest-lived of them dies. With nothing alive and nothing
			// new, the system has no GPU work. Its buffers then hold stale particles, so its next simulation must start
			// from empty.
			if spawn_total > 0 {
				let longest_life = sanitize_longest_life(pool.system.longest_life);
				pool.alive_until = pool.alive_until.max(self.simulated_time + f64::from(longest_life));
			} else if self.simulated_time > pool.alive_until {
				pool.reset = true;
				continue;
			}
			pools.push(PoolFrame {
				simulate,
				draw,
				motion_draw,
				prepare_sets,
				simulate_sets,
				draw_sets,
				draws: pool.draws,
				dispatch: pool.dispatch,
				side,
				lit,
			});
			// A frame that records nothing leaves the live particles in the half they were in.
			if records {
				pool.side = side;
				pool.reset = false;
			}
		}
		if pools.is_empty() {
			return commands;
		}
		pools.sort_by_key(|pool| !pool.lit);
		let pools: &'a [PoolFrame] = pools.into_bump_slice();

		let views = frame.map(shared.views);
		for (view_index, sink) in active_sinks {
			let targets = &mut self.sink_targets[view_index];
			let attachments = targets.attachments;
			let read_only_depth = targets.read_only_depth;
			// Lit particles draw their motion only while an enabled pass reads it.
			let velocity = targets
				.velocity
				.filter(|(id, _)| sink.reads(*id))
				.map(|(_, velocity)| velocity);
			// The first frame a sink draws, and the first after a cut, has no previous view, so its camera stands still.
			let previous_view = targets
				.previous_view
				.filter(|_| sink.history_continues())
				.unwrap_or(sink.view());
			targets.previous_view = Some(sink.view());

			let camera = sink.view().eye();
			let (sun_direction, sun_illuminance) = sink.sun().map_or(
				(
					ghi::pod::Vec4f::new(0.0, 1.0, 0.0, 0.0),
					ghi::pod::Vec4f::new(0.0, 0.0, 0.0, 0.0),
				),
				|sun| {
					(
						ghi::pod::Vec4f::new(sun.direction.x(), sun.direction.y(), sun.direction.z(), 0.0),
						ghi::pod::Vec4f::new(sun.illuminance.x, sun.illuminance.y, sun.illuminance.z, 0.0),
					)
				},
			);
			let render_extent = sink.render_extent();
			views[view_index] = ParticleViewData {
				view_projection: sink.view_projection().into(),
				previous_view_projection: previous_view.view_projection().into(),
				camera_position: ghi::pod::Vec3f::new(camera.x, camera.y, camera.z),
				exposure: sink.exposure_scale(),
				sun_direction,
				sun_illuminance,
				jitter: sink.jitter(),
				extent: [render_extent.width() as f32, render_extent.height() as f32],
				depth_unprojection: sink.view().depth_unprojection().into(),
				_padding: [0.0; 2],
			};
			let push_constants = ParticleDrawPushConstants { view: view_index as u32 };
			// Every sink sees the same particles, so only one simulates them.
			let simulates = simulating_view == Some(view_index);
			let extent = sink.extent();

			let command = allocate_render_command(frame_allocator, move |c| {
				c.region(
					|label| label.write_str("Particles"),
					|c| {
						if simulates {
							// Every prepare pass first, so the simulations that read their results wait on one barrier.
							for pool in pools {
								let c = c.bind_compute_pipeline(prepare);
								c.bind_descriptor_sets(&pool.prepare_sets.handles());
								c.dispatch(ghi::DispatchExtent::new(Extent::line(1), Extent::line(1)));
							}
							for pool in pools {
								let c = c.bind_compute_pipeline(pool.simulate);
								c.bind_descriptor_sets(&pool.simulate_sets.handles());
								c.indirect_dispatch(pool.dispatch, 0);
							}
						}

						// Lit systems draw first and write depth. While the sink's motion is read, those whose motion
						// draw is ready draw in a pass that also writes `Velocity`, and the rest over color and depth
						// alone. Emissive systems then test the depth read-only, which lets them sample it too.
						let moving = |pool: &PoolFrame| pool.motion_draw.filter(|_| velocity.is_some());
						let [color, depth] = attachments;
						if let Some(velocity) = velocity {
							draw_pass(c, extent, &[color, velocity, depth], push_constants, pools, moving);
						}
						draw_pass(c, extent, &attachments, push_constants, pools, |pool| {
							(pool.lit && moving(pool).is_none()).then_some((pool.draw, pool.draw_sets[0]))
						});
						draw_pass(c, extent, &[color, read_only_depth], push_constants, pools, |pool| {
							(!pool.lit).then_some((pool.draw, pool.draw_sets[view_index]))
						});
					},
				);
			});
			commands.push((
				sink.index(),
				crate::rendering::render_pass::FrameSchedule::from_graphics_return(frame_allocator, "Particles", command),
			));
		}
		commands
	}

	/// Records which images particles draw into for a new sink: the scene's `main` color and `depth`, and its `Velocity`
	/// when the scene pipeline made one. The first sink's depth is also what particles collide with.
	fn create_sink(&mut self, sink_id: usize, render_pass_builder: &mut RenderPassBuilder) {
		if self.sink_targets.len() == MAX_PARTICLE_VIEWS {
			log::error!(
				"Particles can't draw for sink {sink_id}. The most likely cause is more than {MAX_PARTICLE_VIEWS} sinks drawing one scene with particles. Draw particles for fewer sinks, or raise `MAX_PARTICLE_VIEWS`."
			);
			return;
		}
		let color = render_pass_builder.render_to("main");
		// Lit particles write depth, so they hide each other; emissive ones only test it, so they hide behind geometry,
		// and soft ones also sample it. The render graph tracks only that the pass writes the image, which covers both.
		let depth: ghi::BaseImageHandle = render_pass_builder.render_to("depth").into();
		let velocity = render_pass_builder.try_render_to(VELOCITY_TARGET).map(|velocity| {
			(
				render_pass_builder.target_id(VELOCITY_TARGET),
				ghi::BaseImageHandle::from(velocity),
			)
		});
		if self.shared.is_none() {
			let (context, pending) = render_pass_builder.context_and_pending();
			// Opaque black faces stand in for the environment until the scene background generates one.
			const FACE: [u8; 4] = [0, 0, 0, u8::MAX];
			let no_environment = crate::rendering::shaders::lookup_textures::create_lookup_texture(
				context,
				pending,
				ghi::resources::image::Builder::new(ghi::Formats::RGBA8UNORM, ghi::Uses::Image)
					.name("Particle Environment Fallback")
					.extent(Extent::square(1))
					.cube_compatible(),
				[FACE; 6].as_flattened(),
			);
			self.shared = Some(SharedResources {
				views: context.build_buffer(
					ghi::resources::buffer::Builder::new(ghi::Uses::Storage)
						.name("Particle Views")
						.host_access(ghi::HostAccess::Write)
						.copies(ghi::Copies::PerFrame),
				),
				collision_depth: depth,
				no_environment: no_environment.into(),
				// Unclamped, so the flipbook's frames filter through their whole mip chain; depth and irradiance have one mip.
				sampler: context
					.build_sampler(ghi::resources::sampler::Builder::new().max_lod(ghi::resources::sampler::UNCLAMPED_MAX_LOD)),
			});
		}
		let attach = |image: ghi::ImageOrSwapchain| {
			ghi::AttachmentInformation::color(image, ghi::Layouts::RenderTarget, ghi::LoadOp::Load, ghi::StoreOp::Store)
		};
		self.sink_targets.push(SinkTargets {
			sink_id,
			attachments: [
				attach(color.into()),
				ghi::AttachmentInformation::depth(
					ghi::ImageOrSwapchain::Image(depth),
					ghi::Layouts::RenderTarget,
					ghi::LoadOp::Load,
					ghi::StoreOp::Store,
				),
			],
			read_only_depth: ghi::AttachmentInformation::depth(
				ghi::ImageOrSwapchain::Image(depth),
				ghi::Layouts::RenderTarget,
				ghi::LoadOp::Load,
				ghi::StoreOp::Discard,
			)
			.read_only(),
			depth,
			velocity: velocity.map(|(id, image)| (id, attach(ghi::ImageOrSwapchain::Image(image)))),
			previous_view: None,
		});
	}
}

/// Records one render pass over `attachments` that draws each pool `draw` picks a pipeline and sets for, and records
/// nothing when it picks none.
fn draw_pass(
	c: &mut impl CommandBufferRecording,
	extent: Extent,
	attachments: &[ghi::AttachmentInformation],
	push_constants: ParticleDrawPushConstants,
	pools: &[PoolFrame],
	draw: impl Fn(&PoolFrame) -> Option<(ghi::PipelineHandle, PipelineSets)>,
) {
	if !pools.iter().any(|pool| draw(pool).is_some()) {
		return;
	}
	let mut pass = c.render_pass(extent, attachments);
	let pass_draws: SmallVec<[_; 8]> = pools
		.iter()
		.filter_map(|pool| {
			let (pipeline, sets) = draw(pool)?;
			let sets = pass.use_set_slice(&sets.handles());
			let draws = pass.use_indirect(pool.draws);
			Some((pipeline, sets, draws, pool.side as usize))
		})
		.collect();
	let render_pass = pass.begin();
	for (pipeline, sets, draws, side) in pass_draws {
		let c = render_pass.bind_raster_pipeline(pipeline);
		c.bind_descriptor_sets(&sets);
		c.write_push_constant(0, push_constants);
		c.draw_indirect(draws, side);
	}
	render_pass.end_render_pass();
}

/// Returns what a simulation needs from `view`, the collision view, to bounce particles off its depth: the matrices
/// between world positions and its pixels, and its eye with `w` set to `1`. Without a collision view this frame, `w`
/// is `0` and particles fly through everything.
fn collision_frame(view: Option<&Sink>) -> (ghi::pod::Mat4f, ghi::pod::Mat4f, ghi::pod::Vec4f) {
	let Some(sink) = view else {
		let identity: ghi::pod::Mat4f = math::Matrix::identity().into();
		return (identity, identity, ghi::pod::Vec4f::new(0.0, 0.0, 0.0, 0.0));
	};
	let view = sink.view();
	let pixel_to_ndc = crate::rendering::lighting::fog::pixel_to_ndc(sink.render_extent());
	let view_projection = view.view_projection();
	let eye = view.eye();
	(
		(math::inverse(pixel_to_ndc) * view_projection).into(),
		(math::inverse(view_projection) * pixel_to_ndc).into(),
		ghi::pod::Vec4f::new(eye.x, eye.y, eye.z, 1.0),
	)
}

#[cfg(test)]
mod tests {
	use super::{sanitize_longest_life, sanitize_rate};

	#[test]
	fn non_finite_and_negative_rates_and_lifetimes_sanitize_to_zero() {
		for bad in [f32::INFINITY, f32::NEG_INFINITY, f32::NAN, -1.0, 0.0] {
			assert_eq!(sanitize_rate(bad), 0.0, "rate {bad}");
			assert_eq!(sanitize_longest_life(bad), 0.0, "life {bad}");
		}
		assert_eq!(sanitize_rate(12.5), 12.5);
		assert_eq!(sanitize_longest_life(3.25), 3.25);
	}
}
