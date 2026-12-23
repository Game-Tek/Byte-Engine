//! Simple scene rendering and adoption of loader-resident meshes.
//!
//! Scene creation messages are adopted during the renderer's `update` phase, so loading overlaps window setup.
//! Loader lanes prepare, place, and transfer meshes, then `prepare` adopts their residency, resolves pending scene
//! instances, and builds draws.
//!
//! Keep this orchestration layer when adapting the example, but replace the
//! loader and store with the future renderer's formats and resident tables.
//! Application task and staging setup lives in
//! `crate::application::graphics::GraphicsApplication::setup_simple_render_pipeline`.

/// The `PipelineManager` struct coordinates Simple scene state with shared loading and renderer-owned storage.
///
/// It owns the world listeners, pending scene instances, resident lookup, instance bookkeeping, and
/// sink-local passes. Loader lanes own mesh preparation, placement, and transfer.
pub struct PipelineManager {
	pub(super) instance_data_buffer: ghi::BufferHandle<[ghi::pod::Mat4x3f; MAX_INSTANCES]>,
	pub(super) camera_data_buffer: ghi::BufferHandle<[CameraShaderData; 8]>,
	pub(super) vertex_positions_buffer: ghi::BufferHandle<[[f32; 3]; super::resource_manager::SIMPLE_VERTEX_CAPACITY]>,
	pub(super) indices_buffer: ghi::BufferHandle<[u32; super::resource_manager::SIMPLE_INDEX_CAPACITY]>,
	pipeline: crate::rendering::PipelineRef,
	pipeline_manager: crate::rendering::PipelineManagerClient,
	loader: SimpleLoaderClient,
	mesh_listener: DefaultListener<CreateMessage<RenderableMesh>>,
	deletions_listener: DefaultListener<DeleteMessage>,
	resident_meshes: HashMap<MeshKey, ResidentSimpleMesh>,
	pending_renderables: Vec<PendingRenderable>,
	/// Live scene instances in draw order, with the matrix composed from each one's shown transform. A slot's index
	/// is its instance-data index.
	instances: StableVec<(ResidentSimpleMesh, ghi::pod::Mat4x3f)>,
	/// The instance slot of each renderable that has one.
	instance_slots: HashMap<Handle, StableVecHandle>,
	sinks: Vec<RenderPass>,
}

/// The number of instances Simple's instance-data buffer holds.
const MAX_INSTANCES: usize = 1024;

/// The `PendingRenderable` struct keeps scene identity separate from one coalesced mesh request.
///
/// Multiple values may point to the same coalesced loader key.
struct PendingRenderable {
	handle: Handle,
	key: MeshKey,
}

/// Groups live instances into frame-allocated draws in slot order.
///
/// A batch ends at a mesh switch or an empty slot, so every draw's instances are contiguous in instance data.
fn instance_batches_in<'a, T>(
	instances: &StableVec<(ResidentSimpleMesh, T)>,
	allocator: &'a bumpalo::Bump,
) -> Vec<InstanceBatch, &'a bumpalo::Bump> {
	let mut batches = Vec::with_capacity_in(instances.len(), allocator);
	let mut current: Option<(ResidentSimpleMesh, InstanceBatch)> = None;
	for slot in 0..instances.slots_len() {
		match (instances.get_slot(slot), &mut current) {
			(Some((mesh, _)), Some((current_mesh, batch))) if mesh == current_mesh => batch.instance_count += 1,
			(Some((mesh, _)), _) => {
				let batch = InstanceBatch {
					base_index: mesh.base_index,
					base_vertex: mesh.base_vertex,
					instance_count: 1,
					index_count: mesh.index_count,
					base_instance: slot,
				};
				batches.extend(current.replace((*mesh, batch)).map(|(_, finished)| finished));
			}
			(None, _) => batches.extend(current.take().map(|(_, finished)| finished)),
		}
	}
	batches.extend(current.map(|(_, finished)| finished));
	batches
}

impl PipelineManager {
	/// Creates the Simple scene, renderer-owned mesh store, and shared async loading client.
	///
	/// The application must already have created the loader, its running lane,
	/// its shared resource store, and the asynchronously driven
	/// pipeline compiler represented by `pipeline_manager`. This constructor subscribes to `world`'s meshes,
	/// deletions, and transforms and queues the Simple pipeline request; it never waits for shader resources or
	/// creates shaders on the render thread. Next, register this value through
	/// [`crate::rendering::Renderer::add_pipeline_manager`].
	pub(crate) fn new(
		context: &mut ghi::implementation::Context,
		world: &MessageScope,
		pipeline_manager: crate::rendering::PipelineManagerClient,
		loader: SimpleLoaderClient,
		resource_store: &SharedSimpleResourceStore,
	) -> Self {
		let camera_data_buffer = context.build_buffer(
			ghi::resources::buffer::Builder::new(ghi::Uses::Storage)
				.name("Camera Data Buffer")
				.host_access(ghi::HostAccess::Write)
				.copies(ghi::Copies::PerFrame),
		);

		let instance_data_buffer = context.build_buffer(
			ghi::resources::buffer::Builder::new(ghi::Uses::Storage)
				.name("Instance Data Buffer")
				.host_access(ghi::HostAccess::Write)
				.copies(ghi::Copies::PerFrame),
		);

		let pipeline = pipeline_manager.request_pipeline("byte_engine/rendering/simple/simple.pipeline");
		let (vertex_positions_buffer, indices_buffer) = {
			let store = resource_store.lock().unwrap_or_else(|error| error.into_inner());
			(store.vertex_positions_buffer, store.indices_buffer)
		};

		Self {
			instance_data_buffer,
			camera_data_buffer,
			vertex_positions_buffer,
			indices_buffer,
			pipeline,
			pipeline_manager,
			loader,
			mesh_listener: world.factory::<RenderableMesh>().listener(),
			deletions_listener: world.channel::<DeleteMessage>().listener(),
			resident_meshes: HashMap::default(),
			pending_renderables: Vec::new(),
			instances: StableVec::new(),
			instance_slots: HashMap::default(),
			sinks: Vec::with_capacity(4),
		}
	}

	/// Requests or reuses a mesh and delays instance creation until GPU upload completion.
	///
	/// Duplicate mesh keys coalesce in the loader while each handle retains
	/// independent pending state. Failed keys retry when scene demand requests them again.
	fn request_mesh(&mut self, handle: Handle, renderable: RenderableMesh) {
		let source = renderable.source().clone();
		let key = source.key();

		// Creation is an upsert that replaces resident or pending geometry for this handle.
		self.remove_mesh_instance(handle);
		self.remove_pending(handle);

		// Instance data lives in frame storage, so even a resident mesh waits for `prepare` to place it.
		if !self.resident_meshes.contains_key(&key) {
			self.loader.request(source);
		}
		self.pending_renderables.push(PendingRenderable { handle, key });
	}

	/// Writes every live instance's matrix into this frame's copy of the instance-data buffer.
	///
	/// Each frame in flight reads its own copy, and a copy last written by an earlier frame misses every change
	/// since. So each frame writes its whole copy instead of only the slots that changed.
	fn write_instance_data(&mut self, frame: &mut ghi::implementation::Frame) {
		let instance_data = frame.map(self.instance_data_buffer);
		for (slot, (_, model)) in self.instances.indexed_iter() {
			instance_data[slot] = *model;
		}
	}

	/// Composes the matrix of every instance whose shown transform changed this frame.
	fn move_instances(&mut self, transforms: &ShownTransforms) {
		for (handle, transform) in transforms.changed() {
			if let Some((_, model)) = self.instance_slots.get(handle).and_then(|slot| self.instances.get_mut(*slot)) {
				*model = transform.get_matrix().into();
			}
		}
	}

	/// Removes a mesh's resident and pending state.
	///
	/// In-flight loader work remains coalesced and may populate the resident cache.
	fn remove_mesh(&mut self, handle: Handle) {
		self.remove_mesh_instance(handle);
		self.remove_pending(handle);
	}

	/// Removes only resident instance state so an upsert can replace it.
	fn remove_mesh_instance(&mut self, handle: Handle) {
		if let Some(slot) = self.instance_slots.remove(&handle) {
			self.instances.remove(slot);
		}
	}

	/// Removes pending scene state for one deleted handle.
	fn remove_pending(&mut self, handle: Handle) {
		if let Some(index) = self.pending_renderables.iter().position(|pending| pending.handle == handle) {
			self.pending_renderables.swap_remove(index);
		}
	}

	/// Creates scene instances whose shared mesh uploads completed at the frame boundary, where their handles are
	/// shown.
	fn resolve_pending_renderables(&mut self, transforms: &ShownTransforms) {
		let mut index = 0usize;
		while index < self.pending_renderables.len() {
			let key = self.pending_renderables[index].key;
			let Some(resident) = self.resident_meshes.get(&key).copied() else {
				index += 1;
				continue;
			};
			// Each resident instance gets one slot; `write_instance_data` uploads its matrix.
			let pending = self.pending_renderables.swap_remove(index);
			let model = transforms
				.get(pending.handle)
				.map_or_else(math::Matrix::identity, Transform::get_matrix)
				.into();
			let slot = self.instances.push((resident, model));
			if slot.index() >= MAX_INSTANCES {
				self.instances.remove(slot);
				log::error!(
					"Simple instance storage is full. The most likely cause is more than 1,024 live renderable instances."
				);
				continue;
			}
			self.instance_slots.insert(pending.handle, slot);
		}
	}
}

impl crate::rendering::pipelines::pipeline_manager::PipelineManager for PipelineManager {
	/// Adopts mesh creation messages so their loads overlap window setup. Instances take their transform once the
	/// mesh is resident, in `prepare`.
	fn update(&mut self, _transforms: &ShownTransforms) {
		while let Some(message) = self.mesh_listener.read() {
			self.request_mesh(message.handle(), message.into_data());
		}
	}

	fn prepare<'a>(
		&'a mut self,
		frame: &mut ghi::implementation::Frame,
		sinks: &[Sink],
		frame_allocator: &'a bumpalo::Bump,
		transforms: &ShownTransforms,
		_alley: &mut crate::core::execution::alley::Alley,
		_time: crate::simulation::time::MediaTime,
		background: &mut crate::rendering::SceneBackgroundFrame<'_>,
		_fields: &crate::rendering::fields::Fields,
	) -> SmallVec<[(usize, RenderPassReturn<'a>); 16]> {
		// Instances move even on frames that draw nothing, so none is left at a stale matrix.
		self.move_instances(transforms);
		while let Some(message) = self.deletions_listener.read() {
			self.remove_mesh(message.into_handle());
		}
		while let Some(event) = self.loader.poll() {
			match event {
				crate::rendering::resources::loading::Event::Ready { key, resident } => {
					self.resident_meshes.insert(key, resident);
				}
				crate::rendering::resources::loading::Event::Failed { key, error } => {
					// Nothing will make the mesh resident, so its renderables stop waiting; creating one again requests it again.
					let waiting = self.pending_renderables.len();
					self.pending_renderables.retain(|pending| pending.key != key);
					let dropped = waiting - self.pending_renderables.len();
					log::error!(
						"Simple mesh '{key}' could not be loaded, so its {dropped} renderables are not drawn. The most likely cause is a missing or invalid mesh asset. Fix the asset, then create the renderables again. {error}"
					);
				}
			}
		}
		let Some(pipeline) = self.pipeline_manager.pipeline(self.pipeline) else {
			return SmallVec::new();
		};
		let Some(layout) = self.pipeline_manager.layout(self.pipeline, super::render_pass::SCENE_LAYER) else {
			return SmallVec::new();
		};
		self.resolve_pending_renderables(transforms);
		self.write_instance_data(frame);
		let instance_batches: &[InstanceBatch] = instance_batches_in(&self.instances, frame_allocator).leak();

		let camera_data_buffer = self.camera_data_buffer;
		let instance_data_buffer = self.instance_data_buffer.into();
		let vertex_positions_buffer = self.vertex_positions_buffer;
		let indices_buffer = self.indices_buffer;
		let mut commands = SmallVec::new();
		for sink_state in &mut self.sinks {
			let Some(sink) = sinks.iter().find(|sink| sink.index() == sink_state.index) else {
				continue;
			};
			let background = background.prepare_background(frame, sink, frame_allocator);
			let command = sink_state.prepare(
				frame,
				&layout,
				sink,
				camera_data_buffer,
				instance_data_buffer,
				vertex_positions_buffer,
				indices_buffer,
				pipeline,
				instance_batches,
				background,
			);
			commands.push((
				sink.index(),
				crate::rendering::render_pass::allocate_render_command(frame_allocator, command),
			));
		}
		commands
	}

	fn create_sink(&mut self, sink_id: usize, render_pass_builder: &mut RenderPassBuilder) {
		let main = render_pass_builder.create_render_target(
			ghi::resources::image::Builder::new(
				crate::rendering::SCENE_COLOR_FORMAT,
				ghi::Uses::RenderTarget | ghi::Uses::Image | ghi::Uses::Storage,
			)
			.name("main"),
		);

		let depth = render_pass_builder.create_render_target(
			ghi::resources::image::Builder::new(ghi::Formats::Depth32, ghi::Uses::RenderTarget | ghi::Uses::Image)
				.name("depth")
				.optimized_clear_value(ghi::ClearValue::Depth(0.0)),
		);

		render_pass_builder.create_scene_background(crate::rendering::render_pass::SceneBackgroundTargets {
			color: main.into(),
			depth: depth.into(),
			coarse_depth: None,
		});
		self.sinks.push(RenderPass::new(sink_id, [main.into(), depth.into()]))
	}
}

use ghi::{context::ContextCreate as _, submission::frame::Frame as _};
use smallvec::SmallVec;
use utils::{StableVec, StableVecHandle, hash::HashMap};

use crate::{
	core::{
		factory::CreateMessage,
		handle::Handle,
		messaging::listener::{DefaultListener, Listener as _},
		messaging::message::DeleteMessage,
		messaging::message_bus::MessageScope,
	},
	rendering::{
		RenderableMesh, ShownTransforms, Sink,
		pipelines::simple::{
			CameraShaderData, RenderPass,
			render_pass::InstanceBatch,
			resource_manager::{ResidentSimpleMesh, SharedSimpleResourceStore, SimpleLoaderClient},
		},
		render_pass::{RenderPassBuilder, RenderPassReturn},
		scene::renderable::mesh::MeshKey,
	},
	simulation::space::Transform,
};

#[cfg(test)]
mod tests {
	use utils::StableVec;

	use super::{ResidentSimpleMesh, instance_batches_in};

	fn mesh(base_vertex: usize, base_index: usize, index_count: usize) -> ResidentSimpleMesh {
		ResidentSimpleMesh {
			index_count,
			base_vertex,
			base_index,
		}
	}

	#[test]
	fn batches_split_at_mesh_switches_and_holes() {
		let first_mesh = mesh(0, 0, 30);
		let second_mesh = mesh(10, 30, 60);
		let mut instances = StableVec::new();
		instances.push((first_mesh, "first"));
		let removed = instances.push((first_mesh, "removed"));
		instances.push((second_mesh, "second-a"));
		instances.push((second_mesh, "second-b"));
		instances.push((first_mesh, "last"));
		instances.remove(removed);
		let allocator = bumpalo::Bump::new();

		let batches = instance_batches_in(&instances, &allocator);

		assert_eq!(batches.len(), 3);
		assert_eq!((batches[0].index_count, batches[0].base_instance), (30, 0));
		assert_eq!((batches[1].index_count, batches[1].instance_count), (60, 2));
		assert_eq!((batches[1].base_vertex, batches[1].base_index), (10, 30));
		assert_eq!((batches[2].index_count, batches[2].base_instance), (30, 4));
	}

	use besl::vm::{Place, Value};

	use crate::rendering::shaders::shader_vm_test::{IDENTITY_MATRIX, asset_source, compile, link_program, run_at};

	const SIMPLE_FRAGMENT_BESL: &str =
		include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/assets/rendering/simple/fragment.besl"));

	fn assert_vec4_close(actual: [f32; 4], expected: [f32; 4]) {
		for (actual, expected) in actual.into_iter().zip(expected) {
			assert!((actual - expected).abs() < 0.0001, "Expected {expected}, found {actual}");
		}
	}

	/// Executes the production simple fragment shader for one instance and object-space position.
	fn run_fragment(instance_index: u32, local_position: [f32; 3]) -> [f32; 4] {
		let builtins = besl::Builtins::new();
		let program = compile(&link_program(&builtins, SIMPLE_FRAGMENT_BESL, "Simple fragment shader"));

		let instance = Value::U32(instance_index);

		let position = Value::Vec3F(local_position);

		let mut descriptors = program.bindings();

		descriptors.set_input(0, instance);

		descriptors.set_input(1, position);

		run_at(&program, &mut descriptors, [0, 0]);

		let Some(Value::Vec4F(color)) = descriptors.output(0) else {
			panic!("Expected vec4 fragment output")
		};

		color
	}

	/// Verifies the production vertex program applies indexed transforms through the camera its push constant names,
	/// and preserves its varyings.
	#[test]
	fn simple_vertex_besl_vm_transforms_and_forwards_inputs() {
		let builtins = besl::Builtins::new();
		let linked = link_program(&builtins, &asset_source("simple/vertex.besl"), "Simple vertex shader");
		let program = compile(&linked);

		let mut cameras = program.buffer("cameras");

		let mut instances = program.buffer("instances");

		cameras
			.write(Place::from(0).member("view_projection"), Value::Mat4F(IDENTITY_MATRIX))
			.expect("Failed to seed camera matrix. The most likely cause is a struct buffer layout mismatch.");
		// The drawn sink's camera moves positions 100 meters along x, its column-major translation, so a read of another
		// sink's camera shows.
		let mut moved = IDENTITY_MATRIX;
		moved[12] = 100.0;
		cameras
			.write(Place::from(1).member("view_projection"), Value::Mat4F(moved))
			.expect("Failed to seed camera matrix. The most likely cause is a struct buffer layout mismatch.");
		let mut push_constant = program.push_constant_buffer();
		push_constant
			.write("camera", Value::U32(1))
			.expect("Failed to select the camera. The most likely cause is a push constant layout mismatch.");

		instances
			.write(
				3,
				Value::Mat4x3F([1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 10.0, 20.0, 30.0]),
			)
			.expect("Failed to seed instance transform. The most likely cause is a compact transform buffer layout mismatch.");

		let input_position = Value::Vec3F([1.0, 2.0, 3.0]);

		let input_instance = 3;

		let mut descriptors = program.bindings();

		descriptors.bind_buffer("cameras", &mut cameras);

		descriptors.bind_buffer("instances", &mut instances);

		descriptors.bind_push_constant(&mut push_constant);

		descriptors.set_input(0, input_position);

		descriptors.set_instance_index(input_instance);

		run_at(&program, &mut descriptors, [0, 0]);

		assert_eq!(descriptors.position(), Some([111.0, 22.0, 33.0, 1.0]));
		assert_eq!(descriptors.output(0), Some(Value::U32(3)));
		assert_eq!(descriptors.output(1), Some(Value::Vec3F([1.0, 2.0, 3.0])));
	}

	/// Verifies palette selection, grid blending, and wrapped instance indices in the VM.
	#[test]
	fn simple_fragment_besl_vm_produces_palette_and_grid_colors() {
		assert_vec4_close(run_fragment(0, [0.125; 3]), [0.9, 0.2, 0.2, 1.0]);

		assert_vec4_close(run_fragment(0, [0.0; 3]), [0.945, 0.56, 0.56, 1.0]);

		assert_vec4_close(run_fragment(8, [0.125; 3]), [0.9, 0.2, 0.2, 1.0]);
	}
}
