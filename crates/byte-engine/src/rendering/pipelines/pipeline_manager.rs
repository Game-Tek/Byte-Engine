use smallvec::SmallVec;

use crate::{
	rendering::{
		ShownTransforms, Sink,
		fields::Fields,
		render_pass::{FrameSchedule, PendingCommands, RenderPassBuilder, SceneBackgroundFrame},
	},
	simulation::time::MediaTime,
};

/// The `PipelineManager` trait connects scene state and resource loading to render work for active sinks.
///
/// Implement this for a scene rendering strategy that needs persistent
/// per-sink resources. Post-processing that only consumes rendered images should
/// implement [`crate::rendering::RenderPass`] instead. Managers using
/// [`crate::rendering::resources::loading`] request resources when scene messages arrive
/// and adopt fully resident loader events before building draws.
pub trait PipelineManager {
	/// Returns the stable name the renderer reports this manager's GPU time under, as `scene.<name>`.
	///
	/// The default is the implementing type's name without its module path.
	fn name(&self) -> &'static str {
		std::any::type_name::<Self>().rsplit("::").next().unwrap_or_default()
	}

	/// Attempts to finish building GPU state that depends on compiled pipeline layouts.
	///
	/// Any one-shot GPU setup work queued onto `pending` is guaranteed to record before the next frame's passes run.
	/// Returns `true` once the manager is ready to update and prepare frames. A manager whose state needs no
	/// deferred layout setup is ready immediately.
	fn try_build(&mut self, _context: &mut ghi::implementation::Context, _pending: &mut PendingCommands) -> bool {
		true
	}

	/// Reports whether the manager has finished building its GPU state.
	fn is_ready(&self) -> bool {
		true
	}

	/// Adopts scene messages and requests resources before new windows are created.
	///
	/// The application calls this after publishing the tick's changes and without borrowing the graphics
	/// context. Start loading here so it can overlap native window and sink setup. Adopt completed resources
	/// later in [`Self::prepare`], where the current frame can use everything that finished in the meantime.
	///
	/// `transforms` places anything the manager starts drawing here: [`ShownTransforms::get`] already shows every
	/// transform published so far.
	fn update(&mut self, _transforms: &ShownTransforms) {}

	/// Adopts loader completions and prepares sink-local render commands for one frame.
	///
	/// `transforms` holds what this frame shows. Move what the manager already draws by
	/// [`ShownTransforms::changed`], and place what it starts drawing with [`ShownTransforms::get`], so it moves with
	/// the cameras and the other managers between simulation steps.
	///
	/// `time` is the frame clock's elapsed time. Drive playback that must follow the display instead of the
	/// simulation rate from it, such as flipbook frames.
	///
	/// Drain loader completions before publishing newly resident resources to
	/// waiting scene instances and building draws.
	///
	/// `alley` runs CPU work that scales with the scene on several lanes, such as with
	/// [`Alley::for_each_mut`](crate::core::execution::alley::Alley::for_each_mut). Record GPU work on the calling thread only.
	///
	/// `background` lends the scene background, which prepares the background of each sink this manager asked one for
	/// with [`RenderPassBuilder::create_scene_background`], and its scene's generated environment; see
	/// [`SceneBackgroundFrame`]. A manager that asked for none ignores it.
	///
	/// `fields` holds the application's vector fields as this frame shows them. A manager whose shaders read fields
	/// resolves their names with [`Fields::slot`] and binds them with [`Fields::write`]; see [`Fields`].
	///
	/// Return one [`FrameSchedule`] per sink that renders this frame, paired with that sink's [`Sink::index`]. A sink
	/// without an entry records nothing, so the renderer clears the targets this manager would have written first.
	fn prepare<'a>(
		&'a mut self,
		frame: &mut ghi::implementation::Frame,
		sinks: &[Sink],
		frame_allocator: &'a bumpalo::Bump,
		transforms: &ShownTransforms,
		alley: &mut crate::core::execution::alley::Alley,
		time: MediaTime,
		background: &mut SceneBackgroundFrame<'_>,
		fields: &Fields,
	) -> SmallVec<[(usize, FrameSchedule<'a>); 16]>;

	/// Replaces the marked entities, which every sink also draws alone into the
	/// [`MARKED_TARGET`](crate::rendering::MARKED_TARGET) mask, so a later pass can outline or tint them.
	///
	/// The default ignores them, for a manager that draws no mask.
	fn mark_entities(&mut self, _entities: &[crate::core::handle::Handle]) {}

	/// Creates the persistent pass state needed by one new render sink.
	fn create_sink(&mut self, sink_id: usize, render_pass_builder: &mut RenderPassBuilder);

	/// Reports whether the manager prepared any in-place motion this frame (such as skinning, vertex displacement, or
	/// particles) that writes nonzero `Velocity` even while all entity transforms stay still.
	fn has_in_place_motion(&self) -> bool {
		false
	}

	/// Adopts pending per-frame updates, resource completions, and queries without recording GPU work, and reports
	/// whether scene state changed or still requires rendering this frame (such as active queries, resource loading,
	/// or unready pipelines).
	///
	/// Count what [`ShownTransforms::changed`] moved in this scene. Nothing else reports it, so a scene whose managers
	/// leave a move out keeps showing its last image.
	///
	/// The default conservatively returns [`crate::rendering::render_pass::SceneDirty::Full`] so custom managers never
	/// reuse stale cached frames.
	fn adopt_and_check_dirty(
		&mut self,
		_frame: &mut ghi::implementation::Frame,
		_sinks: &[Sink],
		_transforms: &ShownTransforms,
		_background: &mut SceneBackgroundFrame<'_>,
		_fields: &Fields,
	) -> crate::rendering::render_pass::SceneDirty {
		crate::rendering::render_pass::SceneDirty::Full
	}

	/// Reports the completed GPU duration of `frame`, the active `frame_budget` (when paced), and a counter duration
	/// reader so managers can pace optional per-frame GPU work (such as shadow redraws) within the frame budget.
	fn record_frame_timing(
		&mut self,
		_frame: u64,
		_gpu_frame: std::time::Duration,
		_frame_budget: Option<std::time::Duration>,
		_counter_duration: &dyn Fn(ghi::CounterHandle) -> Option<std::time::Duration>,
	) {
	}
}
