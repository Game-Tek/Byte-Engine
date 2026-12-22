//! Velocity: where each pixel's surface point showed in the previous frame, which temporal passes reproject through.
//!
//! Opaque material evaluation writes the `Velocity` target's surface pixels, and each evaluation mode's background
//! writer the rest, all through the functions of `layouts/velocity.besl`. [`MotionState`] owns what they read across
//! frames: this frame's [`MotionParameters`], and the previous frame's model-to-clip transforms, which its transform
//! store keeps after evaluation. Motion is written while an enabled pass of the sink reads `Velocity`, such as temporal
//! antialiasing or motion blur; see the temporal antialiasing design note.

use ghi::context::ContextCreate as _;
use ghi::submission::frame::Frame as _;
use math::{Matrix, inverse};
use utils::Extent;

use super::{ComputeStage, Pipelines, SinkHistory};
use crate::rendering::pipelines::visibility::layout::set_layouts;
use crate::rendering::shaders::set_layout::SetLayouts;
use crate::rendering::{PipelineManagerClient, Sink, TargetId, View};

/// The transform store pipeline, named as [`Pipelines::request`] takes it.
const MOTION_PIPELINES: [&str; 1] = ["velocity-models"];

/// The name of the target material evaluation writes motion to, which temporal passes read.
pub(crate) const VELOCITY_TARGET: &str = "Velocity";

/// The name of the reactive mask, which the writers of motion clear and blended surfaces raise.
pub(crate) const REACTIVE_TARGET: &str = "Reactive";

/// The `VelocityTargets` struct holds the images the writers of motion write, which temporal passes read by name.
#[derive(Clone, Copy)]
pub(crate) struct VelocityTargets {
	/// Each pixel's motion, named [`VELOCITY_TARGET`]. Temporal passes read depth from `Depth`, which the transparent
	/// phase leaves as the opaque layer's.
	pub(crate) velocity: ghi::BaseImageHandle,
	/// How little temporal passes trust their history at each pixel, named [`REACTIVE_TARGET`].
	pub(crate) reactive: ghi::BaseImageHandle,
	/// The velocity target's identity, which tells whether an enabled pass reads it; see [`Sink::reads`].
	pub(crate) id: TargetId,
}

/// Creates the motion targets for the sink that `render_pass_builder` sets up.
pub(crate) fn create_velocity_targets(
	render_pass_builder: &mut crate::rendering::render_pass::RenderPassBuilder<'_>,
) -> VelocityTargets {
	let uses = ghi::Uses::Storage | ghi::Uses::Image;
	let reactive = render_pass_builder
		.create_render_target(ghi::resources::image::Builder::new(ghi::Formats::R8UNORM, uses).name(REACTIVE_TARGET));
	// Motion in render pixels, the one value no other target holds: temporal passes and motion blur take depth from
	// `Depth`, and nothing reads the previous frame's motion. Lit particles draw their motion into it as a color
	// attachment after material evaluation wrote the scene's.
	let velocity = render_pass_builder.create_render_target(
		ghi::resources::image::Builder::new(ghi::Formats::RG16F, uses | ghi::Uses::RenderTarget).name(VELOCITY_TARGET),
	);
	VelocityTargets {
		velocity: velocity.into(),
		reactive: reactive.into(),
		id: render_pass_builder.target_id(VELOCITY_TARGET),
	}
}

/// The `MotionParameters` struct carries one frame's camera constants for every writer of motion, as
/// `MotionParameters` in `layouts/velocity.besl` declares them.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct MotionParameters {
	pub(crate) current_view_projection: ghi::pod::Mat4f,
	pub(crate) previous_view_projection: ghi::pod::Mat4f,
	pub(crate) background_to_previous_clip: ghi::pod::Mat4f,
	pub(crate) jitter: [f32; 2],
	/// How many slots of the instance table hold records, whose transforms the transform store keeps.
	pub(crate) instance_slots: u32,
	/// `1` when the previous frame's transform store ran, so the previous transforms hold that frame's; `0` makes every
	/// instance stand where it stands now.
	pub(crate) previous_transforms_valid: u32,
	/// `1` while an enabled pass reads `Velocity`; every writer skips its writes otherwise.
	pub(crate) writes_motion: u32,
	_padding: [u32; 3],
}

/// The `MotionState` struct owns what the writers of a sink's motion read across frames, so temporal passes find
/// where each pixel's surface was in the previous frame and motion blur smears it along its motion.
///
/// Material evaluation binds [`Self::parameters`] and [`Self::previous_clip_transforms`]. Each frame, call [`Self::prepare`]
/// before recording, and record the transform store it returns after opaque material evaluation.
pub(super) struct MotionState {
	/// The scene set, then the velocity set.
	descriptor_sets: [ghi::DescriptorSetHandle; 2],
	parameters: ghi::BufferHandle<MotionParameters>,
	previous_clip_transforms: ghi::BufferHandle<[ghi::pod::Mat4f]>,
	/// The velocity target's identity, which the sink reports readers of.
	target: TargetId,
	/// Whether the transform store runs every frame, as variable rate shading needs for its motion, instead of only
	/// while a pass reads `Velocity`.
	stores_every_frame: bool,
	pipelines: Pipelines<1>,
}

impl MotionState {
	/// Returns the transform store's compiled pipeline, or `None` while it is still compiling, which holds the frame back.
	pub(super) fn pipelines(
		&self,
		pipelines: &crate::rendering::pipelines::pipeline_compilation::ComputePipelines<'_>,
	) -> Option<[ghi::PipelineHandle; 1]> {
		self.pipelines.resolve(pipelines)
	}

	/// Creates the parameters and the previous model-to-clip transforms, which `instance_capacity` sizes, and the set the
	/// transform store reads and writes them through, after `scene_descriptor_set`. With `stores_every_frame`, the store
	/// keeps the transforms in every frame, for readers of motion other than `Velocity`'s writers.
	pub(super) fn new(
		context: &mut ghi::implementation::Context,
		layouts: &SetLayouts,
		pipeline_manager: &PipelineManagerClient,
		scene_descriptor_set: ghi::DescriptorSetHandle,
		target: TargetId,
		instance_capacity: u32,
		stores_every_frame: bool,
	) -> Self {
		let parameters = context.build_buffer(super::frame_buffer("Motion Parameters"));
		// Only the GPU writes the previous transforms, so one copy serves every frame: each frame's evaluation reads what
		// the previous frame's transform store left before its own store replaces it.
		let previous_clip_transforms = context.build_buffer::<[ghi::pod::Mat4f]>(
			ghi::resources::buffer::Builder::new(ghi::Uses::Storage)
				.name("Motion Previous Clip Transforms")
				.length(instance_capacity as usize),
		);
		let descriptor_set = layouts.create_set(context, set_layouts::VELOCITY, "Velocity Descriptor Set", |set| {
			[
				set.buffer("motion_parameters", parameters),
				set.buffer("previous_clip_transforms", previous_clip_transforms),
			]
		});
		Self {
			descriptor_sets: [scene_descriptor_set, descriptor_set],
			parameters,
			previous_clip_transforms,
			target,
			stores_every_frame,
			pipelines: Pipelines::request(pipeline_manager, MOTION_PIPELINES),
		}
	}

	/// The frame's camera constants, which every writer of motion binds.
	pub(super) fn parameters(&self) -> ghi::BufferHandle<MotionParameters> {
		self.parameters
	}

	/// The previous frame's model-to-clip transforms, by instance slot, which material evaluation binds.
	pub(super) fn previous_clip_transforms(&self) -> ghi::BufferHandle<[ghi::pod::Mat4f]> {
		self.previous_clip_transforms
	}

	/// Reports whether an enabled pass of `sink` reads the velocity this frame, so motion is written.
	pub(super) fn is_read(&self, sink: &Sink) -> bool {
		sink.reads(self.target)
	}

	/// Reports whether the transform store runs this frame: while an enabled pass reads the velocity, or every frame
	/// when the store was created to.
	pub(super) fn stores(&self, sink: &Sink) -> bool {
		self.stores_every_frame || self.is_read(sink)
	}

	/// Uploads this frame's camera constants and returns the transform store, `transforms`, which is `None` while it
	/// doesn't [store](Self::stores). The constants tell the writers whether an enabled pass reads the velocity. `history` holds the previous frame's view, or is `None` when
	/// there's none, which gives the camera no motion. The transform store keeps the transforms of the first
	/// `instance_slots` records. When the previous frame wrote no motion, its store kept an older frame's, so every
	/// instance counts as still.
	pub(super) fn prepare(
		&self,
		frame: &mut ghi::implementation::Frame,
		sink: &Sink,
		history: Option<SinkHistory>,
		instance_slots: u32,
		transforms: Option<[ghi::PipelineHandle; 1]>,
	) -> Option<ComputeStage<2>> {
		let previous = history.map_or(sink.view(), |history| history.view);
		let previous_transforms_valid =
			history.is_some_and(|history| self.stores_every_frame || history.read_targets.contains(self.target));
		*frame.map(self.parameters) =
			motion_parameters(sink, previous, instance_slots, previous_transforms_valid, self.is_read(sink));
		let [transforms] = transforms?;
		Some(ComputeStage {
			label: "Velocity Transforms",
			pipeline: transforms,
			descriptor_sets: self.descriptor_sets,
			// A scene without records still dispatches one thread, which stores nothing.
			extent: Extent::new(instance_slots.max(1), 1, 1),
			workgroup: Extent::new(64, 1, 1),
		})
	}
}

/// Builds the motion writers' constants for `sink`, whose previous frame rendered from `previous`, without jitter.
/// `previous_transforms_valid` says whether the previous frame stored its transforms, and `writes_motion` whether the writers
/// write this frame.
pub(crate) fn motion_parameters(
	sink: &Sink,
	previous: View,
	instance_slots: u32,
	previous_transforms_valid: bool,
	writes_motion: bool,
) -> MotionParameters {
	MotionParameters {
		current_view_projection: sink.view().view_projection().into(),
		previous_view_projection: previous.view_projection().into(),
		background_to_previous_clip: background_to_previous_clip(sink.jittered_view(), previous).into(),
		jitter: sink.jitter(),
		instance_slots,
		previous_transforms_valid: previous_transforms_valid as u32,
		writes_motion: writes_motion as u32,
		_padding: [0; 3],
	}
}

/// Returns the transform from `current`'s normalized device coordinates at depth 0 to the clip space of `previous`,
/// both with their translation removed, so background directions move only as the camera turns.
fn background_to_previous_clip(current: View, previous: View) -> Matrix {
	let rotation = |view: View| {
		let mut matrix = view.view();
		// The view's last column holds its translation; directions take none.
		for row in 0..3 {
			matrix[row * 4 + 3] = 0.0;
		}
		matrix
	};
	previous.projection() * rotation(previous) * inverse(current.projection() * rotation(current))
}

#[cfg(test)]
mod tests {
	use math::{Degrees, Point};
	use maths_rs::Vec4f;

	use super::*;

	/// A direction maps to where the previous camera shows it, whatever the camera's position.
	#[test]
	fn background_directions_follow_the_turn_and_ignore_the_move() {
		let view = |position: Point, direction: [f32; 3]| {
			View::new_perspective(
				Degrees::new(60.0),
				1.5,
				0.1,
				100.0,
				position,
				math::Vector::new(direction[0], direction[1], direction[2])
					.normalized()
					.unwrap(),
			)
		};
		let previous = view(Point::new(0.0, 0.0, 0.0), [0.0, 0.0, 1.0]);
		let current = view(Point::new(5.0, 1.0, -3.0), [0.2, 0.0, 1.0]);
		let world_direction = [0.3_f32, 0.1, 1.0];
		// Where each camera shows the direction, as a point far along it from that camera.
		let shown = |view: View, eye: [f32; 3]| {
			let far = Vec4f::new(
				eye[0] + world_direction[0] * 1.0e4,
				eye[1] + world_direction[1] * 1.0e4,
				eye[2] + world_direction[2] * 1.0e4,
				1.0,
			);
			let clip = view.view_projection() * far;
			[clip.x / clip.w, clip.y / clip.w]
		};
		let [x, y] = shown(current, [5.0, 1.0, -3.0]);
		let clip = background_to_previous_clip(current, previous) * Vec4f::new(x, y, 0.0, 1.0);
		let expected = shown(previous, [0.0, 0.0, 0.0]);
		assert!((clip.x / clip.w - expected[0]).abs() < 1e-3, "{clip:?} {expected:?}");
		assert!((clip.y / clip.w - expected[1]).abs() < 1e-3, "{clip:?} {expected:?}");
	}
}
