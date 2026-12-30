/// How [`DebugMeshRenderPass`] reaches the sink's `main` color target.
enum DebugMeshTarget {
	/// Draws directly onto `main` in place (intermediate render target or final swapchain) without extra copies.
	Over(ghi::ImageOrSwapchain),
	/// Fallback when `main` cannot be drawn over in place: copies `main` into a scratch target, draws, then copies out.
	Copy {
		working_color: ghi::BaseImageHandle,
		source_copy: ImageBypassPass,
		output_copy: ImageBypassPass,
	},
	/// Sink has no scene color target to overlay (e.g. a camera-less window).
	None,
}

/// The `DebugMeshRenderPass` struct composites wireframe diagnostic meshes over one sink's current color image.
///
/// Register it through `crate::application::graphics::GraphicsApplication::setup_debug_mesh_render_pass`.
/// Register that setup after tone mapping, all other post-processing, and any
/// overlay it should cover to keep debug colors unchanged and on top. The pass
/// can also run before tone mapping when post-processed, scene-linear debug
/// colors are useful.
pub struct DebugMeshRenderPass {
	pipeline_manager: crate::rendering::PipelineManagerClient,
	depth_pipeline: crate::rendering::PipelineRef,
	overlay_pipeline: crate::rendering::PipelineRef,
	target: DebugMeshTarget,
	depth: Option<ghi::BaseImageHandle>,
}

impl DebugMeshRenderPass {
	const DEPTH_PIPELINE: &'static str = "byte_engine/rendering/debug/depth.pipeline";
	const OVERLAY_PIPELINE: &'static str = "byte_engine/rendering/debug/overlay.pipeline";
	const OVER_FORMATS: [ghi::Formats; 6] = [
		crate::rendering::SCENE_COLOR_FORMAT,
		ghi::Formats::RGBA16F,
		ghi::Formats::BGRAu8,
		ghi::Formats::RGBA8UNORM,
		ghi::Formats::BGRAsRGB,
		ghi::Formats::RGBA8sRGB,
	];

	/// Creates one sink's compositing pass, which draws the debug scene its [`DebugSceneManager`] holds.
	pub fn new(render_pass_builder: &mut RenderPassBuilder<'_>) -> Self {
		let pipeline_manager = render_pass_builder.pipeline_manager().clone();
		let depth = render_pass_builder.try_read_from("depth").map(Into::into);
		let request = |path: &str, format: ghi::Formats| {
			if format == crate::rendering::SCENE_COLOR_FORMAT {
				pipeline_manager.request_pipeline(path)
			} else {
				pipeline_manager.request_pipeline_for_target(path, format)
			}
		};

		let (target, format) = if let Some(main) = render_pass_builder.draw_over_main(&Self::OVER_FORMATS) {
			(DebugMeshTarget::Over(main.into()), main.format())
		} else if let Some(source) = render_pass_builder.try_read_from("main") {
			// Fallback when `main` cannot be rendered onto in place.
			let working_color = render_pass_builder.create_render_target(
				ghi::resources::image::Builder::new(
					crate::rendering::SCENE_COLOR_FORMAT,
					ghi::Uses::RenderTarget | ghi::Uses::Image | ghi::Uses::Storage,
				)
				.name("Debug Mesh Working"),
			);
			let output = render_pass_builder.create_main_render_target(
				ghi::resources::image::Builder::new(crate::rendering::SCENE_COLOR_FORMAT, ghi::Uses::Storage | ghi::Uses::Image)
					.name("Debug Meshes"),
			);
			let working_color_handle = ghi::BaseImageHandle::from(working_color);
			let working_color_target = crate::rendering::render_pass::MainRenderTarget::new(
				working_color_handle.into(),
				crate::rendering::SCENE_COLOR_FORMAT,
			);
			let source_copy = render_pass_builder.bypass_copy(source, working_color_target);
			let output_copy = render_pass_builder.bypass_copy(working_color_handle, output);
			(
				DebugMeshTarget::Copy {
					working_color: working_color_handle,
					source_copy,
					output_copy,
				},
				crate::rendering::SCENE_COLOR_FORMAT,
			)
		} else {
			(DebugMeshTarget::None, crate::rendering::SCENE_COLOR_FORMAT)
		};

		let depth_pipeline = request(Self::DEPTH_PIPELINE, format);
		let overlay_pipeline = request(Self::OVERLAY_PIPELINE, format);

		Self {
			pipeline_manager,
			depth_pipeline,
			overlay_pipeline,
			target,
			depth,
		}
	}

	/// Expands the shared frame scene into sink-specific matrices and separates depth modes.
	fn prepare_draws<'a>(
		&self,
		scene: &mut DebugSceneManager,
		frame: &ghi::implementation::Frame,
		sink: &Sink,
		frame_allocator: &'a bumpalo::Bump,
	) -> (&'a [PreparedDraw], &'a [PreparedDraw]) {
		let cap = scene.mesh(MeshKind::Cap);
		let sides = scene.mesh(MeshKind::Sides);
		let r#box = scene.mesh(MeshKind::Box);
		let line = scene.mesh(MeshKind::Line);
		let ring = scene.mesh(MeshKind::Ring);

		// Debug meshes draw after temporal antialiasing, so they take the view without jitter and stay still.
		let view_projection = sink.view().view_projection();
		let mut depth_draws = bumpalo::collections::Vec::new_in(frame_allocator);
		let mut overlay_draws = bumpalo::collections::Vec::new_in(frame_allocator);
		let mut push_mesh = |debug_mesh: super::DebugMesh| {
			if !super::scene_manager::valid_debug_mesh(debug_mesh) {
				return;
			}
			let target = match debug_mesh.selected_depth_mode() {
				DebugDepthMode::Scene => &mut depth_draws,
				DebugDepthMode::Ignore => &mut overlay_draws,
			};
			let color = debug_mesh.color();
			for_each_shape_instance(debug_mesh.shape(), |kind, model| {
				let mesh = match kind {
					MeshKind::Cap => cap,
					MeshKind::Sides => sides,
					MeshKind::Box => r#box,
					MeshKind::Line => line,
					MeshKind::Ring => ring,
				};
				target.push(PreparedDraw {
					mesh,
					push_constants: DebugPushConstants {
						view_projection_model: (view_projection * model).into(),
						color: [color.r, color.g, color.b, color.a],
					},
				});
			});
		};

		for debug_mesh in scene.debug_meshes(frame.key()) {
			push_mesh(debug_mesh);
		}
		scene.visit_helper_meshes(sink, push_mesh);

		(depth_draws.into_bump_slice(), overlay_draws.into_bump_slice())
	}
}

impl RenderPass<DebugSceneManager> for DebugMeshRenderPass {
	/// Prepares wireframe draws directly onto `main` (or via scratch copies on fallback) while preserving scene depth.
	fn prepare<'a>(
		&mut self,
		scene: &mut DebugSceneManager,
		frame: &mut ghi::implementation::Frame,
		sink: &Sink,
		frame_allocator: &'a bumpalo::Bump,
	) -> Option<RenderPassReturn<'a>> {
		// Debug meshes are the world's, so a sink of another scene, such as a preview, shows none.
		if sink.scene() != crate::rendering::SceneId::WORLD {
			return None;
		}
		if matches!(self.target, DebugMeshTarget::None) {
			return None;
		}
		let (depth_draws, overlay_draws) = self.prepare_draws(scene, frame, sink, frame_allocator);
		let depth_draws = if self.depth.is_some() { depth_draws } else { &[] };
		if depth_draws.is_empty() && overlay_draws.is_empty() {
			return None;
		}

		// `Some(None)`: no draw needs the pipeline. `None`: a draw needs it, but it is still compiling.
		let pipeline = |draws: &[PreparedDraw], reference| {
			if draws.is_empty() {
				Some(None)
			} else {
				self.pipeline_manager.pipeline(reference).map(Some)
			}
		};
		let (Some(depth_pipeline), Some(overlay_pipeline)) = (
			pipeline(depth_draws, self.depth_pipeline),
			pipeline(overlay_draws, self.overlay_pipeline),
		) else {
			return None;
		};
		let (color_target, copies) = match &mut self.target {
			DebugMeshTarget::Over(color) => (*color, None),
			DebugMeshTarget::Copy {
				working_color,
				source_copy,
				output_copy,
			} => (
				ghi::ImageOrSwapchain::Image(*working_color),
				Some((
					source_copy.prepare(frame, sink, frame_allocator)?,
					output_copy.prepare(frame, sink, frame_allocator)?,
				)),
			),
			DebugMeshTarget::None => return None,
		};
		let extent = sink.extent();
		let color_attachment = ghi::AttachmentInformation::color(
			color_target,
			ghi::Layouts::RenderTarget,
			ghi::LoadOp::Load,
			ghi::StoreOp::Store,
		);
		let depth_attachments = self.depth.map(|depth| {
			[
				color_attachment,
				// Load scene depth for testing but never store it: depth-aware debug
				// geometry reads the scene pipeline's `depth` image without modifying it.
				ghi::AttachmentInformation::depth(
					depth,
					ghi::Layouts::RenderTarget,
					ghi::LoadOp::Load,
					ghi::StoreOp::Discard,
				),
			]
		});
		let overlay_attachments = [color_attachment];

		Some(allocate_render_command(frame_allocator, move |command_buffer| {
			command_buffer.region(
				|label| label.write_str("Debug Meshes"),
				|command_buffer| {
					let output_copy = if let Some((source_copy, output_copy)) = copies {
						source_copy(command_buffer);
						Some(output_copy)
					} else {
						None
					};
					// Depth-ignored geometry is recorded last, without the depth attachment, so it also overlays
					// depth-aware diagnostics.
					if let (Some(pipeline), Some(attachments)) = (depth_pipeline, depth_attachments.as_ref()) {
						record_debug_draws(command_buffer, extent, attachments, pipeline, depth_draws);
					}
					if let Some(pipeline) = overlay_pipeline {
						record_debug_draws(command_buffer, extent, &overlay_attachments, pipeline, overlay_draws);
					}
					if let Some(output_copy) = output_copy {
						output_copy(command_buffer);
					}
				},
			);
		}))
	}

	fn bypass<'a>(
		&mut self,
		scene: &mut DebugSceneManager,
		frame: &mut ghi::implementation::Frame,
		_sink: &Sink,
		_frame_allocator: &'a bumpalo::Bump,
	) -> Option<RenderPassReturn<'a>> {
		// Applies this frame's pending retained-mesh changes even when the pass is bypassed.
		scene.debug_meshes(frame.key()).for_each(drop);
		None
	}
}

/// Records one wireframe pass (`depth` or `overlay`) onto `attachments`.
fn record_debug_draws(
	command_buffer: &mut ghi::implementation::CommandBufferRecording,
	extent: utils::Extent,
	attachments: &[ghi::AttachmentInformation],
	pipeline: ghi::PipelineHandle,
	draws: &[PreparedDraw],
) {
	let mut pass = command_buffer.render_pass(extent, attachments);
	let pass_draws: smallvec::SmallVec<[_; 16]> = draws
		.iter()
		.map(|draw| {
			(
				draw.push_constants,
				pass.use_vertex_buffer(draw.mesh.vertices),
				pass.use_index_buffer(ghi::BufferDescriptor::from(draw.mesh.indices).index_type(ghi::DataTypes::U16)),
				draw.mesh.index_count,
			)
		})
		.collect();
	let command_buffer = pass.begin();
	let command_buffer = command_buffer.bind_raster_pipeline(pipeline);
	for (push_constants, vertices, indices, index_count) in pass_draws {
		command_buffer.write_push_constant(0, push_constants);
		command_buffer.bind_vertex_buffers(&[vertices]);
		command_buffer.bind_index_buffer(indices);
		command_buffer.draw_indexed(index_count, 1, 0, 0, 0);
	}
	command_buffer.end_render_pass();
}

/// The debug scene is the feature every sink's [`DebugMeshRenderPass`] draws, so its meshes are adopted once and shown
/// on every sink.
impl RenderFeature for DebugSceneManager {
	type Pass = DebugMeshRenderPass;

	fn name(&self) -> &'static str {
		"debug-meshes"
	}

	fn create_pass(&mut self, builder: &mut RenderPassBuilder) -> DebugMeshRenderPass {
		DebugMeshRenderPass::new(builder)
	}

	fn draws_over(&self) -> bool {
		true
	}

	fn update_with_transforms(&mut self, transforms: &crate::rendering::ShownTransforms) {
		self.update_helpers(transforms);
	}

	fn needs_frame(&mut self) -> bool {
		self.poll_helper_changes()
	}

	fn take_scene_dirty(&mut self) -> crate::rendering::render_pass::SceneDirty {
		if self.take_dirty() {
			crate::rendering::render_pass::SceneDirty::Shallow
		} else {
			crate::rendering::render_pass::SceneDirty::None
		}
	}
}

/// Visits the one to three unit meshes that form a semantic debug shape.
fn for_each_shape_instance(shape: DebugShape, mut visit: impl FnMut(MeshKind, Matrix)) {
	// The outline of the half sphere around `center` on the side `reach` is on, along the rotation's z-axis.
	let cap = |center: Point, rotation: Matrix, radius: f32, reach: f32| {
		model_matrix(center, rotation, Vec3f::new(radius, radius, reach))
	};
	// A +Z unit mesh spans `axis` from `start` once it is centered and stretched along the axis.
	let span = |start: Point, axis: Vector, direction: UnitVector, length: f32, radius: f32| {
		model_matrix(
			start + axis * 0.5,
			orientation_from_direction(direction).into_matrix(),
			Vec3f::new(radius, radius, length * 0.5),
		)
	};
	match shape {
		DebugShape::Sphere { center, radius } => {
			for reach in [radius, -radius] {
				visit(
					MeshKind::Cap,
					cap(center, Orientation::identity().into_matrix(), radius, reach),
				);
			}
		}
		DebugShape::Box {
			center,
			half_extents,
			orientation,
		} => visit(
			MeshKind::Box,
			model_matrix(center, orientation.into_matrix(), half_extents.into_maths()),
		),
		DebugShape::Capsule { start, end, radius } => {
			let axis = end - start;
			// A zero-length capsule is still a well-defined sphere, whichever way it points.
			let (direction, length) = axis.normalize_with_length().unwrap_or((UnitVector::y_axis(), 0.0));
			// One rotation for every part, so that the half circles of the caps meet the sides.
			let rotation = orientation_from_direction(direction).into_matrix();
			visit(MeshKind::Cap, cap(start, rotation, radius, -radius));
			visit(MeshKind::Cap, cap(end, rotation, radius, radius));
			if length > 0.0 {
				visit(MeshKind::Sides, span(start, axis, direction, length, radius));
			}
		}
		DebugShape::Segment { start, end } => {
			let axis = end - start;
			let (direction, length) = axis.normalize_with_length().expect(
				"Debug segment direction is invalid. The most likely cause is that shape expansion ran before message validation.",
			);
			visit(MeshKind::Line, span(start, axis, direction, length, 1.0));
		}
		// The XY unit ring faces +Z, so facing it along the normal lays it in the circle's plane.
		DebugShape::Circle { center, radius, normal } => visit(
			MeshKind::Ring,
			model_matrix(
				center,
				orientation_from_direction(normal).into_matrix(),
				Vec3f::new(radius, radius, 1.0),
			),
		),
	}
}

/// Builds the scale-then-rotate-then-translate matrix used by each unit debug mesh.
fn model_matrix(center: Point, rotation: Matrix, scale: Vec3f) -> Matrix {
	Matrix::from_translation(center.into_maths()) * rotation * Matrix::from_scale(scale)
}

/// The `DebugPushConstants` struct packs one transformed mesh and straight-alpha color for BESL.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct DebugPushConstants {
	view_projection_model: ghi::pod::Mat4f,
	color: [f32; 4],
}

/// The `PreparedDraw` struct keeps one frame-local mesh draw ready for command recording.
#[derive(Clone, Copy)]
struct PreparedDraw {
	mesh: DebugMeshBuffers,
	push_constants: DebugPushConstants,
}

/// `DebugPushConstants` must keep the size the pipeline's push-constant range is created with.
///
/// The debug raster pipeline declares this byte range up front, so a struct that grows past it would be
/// truncated on the way to the shader.
///
/// These are compile-time checks so a layout change fails the build at the definition rather than later
/// in a shader that silently reads the wrong bytes.
const _: () = assert!(std::mem::size_of::<DebugPushConstants>() == 80);

#[cfg(test)]
mod tests {
	use besl::vm::Value;
	use math::Point;
	use maths_rs::Vec4f;

	use super::*;
	use crate::rendering::shaders::shader_vm_test::{IDENTITY_MATRIX, compile, link_program, run_at};

	const DEBUG_VERTEX_BESL: &str = include_str!("../../../assets/rendering/debug/vertex.besl");
	const DEBUG_FRAGMENT_BESL: &str = include_str!("../../../assets/rendering/debug/fragment.besl");

	/// Collects semantic mesh transforms without constructing native GHI resources.
	fn shape_instances(shape: DebugShape) -> Vec<(MeshKind, Matrix)> {
		let mut instances = Vec::new();
		for_each_shape_instance(shape, |mesh, transform| instances.push((mesh, transform)));
		instances
	}

	/// Verifies one local mesh position maps to the expected world-space point.
	fn assert_transformed_point(transform: Matrix, local: [f32; 3], expected: Point) {
		let actual = transform * Vec4f::new(local[0], local[1], local[2], 1.0);
		assert!(
			(actual.x - expected.x()).abs() < 1e-5
				&& (actual.y - expected.y()).abs() < 1e-5
				&& (actual.z - expected.z()).abs() < 1e-5
				&& (actual.w - 1.0).abs() < 1e-5,
			"Debug mesh transform produced {actual:?}, expected {expected:?}. The most likely cause is an incorrect scale, orientation, or center."
		);
	}

	/// Confirms +Z unit meshes span the caller's world-space endpoints after expansion, a capsule's caps close it where
	/// its sides end, and a zero-length capsule has no sides.
	#[test]
	fn capsule_and_segment_cylinders_follow_their_endpoints() {
		let point = Point::new(1.0, 2.0, 3.0);
		let zero_length = shape_instances(DebugShape::Capsule {
			start: point,
			end: point,
			radius: 2.0,
		});
		assert_eq!(
			zero_length.iter().map(|(mesh, _)| *mesh).collect::<Vec<_>>(),
			[MeshKind::Cap, MeshKind::Cap]
		);

		let capsule_start = Point::new(-2.0, 1.0, 3.0);
		let capsule_end = Point::new(4.0, 5.0, -1.0);
		let capsule = shape_instances(DebugShape::Capsule {
			start: capsule_start,
			end: capsule_end,
			radius: 0.75,
		});
		let [(MeshKind::Cap, start_cap), (MeshKind::Cap, end_cap), (MeshKind::Sides, sides)] = capsule[..] else {
			panic!("a capsule is two caps and the sides between them");
		};
		assert_transformed_point(sides, [0.0, 0.0, -1.0], capsule_start);
		assert_transformed_point(sides, [0.0, 0.0, 1.0], capsule_end);
		// The caps bulge away from each other, by the radius.
		let (direction, _) = (capsule_end - capsule_start).normalize_with_length().unwrap();
		assert_transformed_point(start_cap, [0.0, 0.0, 1.0], capsule_start - direction * 0.75);
		assert_transformed_point(end_cap, [0.0, 0.0, 1.0], capsule_end + direction * 0.75);
		// Each side runs from the rim of one cap to the rim of the other.
		for [x, y] in [[1.0, 0.0], [0.0, 1.0]] {
			for (cap, z) in [(start_cap, -1.0), (end_cap, 1.0)] {
				let rim = cap * Vec4f::new(x, y, 0.0, 1.0);
				assert_transformed_point(sides, [x, y, z], Point::new(rim.x, rim.y, rim.z));
			}
		}

		let segment_start = Point::new(2.0, -3.0, 7.0);
		let segment_end = Point::new(-1.0, 6.0, 2.0);
		let circle = shape_instances(DebugShape::Circle {
			center: Point::new(1.0, 2.0, 3.0),
			radius: 0.5,
			normal: math::UnitVector::y_axis(),
		});
		assert_eq!(circle.len(), 1);
		assert_eq!(circle[0].0, MeshKind::Ring);
		// A point on the unit ring's rim lands half a meter from the center, in the horizontal plane.
		let rim = circle[0].1 * Vec4f::new(1.0, 0.0, 0.0, 1.0);
		assert!((rim.y - 2.0).abs() < 1.0e-5 && ((rim.x - 1.0).hypot(rim.z - 3.0) - 0.5).abs() < 1.0e-5);

		let segment = shape_instances(DebugShape::Segment {
			start: segment_start,
			end: segment_end,
		});
		assert_eq!(segment[0].0, MeshKind::Line);
		assert_transformed_point(segment[0].1, [0.0, 0.0, -1.0], segment_start);
		assert_transformed_point(segment[0].1, [0.0, 0.0, 1.0], segment_end);
	}

	/// Executes both checked-in stages through the BESL VM to verify the raster interface and color path.
	#[test]
	fn debug_vertex_and_fragment_vm_preserve_position_and_color() {
		let builtins = besl::Builtins::new();
		let vertex = compile(&link_program(&builtins, DEBUG_VERTEX_BESL, "debug vertex shader"));
		let mut push_constant = vertex.push_constant_buffer();
		push_constant
			.write("view_projection_model", Value::Mat4F(IDENTITY_MATRIX))
			.expect("Failed to seed the debug transform. The most likely cause is a changed push-constant interface.");
		push_constant
			.write("color", Value::Vec4F([0.1, 0.2, 0.3, 0.4]))
			.expect("Failed to seed the debug color. The most likely cause is a changed push-constant interface.");
		let vertex_input = Value::Vec3F([1.0, 2.0, 3.0]);
		let mut descriptors = vertex.bindings();
		descriptors.bind_push_constant(&mut push_constant);
		descriptors.set_input(0, vertex_input);
		run_at(&vertex, &mut descriptors, [0, 0]);
		assert_eq!(descriptors.position(), Some([1.0, 2.0, 3.0, 1.0]));
		assert_eq!(descriptors.output(0), Some(Value::Vec4F([0.1, 0.2, 0.3, 0.4])));

		let fragment = compile(&link_program(&builtins, DEBUG_FRAGMENT_BESL, "debug fragment shader"));
		let fragment_color = Value::Vec4F([0.1, 0.2, 0.3, 0.4]);
		let mut descriptors = fragment.bindings();
		descriptors.set_input(0, fragment_color);
		run_at(&fragment, &mut descriptors, [0, 0]);
		assert_eq!(descriptors.output(0), Some(Value::Vec4F([0.1, 0.2, 0.3, 0.4])));
	}
}

use ghi::{
	submission::command_buffer::{
		BoundPassPipelineLayoutMode as _, BoundRasterizationPipelineMode as _, CommandBufferRecording as _,
		CommonCommandBufferMode as _, RasterizationRenderPassMode as _,
	},
	submission::frame::Frame as _,
};
use math::{Matrix, Orientation, Point, UnitVector, Vector, orientation_from_direction};
use maths_rs::{
	Vec3f,
	mat::{MatScale as _, MatTranslate as _},
};

use super::scene_manager::{DebugMeshBuffers, MeshKind};
use crate::rendering::{
	Sink,
	debug::{DebugDepthMode, DebugSceneManager, DebugShape},
	render_pass::bypass::ImageBypassPass,
	render_pass::{RenderFeature, RenderPass, RenderPassBuilder, RenderPassReturn, allocate_render_command},
};
