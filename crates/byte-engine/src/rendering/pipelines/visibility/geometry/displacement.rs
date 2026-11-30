//! The displacement pass: moves each displaced instance's vertices by its material's BEMX `displacement`, into the
//! instance's own range of the resident vertex streams, after skinning and before anything draws them.
//!
//! The bake assembles one compute shader with an arm per displacing material; see
//! [`super::super::materials::shader_generator::VisibilityShaderGenerator::displacement_program`]. The pipeline manager lists one
//! [`DisplacementDispatch`] per displaced instance each frame, and [`DisplacementPass::record`] runs them.

use utils::Extent;

use super::GeometryHandles;
use super::super::layout::set_layouts;
use super::super::materials::shader_generator::DISPLACEMENT_WORKGROUP;

/// The `DisplacementPrevious` enum says where a displaced vertex's previous position comes from, which the velocity
/// stage reads to measure how far the vertex moved.
#[repr(u32)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum DisplacementPrevious {
	/// Skinning kept it this frame, before it posed the instance's range.
	FromSkinning = 0,
	/// The instance's range still holds the position the last frame moved the vertex to.
	FromRange = 1,
	/// The instance's first displaced frame, whose range holds nothing yet: the vertex didn't move.
	IsCurrent = 2,
}

/// The `DisplacementDispatch` struct names one displaced instance's vertices and its material's arm; it is also the
/// displacement shader's push constant.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct DisplacementDispatch {
	/// The first rest vertex: the instance's drawn level, or its own range when skinning posed it there.
	pub(crate) source_vertex_base: u32,
	/// The first vertex of the instance's own range, which every later stage reads.
	pub(crate) destination_vertex_base: u32,
	pub(crate) vertex_count: u32,
	/// The instance's record, which holds its model and its material.
	pub(crate) instance_index: u32,
	/// The material's key in the displacement shader; see [`super::super::materials::shader_generator::displacement_arm_key`].
	pub(crate) displacement_arm: u32,
	/// A [`DisplacementPrevious`].
	pub(crate) previous: u32,
}

/// The `DisplacementPass` struct owns the set the displacement shader writes the resident vertex streams through.
///
/// Create it once with the pipeline's geometry, then call [`Self::record`] after skinning with the frame's dispatches
/// and the compiled displacement pipeline the loader published.
pub(crate) struct DisplacementPass {
	descriptor_set: ghi::DescriptorSetHandle,
}

impl DisplacementPass {
	/// Binds the resident streams the pass reads rest vertices from and writes moved ones into.
	pub(crate) fn new(context: &mut ghi::implementation::Context, geometry: &GeometryHandles) -> Self {
		let descriptor_set = set_layouts::create_set(
			context,
			set_layouts::DISPLACEMENT,
			"Visibility Displacement Compute Set",
			|set| {
				[
					set.buffer("vertex_positions", geometry.vertex_positions),
					set.buffer("vertex_normals", geometry.vertex_normals),
					set.buffer("previous_vertex_positions", geometry.previous_vertex_positions),
				]
			},
		);
		Self { descriptor_set }
	}

	/// Dispatches one workgroup grid per displaced instance, with the scene set first and the pass's own set second, as
	/// the displacement shader takes them.
	pub(crate) fn record(
		&self,
		c: &mut ghi::implementation::CommandBufferRecording,
		scene_set: ghi::DescriptorSetHandle,
		dispatches: &[DisplacementDispatch],
		pipeline: ghi::PipelineHandle,
	) {
		use ghi::submission::command_buffer::{BoundComputePipelineMode as _, BoundPipelineLayoutMode as _, CommonCommandBufferMode as _};

		if dispatches.is_empty() {
			return;
		}
		let c = c.bind_compute_pipeline(pipeline);
		c.bind_descriptor_sets(&[scene_set, self.descriptor_set]);
		for dispatch in dispatches.iter().filter(|dispatch| dispatch.vertex_count != 0) {
			c.write_push_constant(0, *dispatch);
			c.dispatch(ghi::DispatchExtent::new(
				Extent::line(dispatch.vertex_count),
				Extent::line(DISPLACEMENT_WORKGROUP),
			));
		}
	}
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn displacement_host_types_match_besl_layouts() {
		set_layouts::assert_strides(&[
			(set_layouts::DISPLACEMENT, "vertex_positions", std::mem::size_of::<[f32; 3]>()),
			(set_layouts::DISPLACEMENT, "vertex_normals", std::mem::size_of::<[u16; 2]>()),
			(
				set_layouts::DISPLACEMENT,
				"previous_vertex_positions",
				std::mem::size_of::<[f32; 3]>(),
			),
		]);
		assert_eq!(std::mem::size_of::<DisplacementDispatch>(), 24);
	}
}
