//! The displacement pass: moves each displaced instance's vertices by its material's BEMX `displacement`, into the
//! instance's own range of the resident vertex streams, after skinning and before anything draws them.
//!
//! The bake assembles one compute shader with an arm per displacing material; see
//! [`super::super::materials::shader_generator::VisibilityShaderGenerator::displacement_program`]. The pipeline manager
//! lists one [`DisplacementDispatch`] per displaced instance each frame in a [`DisplacementFrame`],
//! [`DisplacementPass::upload`] writes them and their chunk table, and [`DisplacementPass::record`] moves them all in
//! one dispatch.

use ghi::context::ContextCreate as _;
use ghi::submission::frame::Frame as _;
use utils::Extent;

use super::super::layout::builders::frame_buffer;
#[cfg(doc)]
use super::super::layout::set_layouts;
use super::super::materials::shader_generator::DISPLACEMENT_WORKGROUP;
use super::GeometryHandles;
use crate::rendering::SetLayout;

/// The chunks in one row of the dispatch grid. Vulkan and DirectX 12 guarantee 65,535 workgroups in each dimension, so
/// the grid wraps its chunks into rows. Matches `DISPLACEMENT_CHUNKS_PER_ROW` in `layouts/displacement.besl`.
pub(crate) const DISPLACEMENT_CHUNKS_PER_ROW: u32 = 32_768;

/// The displaced instances one frame moves. Matches the length of `DisplacementDispatches` in
/// `layouts/displacement.besl`.
pub(crate) const MAX_DISPLACEMENT_INSTANCES: usize = 16_384;

/// The chunks of [`DISPLACEMENT_WORKGROUP`] vertices one frame moves, about 16.7 million vertices. Matches the length of
/// `DisplacementChunks` in `layouts/displacement.besl`.
pub(crate) const MAX_DISPLACEMENT_CHUNKS: usize = 262_144;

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

/// The `DisplacementDispatch` struct names one displaced instance's vertices and its material's arm, for the
/// displacement shader to find through the chunk table.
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
	/// The instance's first chunk, which [`DisplacementFrame::push`] sets; callers leave it zero.
	pub(crate) first_chunk: u32,
}

impl DisplacementDispatch {
	/// The chunks of [`DISPLACEMENT_WORKGROUP`] vertices the instance spans; its last one may be partial.
	fn chunks(&self) -> u32 {
		self.vertex_count.div_ceil(DISPLACEMENT_WORKGROUP)
	}

	/// The chunk after the instance's last one, where the next instance starts.
	fn chunk_end(&self) -> u32 {
		self.first_chunk + self.chunks()
	}
}

/// The `DisplacementFrame` struct lists the frame's displaced instances, each after the previous one's chunks, within
/// what [`DisplacementPass`] holds.
///
/// The pipeline manager clears it at the start of each frame, pushes every displaced instance, and hands it to
/// [`DisplacementPass::upload`]. It keeps its allocation across frames.
#[derive(Default)]
pub(crate) struct DisplacementFrame {
	dispatches: Vec<DisplacementDispatch>,
	/// An instance was refused for capacity, so the error has been logged.
	reported_capacity: bool,
}

impl DisplacementFrame {
	/// Forgets the last frame's instances.
	pub(crate) fn clear(&mut self) {
		self.dispatches.clear();
	}

	/// Lists one displaced instance after the previous one's chunks, setting its `first_chunk`. Returns `false`, and
	/// lists nothing, when it would pass [`MAX_DISPLACEMENT_INSTANCES`] or [`MAX_DISPLACEMENT_CHUNKS`]; the caller then
	/// draws the instance's rest shape.
	pub(crate) fn push(&mut self, dispatch: DisplacementDispatch) -> bool {
		let dispatch = DisplacementDispatch {
			first_chunk: self.chunk_count(),
			..dispatch
		};
		if self.dispatches.len() >= MAX_DISPLACEMENT_INSTANCES || dispatch.chunk_end() as usize > MAX_DISPLACEMENT_CHUNKS {
			if !std::mem::replace(&mut self.reported_capacity, true) {
				log::error!(
					"Visibility displacement capacity exceeded, so some displaced instances keep their rest shape. The most likely cause is a scene with more than {MAX_DISPLACEMENT_INSTANCES} displaced instances, or more than {} displaced vertices. Give fewer instances a displacing material, such as distant foliage, or use coarser meshes for them.",
					MAX_DISPLACEMENT_CHUNKS * DISPLACEMENT_WORKGROUP as usize
				);
			}
			return false;
		}
		self.dispatches.push(dispatch);
		true
	}

	/// The chunks every listed instance spans, which is the size of the frame's dispatch.
	pub(crate) fn chunk_count(&self) -> u32 {
		self.dispatches.last().map_or(0, DisplacementDispatch::chunk_end)
	}

	/// Writes the index of each chunk's instance into `table`, which holds at least [`Self::chunk_count`] entries.
	fn write_chunks(&self, table: &mut [u32]) {
		for (index, dispatch) in self.dispatches.iter().enumerate() {
			table[dispatch.first_chunk as usize..dispatch.chunk_end() as usize].fill(index as u32);
		}
	}
}

/// The `DisplacementPass` struct owns the set the displacement shader reads the frame's instances and writes the
/// resident vertex streams through.
///
/// Create it once, and its set with [`Self::create_set`] when the loader publishes the shader. Each frame, call [`Self::upload`] with the frame's
/// [`DisplacementFrame`], then [`Self::record`] after skinning with its chunk count and the compiled displacement
/// pipeline the loader published.
pub(crate) struct DisplacementPass {
	/// Absent until the displacement shader, which alone takes the set's layer, compiled.
	descriptor_set: Option<ghi::DescriptorSetHandle>,
	dispatch_buffer: ghi::BufferHandle<[DisplacementDispatch; MAX_DISPLACEMENT_INSTANCES]>,
	chunk_buffer: ghi::BufferHandle<[u32; MAX_DISPLACEMENT_CHUNKS]>,
}

impl DisplacementPass {
	/// Creates the frame's instance and chunk buffers. Next, call [`Self::create_set`] once the shader compiled.
	pub(crate) fn new(context: &mut ghi::implementation::Context) -> Self {
		let dispatch_buffer = context.build_buffer(frame_buffer("Visibility Displacement Instances"));
		let chunk_buffer = context.build_buffer(frame_buffer("Visibility Displacement Chunks"));
		Self {
			descriptor_set: None,
			dispatch_buffer,
			chunk_buffer,
		}
	}

	/// Creates the pass's set from `layout`, the compiled shader's layout of [`set_layouts::DISPLACEMENT`], and binds the
	/// pass's buffers and the resident streams of `geometry`, which the pass reads rest vertices from and writes moved
	/// ones into. A later version of the shader keeps the set.
	pub(crate) fn create_set(
		&mut self,
		frame: &mut ghi::implementation::Frame,
		layout: &SetLayout,
		geometry: &GeometryHandles,
	) {
		if self.descriptor_set.is_some() {
			return;
		}
		let descriptor_set = layout.create_set(frame, "Visibility Displacement Compute Set");
		let set = layout.binder(descriptor_set);
		frame.write(&[
			set.buffer("vertex_positions", geometry.vertex_positions),
			set.buffer("vertex_normals", geometry.vertex_normals),
			set.buffer("previous_vertex_deltas", geometry.previous_vertex_deltas),
			set.buffer("displacement_dispatches", self.dispatch_buffer),
			set.buffer("displacement_chunks", self.chunk_buffer),
		]);
		self.descriptor_set = Some(descriptor_set);
	}

	/// Writes `displacement`'s instances and chunk table into this frame's buffers. A frame without displaced vertices
	/// skips the writes.
	pub(crate) fn upload(&self, frame: &mut ghi::implementation::Frame, displacement: &DisplacementFrame) {
		let chunk_count = displacement.chunk_count() as usize;
		if chunk_count == 0 {
			return;
		}
		frame.map(self.dispatch_buffer)[..displacement.dispatches.len()].copy_from_slice(&displacement.dispatches);
		displacement.write_chunks(&mut frame.map(self.chunk_buffer)[..chunk_count]);
	}

	/// Moves every instance [`Self::upload`] wrote this frame in one dispatch of `chunk_count` workgroups, with the scene
	/// set first and the pass's own set second, as the displacement shader takes them.
	pub(crate) fn record(
		&self,
		c: &mut ghi::implementation::CommandBufferRecording,
		scene_set: ghi::DescriptorSetHandle,
		chunk_count: u32,
		pipeline: ghi::PipelineHandle,
	) {
		use ghi::submission::command_buffer::{
			BoundComputePipelineMode as _, BoundPipelineLayoutMode as _, CommonCommandBufferMode as _,
		};

		// No instance is displaced before the pipeline compiled, which is when the set was created.
		let Some(descriptor_set) = self.descriptor_set.filter(|_| chunk_count > 0) else {
			return;
		};
		let c = c.bind_compute_pipeline(pipeline);
		c.bind_descriptor_sets(&[scene_set, descriptor_set]);
		c.write_push_constant(0, chunk_count);
		// Full rows of chunks, then the last row's; the shader skips the chunks past `chunk_count` in it.
		c.dispatch(ghi::DispatchExtent::new(
			Extent::rectangle(
				chunk_count.min(DISPLACEMENT_CHUNKS_PER_ROW) * DISPLACEMENT_WORKGROUP,
				chunk_count.div_ceil(DISPLACEMENT_CHUNKS_PER_ROW),
			),
			Extent::line(DISPLACEMENT_WORKGROUP),
		));
	}
}

#[cfg(test)]
mod tests {
	use super::super::super::layout::set_layouts;
	use super::*;

	#[test]
	fn displacement_host_types_match_besl_layouts() {
		set_layouts::assert_strides(&[
			(set_layouts::DISPLACEMENT, "vertex_positions", std::mem::size_of::<[f32; 3]>()),
			(set_layouts::DISPLACEMENT, "vertex_normals", std::mem::size_of::<[u16; 2]>()),
			(
				set_layouts::DISPLACEMENT,
				"previous_vertex_deltas",
				std::mem::size_of::<ghi::pod::Vec3f16>(),
			),
			(
				set_layouts::DISPLACEMENT,
				"displacement_dispatches",
				std::mem::size_of::<DisplacementDispatch>(),
			),
			(set_layouts::DISPLACEMENT, "displacement_chunks", std::mem::size_of::<u32>()),
		]);
	}

	/// An instance of `vertex_count` vertices whose other fields name it by `instance_index`.
	fn instance(instance_index: u32, vertex_count: u32) -> DisplacementDispatch {
		DisplacementDispatch {
			vertex_count,
			instance_index,
			..DisplacementDispatch::default()
		}
	}

	#[test]
	fn each_instance_takes_the_chunks_after_the_previous_one() {
		let mut frame = DisplacementFrame::default();
		let chunk = DISPLACEMENT_WORKGROUP;
		// A partial chunk, an exact one, an empty instance, and one past a chunk boundary.
		for (index, vertex_count) in [1, chunk, 0, chunk + 1].into_iter().enumerate() {
			assert!(frame.push(instance(index as u32, vertex_count)));
		}
		assert_eq!(frame.chunk_count(), 4);
		let first_chunks: Vec<u32> = frame.dispatches.iter().map(|dispatch| dispatch.first_chunk).collect();
		assert_eq!(first_chunks, [0, 1, 2, 2]);

		let mut table = [u32::MAX; 4];
		frame.write_chunks(&mut table);
		assert_eq!(
			table,
			[0, 1, 3, 3],
			"each chunk names the record of the instance it belongs to"
		);

		frame.clear();
		assert_eq!(frame.chunk_count(), 0);
		assert!(frame.push(instance(9, 1)));
		assert_eq!(frame.dispatches[0].first_chunk, 0, "a new frame starts at the first chunk");
	}

	#[test]
	fn an_instance_past_either_capacity_is_refused() {
		let chunk = DISPLACEMENT_WORKGROUP;
		let mut frame = DisplacementFrame::default();
		assert!(frame.push(instance(0, (MAX_DISPLACEMENT_CHUNKS as u32 - 1) * chunk)));
		assert!(!frame.push(instance(1, chunk + 1)), "two more chunks pass the chunk capacity");
		assert!(frame.push(instance(2, chunk)), "the last chunk still fits");
		assert_eq!(frame.chunk_count() as usize, MAX_DISPLACEMENT_CHUNKS);

		let mut frame = DisplacementFrame::default();
		for index in 0..MAX_DISPLACEMENT_INSTANCES as u32 {
			assert!(frame.push(instance(index, 0)));
		}
		assert!(!frame.push(instance(0, 0)), "one more instance passes the instance capacity");
		assert_eq!(frame.dispatches.len(), MAX_DISPLACEMENT_INSTANCES);
	}
}
