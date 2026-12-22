//! Reusable construction for BESL tile render passes that bind their resources and outputs by name.
//!
//! A tile shader writes its results as `output` declarations. Where the platform runs tile functions, the pass records
//! a tile pass whose color attachments are the outputs, so they need render-target usage and stay losslessly
//! compressed. Elsewhere the shader was baked as a compute shader and the outputs are storage images. Create each output
//! with [`output_uses`] among its uses, and the pass records whichever form the shader was baked to.

use std::borrow::Cow;

use ghi::submission::command_buffer::{
	BoundPipelineLayoutMode as _, BoundTilePipelineMode as _, CommandBufferRecording as _,
};
use utils::Extent;

use super::{
	RenderPassReturn,
	simple_compute::{SimplePass, SimplePipeline, prepare_pass, record_compute},
};
use crate::rendering::Sink;
use crate::rendering::pipelines::pipeline_compilation::{NativeTile, TilePipelineRequest};
pub use crate::rendering::shaders::set_layout::Resource;
use crate::rendering::shaders::set_layout::{PipelineSets, create_sets};

/// The most outputs a tile shader writes, the color attachments of one render pass.
const MAX_OUTPUTS: usize = resource_management::resources::shading::material::TileInterface::MAX_OUTPUTS;

/// Returns the uses a tile pass's output needs on `context`: render-target usage where the pass runs as a tile
/// function, and storage usage where it runs as a compute shader.
///
/// Add them to every image a tile pass writes, next to the uses later passes need, such as [`ghi::Uses::Image`] to
/// sample it.
pub fn output_uses(context: &impl ghi::context::Context) -> ghi::Uses {
	if context.supports_tile_functions() {
		ghi::Uses::RenderTarget
	} else {
		ghi::Uses::Storage
	}
}

/// The `Output` struct binds an image to one `output` declaration of a tile shader, by its BESL name.
#[derive(Clone, Copy)]
pub struct Output {
	name: &'static str,
	target: ghi::ImageOrSwapchain,
}

impl Output {
	/// Binds `target` to the output named `name`. Create it with [`output_uses`] among its uses.
	pub fn new(name: &'static str, target: impl Into<ghi::ImageOrSwapchain>) -> Self {
		Self {
			name,
			target: target.into(),
		}
	}
}

/// Marker for [`Pipeline`] tile pipelines.
#[doc(hidden)]
#[derive(Clone)]
pub enum Tile {}

/// Reusable tile pipeline state shared across sink-specific retained resource sets.
pub type Pipeline = SimplePipeline<Tile>;

impl Pipeline {
	/// Requests the baked tile pipeline `pipeline_id`, whose commands record under `label`, for passes that bind outputs
	/// of `outputs` formats in the shader's location order, and defers descriptor adoption until compilation is
	/// published.
	pub fn compile(
		pipeline_manager: &crate::rendering::PipelineManagerClient,
		label: impl Into<Cow<'static, str>>,
		pipeline_id: &str,
		outputs: &[ghi::Formats],
	) -> Self {
		let pipeline_manager = pipeline_manager.clone();
		let reference = pipeline_manager.request_tile_pipeline(TilePipelineRequest::new(pipeline_id, outputs.to_vec()));
		Self::new(pipeline_manager, reference, label)
	}

	/// Freezes the named resources and outputs for one sink.
	///
	/// The pass validates them against the pipeline's descriptor set layouts and outputs once the pipeline is
	/// published, in [`Pass::ready`], and logs an error there when they do not match.
	pub fn bind(
		&self,
		descriptor_set_name: impl Into<Cow<'static, str>>,
		resources: &[Resource],
		outputs: &[Output],
	) -> Pass {
		self.bind_with(descriptor_set_name, resources, outputs.to_vec())
	}
}

/// One sink's validated tile pipeline, descriptor sets, and outputs.
pub type Pass = SimplePass<ReadyPass, Vec<Output>>;

impl Pass {
	/// Adopts a published pipeline and creates this sink's descriptor sets once, one per layout the shader uses.
	pub fn ready(&mut self, frame: &mut ghi::implementation::Frame) -> Option<ReadyPass> {
		self.adoption.get(&self.pipeline_manager, self.pipeline, &self.label, || {
			// Borrow the reflected layouts under one read view instead of copying them.
			let pipelines = self.pipeline_manager.compute_pipelines();
			let compiled = pipelines.tile(self.pipeline).expect(
				"Published tile pipeline metadata is missing. The most likely cause is that a compute or raster pipeline was supplied to a tile pass.",
			);
			adopt(frame, compiled, &self.descriptor_set_name, &self.resources, &self.extra)
		})
	}

	/// Allocates a frame command that records this tile pass over the sink extent.
	pub fn prepare<'a>(
		&mut self,
		frame: &mut ghi::implementation::Frame,
		sink: &Sink,
		frame_allocator: &'a bumpalo::Bump,
	) -> Option<RenderPassReturn<'a>> {
		let pass = self.ready(frame);
		prepare_pass(pass, &self.label, sink, frame_allocator, ReadyPass::record)
	}
}

/// Orders the bound `outputs` by location and creates the descriptor sets of `resources`, with the outputs among them
/// where the shader runs as compute.
fn adopt(
	frame: &mut ghi::implementation::Frame,
	compiled: &crate::rendering::pipelines::pipeline_compilation::TilePipeline,
	descriptor_set_name: &str,
	resources: &[Resource],
	bound_outputs: &[Output],
) -> Result<ReadyPass, String> {
	let mut outputs = [None; MAX_OUTPUTS];
	for (index, output) in compiled.interface.outputs.iter().enumerate() {
		let bound = bound_outputs.iter().find(|bound| bound.name == output.name).ok_or_else(|| {
			format!(
				"Missing an image for output `{}`. The most likely cause is an output the shader declares that the pass doesn't bind. Bind an image to it with `simple_tile::Output::new`.",
				output.name
			)
		})?;
		outputs[index] = Some(bound.target);
	}
	if let Some(extra) = bound_outputs
		.iter()
		.find(|bound| !compiled.interface.outputs.iter().any(|output| output.name == bound.name))
	{
		return Err(format!(
			"The pass binds output `{}`, which the shader doesn't declare. The most likely cause is a renamed or removed `output` declaration. Bind only the outputs the shader declares.",
			extra.name
		));
	}

	let descriptor_sets = match compiled.native {
		NativeTile::TileFunction => create_sets(frame, descriptor_set_name, &compiled.sets, resources)?,
		// The compute form takes its outputs as storage images, bound by the outputs' names.
		NativeTile::Compute { .. } => {
			let mut resources = resources.to_vec();
			resources.extend(bound_outputs.iter().map(|output| Resource::image(output.name, output.target)));
			create_sets(frame, descriptor_set_name, &compiled.sets, &resources)?
		}
	};
	Ok(ReadyPass {
		pipeline: compiled.handle,
		descriptor_sets,
		tile: compiled.interface.size,
		native: compiled.native,
		outputs,
	})
}

/// The `ReadyPass` struct provides immutable recording state after pipeline publication.
#[derive(Clone, Copy)]
pub struct ReadyPass {
	pipeline: ghi::PipelineHandle,
	descriptor_sets: PipelineSets,
	/// Pixels along each edge of the shader's tile.
	tile: u32,
	native: NativeTile,
	/// The outputs in location order, filled from the front.
	outputs: [Option<ghi::ImageOrSwapchain>; MAX_OUTPUTS],
}

impl ReadyPass {
	/// Records this pass over `extent`, the extent of its outputs, without allocating a render-command closure.
	///
	/// A tile shader writes every pixel of its outputs, so their earlier contents are discarded.
	pub fn record(&self, command_buffer: &mut ghi::implementation::CommandBufferRecording, extent: Extent) {
		self.record_with_constant(command_buffer, extent, None);
	}

	/// Records this pass like [`Self::record`], writing `constant`, when there is one, as the shader's 4-byte push
	/// constant, such as the step mask of a fused pixel chain.
	pub fn record_with_constant(
		&self,
		command_buffer: &mut ghi::implementation::CommandBufferRecording,
		extent: Extent,
		constant: Option<u32>,
	) {
		match self.native {
			NativeTile::TileFunction => {
				let attachments = self
					.outputs
					.iter()
					.flatten()
					.map(|target| {
						ghi::AttachmentInformation::color(
							*target,
							ghi::Layouts::RenderTarget,
							ghi::LoadOp::Discard,
							ghi::StoreOp::Store,
						)
					})
					.collect::<smallvec::SmallVec<[_; MAX_OUTPUTS]>>();
				let pass = command_buffer.start_tile_pass(self.pipeline, extent, &attachments);
				pass.bind_descriptor_sets(&self.descriptor_sets.handles());
				if let Some(constant) = constant {
					pass.write_push_constant(0, constant);
				}
				pass.dispatch_tiles();
			}
			NativeTile::Compute { workgroup } => {
				// One workgroup covers one tile, so the dispatch counts its threads as if every tile were whole.
				let threads = Extent::rectangle(
					extent.width().div_ceil(self.tile) * workgroup.width(),
					extent.height().div_ceil(self.tile) * workgroup.height(),
				);
				record_compute(
					command_buffer,
					self.pipeline,
					&self.descriptor_sets,
					threads,
					workgroup,
					constant,
				);
			}
		}
	}
}
