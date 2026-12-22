//! Reusable construction for BESL compute render passes that bind their resources by name.

use std::borrow::Cow;

use ghi::submission::command_buffer::{
	BoundComputePipelineMode as _, BoundPipelineLayoutMode as _, CommonCommandBufferMode as _,
};
use utils::Extent;

use super::{RenderPassReturn, allocate_render_command};
use crate::rendering::Sink;
use crate::rendering::scene::adoption::Adoption;
#[cfg(test)]
use crate::rendering::shaders::common_shader_generator::common_shader_module;
pub use crate::rendering::shaders::set_layout::Resource;
use crate::rendering::shaders::set_layout::{PipelineSets, create_sets};

/// Links one canonical BESL asset and returns its program for semantic tests.
///
/// The program owns every function, so keep it alive while compiling or running its `main`.
#[cfg(test)]
pub fn compile_test_program<'b>(builtins: &'b besl::Builtins, source: &str) -> besl::Program<'b> {
	let mut root = crate::rendering::shaders::shader_vm_test::with_engine_modules(source);
	root.add(common_shader_module().to_vec());
	let program = besl::lex(builtins, root).expect(
		"Failed to link a canonical render-pass BESL asset. The most likely cause is an unresolved shared helper or descriptor declaration.",
	);
	program.get_main().expect(
		"Canonical render-pass entry point is missing. The most likely cause is that the BESL asset does not define `main`.",
	);
	program
}

/// Marker for [`Pipeline`] compute pipelines.
#[doc(hidden)]
#[derive(Clone)]
pub enum Compute {}

/// Shared pipeline handle and label state for simple compute and tile passes.
#[doc(hidden)]
#[derive(Clone)]
pub struct SimplePipeline<M> {
	reference: crate::rendering::PipelineRef,
	pipeline_manager: crate::rendering::PipelineManagerClient,
	label: Cow<'static, str>,
	mode: std::marker::PhantomData<fn() -> M>,
}

impl<M> SimplePipeline<M> {
	pub(super) fn new(
		pipeline_manager: crate::rendering::PipelineManagerClient,
		reference: crate::rendering::PipelineRef,
		label: impl Into<Cow<'static, str>>,
	) -> Self {
		Self {
			reference,
			pipeline_manager,
			label: label.into(),
			mode: std::marker::PhantomData,
		}
	}

	pub(super) fn bind_with<R: Copy, E>(
		&self,
		descriptor_set_name: impl Into<Cow<'static, str>>,
		resources: &[Resource],
		extra: E,
	) -> SimplePass<R, E> {
		SimplePass {
			pipeline: self.reference,
			pipeline_manager: self.pipeline_manager.clone(),
			descriptor_set_name: descriptor_set_name.into(),
			resources: resources.to_vec(),
			extra,
			adoption: Adoption::default(),
			label: self.label.clone(),
		}
	}
}

/// Shared retained pass state for simple compute and tile passes.
#[doc(hidden)]
#[derive(Clone)]
pub struct SimplePass<R: Copy, E = ()> {
	pub(super) pipeline: crate::rendering::PipelineRef,
	pub(super) pipeline_manager: crate::rendering::PipelineManagerClient,
	pub(super) descriptor_set_name: Cow<'static, str>,
	pub(super) resources: Vec<Resource>,
	pub(super) extra: E,
	pub(super) adoption: Adoption<R>,
	pub(super) label: Cow<'static, str>,
}

/// Allocates a labeled frame command that records `pass` over the sink extent.
pub(super) fn prepare_pass<'a, R: Copy + Send + Sync + 'static>(
	pass: Option<R>,
	label: &Cow<'static, str>,
	sink: &Sink,
	frame_allocator: &'a bumpalo::Bump,
	record: fn(&R, &mut ghi::implementation::CommandBufferRecording, Extent),
) -> Option<RenderPassReturn<'a>> {
	let pass = pass?;
	let extent = sink.extent();
	let label: &'a str = match label {
		Cow::Borrowed(label) => label,
		Cow::Owned(label) => frame_allocator.alloc_str(label),
	};
	Some(allocate_render_command(frame_allocator, move |command_buffer| {
		command_buffer.region(
			|region_label| region_label.write_str(label),
			|command_buffer| record(&pass, command_buffer, extent),
		);
	}))
}

/// Binds a compute `pipeline` and `descriptor_sets`, writes `push_constant` at offset 0 when present, and dispatches.
pub(super) fn record_compute<C: bytemuck::Pod>(
	command_buffer: &mut ghi::implementation::CommandBufferRecording,
	pipeline: ghi::PipelineHandle,
	descriptor_sets: &PipelineSets,
	extent: Extent,
	workgroup: Extent,
	push_constant: Option<C>,
) {
	let command_buffer = command_buffer.bind_compute_pipeline(pipeline);
	command_buffer.bind_descriptor_sets(&descriptor_sets.handles());
	if let Some(push_constant) = push_constant {
		command_buffer.write_push_constant(0, push_constant);
	}
	command_buffer.dispatch(ghi::DispatchExtent::new(extent, workgroup));
}

/// Reusable compute pipeline state shared across sink-specific retained resource sets.
pub type Pipeline = SimplePipeline<Compute>;

impl Pipeline {
	/// Requests the baked pipeline `pipeline_id`, whose commands record under `label`, and defers descriptor adoption
	/// until compilation is published.
	pub fn compile(pipeline_manager: &crate::rendering::PipelineManagerClient, label: &'static str, pipeline_id: &str) -> Self {
		let pipeline_manager = pipeline_manager.clone();
		let reference = pipeline_manager.request_pipeline(pipeline_id);
		Self::new(pipeline_manager, reference, label)
	}

	/// Freezes the named resources for one sink.
	///
	/// The pass validates them against the pipeline's descriptor set layouts and creates its descriptor sets once the
	/// pipeline is published, in [`Pass::ready`], and logs an error there when they do not match.
	pub fn bind(&self, descriptor_set_name: &'static str, resources: &[Resource]) -> Pass {
		self.bind_with(descriptor_set_name, resources, ())
	}
}

/// One sink's validated pipeline and descriptor sets for a single compute dispatch.
pub type Pass = SimplePass<ReadyPass>;

impl Pass {
	/// Adopts a published pipeline and creates this sink's descriptor sets once, one per layout the shader uses.
	pub fn ready(&mut self, frame: &mut ghi::implementation::Frame) -> Option<ReadyPass> {
		self.adoption.get(&self.pipeline_manager, self.pipeline, &self.label, || {
			// Borrow the reflected layouts under one read view instead of copying them.
			let pipelines = self.pipeline_manager.compute_pipelines();
			let compiled = pipelines.get(self.pipeline).expect(
				"Published compute pipeline metadata is missing. The most likely cause is that a raster pipeline was supplied to a simple compute pass.",
			);
			Ok(ReadyPass {
				pipeline: compiled.handle,
				descriptor_sets: create_sets(frame, &self.descriptor_set_name, &compiled.sets, &self.resources)?,
				workgroup: compiled.workgroup,
			})
		})
	}

	/// Allocates a frame command that records this compute pass for the sink extent.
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

/// The `ReadyPass` struct provides immutable recording state after pipeline publication.
#[derive(Clone, Copy)]
pub struct ReadyPass {
	pipeline: ghi::PipelineHandle,
	descriptor_sets: PipelineSets,
	workgroup: Extent,
}

impl ReadyPass {
	/// Records this pass without allocating a render-command closure.
	pub fn record(&self, command_buffer: &mut ghi::implementation::CommandBufferRecording, extent: Extent) {
		record_compute::<u32>(
			command_buffer,
			self.pipeline,
			&self.descriptor_sets,
			extent,
			self.workgroup,
			None,
		);
	}

	/// Records this pass with `push_constant` written at offset 0, for a shader that takes one dispatch's parameters
	/// that way, such as the cube face it fills.
	pub fn record_with_push_constant(
		&self,
		command_buffer: &mut ghi::implementation::CommandBufferRecording,
		extent: Extent,
		push_constant: impl bytemuck::Pod,
	) {
		record_compute(
			command_buffer,
			self.pipeline,
			&self.descriptor_sets,
			extent,
			self.workgroup,
			Some(push_constant),
		);
	}
}

/// Readies every pass into the frame allocator, or returns `None` while any of their pipelines is unavailable.
pub fn ready_all<'a>(
	passes: &mut [Pass],
	frame: &mut ghi::implementation::Frame,
	frame_allocator: &'a bumpalo::Bump,
) -> Option<&'a [ReadyPass]> {
	let mut ready = bumpalo::collections::Vec::with_capacity_in(passes.len(), frame_allocator);
	for pass in passes {
		ready.push(pass.ready(frame)?);
	}
	Some(ready.into_bump_slice())
}
