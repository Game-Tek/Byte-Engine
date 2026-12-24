/// The `Device` struct owns the Metal GPU entry point for the macOS 27-only backend.
///
/// The backend calls Metal 4 directly and does not provide an older Metal fallback.
pub struct Device {
	pub(crate) device: Retained<ProtocolObject<dyn mtl::MTLDevice>>,
	pub(crate) queues: Vec<queue::StoredQueue>,
	pub settings: crate::device::Features,
}

impl Device {
	/// Creates a Metal device with one Metal 4 command queue for each queue selection.
	pub(crate) fn new(
		settings: crate::device::Features,
		device: Retained<ProtocolObject<dyn mtl::MTLDevice>>,
		queues: &mut [(
			graphics_hardware_interface::QueueSelection,
			&mut Option<graphics_hardware_interface::QueueHandle>,
		)],
	) -> Result<Self, &'static str> {
		let mut created_queues = Vec::with_capacity(queues.len());

		for (selection, output_handle) in queues.iter_mut() {
			validate_metal_command_queue_workloads(device.as_ref(), selection.r#type)?;
			let queue = device.newMTL4CommandQueue().ok_or(
				"Metal 4 command queue creation failed. The most likely cause is that the device ran out of command queue resources.",
			)?;
			let handle = graphics_hardware_interface::QueueHandle::from_index(created_queues.len() as u64);

			created_queues.push(queue::StoredQueue::new(queue, selection.r#type));

			**output_handle = Some(handle);
		}

		Ok(Self {
			device,
			queues: created_queues,
			settings,
		})
	}
}

impl crate::device::Device for Device {
	type Context = crate::backends::metal::context::Context;
	type Allocator = std::alloc::Global;
	type RasterPipeline = Pipeline;
	type ComputePipeline = Pipeline;
	type RayTracingPipeline = Pipeline;

	fn allocator(&self) -> &Self::Allocator {
		&std::alloc::Global
	}

	fn has_errors(&self) -> bool {
		false
	}

	fn create_context(&self) -> Result<Self::Context, &'static str> {
		Self::Context::new(self.settings, self.device.clone(), self.queues.clone())
	}

	fn create_shader(
		&mut self,
		_name: Option<&str>,
		_shader_source_type: crate::resources::shader::Sources,
		_stage: crate::ShaderTypes,
		_descriptor_sets: impl IntoIterator<Item = crate::resources::shader::ShaderDescriptorSet>,
	) -> Result<graphics_hardware_interface::ShaderHandle, ()> {
		panic!(
			"Metal device shader creation moved to Factory. The most likely cause is that resource construction is using Device instead of Context or Factory."
		);
	}

	fn create_raster_pipeline(&mut self, _builder: crate::resources::pipelines::raster::Builder) -> Self::RasterPipeline {
		panic!(
			"Metal device raster pipeline creation moved to Factory. The most likely cause is that resource construction is using Device instead of Context or Factory."
		);
	}

	fn create_screen_pipeline(&mut self, _builder: crate::resources::pipelines::screen::Builder) -> Self::RasterPipeline {
		panic!(
			"Metal device screen pipeline creation moved to Factory. The most likely cause is that resource construction is using Device instead of Context or Factory. Create the pipeline through a Context or a Factory."
		);
	}

	fn create_compute_pipeline(&mut self, _builder: crate::resources::pipelines::compute::Builder) -> Self::ComputePipeline {
		panic!(
			"Metal device compute pipeline creation moved to Factory. The most likely cause is that resource construction is using Device instead of Context or Factory."
		);
	}

	fn create_ray_tracing_pipeline(&mut self, _builder: crate::resources::pipelines::ray_tracing::Builder) -> Self::RayTracingPipeline {
		panic!(
			"Metal device ray tracing pipeline creation moved to Factory. The most likely cause is that resource construction is using Device instead of Context or Factory. Create the pipeline through a Context or a Factory."
		);
	}
}

/// Checks that one Metal 4 command queue can run every requested workload type.
fn validate_metal_command_queue_workloads(
	device: &ProtocolObject<dyn mtl::MTLDevice>,
	requested: crate::WorkloadTypes,
) -> Result<(), &'static str> {
	if requested.is_empty() {
		return Err("Failed to create a Metal command queue. The requested queue selection did not include any workload type.");
	}

	if requested.intersects(crate::WorkloadTypes::VIDEO) {
		return Err(
			"Failed to create a Metal 4 command queue. Metal video work is not exposed through the graphics command queue in this backend.",
		);
	}

	if requested.intersects(crate::WorkloadTypes::IO) {
		return Err(
			"Failed to create a Metal 4 command queue. Metal IO uses MTLIOCommandQueue and is not compatible with this command-buffer queue path.",
		);
	}

	let mut supported = crate::WorkloadTypes::RASTER | crate::WorkloadTypes::COMPUTE | crate::WorkloadTypes::TRANSFER;

	if requested.intersects(crate::WorkloadTypes::RAY_TRACING) && device.supportsRaytracing() {
		supported |= crate::WorkloadTypes::RAY_TRACING;
	}

	if !supported.contains(requested) {
		return Err(
			"Failed to create a Metal command queue. The requested workload type is not supported by the selected Metal device.",
		);
	}

	Ok(())
}

use objc2_metal::MTLDevice;

use super::*;
