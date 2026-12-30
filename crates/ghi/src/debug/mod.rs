//! The `debug` module provides placeholder GHI handles for tests that check handle bookkeeping without a GPU.

use crate::{
	BaseBufferHandle, BaseImageHandle, DescriptorSetHandle, DescriptorSetLayout, ImageGroupHandle, ImageHandle,
	SamplerHandle, resources::buffer, resources::image, resources::sampler,
};

/// The `Device` struct hands out placeholder handles, so unit tests can fill resource tables without a GPU backend.
///
/// Every handle names nothing. Pass them only to code that stores, compares, or validates handles.
#[derive(Default)]
pub struct Device {}

impl Device {
	pub fn new() -> Self {
		Self {}
	}

	pub fn build_image(&mut self, _builder: image::Builder) -> ImageHandle {
		ImageHandle(BaseImageHandle::from_index(0))
	}

	pub fn create_image_group(&mut self, _name: Option<&str>) -> ImageGroupHandle {
		ImageGroupHandle::from_index(0)
	}

	pub fn build_sampler(&mut self, _builder: sampler::Builder) -> SamplerHandle {
		SamplerHandle::from_index(0)
	}

	pub fn build_buffer(&mut self, _builder: buffer::Builder) -> BaseBufferHandle {
		BaseBufferHandle::from_index(0)
	}

	pub fn create_descriptor_set(&mut self, _name: Option<&str>, _layout: &DescriptorSetLayout) -> DescriptorSetHandle {
		DescriptorSetHandle::from_index(0)
	}
}
