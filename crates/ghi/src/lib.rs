//! Use the graphics hardware interface (GHI) to issue rendering work across supported GPU backends.
//!
//! Start with the platform [`implementation::Instance`], select a device and
//! queues, then create context-owned resources through [`ContextCreate`]. Record
//! work with [`submission::command_buffer::CommandBufferRecording`] and submit it through [`Queue`].

#![allow(incomplete_features)]
#![allow(private_interfaces)]
// GHI mirrors backend API shapes closely; these lint classes are deferred until the graphics interfaces are redesigned intentionally.
#![allow(
	clippy::module_inception,
	clippy::collapsible_if,
	clippy::cognitive_complexity,
	clippy::excessive_nesting,
	clippy::needless_range_loop,
	clippy::new_without_default,
	clippy::multiple_unsafe_ops_per_block,
	clippy::result_unit_err,
	clippy::tabs_in_doc_comments,
	clippy::too_many_arguments,
	clippy::too_many_lines,
	clippy::type_complexity,
	clippy::undocumented_unsafe_blocks,
	clippy::unnecessary_literal_unwrap
)]
#![feature(f16)]

pub mod backends;
pub mod context;
pub mod debug;
pub mod device;
pub mod factory;
pub(crate) mod graphics_hardware_interface;
pub mod io;
pub mod platform;
pub mod pod;
pub mod resources;
pub mod submission;
pub mod types;
pub mod upscaler;

pub use bytemuck::{Pod, Zeroable};

#[cfg(not(target_os = "windows"))]
pub(crate) use crate::submission::frame_resources::*;
#[cfg(target_os = "windows")]
pub(crate) use crate::graphics_hardware_interface::PipelineLayoutHandle;
pub use crate::graphics_hardware_interface::{
	AttachmentInformation, AttachmentRole, BaseBufferHandle, BaseImageHandle, BottomLevelAccelerationStructureHandle,
	BufferHandle, ClearValue, CommandBufferHandle, CounterHandle, DescriptorSetHandle, DispatchExtent, FrameKey,
	ImageGroupHandle, ImageHandle, ImageOrSwapchain, LoadOp, PipelineHandle, PresentKey, PresentationModes,
	QueueHandle, QueueSelection, RGBAu8, SamplerHandle, ShaderBindingTableHandle, ShaderHandle, ShadingRateSupport, StoreOp,
	SwapchainHandle, SynchronizerHandle, TextureCopyHandle, TextureViewTypes, TopLevelAccelerationStructureHandle,
};
pub(crate) use crate::graphics_hardware_interface::{MasterHandle, PrivateHandle};

pub mod implementation {
	pub const USES_DX12: bool = cfg!(target_os = "windows");
	pub const USES_METAL: bool = cfg!(target_os = "macos");
	pub const USES_VULKAN: bool = cfg!(target_os = "linux");

	#[cfg(target_os = "windows")]
	pub use crate::backends::dx12::*;
	#[cfg(target_os = "macos")]
	pub use crate::backends::metal::*;
	#[cfg(target_os = "linux")]
	pub use crate::backends::vulkan::*;

	/// A context may be moved between threads, which is what lets a loader own a context on a thread of its own.
	/// Images and buffers cross between the contexts of one device the same way. Every backend must uphold this.
	/// Concurrent use is not implied: each context belongs to one thread at a time.
	const fn _moves_between_threads<T: Send>() {}
	const _: () = _moves_between_threads::<Context>();
	const _: () = _moves_between_threads::<DetachedImage>();
	const _: () = _moves_between_threads::<SharedBuffer<[u8]>>();
}

pub use resources::buffer::{BufferCopyDescriptor, BufferDescriptor, BufferStridedRange};
pub use context::{Context, ContextCreate, TextureReadback, TextureTransferError};
pub use submission::counters::{CounterKind, PipelineStatistics};
pub use resources::descriptors::DescriptorWrite;
pub use device::Device;
pub use submission::frame::Frame;
pub use resources::image::{BufferImageCopyDescriptor, ImageCopyLayout, TEXTURE_COPY_PITCH_ALIGNMENT};
pub use resources::image_group::ImageGroupMember;
pub use resources::pipelines::ShaderParameter;
pub use submission::command_buffer::{
	ComputeRecording, PassDescriptorSet, PassIndexBuffer, PassIndirectBuffer, PassVertexBuffer, RenderPassBuilder,
	TransferRecording,
};
pub use submission::queue::{BatchToken, Queue, SubmissionPlan};
pub use resources::shader::{DescriptorSetLayout, ResourceKind, ResourceSlot, ShaderDescriptorSet, ShaderResourceDescriptor};
use smallvec::SmallVec;
pub use types::{
	AccessPolicies, ChannelBitSize, ChannelLayout, Copies, DataTypes, Encodings, FilteringModes, Formats, HostAccess, Layouts,
	SamplerAddressingModes, SamplingReductionModes, ShaderTypes, Size, Stages, Uses, WorkloadTypes,
};

/// The most frames a context keeps in flight, and so the most copies a resource with a copy per frame has.
///
/// Rewrite a buffer with a copy per frame this many frames in a row to reach every copy.
pub const MAX_FRAMES_IN_FLIGHT: usize = 3;

/// Clamps a scissor rectangle to the active render area so every backend accepts it.
///
/// Returns an empty rectangle at the render-area edge when the request lies fully outside it.
pub(crate) fn clamp_scissor(origin: [u32; 2], extent: utils::Extent, render_area: utils::Extent) -> ([u32; 2], utils::Extent) {
	let x = origin[0].min(render_area.width());
	let y = origin[1].min(render_area.height());
	let width = extent.width().min(render_area.width() - x);
	let height = extent.height().min(render_area.height() - y);
	([x, y], utils::Extent::rectangle(width, height))
}

// Metal chains these through `ResourceCollection`; Vulkan links both with `Next`, and DX12 links synchronizers only.
#[cfg(not(target_os = "macos"))]
pub(crate) use implementation::Synchronizer;
#[cfg(not(any(target_os = "macos", target_os = "windows")))]
pub(crate) use implementation::DescriptorSet;

#[cfg_attr(target_os = "macos", allow(dead_code, reason = "Only the Vulkan and DX12 backends use it."))]
pub(crate) trait HandleLike: Copy + PartialEq {
	type Item: Next<Handle = Self>;

	fn build(value: u64) -> Self;

	fn access<'a>(&self, collection: &'a [Self::Item]) -> &'a Self::Item;

	/// Walks back to the first handle of the chain that links to this one.
	fn root(&self, collection: &[Self::Item]) -> Self {
		match collection.iter().position(|item| item.next() == Some(*self)) {
			Some(index) => Self::build(index as u64).root(collection),
			None => *self,
		}
	}

	/// Returns this handle followed by every handle it links to, in chain order.
	fn get_all(&self, collection: &[Self::Item]) -> SmallVec<[Self; MAX_FRAMES_IN_FLIGHT]> {
		std::iter::successors(Some(*self), |handle| handle.access(collection).next()).collect()
	}
}

#[cfg_attr(target_os = "macos", allow(dead_code, reason = "Only the Vulkan and DX12 backends use it."))]
pub(crate) trait Next: Sized {
	type Handle: HandleLike<Item = Self>;

	fn next(&self) -> Option<Self::Handle>;
}

#[cfg(test)]
mod scissor_tests {
	use utils::Extent;

	use super::clamp_scissor;

	#[test]
	fn scissors_are_clamped_to_the_render_area() {
		let area = Extent::rectangle(100, 50);
		assert_eq!(
			clamp_scissor([10, 5], Extent::rectangle(20, 10), area),
			([10, 5], Extent::rectangle(20, 10))
		);
		assert_eq!(
			clamp_scissor([90, 45], Extent::rectangle(20, 10), area),
			([90, 45], Extent::rectangle(10, 5))
		);
		assert_eq!(
			clamp_scissor([200, 0], Extent::rectangle(20, 10), area),
			([100, 0], Extent::rectangle(0, 10))
		);
	}
}
