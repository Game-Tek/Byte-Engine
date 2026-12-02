//! Backend-independent GHI resources types.

use utils::{Extent, RGBA};

use super::*;
use crate::{Formats, Layouts};

/// The `DispatchExtent` struct converts invocation dimensions into workgroup counts.
pub struct DispatchExtent {
	workgroup_extent: Extent,
	dispatch_extent: Extent,
}

impl DispatchExtent {
	/// Creates dispatch dimensions from the invocation count and shader workgroup size.
	pub fn new(dispatch_extent: Extent, workgroup_extent: Extent) -> Self {
		Self {
			workgroup_extent,
			dispatch_extent,
		}
	}

	/// Returns the workgroup count, rounded up in each dimension.
	pub fn get_extent(&self) -> Extent {
		Extent::new(
			self.dispatch_extent
				.width()
				.max(1)
				.div_ceil(self.workgroup_extent.width().max(1)),
			self.dispatch_extent
				.height()
				.max(1)
				.div_ceil(self.workgroup_extent.height().max(1)),
			self.dispatch_extent
				.depth()
				.max(1)
				.div_ceil(self.workgroup_extent.depth().max(1)),
		)
	}

	pub fn get_workgroup_extent(&self) -> Extent {
		self.workgroup_extent
	}
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum TextureViewTypes {
	Texture2D,
	Texture2DArray,
	TextureCube,
	TextureCubeArray,
	Texture3D,
}

/// The `FrameKey` struct identifies a submitted frame while selecting its reusable GPU sequence.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct FrameKey {
	/// The monotonically increasing identity of the submitted frame.
	pub(crate) frame_index: u64,
	/// The bounded GPU sequence selected from the frame identity.
	pub(crate) sequence_index: u8,
}

impl FrameKey {
	/// Identifies frame `frame_index` and selects its GPU sequence among `frames_in_flight` sequences.
	pub(crate) fn new(frame_index: u64, frames_in_flight: u8) -> Self {
		Self {
			frame_index,
			sequence_index: (frame_index % u64::from(frames_in_flight)) as u8,
		}
	}

	/// Returns the monotonically increasing index of this frame.
	///
	/// Use it to seed per-frame noise or other state that must change every frame. Use
	/// [`crate::DescriptorWrite::with_frame_offset`] to address another frame's resources instead.
	pub fn frame_index(&self) -> u64 {
		self.frame_index
	}

	/// Returns which copy of a resource with [`crate::Copies::PerFrame`] this frame reads and writes, below
	/// [`crate::MAX_FRAMES_IN_FLIGHT`].
	///
	/// Use it to track which copies already hold data that changed, so a copy is rewritten only on a frame that owns
	/// it. [`crate::submission::frame::Frame::map`] already resolves this frame's copy.
	pub fn sequence_index(&self) -> u8 {
		self.sequence_index
	}
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct PresentKey {
	/// The index of the acquired swapchain image.
	pub(crate) image_index: u8,
	/// The index corresponding to the frame index.
	pub(crate) sequence_index: u8,
	/// The swapchain handle corresponding to the presentation request that this key is associated with.
	pub(crate) swapchain: SwapchainHandle,
}

/// The `RGBAu8` struct represents one four-channel pixel for image readback and comparison.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct RGBAu8 {
	pub r: u8,
	pub g: u8,
	pub b: u8,
	pub a: u8,
}

#[derive(Clone, Copy, Debug, Default)]
pub enum PresentationModes {
	Inmediate,
	#[default]
	FIFO,
	Mailbox,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ClearValue {
	None,
	Color(RGBA),
	Integer(u32, u32, u32, u32),
	Depth(f32),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ImageOrSwapchain {
	Image(BaseImageHandle),
	Swapchain(SwapchainHandle),
}

impl From<BaseImageHandle> for ImageOrSwapchain {
	fn from(value: BaseImageHandle) -> Self {
		Self::Image(value)
	}
}

impl From<ImageHandle> for ImageOrSwapchain {
	fn from(value: ImageHandle) -> Self {
		Self::Image(value.into())
	}
}

impl From<SwapchainHandle> for ImageOrSwapchain {
	fn from(value: SwapchainHandle) -> Self {
		Self::Swapchain(value)
	}
}

/// The `LoadOp` enum selects what a render pass does with an attachment's contents when it starts.
///
/// Pass it to [`AttachmentInformation::new`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum LoadOp {
	/// Keeps the contents the attachment had before the pass.
	Load,
	/// Replaces the contents with one value.
	Clear(ClearValue),
	/// Leaves the contents undefined, for passes that write every pixel they later read.
	///
	/// Like a clear, this initializes an image-group member (see [`crate::ImageGroupHandle`]).
	Discard,
}

/// The `StoreOp` enum selects whether a render pass keeps what it wrote to an attachment.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StoreOp {
	/// Keeps the pass's writes for later commands.
	Store,
	/// Lets the device drop the pass's writes, for attachments nothing reads afterwards.
	Discard,
}

#[derive(Clone, Copy)]
/// The `AttachmentInformation` struct configures one render-pass attachment.
pub struct AttachmentInformation {
	/// The image view of the attachment.
	pub(crate) target: ImageOrSwapchain,
	/// The attachment format, or `None` to use the target image's format.
	pub(crate) format: Option<Formats>,
	/// The layout of the attachment.
	#[cfg_attr(not(target_os = "linux"), allow(dead_code, reason = "Only the Vulkan backend uses it."))]
	pub(crate) layout: Layouts,
	/// What the render pass does with the attachment's existing contents.
	pub(crate) load: LoadOp,
	/// Whether the render pass keeps the attachment's final contents.
	pub(crate) store: StoreOp,
	/// The image layer index for the attachment.
	pub(crate) layer: Option<u32>,
	/// The first array layer of a layered attachment, which a shader-selected render-target index of zero writes.
	pub(crate) first_layer: u32,
	/// The number of array layers available to shader-selected render-target indices.
	pub(crate) layer_count: Option<std::num::NonZeroU32>,
	/// Whether the render pass only reads this depth attachment, allowing simultaneous shader reads alongside depth testing.
	pub(crate) read_only: bool,
}

impl AttachmentInformation {
	/// Creates one attachment that targets a single image layer.
	///
	/// Call [`Self::layer`] to select one array layer or [`Self::layers`] to let
	/// the raster shader select among several layers.
	pub fn new(target: impl Into<ImageOrSwapchain>, layout: Layouts, load: LoadOp, store: StoreOp) -> Self {
		Self {
			target: target.into(),
			format: None,
			layout,
			load,
			store,
			layer: None,
			first_layer: 0,
			layer_count: None,
			read_only: false,
		}
	}

	/// Reports whether the render pass reads the attachment's existing contents.
	pub(crate) fn loads(&self) -> bool {
		self.load == LoadOp::Load
	}

	/// Returns the value the render pass clears the attachment to, or [`ClearValue::None`] when it does not clear.
	pub(crate) fn clear_value(&self) -> ClearValue {
		match self.load {
			LoadOp::Clear(value) => value,
			LoadOp::Load | LoadOp::Discard => ClearValue::None,
		}
	}

	/// Selects the typed attachment view used for this render pass.
	///
	/// Use this when one resource supports more than one compatible view, such as a DXGI swapchain backbuffer
	/// viewed as either linear UNORM or sRGB. The selected format must match the active raster pipeline.
	pub fn format(mut self, format: Formats) -> Self {
		self.format = Some(format);
		self
	}

	/// Marks a depth attachment read-only for the pass, allowing simultaneous shader reads alongside hardware depth testing.
	///
	/// A read-only depth attachment must keep its prior contents via [`LoadOp::Load`] and write nothing back via
	/// [`StoreOp::Discard`]. Every pipeline bound in the pass must disable depth writes
	/// ([`crate::resources::pipelines::raster::Builder::depth_write`]).
	pub fn read_only(mut self) -> Self {
		assert!(
			self.load == LoadOp::Load && self.store == StoreOp::Discard,
			"Invalid read-only depth attachment. The most likely cause is attaching a read-only depth image with a clear, discard load, or store. Pass LoadOp::Load and StoreOp::Discard."
		);
		self.read_only = true;
		self
	}

	/// Selects one array layer for every draw in the render pass.
	pub fn layer(mut self, layer: u32) -> Self {
		assert!(
			self.layer_count.is_none(),
			"Cannot select one attachment layer after enabling layered rendering. The most likely cause is that layer and layers were both called for the same attachment."
		);
		self.layer = Some(layer);
		self
	}

	/// Lets the raster shader select one of `layer_count` array layers starting at `first_layer`: a render-target index
	/// of `n` writes layer `first_layer + n`, and a clear touches only those layers.
	///
	/// Every attachment in the render pass must declare the same layer count.
	pub fn layers(mut self, first_layer: u32, layer_count: u32) -> Self {
		let layer_count = std::num::NonZeroU32::new(layer_count).expect(
			"Layered rendering requires at least one attachment layer. The most likely cause is that an empty layer range was passed to AttachmentInformation::layers.",
		);

		assert!(
			self.layer.is_none(),
			"Cannot enable layered rendering after selecting one attachment layer. The most likely cause is that layer and layers were both called for the same attachment."
		);
		self.first_layer = first_layer;
		self.layer_count = Some(layer_count);
		self
	}

	/// Returns the layers the attachment covers as its first layer and layer count: the selected layer, the layered
	/// range, or the first layer.
	#[cfg_attr(not(target_os = "windows"), allow(dead_code, reason = "Only the DX12 backend uses it."))]
	pub(crate) fn layer_selection(&self) -> (u32, u32) {
		match (self.layer, self.layer_count) {
			(Some(layer), _) => (layer, 1),
			(None, Some(layer_count)) => (self.first_layer, layer_count.get()),
			(None, None) => (0, 1),
		}
	}

	/// Returns whether the raster shader selects among a range of the attachment's layers; see [`Self::layers`].
	pub(crate) const fn is_layered(&self) -> bool {
		self.layer_count.is_some()
	}

	/// Returns how many layers the attachment covers from its first layer: the layered range, or one.
	pub(crate) fn layer_count(&self) -> u32 {
		self.layer_count.map_or(1, std::num::NonZeroU32::get)
	}

	/// Returns the pass-wide layer count after checking that all attachments agree.
	pub(crate) fn render_pass_layer_count(attachments: &[Self]) -> u32 {
		let layer_count = attachments.first().and_then(|attachment| attachment.layer_count);

		assert!(
			attachments.iter().all(|attachment| attachment.layer_count == layer_count),
			"Render-pass attachments use different layer counts. The most likely cause is that layered rendering was enabled on only some attachments."
		);
		layer_count.map_or(1, std::num::NonZeroU32::get)
	}
}
