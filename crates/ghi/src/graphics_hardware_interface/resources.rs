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

impl ClearValue {
	/// Returns the depth component of this clear value, or `default` when not [`Self::Depth`].
	#[cfg(not(target_os = "linux"))]
	pub(crate) fn depth_or(self, default: f32) -> f32 {
		match self {
			Self::Depth(depth) => depth,
			_ => default,
		}
	}

	/// Returns RGBA float channels for color clears, mapping integer channels to normalized floats on `0..=1`.
	#[cfg(target_os = "windows")]
	pub(crate) fn to_rgba_f32(self) -> [f32; 4] {
		match self {
			Self::None | Self::Depth(_) => [0.0, 0.0, 0.0, 0.0],
			Self::Color(color) => [color.r, color.g, color.b, color.a],
			Self::Integer(r, g, b, a) => [
				(r.min(u8::MAX as u32) as f32) / 255.0,
				(g.min(u8::MAX as u32) as f32) / 255.0,
				(b.min(u8::MAX as u32) as f32) / 255.0,
				(a.min(u8::MAX as u32) as f32) / 255.0,
			],
		}
	}

	/// Returns RGBA byte channels for CPU fallback clears.
	#[cfg(target_os = "windows")]
	pub(crate) fn to_rgba_u8(self) -> [u8; 4] {
		match self {
			Self::None | Self::Depth(_) => [0, 0, 0, 0],
			Self::Color(color) => [
				(color.r.clamp(0.0, 1.0) * 255.0).round() as u8,
				(color.g.clamp(0.0, 1.0) * 255.0).round() as u8,
				(color.b.clamp(0.0, 1.0) * 255.0).round() as u8,
				(color.a.clamp(0.0, 1.0) * 255.0).round() as u8,
			],
			Self::Integer(r, g, b, a) => [
				r.min(u8::MAX as u32) as u8,
				g.min(u8::MAX as u32) as u8,
				b.min(u8::MAX as u32) as u8,
				a.min(u8::MAX as u32) as u8,
			],
		}
	}

	/// Returns four `f64` channels for Metal render-pass clear colors.
	#[cfg(target_os = "macos")]
	pub(crate) fn to_rgba_f64(self) -> [f64; 4] {
		match self {
			Self::None => [0.0, 0.0, 0.0, 0.0],
			Self::Color(color) => [color.r as f64, color.g as f64, color.b as f64, color.a as f64],
			Self::Integer(r, g, b, a) => [r as f64, g as f64, b as f64, a as f64],
			Self::Depth(depth) => [depth as f64, 0.0, 0.0, 0.0],
		}
	}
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
/// Pass it to [`AttachmentInformation::color`] or [`AttachmentInformation::depth`].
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

/// The `AttachmentRole` enum names what a render pass does with one of its attachments, so backends bind each one by
/// what the caller meant instead of guessing it from the image's format.
///
/// Pick it through the [`AttachmentInformation`] constructor for that role. See
/// [Attachment roles](/docs/use/ghi/frames#describe-the-attachments).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AttachmentRole {
	/// A render target the pass's draws write, in the order pipelines list their color attachments.
	Color,
	/// The pass's depth attachment, which draws test against and may write.
	Depth,
	/// The image of per-tile shading rates the pass reads; see [`AttachmentInformation::shading_rate`].
	ShadingRate,
}

/// The `ShadingRateSupport` struct tells the renderer how a context's render passes read a shading-rate attachment,
/// so it can size the rate image it writes and keep its rates within what the device shades at.
///
/// Read it from [`crate::context::Context::shading_rate_support`]. See
/// [Shading-rate attachments](/docs/use/ghi/shading-rate).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ShadingRateSupport {
	/// The side, in pixels, of the square tile one texel of the rate image covers: 8 or 16.
	pub tile_size: u32,
	/// The coarsest rate the device shades at, in the rate encoding (log2 width in bits 2 and 3, log2 height in bits 0
	/// and 1): `0xA` for 4 × 4, or `0x5` for 2 × 2.
	pub coarsest_rate: u8,
}

#[derive(Clone, Copy)]
/// The `AttachmentInformation` struct configures one render-pass attachment.
///
/// Create it with the constructor for its role: [`Self::color`], [`Self::depth`], or [`Self::shading_rate`].
pub struct AttachmentInformation {
	/// The image view of the attachment.
	pub(crate) target: ImageOrSwapchain,
	/// What the render pass does with the attachment.
	pub(crate) role: AttachmentRole,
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
	/// Creates a color attachment, a render target the pass's draws write, that targets a single image layer.
	///
	/// Call [`Self::layer`] to select one array layer or [`Self::layers`] to let
	/// the raster shader select among several layers.
	pub fn color(target: impl Into<ImageOrSwapchain>, layout: Layouts, load: LoadOp, store: StoreOp) -> Self {
		Self::with_role(target.into(), AttachmentRole::Color, layout, load, store)
	}

	/// Creates the pass's depth attachment, which draws test against, that targets a single image layer.
	///
	/// Call [`Self::read_only`] when draws sample it while testing against it.
	pub fn depth(target: impl Into<ImageOrSwapchain>, layout: Layouts, load: LoadOp, store: StoreOp) -> Self {
		Self::with_role(target.into(), AttachmentRole::Depth, layout, load, store)
	}

	/// Creates the pass's shading-rate attachment: a `U8` image with [`crate::Uses::ShadingRate`] whose texels set how
	/// coarsely each tile of the pass's pixels shades.
	///
	/// Check [`crate::context::Context::shading_rate_support`] first, and size the image to cover the pass with tiles
	/// of the reported size. The pass only reads it, so it takes no load or store operation. See
	/// [Shading-rate attachments](/docs/use/ghi/shading-rate).
	pub fn shading_rate(image: impl Into<BaseImageHandle>) -> Self {
		// The pass keeps the rates GPU commands wrote before it, which is what loading and storing them means to the
		// barrier tracking every backend shares.
		Self::with_role(
			ImageOrSwapchain::Image(image.into()),
			AttachmentRole::ShadingRate,
			Layouts::Read,
			LoadOp::Load,
			StoreOp::Store,
		)
	}

	fn with_role(target: ImageOrSwapchain, role: AttachmentRole, layout: Layouts, load: LoadOp, store: StoreOp) -> Self {
		Self {
			target,
			role,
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

	/// Returns what the render pass does with the attachment.
	pub const fn role(&self) -> AttachmentRole {
		self.role
	}

	/// Panics unless `format`, the format the attachment's image or view resolved to, fits the attachment's role.
	pub(crate) fn check_format(&self, format: crate::Formats) {
		let fits = match self.role {
			AttachmentRole::Color => !format.is_depth(),
			AttachmentRole::Depth => format.is_depth(),
			AttachmentRole::ShadingRate => format == crate::Formats::U8,
		};
		assert!(
			fits,
			"Render-pass attachment format does not fit its role. The most likely cause is a depth image attached with AttachmentInformation::color, a color image attached with AttachmentInformation::depth, or a shading-rate image that isn't U8. role={:?}, format={format:?}",
			self.role,
		);
	}

	/// Panics unless a shading-rate image with `uses` and `image` extent can drive a render pass of `pass` extent on a
	/// context whose `support` is the shading-rate support it reports.
	///
	/// The image needs the shading-rate use and one texel per `support.tile_size` tile of the pass, rounding up.
	#[cfg_attr(target_os = "macos", allow(dead_code, reason = "Metal takes no shading-rate attachment."))]
	pub(crate) fn check_shading_rate_image(
		support: Option<ShadingRateSupport>,
		pass: Extent,
		image: Extent,
		uses: crate::Uses,
	) {
		let support = support.expect(
			"Render pass received a shading-rate attachment on a context without shading-rate support. The most likely cause is attaching a rate image without checking Context::shading_rate_support, which is None when the device was created without Features::variable_rate_shading or its GPU reads no rate images.",
		);
		assert!(
			uses.contains(crate::Uses::ShadingRate),
			"Shading-rate attachment image lacks the shading-rate use. The most likely cause is that the rate image was created without Uses::ShadingRate."
		);
		let tiles = [
			pass.width().div_ceil(support.tile_size),
			pass.height().div_ceil(support.tile_size),
		];
		assert!(
			image.width() >= tiles[0] && image.height() >= tiles[1],
			"Shading-rate attachment image covers fewer tiles than the render pass. The most likely cause is a rate image sized for another tile size or pass extent; size it to the pass extent divided by ShadingRateSupport::tile_size, rounding up. image={image:?}, tiles={tiles:?}"
		);
	}

	/// Returns the pass's shading-rate attachment, if it has one.
	#[cfg_attr(
		target_os = "windows",
		allow(dead_code, reason = "DX12 binds the attachment while it binds the others.")
	)]
	pub(crate) fn shading_rate_attachment(attachments: &[Self]) -> Option<&Self> {
		attachments
			.iter()
			.find(|attachment| attachment.role == AttachmentRole::ShadingRate)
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
			self.role == AttachmentRole::Depth,
			"Invalid read-only attachment. The most likely cause is marking a color or shading-rate attachment read_only; only the depth attachment supports read_only."
		);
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

	/// Returns the pass-wide layer count after checking that the attachments form one render pass: they agree on the
	/// layer count, the pass has at most one depth and one shading-rate attachment, and a pass with a shading-rate
	/// attachment isn't layered.
	///
	/// Every backend calls it when a render pass starts.
	pub(crate) fn render_pass_layer_count(attachments: &[Self]) -> u32 {
		let layer_count = attachments.first().and_then(|attachment| attachment.layer_count);

		assert!(
			attachments.iter().all(|attachment| attachment.layer_count == layer_count),
			"Render-pass attachments use different layer counts. The most likely cause is that layered rendering was enabled on only some attachments."
		);
		let count = |role| attachments.iter().filter(|attachment| attachment.role == role).count();
		assert!(
			count(AttachmentRole::Depth) <= 1,
			"Render pass has more than one depth attachment. The most likely cause is that two images were attached with AttachmentInformation::depth."
		);
		let shading_rate = count(AttachmentRole::ShadingRate);
		assert!(
			shading_rate <= 1,
			"Render pass has more than one shading-rate attachment. The most likely cause is that two images were attached with AttachmentInformation::shading_rate."
		);
		assert!(
			shading_rate == 0 || layer_count.is_none(),
			"Layered render pass has a shading-rate attachment. The most likely cause is that a shading-rate image was attached to a pass whose attachments call AttachmentInformation::layers; shading-rate passes render one layer."
		);
		layer_count.map_or(1, std::num::NonZeroU32::get)
	}
}
