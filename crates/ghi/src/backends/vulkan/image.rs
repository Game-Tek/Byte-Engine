use std::num::NonZeroU32;

use ash::vk;
use utils::Extent;

use crate::{Copies, Formats, HandleLike, Next, Uses, resources::image::ImageHandle};

/// The `Image` struct provides Vulkan resources and views for GHI images.
///
/// Swapchain-backed images keep native handles and image views. They chain across
/// frames through `next`, do not own the images, and do not keep their extents.
#[derive(Clone)]
pub(crate) struct Image {
	pub(crate) next: Option<ImageHandle>,
	/// Dedicated memory backing `image`, released together with it when the image is replaced.
	pub(crate) allocation: Option<crate::backends::vulkan::AllocationHandle>,
	pub(crate) image: vk::Image,
	pub(crate) full_image_view: vk::ImageView,
	pub(crate) image_views: Vec<vk::ImageView>,
	/// For a layered render target, entry `n` views layers `n + 1` through the last one, so a layered attachment can
	/// start past the first layer. See [`crate::AttachmentInformation::layers`].
	pub(crate) layer_suffix_views: Vec<vk::ImageView>,
	pub(crate) extent: Extent,
	pub(crate) format: vk::Format,
	pub(crate) format_: Formats,
	/// How many copies the image's chain has, so a descriptor's frame offset can be checked against it.
	pub(crate) copies: Copies,
	pub(crate) uses: Uses,
	pub(crate) layers: Option<NonZeroU32>,
	pub(crate) cube_compatible: bool,
	pub(crate) cube_array_compatible: bool,
	/// The mip count the builder asked for. The image holds [`Self::mip_levels`] of them, recounted at every extent.
	pub(crate) requested_mip_levels: u32,
	pub(crate) owns_image: bool,
}

impl Image {
	/// Returns how many mips the image holds at its current extent; see [`crate::resources::image::mip_count`].
	pub(crate) fn mip_levels(&self) -> u32 {
		crate::resources::image::mip_count(self.extent, self.requested_mip_levels)
	}

	/// Describes this image, so a resize or a new frame copy rebuilds it with the same parameters.
	pub(crate) fn builder(&self) -> crate::resources::image::Builder<'static> {
		crate::resources::image::Builder {
			extent: self.extent,
			copies: self.copies,
			mip_levels: self.requested_mip_levels,
			array_layers: self.layers,
			cube_compatible: self.cube_compatible,
			cube_array_compatible: self.cube_array_compatible,
			..crate::resources::image::Builder::new(self.format_, self.uses)
		}
	}
}

impl Next for Image {
	type Handle = ImageHandle;

	fn next(&self) -> Option<Self::Handle> {
		self.next
	}
}

impl HandleLike for ImageHandle {
	type Item = Image;

	fn build(value: u64) -> Self {
		Self::from_index(value)
	}

	fn access<'a>(&self, collection: &'a [Self::Item]) -> &'a Self::Item {
		&collection[self.index() as usize]
	}
}
