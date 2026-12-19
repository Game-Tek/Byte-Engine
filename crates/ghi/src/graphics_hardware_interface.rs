//! Defines backend-independent handles and resource descriptions for GPU rendering.
//!
//! These types do not require a specific render-pipeline architecture.

mod handles;
mod queue;
mod resources;
pub(super) mod handle;
pub(crate) mod slots;

pub use handles::*;
pub use queue::*;
pub use resources::*;
#[cfg(test)]
pub(super) mod tests {
	use utils::Extent;

	use super::*;
	use crate::{Formats, Layouts, LoadOp, StoreOp, Uses};

	const SUPPORT: ShadingRateSupport = ShadingRateSupport {
		tile_size: 8,
		coarsest_rate: 0xA,
	};

	fn color(load: LoadOp, store: StoreOp) -> AttachmentInformation {
		AttachmentInformation::color(BaseImageHandle::from_index(1), Layouts::RenderTarget, load, store)
	}

	fn depth(load: LoadOp, store: StoreOp) -> AttachmentInformation {
		AttachmentInformation::depth(BaseImageHandle::from_index(2), Layouts::RenderTarget, load, store)
	}

	/// A color attachment, a depth attachment, and a shading-rate attachment over three images.
	fn pass_with_shading_rate() -> [AttachmentInformation; 3] {
		[
			color(LoadOp::Discard, StoreOp::Store),
			depth(LoadOp::Load, StoreOp::Store),
			AttachmentInformation::shading_rate(BaseImageHandle::from_index(3)),
		]
	}

	fn check_rate(support: Option<ShadingRateSupport>, pass: (u32, u32), image: (u32, u32), uses: Uses) {
		AttachmentInformation::check_shading_rate_image(
			support,
			Extent::rectangle(pass.0, pass.1),
			Extent::rectangle(image.0, image.1),
			uses,
		);
	}

	#[test]
	#[should_panic(expected = "Render-pass attachments use different layer counts")]
	fn render_pass_rejects_mixed_attachment_layer_counts() {
		let single = depth(LoadOp::Clear(ClearValue::Depth(0.0)), StoreOp::Store);
		AttachmentInformation::render_pass_layer_count(&[single, single.layers(0, 4)]);
	}

	#[test]
	fn dispatch_extent_rounds_up_partial_groups() {
		for (group, expected) in [(5, 2), (3, 4)] {
			let dispatch = DispatchExtent::new(Extent::new(10, 10, 10), Extent::new(group, group, group));
			assert_eq!(dispatch.get_extent(), Extent::new(expected, expected, expected));
		}
	}

	#[test]
	fn read_only_attachment_accepts_load_and_discard() {
		assert!(depth(LoadOp::Load, StoreOp::Discard).read_only().read_only);
	}

	#[test]
	#[should_panic(expected = "Invalid read-only depth attachment")]
	fn read_only_attachment_rejects_clear() {
		let _ = depth(LoadOp::Clear(ClearValue::Depth(0.0)), StoreOp::Discard).read_only();
	}

	#[test]
	#[should_panic(expected = "Invalid read-only depth attachment")]
	fn read_only_attachment_rejects_store() {
		let _ = depth(LoadOp::Load, StoreOp::Store).read_only();
	}

	#[test]
	#[should_panic(expected = "Invalid read-only attachment")]
	fn read_only_attachment_rejects_color_role() {
		let _ = color(LoadOp::Load, StoreOp::Discard).read_only();
	}

	#[test]
	fn render_pass_takes_one_shading_rate_attachment() {
		let attachments = pass_with_shading_rate();
		assert_eq!(AttachmentInformation::render_pass_layer_count(&attachments), 1);
		let shading_rate = AttachmentInformation::shading_rate_attachment(&attachments).expect("The pass has a rate image.");
		assert_eq!(shading_rate.role(), AttachmentRole::ShadingRate);
		// The pass reads the rates GPU commands wrote before it, so it never initializes or clears them.
		assert!(shading_rate.loads());
	}

	#[test]
	#[should_panic(expected = "more than one shading-rate attachment")]
	fn render_pass_rejects_two_shading_rate_attachments() {
		let [color, _, shading_rate] = pass_with_shading_rate();
		AttachmentInformation::render_pass_layer_count(&[color, shading_rate, shading_rate]);
	}

	#[test]
	#[should_panic(expected = "more than one depth attachment")]
	fn render_pass_rejects_two_depth_attachments() {
		let [_, depth, _] = pass_with_shading_rate();
		AttachmentInformation::render_pass_layer_count(&[depth, depth]);
	}

	#[test]
	#[should_panic(expected = "Layered render pass has a shading-rate attachment")]
	fn layered_render_pass_rejects_shading_rate_attachment() {
		let [color, _, shading_rate] = pass_with_shading_rate();
		// A layered pass needs every attachment layered, so the rate image matches the color's layers to reach the
		// shading-rate check.
		AttachmentInformation::render_pass_layer_count(&[color.layers(0, 2), shading_rate.layers(0, 2)]);
	}

	#[test]
	fn attachment_formats_must_fit_their_roles() {
		let [color, depth, shading_rate] = pass_with_shading_rate();
		for (attachment, valid, invalid) in [
			(color, Formats::RGBA8UNORM, Formats::Depth32),
			(depth, Formats::Depth32, Formats::RGBA16F),
			(shading_rate, Formats::U8, Formats::U32),
		] {
			attachment.check_format(valid);
			let result = std::panic::catch_unwind(|| attachment.check_format(invalid));
			assert!(result.is_err(), "{:?} accepted {invalid:?}", attachment.role());
		}
	}

	#[test]
	fn shading_rate_image_covers_partial_tiles() {
		// A 1920 × 1081 pass spans 240 × 136 tiles of 8 pixels: its last row of tiles is one pixel tall.
		check_rate(Some(SUPPORT), (1920, 1081), (240, 136), Uses::ShadingRate | Uses::Storage);
	}

	#[test]
	#[should_panic(expected = "covers fewer tiles than the render pass")]
	fn shading_rate_image_rejects_missing_tiles() {
		check_rate(Some(SUPPORT), (1920, 1081), (240, 135), Uses::ShadingRate);
	}

	#[test]
	#[should_panic(expected = "lacks the shading-rate use")]
	fn shading_rate_image_requires_its_use() {
		check_rate(Some(SUPPORT), (8, 8), (1, 1), Uses::Storage);
	}

	#[test]
	#[should_panic(expected = "without shading-rate support")]
	fn shading_rate_image_requires_support() {
		check_rate(None, (8, 8), (1, 1), Uses::ShadingRate);
	}
}
