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
	use crate::Layouts;

	#[test]
	#[should_panic(expected = "Render-pass attachments use different layer counts")]
	fn render_pass_rejects_mixed_attachment_layer_counts() {
		let target = BaseImageHandle::from_index(1);
		let single = AttachmentInformation::depth(
			target,
			Layouts::RenderTarget,
			crate::LoadOp::Clear(ClearValue::Depth(0.0)),
			crate::StoreOp::Store,
		);
		let layered = AttachmentInformation::depth(
			target,
			Layouts::RenderTarget,
			crate::LoadOp::Clear(ClearValue::Depth(0.0)),
			crate::StoreOp::Store,
		)
		.layers(0, 4);

		AttachmentInformation::render_pass_layer_count(&[single, layered]);
	}

	#[test]
	fn dispatch_extent_rounds_up_partial_groups() {
		let dispatch_extent = DispatchExtent::new(Extent::new(10, 10, 10), Extent::new(5, 5, 5));
		assert_eq!(dispatch_extent.get_extent(), Extent::new(2, 2, 2));

		let dispatch_extent = DispatchExtent::new(Extent::new(10, 10, 10), Extent::new(3, 3, 3));
		assert_eq!(dispatch_extent.get_extent(), Extent::new(4, 4, 4));
	}

	#[test]
	fn read_only_attachment_accepts_load_and_discard() {
		let target = BaseImageHandle::from_index(1);
		let attachment =
			AttachmentInformation::depth(target, Layouts::RenderTarget, crate::LoadOp::Load, crate::StoreOp::Discard)
				.read_only();
		assert!(attachment.read_only);
	}

	#[test]
	#[should_panic(expected = "Invalid read-only depth attachment")]
	fn read_only_attachment_rejects_clear() {
		let target = BaseImageHandle::from_index(1);
		let _ = AttachmentInformation::depth(
			target,
			Layouts::RenderTarget,
			crate::LoadOp::Clear(ClearValue::Depth(0.0)),
			crate::StoreOp::Discard,
		)
		.read_only();
	}

	#[test]
	#[should_panic(expected = "Invalid read-only depth attachment")]
	fn read_only_attachment_rejects_store() {
		let target = BaseImageHandle::from_index(1);
		let _ =
			AttachmentInformation::depth(target, Layouts::RenderTarget, crate::LoadOp::Load, crate::StoreOp::Store).read_only();
	}

	#[test]
	#[should_panic(expected = "Invalid read-only attachment")]
	fn read_only_attachment_rejects_color_role() {
		let target = BaseImageHandle::from_index(1);
		let _ = AttachmentInformation::color(target, Layouts::RenderTarget, crate::LoadOp::Load, crate::StoreOp::Discard)
			.read_only();
	}

	/// A color attachment, a depth attachment, and a shading-rate attachment over three images.
	fn pass_with_shading_rate() -> [AttachmentInformation; 3] {
		[
			AttachmentInformation::color(
				BaseImageHandle::from_index(1),
				Layouts::RenderTarget,
				crate::LoadOp::Discard,
				crate::StoreOp::Store,
			),
			AttachmentInformation::depth(
				BaseImageHandle::from_index(2),
				Layouts::RenderTarget,
				crate::LoadOp::Load,
				crate::StoreOp::Store,
			),
			AttachmentInformation::shading_rate(BaseImageHandle::from_index(3)),
		]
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
		color.check_format(crate::Formats::RGBA8UNORM);
		depth.check_format(crate::Formats::Depth32);
		shading_rate.check_format(crate::Formats::U8);
		for (attachment, format) in [
			(color, crate::Formats::Depth32),
			(depth, crate::Formats::RGBA16F),
			(shading_rate, crate::Formats::U32),
		] {
			let result = std::panic::catch_unwind(|| attachment.check_format(format));
			assert!(result.is_err(), "{:?} accepted {format:?}", attachment.role());
		}
	}

	const SUPPORT: ShadingRateSupport = ShadingRateSupport {
		tile_size: 8,
		coarsest_rate: 0xA,
	};

	#[test]
	fn shading_rate_image_covers_partial_tiles() {
		// A 1920 × 1081 pass spans 240 × 136 tiles of 8 pixels: its last row of tiles is one pixel tall.
		AttachmentInformation::check_shading_rate_image(
			Some(SUPPORT),
			Extent::rectangle(1920, 1081),
			Extent::rectangle(240, 136),
			crate::Uses::ShadingRate | crate::Uses::Storage,
		);
	}

	#[test]
	#[should_panic(expected = "covers fewer tiles than the render pass")]
	fn shading_rate_image_rejects_missing_tiles() {
		AttachmentInformation::check_shading_rate_image(
			Some(SUPPORT),
			Extent::rectangle(1920, 1081),
			Extent::rectangle(240, 135),
			crate::Uses::ShadingRate,
		);
	}

	#[test]
	#[should_panic(expected = "lacks the shading-rate use")]
	fn shading_rate_image_requires_its_use() {
		AttachmentInformation::check_shading_rate_image(
			Some(SUPPORT),
			Extent::rectangle(8, 8),
			Extent::rectangle(1, 1),
			crate::Uses::Storage,
		);
	}

	#[test]
	#[should_panic(expected = "without shading-rate support")]
	fn shading_rate_image_requires_support() {
		AttachmentInformation::check_shading_rate_image(
			None,
			Extent::rectangle(8, 8),
			Extent::rectangle(1, 1),
			crate::Uses::ShadingRate,
		);
	}
}
