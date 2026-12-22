use objc2_foundation::NSAutoreleasePool;
use objc2_metal::MTLTexture as _;

use super::super::*;

impl Context {
	/// Prepares `swapchain_handle` for the frame of `sequence_index` and returns the key that presents it.
	///
	/// A display-synced swapchain takes the update its display link delivered during the window event wait, keeps its
	/// drawable for the sequence's presentation, and reports when the frame will be shown. It returns `None` when no
	/// update arrived; see [`crate::context::Context::swapchain_ready`]. When [`Swapchain::direct_drawable`] is `true`,
	/// an immediate swapchain also takes its drawable here so commands render directly into it, falling back to a proxy
	/// image only if Core Animation yields no drawable (such as for an unshown background window). Otherwise frames
	/// render into the sequence's proxy image, which presentation copies into the drawable.
	pub(crate) fn acquire_swapchain_image_for_sequence(
		&mut self,
		sequence_index: u8,
		swapchain_handle: graphics_hardware_interface::SwapchainHandle,
	) -> Option<crate::submission::frame::SwapchainAcquisition> {
		// Update the layer extent here so drawables taken at acquisition or submission already have the frame's size.
		// update_layer_extent only calls setDrawableSize when the size actually changed, avoiding unnecessary drawable
		// pool invalidation.
		let swapchain = &mut self.swapchains[swapchain_handle.index() as usize];
		swapchain.drawables[sequence_index as usize] = None;
		let extent = update_layer_extent(&swapchain.layer, &swapchain.view);
		swapchain.extent = extent;
		let direct_drawable = swapchain.direct_drawable;
		let nonzero_extent = extent.width() > 0 && extent.height() > 0;

		// A display-linked swapchain keeps the drawable for the sequence's presentation. A drawable handed out before the
		// window resized has the old extent, so it is released and the frame skipped; the link hands out one at the new
		// extent on the next refresh.
		let mut needs_proxy_images = !direct_drawable && nonzero_extent;
		let target_present_time = if nonzero_extent {
			match &swapchain.display_link {
				Some(display_link) => {
					let update = display_link.take().filter(|update| {
						let texture = update.drawable().texture();
						texture.width() as u32 == extent.width() && texture.height() as u32 == extent.height()
					})?;
					swapchain.drawables[sequence_index as usize] = Some(update.drawable());
					host_time_to_instant(update.targetPresentationTimestamp())
				}
				None if direct_drawable => {
					// SAFETY: The pool is created and drained on this thread, so the drawable's autoreleased reference
					// does not outlive this scope and only the returned `Retained` keeps it from the layer's pool.
					let drawable = {
						let _pool = unsafe { NSAutoreleasePool::new() };
						swapchain.layer.nextDrawable().filter(|drawable| {
							let texture = drawable.texture();
							texture.width() as u32 == extent.width() && texture.height() as u32 == extent.height()
						})
					};
					match drawable {
						Some(drawable) => swapchain.drawables[sequence_index as usize] = Some(drawable),
						None => needs_proxy_images = true,
					}
					None
				}
				None => None,
			}
		} else {
			None
		};

		// A zero-sized window has nothing to render, and Metal cannot create an empty texture.
		if needs_proxy_images {
			self.update_swapchain_images(swapchain_handle, extent);
		}
		// The layer hands out another drawable each frame, so the sets that read the swapchain name this frame's. The other
		// sequences may still be drawing theirs and keep their entries.
		if direct_drawable && nonzero_extent {
			let swapchain = crate::resources::swapchain::SwapchainHandle::from_index(swapchain_handle.index());
			self.rewrite_descriptors_for_handle(PrivateHandles::Swapchain(swapchain), Some(sequence_index));
		}
		let swapchain = &mut self.swapchains[swapchain_handle.index() as usize];

		let bits = swapchain.last_presented_time.load(std::sync::atomic::Ordering::Acquire);
		// While nothing new reaches the screen, as when the window is minimized, the presented time stays the same.
		// Reconverting it would jitter, and the frame clock would take each jitter for a new presentation.
		if swapchain.presented_instant.is_none_or(|(converted, _)| converted != bits) {
			// Metal reports zero until something was shown, and a presented time never lies ahead.
			let presented_time = f64::from_bits(bits);
			swapchain.presented_instant = host_time_to_instant(presented_time)
				.filter(|instant| presented_time > 0.0 && *instant <= std::time::Instant::now())
				.map(|instant| (bits, instant));
		}

		Some(crate::submission::frame::SwapchainAcquisition {
			present_key: graphics_hardware_interface::PresentKey {
				image_index: 0,
				sequence_index,
				swapchain: swapchain_handle,
			},
			extent,
			present_time: swapchain.presented_instant.map(|(_, instant)| instant),
			target_present_time,
			view_pose: None,
		})
	}

	/// Gives every frame sequence of `swapchain_handle` an image at `extent`, creating missing ones and resizing the rest.
	///
	/// Sequences above the context's frame count get no image, so they cost no memory until frames in flight grow.
	fn update_swapchain_images(&mut self, swapchain_handle: graphics_hardware_interface::SwapchainHandle, extent: Extent) {
		let uses = self.swapchains[swapchain_handle.index() as usize].uses;
		let mut changed = false;
		for sequence_index in 0..self.frames as usize {
			match self.swapchains[swapchain_handle.index() as usize].images[sequence_index] {
				Some(image) => changed |= self.resize_image_internal(image, extent, None),
				None => {
					let description = ImageDescription::new(
						&image_builder::Builder::new(SWAPCHAIN_FORMAT, uses | Uses::BlitSource).extent(extent),
					);
					let image = self.create_image_resource(Some("Swapchain Image"), description);
					self.swapchains[swapchain_handle.index() as usize].images[sequence_index] = Some(self.images.add(image).1);
					changed = true;
				}
			}
		}

		if changed {
			// Swapchain descriptors resolve to these images when encoded, so only a new backing invalidates them.
			let swapchain = crate::resources::swapchain::SwapchainHandle::from_index(swapchain_handle.index());
			self.rewrite_descriptors_for_handle(PrivateHandles::Swapchain(swapchain), None);
		}
	}
}

/// Converts a Core Animation host time, such as a drawable's presented time or a display link's target time, into an
/// `Instant`.
///
/// Both clocks derive from `mach_absolute_time`, so the conversion is an offset from now, into the past or the future.
/// Returns `None` when the offset does not fit an `Instant`.
fn host_time_to_instant(host_time: f64) -> Option<std::time::Instant> {
	let now = std::time::Instant::now();
	let offset = host_time - objc2_quartz_core::CACurrentMediaTime();
	if !offset.is_finite() {
		return None;
	}
	let magnitude = std::time::Duration::try_from_secs_f64(offset.abs()).ok()?;
	if offset >= 0.0 {
		now.checked_add(magnitude)
	} else {
		now.checked_sub(magnitude)
	}
}
