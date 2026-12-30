use objc2_foundation::NSAutoreleasePool;
use objc2_metal::MTLTexture as _;

use super::super::*;

impl Context {
	/// Samples Core Animation host wall time (`CACurrentMediaTime`, in seconds) alongside the calling thread's on-CPU
	/// execution time (`CLOCK_THREAD_CPUTIME_ID`, in nanoseconds).
	///
	/// Bracketing the post-acquire window (`take_drawable` → composition recording → `present`) with this pair
	/// separates genuine CPU work from off-CPU blocking (OS preemption, AppKit contention, lock waits, or I/O) without
	/// requiring `unsafe` code in higher layers.
	pub fn sample_host_and_thread_cpu_time() -> (f64, u64) {
		// Darwin `<_time.h>` ABI constant for `_CLOCK_THREAD_CPUTIME_ID`.
		const CLOCK_THREAD_CPUTIME_ID: u32 = 16;
		unsafe extern "C" {
			fn clock_gettime_nsec_np(clock_id: u32) -> u64;
		}
		let wall_s = objc2_quartz_core::CACurrentMediaTime();
		// SAFETY: `clock_gettime_nsec_np` is a thread-safe Darwin libSystem read that takes a clock ID by value.
		let thread_cpu_ns = unsafe { clock_gettime_nsec_np(CLOCK_THREAD_CPUTIME_ID) };
		(wall_s, thread_cpu_ns)
	}

	/// Starts collecting presentation results and drains the ones received since the last poll without locking.
	/// Each result identifies the submitted frame and the time from reserving its slot after the GPU
	/// reuse wait until display. A dropped drawable reports no duration. Poll before each acquisition.
	pub fn presentation_feedback(
		&mut self,
		handle: crate::SwapchainHandle,
	) -> impl Iterator<Item = (u64, Option<std::time::Duration>)> + '_ {
		let presentation = &self.swapchains[handle.index() as usize].presentation;
		presentation.enable_feedback();
		std::iter::from_fn(move || presentation.pop_feedback())
	}

	/// Whether this window can render its last pass directly into a display-link drawable.
	pub fn can_defer_drawable(&self, handle: crate::SwapchainHandle) -> bool {
		let swapchain = &self.swapchains[handle.index() as usize];
		swapchain.display_link.is_some()
	}

	/// Reserves the frame slot and reports its extent without consuming a display update.
	/// Call [`Self::take_drawable`] before recording any work that accesses the window.
	pub fn reserve_drawable(
		&mut self,
		frame: crate::submission::queue::FrameRequest<'_>,
		handle: crate::SwapchainHandle,
	) -> Option<crate::submission::frame::SwapchainAcquisition> {
		if !self.can_defer_drawable(handle) {
			return None;
		}
		let sequence = graphics_hardware_interface::FrameKey::new(frame.index, self.frames).sequence_index;
		let sync = super::super::synchronizer_for_sequence(&self.synchronizers, frame.synchronizer, sequence);
		self.wait_for_private_synchronizer(sync);
		self.acquire_swapchain_image_for_sequence(sequence, handle, true)
	}

	/// Binds the pending drawable to a reserved sequence. Drop stale updates after a resize.
	pub fn take_drawable(&mut self, key: crate::PresentKey) -> Option<std::time::Instant> {
		let swapchain = &mut self.swapchains[key.swapchain.index() as usize];
		let update = swapchain.display_link.as_ref()?.take()?;
		let drawable = update.drawable();
		let texture = drawable.texture();
		if texture.width() != swapchain.extent.width() as usize || texture.height() != swapchain.extent.height() as usize {
			return None;
		}
		let target = host_time_to_instant(update.targetPresentationTimestamp())?;
		// All drawable accesses are in the final graphics batch, behind waitForDrawable.
		// A non-framebuffer-only drawable can support the debug overlay's compute writes.
		let sequence = key.sequence_index as usize;
		let direct = !swapchain.uses.intersects(Uses::Storage) || texture.usage().contains(mtl::MTLTextureUsage::ShaderWrite);
		swapchain.direct_drawable[sequence] = direct;
		swapchain.drawables[sequence] = Some(drawable);
		swapchain.drawable_generation[sequence] = swapchain.drawable_generation[sequence].wrapping_add(1);
		if !direct {
			let extent = swapchain.extent;
			self.update_swapchain_images(key.swapchain, extent);
		}
		Some(target)
	}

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
		defer: bool,
	) -> Option<crate::submission::frame::SwapchainAcquisition> {
		// Update the layer extent here so drawables taken at acquisition or submission already have the frame's size.
		// update_layer_extent only calls setDrawableSize when the size actually changed, avoiding unnecessary drawable
		// pool invalidation.
		let swapchain = &mut self.swapchains[swapchain_handle.index() as usize];
		swapchain.reserved_at[sequence_index as usize] = objc2_quartz_core::CACurrentMediaTime();
		swapchain.drawables[sequence_index as usize] = None;
		let extent = update_layer_extent(&swapchain.layer, &swapchain.view);
		swapchain.extent = extent;
		let (direct_drawable, _) = super::super::traits::swapchain_drawable_policy(swapchain.uses);
		swapchain.direct_drawable[sequence_index as usize] = direct_drawable;
		let nonzero_extent = extent.width() > 0 && extent.height() > 0;

		// A display-linked swapchain keeps the drawable for the sequence's presentation. A drawable handed out before the
		// window resized has the old extent, so it is released and the frame skipped; the link hands out one at the new
		// extent on the next refresh.
		let mut needs_proxy_images = !defer && !direct_drawable && nonzero_extent;
		let target_present_time = if nonzero_extent {
			match &swapchain.display_link {
				Some(_) if defer => None,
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
		let swapchain = &mut self.swapchains[swapchain_handle.index() as usize];
		// Advance the sequence's drawable generation so any descriptor set bound this frame refreshes lazily.
		if !defer && nonzero_extent {
			let sequence = sequence_index as usize;
			swapchain.drawable_generation[sequence] = swapchain.drawable_generation[sequence].wrapping_add(1);
		}

		let bits = swapchain
			.presentation
			.last_presented_time
			.load(std::sync::atomic::Ordering::Acquire);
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
			// Bound descriptor sets refresh their swapchain entries lazily when this generation advances.
			let swapchain = &mut self.swapchains[swapchain_handle.index() as usize];
			for generation in &mut swapchain.drawable_generation[..self.frames as usize] {
				*generation = generation.wrapping_add(1);
			}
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
