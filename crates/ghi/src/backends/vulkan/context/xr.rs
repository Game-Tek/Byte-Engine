//! The context's XR display: its session, its view swapchains, and the acquisition and release of their images.
//!
//! View swapchains are ordinary entries of the context's swapchain table, so recording and descriptors resolve their
//! acquired images exactly as they resolve a window's. Only acquisition, presentation, and destruction differ, and they
//! call in here. See [XR](/docs/reference/xr).

use super::*;

impl Context {
	/// Returns the XR session, creating it on first use when the device was created through an XR runtime.
	///
	/// A session that fails to start is logged once, and the context then behaves as if it had no XR display.
	#[cfg(feature = "xr")]
	pub(crate) fn xr_session(&mut self) -> Option<&mut crate::backends::vulkan::openxr::Session> {
		if self.xr.is_none() && !self.xr_failed {
			let (connection, binding) = self.device.xr.as_ref()?;
			match crate::backends::vulkan::openxr::Session::new(connection, *binding) {
				Ok(session) => self.xr = Some(session),
				Err(error) => {
					self.xr_failed = true;
					log::warn!(
						"Failed to start the XR session ({error}). The most likely cause is that another application holds the headset. Close it and restart the application."
					);
				}
			}
		}
		self.xr.as_mut()
	}

	/// Binds the swapchain of one XR display view, wrapping the runtime's images like a window's native images.
	pub(super) fn bind_xr_view(
		&mut self,
		target: crate::context::SwapchainTarget<'_>,
		uses: crate::Uses,
	) -> graphics_hardware_interface::SwapchainHandle {
		let crate::context::SwapchainTarget::XrView(view) = target else {
			unreachable!("windows bind through their surface");
		};
		#[cfg(feature = "xr")]
		{
			let created = self.xr_session().map(|session| session.create_view_swapchain(view));
			let (extent, vk_images, storage) = match created {
				Some(Ok(created)) => created,
				Some(Err(error)) => panic!(
					"Failed to create the swapchain of XR view {view} ({error}). The most likely cause is that the runtime offers no sRGB color format. Use a runtime that offers `B8G8R8A8_SRGB` images."
				),
				None => panic!(
					"Failed to bind XR view {view}. The most likely cause is that the device has no XR display. Bind XR views only when `xr_display` returns a display."
				),
			};
			assert!(
				vk_images.len() <= MAX_SWAPCHAIN_IMAGES,
				"The XR runtime gave a view more images than the backend tracks. The most likely cause is a runtime that buffers deeper than MAX_SWAPCHAIN_IMAGES. Raise MAX_SWAPCHAIN_IMAGES."
			);
			// Images that can't take storage writes are written through proxy images, which presentation copies in, as
			// for a window whose surface refuses a use.
			let uses_proxy_images = uses.contains(crate::Uses::Storage) && !storage;
			let requested_usage = into_vk_image_usage_flags(uses, crate::backends::vulkan::swapchain::SWAPCHAIN_FORMAT);
			let native_usage = if uses_proxy_images {
				vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::COLOR_ATTACHMENT
			} else {
				requested_usage
			};
			let native_uses = if uses_proxy_images {
				crate::Uses::TransferDestination | crate::Uses::RenderTarget
			} else {
				uses
			};
			let proxy = image::Builder::new(crate::backends::vulkan::swapchain::SWAPCHAIN_FORMAT, uses)
				.name("XR View Proxy Image")
				.extent(extent);
			let mut native_images = [ImageHandle::from_index(u64::MAX - 1); MAX_SWAPCHAIN_IMAGES];
			let mut images = native_images;
			for (index, &vk_image) in vk_images.iter().enumerate() {
				let previous = index.checked_sub(1);
				// The runtime creates sRGB images with a mutable format, and the engine writes them through a UNORM view.
				let image = self.swapchain_image(
					vk_image,
					crate::backends::vulkan::swapchain::SWAPCHAIN_FORMAT,
					native_uses,
					native_usage,
				);
				native_images[index] = self.push_image(previous.map(|previous| native_images[previous]), image);
				images[index] = if uses_proxy_images {
					self.create_image_internal(previous.map(|previous| images[previous]), &proxy)
				} else {
					native_images[index]
				};
			}
			let swapchain_handle = graphics_hardware_interface::SwapchainHandle::from_index(self.swapchains.len() as u64);
			self.swapchains.push(Swapchain {
				surface: vk::SurfaceKHR::null(),
				swapchain: vk::SwapchainKHR::null(),
				acquire_synchronizers: [SynchronizerHandle::from_index(u64::MAX - 1); MAX_FRAMES_IN_FLIGHT],
				submit_synchronizers: [SynchronizerHandle::from_index(u64::MAX - 1); MAX_SWAPCHAIN_IMAGES],
				images,
				native_images,
				uses_proxy_images,
				uses,
				native_image_usage: native_usage,
				needs_recreation: false,
				acquired_image_indices: [0; MAX_FRAMES_IN_FLIGHT],
				acquire_wait_stages: [vk::PipelineStageFlags2::NONE; MAX_FRAMES_IN_FLIGHT],
				extent: vk::Extent2D::default().width(extent.width()).height(extent.height()),
				vk_present_mode: vk::PresentModeKHR::FIFO,
				min_image_count: vk_images.len() as u32,
				max_image_count: vk_images.len() as u32,
				desired_image_count: None,
				present_interval: None,
				next_present_slot: None,
				feedback: Default::default(),
				present_id: 0,
				present_time_domain: None,
				shown_present: None,
				window_extent: vk::Extent2D::default(),
				xr_view: Some(view),
			});
			swapchain_handle
		}
		#[cfg(not(feature = "xr"))]
		{
			let _ = uses;
			panic!(
				"Failed to bind XR view {view}. The most likely cause is that the engine was built without its `xr` feature. Bind XR views only when `xr_display` returns a display."
			);
		}
	}

	/// Acquires the image of XR view `view` for frame `frame_index`, waiting for the runtime's frame when it's the first
	/// view acquired in that frame.
	///
	/// Returns `None` while the display isn't shown, and when the runtime won't show this frame.
	#[cfg_attr(not(feature = "xr"), allow(unused_variables))]
	pub(super) fn acquire_xr_view(
		&mut self,
		frame_index: u64,
		sequence_index: u8,
		swapchain_handle: graphics_hardware_interface::SwapchainHandle,
		view: usize,
	) -> Option<crate::submission::frame::SwapchainAcquisition> {
		#[cfg(feature = "xr")]
		{
			let vk_queue_index = self.xr.as_ref()?.vk_queue_index;
			// The runtime may submit on the session's queue while it begins a frame or hands out an image.
			let queues = self.device.vk_queues.clone();
			let queue = queues[vk_queue_index].lock().expect(
				"Failed to lock the XR session's queue. The most likely cause is that another thread panicked while holding it.",
			);
			let (index, extent, pose, display_time) = self.xr.as_mut()?.acquire(frame_index, view)?;
			drop(queue);

			let swapchain = &mut self.swapchains[swapchain_handle.index() as usize];
			let changed = swapchain.acquired_image_indices[sequence_index as usize] != index as u8;
			swapchain.acquired_image_indices[sequence_index as usize] = index as u8;
			swapchain.acquire_wait_stages[sequence_index as usize] = vk::PipelineStageFlags2::NONE;
			let image = swapchain.native_images[index as usize];
			let first_image = swapchain.images[0];
			if changed {
				self.invalidate_descriptors(crate::backends::vulkan::Handles::Image(first_image));
			}
			// The runtime's waited image is ready to overwrite, and nothing it held needs to survive.
			self.states.insert(
				crate::backends::vulkan::Handles::Image(image),
				TransitionState::new(
					vk::PipelineStageFlags2::NONE,
					vk::AccessFlags2::NONE,
					vk::ImageLayout::UNDEFINED,
				),
			);
			Some(crate::submission::frame::SwapchainAcquisition {
				present_key: graphics_hardware_interface::PresentKey {
					image_index: index as u8,
					sequence_index,
					swapchain: swapchain_handle,
				},
				extent,
				present_time: None,
				target_present_time: Some(display_time),
				view_pose: Some(pose),
			})
		}
		#[cfg(not(feature = "xr"))]
		None
	}
}
