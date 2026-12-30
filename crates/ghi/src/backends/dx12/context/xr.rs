//! The DX12 context's XR display: the GPU the runtime names, the session, and the acquisition and release of view
//! images.
//!
//! View swapchains are ordinary entries of the context's swapchain table whose backbuffers are the runtime's images,
//! so recording, proxy copies, and render targets resolve them exactly as they resolve a window's. Only binding,
//! acquisition, presentation, and destruction differ, and they call in here. The runtime-agnostic part is
//! [`crate::backends::openxr`]. See [XR](/docs/reference/xr).

use windows::Win32::Graphics::Direct3D12::{
	D3D12_BARRIER_ACCESS_COPY_DEST, D3D12_BARRIER_ACCESS_COPY_SOURCE, D3D12_RESOURCE_BARRIER, D3D12_RESOURCE_BARRIER_0,
	D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_BARRIER_FLAG_NONE, D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
	D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE,
	D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATES, D3D12_RESOURCE_TRANSITION_BARRIER,
};

use super::*;

/// The sRGB formats a view's images may have, in the order they're preferred. The backend writes only BGRA images.
#[cfg(feature = "xr")]
const VIEW_FORMATS: [u32; 1] = [windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_B8G8R8A8_UNORM_SRGB.0 as u32];

impl TextureBarrierState {
	/// The state the runtime hands a view image out in and takes it back in: render target layout, with no work of
	/// the backend's to wait for. OpenXR's `XR_KHR_D3D12_enable` requires it for color images.
	pub(crate) const XR_VIEW: Self = Self::new(
		D3D12_BARRIER_SYNC_NONE,
		D3D12_BARRIER_ACCESS_NO_ACCESS,
		D3D12_BARRIER_LAYOUT_RENDER_TARGET,
	);

	/// Returns the legacy resource state for this state, for the images an XR runtime moves with legacy barriers.
	///
	/// Copies here use the common layout and differ only by access, so access decides first. Only the states a view
	/// image passes through map to their own legacy state.
	fn legacy_state(self) -> D3D12_RESOURCE_STATES {
		if self.access == D3D12_BARRIER_ACCESS_COPY_DEST {
			D3D12_RESOURCE_STATE_COPY_DEST
		} else if self.access == D3D12_BARRIER_ACCESS_COPY_SOURCE {
			D3D12_RESOURCE_STATE_COPY_SOURCE
		} else if self.layout == D3D12_BARRIER_LAYOUT_RENDER_TARGET {
			D3D12_RESOURCE_STATE_RENDER_TARGET
		} else {
			D3D12_RESOURCE_STATE_COMMON
		}
	}
}

impl Swapchain {
	/// The state the swapchain's images must be left in at the end of a frame: present layout for a window, and the
	/// state the runtime takes them back in for an XR view.
	pub(crate) fn shown_state(&self) -> TextureBarrierState {
		match self.native {
			Native::Window { .. } => TextureBarrierState::PRESENT,
			Native::XrView(_) => TextureBarrierState::XR_VIEW,
		}
	}
}

impl Context {
	/// Returns whether the resource `key` names is one of an XR view's images, which take legacy barriers.
	pub(crate) fn is_xr_view_image(&self, key: usize) -> bool {
		self.swapchains
			.iter()
			.filter(|swapchain| matches!(swapchain.native, Native::XrView(_)))
			.flat_map(|swapchain| swapchain.backbuffers.iter().flatten())
			.any(|resource| Self::native_resource_key(resource) == key)
	}

	/// Builds the legacy transition of an XR view image from `before` to `after`.
	pub(crate) fn legacy_texture_barrier(
		resource: &ID3D12Resource,
		before: TextureBarrierState,
		after: TextureBarrierState,
	) -> D3D12_RESOURCE_BARRIER {
		D3D12_RESOURCE_BARRIER {
			Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
			Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
			Anonymous: D3D12_RESOURCE_BARRIER_0 {
				Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
					pResource: std::mem::ManuallyDrop::new(Some(resource.clone())),
					Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
					StateBefore: before.legacy_state(),
					StateAfter: after.legacy_state(),
				}),
			},
		}
	}

	/// Returns the XR view `swapchain_handle` shows, or `None` for a window's swapchain.
	pub(crate) fn xr_view_of(&self, swapchain_handle: SwapchainHandle) -> Option<usize> {
		match self.swapchains.get(swapchain_handle.index() as usize)?.native {
			Native::XrView(view) => Some(view),
			Native::Window { .. } => None,
		}
	}

	/// Returns the adapter the headset is connected to, which the device must be created on.
	#[cfg(feature = "xr")]
	pub(super) fn xr_adapter(
		connection: &crate::backends::openxr::Connection<openxr::D3D12>,
	) -> Result<IUnknown, &'static str> {
		const UNAVAILABLE: &str = "Failed to find the GPU the headset is connected to. The most likely cause is that the XR runtime names an adapter DXGI doesn't list. Restart the runtime, or set `render.ghi.features.xr` to `false`.";
		let luid = connection.requirements.adapter_luid;
		// SAFETY: Creating a factory has no preconditions.
		let factory = unsafe { CreateDXGIFactory2::<IDXGIFactory4>(DXGI_CREATE_FACTORY_FLAGS(0)) }.or(Err(UNAVAILABLE))?;
		// SAFETY: The factory is live, and the LUID is plain data the runtime reported.
		let adapter = unsafe {
			factory.EnumAdapterByLuid::<windows::Win32::Graphics::Dxgi::IDXGIAdapter1>(windows::Win32::Foundation::LUID {
				LowPart: luid.LowPart,
				HighPart: luid.HighPart,
			})
		}
		.or(Err(UNAVAILABLE))?;
		adapter.cast().or(Err(UNAVAILABLE))
	}

	/// Returns the XR session, starting it on the raster queue on first use when the device was created for an XR
	/// runtime.
	#[cfg(feature = "xr")]
	pub(crate) fn xr_session(&mut self) -> Option<&mut crate::backends::openxr::Session<openxr::D3D12>> {
		let (connection, queues, device) = (self.xr_connection.as_ref(), &self.queues, &self.device);
		self.xr_session.start_with(|| {
			let (queue_index, queue) = queues
				.iter()
				.enumerate()
				.find(|(_, queue)| queue.workloads.intersects(WorkloadTypes::RASTER))?;
			let info = openxr::d3d::SessionCreateInfoD3D12 {
				device: device.as_raw().cast(),
				queue: queue.queue.as_raw().cast(),
			};
			// SAFETY: The device was created on the adapter the connection named, and the queue is one of its queues;
			// both outlive the session, which is declared before them.
			Some(unsafe { crate::backends::openxr::Session::new(connection?, &info, queue_index) })
		})
	}

	/// Binds the swapchain of one XR display view, keeping the runtime's images as its backbuffers.
	///
	/// The images take no storage writes; the swapchain's proxy image takes them, and presentation copies it in, as
	/// for a window.
	#[cfg_attr(not(feature = "xr"), allow(unused_variables))]
	pub(super) fn bind_xr_view(&mut self, view: usize, uses: Uses) -> SwapchainHandle {
		#[cfg(feature = "xr")]
		{
			let created = self.xr_session().map(|session| {
				let queue_index = session.queue_index;
				session
					.create_view_swapchain(view, &VIEW_FORMATS, false)
					.map(|created| (created, queue_index))
			});
			let ((extent, images, _), queue_index) = match created {
				Some(Ok(created)) => created,
				Some(Err(error)) => panic!(
					"Failed to create the swapchain of XR view {view} ({error}). The most likely cause is that the runtime offers no BGRA sRGB format. Use a runtime that offers `DXGI_FORMAT_B8G8R8A8_UNORM_SRGB` images."
				),
				None => panic!(
					"Failed to bind XR view {view}. The most likely cause is that the device has no XR display. Bind XR views only when `xr_display` returns a display."
				),
			};
			assert!(
				images.len() <= 8,
				"The XR runtime gave a view more images than the backend tracks. The most likely cause is a runtime that buffers deeper than eight images. Raise the backbuffer count of DX12 swapchains."
			);
			// The runtime keeps its own reference to each image; ours lasts as long as the swapchain entry.
			let backbuffers = std::array::from_fn(|index| {
				images
					.get(index)
					// SAFETY: The runtime returned live textures, which stay valid until its swapchain is destroyed.
					.and_then(|image| unsafe { ID3D12Resource::from_raw_borrowed(image) })
					.cloned()
			});
			self.swapchains.push(Swapchain {
				native: Native::XrView(view),
				extent,
				image_count: images.len() as u8,
				desired_image_count: None,
				next_image_index: 0,
				present_mode: PresentationModes::FIFO,
				image: None,
				proxy_uses: uses,
				proxy_resource_uses: Uses::empty(),
				backbuffers,
				acquired_image_indices: [0; 8],
				acquired_sequences: [false; 8],
				queue_handle: QueueHandle::from_index(queue_index as u64),
				present_interval: None,
				next_present_slot: None,
				flags: DXGI_SWAP_CHAIN_FLAG(0),
				allows_tearing: false,
				frame_latency: 0,
				sync_interval: 0,
				refresh: None,
				shown_instant: None,
				last_target: None,
			});
			SwapchainHandle::from_index((self.swapchains.len() - 1) as u64)
		}
		#[cfg(not(feature = "xr"))]
		panic!(
			"Failed to bind XR view {view}. The most likely cause is that the engine was built without its `xr` feature. Bind XR views only when `xr_display` returns a display."
		);
	}

	/// Acquires the image of XR view `view` for frame `frame_index`, waiting for the runtime's frame when it's the first
	/// view acquired in that frame.
	///
	/// Returns `None` while the display isn't shown, and when the runtime won't show this frame.
	#[cfg_attr(not(feature = "xr"), allow(unused_variables))]
	pub(crate) fn acquire_xr_view(
		&mut self,
		frame_index: u64,
		sequence_index: u8,
		swapchain_handle: SwapchainHandle,
		view: usize,
	) -> Option<crate::submission::frame::SwapchainAcquisition> {
		#[cfg(feature = "xr")]
		{
			let (index, extent, pose, display_time) = self.xr_session.running()?.acquire(frame_index, view)?;
			let swapchain = &mut self.swapchains[swapchain_handle.index() as usize];
			swapchain.acquired_image_indices[sequence_index as usize] = index as u8;
			swapchain.acquired_sequences[sequence_index as usize] = true;
			let resource = swapchain.backbuffers[index as usize].clone()?;
			// The runtime hands the image out in its render target state, whatever the backend last left it in.
			self.image_states
				.insert(Self::native_resource_key(&resource), TextureBarrierState::XR_VIEW);
			Some(crate::submission::frame::SwapchainAcquisition {
				present_key: PresentKey {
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

	/// Hands XR view `view`'s image back to the runtime after the frame's command lists entered the queue, which ends
	/// the runtime's frame once every acquired view is back.
	#[cfg_attr(not(feature = "xr"), allow(unused_variables))]
	pub(super) fn release_xr_view(&mut self, swapchain_index: usize, view: usize) {
		// The runtime may submit on the session's queue while it takes the image back and ends the frame.
		self.untracked_present_work = true;
		#[cfg(feature = "xr")]
		if let Some(session) = self.xr_session.running() {
			session.release(view);
		}
		self.swapchains[swapchain_index].acquired_sequences = [false; 8];
	}
}
