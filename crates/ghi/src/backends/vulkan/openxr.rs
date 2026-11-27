//! The OpenXR runtime behind the Vulkan backend's XR display.
//!
//! [`Connection`] reaches the runtime before any Vulkan object exists, because OpenXR's `XR_KHR_vulkan_enable2` creates
//! the Vulkan instance and device and picks the GPU. [`Session`] is the running display: the context creates it on first
//! use and drives it from acquisition and presentation, so nothing outside the backend sees OpenXR. See
//! [XR](/docs/reference/xr).

use std::time::{Duration, Instant};

use ash::vk::{self, Handle as _};
use openxr as xr;
use smallvec::SmallVec;
use utils::Extent;

use crate::platform::xr::{Control, ControlValue, Device, Display, Event, ViewPose};

/// The only view configuration the backend drives: one view per eye.
const VIEW_CONFIGURATION: xr::ViewConfigurationType = xr::ViewConfigurationType::PRIMARY_STEREO;

/// The `Connection` struct keeps the OpenXR instance and the headset it reports, so the Vulkan instance, device, and
/// session can all be created through it.
///
/// Create it with [`Connection::new`] before the Vulkan instance; the instance and every device made from it keep a clone.
#[derive(Clone)]
pub(crate) struct Connection {
	instance: xr::Instance,
	system: xr::SystemId,
}

impl Connection {
	/// Connects to the active OpenXR runtime and finds its headset, or logs why it can't and returns `None`.
	pub(crate) fn new() -> Option<Self> {
		// The versioned name is the one the runtime package installs; the unversioned one comes only with development files.
		// SAFETY: The OpenXR loader conforms to the specification, which is what the loaded entry points require.
		let entry = match unsafe { xr::Entry::load_from(std::path::Path::new("libopenxr_loader.so.1")) } {
			Ok(entry) => entry,
			Err(error) => {
				log::warn!(
					"Failed to open the OpenXR loader ({error}). The most likely cause is that it isn't installed. Install the `libopenxr-loader1` package, or set `render.ghi.features.xr` to `false`."
				);
				return None;
			}
		};
		let available = match entry.enumerate_extensions() {
			Ok(available) => available,
			Err(error) => {
				log::warn!(
					"Failed to reach an XR runtime ({error}). The most likely cause is that no OpenXR runtime is installed or active. Install one, such as Monado, and make it the active runtime, or set `render.ghi.features.xr` to `false`."
				);
				return None;
			}
		};
		if !available.khr_vulkan_enable2 {
			log::warn!(
				"Failed to use the XR runtime with Vulkan. The most likely cause is that the active OpenXR runtime has no `XR_KHR_vulkan_enable2` support. Use a runtime with Vulkan support, such as Monado or SteamVR."
			);
			return None;
		}
		let mut extensions = xr::ExtensionSet::default();
		extensions.khr_vulkan_enable2 = true;
		extensions.khr_convert_timespec_time = available.khr_convert_timespec_time;
		let application = xr::ApplicationInfo {
			application_name: "Byte Engine",
			application_version: 0,
			engine_name: "Byte Engine",
			engine_version: 0,
			api_version: xr::Version::new(1, 0, 0),
		};
		let instance = match entry.create_instance(&application, &extensions, &[]) {
			Ok(instance) => instance,
			Err(error) => {
				log::warn!(
					"Failed to create an XR instance ({error}). The most likely cause is that the OpenXR runtime's service isn't running. Start it, such as `monado-service`, before the application."
				);
				return None;
			}
		};
		let system = match instance.system(xr::FormFactor::HEAD_MOUNTED_DISPLAY) {
			Ok(system) => system,
			Err(error) => {
				log::warn!(
					"Failed to find a headset ({error}). The most likely cause is that the headset is unplugged or off. Connect it and restart the application."
				);
				return None;
			}
		};
		// The runtime requires the requirements query before it creates any Vulkan object.
		if let Err(error) = instance.graphics_requirements::<xr::Vulkan>(system) {
			log::warn!(
				"Failed to read the XR runtime's Vulkan requirements ({error}). The most likely cause is a runtime fault. Restart the runtime."
			);
			return None;
		}
		Some(Self { instance, system })
	}

	/// Creates the Vulkan instance through the runtime, which adds the instance extensions it needs to `create_info`.
	pub(crate) fn create_instance(
		&self,
		entry: &ash::Entry,
		create_info: &vk::InstanceCreateInfo,
	) -> Result<ash::Instance, &'static str> {
		let get_instance_proc_addr = get_instance_proc_addr(entry);
		// SAFETY: `create_info` is a valid instance create info chain for the duration of the call, and the runtime calls
		// back only into the loader's own `vkGetInstanceProcAddr`.
		let raw = unsafe {
			self.instance
				.create_vulkan_instance(self.system, get_instance_proc_addr, std::ptr::from_ref(create_info).cast())
		};
		let raw = match raw {
			Ok(Ok(raw)) => raw,
			Ok(Err(result)) => {
				return Err(super::instance::creation_error(
					vk::Result::from_raw(result),
					"Failed to create a Vulkan instance through the XR runtime",
				));
			}
			Err(_) => return Err("Failed to create a Vulkan instance through the XR runtime"),
		};
		// SAFETY: The runtime returned a live instance created by the loader `entry` wraps.
		Ok(unsafe { ash::Instance::load(entry.static_fn(), vk::Instance::from_raw(raw as u64)) })
	}

	/// Returns the GPU the headset is connected to, which the device must be created on.
	pub(crate) fn physical_device(&self, instance: &ash::Instance) -> Result<vk::PhysicalDevice, &'static str> {
		// SAFETY: `instance` was created through this connection's runtime.
		let raw = unsafe {
			self.instance
				.vulkan_graphics_device(self.system, instance.handle().as_raw() as xr::sys::platform::VkInstance)
		};
		raw.map(|raw| vk::PhysicalDevice::from_raw(raw as u64))
			.or(Err("Failed to find the GPU the headset is connected to"))
	}

	/// Creates the Vulkan device through the runtime, which adds the device extensions it needs to `create_info`.
	pub(crate) fn create_device(
		&self,
		entry: &ash::Entry,
		instance: &ash::Instance,
		physical_device: vk::PhysicalDevice,
		create_info: &vk::DeviceCreateInfo,
	) -> Result<ash::Device, &'static str> {
		// SAFETY: `create_info` is a valid device create info chain for the call, and `physical_device` is the one
		// `Self::physical_device` returned for `instance`.
		let raw = unsafe {
			self.instance.create_vulkan_device(
				self.system,
				get_instance_proc_addr(entry),
				physical_device.as_raw() as xr::sys::platform::VkPhysicalDevice,
				std::ptr::from_ref(create_info).cast(),
			)
		};
		let raw = match raw {
			Ok(Ok(raw)) => raw,
			Ok(Err(result)) => {
				return Err(super::instance::creation_error(
					vk::Result::from_raw(result),
					"Failed to create a Vulkan device through the XR runtime",
				));
			}
			Err(_) => return Err("Failed to create a Vulkan device through the XR runtime"),
		};
		// SAFETY: The runtime returned a live device of `physical_device`.
		Ok(unsafe { ash::Device::load(instance.fp_v1_0(), vk::Device::from_raw(raw as u64)) })
	}
}

/// Returns the loader's `vkGetInstanceProcAddr` in the form OpenXR takes.
fn get_instance_proc_addr(entry: &ash::Entry) -> xr::sys::platform::VkGetInstanceProcAddr {
	// SAFETY: Both are `vkGetInstanceProcAddr` with the same C ABI; OpenXR spells the handle and the result as opaque
	// pointers where ash uses typed handles of the same size.
	unsafe { std::mem::transmute(entry.static_fn().get_instance_proc_addr) }
}

/// The Vulkan objects the session binds to, taken from the device the connection created.
#[derive(Clone, Copy)]
pub(crate) struct GraphicsBinding {
	pub instance: vk::Instance,
	pub physical_device: vk::PhysicalDevice,
	pub device: vk::Device,
	pub queue_family_index: u32,
	pub queue_index: u32,
	/// The index into the device's queue locks of the queue the session submits on.
	pub vk_queue_index: usize,
}

/// The `ViewSwapchain` struct keeps one view's runtime swapchain and the frame state of its image, so presentation can
/// hand the image back.
struct ViewSwapchain {
	swapchain: xr::Swapchain<xr::Vulkan>,
	extent: Extent,
	acquired: bool,
}

/// The frame the runtime let the application render, from its wait until its end.
struct Frame {
	/// The index of the GHI frame the runtime frame belongs to, so every view acquired in that frame shares it.
	ghi_frame: u64,
	state: xr::FrameState,
	views: Vec<xr::View>,
}

/// The actions every controller layout binds, with one subaction path per hand.
struct Actions {
	set: xr::ActionSet,
	hands: [xr::Path; 2],
	/// Kept for the life of `grip_spaces`, which locate it; nothing reads it directly.
	_grip: xr::Action<xr::Posef>,
	/// Kept for the life of `aim_spaces`, which locate it; nothing reads it directly.
	_aim: xr::Action<xr::Posef>,
	grip_spaces: [xr::Space; 2],
	aim_spaces: [xr::Space; 2],
	trigger: xr::Action<f32>,
	trigger_click: xr::Action<bool>,
	trackpad: xr::Action<xr::Vector2f>,
	trackpad_click: xr::Action<bool>,
	trackpad_touch: xr::Action<bool>,
	grip_click: xr::Action<bool>,
	menu: xr::Action<bool>,
}

/// The `Session` struct runs the XR display for a context: its state, its frames, its view swapchains, and its input.
///
/// The context creates it on first use with [`Session::new`], acquires views through [`Session::acquire`], and hands
/// them back through [`Session::release`] after their submission.
pub(crate) struct Session {
	connection: Connection,
	session: xr::Session<xr::Vulkan>,
	waiter: xr::FrameWaiter,
	stream: xr::FrameStream<xr::Vulkan>,
	/// The tracking space views and poses are located in.
	space: xr::Space,
	/// The head, located in `space`.
	head: xr::Space,
	blend_mode: xr::EnvironmentBlendMode,
	display: Display,
	views: Vec<Option<ViewSwapchain>>,
	frame: Option<Frame>,
	state: xr::SessionState,
	running: bool,
	actions: Actions,
	controls: Vec<Control>,
	/// The last value reported for each control, in the order of `controls`.
	values: Vec<ControlValue>,
	/// Events found since the last poll, such as input sampled at acquisition.
	events: Vec<Event>,
	pub(crate) vk_queue_index: usize,
}

impl Session {
	/// Creates the session on `binding`'s device and queue, with its tracking space and controller actions.
	pub(crate) fn new(connection: &Connection, binding: GraphicsBinding) -> Result<Self, xr::sys::Result> {
		let instance = &connection.instance;
		// SAFETY: The handles are live objects of the device the connection created, and the queue is one of its queues.
		let (session, waiter, stream) = unsafe {
			instance.create_session::<xr::Vulkan>(
				connection.system,
				&xr::vulkan::SessionCreateInfo {
					instance: binding.instance.as_raw() as _,
					physical_device: binding.physical_device.as_raw() as _,
					device: binding.device.as_raw() as _,
					queue_family_index: binding.queue_family_index,
					queue_index: binding.queue_index,
				},
			)?
		};
		// The floor-level play area when the runtime has one, else the seated origin.
		let space_type = if session.enumerate_reference_spaces()?.contains(&xr::ReferenceSpaceType::STAGE) {
			xr::ReferenceSpaceType::STAGE
		} else {
			xr::ReferenceSpaceType::LOCAL
		};
		let space = session.create_reference_space(space_type, xr::Posef::IDENTITY)?;
		let head = session.create_reference_space(xr::ReferenceSpaceType::VIEW, xr::Posef::IDENTITY)?;
		let blend_mode = instance
			.enumerate_environment_blend_modes(connection.system, VIEW_CONFIGURATION)?
			.first()
			.copied()
			.unwrap_or(xr::EnvironmentBlendMode::OPAQUE);
		let display = Display {
			views: instance
				.enumerate_view_configuration_views(connection.system, VIEW_CONFIGURATION)?
				.iter()
				.map(|view| Extent::rectangle(view.recommended_image_rect_width, view.recommended_image_rect_height))
				.collect(),
		};
		let actions = Actions::new(instance, &session)?;
		let controls = controls();
		Ok(Self {
			connection: connection.clone(),
			views: display.views.iter().map(|_| None).collect(),
			display,
			session,
			waiter,
			stream,
			space,
			head,
			blend_mode,
			frame: None,
			state: xr::SessionState::UNKNOWN,
			running: false,
			values: controls.iter().map(|control| control.default).collect(),
			controls,
			actions,
			events: Vec::new(),
			vk_queue_index: binding.vk_queue_index,
		})
	}

	pub(crate) fn display(&self) -> &Display {
		&self.display
	}

	pub(crate) fn controls(&self) -> &[Control] {
		&self.controls
	}

	/// Creates the runtime swapchain of `view` and returns its images, which the context wraps as swapchain images.
	///
	/// The images are sRGB, created with a mutable format, so the context views them as UNORM and the engine writes the
	/// display-encoded bytes it writes to a window; the runtime then reads them as sRGB. Runtimes that can't make sRGB
	/// images storage images, as Vulkan allows only with extended usage, get images without it, and the returned flag is
	/// `false`: the context then renders into images of its own and copies them in.
	pub(crate) fn create_view_swapchain(&mut self, view: usize) -> Result<(Extent, Vec<vk::Image>, bool), xr::sys::Result> {
		let extent = self.display.views[view];
		let formats = self.session.enumerate_swapchain_formats()?;
		let format = [vk::Format::B8G8R8A8_SRGB, vk::Format::R8G8B8A8_SRGB]
			.into_iter()
			.find(|format| formats.contains(&(format.as_raw() as u32)))
			.ok_or(xr::sys::Result::ERROR_SWAPCHAIN_FORMAT_UNSUPPORTED)?;
		assert_eq!(
			format,
			vk::Format::B8G8R8A8_SRGB,
			"Failed to create an XR view swapchain in the engine's swapchain format. The most likely cause is that the runtime offers only RGBA sRGB images. Teach the backend to view RGBA images."
		);
		let create = |usage_flags| {
			self.session.create_swapchain(&xr::SwapchainCreateInfo {
				create_flags: xr::SwapchainCreateFlags::EMPTY,
				usage_flags: usage_flags
					| xr::SwapchainUsageFlags::COLOR_ATTACHMENT
					| xr::SwapchainUsageFlags::TRANSFER_DST
					| xr::SwapchainUsageFlags::SAMPLED
					| xr::SwapchainUsageFlags::MUTABLE_FORMAT,
				format: format.as_raw() as u32,
				sample_count: 1,
				width: extent.width(),
				height: extent.height(),
				face_count: 1,
				array_size: 1,
				mip_count: 1,
			})
		};
		let (swapchain, storage) = match create(xr::SwapchainUsageFlags::UNORDERED_ACCESS) {
			Ok(swapchain) => (swapchain, true),
			Err(xr::sys::Result::ERROR_FEATURE_UNSUPPORTED) => (create(xr::SwapchainUsageFlags::EMPTY)?, false),
			Err(error) => return Err(error),
		};
		let images = swapchain.enumerate_images()?.into_iter().map(vk::Image::from_raw).collect();
		self.views[view] = Some(ViewSwapchain {
			swapchain,
			extent,
			acquired: false,
		});
		Ok((extent, images, storage))
	}

	/// Destroys the runtime swapchain of `view`; its images go with it.
	pub(crate) fn destroy_view_swapchain(&mut self, view: usize) {
		self.views[view] = None;
	}

	/// Moves the session along the runtime's state changes and appends what the application must hear to `events`.
	pub(crate) fn poll(&mut self, events: &mut Vec<Event>) {
		events.append(&mut self.events);
		let mut buffer = xr::EventDataBuffer::new();
		loop {
			let event = match self.connection.instance.poll_event(&mut buffer) {
				Ok(Some(event)) => event,
				Ok(None) => break,
				Err(error) => {
					log::error!(
						"Failed to read the XR runtime's events ({error}). The most likely cause is that the runtime stopped. Restart it and the application."
					);
					events.push(Event::Closed);
					break;
				}
			};
			match event {
				xr::Event::SessionStateChanged(change) => self.change_state(change.state(), events),
				xr::Event::InstanceLossPending(_) => events.push(Event::Closed),
				_ => {}
			}
		}
	}

	/// Follows one session state change: begins and ends the session when the runtime asks, and reports visibility and
	/// focus as they change.
	fn change_state(&mut self, state: xr::SessionState, events: &mut Vec<Event>) {
		let previous = std::mem::replace(&mut self.state, state);
		match state {
			xr::SessionState::READY => match self.session.begin(VIEW_CONFIGURATION) {
				Ok(_) => self.running = true,
				Err(error) => {
					log::error!(
						"Failed to begin the XR session ({error}). The most likely cause is that the runtime lost the headset. Reconnect it and restart the application."
					);
					events.push(Event::Closed);
				}
			},
			xr::SessionState::VISIBLE if previous == xr::SessionState::FOCUSED => events.push(Event::Unfocused),
			xr::SessionState::VISIBLE => events.push(Event::Visible),
			xr::SessionState::FOCUSED => {
				if previous != xr::SessionState::VISIBLE {
					events.push(Event::Visible);
				}
				events.push(Event::Focused);
			}
			xr::SessionState::SYNCHRONIZED if matches!(previous, xr::SessionState::VISIBLE | xr::SessionState::FOCUSED) => {
				events.push(Event::Hidden);
			}
			xr::SessionState::STOPPING => {
				self.running = false;
				self.frame = None;
				if let Err(error) = self.session.end() {
					log::warn!(
						"Failed to end the XR session ({error}). The most likely cause is that the runtime already ended it. Nothing needs to change."
					);
				}
				events.push(Event::Hidden);
			}
			xr::SessionState::EXITING | xr::SessionState::LOSS_PENDING => events.push(Event::Closed),
			_ => {}
		}
	}

	/// Waits for the runtime's next frame when `ghi_frame` hasn't one yet, then acquires `view`'s image for it.
	///
	/// Returns the image index, the image's extent, the pose to render it from, and when the display shows it. Returns
	/// `None` while the session isn't running, and when the runtime marks the frame as not shown, which ends it empty.
	pub(crate) fn acquire(&mut self, ghi_frame: u64, view: usize) -> Option<(u32, Extent, ViewPose, Instant)> {
		if !self.running || self.views.get(view).is_none_or(Option::is_none) {
			return None;
		}
		if self.frame.as_ref().is_none_or(|frame| frame.ghi_frame != ghi_frame) {
			self.begin_frame(ghi_frame)?;
		}
		let frame = self.frame.as_ref()?;
		if !frame.state.should_render {
			return None;
		}
		let located = *frame.views.get(view)?;
		let display_time = frame.state.predicted_display_time;
		let swapchain = self.views[view].as_mut()?;
		let index = swapchain.swapchain.acquire_image().ok()?;
		swapchain.swapchain.wait_image(xr::Duration::INFINITE).ok()?;
		swapchain.acquired = true;
		Some((index, swapchain.extent, view_pose(&located), self.instant_of(display_time)))
	}

	/// Waits for the runtime's next frame, begins it, and locates its views and the controllers at its display time.
	/// A frame the runtime won't show ends here, empty.
	fn begin_frame(&mut self, ghi_frame: u64) -> Option<()> {
		let state = self.waiter.wait().ok()?;
		self.stream.begin().ok()?;
		if !state.should_render {
			// The runtime still expects every begun frame to end, with nothing to show.
			let _ = self.stream.end(state.predicted_display_time, self.blend_mode, &[]);
			self.frame = Some(Frame {
				ghi_frame,
				state,
				views: Vec::new(),
			});
			return Some(());
		}
		let (_, views) = self
			.session
			.locate_views(VIEW_CONFIGURATION, state.predicted_display_time, &self.space)
			.ok()?;
		self.frame = Some(Frame { ghi_frame, state, views });
		self.sample_input(state.predicted_display_time);
		Some(())
	}

	/// Hands `view`'s image back to the runtime once its rendering is submitted, and ends the frame when every acquired
	/// view is back. The caller holds the queue's lock, which the runtime may use.
	pub(crate) fn release(&mut self, view: usize) {
		let Some(swapchain) = self.views.get_mut(view).and_then(Option::as_mut) else {
			return;
		};
		if !std::mem::take(&mut swapchain.acquired) {
			return;
		}
		if let Err(error) = swapchain.swapchain.release_image() {
			log::error!(
				"Failed to hand an XR view image back to the runtime ({error}). The most likely cause is that the session was lost. Restart the application."
			);
		}
		if self.views.iter().flatten().any(|swapchain| swapchain.acquired) {
			return;
		}
		self.end_frame();
	}

	/// Sends the frame's projection layer, with each view drawn from the pose it was located at.
	fn end_frame(&mut self) {
		let Some(frame) = self.frame.as_ref() else {
			return;
		};
		let projection_views = frame
			.views
			.iter()
			.zip(&self.views)
			.filter_map(|(located, swapchain)| {
				let swapchain = swapchain.as_ref()?;
				Some(
					xr::CompositionLayerProjectionView::new()
						.pose(located.pose)
						.fov(located.fov)
						.sub_image(
							xr::SwapchainSubImage::new()
								.swapchain(&swapchain.swapchain)
								.image_array_index(0)
								.image_rect(xr::Rect2Di {
									offset: xr::Offset2Di { x: 0, y: 0 },
									extent: xr::Extent2Di {
										width: swapchain.extent.width() as i32,
										height: swapchain.extent.height() as i32,
									},
								}),
						),
				)
			})
			.collect::<SmallVec<[_; 2]>>();
		let layer = xr::CompositionLayerProjection::new()
			.space(&self.space)
			.views(&projection_views);
		if let Err(error) = self
			.stream
			.end(frame.state.predicted_display_time, self.blend_mode, &[&layer])
		{
			log::error!(
				"Failed to send an XR frame ({error}). The most likely cause is that the session was lost. Restart the application."
			);
		}
	}

	/// Converts a runtime time to the monotonic clock `Instant` measures.
	fn instant_of(&self, time: xr::Time) -> Instant {
		let now = Instant::now();
		let Ok(runtime_now) = self.connection.instance.now() else {
			return now;
		};
		let ahead = time.as_nanos() - runtime_now.as_nanos();
		if ahead >= 0 {
			now + Duration::from_nanos(ahead as u64)
		} else {
			now.checked_sub(Duration::from_nanos(ahead.unsigned_abs())).unwrap_or(now)
		}
	}

	/// Reads every control at `time` and queues an input event for each one that changed. Only a focused session
	/// receives input.
	fn sample_input(&mut self, time: xr::Time) {
		if self.state != xr::SessionState::FOCUSED {
			return;
		}
		if self
			.session
			.sync_actions(&[xr::ActiveActionSet::new(&self.actions.set)])
			.is_err()
		{
			return;
		}
		let mut sampled = SmallVec::<[(Device, &'static str, ControlValue); 24]>::new();
		if let Ok(location) = self.head.locate(&self.space, time) {
			push_pose(&mut sampled, Device::Headset, "Position", "Orientation", &location);
		}
		for (hand, device) in [Device::LeftHand, Device::RightHand].into_iter().enumerate() {
			let actions = &self.actions;
			let path = actions.hands[hand];
			if let Ok(location) = actions.grip_spaces[hand].locate(&self.space, time) {
				push_pose(&mut sampled, device, "Position", "Orientation", &location);
			}
			if let Ok(location) = actions.aim_spaces[hand].locate(&self.space, time) {
				push_pose(&mut sampled, device, "AimPosition", "AimOrientation", &location);
			}
			let session = &self.session;
			let mut push = |name, value: Option<ControlValue>| {
				if let Some(value) = value {
					sampled.push((device, name, value));
				}
			};
			let active = |state: xr::ActionState<bool>| state.is_active.then_some(ControlValue::Bool(state.current_state));
			push(
				"Trigger",
				actions
					.trigger
					.state(session, path)
					.ok()
					.filter(|state| state.is_active)
					.map(|state| ControlValue::Float(state.current_state)),
			);
			push(
				"TriggerClick",
				actions.trigger_click.state(session, path).ok().and_then(active),
			);
			push(
				"Trackpad",
				actions
					.trackpad
					.state(session, path)
					.ok()
					.filter(|state| state.is_active)
					.map(|state| ControlValue::Vector2([state.current_state.x, state.current_state.y])),
			);
			push(
				"TrackpadClick",
				actions.trackpad_click.state(session, path).ok().and_then(active),
			);
			push(
				"TrackpadTouch",
				actions.trackpad_touch.state(session, path).ok().and_then(active),
			);
			push("Grip", actions.grip_click.state(session, path).ok().and_then(active));
			push("Menu", actions.menu.state(session, path).ok().and_then(active));
		}
		// Only values that changed reach the application, as other input sources record deltas.
		for (device, name, value) in sampled {
			let path = trigger_path(device, name);
			let Some(index) = self.controls.iter().position(|control| control.name == path) else {
				continue;
			};
			if self.values[index] != value {
				self.values[index] = value;
				self.events.push(Event::Input {
					device,
					control: path,
					value,
				});
			}
		}
	}
}

/// Queues a located pose as a position and an orientation control, leaving out what the runtime couldn't track.
fn push_pose(
	sampled: &mut SmallVec<[(Device, &'static str, ControlValue); 24]>,
	device: Device,
	position: &'static str,
	orientation: &'static str,
	location: &xr::SpaceLocation,
) {
	let flags = location.location_flags;
	if flags.contains(xr::SpaceLocationFlags::POSITION_VALID) {
		sampled.push((
			device,
			position,
			ControlValue::Vector3(engine_position(location.pose.position)),
		));
	}
	if flags.contains(xr::SpaceLocationFlags::ORIENTATION_VALID) {
		sampled.push((
			device,
			orientation,
			ControlValue::Quaternion(engine_orientation(location.pose.orientation)),
		));
	}
}

/// Converts a position from OpenXR's right-handed, −Z forward space to the engine's left-handed, +Z forward one.
fn engine_position(position: xr::Vector3f) -> [f32; 3] {
	[position.x, position.y, -position.z]
}

/// Converts an orientation the way [`engine_position`] converts positions: mirroring Z negates the rotation's X and Y.
fn engine_orientation(orientation: xr::Quaternionf) -> math::Quaternion {
	math::Quaternion::new(-orientation.x, -orientation.y, orientation.z, orientation.w)
}

/// Converts a located view to the pose and frustum the engine renders it from.
fn view_pose(view: &xr::View) -> ViewPose {
	// Mirroring Z keeps X and Y, so the frustum's left, right, up, and down edges stay where they are.
	ViewPose {
		position: engine_position(view.pose.position),
		orientation: engine_orientation(view.pose.orientation),
		tan_left: view.fov.angle_left.tan(),
		tan_right: view.fov.angle_right.tan(),
		tan_up: view.fov.angle_up.tan(),
		tan_down: view.fov.angle_down.tan(),
	}
}

/// The controls of each hand, in the order of [`LEFT_HAND`] and [`RIGHT_HAND`], with the value each has while untouched.
const HAND_CONTROLS: [(&str, ControlValue); 11] = [
	("Position", ControlValue::Vector3([0.0; 3])),
	("Orientation", ControlValue::Quaternion(IDENTITY)),
	("AimPosition", ControlValue::Vector3([0.0; 3])),
	("AimOrientation", ControlValue::Quaternion(IDENTITY)),
	("Trigger", ControlValue::Float(0.0)),
	("TriggerClick", ControlValue::Bool(false)),
	("Trackpad", ControlValue::Vector2([0.0; 2])),
	("TrackpadClick", ControlValue::Bool(false)),
	("TrackpadTouch", ControlValue::Bool(false)),
	("Grip", ControlValue::Bool(false)),
	("Menu", ControlValue::Bool(false)),
];

/// The input trigger paths of the left hand's controls, which input bindings name.
const LEFT_HAND: [&str; 11] = [
	"LeftHand.Position",
	"LeftHand.Orientation",
	"LeftHand.AimPosition",
	"LeftHand.AimOrientation",
	"LeftHand.Trigger",
	"LeftHand.TriggerClick",
	"LeftHand.Trackpad",
	"LeftHand.TrackpadClick",
	"LeftHand.TrackpadTouch",
	"LeftHand.Grip",
	"LeftHand.Menu",
];

/// The input trigger paths of the right hand's controls, in the order of [`LEFT_HAND`].
const RIGHT_HAND: [&str; 11] = [
	"RightHand.Position",
	"RightHand.Orientation",
	"RightHand.AimPosition",
	"RightHand.AimOrientation",
	"RightHand.Trigger",
	"RightHand.TriggerClick",
	"RightHand.Trackpad",
	"RightHand.TrackpadClick",
	"RightHand.TrackpadTouch",
	"RightHand.Grip",
	"RightHand.Menu",
];

/// The input trigger paths of the head's controls.
const HEADSET: [&str; 2] = ["Headset.Position", "Headset.Orientation"];

const IDENTITY: math::Quaternion = math::Quaternion {
	x: 0.0,
	y: 0.0,
	z: 0.0,
	w: 1.0,
};

/// Returns the input trigger path, such as `LeftHand.Trigger`, of `device`'s control `name`.
fn trigger_path(device: Device, name: &str) -> &'static str {
	let index = HAND_CONTROLS
		.iter()
		.position(|(control, _)| *control == name)
		.expect("every sampled control is listed");
	match device {
		Device::Headset => HEADSET[index],
		Device::LeftHand => LEFT_HAND[index],
		Device::RightHand => RIGHT_HAND[index],
	}
}

/// Lists every control the actions report, with the value it has while untouched.
fn controls() -> Vec<Control> {
	let head = HEADSET.iter().zip(&HAND_CONTROLS).map(|(path, (_, default))| Control {
		device: Device::Headset,
		name: path,
		default: *default,
	});
	let hand = |device, paths: &'static [&'static str; 11]| {
		paths.iter().zip(&HAND_CONTROLS).map(move |(path, (_, default))| Control {
			device,
			name: path,
			default: *default,
		})
	};
	head.chain(hand(Device::LeftHand, &LEFT_HAND))
		.chain(hand(Device::RightHand, &RIGHT_HAND))
		.collect()
}

impl Actions {
	/// Creates the controller actions, suggests their bindings for each supported controller layout, and attaches them
	/// to `session`.
	fn new(instance: &xr::Instance, session: &xr::Session<xr::Vulkan>) -> Result<Self, xr::sys::Result> {
		let set = instance.create_action_set("byte_engine", "Byte Engine", 0)?;
		let hands = [
			instance.string_to_path("/user/hand/left")?,
			instance.string_to_path("/user/hand/right")?,
		];
		let grip = set.create_action::<xr::Posef>("grip_pose", "Grip pose", &hands)?;
		let aim = set.create_action::<xr::Posef>("aim_pose", "Aim pose", &hands)?;
		let trigger = set.create_action::<f32>("trigger", "Trigger", &hands)?;
		let trigger_click = set.create_action::<bool>("trigger_click", "Trigger click", &hands)?;
		let trackpad = set.create_action::<xr::Vector2f>("trackpad", "Trackpad", &hands)?;
		let trackpad_click = set.create_action::<bool>("trackpad_click", "Trackpad click", &hands)?;
		let trackpad_touch = set.create_action::<bool>("trackpad_touch", "Trackpad touch", &hands)?;
		let grip_click = set.create_action::<bool>("grip_click", "Grip", &hands)?;
		let menu = set.create_action::<bool>("menu", "Menu", &hands)?;

		let path = |path: &str| instance.string_to_path(path);
		let mut vive = Vec::new();
		let mut simple = Vec::new();
		for side in ["left", "right"] {
			let input = |name: &str| path(&format!("/user/hand/{side}/input/{name}"));
			vive.extend([
				xr::Binding::new(&grip, input("grip/pose")?),
				xr::Binding::new(&aim, input("aim/pose")?),
				xr::Binding::new(&trigger, input("trigger/value")?),
				xr::Binding::new(&trigger_click, input("trigger/click")?),
				xr::Binding::new(&trackpad, input("trackpad")?),
				xr::Binding::new(&trackpad_click, input("trackpad/click")?),
				xr::Binding::new(&trackpad_touch, input("trackpad/touch")?),
				xr::Binding::new(&grip_click, input("squeeze/click")?),
				xr::Binding::new(&menu, input("menu/click")?),
			]);
			simple.extend([
				xr::Binding::new(&grip, input("grip/pose")?),
				xr::Binding::new(&aim, input("aim/pose")?),
				xr::Binding::new(&trigger_click, input("select/click")?),
				xr::Binding::new(&menu, input("menu/click")?),
			]);
		}
		instance.suggest_interaction_profile_bindings(path("/interaction_profiles/htc/vive_controller")?, &vive)?;
		instance.suggest_interaction_profile_bindings(path("/interaction_profiles/khr/simple_controller")?, &simple)?;
		session.attach_action_sets(&[&set])?;

		let spaces = |action: &xr::Action<xr::Posef>| -> Result<[xr::Space; 2], xr::sys::Result> {
			Ok([
				action.create_space(session.clone(), hands[0], xr::Posef::IDENTITY)?,
				action.create_space(session.clone(), hands[1], xr::Posef::IDENTITY)?,
			])
		};
		Ok(Self {
			grip_spaces: spaces(&grip)?,
			aim_spaces: spaces(&aim)?,
			set,
			hands,
			_grip: grip,
			_aim: aim,
			trigger,
			trigger_click,
			trackpad,
			trackpad_click,
			trackpad_touch,
			grip_click,
			menu,
		})
	}
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn forward_in_the_runtime_space_is_forward_in_the_engine_space() {
		assert_eq!(engine_position(xr::Vector3f { x: 0.0, y: 0.0, z: -1.0 }), [0.0, 0.0, 1.0]);
		assert_eq!(engine_position(xr::Vector3f { x: 1.0, y: 2.0, z: 0.0 }), [1.0, 2.0, 0.0]);
	}

	#[test]
	fn a_converted_rotation_turns_converted_vectors_as_the_runtime_turns_them() {
		// A quarter turn about the runtime's +Y takes its forward (−Z) to its −X, which stays −X after mirroring Z.
		let half = std::f32::consts::FRAC_PI_4;
		let runtime = xr::Quaternionf {
			x: 0.0,
			y: half.sin(),
			z: 0.0,
			w: half.cos(),
		};
		let orientation = math::Orientation::try_from_maths(engine_orientation(runtime)).unwrap();
		let turned = orientation.rotate_vector(math::Vector::<math::WorldSpace>::new(0.0, 0.0, 1.0));
		assert!(
			(turned.x() + 1.0).abs() < 1e-5 && turned.y().abs() < 1e-5 && turned.z().abs() < 1e-5,
			"{turned:?}"
		);
	}
}
