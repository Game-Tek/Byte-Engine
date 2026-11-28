//! The OpenXR runtime behind the XR displays of the Vulkan and DX12 backends.
//!
//! [`Connection`] reaches the runtime before the backend creates its device, because the runtime picks the GPU and, on
//! Vulkan, creates the instance and device itself. [`Session`] is the running display: a backend creates it on first
//! use and drives it from acquisition and presentation, so nothing outside the backend sees OpenXR. Each backend
//! implements [`Binding`] for its graphics API and keeps its device glue to itself. See [XR](/docs/reference/xr).

use std::time::{Duration, Instant};

use openxr as xr;
use smallvec::SmallVec;
use utils::Extent;

use crate::platform::xr::{Control, ControlValue, Device, Display, Event, ViewPose};

/// The only view configuration the backends drive: one view per eye.
const VIEW_CONFIGURATION: xr::ViewConfigurationType = xr::ViewConfigurationType::PRIMARY_STEREO;

/// The loader the runtime package installs on this platform, and what to do when it's missing.
#[cfg(target_os = "linux")]
const LOADER: (&str, &str) = ("libopenxr_loader.so.1", "Install the `libopenxr-loader1` package");
/// The loader applications ship beside their executable on Windows, and what to do when it's missing.
#[cfg(target_os = "windows")]
const LOADER: (&str, &str) = (
	"openxr_loader.dll",
	"Place `openxr_loader.dll` from the Khronos OpenXR SDK next to the executable",
);

/// The `Binding` trait names the graphics API a backend hands the runtime, so one [`Connection`] and one [`Session`]
/// serve every backend.
///
/// Implement it once per OpenXR graphics binding; a backend then creates its device through
/// [`Connection::new`] and its display through [`Session::new`].
pub(crate) trait Binding: xr::Graphics<Requirements: Copy, Format: PartialEq> {
	/// The graphics API's name, for warnings, such as `Vulkan`.
	const API: &'static str;
	/// The OpenXR extension that binds the API, for warnings.
	const EXTENSION: &'static str;
	/// Whether the runtime offers the extension.
	fn available(extensions: &xr::ExtensionSet) -> bool;
	/// Turns the extension on.
	fn enable(extensions: &mut xr::ExtensionSet);
}

#[cfg(target_os = "linux")]
impl Binding for xr::Vulkan {
	const API: &'static str = "Vulkan";
	const EXTENSION: &'static str = "XR_KHR_vulkan_enable2";

	fn available(extensions: &xr::ExtensionSet) -> bool {
		extensions.khr_vulkan_enable2
	}

	fn enable(extensions: &mut xr::ExtensionSet) {
		extensions.khr_vulkan_enable2 = true;
	}
}

#[cfg(target_os = "windows")]
impl Binding for xr::D3D12 {
	const API: &'static str = "Direct3D 12";
	const EXTENSION: &'static str = "XR_KHR_D3D12_enable";

	fn available(extensions: &xr::ExtensionSet) -> bool {
		extensions.khr_d3d12_enable
	}

	fn enable(extensions: &mut xr::ExtensionSet) {
		extensions.khr_d3d12_enable = true;
	}
}

/// The `Connection` struct keeps the OpenXR instance, the headset it reports, and the runtime's requirements on the
/// graphics device, so the backend's device and the session can both be created through it.
///
/// Create it with [`Connection::new`] before the backend's device; the device keeps it until it creates the
/// [`Session`].
pub(crate) struct Connection<G: Binding> {
	pub(crate) instance: xr::Instance,
	pub(crate) system: xr::SystemId,
	/// What the device must meet, such as the GPU on DX12, which the runtime reports before any device exists.
	pub(crate) requirements: G::Requirements,
	/// Whether the runtime converts its times to the local clock, which [`xr::Instance::now`] needs.
	clock: bool,
}

// A derive would ask `G`, an uninhabited marker, to be `Clone` too.
impl<G: Binding> Clone for Connection<G> {
	fn clone(&self) -> Self {
		Self {
			instance: self.instance.clone(),
			system: self.system,
			requirements: self.requirements,
			clock: self.clock,
		}
	}
}

impl<G: Binding> Connection<G> {
	/// Connects to the active OpenXR runtime and finds its headset, or logs why it can't and returns `None`.
	pub(crate) fn new() -> Option<Self> {
		let (loader, install) = LOADER;
		// SAFETY: The OpenXR loader conforms to the specification, which is what the loaded entry points require.
		let entry = match unsafe { xr::Entry::load_from(std::path::Path::new(loader)) } {
			Ok(entry) => entry,
			Err(error) => {
				log::warn!(
					"Failed to open the OpenXR loader ({error}). The most likely cause is that it isn't installed. {install}, or set `render.ghi.features.xr` to `false`."
				);
				return None;
			}
		};
		let available = match entry.enumerate_extensions() {
			Ok(available) => available,
			Err(error) => {
				log::warn!(
					"Failed to reach an XR runtime ({error}). The most likely cause is that no OpenXR runtime is installed or active. Install one, such as Monado or SteamVR, and make it the active runtime, or set `render.ghi.features.xr` to `false`."
				);
				return None;
			}
		};
		if !G::available(&available) {
			log::warn!(
				"Failed to use the XR runtime with {}. The most likely cause is that the active OpenXR runtime has no `{}` support. Use a runtime that supports it, such as SteamVR.",
				G::API,
				G::EXTENSION,
			);
			return None;
		}
		let mut extensions = xr::ExtensionSet::default();
		G::enable(&mut extensions);
		// The clock extension converts runtime times to the local clock; without it, display times read as now.
		#[cfg(target_os = "linux")]
		let clock = available.khr_convert_timespec_time;
		#[cfg(target_os = "windows")]
		let clock = available.khr_win32_convert_performance_counter_time;
		#[cfg(target_os = "linux")]
		{
			extensions.khr_convert_timespec_time = clock;
		}
		#[cfg(target_os = "windows")]
		{
			extensions.khr_win32_convert_performance_counter_time = clock;
		}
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
					"Failed to create an XR instance ({error}). The most likely cause is that the OpenXR runtime's service isn't running. Start it, such as `monado-service` or SteamVR, before the application."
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
		// The runtime requires the requirements query before it creates or accepts any graphics device.
		let requirements = match instance.graphics_requirements::<G>(system) {
			Ok(requirements) => requirements,
			Err(error) => {
				log::warn!(
					"Failed to read the XR runtime's {} requirements ({error}). The most likely cause is a runtime fault. Restart the runtime.",
					G::API,
				);
				return None;
			}
		};
		Some(Self {
			instance,
			system,
			requirements,
			clock,
		})
	}
}

/// The `LazySession` struct keeps a backend's XR session, which starts on the first use of the XR display, so a session
/// that fails to start is reported once and the backend then behaves as if it had no XR display.
///
/// Start it with [`LazySession::start_with`] from the backend's `xr_display`; every other call reaches the session only
/// once it runs.
pub(crate) struct LazySession<G: Binding> {
	session: Option<Session<G>>,
	failed: bool,
}

// A derive would ask `G`, an uninhabited marker, to be `Default` too.
impl<G: Binding> Default for LazySession<G> {
	fn default() -> Self {
		Self {
			session: None,
			failed: false,
		}
	}
}

impl<G: Binding> LazySession<G> {
	/// Returns the session, starting it with `start` when it hasn't run or failed yet. `start` returns `None` when the
	/// device has no XR runtime.
	pub(crate) fn start_with(
		&mut self,
		start: impl FnOnce() -> Option<Result<Session<G>, xr::sys::Result>>,
	) -> Option<&mut Session<G>> {
		if self.session.is_none() && !self.failed {
			match start()? {
				Ok(session) => self.session = Some(session),
				Err(error) => {
					self.failed = true;
					log::warn!(
						"Failed to start the XR session ({error}). The most likely cause is that another application holds the headset. Close it and restart the application."
					);
				}
			}
		}
		self.session.as_mut()
	}

	/// Returns the session while it runs.
	pub(crate) fn running(&mut self) -> Option<&mut Session<G>> {
		self.session.as_mut()
	}

	/// Returns the controls of the running session, or none.
	pub(crate) fn controls(&self) -> &[Control] {
		self.session.as_ref().map_or(&[], Session::controls)
	}

	/// Polls the running session; see [`Session::poll`].
	pub(crate) fn poll(&mut self, events: &mut Vec<Event>) {
		if let Some(session) = self.session.as_mut() {
			session.poll(events);
		}
	}

	/// Sets an output of the running session; see [`Session::set_output`].
	pub(crate) fn set_output(&mut self, output: &str, value: ControlValue) -> bool {
		self.session.as_mut().is_some_and(|session| session.set_output(output, value))
	}
}

/// The `ViewSwapchain` struct keeps one view's runtime swapchain and the frame state of its image, so presentation can
/// hand the image back.
struct ViewSwapchain<G: Binding> {
	swapchain: xr::Swapchain<G>,
	extent: Extent,
	acquired: bool,
}

/// The frame the runtime let the application render, from its wait until its end.
struct Frame {
	/// The index of the GHI frame the runtime frame belongs to, so every view acquired in that frame shares it.
	ghi_frame: u64,
	state: xr::FrameState,
	/// When the display shows the frame, on the clock `Instant` measures.
	display_instant: Instant,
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
	thumbstick: xr::Action<xr::Vector2f>,
	thumbstick_click: xr::Action<bool>,
	thumbstick_touch: xr::Action<bool>,
	grip_click: xr::Action<bool>,
	menu: xr::Action<bool>,
	vibration: xr::Action<xr::Haptic>,
}

/// The `Session` struct runs the XR display for a context: its state, its frames, its view swapchains, and its input.
///
/// A backend creates it on first use with [`Session::new`], acquires views through [`Session::acquire`], and hands
/// them back through [`Session::release`] after their submission.
pub(crate) struct Session<G: Binding> {
	connection: Connection<G>,
	session: xr::Session<G>,
	waiter: xr::FrameWaiter,
	stream: xr::FrameStream<G>,
	/// The tracking space views and poses are located in.
	space: xr::Space,
	/// The head, located in `space`.
	head: xr::Space,
	blend_mode: xr::EnvironmentBlendMode,
	display: Display,
	views: Vec<Option<ViewSwapchain<G>>>,
	frame: Option<Frame>,
	state: xr::SessionState,
	running: bool,
	actions: Actions,
	controls: Vec<Control>,
	/// The last value reported for each control, in the order of `controls`.
	values: Vec<ControlValue>,
	/// Events found since the last poll, such as input sampled at acquisition.
	events: Vec<Event>,
	/// How strongly each hand vibrates, left then right, as the application last set it.
	vibration: [f32; 2],
	/// Whether the runtime was last asked to vibrate each hand, so a stop is sent only once.
	vibrating: [bool; 2],
	/// Whether a failed vibration was logged, so a lost session logs it once rather than every frame.
	vibration_failed: bool,
	/// Whether the runtime couldn't orient the views at the last frame, so losing and regaining tracking log once each.
	untracked: bool,
	/// The backend's index of the queue the session was created on, which the runtime may submit on.
	pub(crate) queue_index: usize,
}

impl<G: Binding> Session<G> {
	/// Creates the session on the device and queue `info` names, with its tracking space and controller actions.
	/// `queue_index` is the backend's own index of that queue.
	///
	/// # Safety
	///
	/// `info` must name live objects of a device created through `connection`, and its queue must be one of that
	/// device's queues.
	pub(crate) unsafe fn new(
		connection: &Connection<G>,
		info: &G::SessionCreateInfo,
		queue_index: usize,
	) -> Result<Self, xr::sys::Result> {
		let instance = &connection.instance;
		// SAFETY: The caller guarantees `info` names live objects of the device the connection's runtime accepted.
		let (session, waiter, stream) = unsafe { instance.create_session::<G>(connection.system, info)? };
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
			vibration: [0.0; 2],
			vibrating: [false; 2],
			vibration_failed: false,
			untracked: false,
			queue_index,
		})
	}

	pub(crate) fn display(&self) -> &Display {
		&self.display
	}

	pub(crate) fn controls(&self) -> &[Control] {
		&self.controls
	}

	/// Creates the runtime swapchain of `view` in the first of `formats` the runtime offers, and returns its extent,
	/// its images, and whether the images take storage writes.
	///
	/// `formats` lists sRGB formats; the images are created with a mutable format, so the backend views them as UNORM
	/// and writes the display-encoded bytes it writes to a window, and the runtime then reads them as sRGB. When
	/// `storage` is set, the images are asked for storage writes too; a runtime that refuses them, as Vulkan allows only
	/// with extended usage, gives images without it, and the returned flag is `false`. The backend then renders into
	/// images of its own and copies them in.
	pub(crate) fn create_view_swapchain(
		&mut self,
		view: usize,
		formats: &[G::Format],
		storage: bool,
	) -> Result<(Extent, Vec<G::SwapchainImage>, bool), xr::sys::Result> {
		let extent = self.display.views[view];
		let offered = self.session.enumerate_swapchain_formats()?;
		let format = formats
			.iter()
			.copied()
			.find(|format| offered.contains(format))
			.ok_or(xr::sys::Result::ERROR_SWAPCHAIN_FORMAT_UNSUPPORTED)?;
		let create = |usage_flags| {
			self.session.create_swapchain(&xr::SwapchainCreateInfo {
				create_flags: xr::SwapchainCreateFlags::EMPTY,
				usage_flags: usage_flags
					| xr::SwapchainUsageFlags::COLOR_ATTACHMENT
					| xr::SwapchainUsageFlags::TRANSFER_DST
					| xr::SwapchainUsageFlags::SAMPLED
					| xr::SwapchainUsageFlags::MUTABLE_FORMAT,
				format,
				sample_count: 1,
				width: extent.width(),
				height: extent.height(),
				face_count: 1,
				array_size: 1,
				mip_count: 1,
			})
		};
		let (swapchain, storage) = if storage {
			match create(xr::SwapchainUsageFlags::UNORDERED_ACCESS) {
				Ok(swapchain) => (swapchain, true),
				Err(xr::sys::Result::ERROR_FEATURE_UNSUPPORTED) => (create(xr::SwapchainUsageFlags::EMPTY)?, false),
				Err(error) => return Err(error),
			}
		} else {
			(create(xr::SwapchainUsageFlags::EMPTY)?, false)
		};
		let images = swapchain.enumerate_images()?;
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
			xr::SessionState::VISIBLE if previous == xr::SessionState::FOCUSED => {
				self.stop_vibration();
				events.push(Event::Unfocused);
			}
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
				self.stop_vibration();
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
		let (located, display_instant) = (*frame.views.get(view)?, frame.display_instant);
		let swapchain = self.views[view].as_mut()?;
		let index = swapchain.swapchain.acquire_image().ok()?;
		swapchain.swapchain.wait_image(xr::Duration::INFINITE).ok()?;
		swapchain.acquired = true;
		Some((index, swapchain.extent, view_pose(&located), display_instant))
	}

	/// Waits for the runtime's next frame, begins it, and locates its views and the controllers at its display time.
	/// A frame the runtime won't show ends here, empty.
	fn begin_frame(&mut self, ghi_frame: u64) -> Option<()> {
		let state = self.waiter.wait().ok()?;
		self.stream.begin().ok()?;
		self.vibrate(state.predicted_display_period);
		let display_instant = self.instant_of(state.predicted_display_time);
		if !state.should_render {
			// The runtime still expects every begun frame to end, with nothing to show.
			let _ = self.stream.end(state.predicted_display_time, self.blend_mode, &[]);
			self.frame = Some(Frame {
				ghi_frame,
				state,
				display_instant,
				views: Vec::new(),
			});
			return Some(());
		}
		let located = self
			.session
			.locate_views(VIEW_CONFIGURATION, state.predicted_display_time, &self.space);
		let views = match located {
			Ok((flags, views)) if flags.contains(xr::ViewStateFlags::ORIENTATION_VALID) => {
				if std::mem::replace(&mut self.untracked, false) {
					log::info!("The XR runtime tracks the headset again, so the display shows frames again.");
				}
				views
			}
			// Before the runtime tracks the headset, the views have no orientation to render from or send back, so the
			// frame ends empty and acquires nothing, as a frame the runtime won't show does.
			_ => {
				if !std::mem::replace(&mut self.untracked, true) {
					log::warn!(
						"The XR display shows nothing because the runtime can't orient the headset. The most likely cause is that its tracking hasn't found or has lost the headset, such as a base station it can't see. Keep the headset in view of its tracking until it shows frames again."
					);
				}
				let _ = self.stream.end(state.predicted_display_time, self.blend_mode, &[]);
				Vec::new()
			}
		};
		self.frame = Some(Frame {
			ghi_frame,
			state,
			display_instant,
			views,
		});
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

	/// Sets the output named `output`, such as `LeftHand.Vibration`, to `value` from the next frame on.
	///
	/// Returns `false`, changing nothing, when the display has no such output or `value` isn't the output's type. See
	/// [Outputs](/docs/reference/xr#outputs).
	pub(crate) fn set_output(&mut self, output: &str, value: ControlValue) -> bool {
		let hand = match output {
			"LeftHand.Vibration" => 0,
			"RightHand.Vibration" => 1,
			_ => return false,
		};
		let ControlValue::Float(amplitude) = value else {
			return false;
		};
		self.vibration[hand] = amplitude.clamp(0.0, 1.0);
		true
	}

	/// Renews each hand's vibration for the coming frame, or stops a hand the application set to 0.
	///
	/// OpenXR vibrates for a set duration, so a held value is sent again every frame for two frame periods, and each
	/// pulse replaces the one before it without a gap.
	fn vibrate(&mut self, period: xr::Duration) {
		if self.state != xr::SessionState::FOCUSED {
			return;
		}
		let duration = xr::Duration::from_nanos(period.as_nanos().saturating_mul(2));
		for hand in 0..2 {
			let amplitude = self.vibration[hand];
			let path = self.actions.hands[hand];
			let result = if amplitude > 0.0 {
				self.vibrating[hand] = true;
				let pulse = xr::HapticVibration::new()
					.amplitude(amplitude)
					.duration(duration)
					.frequency(xr::FREQUENCY_UNSPECIFIED);
				self.actions.vibration.apply_feedback(&self.session, path, &pulse)
			} else if std::mem::take(&mut self.vibrating[hand]) {
				self.actions.vibration.stop_feedback(&self.session, path)
			} else {
				Ok(())
			};
			if let Err(error) = result
				&& !std::mem::replace(&mut self.vibration_failed, true)
			{
				log::warn!(
					"Failed to vibrate an XR controller ({error}). The most likely cause is that the session was lost. Restart the application."
				);
			}
		}
	}

	/// Stops both hands, which the runtime no longer lets the application vibrate once it loses focus.
	fn stop_vibration(&mut self) {
		for hand in 0..2 {
			if std::mem::take(&mut self.vibrating[hand]) {
				let _ = self.actions.vibration.stop_feedback(&self.session, self.actions.hands[hand]);
			}
		}
	}

	/// Converts a runtime time to the monotonic clock `Instant` measures.
	fn instant_of(&self, time: xr::Time) -> Instant {
		let now = Instant::now();
		if !self.connection.clock {
			return now;
		}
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
		// Each sample carries its control's index in `controls`: the head's two, then each hand's in `HAND_CONTROLS` order.
		let mut sampled = SmallVec::<[(usize, ControlValue); SAMPLES]>::new();
		if let Ok(location) = self.head.locate(&self.space, time) {
			push_pose(&mut sampled, POSITION, ORIENTATION, &location);
		}
		for hand in 0..2 {
			let base = HEADSET.len() + hand * HAND_CONTROLS.len();
			let actions = &self.actions;
			let path = actions.hands[hand];
			if let Ok(location) = actions.grip_spaces[hand].locate(&self.space, time) {
				push_pose(&mut sampled, base + POSITION, base + ORIENTATION, &location);
			}
			if let Ok(location) = actions.aim_spaces[hand].locate(&self.space, time) {
				push_pose(&mut sampled, base + AIM_POSITION, base + AIM_ORIENTATION, &location);
			}
			let session = &self.session;
			let samples = [
				(TRIGGER, active(actions.trigger.state(session, path), ControlValue::Float)),
				(TRIGGER_CLICK, active(actions.trigger_click.state(session, path), ControlValue::Bool)),
				(
					TRACKPAD,
					active(actions.trackpad.state(session, path), |position| {
						ControlValue::Circle([position.x, position.y])
					}),
				),
				(TRACKPAD_CLICK, active(actions.trackpad_click.state(session, path), ControlValue::Bool)),
				(TRACKPAD_TOUCH, active(actions.trackpad_touch.state(session, path), ControlValue::Bool)),
				(
					THUMBSTICK,
					active(actions.thumbstick.state(session, path), |position| {
						ControlValue::Circle([position.x, position.y])
					}),
				),
				(THUMBSTICK_CLICK, active(actions.thumbstick_click.state(session, path), ControlValue::Bool)),
				(THUMBSTICK_TOUCH, active(actions.thumbstick_touch.state(session, path), ControlValue::Bool)),
				(GRIP, active(actions.grip_click.state(session, path), ControlValue::Bool)),
				(MENU, active(actions.menu.state(session, path), ControlValue::Bool)),
			];
			sampled.extend(
				samples
					.into_iter()
					.filter_map(|(slot, value)| Some((base + slot, value?))),
			);
		}
		// Only values that changed reach the application, as other input sources record deltas.
		for (index, value) in sampled {
			if self.values[index] != value {
				self.values[index] = value;
				let control = &self.controls[index];
				self.events.push(Event::Input {
					device: control.device,
					control: control.name,
					value,
				});
			}
		}
	}
}

/// Queues a located pose as the controls at indices `position` and `orientation`, leaving out what the runtime couldn't
/// track.
fn push_pose(
	sampled: &mut SmallVec<[(usize, ControlValue); SAMPLES]>,
	position: usize,
	orientation: usize,
	location: &xr::SpaceLocation,
) {
	let flags = location.location_flags;
	if flags.contains(xr::SpaceLocationFlags::POSITION_VALID) {
		sampled.push((position, ControlValue::Vector3(engine_position(location.pose.position))));
	}
	if flags.contains(xr::SpaceLocationFlags::ORIENTATION_VALID) {
		sampled.push((
			orientation,
			ControlValue::Quaternion(engine_orientation(location.pose.orientation)),
		));
	}
}

/// Returns an action's value as a control value, or `None` for an inactive action, such as one of a controller that's
/// off.
fn active<T: xr::ActionInput>(
	state: xr::Result<xr::ActionState<T>>,
	value: impl FnOnce(T) -> ControlValue,
) -> Option<ControlValue> {
	state.ok().filter(|state| state.is_active).map(|state| value(state.current_state))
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

/// The value each hand control has while untouched, in the order of [`LEFT_HAND`] and [`RIGHT_HAND`], which the slot
/// constants below index. The head's two controls take the first two.
const HAND_CONTROLS: [ControlValue; HAND_CONTROL_COUNT] = [
	ControlValue::Vector3([0.0; 3]),
	ControlValue::Quaternion(IDENTITY),
	ControlValue::Vector3([0.0; 3]),
	ControlValue::Quaternion(IDENTITY),
	ControlValue::Float(0.0),
	ControlValue::Bool(false),
	ControlValue::Circle([0.0; 2]),
	ControlValue::Bool(false),
	ControlValue::Bool(false),
	ControlValue::Bool(false),
	ControlValue::Bool(false),
	ControlValue::Circle([0.0; 2]),
	ControlValue::Bool(false),
	ControlValue::Bool(false),
];
const HAND_CONTROL_COUNT: usize = 14;
/// How many samples one frame can queue without allocating: the head's two controls and every control of both hands.
const SAMPLES: usize = HEADSET.len() + 2 * HAND_CONTROL_COUNT;
const POSITION: usize = 0;
const ORIENTATION: usize = 1;
const AIM_POSITION: usize = 2;
const AIM_ORIENTATION: usize = 3;
const TRIGGER: usize = 4;
const TRIGGER_CLICK: usize = 5;
const TRACKPAD: usize = 6;
const TRACKPAD_CLICK: usize = 7;
const TRACKPAD_TOUCH: usize = 8;
const GRIP: usize = 9;
const MENU: usize = 10;
const THUMBSTICK: usize = 11;
const THUMBSTICK_CLICK: usize = 12;
const THUMBSTICK_TOUCH: usize = 13;

/// The input trigger paths of the left hand's controls, which input bindings name.
const LEFT_HAND: [&str; HAND_CONTROL_COUNT] = [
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
	"LeftHand.Thumbstick",
	"LeftHand.ThumbstickClick",
	"LeftHand.ThumbstickTouch",
];

/// The input trigger paths of the right hand's controls, in the order of [`LEFT_HAND`].
const RIGHT_HAND: [&str; HAND_CONTROL_COUNT] = [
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
	"RightHand.Thumbstick",
	"RightHand.ThumbstickClick",
	"RightHand.ThumbstickTouch",
];

/// The input trigger paths of the head's controls.
const HEADSET: [&str; 2] = ["Headset.Position", "Headset.Orientation"];

const IDENTITY: math::Quaternion = math::Quaternion {
	x: 0.0,
	y: 0.0,
	z: 0.0,
	w: 1.0,
};

/// Lists every control the actions report, with the value it has while untouched.
fn controls() -> Vec<Control> {
	let head = HEADSET.iter().zip(&HAND_CONTROLS).map(|(path, default)| Control {
		device: Device::Headset,
		name: path,
		default: *default,
	});
	let hand = |device, paths: &'static [&'static str; HAND_CONTROL_COUNT]| {
		paths.iter().zip(&HAND_CONTROLS).map(move |(path, default)| Control {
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
	fn new<G: Binding>(instance: &xr::Instance, session: &xr::Session<G>) -> Result<Self, xr::sys::Result> {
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
		let thumbstick = set.create_action::<xr::Vector2f>("thumbstick", "Thumbstick", &hands)?;
		let thumbstick_click = set.create_action::<bool>("thumbstick_click", "Thumbstick click", &hands)?;
		let thumbstick_touch = set.create_action::<bool>("thumbstick_touch", "Thumbstick touch", &hands)?;
		let grip_click = set.create_action::<bool>("grip_click", "Grip", &hands)?;
		let menu = set.create_action::<bool>("menu", "Menu", &hands)?;
		let vibration = set.create_action::<xr::Haptic>("vibration", "Vibration", &hands)?;

		let path = |path: &str| instance.string_to_path(path);
		let mut vive = Vec::new();
		let mut touch = Vec::new();
		let mut simple = Vec::new();
		for side in ["left", "right"] {
			let input = |name: &str| path(&format!("/user/hand/{side}/input/{name}"));
			let haptic = path(&format!("/user/hand/{side}/output/haptic"))?;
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
				xr::Binding::new(&vibration, haptic),
			]);
			// Touch has no trigger or grip click: a Boolean action bound to a value path is pressed past a threshold the
			// runtime chooses.
			touch.extend([
				xr::Binding::new(&grip, input("grip/pose")?),
				xr::Binding::new(&aim, input("aim/pose")?),
				xr::Binding::new(&trigger, input("trigger/value")?),
				xr::Binding::new(&trigger_click, input("trigger/value")?),
				xr::Binding::new(&thumbstick, input("thumbstick")?),
				xr::Binding::new(&thumbstick_click, input("thumbstick/click")?),
				xr::Binding::new(&thumbstick_touch, input("thumbstick/touch")?),
				xr::Binding::new(&grip_click, input("squeeze/value")?),
				xr::Binding::new(&vibration, haptic),
			]);
			// Only the left Touch controller has a menu button; the right one's is the system's.
			if side == "left" {
				touch.push(xr::Binding::new(&menu, input("menu/click")?));
			}
			simple.extend([
				xr::Binding::new(&grip, input("grip/pose")?),
				xr::Binding::new(&aim, input("aim/pose")?),
				xr::Binding::new(&trigger_click, input("select/click")?),
				xr::Binding::new(&menu, input("menu/click")?),
				xr::Binding::new(&vibration, haptic),
			]);
		}
		instance.suggest_interaction_profile_bindings(path("/interaction_profiles/htc/vive_controller")?, &vive)?;
		instance.suggest_interaction_profile_bindings(path("/interaction_profiles/oculus/touch_controller")?, &touch)?;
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
			thumbstick,
			thumbstick_click,
			thumbstick_touch,
			grip_click,
			menu,
			vibration,
		})
	}
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn each_hand_lists_its_thumbstick_as_a_circle_beside_its_buttons() {
		let controls = controls();
		let default = |name: &str| controls.iter().find(|control| control.name == name).map(|control| control.default);
		for hand in ["LeftHand", "RightHand"] {
			assert_eq!(default(&format!("{hand}.Thumbstick")), Some(ControlValue::Circle([0.0; 2])));
			assert_eq!(default(&format!("{hand}.ThumbstickClick")), Some(ControlValue::Bool(false)));
			assert_eq!(default(&format!("{hand}.ThumbstickTouch")), Some(ControlValue::Bool(false)));
		}
	}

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
