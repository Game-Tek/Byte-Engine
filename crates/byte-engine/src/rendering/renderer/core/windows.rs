//! The renderer's windows and displays: polling window events, dialogs and the clipboard, window features and cameras,
//! presentation pacing, and acquiring swapchain images.

use super::*;

impl Renderer {
	/// Waits as `wait` allows for the first event, then drains pending application and window events. Match
	/// [`ghi::platform::window::Event::Window`] ids against the windows created with [`Self::create_window`].
	///
	/// Without a window there is no event queue, so the call returns at once whatever `wait` says.
	///
	/// Each resize also reaches the window's swapchain, since some surfaces, such as Wayland's, report no size of
	/// their own.
	pub fn poll_windows(
		&mut self,
		wait: ghi::platform::window::Wait,
	) -> impl Iterator<Item = ghi::platform::window::Event> + '_ {
		let (context, sinks) = (&mut self.graph.context, &self.graph.sinks);
		let wait = if self.pending_events.is_empty() {
			wait
		} else {
			ghi::platform::window::Wait::Immediate
		};
		self.pending_events
			.drain(..)
			.chain(self.app.iter_mut().flat_map(move |app| app.poll(wait)))
			.inspect(move |event| {
				let &ghi::platform::window::Event::Window {
					window,
					event: ghi::platform::window::Events::Resize { width, height, .. },
				} = event
				else {
					return;
				};
				let swapchain = sinks.iter().find_map(|entry| match &entry.as_ref()?.target {
					SinkTarget::Window {
						window: open, swapchain, ..
					} if *open == window => Some(*swapchain),
					_ => None,
				});
				if let Some(swapchain) = swapchain {
					context.set_window_extent(swapchain, Extent::rectangle(width, height));
				}
			})
	}

	/// Opens an operating system dialog, such as a file or color picker, without waiting for the user. The main
	/// window owns it, so it opens attached to that window where the platform supports it.
	///
	/// Next, match [`ghi::platform::window::AppEvents::Dialog`] events against the returned id. They reach the application with
	/// the other [`ghi::platform::window::Event`]s on its message channel, and their [`ghi::platform::window::DialogResult`] carries what
	/// the user chose.
	pub fn open_dialog(
		&mut self,
		dialog: &ghi::platform::window::Dialog,
	) -> Result<ghi::platform::window::DialogId, ghi::platform::window::DialogError> {
		// A renderer without windows connects here, as `create_window` does, since dialogs need the window system too.
		let app = match &mut self.app {
			Some(app) => app,
			app => app.insert(ghi::platform::window::App::new("main_window").map_err(ghi::platform::window::DialogError::Os)?),
		};
		let owner = self.main_window.and_then(|sink_id| match &self.graph.sinks[sink_id] {
			Some(SinkEntry {
				target: SinkTarget::Window { window, .. },
				..
			}) => Some(*window),
			_ => None,
		});
		app.open_dialog(dialog, owner)
	}

	/// Puts `text` on the system clipboard as plain text, so the user can paste it into another application. See
	/// [`ghi::platform::window::App::set_clipboard_text`].
	pub fn set_clipboard_text(&mut self, text: &str) -> Result<(), String> {
		let Some(app) = &mut self.app else {
			return Err("The clipboard was not set. The renderer has no window yet, and it reaches the clipboard through the window system. Copy after the first window opens.".to_owned());
		};
		app.set_clipboard_text(text)
	}

	/// Returns the handle that interrupts a waiting [`Self::poll_windows`], once a window connected the renderer
	/// to the window system.
	pub(crate) fn app_waker(&self) -> Option<ghi::platform::window::AppWaker> {
		self.app.as_ref().map(ghi::platform::window::App::waker)
	}

	/// Makes a waiting [`Self::poll_windows`] return when a HID device connects or disconnects.
	pub(crate) fn wake_on_hid_changes(&mut self, monitor: &ghi::platform::hid::Monitor) -> Result<(), String> {
		self.app.as_mut().map_or(Ok(()), |app| app.wake_on_hid_changes(monitor))
	}

	/// The features of the open window created with `handle`, or none when there's no such window.
	pub(crate) fn window_features(&self, handle: Handle) -> window::Features {
		let sink = self.sink_of(handle).and_then(|sink| self.graph.sinks[sink].as_ref());
		match sink.map(|sink| &sink.target) {
			Some(SinkTarget::Window { features, .. }) => *features,
			_ => window::Features::empty(),
		}
	}

	/// Gives the window created with `handle` the features `features`, applying the ones that change at runtime.
	///
	/// Only [`window::Features::CAPTURE_CURSOR`] and [`window::Features::FILE_DROPS`] change on an open window; a change
	/// to another feature is logged and left out.
	pub fn set_window_features(&mut self, handle: Handle, features: window::Features) {
		let open = self.sink_of(handle).and_then(|sink_id| match &mut self.graph.sinks[sink_id] {
			Some(SinkEntry {
				target: SinkTarget::Window { window, features, .. },
				..
			}) => Some((window, features)),
			_ => None,
		});
		let Some((window, current)) = open else {
			log::warn!(
				"Window features were not changed. The most likely cause is a handle that names no open window, or a window the renderer hasn't opened yet. Send the change after the tick that created the window, with the handle its creation returned."
			);
			return;
		};
		let fixed = (features ^ *current) & !(window::Features::CAPTURE_CURSOR | window::Features::FILE_DROPS);
		if !fixed.is_empty() {
			log::warn!(
				"Window features {fixed:?} were not changed. The most likely cause is that only cursor capture and file drops change on an open window. Create the window with these features instead."
			);
		}
		let captures = features.contains(window::Features::CAPTURE_CURSOR);
		if captures != current.contains(window::Features::CAPTURE_CURSOR) {
			if let Some(app) = &mut self.app {
				app.set_cursor_capture(*window, captures);
			}
			current.set(window::Features::CAPTURE_CURSOR, captures);
		}
		let accepts = features.contains(window::Features::FILE_DROPS);
		if accepts != current.contains(window::Features::FILE_DROPS) {
			if let Some(app) = &mut self.app {
				app.set_file_drops(*window, accepts);
			}
			current.set(window::Features::FILE_DROPS, accepts);
		}
	}

	/// Makes the window created with `handle` show `pointer` while the pointer is over it. See
	/// [`ghi::platform::window::App::set_pointer`].
	pub fn set_window_pointer(&mut self, handle: Handle, pointer: window::Pointer) {
		let (Some(window), Some(app)) = (self.window_id(handle), &mut self.app) else {
			log::warn!(
				"The window's pointer shape was not changed. The most likely cause is a handle that names no open window, or a window the renderer hasn't opened yet. Send the change after the tick that created the window, with the handle its creation returned."
			);
			return;
		};
		app.set_pointer(window, pointer);
	}

	/// Hands `update` to the assistive technology reading the window created with `handle`. See
	/// [`ghi::platform::window::App::update_accessibility`].
	pub fn set_window_accessibility(&mut self, handle: Handle, update: accesskit::TreeUpdate) {
		let (Some(window), Some(app)) = (self.window_id(handle), &mut self.app) else {
			log::warn!(
				"The window's accessibility tree was not updated. The most likely cause is a handle that names no open window, or a window the renderer hasn't opened yet. Send the update after the window's events reported that assistive technology activated it."
			);
			return;
		};
		app.update_accessibility(window, update);
	}

	/// Makes the window created with `handle` show `camera` from the next frame on, keeping the passes its sink built.
	///
	/// Only a window created with a camera shows a scene, so a window without one is left out with a warning.
	pub fn set_window_camera(&mut self, handle: Handle, camera: Handle) {
		let shown = self.sink_of(handle).and_then(|sink_id| {
			match &mut self.graph.sinks[sink_id].as_mut()?.mode {
				SinkMode::Scene { camera, .. } => Some(camera),
				SinkMode::WindowGraph { .. } => None,
			}
		});
		let Some(shown) = shown else {
			log::warn!(
				"The window's camera was not changed. The most likely cause is a handle that names no open window, or a window created without a camera. Attach a camera to the window before creating it, and send the change after the tick that created it."
			);
			return;
		};
		*shown = camera;
		self.redraw_requested = true;
	}

	/// Returns the camera, view, and pixel extent the window created with `handle` last rendered with, if any.
	pub(crate) fn window_view(&self, handle: Handle) -> Option<(Handle, View, Extent)> {
		let sink_id = self.sink_of(handle)?;
		match self.graph.sinks[sink_id].as_ref()?.mode {
			SinkMode::Scene {
				camera,
				last_view: Some((view, extent)),
				..
			} => Some((camera, view, extent)),
			_ => None,
		}
	}

	/// Caps the presentation rate by setting the minimum time between presented frames on every window,
	/// including windows created later. `None` removes the cap so frames present on every refresh.
	pub fn set_present_interval(&mut self, interval: Option<std::time::Duration>) {
		self.present_interval = interval;
		for entry in self.graph.sinks.iter().flatten() {
			if let SinkTarget::Window { swapchain, .. } = &entry.target {
				self.graph.context.set_present_interval(*swapchain, interval);
			}
		}
	}

	/// Returns the shortest refresh interval among the displays showing a window, when any platform reports one.
	///
	/// The fastest display decides so that no window handles its events later than its display could show them.
	pub fn refresh_interval(&self) -> Option<std::time::Duration> {
		let app = self.app.as_ref()?;
		self.open_windows()
			.filter_map(|(_, window, _)| app.refresh_interval(window))
			.min()
	}

	/// Reserve only one display-paced window. Multiple windows keep their common event wait.
	fn defer_window(&self) -> bool {
		#[cfg(target_os = "macos")]
		if !self.unattended
			&& let [Some(entry)] = self.graph.sinks.as_slice()
			&& let SinkTarget::Window { swapchain, .. } = entry.target
		{
			return self.graph.context.can_defer_drawable(swapchain);
		}
		false
	}

	/// Reports whether every visible window can take an image without waiting for the display, so the tick can stop
	/// waiting for window events and call [`Self::acquire_swapchain_images`].
	///
	/// See [`ghi::context::Context::swapchain_ready`]. An unattended renderer is always ready, since its windows take
	/// images without a display.
	pub(crate) fn displays_ready(&self) -> bool {
		self.unattended
			|| self.defer_window()
			|| self
				.graph
				.sinks
				.iter()
				.all(|entry| match entry.as_ref().map(|entry| &entry.target) {
					Some(SinkTarget::Window { window, swapchain, .. }) => {
						!self.app.as_ref().is_some_and(|app| app.is_visible(*window))
							|| self.graph.context.swapchain_ready(*swapchain)
					}
					_ => true,
				})
	}

	/// Acquires the swapchain image of every window for the next frame and returns the primary window's display time,
	/// when the backend reports one: the time this frame will be shown when the backend schedules ahead, as Metal
	/// does, otherwise the time its most recent frame was shown.
	///
	/// Call this at the start of a tick so simulation runs after the presentation engine releases an image. Each
	/// frame waits for the display once: on Metal in the window event wait before this call, until
	/// [`Self::displays_ready`], and elsewhere here, when the backend's acquisition waits for a free image. Either way
	/// the wait ends the previous tick or starts this one, so simulation still follows the display.
	/// A window that cannot be seen is skipped without acquiring: whatever the frame presented there would never be
	/// shown, and on Metal the presentation engine stops pacing the loop for it. Pass the sinks a screenshot captures
	/// as `captured` so those windows render anyway. An unattended renderer (see [`Self::new`]) renders every
	/// window.
	///
	/// The call is idempotent for one frame: windows already decided are skipped, so [`Self::prepare`] can call it
	/// to pick up windows adopted later in the tick, hidden windows a screenshot captures, or to acquire when nothing
	/// was hoisted.
	pub(crate) fn acquire_swapchain_images(&mut self, captured: impl Fn(SinkId) -> bool) -> Option<std::time::Instant> {
		if self.acquisitions.0 != self.started_frame_count {
			self.acquisitions.0 = self.started_frame_count;
			self.acquisitions.1.clear();
			#[cfg(target_os = "macos")]
			{
				self.reserved_window = None;
			}
		}
		// A window still needs deciding when this frame has no entry for it, or when it is hidden and a screenshot
		// captures it.
		let undecided = |acquisitions: &[SinkFrame], index: SinkId| match acquisitions.get(index) {
			None => true,
			Some(sink_frame) => matches!(sink_frame, SinkFrame::Hidden) && captured(index),
		};
		if !(0..self.graph.sinks.len()).any(|index| undecided(&self.acquisitions.1, index)) {
			return None;
		}

		let _span = debug_span!(
			"Renderer::acquire_swapchains",
			frame = self.started_frame_count,
			sinks = self.graph.sinks.len()
		)
		.entered();

		let frame = ghi::submission::queue::FrameRequest::new(self.started_frame_count, self.render_finished_synchronizer);
		let mut present_time = None;
		let mut xr_present_time = None;
		#[cfg(target_os = "macos")]
		let defer = self.defer_window();
		let app = self.app.as_ref();

		for (index, entry) in self.graph.sinks.iter_mut().enumerate() {
			if !undecided(&self.acquisitions.1, index) {
				continue;
			}
			// Only a window can be hidden, so a removed sink or a render image is decided the first time it's seen.
			let (window, swapchain, warned) = match entry.as_mut().map(|entry| &mut entry.target) {
				None => {
					self.acquisitions.1.push(SinkFrame::Removed);
					continue;
				}
				Some(SinkTarget::Image { image, extent, .. }) => {
					let sink_frame = match sink_extent_problem(*extent) {
						None => SinkFrame::Image(*extent, *image),
						Some(_) => SinkFrame::Unusable,
					};
					self.acquisitions.1.push(sink_frame);
					continue;
				}
				// An XR view is acquired whenever its display shows frames, and the display paces the loop, so its display
				// time wins over a window's. It has no image while the display is hidden or skips a frame, which isn't a
				// problem worth reporting.
				Some(SinkTarget::XrView { swapchain, .. }) => {
					let sink_frame = match self.graph.context.acquire_swapchain_image(frame, *swapchain) {
						Some(acquisition) => {
							xr_present_time = xr_present_time.or(acquisition.target_present_time());
							SinkFrame::Acquired(
								acquisition.present_key(),
								acquisition.extent(),
								*swapchain,
								acquisition.view_pose(),
							)
						}
						None => SinkFrame::Unusable,
					};
					match self.acquisitions.1.get_mut(index) {
						Some(decided) => *decided = sink_frame,
						None => self.acquisitions.1.push(sink_frame),
					}
					continue;
				}
				Some(SinkTarget::Window {
					window,
					swapchain,
					warned,
					..
				}) => (window, swapchain, warned),
			};
			#[cfg(target_os = "macos")]
			if self.main_window == Some(index) {
				for (frame, latency) in self.graph.context.presentation_feedback(*swapchain) {
					self.graph.metrics.set_presentation(frame, latency);
				}
			}
			if !self.unattended && !captured(index) && !app.is_some_and(|app| app.is_visible(*window)) {
				self.acquisitions.1.push(SinkFrame::Hidden);
				continue;
			}

			#[cfg(target_os = "macos")]
			let acquisition = if defer {
				self.reserved_window = Some(*window);
				self.graph.context.reserve_drawable(frame, *swapchain)
			} else {
				self.graph.context.acquire_swapchain_image(frame, *swapchain)
			};
			#[cfg(not(target_os = "macos"))]
			let acquisition = self.graph.context.acquire_swapchain_image(frame, *swapchain);
			if index == 0 {
				present_time = acquisition
					.as_ref()
					.and_then(|acquisition| acquisition.target_present_time().or_else(|| acquisition.present_time()));
			}

			// A window without a usable image skips the frame. Say so once, and again only after it recovers.
			let extent = acquisition.as_ref().map(|acquisition| acquisition.extent());
			let problem = match extent {
				None => Some("No swapchain image was available"),
				Some(extent) => sink_extent_problem(extent),
			};
			crate::rendering::warn_once(warned, problem.is_some(), || {
				format!(
					"{} for window {swapchain:?} ({extent:?}). Rendering will be skipped.",
					problem.unwrap_or_default()
				)
			});

			let sink_frame = match acquisition.filter(|_| problem.is_none()) {
				Some(acquisition) => SinkFrame::Acquired(acquisition.present_key(), acquisition.extent(), *swapchain, None),
				None => SinkFrame::Unusable,
			};
			match self.acquisitions.1.get_mut(index) {
				Some(decided) => *decided = sink_frame,
				None => self.acquisitions.1.push(sink_frame),
			}
		}

		// The upcoming update arrives after simulation. Predict one refresh from the last
		// target, discarding stale predictions when returning from a hidden window.
		#[cfg(target_os = "macos")]
		if let Some(window) = self.reserved_window
			&& let Some(period) = self.present_interval.or_else(|| app?.refresh_interval(window))
			&& let Some(target) = self.last_display_target.and_then(|last| last.checked_add(period))
			&& target > std::time::Instant::now()
		{
			return Some(target);
		}
		xr_present_time.or(present_time)
	}
}

/// Returns why `extent` cannot be rendered into by a sink (swapchain or render image), or `None` when both axes lie in
/// `1..65535`.
pub(super) fn sink_extent_problem(extent: Extent) -> Option<&'static str> {
	if extent.width() == 0 || extent.height() == 0 {
		Some("The extent is too small")
	} else if extent.width() >= 65535 || extent.height() >= 65535 {
		Some("The extent is too large, since the renderer only supports 16-bit dimensions")
	} else {
		None
	}
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn sink_extent_problem_rejects_zero_and_oversized_extents() {
		assert!(sink_extent_problem(Extent::rectangle(0, 100)).is_some());
		assert!(sink_extent_problem(Extent::rectangle(100, 0)).is_some());
		assert!(sink_extent_problem(Extent::rectangle(65535, 100)).is_some());
		assert!(sink_extent_problem(Extent::rectangle(100, 65535)).is_some());
		assert!(sink_extent_problem(Extent::rectangle(1, 1)).is_none());
		assert!(sink_extent_problem(Extent::rectangle(65534, 65534)).is_none());
	}
}
