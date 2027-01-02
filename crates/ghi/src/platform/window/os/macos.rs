use std::collections::VecDeque;

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2::{ClassType as _, DefinedClass, MainThreadMarker, MainThreadOnly, Message as _, define_class, msg_send};
use objc2_app_kit::{
	NSApp, NSApplication, NSApplicationActivationPolicy, NSApplicationDelegate, NSApplicationTerminateReply,
	NSBackingStoreType, NSCursor, NSDragOperation, NSDraggingDestination, NSDraggingInfo, NSEvent, NSEventMask,
	NSEventModifierFlags, NSEventType, NSPasteboard, NSPasteboardTypeFileURL, NSPasteboardTypeString, NSResponder, NSScreen, NSView, NSWindow, NSWindowDelegate, NSWindowOcclusionState,
	NSWindowAnimationBehavior, NSWindowStyleMask,
};
use objc2_core_graphics::{CGAssociateMouseAndMouseCursorPosition, CGWarpMouseCursorPosition};
use objc2_foundation::{
	NSArray, NSAutoreleasePool, NSDate, NSDefaultRunLoopMode, NSNotification, NSObject, NSObjectProtocol, NSPoint, NSRect, NSSize,
	NSString, NSURL,
};

use super::callbacks::{Callbacks, Shared};
use crate::platform::window::input::{Keys, MouseKeys};
use crate::platform::window::{AppEvents, Event, Events, Features, FileEvents, Pointer, PointingDevice, Seat, Wait, WindowId};

mod dialogs;
mod game_mouse;
mod preferences;

use game_mouse::GameMice;
use preferences::PreferenceWatch;

/// Shared pointer to [`CallbackState`] for AppKit/GC callbacks; never hold `&mut` across run-loop calls (see [`super::callbacks`]).
type State = super::callbacks::Shared<CallbackState>;

/// State shared between AppKit callbacks and the pump, owned by [`App`] and freed after all callbacks detach.
struct CallbackState {
	/// Arrival-ordered events shared by delegates and pump so cross-window focus transitions stay ordered.
	events: VecDeque<Event>,
	/// What each open window last reported, so repeated notifications report only changes.
	windows: Vec<WindowReports>,
	/// The Game Controller mice's state; see [`GameMice`].
	mice: game_mouse::MiceState,
	/// The modifiers reported as held to the key window. It starts over when a window loses key focus, as the
	/// application's input does.
	modifiers: ModifierState,
}

impl CallbackState {
	fn reports(&mut self, window: WindowId) -> Option<&mut WindowReports> {
		self.windows.iter_mut().find(|reports| reports.window == window)
	}
}

/// The `WindowReports` struct keeps what one window's delegate last reported.
struct WindowReports {
	window: WindowId,
	zoomed: bool,
	/// The visibility the last [`Events::VisibilityChanged`] reported.
	visible: bool,
}

pub struct App {
	mtm: MainThreadMarker,
	_delegate: Retained<ApplicationDelegate>,
	/// Every open window, in creation order.
	windows: Vec<Window>,
	/// Top-left point where the next window cascades from, so each new window of this app is offset from the last one.
	next_window_cascade_top_left: Option<(f64, f64)>,
	/// The process has one cursor, so every window shares the record of which one holds it.
	cursor: CursorCapture,
	/// The source of [`PointingDevice::Mouse`] events, or `None` where Game Controller mice can't be trusted.
	game_mice: Option<GameMice>,
	/// The receiver of the shared color panel for the last color dialog, kept alive while the panel reports to it.
	color_dialog: Option<Retained<dialogs::ColorTarget>>,
	/// The results dialogs leave for the pump.
	dialog_results: dialogs::Results,
	/// Reports the accessibility display settings while the app lives.
	_preferences: PreferenceWatch,
	/// Declared last so it is freed after the delegates and observers above stopped reaching it.
	state: Callbacks<CallbackState>,
}

/// The `Window` struct keeps one native window and its delegate alive while the [`App`] has it open.
struct Window {
	id: WindowId,
	window: Retained<NSWindow>,
	_delegate: Retained<WindowDelegate>,
	/// Answers assistive technology on the content view; see [`crate::platform::window::App::update_accessibility`].
	accessibility: accesskit_macos::SubclassingAdapter,
	/// Whether the window was the key window when the adapter last heard, so it hears of each change once.
	accessibility_focused: bool,
}

/// Forwards AppKit accessibility queries/actions on the main thread into the pump's event queue.
struct AccessibilityHandler {
	state: Shared<CallbackState>,
	window: WindowId,
}

impl AccessibilityHandler {
	fn push(&self, event: crate::platform::window::AccessibilityEvents) {
		let window = self.window;
		self.state
			.with(|state| state.events.push_back(Event::Accessibility { window, event }));
		// Accessibility queries arrive without an NSEvent, which would leave a waiting poll asleep.
		post_wake_event();
	}
}

impl accesskit::ActivationHandler for AccessibilityHandler {
	fn request_initial_tree(&mut self) -> Option<accesskit::TreeUpdate> {
		// The tree lives with the application, which answers the event with a full tree.
		self.push(crate::platform::window::AccessibilityEvents::Activated);
		None
	}
}

impl accesskit::ActionHandler for AccessibilityHandler {
	fn do_action(&mut self, request: accesskit::ActionRequest) {
		self.push(crate::platform::window::AccessibilityEvents::Action(request));
	}
}

/// Tracks cursor capture (`Features::CAPTURE_CURSOR`) and per-window free-cursor shapes.
#[derive(Default)]
struct CursorCapture {
	/// Windows that capture the cursor while they have focus.
	windows: Vec<WindowId>,
	/// The shapes windows set with [`crate::platform::window::App::set_pointer`]. A window not listed shows the arrow.
	shapes: Vec<(WindowId, Pointer)>,
	/// The window holding the cursor and the screen point, in Core Graphics coordinates, the cursor is held at.
	held: Option<(WindowId, NSPoint)>,
	/// The window that had focus when no mouse button was last down. Another one waits to hold the cursor, so the press
	/// that gave it focus can still drag its title bar.
	settled: Option<WindowId>,
	/// Whether [`NSCursor::hide`] is active for [`Pointer::Hidden`] independently of `held`.
	hidden: bool,
	/// Accumulated warp offset (downward `y`) subtracted from the next AppKit motion delta.
	warp: (f64, f64),
}

impl CursorCapture {
	/// Makes `window` capture the cursor while it has focus, or stop capturing it.
	fn set_capturing(&mut self, window: WindowId, captures: bool) {
		self.windows.retain(|capturing| *capturing != window);
		if captures {
			self.windows.push(window);
		}
	}

	/// Returns whether `window` captures the cursor while it has focus.
	fn captures(&self, window: WindowId) -> bool {
		self.windows.contains(&window)
	}

	/// Records the shape `window` shows the free cursor in; the arrow needs no entry.
	fn set_shape(&mut self, window: WindowId, pointer: Pointer) {
		self.shapes.retain(|(shaped, _)| *shaped != window);
		if pointer != Pointer::Default {
			self.shapes.push((window, pointer));
		}
	}

	/// Holds the cursor for `window` at `point`, or moves an existing hold there.
	fn hold(&mut self, window: WindowId, point: NSPoint) {
		let from = NSEvent::mouseLocation();
		let (warp_x, warp_y) = self.warp;
		// Convert `mouseLocation` (bottom-up) and CG `point` (top-down) into AppKit's downward-growing deltas.
		let to_y = primary_display_height().map_or(point.y, |height| height - point.y);
		let (x, y) = (point.x - from.x, from.y - to_y);
		// The cursor usually stays where it is, which needs no warp.
		if x.abs() >= 1.0 || y.abs() >= 1.0 {
			self.warp = (warp_x + x, warp_y + y);
			let _ = CGWarpMouseCursorPosition(point);
		}
		if self.held.replace((window, point)).is_none() {
			// Disconnecting the cursor keeps it in place while motion events still report the mouse's movement.
			let _ = CGAssociateMouseAndMouseCursorPosition(false);
			NSCursor::hide();
		}
	}

	/// Gives the cursor back to the system where it's held.
	fn release(&mut self) {
		if self.held.take().is_some() {
			let _ = CGAssociateMouseAndMouseCursorPosition(true);
			NSCursor::unhide();
		}
	}

	fn holds(&self, window: WindowId) -> bool {
		self.held.is_some_and(|(held, _)| held == window)
	}

	/// Returns the shape `window` shows the cursor in.
	fn shape_of(&self, window: WindowId) -> Pointer {
		self.shapes
			.iter()
			.find(|(id, _)| *id == window)
			.map_or(Pointer::Default, |&(_, shape)| shape)
	}

	/// Returns a motion delta without the cursor jump from earlier warps.
	fn take_motion(&mut self, dx: f64, dy: f64) -> (f64, f64) {
		let (warp_x, warp_y) = std::mem::take(&mut self.warp);
		(dx - warp_x, dy - warp_y)
	}

	/// Applies `pointer` to the system cursor, balancing [`NSCursor::hide`] and [`NSCursor::unhide`] for [`Pointer::Hidden`].
	fn apply_shape(&mut self, pointer: Pointer) {
		if pointer == Pointer::Hidden {
			if !self.hidden {
				NSCursor::hide();
				self.hidden = true;
			}
		} else {
			self.unhide_shape();
			system_cursor(pointer).set();
		}
	}

	/// Restores cursor visibility if hidden by [`Pointer::Hidden`].
	fn unhide_shape(&mut self) {
		if self.hidden {
			NSCursor::unhide();
			self.hidden = false;
		}
	}

	/// Forgets `window`, releasing the cursor if it holds it.
	fn forget(&mut self, window: WindowId) {
		self.windows.retain(|capturing| *capturing != window);
		self.shapes.retain(|(shaped, _)| *shaped != window);
		self.unhide_shape();
		if self.holds(window) {
			self.release();
		}
	}
}

/// The `AppWaker` struct posts an empty application-defined event that ends a waiting poll.
#[derive(Clone)]
pub struct AppWaker;

impl AppWaker {
	pub fn wake(&self) {
		post_wake_event();
	}
}

/// Points one AppKit scroll line moves for a wheel without precise deltas: Chromium's `kScrollbarPixelsPerCocoaTick`.
const POINTS_PER_COCOA_LINE: f32 = 40.0;

/// Marks the application-defined events that only exist to end a waiting poll.
const WAKE_EVENT_SUBTYPE: i16 = 0x4245;

/// Posts an event that ends a waiting poll without producing an engine event.
fn post_wake_event() {
	let Some(event) = NSEvent::otherEventWithType_location_modifierFlags_timestamp_windowNumber_context_subtype_data1_data2(
		NSEventType::ApplicationDefined,
		NSPoint::new(0.0, 0.0),
		NSEventModifierFlags::empty(),
		0.0,
		0,
		None,
		WAKE_EVENT_SUBTYPE,
		0,
		0,
	) else {
		return;
	};
	// SAFETY: `postEvent:atStart:` is thread-safe per AppKit docs, and the main-thread app already created sharedApplication.
	let app = NSApplication::sharedApplication(unsafe { MainThreadMarker::new_unchecked() });
	app.postEvent_atStart(&event, false);
}

pub struct Handles {
	pub(crate) view: Retained<NSView>,
}

struct WindowDelegateIvars {
	state: State,
	window: WindowId,
}

struct ApplicationDelegateIvars {
	state: State,
}

define_class!(
	#[unsafe(super = NSObject)]
	#[thread_kind = MainThreadOnly]
	#[ivars = WindowDelegateIvars]
	struct WindowDelegate;

	// SAFETY: `WindowDelegate` inherits from NSObject and uses objc2's generated object layout and lifecycle.
	unsafe impl NSObjectProtocol for WindowDelegate {}

	// SAFETY: Every exported selector has the signature required by NSWindowDelegate and runs on the main thread.
	unsafe impl NSWindowDelegate for WindowDelegate {
		/// Only reports it, as the other platforms do: the application closes the window if it wants to.
		#[unsafe(method(windowShouldClose:))]
		fn window_should_close(&self, _window: &NSWindow) -> bool {
			self.push(Events::Close);
			false
		}

		#[unsafe(method(windowDidMiniaturize:))]
		fn window_did_miniaturize(&self, notification: &NSNotification) {
			self.push(Events::Minimize);
			self.update_visibility(notification);
		}

		#[unsafe(method(windowDidDeminiaturize:))]
		fn window_did_deminiaturize(&self, notification: &NSNotification) {
			self.update_visibility(notification);
		}

		#[unsafe(method(windowDidChangeOcclusionState:))]
		fn window_did_change_occlusion_state(&self, notification: &NSNotification) {
			self.update_visibility(notification);
		}

		#[unsafe(method(windowDidResize:))]
		fn window_did_resize(&self, notification: &NSNotification) {
			self.update_window_state(notification);
		}

		#[unsafe(method(windowDidChangeBackingProperties:))]
		fn window_did_change_backing_properties(&self, notification: &NSNotification) {
			self.update_window_state(notification);
		}

		#[unsafe(method(windowDidChangeScreen:))]
		fn window_did_change_screen(&self, notification: &NSNotification) {
			let Some(window) = notification.object().and_then(|object| object.downcast::<NSWindow>().ok()) else {
				return;
			};
			self.push(Events::DisplayChanged {
				refresh_interval: screen_refresh_interval(&window),
			});
		}

		#[unsafe(method(windowDidBecomeKey:))]
		fn window_did_become_key(&self, _notification: &NSNotification) {
			self.push(Events::FocusChanged(true));
		}

		#[unsafe(method(windowDidResignKey:))]
		fn window_did_resign_key(&self, _notification: &NSNotification) {
			self.push(Events::FocusChanged(false));
			self.ivars().state.with(|state| state.modifiers = ModifierState::default());
		}

		#[unsafe(method(windowDidEnterFullScreen:))]
		fn window_did_enter_full_screen(&self, _notification: &NSNotification) {
			self.push(Events::Maximize);
			self.set_zoomed(true);
		}

		#[unsafe(method(windowDidExitFullScreen:))]
		fn window_did_exit_full_screen(&self, _notification: &NSNotification) {
			self.set_zoomed(false);
		}
	}

	// SAFETY: Every exported selector has the signature required by NSDraggingDestination and runs on the main thread. A
	// window forwards these messages to its delegate while it's registered for dragged types.
	unsafe impl NSDraggingDestination for WindowDelegate {
		#[unsafe(method(draggingEntered:))]
		fn dragging_entered(&self, drag: &ProtocolObject<dyn NSDraggingInfo>) -> NSDragOperation {
			let files = dragged_files(drag);
			if files.is_empty() {
				return NSDragOperation::None;
			}
			self.push_files(FileEvents::Entered(files));
			self.push_drag_position(drag);
			NSDragOperation::Copy
		}

		#[unsafe(method(draggingUpdated:))]
		fn dragging_updated(&self, drag: &ProtocolObject<dyn NSDraggingInfo>) -> NSDragOperation {
			if dragged_files(drag).is_empty() {
				return NSDragOperation::None;
			}
			self.push_drag_position(drag);
			NSDragOperation::Copy
		}

		// Only motion updates a drag, so one that rests wakes nothing.
		#[unsafe(method(wantsPeriodicDraggingUpdates))]
		fn wants_periodic_dragging_updates(&self) -> bool {
			false
		}

		#[unsafe(method(draggingExited:))]
		fn dragging_exited(&self, _drag: Option<&ProtocolObject<dyn NSDraggingInfo>>) {
			self.push_files(FileEvents::Left);
		}

		#[unsafe(method(prepareForDragOperation:))]
		fn prepare_for_drag_operation(&self, _drag: &ProtocolObject<dyn NSDraggingInfo>) -> bool {
			true
		}

		#[unsafe(method(performDragOperation:))]
		fn perform_drag_operation(&self, drag: &ProtocolObject<dyn NSDraggingInfo>) -> bool {
			let files = dragged_files(drag);
			let takes = !files.is_empty();
			// A drop leaves the application the files came from active, so whatever it asks next would get no keys.
			if takes && let Some(window) = drag.draggingDestinationWindow() {
				window.makeKeyAndOrderFront(None);
				NSApplication::sharedApplication(self.mtm()).activate();
			}
			// An empty drop still ends the drag that entered.
			self.push_files(if takes { FileEvents::Dropped(files) } else { FileEvents::Left });
			takes
		}
	}
);

define_class!(
	/// `NSWindow` subclass allowing borderless windows to become key/main so AppKit doesn't beep on key presses.
	#[unsafe(super(NSWindow, NSResponder, NSObject))]
	#[thread_kind = MainThreadOnly]
	struct EngineWindow;

	impl EngineWindow {
		#[unsafe(method(canBecomeKeyWindow))]
		fn can_become_key_window(&self) -> bool {
			true
		}

		#[unsafe(method(canBecomeMainWindow))]
		fn can_become_main_window(&self) -> bool {
			true
		}
	}
);

define_class!(
	#[unsafe(super = NSObject)]
	#[thread_kind = MainThreadOnly]
	#[ivars = ApplicationDelegateIvars]
	struct ApplicationDelegate;

	// SAFETY: `ApplicationDelegate` inherits from NSObject and uses objc2's generated object layout and lifecycle.
	unsafe impl NSObjectProtocol for ApplicationDelegate {}

	// SAFETY: Every exported selector has the signature required by NSApplicationDelegate and runs on the main thread.
	unsafe impl NSApplicationDelegate for ApplicationDelegate {
		#[unsafe(method(applicationShouldHandleReopen:hasVisibleWindows:))]
		fn application_should_handle_reopen(&self, sender: &NSApplication, has_visible_windows: bool) -> bool {
			if !has_visible_windows || sender.keyWindow().is_none() {
				restore_windows(sender);
			}

			true
		}

		#[unsafe(method(applicationDidBecomeActive:))]
		fn application_did_become_active(&self, notification: &NSNotification) {
			let Some(sender) = notification
				.object()
				.and_then(|object| object.downcast::<NSApplication>().ok())
			else {
				return;
			};
			if sender.keyWindow().is_none() {
				restore_windows(&sender);
			}
		}

		#[unsafe(method(applicationDidChangeScreenParameters:))]
		fn application_did_change_screen_parameters(&self, _notification: &NSNotification) {
			// Display mode changes notify the app, not windows; broadcast to all windows without invoking callbacks.
			let windows = NSApp(self.mtm()).windows();
			self.ivars().state.with(|state| {
				state.events.extend(windows.iter().map(|window| Event::Window {
					window: window_id(&window),
					event: Events::DisplayChanged {
						refresh_interval: screen_refresh_interval(&window),
					},
				}))
			});
			post_wake_event();
		}

		#[unsafe(method(applicationShouldTerminate:))]
		fn application_should_terminate(&self, _sender: &NSApplication) -> NSApplicationTerminateReply {
			// The engine owns shutdown, so AppKit must not exit the process underneath it.
			self.ivars()
				.state
				.with(|state| state.events.push_back(Event::App(AppEvents::Quit)));
			post_wake_event();
			NSApplicationTerminateReply::TerminateCancel
		}
	}
);

impl WindowDelegate {
	fn new(mtm: MainThreadMarker, state: State, window: WindowId) -> Retained<Self> {
		let this = Self::alloc(mtm).set_ivars(WindowDelegateIvars { state, window });
		// SAFETY: `this` is a freshly allocated subclass with initialized ivars and the inherited NSObject initializer.
		unsafe { msg_send![super(this), init] }
	}

	fn push(&self, event: Events) {
		let ivars = self.ivars();
		let window = ivars.window;
		ivars
			.state
			.with(|state| state.events.push_back(Event::Window { window, event }));
		// Notifications can arrive without an NSEvent, which would leave a waiting poll asleep.
		post_wake_event();
	}

	fn push_files(&self, event: FileEvents) {
		let ivars = self.ivars();
		let window = ivars.window;
		ivars.state.with(|state| state.events.push_back(Event::Files { window, event }));
		// Drags arrive without an NSEvent, which would leave a waiting poll asleep.
		post_wake_event();
	}

	/// Reports where `drag` is in the window.
	fn push_drag_position(&self, drag: &ProtocolObject<dyn NSDraggingInfo>) {
		let content = drag.draggingDestinationWindow().and_then(|window| window.contentView());
		let place = content.and_then(|content| normalize_mouse_position(drag.draggingLocation(), content.frame()));
		if let Some((x, y)) = place {
			self.push_files(FileEvents::Moved { x, y });
		}
	}

	/// Records whether the window is zoomed and returns whether it was before.
	fn set_zoomed(&self, zoomed: bool) -> bool {
		let window = self.ivars().window;
		self.ivars().state.with(|state| {
			state
				.reports(window)
				.is_some_and(|reports| std::mem::replace(&mut reports.zoomed, zoomed))
		})
	}

	/// Reports visibility changes by re-reading full occlusion/miniaturization state (notifications can arrive in any order).
	fn update_visibility(&self, notification: &NSNotification) {
		let Some(window) = notification.object().and_then(|object| object.downcast::<NSWindow>().ok()) else {
			return;
		};
		let visible = window_is_visible(&window);
		let id = self.ivars().window;
		let changed = self.ivars().state.with(|state| {
			state
				.reports(id)
				.is_some_and(|reports| std::mem::replace(&mut reports.visible, visible) != visible)
		});
		if changed {
			self.push(Events::VisibilityChanged(visible));
		}
	}

	/// Publishes the drawable pixel size so layout matches the swapchain after resize or display changes.
	fn update_window_state(&self, notification: &NSNotification) {
		let Some(window) = notification.object().and_then(|object| object.downcast::<NSWindow>().ok()) else {
			return;
		};
		if let Some((width, height)) = drawable_size(&window) {
			self.push(Events::Resize {
				width,
				height,
				scale: window.backingScaleFactor() as f32,
			});
		}

		let is_zoomed = window.isZoomed();
		if self.set_zoomed(is_zoomed) != is_zoomed && is_zoomed {
			self.push(Events::Maximize);
		}
	}
}

/// Returns the paths of the files `drag` carries. The window registers for files alone, so other drags never get here.
fn dragged_files(drag: &ProtocolObject<dyn NSDraggingInfo>) -> Vec<std::path::PathBuf> {
	// SAFETY: `NSURL` reads from pasteboards, and no options are passed.
	let urls = unsafe {
		drag.draggingPasteboard()
			.readObjectsForClasses_options(&NSArray::from_slice(&[NSURL::class()]), None)
	};
	urls.into_iter()
		.flatten()
		.filter_map(|url| url.downcast::<NSURL>().ok())
		.filter(|url| url.isFileURL())
		.filter_map(|url| url.to_file_path())
		.collect()
}

impl ApplicationDelegate {
	fn new(mtm: MainThreadMarker, state: State) -> Retained<Self> {
		let this = Self::alloc(mtm).set_ivars(ApplicationDelegateIvars { state });
		// SAFETY: `this` is a freshly allocated subclass with initialized ivars and the inherited NSObject initializer.
		unsafe { msg_send![super(this), init] }
	}
}

/// Gives the front window the keys when no window has them.
///
/// AppKit leaves the application without a key window when its key window or a dialog closes, so keys would reach none of
/// the windows left until the user clicked one. An inactive application takes no focus from the active one.
fn focus_front_window(app: &NSApplication) {
	if !app.isActive() || app.keyWindow().is_some() {
		return;
	}
	// The windows are listed from front to back.
	let windows = app.orderedWindows();
	let next = windows.iter().find(|window| window.isVisible() && window.canBecomeKeyWindow());
	if let Some(next) = next {
		next.makeKeyAndOrderFront(None);
	}
}

/// Brings minimized or hidden windows back and gives the first one key focus.
fn restore_windows(app: &NSApplication) {
	let windows = app.windows();

	for window in windows.iter() {
		if window.isMiniaturized() {
			window.deminiaturize(None);
		}
	}

	if let Some(window) = windows.firstObject() {
		window.makeKeyAndOrderFront(None);
	}
}

/// Returns the refresh interval of the screen showing most of the window.
fn screen_refresh_interval(window: &NSWindow) -> Option<std::time::Duration> {
	let frames_per_second = window.screen()?.maximumFramesPerSecond();
	(frames_per_second > 0).then(|| std::time::Duration::from_secs_f64(1.0 / frames_per_second as f64))
}

/// Returns whether the window is visible (checks miniaturized too because occlusion lags the minimize animation).
fn window_is_visible(window: &NSWindow) -> bool {
	window.occlusionState().contains(NSWindowOcclusionState::Visible) && !window.isMiniaturized()
}

/// Returns the size of the window's content in pixels, rounded to whole pixels.
fn drawable_size(window: &NSWindow) -> Option<(u32, u32)> {
	let view = window.contentView()?;
	let size = view.convertRectToBacking(view.bounds()).size;
	Some((size.width.round() as u32, size.height.round() as u32))
}

fn window_id(window: &NSWindow) -> WindowId {
	WindowId::from_raw(window as *const NSWindow as u64)
}

/// Returns whether `window` is an app-created window (excluding AppKit dialogs, which handle their own input).
fn is_app_window(window: &NSWindow) -> bool {
	window
		.delegate()
		.is_some_and(|delegate| delegate.isKindOfClass(WindowDelegate::class()))
}

/// Height of the menu-bar display anchoring AppKit and Core Graphics screen coordinates.
fn primary_display_height() -> Option<f64> {
	let mtm = MainThreadMarker::new()?;
	Some(NSScreen::screens(mtm).firstObject()?.frame().size.height)
}

/// Where `window` holds the cursor, in top-down Core Graphics screen coordinates: where it's `held`, or else where it is,
/// or the center of the window's content when that's outside it.
fn hold_point(window: &NSWindow, held: Option<NSPoint>) -> Option<NSPoint> {
	let view = window.contentView()?;
	let frame = window.convertRectToScreen(view.convertRect_toView(view.bounds(), None));
	let height = primary_display_height()?;
	let point = held.unwrap_or_else(|| {
		let cursor = NSEvent::mouseLocation();
		NSPoint::new(cursor.x, height - cursor.y)
	});
	if contains(frame, NSPoint::new(point.x, height - point.y)) {
		return Some(point);
	}
	let x = frame.origin.x + frame.size.width / 2.0;
	let y = frame.origin.y + frame.size.height / 2.0;
	Some(NSPoint::new(x.round(), (height - y).round()))
}

/// Returns AppKit's cursor for `pointer`.
fn system_cursor(pointer: Pointer) -> Retained<NSCursor> {
	match pointer {
		Pointer::Default => NSCursor::arrowCursor(),
		Pointer::Hand => NSCursor::pointingHandCursor(),
		Pointer::Text => NSCursor::IBeamCursor(),
		Pointer::Grab => NSCursor::openHandCursor(),
		Pointer::Grabbing => NSCursor::closedHandCursor(),
		Pointer::Crosshair => NSCursor::crosshairCursor(),
		Pointer::NotAllowed => NSCursor::operationNotAllowedCursor(),
		Pointer::Hidden => NSCursor::arrowCursor(),
		Pointer::ResizeColumn => NSCursor::columnResizeCursor(),
		Pointer::ResizeRow => NSCursor::rowResizeCursor(),
	}
}

/// Returns whether `point` lies inside `rect`, both in the same coordinates.
fn contains(rect: NSRect, point: NSPoint) -> bool {
	let x = point.x - rect.origin.x;
	let y = point.y - rect.origin.y;
	(0.0..=rect.size.width).contains(&x) && (0.0..=rect.size.height).contains(&y)
}

/// Normalizes window center to `0` and edges to `-1..1`, preserving outside coordinates so callers can reject outside drops.
fn normalize_mouse_position(point: NSPoint, content_frame: NSRect) -> Option<(f32, f32)> {
	let width = content_frame.size.width as f32;
	let height = content_frame.size.height as f32;

	if width <= 0.0 || height <= 0.0 {
		return None;
	}

	let x = point.x as f32 - content_frame.origin.x as f32;
	let y = point.y as f32 - content_frame.origin.y as f32;

	let half_width = width / 2.0;
	let half_height = height / 2.0;

	let x = (x - half_width) / half_width;
	let y = (y - half_height) / half_height;

	Some((x, y))
}

fn pixel_extent_to_window_points(extent: utils::Extent, scale_factor: f64) -> NSSize {
	let scale_factor = scale_factor.max(1.0);

	NSSize::new(
		(extent.width() as f64 / scale_factor) as _,
		(extent.height() as f64 / scale_factor) as _,
	)
}

/// Returns pointer device, plus mouse when no Game Controller mouse is active.
fn pointing_devices(mouse: bool) -> impl Iterator<Item = PointingDevice> {
	[Some(PointingDevice::Pointer), mouse.then_some(PointingDevice::Mouse)]
		.into_iter()
		.flatten()
}

/// Maps AppKit mouse button events to `(MouseKeys, pressed)` (number 2 is middle; side buttons ignored).
fn mouse_button(event_type: NSEventType, number: isize) -> Option<(MouseKeys, bool)> {
	match event_type {
		NSEventType::LeftMouseDown => Some((MouseKeys::Left, true)),
		NSEventType::LeftMouseUp => Some((MouseKeys::Left, false)),
		NSEventType::RightMouseDown => Some((MouseKeys::Right, true)),
		NSEventType::RightMouseUp => Some((MouseKeys::Right, false)),
		NSEventType::OtherMouseDown if number == 2 => Some((MouseKeys::Middle, true)),
		NSEventType::OtherMouseUp if number == 2 => Some((MouseKeys::Middle, false)),
		_ => None,
	}
}

/// Emits pointer position before a button transition so drag endpoints stay accurate when AppKit coalesces motion.
fn append_pointer_position(window: &NSWindow, event: &NSEvent, time: u64, push: &mut impl FnMut(Events)) {
	let Some(content_view) = window.contentView() else {
		return;
	};
	let Some((x, y)) = normalize_mouse_position(event.locationInWindow(), content_view.frame()) else {
		return;
	};
	push(Events::PointerPosition {
		seat: Seat::stub(),
		x,
		y,
		time,
	});
}

/// Appends the physical key and any text produced by one AppKit keyboard event.
fn append_key_event(event: &NSEvent, push: &mut impl FnMut(Events)) {
	let pressed = event.r#type() == NSEventType::KeyDown;
	let key = keycode_to_key(event.keyCode());
	if let Some(key) = key {
		push(Events::Key {
			seat: Seat::stub(),
			pressed,
			// AppKit sends a held key's repeats as more key downs.
			repeat: pressed && event.isARepeat(),
			key,
		});
	}
	if !pressed || !accepts_text_input(event.modifierFlags()) {
		return;
	}
	let Some(characters) = event.characters() else {
		return;
	};
	for character in characters.to_string().chars().filter(|character| types_text(*character)) {
		push(Events::Character {
			seat: Seat::stub(),
			character,
			key,
		});
	}
}

/// The events whose modifier flags say which modifiers are down.
const CARRIES_MODIFIERS: NSEventMask = NSEventMask(
	NSEventMask::KeyDown.0
		| NSEventMask::KeyUp.0
		| NSEventMask::FlagsChanged.0
		| NSEventMask::MouseMoved.0
		| NSEventMask::LeftMouseDown.0
		| NSEventMask::LeftMouseUp.0
		| NSEventMask::LeftMouseDragged.0
		| NSEventMask::RightMouseDown.0
		| NSEventMask::RightMouseUp.0
		| NSEventMask::RightMouseDragged.0
		| NSEventMask::ScrollWheel.0,
);

/// Appends a modifier transition when AppKit reports a changed modifier bit.
fn append_modifier_event(modifier_state: &mut ModifierState, event: &NSEvent, push: &mut impl FnMut(Events)) {
	let Some(key) = modifier_keycode_to_key(event.keyCode()) else {
		return;
	};
	let Some(pressed) = modifier_state.update(key, event.modifierFlags()) else {
		return;
	};
	// Modifiers never repeat.
	push(Events::Key {
		seat: Seat::stub(),
		pressed,
		repeat: false,
		key,
	});
}

impl App {
	/// Connects to the windowing system; see [`crate::platform::window::App::new`].
	pub(crate) fn try_new(_: &str) -> Result<Self, String> {
		let mtm = MainThreadMarker::new()
			.ok_or("Failed to create MainThreadMarker. The app is probably being created on a non-main thread.")?;

		let app = NSApp(mtm);
		let state = Callbacks::new(CallbackState {
			events: VecDeque::new(),
			windows: Vec::new(),
			mice: game_mouse::MiceState::default(),
			modifiers: ModifierState::default(),
		});
		let delegate = ApplicationDelegate::new(mtm, state.pointer());
		let game_mice = GameMice::new(state.pointer());
		let preferences = PreferenceWatch::new(state.pointer());
		app.setDelegate(Some(ProtocolObject::from_ref(&*delegate)));

		Ok(App {
			mtm,
			_delegate: delegate,
			windows: Vec::new(),
			next_window_cascade_top_left: None,
			cursor: CursorCapture::default(),
			game_mice,
			color_dialog: None,
			dialog_results: dialogs::Results::default(),
			_preferences: preferences,
			state,
		})
	}

	/// Creates and shows a native window; see [`crate::platform::window::App::create_window`].
	pub(crate) fn create_window(
		&mut self,
		name: &str,
		extent: utils::Extent,
		features: Features,
		over: Option<WindowId>,
	) -> Result<WindowId, String> {
		// SAFETY: Window construction is confined to the main thread and the pool is drained before returning.
		let _pool = unsafe { NSAutoreleasePool::new() };

		let mtm = self.mtm;
		let app = NSApp(mtm);
		let scale_factor = NSScreen::mainScreen(mtm)
			.map(|screen| screen.backingScaleFactor())
			.unwrap_or(1.0);
		let window_size = pixel_extent_to_window_points(extent, scale_factor);

		let frame = NSRect::new(NSPoint::new(0.0, 0.0), window_size);
		let style = NSWindowStyleMask::Borderless | NSWindowStyleMask::Resizable;

		let style = style
			| if features.contains(Features::DECORATIONS) {
				NSWindowStyleMask::Titled | NSWindowStyleMask::Closable | NSWindowStyleMask::Miniaturizable
			} else {
				NSWindowStyleMask::empty()
			};

		// SAFETY: Valid designated `NSWindow` initializer on the main thread; `EngineWindow` adds no ivars.
		let window: Retained<NSWindow> = Retained::into_super(unsafe {
			msg_send![
				EngineWindow::alloc(mtm),
				initWithContentRect: frame,
				styleMask: style,
				backing: NSBackingStoreType::Buffered,
				defer: false
			]
		});
		// The window is owned by `Window`; AppKit must not free it when the user closes it.
		// SAFETY: Disabling release-on-close only changes ownership bookkeeping for a window we retain.
		unsafe { window.setReleasedWhenClosed(false) };

		let id = window_id(&window);
		// The delegate reads the window's reports from its first notification on.
		self.state.with(|state| {
			state.windows.push(WindowReports {
				window: id,
				zoomed: false,
				// Start false so the first visible report always fires and never leaves an on-demand loop asleep.
				visible: false,
			})
		});
		let delegate = WindowDelegate::new(mtm, self.state.pointer(), id);
		window.setDelegate(Some(ProtocolObject::from_ref(&*delegate)));
		let view = window
			.contentView()
			.ok_or("The window has no content view. AppKit should give every window one; recreate the window.")?;
		let handler = || AccessibilityHandler {
			state: self.state.pointer(),
			window: id,
		};
		// The adapter subclasses the view, which it must do before the window is shown or focused.
		// SAFETY: `view` is the window's live content view, which the window retains while the adapter holds it.
		let accessibility = unsafe {
			accesskit_macos::SubclassingAdapter::new(Retained::as_ptr(&view).cast_mut().cast(), handler(), handler())
		};

		window.setTitle(&NSString::from_str(name));
		window.setCanHide(false);
		window.setHidesOnDeactivate(false);
		window.setAcceptsMouseMovedEvents(true);

		if let Some(over) = over.and_then(|over| self.window(over)) {
			let content = |window: &NSWindow| window.contentRectForFrameRect(window.frame());
			let (under, own) = (content(over), content(&window));
			let origin = NSPoint::new(
				under.origin.x + (under.size.width - own.size.width) * 0.5,
				under.origin.y + (under.size.height - own.size.height) * 0.5,
			);
			window.setFrame_display(window.frameRectForContentRect(NSRect::new(origin, own.size)), false);
			// It takes the place of what `over` drew there, so it doesn't zoom in as other windows do.
			window.setAnimationBehavior(NSWindowAnimationBehavior::None);
		} else {
			// The first window is centered; every later one cascades from the point the previous window returned.
			let seed = self.next_window_cascade_top_left.unwrap_or_else(|| {
				window.center();
				let frame = window.frame();
				(frame.origin.x as f64, frame.origin.y as f64 + frame.size.height as f64)
			});
			let next = window.cascadeTopLeftFromPoint(NSPoint::new(seed.0, seed.1));
			self.next_window_cascade_top_left = Some((next.x as f64, next.y as f64));
		}

		if features.contains(Features::BACKGROUND) {
			// Never order in or activate background windows; Accessory avoids a Dock icon/menu bar.
			app.setActivationPolicy(NSApplicationActivationPolicy::Accessory);
		} else {
			app.setActivationPolicy(NSApplicationActivationPolicy::Regular);
			window.makeKeyAndOrderFront(None);
			app.activate();
		}
		// Publish actual backing size after placement in case the window landed on a different-scale display.
		if let Some((width, height)) = drawable_size(&window) {
			delegate.push(Events::Resize {
				width,
				height,
				scale: window.backingScaleFactor() as f32,
			});
		}
		delegate.push(Events::DisplayChanged {
			refresh_interval: screen_refresh_interval(&window),
		});

		// A background window never takes focus, so it would never hold the cursor anyway.
		if features.contains(Features::CAPTURE_CURSOR) && !features.contains(Features::BACKGROUND) {
			self.cursor.set_capturing(id, true);
		}

		self.windows.push(Window {
			id,
			window,
			_delegate: delegate,
			accessibility,
			accessibility_focused: false,
		});
		Ok(id)
	}

	/// Hands `update` to assistive technology; see [`crate::platform::window::App::update_accessibility`].
	pub(crate) fn update_accessibility(&mut self, id: WindowId, update: accesskit::TreeUpdate) {
		let Some(window) = self.windows.iter_mut().find(|window| window.id == id) else {
			return;
		};
		if let Some(events) = window.accessibility.update_if_active(|| update) {
			events.raise();
		}
	}

	/// Closes the window and forgets it; see [`crate::platform::window::App::destroy_window`].
	pub(crate) fn destroy_window(&mut self, id: WindowId) {
		let Some(index) = self.windows.iter().position(|window| window.id == id) else {
			return;
		};
		let window = self.windows.remove(index);
		self.cursor.forget(id);
		// Without a delegate, closing reports nothing, so the reports can go.
		window.window.setDelegate(None);
		window.window.close();
		self.state.with(|state| state.windows.retain(|reports| reports.window != id));

		focus_front_window(&NSApp(self.mtm));
	}

	fn window(&self, id: WindowId) -> Option<&NSWindow> {
		self.windows
			.iter()
			.find_map(|window| (window.id == id).then_some(&*window.window))
	}

	pub(crate) fn handles(&self, id: WindowId) -> Option<Handles> {
		Some(Handles {
			view: self.window(id)?.contentView()?.retain(),
		})
	}

	pub(crate) fn extent(&self, id: WindowId) -> Option<utils::Extent> {
		let (width, height) = drawable_size(self.window(id)?)?;
		Some(utils::Extent::rectangle(width, height))
	}

	pub(crate) fn refresh_interval(&self, id: WindowId) -> Option<std::time::Duration> {
		screen_refresh_interval(self.window(id)?)
	}

	pub(crate) fn is_visible(&self, id: WindowId) -> bool {
		self.window(id).is_some_and(window_is_visible)
	}

	/// Pumps the native queue and yields its events; see [`crate::platform::window::App::poll`].
	pub(crate) fn poll(&mut self, wait: Wait) -> impl Iterator<Item = Event> + '_ {
		let app = NSApp(self.mtm);
		let state = self.state.pointer();

		// Wait only on the first dequeue and only if no delegate/dialog events are already queued.
		let mut expiration = match wait {
			Wait::Immediate => None,
			Wait::Until(deadline) => Some(NSDate::dateWithTimeIntervalSinceNow(
				deadline.saturating_duration_since(std::time::Instant::now()).as_secs_f64(),
			)),
			Wait::Forever => Some(NSDate::distantFuture()),
		}
		.filter(|_| self.dialog_results.borrow().is_empty() && state.with(|state| state.events.is_empty()));
		if let Some(game_mice) = &self.game_mice {
			game_mice.rearm_wake();
		}
		// AppKit events stand in for a Game Controller mouse while none is connected.
		let mouse_from_appkit = !self.game_mice.as_ref().is_some_and(GameMice::connected);

		while let Some(event) = app.nextEventMatchingMask_untilDate_inMode_dequeue(
			NSEventMask::Any,
			expiration.take().as_deref(),
			// SAFETY: NSDefaultRunLoopMode is an immutable process-lifetime Foundation constant.
			unsafe { NSDefaultRunLoopMode },
			true,
		) {
			// Each read is an Objective-C message send, and the type cannot change while this event is handled.
			let event_type = event.r#type();
			if event_type == NSEventType::ApplicationDefined && event.subtype().0 == WAKE_EVENT_SUBTYPE {
				continue;
			}
			self.dispatch_event(&app, &event, event_type, mouse_from_appkit);
		}

		self.update_cursor_capture(&app);
		// The adapter tells assistive technology where focus is from whether its window is the key window.
		for window in &mut self.windows {
			let focused = window.window.isKeyWindow();
			if focused != window.accessibility_focused {
				window.accessibility_focused = focused;
				if let Some(events) = window.accessibility.update_view_focus_state(focused) {
					events.raise();
				}
			}
		}

		if !self.dialog_results.borrow().is_empty() {
			focus_front_window(&app);
		}
		// Dialog results join the queue after this poll's input.
		let mut results = self.dialog_results.borrow_mut();
		state.with(|state| {
			state.events.extend(
				results
					.drain(..)
					.map(|(id, result)| Event::App(AppEvents::Dialog { id, result })),
			)
		});
		drop(results);

		std::iter::from_fn(move || state.with(|state| state.events.pop_front()))
	}

	/// Turns the main run loop until `ready` becomes `true`, a wake event arrives, or `deadline` passes.
	///
	/// Unlike [`Self::poll`], this exits the instant the display link delivers a drawable instead of draining queued
	/// AppKit events or updating cursor capture and accessibility state, leaving that work for the next tick after
	/// presentation.
	pub(crate) fn wait_for_wake(
		&mut self,
		deadline: std::time::Instant,
		mut ready: impl FnMut() -> bool,
	) -> impl Iterator<Item = Event> + '_ {
		let app = NSApp(self.mtm);
		let state = self.state.pointer();
		let mouse_from_appkit = !self.game_mice.as_ref().is_some_and(GameMice::connected);

		while !ready() {
			let now = std::time::Instant::now();
			if now >= deadline {
				break;
			}
			let expiration = NSDate::dateWithTimeIntervalSinceNow(deadline.saturating_duration_since(now).as_secs_f64());
			let Some(event) = app.nextEventMatchingMask_untilDate_inMode_dequeue(
				NSEventMask::Any,
				Some(&expiration),
				// SAFETY: NSDefaultRunLoopMode is an immutable process-lifetime Foundation constant.
				unsafe { NSDefaultRunLoopMode },
				true,
			) else {
				break;
			};
			let event_type = event.r#type();
			if event_type == NSEventType::ApplicationDefined && event.subtype().0 == WAKE_EVENT_SUBTYPE {
				break;
			}
			// The display link callback can fire on the run loop right before AppKit returns an unrelated queued event.
			// Put that event back at the head of the queue untouched so `take_drawable` and `present` run first.
			if ready() {
				app.postEvent_atStart(&event, true);
				break;
			}
			self.dispatch_event(&app, &event, event_type, mouse_from_appkit);
		}

		std::iter::from_fn(move || state.with(|state| state.events.pop_front()))
	}

	/// Translates one AppKit event into engine events and forwards non-key events back to `app`.
	fn dispatch_event(&mut self, app: &NSApplication, event: &NSEvent, event_type: NSEventType, mouse_from_appkit: bool) {
		let state = self.state.pointer();
		// Non-app windows (dialogs, desktop) still pass through to AppKit below.
		let window = event.window(self.mtm).filter(|window| is_app_window(window));
		// Re-apply cursor shape after `sendEvent` in case AppKit reset it (e.g. from a window edge).
		let mut shape = None;
		if let Some(window) = &window {
			let time = (event.timestamp() * 1000.0) as u64;
			let id = window_id(window);
			let captured = self.cursor.holds(id);
			let cursor = &mut self.cursor;
			// Translating only reads the event and the window, so no callback runs while the state is borrowed.
			state.with(|CallbackState { events, modifiers, .. }| {
				let push = &mut |event| events.push_back(Event::Window { window: id, event });

				// The modifiers go first, so what they change sees them.
				if event_type == NSEventType::FlagsChanged {
					append_modifier_event(modifiers, event, push);
				}
				if NSEventMask::from_type(event_type).intersects(CARRIES_MODIFIERS) {
					for (key, pressed) in modifiers.reconcile(event.modifierFlags(), window.isKeyWindow()) {
						push(Events::Key {
							seat: Seat::stub(),
							pressed,
							repeat: false,
							key,
						});
					}
				}
				if let Some((button, pressed)) = mouse_button(event_type, event.buttonNumber()) {
					// The position goes first so the button event lands at the drag endpoint.
					if !captured {
						append_pointer_position(window, event, time, push);
					}
					for device in pointing_devices(mouse_from_appkit) {
						push(Events::Button {
							seat: Seat::stub(),
							device,
							pressed,
							button,
						});
					}
				}
				match event_type {
					NSEventType::MouseMoved
					| NSEventType::LeftMouseDragged
					| NSEventType::RightMouseDragged
					| NSEventType::OtherMouseDragged => {
						// Emit relative motion and normalized position (omit the held position while captured).
						let (dx, dy) = cursor.take_motion(event.deltaX(), event.deltaY());
						for device in pointing_devices(mouse_from_appkit) {
							push(Events::MouseMove {
								seat: Seat::stub(),
								device,
								dx: dx as f32,
								// AppKit deltas grow downward.
								dy: -dy as f32,
								time,
							});
						}
						if !captured {
							append_pointer_position(window, event, time, push);
							shape = Some(cursor.shape_of(id));
						}
					}
					NSEventType::ScrollWheel => {
						// Precise devices report points; line wheels report lines (40 pts each, matching Chromium).
						let scale = if event.hasPreciseScrollingDeltas() { 1.0 } else { POINTS_PER_COCOA_LINE };
						let dx = event.scrollingDeltaX() as f32 * scale;
						let dy = event.scrollingDeltaY() as f32 * scale;

						// Game Controller wheels report unreliably, so both devices scroll by AppKit's events.
						if dx != 0.0 || dy != 0.0 {
							for device in pointing_devices(true) {
								push(Events::Scroll {
									seat: Seat::stub(),
									device,
									dx,
									dy,
									time,
								});
							}
						}
					}
					NSEventType::KeyDown | NSEventType::KeyUp => {
						append_key_event(event, push);
					}
					_ => {}
				}
			});
		}

		// Re-dispatch to AppKit for native chrome/resizing/dialogs, but swallow app key events to avoid system beeps.
		if window.is_none()
			|| !matches!(
				event_type,
				NSEventType::KeyDown | NSEventType::KeyUp | NSEventType::FlagsChanged
			) {
			app.sendEvent(event);
		}
		if let Some(shape) = shape {
			self.cursor.apply_shape(shape);
		}
	}

	/// Holds the cursor for the focused window while it captures it, and frees it otherwise. A window that a press gave
	/// focus waits for the release.
	fn update_cursor_capture(&mut self, app: &NSApplication) {
		let focused = app.keyWindow().filter(|window| app.isActive() && !window.isMiniaturized());
		if NSEvent::pressedMouseButtons() == 0 {
			self.cursor.settled = focused.as_deref().map(window_id);
		}
		let target = focused.and_then(|window| {
			let id = window_id(&window);
			if !self.cursor.captures(id) || self.cursor.settled != Some(id) {
				return None;
			}
			let held = self.cursor.held.filter(|(held, _)| *held == id).map(|(_, point)| point);
			Some((id, hold_point(&window, held)?))
		});

		if self.cursor.held != target {
			if !target.is_some_and(|(window, _)| self.cursor.holds(window)) {
				self.cursor.release();
			}
			if let Some((window, point)) = target {
				self.cursor.hold(window, point);
			}
		}
		if self.cursor.hidden && !app.isActive() {
			self.cursor.unhide_shape();
		}
	}

	pub(crate) fn waker(&self) -> AppWaker {
		AppWaker
	}

	/// Puts `text` on the general pasteboard; see [`crate::platform::window::App::set_clipboard_text`].
	pub(crate) fn set_clipboard_text(&mut self, text: &str) -> Result<(), String> {
		let pasteboard = NSPasteboard::generalPasteboard();
		// A pasteboard takes new contents only after its owner clears it.
		pasteboard.clearContents();
		if pasteboard.setString_forType(&NSString::from_str(text), unsafe { NSPasteboardTypeString }) {
			Ok(())
		} else {
			Err("The clipboard was not set. The most likely cause is that macOS refused the pasteboard write, as it may while another application holds the pasteboard. Copy the text again.".to_owned())
		}
	}

	/// Toggles cursor capture for `id` while focused; see [`crate::platform::window::App::set_cursor_capture`].
	pub(crate) fn set_cursor_capture(&mut self, id: WindowId, captures: bool) {
		if self.window(id).is_none() {
			return;
		}
		self.cursor.set_capturing(id, captures);
		if !captures && self.cursor.holds(id) {
			self.cursor.release();
		}
	}

	/// Starts or stops taking files dragged over `id`; see [`crate::platform::window::App::set_file_drops`].
	pub(crate) fn set_file_drops(&mut self, id: WindowId, accepts: bool) {
		let Some(window) = self.window(id) else {
			return;
		};
		if accepts {
			// SAFETY: The type is an immutable AppKit constant.
			window.registerForDraggedTypes(&NSArray::from_slice(&[unsafe { NSPasteboardTypeFileURL }]));
		} else {
			window.unregisterDraggedTypes();
		}
	}

	/// Sets `id`'s cursor shape (applied immediately if hovered and uncaptured); see [`crate::platform::window::App::set_pointer`].
	pub(crate) fn set_pointer(&mut self, id: WindowId, pointer: Pointer) {
		let Some(window) = self.window(id) else {
			return;
		};
		let hovered = window.isKeyWindow()
			&& window
				.contentView()
				.is_some_and(|view| contains(view.frame(), window.mouseLocationOutsideOfEventStream()));
		self.cursor.set_shape(id, pointer);
		if hovered && !self.cursor.holds(id) {
			self.cursor.apply_shape(pointer);
		} else if !hovered {
			self.cursor.unhide_shape();
		}
	}

	/// Opens an AppKit dialog; see [`crate::platform::window::App::open_dialog`].
	pub(crate) fn open_dialog(
		&mut self,
		id: crate::platform::window::DialogId,
		dialog: &crate::platform::window::Dialog,
		parent: Option<WindowId>,
	) -> Result<(), crate::platform::window::DialogError> {
		let parent = parent.and_then(|parent| {
			self.windows
				.iter()
				.find_map(|window| (window.id == parent).then(|| window.window.clone()))
		});
		dialogs::open(
			self.mtm,
			&self.dialog_results,
			&mut self.color_dialog,
			id,
			dialog,
			parent.as_deref(),
		)
	}
}

impl Drop for App {
	fn drop(&mut self) {
		while let Some(id) = self.windows.last().map(|window| window.id) {
			self.destroy_window(id);
		}
		// Detach unretained delegate before fields drop (observers detach, then callback state frees last).
		NSApp(self.mtm).setDelegate(None);
	}
}

/// Filters out control chars (`Events::Key`) and AppKit's private-use function-key range (`U+F700..=U+F8FF`).
fn types_text(character: char) -> bool {
	!character.is_control() && !('\u{F700}'..='\u{F8FF}').contains(&character)
}

fn accepts_text_input(flags: NSEventModifierFlags) -> bool {
	!flags.intersects(NSEventModifierFlags::Command | NSEventModifierFlags::Control)
}

#[derive(Debug, Default, Clone, Copy)]
struct ModifierState {
	shift_left: bool,
	shift_right: bool,
	control_left: bool,
	control_right: bool,
	alt_left: bool,
	alt_right: bool,
	meta_left: bool,
	meta_right: bool,
	caps_lock: bool,
}

impl ModifierState {
	/// Applies one modifier key event and returns the key's new pressed state when it changed.
	fn update(&mut self, key: Keys, flags: NSEventModifierFlags) -> Option<bool> {
		use NSEventModifierFlags as Flags;

		let (current, other, flag) = match key {
			Keys::ShiftLeft => (&mut self.shift_left, &mut self.shift_right, Flags::Shift),
			Keys::ShiftRight => (&mut self.shift_right, &mut self.shift_left, Flags::Shift),
			Keys::ControlLeft => (&mut self.control_left, &mut self.control_right, Flags::Control),
			Keys::ControlRight => (&mut self.control_right, &mut self.control_left, Flags::Control),
			Keys::AltLeft => (&mut self.alt_left, &mut self.alt_right, Flags::Option),
			Keys::AltRight => (&mut self.alt_right, &mut self.alt_left, Flags::Option),
			Keys::MetaLeft => (&mut self.meta_left, &mut self.meta_right, Flags::Command),
			Keys::MetaRight => (&mut self.meta_right, &mut self.meta_left, Flags::Command),
			Keys::CapsLock => {
				let pressed = flags.contains(Flags::CapsLock);
				return (std::mem::replace(&mut self.caps_lock, pressed) != pressed).then_some(pressed);
			}
			_ => return None,
		};
		update_modifier_side(current, other, flags.contains(flag))
	}

	/// Brings the modifiers in line with `flags`, the ones an event says are down, and returns the keys that changed.
	///
	/// AppKit reports no key event for a modifier pressed or let go while another application has the keyboard, or while
	/// a system shortcut such as a screenshot runs. A flag doesn't say which side is down, so a missed press counts as
	/// the left one. Only a window that `focused` says has the keyboard gets presses.
	fn reconcile(&mut self, flags: NSEventModifierFlags, focused: bool) -> impl Iterator<Item = (Keys, bool)> {
		use NSEventModifierFlags as Flags;

		let pairs = [
			(Flags::Shift, &mut self.shift_left, &mut self.shift_right, Keys::ShiftLeft, Keys::ShiftRight),
			(Flags::Control, &mut self.control_left, &mut self.control_right, Keys::ControlLeft, Keys::ControlRight),
			(Flags::Option, &mut self.alt_left, &mut self.alt_right, Keys::AltLeft, Keys::AltRight),
			(Flags::Command, &mut self.meta_left, &mut self.meta_right, Keys::MetaLeft, Keys::MetaRight),
		];
		let changed = pairs.map(|(flag, left, right, left_key, right_key)| {
			if !flags.contains(flag) {
				[(left, left_key), (right, right_key)].map(|(side, key)| std::mem::take(side).then_some((key, false)))
			} else if focused && !*left && !*right {
				*left = true;
				[Some((left_key, true)), None]
			} else {
				[None, None]
			}
		});
		changed.into_iter().flatten().flatten()
	}
}

/// Updates one side of a modifier pair from the shared flag (toggling if the opposite side keeps the flag on).
fn update_modifier_side(current: &mut bool, other: &mut bool, flag_on: bool) -> Option<bool> {
	if !flag_on {
		*other = false;
	}
	let next = flag_on && !(*other && *current);
	(std::mem::replace(current, next) != next).then_some(next)
}

fn modifier_keycode_to_key(code: u16) -> Option<Keys> {
	match code {
		56 => Some(Keys::ShiftLeft),
		60 => Some(Keys::ShiftRight),
		59 => Some(Keys::ControlLeft),
		62 => Some(Keys::ControlRight),
		58 => Some(Keys::AltLeft),
		61 => Some(Keys::AltRight),
		55 => Some(Keys::MetaLeft),
		54 => Some(Keys::MetaRight),
		57 => Some(Keys::CapsLock),
		_ => None,
	}
}

fn keycode_to_key(code: u16) -> Option<Keys> {
	match code {
		0 => Some(Keys::A),
		11 => Some(Keys::B),
		8 => Some(Keys::C),
		2 => Some(Keys::D),
		14 => Some(Keys::E),
		3 => Some(Keys::F),
		5 => Some(Keys::G),
		4 => Some(Keys::H),
		34 => Some(Keys::I),
		38 => Some(Keys::J),
		40 => Some(Keys::K),
		37 => Some(Keys::L),
		46 => Some(Keys::M),
		45 => Some(Keys::N),
		31 => Some(Keys::O),
		35 => Some(Keys::P),
		12 => Some(Keys::Q),
		15 => Some(Keys::R),
		1 => Some(Keys::S),
		17 => Some(Keys::T),
		32 => Some(Keys::U),
		9 => Some(Keys::V),
		13 => Some(Keys::W),
		7 => Some(Keys::X),
		16 => Some(Keys::Y),
		6 => Some(Keys::Z),
		18 => Some(Keys::Num1),
		19 => Some(Keys::Num2),
		20 => Some(Keys::Num3),
		21 => Some(Keys::Num4),
		23 => Some(Keys::Num5),
		22 => Some(Keys::Num6),
		26 => Some(Keys::Num7),
		28 => Some(Keys::Num8),
		25 => Some(Keys::Num9),
		29 => Some(Keys::Num0),
		82 => Some(Keys::NumPad0),
		83 => Some(Keys::NumPad1),
		84 => Some(Keys::NumPad2),
		85 => Some(Keys::NumPad3),
		86 => Some(Keys::NumPad4),
		87 => Some(Keys::NumPad5),
		88 => Some(Keys::NumPad6),
		89 => Some(Keys::NumPad7),
		91 => Some(Keys::NumPad8),
		92 => Some(Keys::NumPad9),
		69 => Some(Keys::NumPadAdd),
		78 => Some(Keys::NumPadSubtract),
		67 => Some(Keys::NumPadMultiply),
		75 => Some(Keys::NumPadDivide),
		65 => Some(Keys::NumPadDecimal),
		76 => Some(Keys::NumPadEnter),
		51 => Some(Keys::Backspace),
		48 => Some(Keys::Tab),
		36 => Some(Keys::Enter),
		49 => Some(Keys::Space),
		47 => Some(Keys::Period),
		114 => Some(Keys::Insert),
		117 => Some(Keys::Delete),
		115 => Some(Keys::Home),
		119 => Some(Keys::End),
		116 => Some(Keys::PageUp),
		121 => Some(Keys::PageDown),
		123 => Some(Keys::ArrowLeft),
		124 => Some(Keys::ArrowRight),
		125 => Some(Keys::ArrowDown),
		126 => Some(Keys::ArrowUp),
		53 => Some(Keys::Escape),
		122 => Some(Keys::F1),
		120 => Some(Keys::F2),
		99 => Some(Keys::F3),
		118 => Some(Keys::F4),
		96 => Some(Keys::F5),
		97 => Some(Keys::F6),
		98 => Some(Keys::F7),
		100 => Some(Keys::F8),
		101 => Some(Keys::F9),
		109 => Some(Keys::F10),
		103 => Some(Keys::F11),
		111 => Some(Keys::F12),
		71 => Some(Keys::NumLock),
		_ => None,
	}
}

#[cfg(test)]
mod tests {
	use objc2_foundation::{NSPoint, NSRect, NSSize};

	use objc2_app_kit::NSEventModifierFlags as Flags;

	use super::{Keys, ModifierState, normalize_mouse_position, types_text};

	#[test]
	fn a_modifier_changed_where_its_key_event_went_elsewhere_is_reported_by_the_next_event() {
		let mut modifiers = ModifierState::default();
		let mut next = |flags, focused| modifiers.reconcile(flags, focused).collect::<Vec<_>>();
		assert_eq!(next(Flags::Command, false), [], "Cmd held over another application's window isn't this one's");
		assert_eq!(next(Flags::Command | Flags::Shift, true), [(Keys::ShiftLeft, true), (Keys::MetaLeft, true)]);
		assert_eq!(next(Flags::Command | Flags::Shift, true), [], "Nothing changed");
		assert_eq!(next(Flags::Command, true), [(Keys::ShiftLeft, false)]);
		assert_eq!(next(Flags::empty(), false), [(Keys::MetaLeft, false)]);
	}

	#[test]
	fn keys_that_type_no_text_report_no_characters() {
		// AppKit's up arrow, F1, and the end of its function-key range, then Enter's carriage return.
		for character in ['\u{F700}', '\u{F704}', '\u{F8FF}', '\r'] {
			assert!(!types_text(character), "{character:?} is not text");
		}
		for character in ['a', 'Ñ', ' ', '€'] {
			assert!(types_text(character), "{character:?} is text");
		}
	}

	#[test]
	fn normalize_mouse_position_uses_the_content_frame_edges() {
		let frame = NSRect::new(NSPoint::new(10.0, 20.0), NSSize::new(200.0, 100.0));

		let top_left = normalize_mouse_position(NSPoint::new(10.0, 120.0), frame).unwrap();
		let bottom_right = normalize_mouse_position(NSPoint::new(210.0, 20.0), frame).unwrap();

		assert_eq!(top_left, (-1.0, 1.0));
		assert_eq!(bottom_right, (1.0, -1.0));
	}

	#[test]
	fn normalize_mouse_position_preserves_captured_positions_outside_the_window() {
		let frame = NSRect::new(NSPoint::new(10.0, 20.0), NSSize::new(200.0, 100.0));
		assert_eq!(
			normalize_mouse_position(NSPoint::new(-90.0, -30.0), frame),
			Some((-2.0, -2.0))
		);
		assert_eq!(normalize_mouse_position(NSPoint::new(310.0, 170.0), frame), Some((2.0, 2.0)));
	}
}
