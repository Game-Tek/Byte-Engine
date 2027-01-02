//! The editor's share of the game's input.
//!
//! The editor adds an input layer to the game's collector, so it pulls before the game's actions resolve. While the
//! editor is open, the layer captures everything, so the game sees no input at all; while it's closed, it passes
//! everything, and only watches for the key that opens it.

#![expect(
	clippy::disallowed_types,
	reason = "The input layer closure is `'static` and shares the capture flag with the dedicated editor thread"
)]

use std::sync::{
	Arc,
	atomic::{AtomicBool, Ordering},
	mpsc::Sender,
};

use crate::application::graphics::GraphicsApplication;
use crate::configuration::constants::{forward, right, up};
use crate::editor::interaction::bindings::Key;
use crate::input::{
	ActionBindingDescription, ActionHandle, Axis3, Capture, InputCollector, InputSink, Repeat, ResolvedAction, TickPolicy,
	Types,
};

/// The `Actions` struct names the editor's actions, so the editor thread can tell the resolved ones apart.
#[derive(Clone)]
pub(crate) struct Actions {
	pub(crate) pointer: ActionHandle,
	pub(crate) scroll: ActionHandle,
	/// Keeps press, motion, and release in order for one pointer.
	pub(crate) drag: ActionHandle,
	/// Opens and closes the editor.
	pub(crate) toggle: ActionHandle,
	/// Typed text, for the focused text field.
	pub(crate) character: ActionHandle,
	/// Erases backward in the focused text field.
	pub(crate) backspace: ActionHandle,
	/// The action of each key the editor's bindings listen for. See [`crate::editor::interaction::bindings`].
	pub(crate) keys: Vec<(ActionHandle, Key)>,
	/// W, A, S, D, Space, and the left Shift held, as a push right, up, and forward along the editor camera's view, the
	/// model viewer's keys. It repeats every tick while a key is held.
	pub(crate) fly: ActionHandle,
	/// The pointer dragged with the right button, which turns the editor camera.
	pub(crate) look: ActionHandle,
	/// The pointer dragged with the middle button, which pans a preview.
	pub(crate) pan: ActionHandle,
	/// How far the pointer moved, which steers the camera while the window captures the cursor.
	pub(crate) motion: ActionHandle,
}

impl Actions {
	/// The key whose action `handle` is, if it's one of [`Self::keys`].
	pub(crate) fn key(&self, handle: ActionHandle) -> Option<Key> {
		self.keys.iter().find(|(action, _)| *action == handle).map(|&(_, key)| key)
	}

	/// The action of `key`, if the bindings listen for it.
	pub(crate) fn of(&self, key: Key) -> Option<ActionHandle> {
		self.keys.iter().find(|(_, listened)| *listened == key).map(|&(action, _)| action)
	}
}

/// Adds the editor's input layer to `app`, forwarding resolved actions non-blockingly via `on_action` and reading
/// `capturing` atomically to decide whether to capture the game's input.
pub(crate) fn install(
	app: &mut GraphicsApplication,
	capturing: Arc<AtomicBool>,
	actions_tx: Sender<ResolvedAction>,
	wake: impl Fn() + Send + 'static,
) -> Actions {
	// The editor's actions are its own, so nothing else listens for them.
	let channel = app.messages().channel();
	let (collector, _) = app.actions_mut();
	let mut sink = InputSink::new(collector.add_sink(), channel);
	let actions = declare(&mut sink, collector);
	let toggle = actions.toggle;

	app.add_input_layer(move |collector| {
		let open = capturing.load(Ordering::Acquire);
		let mut sent = false;
		sink.pull(collector, |action| {
			if open || action.action == toggle {
				let _ = actions_tx.send(*action);
				sent = true;
			}
			Capture::when(open)
		});
		// While open, the game sees nothing, not even keys the editor has no action for.
		if open {
			sink.capture_pending(collector);
		}
		if sent {
			wake();
		}
	});
	actions
}

/// The keys that fly the editor's camera, and the way each pushes it.
const FLY_KEYS: [(&str, fn() -> Axis3); 6] = [
	("Keyboard.W", || forward().into()),
	("Keyboard.S", || (-forward()).into()),
	("Keyboard.A", || (-right()).into()),
	("Keyboard.D", || right().into()),
	("Keyboard.Space", || up().into()),
	("Keyboard.LeftShift", || (-up()).into()),
];

/// Creates the editor's actions on `sink` for unit tests without a running application.
#[cfg(test)]
pub(crate) fn declare_for_test(sink: &mut InputSink, collector: &InputCollector) -> Actions {
	declare(sink, collector)
}

/// Creates the editor's actions on `sink`.
fn declare(sink: &mut InputSink, collector: &InputCollector) -> Actions {
	let fly = sink.create_action(
		collector,
		"EditorFly",
		Types::Vector3,
		&FLY_KEYS.map(|(key, push)| ActionBindingDescription::new(key).mapped(push().into())),
		TickPolicy::WhileActive,
	);
	// One action for each key the bindings listen for, named after the key.
	let keys = Key::LISTENED
		.iter()
		.map(|&key| {
			let name = format!("Editor{key:?}");
			// Up and Down step through lists, so they repeat while held; a repeat runs only the bindings that repeat.
			let policy = if matches!(key, Key::Up | Key::Down) {
				TickPolicy::OnChangeAndRepeat(Repeat::default())
			} else {
				TickPolicy::OnChange
			};
			(
				sink.create_action(collector, name, Types::Boolean, key.binding().as_slice(), policy),
				key,
			)
		})
		.collect();
	// Backspace deletes again on each key repeat while held.
	let backspace = sink.create_action(
		collector,
		"EditorBackspace",
		Types::Boolean,
		&[ActionBindingDescription::new("Keyboard.Backspace")],
		TickPolicy::OnChangeAndRepeat(Repeat::default()),
	);
	let mut action = |name: &'static str, bindings: &[ActionBindingDescription], kind: Types| {
		sink.create_action(collector, name, kind, bindings, TickPolicy::OnChange)
	};
	Actions {
		pointer: action(
			"EditorPointer",
			&[ActionBindingDescription::new("Pointer.Position")],
			Types::Vector2,
		),
		scroll: action(
			"EditorScroll",
			&[ActionBindingDescription::new("Pointer.Scroll")],
			Types::Float,
		),
		drag: action(
			"EditorDrag",
			&[ActionBindingDescription::new("Pointer.Position").dragged_by("Pointer.LeftButton")],
			Types::Vector2,
		),
		toggle: action(
			"EditorToggle",
			&[ActionBindingDescription::new("Keyboard.F5")],
			Types::Boolean,
		),
		character: action(
			"EditorCharacter",
			&[ActionBindingDescription::new("Keyboard.Character")],
			Types::Unicode,
		),
		backspace,
		keys,
		fly,
		look: action(
			"EditorLook",
			&[ActionBindingDescription::new("Pointer.Position").dragged_by("Pointer.RightButton")],
			Types::Vector2,
		),
		pan: action(
			"EditorPan",
			&[ActionBindingDescription::new("Pointer.Position").dragged_by("Pointer.MiddleButton")],
			Types::Vector2,
		),
		motion: action(
			"EditorMotion",
			&[ActionBindingDescription::new("Pointer.Movement")],
			Types::Vector2,
		),
	}
}

#[cfg(test)]
mod tests {
	use super::*;
	use crate::core::standalone;
	use crate::input::{
		SeatHandle, TriggerReference, Value, utils::register_keyboard_device_class, utils::register_pointer_device_class,
	};

	/// Plays keys through the editor's actions, one per tick, and returns the shortcut keys pressed, and whether the
	/// camera was ever pushed.
	fn play(keys: &[(&'static str, bool)]) -> (Vec<Key>, bool) {
		let mut collector = InputCollector::new();
		register_pointer_device_class(&mut collector);
		let class = register_keyboard_device_class(&mut collector);
		let keyboard = collector.create_device(&class);
		let mut sink = InputSink::new(collector.add_sink(), standalone::channel());
		let actions = declare(&mut sink, &collector);
		let (mut pressed, mut flew) = (Vec::new(), false);
		for &(key, down) in keys {
			collector.record(
				SeatHandle::stub(),
				keyboard,
				TriggerReference::Name(key),
				Value::Bool(down),
				None,
			);
			sink.pull(&mut collector, |action| {
				if action.value == Value::Bool(true) {
					pressed.extend(actions.key(action.action).filter(|key| !key.modifier()));
				}
				flew |= action.action == actions.fly && !action.value.is_default();
				Capture::Captured
			});
		}
		(pressed, flew)
	}

	#[test]
	fn fly_keys_emit_fly_vectors_while_editor_state_gates_them_on_right_click() {
		for (key, _) in FLY_KEYS {
			let (_, flew) = play(&[(key, true), (key, false)]);
			assert!(flew, "{key}");
		}
	}

	#[test]
	fn s_reports_its_key_both_alone_and_with_the_shortcut_modifier() {
		let (pressed_with_cmd, _) = play(&[
			("Keyboard.Shortcut", true),
			("Keyboard.S", true),
			("Keyboard.Shortcut", false),
		]);
		assert_eq!(pressed_with_cmd, vec![Key::S]);
		let (pressed_alone, _) = play(&[("Keyboard.S", true), ("Keyboard.S", false)]);
		assert_eq!(pressed_alone, vec![Key::S]);
	}
}
