//! Every key the editor answers, in one table: what each press runs, which keys change a drag while held, and what the
//! hint bar offers, as Blender's status bar does.
//!
//! The editor tracks the keys held in [`Held`], runs a pressed key through [`pressed`], asks [`holding`] whether a
//! drag's keys are down, and asks [`offered`] what would finish an action left partway, which the hint bar shows once
//! the user stops there. Adding a key is adding a row to [`BINDINGS`], and the hint bar offers it from then on.

use crate::editor::EditorState;
use crate::editor::interaction::gizmo::{Part, Tool};
use crate::editor::shell::{Shell, ShellAction};
use crate::editor::views::layers::{Layer, Layers};
use crate::editor::views::palette::{Kind, Scope};
use crate::input::ActionBindingDescription;
use crate::ui::layout::engine::Engine;

/// The `Key` enum names what a binding is pressed with: the keys the editor listens for, and the release and the
/// click that end a drag, which the hint bar names but the pointer's path answers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Key {
	/// The shortcut modifier, which starts shortcuts and snaps a drag: the platform's own, Command on macOS and
	/// Control elsewhere.
	Cmd,
	Shift,
	/// Option on macOS.
	Alt,
	K,
	A,
	C,
	D,
	E,
	F,
	G,
	L,
	P,
	Period,
	R,
	S,
	V,
	X,
	Y,
	Z,
	Num1,
	Num2,
	Num3,
	Delete,
	Tab,
	Up,
	Down,
	Enter,
	Escape,
	/// The typed slash, which no physical key stands for: it sits on different keys in different layouts.
	Slash,
	Release,
	Click,
}

impl Key {
	/// Every key the editor makes an action for, the ones with a [`Self::binding`].
	pub(crate) const LISTENED: [Key; 29] = [
		Key::Cmd,
		Key::Shift,
		Key::Alt,
		Key::K,
		Key::A,
		Key::C,
		Key::D,
		Key::E,
		Key::F,
		Key::G,
		Key::L,
		Key::P,
		Key::Period,
		Key::R,
		Key::S,
		Key::V,
		Key::X,
		Key::Y,
		Key::Z,
		Key::Num1,
		Key::Num2,
		Key::Num3,
		Key::Delete,
		Key::Tab,
		Key::Up,
		Key::Down,
		Key::Enter,
		Key::Escape,
		Key::Slash,
	];

	/// What the key's action binds, or `None` for the release and the click, which the drag answers. The keys only
	/// shortcuts use bind as combinations with [`Self::Cmd`].
	pub(crate) fn binding(self) -> Option<ActionBindingDescription> {
		let shortcut = |input: &'static str| ActionBindingDescription::new(input).with("Keyboard.Shortcut");
		Some(match self {
			Key::Cmd => ActionBindingDescription::new("Keyboard.Shortcut"),
			Key::Shift => ActionBindingDescription::new("Keyboard.Shift"),
			Key::Alt => ActionBindingDescription::new("Keyboard.Alt"),
			Key::A => shortcut("Keyboard.A"),
			Key::C => shortcut("Keyboard.C"),
			Key::D => shortcut("Keyboard.D"),
			Key::E => shortcut("Keyboard.E"),
			// These work alone too; fly keys require right-click held on the viewport.
			Key::K => ActionBindingDescription::new("Keyboard.K"),
			Key::P => ActionBindingDescription::new("Keyboard.P"),
			Key::F => ActionBindingDescription::new("Keyboard.F"),
			Key::G => ActionBindingDescription::new("Keyboard.G"),
			Key::L => ActionBindingDescription::new("Keyboard.L"),
			Key::R => ActionBindingDescription::new("Keyboard.R"),
			Key::S => ActionBindingDescription::new("Keyboard.S"),
			Key::X => ActionBindingDescription::new("Keyboard.X"),
			Key::Y => ActionBindingDescription::new("Keyboard.Y"),
			Key::Z => ActionBindingDescription::new("Keyboard.Z"),
			Key::Num1 => ActionBindingDescription::new("Keyboard.Num1"),
			Key::Num2 => ActionBindingDescription::new("Keyboard.Num2"),
			Key::Num3 => ActionBindingDescription::new("Keyboard.Num3"),
			Key::Delete => ActionBindingDescription::new("Keyboard.Delete"),
			Key::Tab => ActionBindingDescription::new("Keyboard.Tab"),
			Key::Period => shortcut("Keyboard.Period"),
			Key::V => shortcut("Keyboard.V"),
			Key::Up => ActionBindingDescription::new("Keyboard.Up"),
			Key::Down => ActionBindingDescription::new("Keyboard.Down"),
			Key::Enter => ActionBindingDescription::new("Keyboard.Enter"),
			Key::Escape => ActionBindingDescription::new("Keyboard.Escape"),
			Key::Slash => ActionBindingDescription::new("Keyboard.Character").mapped('/'.into()),
			Key::Release | Key::Click => return None,
		})
	}

	/// The key's name on its keycap in the hint bar.
	pub(crate) fn label(self) -> &'static str {
		match self {
			Key::Cmd => ghi::platform::window::input::SHORTCUT_NAME,
			Key::Shift => "Shift",
			Key::Alt => "Alt",
			Key::K => "K",
			Key::A => "A",
			Key::C => "C",
			Key::D => "D",
			Key::E => "E",
			Key::F => "F",
			Key::G => "G",
			Key::L => "L",
			Key::P => "P",
			Key::Period => ".",
			Key::R => "R",
			Key::S => "S",
			Key::V => "V",
			Key::X => "X",
			Key::Y => "Y",
			Key::Z => "Z",
			Key::Num1 => "1",
			Key::Num2 => "2",
			Key::Num3 => "3",
			Key::Delete => "Del",
			Key::Tab => "Tab",
			Key::Up => "Up",
			Key::Down => "Down",
			Key::Enter => "Enter",
			Key::Escape => "Esc",
			Key::Slash => "/",
			Key::Release => "Release",
			Key::Click => "Click",
		}
	}

	/// Whether the key changes what others do, rather than doing something itself.
	pub(crate) fn modifier(self) -> bool {
		matches!(self, Key::Cmd | Key::Shift | Key::Alt)
	}

	fn bit(self) -> u64 {
		1 << self as u32
	}
}

/// The `Held` struct is the set of keys held down, which the editor keeps as their actions report presses and
/// releases.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Held(u64);

impl Held {
	pub(crate) fn of(keys: &[Key]) -> Self {
		Self(keys.iter().fold(0, |bits, key| bits | key.bit()))
	}

	pub(crate) fn set(&mut self, key: Key, down: bool) {
		if down {
			self.0 |= key.bit();
		} else {
			self.0 &= !key.bit();
		}
	}

	pub(crate) fn contains(self, key: Key) -> bool {
		self.0 & key.bit() != 0
	}

	/// Only the held modifiers.
	pub(crate) fn modifiers(self) -> Self {
		Self(self.0 & Held::of(&[Key::Cmd, Key::Shift, Key::Alt]).0)
	}

	fn includes(self, other: Self) -> bool {
		self.0 & other.0 == other.0
	}
}

/// The `Situation` struct is what the editor is doing, which decides the bindings that apply.
#[derive(Clone, Copy)]
pub(crate) struct Situation<'a> {
	/// The layers of the window the keys reach.
	pub(crate) layers: &'a Layers,
	/// Whether that window is the main one, which shows the game.
	pub(crate) scene: bool,
	/// Whether a gizmo drag is under way.
	pub(crate) dragging: bool,
	/// Whether that drag is a grab G, R, or S started, which follows the pointer with no button held.
	pub(crate) grabbing: bool,
	/// Whether the user is holding right-click on the viewport to steer the camera.
	pub(crate) looking: bool,
	/// The gizmo's tool.
	pub(crate) tool: Tool,
	/// Whether an entity of the scene is selected.
	pub(crate) selected: bool,
}

impl Situation<'_> {
	fn top(&self) -> Option<&Layer> {
		self.layers.top()
	}

	/// Whether the main window's scene takes the keys.
	fn on_scene(&self) -> bool {
		self.scene && !self.looking && matches!(self.top(), Some(Layer::Scene))
	}
}

/// What a binding runs on the editor when pressed.
type Run = fn(&mut EditorState, &mut Engine<Shell>);

/// The `Binding` struct is one row of [`BINDINGS`]: keys held together, what they do, when, and what a press runs.
pub(crate) struct Binding {
	/// The keys, modifiers first, as the hint bar shows them.
	pub(crate) keys: &'static [Key],
	/// What the keys do, as the hint bar names it.
	pub(crate) label: &'static str,
	/// Whether the binding applies.
	when: fn(&Situation) -> bool,
	/// What a press of its last key runs, with exactly its modifiers held; `None` for keys a drag reads while held, and
	/// for gestures other paths answer.
	run: Option<Run>,
	/// Whether holding the key runs it again on each key repeat, as stepping through a list does.
	repeats: bool,
	/// The palette command that does the same, whose row shows the keys.
	command: Option<Kind>,
}

impl Binding {
	/// The binding with the palette `command` that does the same.
	const fn listed_as(self, command: Kind) -> Self {
		Self {
			command: Some(command),
			..self
		}
	}

	/// Whether a press runs the binding, rather than a drag reading its keys while they are held.
	fn runs_on_press(&self) -> bool {
		self.run.is_some()
	}

	/// The labels of its keys, modifiers first, as the hint bar shows them.
	pub(crate) fn key_labels(&self) -> impl Iterator<Item = &'static str> {
		self.keys.iter().map(|key| key.label())
	}

	/// The binding's modifiers.
	fn modifiers(&self) -> Held {
		Held::of(self.keys).modifiers()
	}

	/// Whether `modifiers`, held, are a start of the binding's keys that its other keys finish.
	fn started_by(&self, modifiers: Held) -> bool {
		modifiers != Held::default() && (1..self.keys.len()).any(|count| Held::of(&self.keys[..count]) == modifiers)
	}
}

const fn shows(keys: &'static [Key], label: &'static str, when: fn(&Situation) -> bool) -> Binding {
	Binding {
		keys,
		label,
		when,
		run: None,
		repeats: false,
		command: None,
	}
}

const fn runs(keys: &'static [Key], label: &'static str, when: fn(&Situation) -> bool, run: Run) -> Binding {
	Binding {
		keys,
		label,
		when,
		run: Some(run),
		repeats: false,
		command: None,
	}
}

/// A binding that runs again on each key repeat while its key is held, for keys that step through a list.
const fn repeating(keys: &'static [Key], label: &'static str, when: fn(&Situation) -> bool, run: Run) -> Binding {
	Binding {
		repeats: true,
		..runs(keys, label, when, run)
	}
}

/// A key that locks a grab to an axis or a plane.
const fn locks(keys: &'static [Key], run: Run) -> Binding {
	runs(keys, "Lock", grabbing, run)
}

/// Snaps a gizmo drag to whole steps while held, as in Unity, which snaps with the platform's shortcut modifier.
pub(crate) const SNAP: Binding = shows(&[Key::Cmd], "Snap", dragging);
/// Snaps a gizmo drag to steps a tenth that size while held. A grab does too, but its own keys fill the hint bar.
pub(crate) const SNAP_FINELY: Binding = shows(&[Key::Cmd, Key::Shift], "Snap finely", |s| dragging(s) && !s.grabbing);
/// Moves the camera along with the entity a Move drag carries while held.
pub(crate) const CARRY: Binding = shows(&[Key::Alt], "Bring the camera", |s| dragging(s) && s.tool == Tool::Move);
/// Opens the palette on everything. P does too, for those used to either from other editors.
pub(crate) const SEARCH: Binding = runs(
	&[Key::K],
	"Search everything",
	// An open palette takes the letter as text.
	|s| palette_opens(s) && !chooses(s),
	|editor, engine| editor.toggle_palette(engine, Scope::All),
);

/// Every binding, in the order a press tries them and the hint bar lists them.
pub(crate) const BINDINGS: &[&Binding] = &[
	// A gizmo drag, and the keys that change it while held.
	&SNAP,
	&SNAP_FINELY,
	&CARRY,
	&shows(&[Key::Release], "Finish", |s| dragging(s) && !s.grabbing),
	// A move, turn, or scale without the gizmo, with Blender's keys. Each key also takes over from the others. The rows
	// that only show stand for the ones that run, so the hint bar lists the axes' keys together.
	&runs(
		&[Key::G],
		"Move",
		|s| grabs(s, Tool::Move),
		|editor, engine| editor.start_grab(engine, Tool::Move),
	),
	&runs(
		&[Key::R],
		"Rotate",
		|s| grabs(s, Tool::Rotate),
		|editor, engine| editor.start_grab(engine, Tool::Rotate),
	),
	&runs(
		&[Key::S],
		"Scale",
		|s| grabs(s, Tool::Scale),
		|editor, engine| editor.start_grab(engine, Tool::Scale),
	),
	&shows(&[Key::X, Key::Y, Key::Z], "Axis", grabbing),
	&shows(&[Key::Shift, Key::X, Key::Y, Key::Z], "Plane", |s| grabbing(s) && s.tool != Tool::Rotate),
	// Gizmo tool shortcuts (1 Move, 2 Rotate, 3 Scale) and entity deletion while not dragging or typing.
	&runs(
		&[Key::Num1],
		"Move tool",
		|s| s.on_scene() && !s.dragging,
		|_, engine| engine.ctx_mut().tool = Tool::Move,
	),
	&runs(
		&[Key::Num2],
		"Rotate tool",
		|s| s.on_scene() && !s.dragging,
		|_, engine| engine.ctx_mut().tool = Tool::Rotate,
	),
	&runs(
		&[Key::Num3],
		"Scale tool",
		|s| s.on_scene() && !s.dragging,
		|_, engine| engine.ctx_mut().tool = Tool::Scale,
	),
	&runs(
		&[Key::Delete],
		"Delete",
		|s| s.on_scene() && !s.dragging && s.selected,
		|_, engine| engine.ctx_mut().delete_selection(),
	),
	&runs(
		&[Key::L],
		"Lock / Unlock",
		|s| s.on_scene() && !s.dragging && s.selected,
		|_, engine| engine.ctx_mut().toggle_lock_selection(),
	),
	&shows(&[Key::Shift, Key::Tab], "Snap on/off", grabbing),
	&shows(&[Key::Click], "Finish", grabbing),
	&shows(&[Key::Escape], "Cancel", grabbing),
	&locks(&[Key::X], |editor, engine| editor.lock_grab(engine, Part::AxisX)),
	&locks(&[Key::Y], |editor, engine| editor.lock_grab(engine, Part::AxisY)),
	&locks(&[Key::Z], |editor, engine| editor.lock_grab(engine, Part::AxisZ)),
	&locks(&[Key::Shift, Key::X], |editor, engine| editor.lock_grab(engine, Part::PlaneX)),
	&locks(&[Key::Shift, Key::Y], |editor, engine| editor.lock_grab(engine, Part::PlaneY)),
	&locks(&[Key::Shift, Key::Z], |editor, engine| editor.lock_grab(engine, Part::PlaneZ)),
	&runs(&[Key::Shift, Key::Tab], "Snap on/off", dragging, |editor, engine| {
		editor.toggle_snap(engine)
	}),
	&runs(&[Key::Enter], "Finish", grabbing, |editor, engine| editor.finish_drag(engine)),
	&runs(&[Key::Escape], "Cancel", grabbing, |editor, engine| editor.cancel_grab(engine)),
	&runs(
		&[Key::Escape],
		"Close the editor",
		|s| s.on_scene() && !s.dragging,
		|editor, engine| editor.pop(engine),
	),
	// The main screen, which gives way to the scene under it.
	&runs(&[Key::Enter], "Edit scene", at_home, |editor, engine| editor.pop(engine)),
	&runs(&[Key::Escape], "Edit scene", at_home, |editor, engine| editor.pop(engine)),
	// The palette's keys, and the shortcuts Cmd starts; the palette refuses to open over a field taking text or a carried
	// load.
	&SEARCH,
	&Binding {
		keys: &[Key::P],
		..SEARCH
	},
	&runs(
		&[Key::Cmd, Key::A],
		"Add a node",
		|s| palette_opens(s) && s.layers.graph().is_some(),
		|editor, engine| editor.toggle_palette(engine, Scope::Place),
	),
	&runs(&[Key::Cmd, Key::A], "Place", palette_opens, |editor, engine| {
		editor.toggle_palette(engine, Scope::Place)
	}),
	&runs(&[Key::Cmd, Key::E], "Explore", palette_opens, |editor, engine| {
		editor.toggle_palette(engine, Scope::Explore)
	}),
	&runs(&[Key::Cmd, Key::F], "Find", palette_opens, |editor, engine| {
		editor.toggle_palette(engine, Scope::Entities)
	})
	.listed_as(Kind::FindEntity),
	// A gym's waypoints are found over the gym, so Go to opens over one too.
	&runs(
		&[Key::Cmd, Key::G],
		"Go to",
		|s| palette_opens(s) || matches!(s.top(), Some(Layer::Gym(_))),
		|editor, engine| editor.toggle_palette(engine, Scope::Waypoints),
	),
	&runs(&[Key::Cmd, Key::Period], "Settings", palette_opens, |editor, engine| {
		editor.toggle_palette(engine, Scope::Configure)
	}),
	&runs(
		&[Key::Cmd, Key::D],
		"Duplicate",
		|s| s.on_scene() && !s.dragging && s.selected,
		|editor, engine| editor.duplicate(engine),
	),
	&runs(
		&[Key::Cmd, Key::C],
		"Copy",
		|s| s.on_scene() && !s.dragging && s.selected,
		|editor, engine| editor.copy(engine),
	),
	&runs(
		&[Key::Cmd, Key::V],
		"Paste",
		|s| s.on_scene() && !s.dragging,
		|editor, engine| editor.paste(engine),
	),
	&runs(&[Key::Cmd, Key::Z], "Undo", undoes, |editor, engine| {
		editor.step_history(engine, false)
	}),
	&runs(&[Key::Cmd, Key::Shift, Key::Z], "Redo", undoes, |editor, engine| {
		editor.step_history(engine, true)
	}),
	&runs(
		&[Key::Cmd, Key::S],
		"Save",
		|s| s.layers.graph().is_some(),
		|_, engine| save(engine, ShellAction::SaveGraph),
	),
	&runs(&[Key::Cmd, Key::S], "Save", saves, |_, engine| {
		save(engine, ShellAction::SaveLevels)
	}),
	&runs(&[Key::Cmd, Key::P], "Play / Pause", undoes, |editor, engine| {
		editor.toggle_pause(engine)
	})
	.listed_as(Kind::TogglePause),
	&runs(&[Key::Cmd, Key::Shift, Key::P], "Step frame", undoes, |editor, engine| {
		editor.step_frame(engine)
	})
	.listed_as(Kind::StepFrame),
	// The scene list, whose selection steps through its rows as the palette's highlight does.
	&repeating(
		&[Key::Up],
		"Select previous",
		|s| s.on_scene() && !s.dragging,
		|editor, engine| editor.step_selection(engine, -1),
	),
	&repeating(
		&[Key::Down],
		"Select next",
		|s| s.on_scene() && !s.dragging,
		|editor, engine| editor.step_selection(engine, 1),
	),
	// Frames the selected entity with the camera, as F does in Unity, Unreal, and Maya.
	&runs(
		&[Key::F],
		"Focus selection",
		|s| s.on_scene() && !s.dragging && s.selected,
		|editor, engine| editor.focus(engine),
	)
	.listed_as(Kind::Focus),
	// In a mesh's window, F frames the mesh again between the drawers, which show again, and doesn't turn it.
	&runs(
		&[Key::F],
		"Reframe mesh",
		|s| !s.scene && matches!(s.top(), Some(Layer::Mesh(_))),
		|_, engine| engine.ctx_mut().queue(crate::editor::shell::ShellAction::ReframePreview),
	),
	&runs(
		&[Key::Slash],
		"Search the scene",
		|s| s.on_scene() && !s.dragging,
		|_, engine| engine.ctx_mut().search_asked = true,
	),
	&runs(
		&[Key::Slash],
		"Search the mesh",
		|s| !s.scene && matches!(s.top(), Some(Layer::Mesh(_))),
		|_, engine| {
			// While the drawers are away, the typing would go to a field nobody sees.
			let shell = engine.ctx_mut();
			shell.search_asked = shell.drawer_open;
		},
	),
	// The palette, and the setting it found.
	&repeating(&[Key::Up], "Previous", chooses, |editor, engine| {
		editor.move_highlight(engine, -1)
	}),
	&repeating(&[Key::Down], "Next", chooses, |editor, engine| {
		editor.move_highlight(engine, 1)
	}),
	&runs(
		&[Key::Enter],
		"Pick",
		|s| matches!(s.top(), Some(Layer::Palette(_))),
		|editor, engine| editor.pick_highlighted(engine),
	)
	.listed_as(Kind::Inspect),
	&runs(&[Key::Cmd, Key::Enter], "Place in the scene", can_place, |editor, engine| {
		editor.place_highlighted(engine)
	})
	.listed_as(Kind::Place),
	&runs(
		&[Key::Enter],
		"Set",
		|s| matches!(s.top(), Some(Layer::Setting(_))),
		|editor, engine| editor.set_setting(engine),
	),
	&runs(
		&[Key::Escape],
		"Close",
		|s| matches!(s.top(), Some(Layer::Palette(_))) && !answers(s),
		|editor, engine| editor.pop(engine),
	),
	&runs(&[Key::Escape], "Back", answers, |editor, engine| editor.back(engine)),
	// A carried load, until a click places it; a field taking text answers Enter and Escape itself.
	&runs(
		&[Key::Escape],
		"Cancel",
		|s| matches!(s.top(), Some(Layer::Carry(_))),
		|editor, engine| editor.pop(engine),
	),
	// A gym being browsed for an asset.
	&runs(
		&[Key::Enter],
		"Place",
		|s| matches!(s.top(), Some(Layer::Gym(_))),
		|editor, engine| editor.place_from_gym(engine),
	),
	&runs(
		&[Key::Escape],
		"Back",
		|s| matches!(s.top(), Some(Layer::Gym(_))),
		|editor, engine| editor.leave_gym(engine),
	),
	// A resource window's own view.
	&runs(&[Key::Escape], "Close the window", resource_view, |editor, engine| {
		editor.leave_window(engine)
	}),
	// The question what becomes of its changes.
	&runs(&[Key::Enter], "Save and close", asks_to_close, |_, engine| {
		engine.ctx_mut().queue(ShellAction::SaveAndClose)
	}),
	&runs(&[Key::Escape], "Keep editing", asks_to_close, |_, engine| {
		engine.ctx_mut().queue(ShellAction::KeepOpen)
	}),
];

/// The binding that does what the palette's `command` does, if any. Ask for it each time its keys are drawn instead of
/// keeping it, so what's on screen follows a change of the keys.
pub(crate) fn of_command(command: Kind) -> Option<&'static Binding> {
	BINDINGS.iter().copied().find(|binding| binding.command == Some(command))
}

/// Whether a gizmo drag is under way in the scene, the only time its held keys mean anything.
fn dragging(s: &Situation) -> bool {
	s.on_scene() && s.dragging
}

/// Whether a grab G or R started is under way in the scene.
fn grabbing(s: &Situation) -> bool {
	dragging(s) && s.grabbing
}

/// Whether a grab with `tool` can start: on a selected entity, unless a gizmo handle or a grab of that tool has it.
fn grabs(s: &Situation, tool: Tool) -> bool {
	s.on_scene() && s.selected && (!s.dragging || (s.grabbing && s.tool != tool))
}

/// Whether a Cmd shortcut can open the palette: over anything but a field taking text, a carried load, or a gym, and
/// not during a drag, whose held Cmd snaps.
fn palette_opens(s: &Situation) -> bool {
	!s.dragging
		&& !matches!(
			s.top(),
			None | Some(Layer::Carry(_) | Layer::Typing | Layer::Gym(_) | Layer::Unsaved)
		)
}

/// Whether the palette, or the setting it found, shows rows to choose between.
fn chooses(s: &Situation) -> bool {
	matches!(s.top(), Some(Layer::Palette(_) | Layer::Setting(_)))
}

/// Whether the palette, in the main window, highlights something that can be placed in the scene.
fn can_place(s: &Situation) -> bool {
	let Some(Layer::Palette(palette)) = s.top() else {
		return false;
	};
	s.scene && palette.highlighted().is_some_and(|entry| palette.placed(entry).is_some())
}

/// Whether the palette asks something about an entry it found, so going back returns to the search.
fn answers(s: &Situation) -> bool {
	match s.top() {
		Some(Layer::Setting(_)) => true,
		Some(Layer::Palette(palette)) => match &palette.scope {
			Scope::Mesh { .. } => true,
			Scope::Import(import) => import.goes_back(),
			_ => false,
		},
		_ => false,
	}
}

/// Whether saving the levels applies: in the main window, while no drag is under way, whose held Cmd snaps and whose
/// release records it in the history.
fn saves(s: &Situation) -> bool {
	s.scene && s.layers.editing() && !s.dragging
}

/// Whether undo and redo apply: as saving does, but not while a field takes text.
fn undoes(s: &Situation) -> bool {
	saves(s) && !matches!(s.top(), Some(Layer::Typing))
}

/// Asks for `action`, which saves. A field taking text gets Enter first, so what was typed is saved too.
fn save(engine: &mut Engine<Shell>, action: ShellAction) {
	if matches!(engine.ctx().layers.top(), Some(Layer::Typing)) {
		engine.update_key_state(crate::ui::Key::Enter, true);
		engine.update_key_state(crate::ui::Key::Enter, false);
	}
	engine.ctx_mut().queue(action);
}

/// Whether the main screen takes the keys.
fn at_home(s: &Situation) -> bool {
	matches!(s.top(), Some(Layer::Home))
}

/// Whether a resource window asks what becomes of its changes.
fn asks_to_close(s: &Situation) -> bool {
	matches!(s.top(), Some(Layer::Unsaved))
}

/// Whether a resource window shows its own view, at the bottom of its layers.
fn resource_view(s: &Situation) -> bool {
	matches!(
		s.top(),
		Some(Layer::Graph(_) | Layer::Texture(_) | Layer::Variant(_) | Layer::Mesh(_) | Layer::Loading(_))
	)
}

/// Returns what pressing `key` with `held` runs in `situation`: the first applying binding that ends in `key` and
/// whose modifiers are exactly the ones held, so Cmd+Shift+Z never also undoes. The ones a drag under way reads don't
/// count. A key `repeat` runs it only when the binding repeats.
pub(crate) fn pressed(situation: &Situation, held: Held, key: Key, repeat: bool) -> Option<Run> {
	// The modifiers held with a typed character are part of typing it, such as Shift and 7 for a slash.
	let mut held = if key == Key::Slash { Held::default() } else { held.modifiers() };
	// A drag reads these while they're held, so its keys work through them, such as X while Cmd snaps.
	if dragging(situation) {
		held.set(Key::Cmd, false);
		held.set(Key::Alt, false);
	}
	BINDINGS.iter().find_map(|binding| {
		let fits = binding.keys.last() == Some(&key) && binding.modifiers() == held && (binding.when)(situation);
		binding.run.filter(|_| fits && (!repeat || binding.repeats))
	})
}

/// Whether the keys of `binding`, one a drag reads while held, are all down, and it applies in `situation`.
pub(crate) fn holding(binding: &Binding, situation: &Situation, held: Held) -> bool {
	held.includes(Held::of(binding.keys)) && (binding.when)(situation)
}

/// Fills `offered` with what would finish the action left partway in `situation` with `held`, which the hint bar shows
/// once the user stops there; empty when nothing is partway. A gizmo drag offers its held keys and its release, only
/// those that include the modifiers held once any are; held modifiers alone offer the shortcuts they start, so holding
/// Cmd lists what Cmd starts.
pub(crate) fn offered(situation: &Situation, held: Held, offered: &mut Vec<&'static Binding>) {
	let applying = BINDINGS.iter().copied().filter(|binding| (binding.when)(situation));
	let modifiers = held.modifiers();
	offered.clear();
	if dragging(situation) {
		offered.extend(applying.filter(|binding| !binding.runs_on_press() && binding.modifiers().includes(modifiers)));
	} else {
		offered.extend(applying.filter(|binding| binding.runs_on_press() && binding.started_by(modifiers)));
	}
}

#[cfg(test)]
mod tests {
	use super::*;

	fn layers(layer: Layer) -> Layers {
		let mut layers = Layers::default();
		layers.push(Layer::Scene);
		if !matches!(layer, Layer::Scene) {
			layers.push(layer);
		}
		layers
	}

	fn situation(layers: &Layers) -> Situation<'_> {
		Situation {
			layers,
			scene: true,
			dragging: false,
			grabbing: false,
			looking: false,
			tool: Tool::Move,
			selected: false,
		}
	}

	fn labels(situation: &Situation, held: &[Key]) -> Vec<&'static str> {
		let mut found = Vec::new();
		offered(situation, Held::of(held), &mut found);
		found.iter().map(|binding| binding.label).collect()
	}

	#[test]
	fn a_press_runs_the_binding_with_exactly_its_modifiers() {
		let layers = layers(Layer::Scene);
		let s = situation(&layers);
		let undo = pressed(&s, Held::of(&[Key::Cmd]), Key::Z, false);
		let redo = pressed(&s, Held::of(&[Key::Cmd, Key::Shift]), Key::Z, false);
		assert!(undo.is_some() && redo.is_some());
		assert_ne!(undo.map(|run| run as usize), redo.map(|run| run as usize));
		assert!(pressed(&s, Held::default(), Key::Z, false).is_none());
	}

	#[test]
	fn a_held_key_repeats_only_the_bindings_that_step_through_a_list() {
		let scene = layers(Layer::Scene);
		let s = situation(&scene);
		assert!(pressed(&s, Held::default(), Key::Down, true).is_some(), "Select next repeats");
		assert!(pressed(&s, Held::of(&[Key::Cmd]), Key::Z, true).is_none(), "Undo doesn't");
		let palette = layers(Layer::Palette(Default::default()));
		let s = situation(&palette);
		assert!(pressed(&s, Held::default(), Key::Up, true).is_some(), "Previous repeats");
		assert!(pressed(&s, Held::default(), Key::Enter, true).is_none(), "Pick doesn't");
		assert!(pressed(&s, Held::default(), Key::Enter, false).is_some());
	}

	#[test]
	fn a_typed_slash_searches_the_scene_only_while_nothing_takes_text() {
		let scene = layers(Layer::Scene);
		for held in [Held::default(), Held::of(&[Key::Shift])] {
			assert!(
				pressed(&situation(&scene), held, Key::Slash, false).is_some(),
				"some layouts type it with Shift"
			);
		}
		for layer in [Layer::Typing, Layer::Palette(Default::default())] {
			let over = layers(layer);
			assert!(
				pressed(&situation(&over), Held::default(), Key::Slash, false).is_none(),
				"a field taking text types the slash"
			);
		}
	}

	#[test]
	fn f_focuses_the_selection_and_finds_with_the_shortcut_key() {
		let scene = layers(Layer::Scene);
		let runs =
			|situation: &Situation, held: &[Key]| pressed(situation, Held::of(held), Key::F, false).map(|run| run as usize);
		let nothing = situation(&scene);
		let selected = Situation {
			selected: true,
			..nothing
		};
		assert_eq!(runs(&nothing, &[]), None, "there's nothing to focus");
		assert!(runs(&selected, &[]).is_some());
		assert_ne!(runs(&selected, &[]), runs(&selected, &[Key::Cmd]));
		let typing = layers(Layer::Typing);
		let typing = Situation {
			layers: &typing,
			..selected
		};
		assert_eq!(runs(&typing, &[]), None, "a field taking text types the letter");
	}

	#[test]
	fn p_or_k_opens_the_palette_only_while_nothing_takes_text() {
		for key in [Key::P, Key::K] {
			let runs = |layer| {
				let layers = layers(layer);
				pressed(&situation(&layers), Held::default(), key, false).is_some()
			};
			assert!(runs(Layer::Scene) && runs(Layer::Home), "{key:?}");
			assert!(!runs(Layer::Typing) && !runs(Layer::Palette(Default::default())), "{key:?}");
		}
	}

	#[test]
	fn a_palette_command_shows_the_keys_that_run_it() {
		let keys = |command| of_command(command).map(|binding| binding.key_labels().collect::<Vec<_>>().join(" "));
		let cmd = Key::Cmd.label();
		assert_eq!(keys(Kind::Focus).as_deref(), Some("F"));
		assert_eq!(keys(Kind::FindEntity), Some(format!("{cmd} F")));
		assert_eq!(keys(Kind::TogglePause), Some(format!("{cmd} P")));
		assert_eq!(keys(Kind::StepFrame), Some(format!("{cmd} Shift P")));
		assert_eq!(keys(Kind::NewLevel), None, "it has no shortcut");
	}

	#[test]
	fn a_drag_reads_its_held_keys() {
		let layers = layers(Layer::Scene);
		let dragging = Situation {
			dragging: true,
			..situation(&layers)
		};
		assert!(holding(&SNAP, &dragging, Held::of(&[Key::Cmd])));
		assert!(!holding(&SNAP_FINELY, &dragging, Held::of(&[Key::Cmd])));
		assert!(holding(&SNAP_FINELY, &dragging, Held::of(&[Key::Cmd, Key::Shift])));
		let turning = Situation {
			tool: Tool::Rotate,
			..dragging
		};
		assert!(!holding(&CARRY, &turning, Held::of(&[Key::Alt])));
	}

	#[test]
	fn only_an_action_left_partway_offers_keys() {
		let layers = layers(Layer::Scene);
		let s = situation(&layers);
		assert!(labels(&s, &[]).is_empty(), "nothing is partway at rest");
		// Shift alone starts nothing; it only finishes Cmd+Shift+Z.
		assert!(labels(&s, &[Key::Shift]).is_empty());
		assert!(!labels(&s, &[Key::Cmd]).contains(&"Snap"), "Cmd snaps only during a drag");

		let shortcuts = labels(&s, &[Key::Cmd]);
		assert!(shortcuts.contains(&"Place") && shortcuts.contains(&"Redo"), "{shortcuts:?}");
		assert_eq!(labels(&s, &[Key::Cmd, Key::Shift]), ["Redo", "Step frame"]);

		let dragging = Situation { dragging: true, ..s };
		assert_eq!(labels(&dragging, &[]), ["Snap", "Snap finely", "Bring the camera", "Finish"]);
		assert_eq!(labels(&dragging, &[Key::Cmd, Key::Shift]), ["Snap finely"]);

		let grabbing = Situation {
			grabbing: true,
			..dragging
		};
		let keys = labels(&grabbing, &[]);
		assert!(keys.contains(&"Axis") && keys.contains(&"Cancel"), "{keys:?}");
		assert_eq!(keys.iter().filter(|label| **label == "Finish").count(), 1, "{keys:?}");
	}

	#[test]
	fn a_field_taking_text_keeps_every_shortcut_but_save() {
		let layers = layers(Layer::Typing);
		let s = situation(&layers);
		assert!(pressed(&s, Held::of(&[Key::Cmd]), Key::F, false).is_none());
		assert_eq!(labels(&s, &[Key::Cmd]), ["Save"]);
	}

	#[test]
	fn the_main_screen_gives_way_to_the_scene_and_keeps_the_scenes_keys_from_it() {
		let layers = layers(Layer::Home);
		let situation = situation(&layers);
		let runs = |keys: &[Key], key| pressed(&situation, Held::of(keys), key, false).is_some();
		assert!(runs(&[], Key::Enter) && runs(&[], Key::Escape));
		assert!(runs(&[Key::Cmd], Key::E), "the palettes open over it");
		assert!(
			!runs(&[Key::Cmd], Key::Z) && !runs(&[], Key::Down),
			"nothing changes a scene it hides"
		);
	}
}
