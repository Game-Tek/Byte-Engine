//! Application-facing action declarations.
//!
//! Actions decouple gameplay concepts from physical controls. Create an
//! [`Action`] with bindings such as `Keyboard.W` or `Gamepad.LeftStick`, then
//! submit it through
//! `GraphicsApplication::world`.
//! The standard trigger names are defined by [`crate::input::utils`].

#[derive(Clone)]
/// The [`Action`] struct describes an application-level input value and the
/// physical trigger bindings that can produce it.
pub struct Action {
	/// The stable name a [`Bindings`](super::super::Bindings) document replaces this action's bindings under.
	pub(crate) name: Cow<'static, str>,
	pub(crate) bindings: SmallVec<[ActionBindingDescription; 8]>,
	pub(crate) r#type: Types,
	pub(crate) tick_policy: TickPolicy,
}

impl Action {
	/// Creates an action from its name, its default trigger bindings, and its output type.
	///
	/// `name` identifies the action in a [`Bindings`](super::super::Bindings) document, so keep it
	/// stable across releases: players' saved bindings refer to it. The bindings are the
	/// defaults a sink restores with [`InputSink::reset`](super::super::InputSink::reset).
	pub fn new(name: impl Into<Cow<'static, str>>, bindings: &[ActionBindingDescription], r#type: Types) -> Action {
		Action {
			name: name.into(),
			bindings: bindings.into(),
			r#type,
			tick_policy: TickPolicy::default(),
		}
	}

	/// Sets the tick policy for this action, controlling how frequently it emits events.
	pub fn tick_policy(mut self, tick_policy: TickPolicy) -> Self {
		self.tick_policy = tick_policy;
		self
	}
}

/// The [`ActionBindingDescription`] struct connects a named or handled trigger to
/// one contribution to an [`Action`].
#[derive(Copy, Clone, Debug)]
pub struct ActionBindingDescription {
	pub(crate) input_source: TriggerReference,
	pub(crate) trigger: Option<TriggerReference>,
	pub(crate) trigger_mode: TriggerMode,
	/// The controls that must be held when the binding's key goes down, filled from the front.
	pub(crate) modifiers: [Option<TriggerReference>; MAX_MODIFIERS],
	pub(crate) mapping: ValueMapping,
}

impl ActionBindingDescription {
	/// Binds a trigger, by its `Class.Trigger` name or its handle, to an action.
	///
	/// Pass a [`TriggerHandle`](super::super::TriggerHandle) to bind a trigger found at run time,
	/// such as the one a player pressed in a rebinding screen.
	pub fn new(input_source: impl Into<TriggerReference>) -> Self {
		ActionBindingDescription {
			input_source: input_source.into(),
			trigger: None,
			trigger_mode: TriggerMode::default(),
			modifiers: [None; MAX_MODIFIERS],
			mapping: false.into(),
		}
	}

	/// Makes this binding a combination, which needs `modifier` held when its key goes down, such as `Keyboard.S` with
	/// `Keyboard.Shortcut` to save.
	///
	/// The key is the source, or the button in [`Self::triggered_by`]. A combination that matches keeps the key from
	/// the sink's other bindings of it until the key is released, even when the modifier is released first. Call this
	/// again for each further modifier; the matching combination with the most of them wins.
	/// See [Key combinations](/docs/reference/input/combinations).
	/// Next, pass this binding to [`Action::new`].
	///
	/// # Panics
	///
	/// Panics when the binding already has four modifiers.
	pub fn with(mut self, modifier: impl Into<TriggerReference>) -> Self {
		let vacant = self.modifiers.iter_mut().find(|modifier| modifier.is_none()).expect(
			"An input binding can't take another modifier. The most likely cause is more than four calls to `with` on one binding. Use at most four modifiers.",
		);
		*vacant = Some(modifier.into());
		self
	}

	/// Samples this source on release by default, using the same seat and
	/// device. Missing source values produce no event. Use [`Self::trigger_on`]
	/// to choose presses instead. Triggered bindings bypass the action's tick
	/// policy: each matching record emits one snapshot.
	/// Next, pass this binding to [`Action::new`].
	pub fn triggered_by(mut self, trigger: impl Into<TriggerReference>) -> Self {
		self.trigger = Some(trigger.into());
		self
	}

	/// Follows this source from a button press through movement and release.
	///
	/// The button must be a retained boolean control on the source's device class.
	/// A source value must exist at press time. Drag events bypass tick policy and
	/// carry [`super::super::ActionPhase::Started`], [`super::super::ActionPhase::Updated`], or
	/// [`super::super::ActionPhase::Ended`] with the current source value.
	/// Next, pass this binding to [`Action::new`] and handle [`super::super::ActionEvent::phase`].
	pub fn dragged_by(self, button: impl Into<TriggerReference>) -> Self {
		self.triggered_by(button).trigger_on(TriggerMode::Drag)
	}

	/// Makes each press of this binding's button switch the action on or off, for a player who can't hold it down. The
	/// button is [`Self::triggered_by`]'s, or the source itself, which must then be a Boolean trigger.
	/// Next, pass this binding to [`Action::new`].
	pub fn toggled(self) -> Self {
		self.trigger_on(TriggerMode::Toggle)
	}

	/// Chooses how the button in [`Self::triggered_by`] drives this binding.
	/// The default is [`TriggerMode::Release`]. Next, pass this binding to [`Action::new`].
	pub fn trigger_on(mut self, mode: TriggerMode) -> Self {
		self.trigger_mode = mode;
		self
	}

	/// Sets how the source's value becomes the action's. Map `Keyboard.Character` to a character, such as `'/'`, to bind
	/// whichever key types it in the player's layout. See [Value mapping](/docs/reference/input/value-mapping).
	pub fn mapped(mut self, mapping: ValueMapping) -> Self {
		self.mapping = mapping;
		self
	}
}

/// Chooses whether a button requests a snapshot or a continuous drag.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum TriggerMode {
	/// Captures the value when the key or button is released.
	#[default]
	Release,
	/// Captures the value when the key or button is pressed.
	Press,
	/// Follows the source from press through movement and release.
	Drag,
	/// Switches the action on with one press and off with the next. Without a [`ActionBindingDescription::triggered_by`]
	/// button, the source is the button. See [Toggles](/docs/reference/input/value-mapping#toggles).
	Toggle,
}

input_handle! {
	#[derive(Copy, Clone, PartialEq, Eq, Hash, Debug)]
	/// The [`ActionHandle`] struct identifies an action created on an
	/// [`InputSink`](crate::input::InputSink).
	ActionHandle
}

use std::borrow::Cow;

use smallvec::SmallVec;

use super::super::{TickPolicy, TriggerReference, Types};
use super::MAX_MODIFIERS;
use crate::input::ValueMapping;
