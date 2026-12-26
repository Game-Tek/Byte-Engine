//! Step two: one [`InputSink`] per consumer defines its actions and pulls them from the collector.
//!
//! Give every distinct consumer its own sink: a UI, gameplay, a debug overlay.
//! Each owns its actions, resolves them from the shared
//! [`InputCollector`](super::super::InputCollector), and answers with a [`Capture`]
//! per action. Captured input stops at that sink.
//!
//! Pull sinks in priority order, once per tick each.

use std::alloc::{Allocator, Global};
use std::borrow::Cow;
use std::time::Duration;

use log::warn;

use super::super::mapping::gesture::{self, Mode};
use super::super::mapping::{Claim, Claims, Combination, TriggerMapping};
use super::super::{
	Action, ActionBindingDescription, ActionEvent, ActionHandle, ActionPhase, Binding, Bindings, ClassDefaults, DeviceHandle,
	SeatHandle, TickPolicy, Types, Value,
};
use super::super::{
	devices::collector::InputCollector,
	queue::{Record, SinkHandle},
};
use crate::core::messaging::channel::{Channel as _, DefaultChannel};
use crate::core::messaging::listener::{DefaultListener, Listener};
use crate::core::{factory::CreateMessage, handle::Handle};

/// The `ResolvedAction` struct lets a sink's consumer decide whether to capture an action.
///
/// The consumer receives it during [`InputSink::pull`] and answers with a [`Capture`].
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct ResolvedAction {
	/// The action's index in its own sink.
	pub action: ActionHandle,
	/// The declared action's entity handle, absent for locally created actions.
	pub handle: Option<Handle>,
	/// The value the action resolved to.
	pub value: Value,
	/// The interaction stage, including drag start and release.
	pub phase: ActionPhase,
	/// The window the input was used in, such as the window a pointer pressed in, or the focused window for a key.
	/// `None` for input from no window, such as a gamepad, and for a held value's repetition.
	pub window: Option<Handle>,
	/// Identifies the press the input is part of, which a key's release and the text it types share, so a consumer that
	/// used the press for a shortcut can drop its text. `None` for a cancelled action and a held value's repetition.
	pub press: Option<u64>,
}

/// The `Capture` enum reports whether a sink's consumer took an action's input.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Capture {
	/// The consumer handled the action, so its input does not reach later sinks.
	Captured,
	/// The consumer let the action pass, so later sinks still see its input.
	Passed,
}

impl Capture {
	/// Maps a consumer's decision to a capture. Use it where hit-testing yields a boolean.
	pub fn when(captured: bool) -> Self {
		if captured { Self::Captured } else { Self::Passed }
	}
}

/// The `InputSink` struct turns one consumer's share of the input into its actions.
///
/// Create it with the [`SinkHandle`] of its consumer, declare actions with
/// [`Self::create_action`] or [`Self::with_declarations`], then call
/// [`Self::pull`] once per tick before lower-priority sinks pull. Use
/// [`Self::cancel_action`], [`Self::cancel_seat`], or [`Self::cancel_device`]
/// when the consumer loses focus while holding a control. To let players
/// change controls, replace bindings with [`Self::apply`] or [`Self::rebind`],
/// and save [`Self::bindings`].
/// See [Respond to input](/docs/use/input) for the layered input workflow.
pub struct InputSink<A: Allocator + Clone = Global> {
	handle: SinkHandle,
	actions: Vec<SinkAction<A>, A>,
	declarations: Option<DefaultListener<CreateMessage<Action>>>,
	channel: DefaultChannel<ActionEvent>,
	/// Counts pulls, so a value driven by a record is not repeated again in the same tick.
	tick: u32,
	/// An action has drag bindings, so pulls run the drag state machine.
	drags: bool,
	/// Every (control, action) pair a record can drive, sorted, so a record only visits its actions.
	interest: Vec<(u32, u32), A>,
	/// Every distinct combination the actions bind, sorted by key and then by most modifiers, so a press takes the first
	/// that matches. Equal counts keep declaration order.
	combinations: Vec<Combination, A>,
	/// The held keys a combination claimed.
	claims: Vec<Claim, A>,
	/// The resets of each seat this sink has answered, by seat index.
	resets: Vec<u32, A>,
	/// What rebinding reads, kept apart from `actions` so the record loop doesn't stride over it.
	rebinding: Rebinding<A>,
}

/// The `Rebinding` struct keeps what a sink needs to replace and restore bindings by action name.
struct Rebinding<A: Allocator> {
	/// Each action's declaration, by action index.
	declared: Vec<Declared<A>, A>,
	/// The replaced bindings, by action name, kept for actions declared later and for saving.
	overrides: Vec<Override>,
}

/// The `Override` struct keeps one action's replacement bindings until it is reset.
struct Override {
	action: Box<str>,
	bindings: Box<[ActionBindingDescription]>,
}

impl InputSink {
	/// Creates a sink that publishes its actions through `channel`.
	///
	/// Next, add actions with [`Self::create_action`], or adopt declared ones with
	/// [`Self::with_declarations`].
	pub fn new(handle: SinkHandle, channel: DefaultChannel<ActionEvent>) -> Self {
		Self::new_in(handle, channel, Global)
	}
}

impl<A: Allocator + Clone> InputSink<A> {
	/// Creates a sink whose actions, bindings, and values use `allocator`.
	///
	/// Use storage that lasts as long as this sink: held values survive between
	/// ticks. The supplied channel keeps its own allocation policy.
	/// Next, declare actions with [`Self::create_action`] or [`Self::with_declarations`].
	pub fn new_in(handle: SinkHandle, channel: DefaultChannel<ActionEvent>, allocator: A) -> Self {
		Self {
			handle,
			actions: Vec::new_in(allocator.clone()),
			declarations: None,
			channel,
			tick: 0,
			drags: false,
			interest: Vec::new_in(allocator.clone()),
			combinations: Vec::new_in(allocator.clone()),
			claims: Vec::new_in(allocator.clone()),
			resets: Vec::new_in(allocator.clone()),
			rebinding: Rebinding {
				declared: Vec::new_in(allocator),
				overrides: Vec::new(),
			},
		}
	}

	/// Adopts the actions an application declares through a factory.
	///
	/// Every action this listener reports belongs to this sink, so give each sink
	/// its own action factory.
	pub fn with_declarations(mut self, declarations: DefaultListener<CreateMessage<Action>>) -> Self {
		self.declarations = Some(declarations);
		self
	}

	/// Adds an action that only this sink resolves.
	///
	/// `name` identifies the action to [`Self::rebind`] and in a [`Bindings`]
	/// document, and `bindings` are its defaults. When a replacement for `name`
	/// was already applied, the action starts with the replacement. A binding
	/// whose trigger is unknown or invalid is left out with a warning. The
	/// returned handle identifies the action in every [`ResolvedAction`] this
	/// sink produces.
	pub fn create_action<E: Allocator + Clone>(
		&mut self,
		collector: &InputCollector<E>,
		name: impl Into<Cow<'static, str>>,
		r#type: Types,
		bindings: &[ActionBindingDescription],
		tick_policy: TickPolicy,
	) -> ActionHandle {
		let allocator = self.actions.allocator().clone();
		let handle = ActionHandle::from_index(self.actions.len() as u32);
		let mut defaults = Vec::with_capacity_in(bindings.len(), allocator.clone());
		defaults.extend_from_slice(bindings);
		let name = name.into();
		// A replacement applied before the action existed wins over its defaults.
		let replacement = self.replacement(&name).map(<[_]>::to_vec);
		self.rebinding.declared.push(Declared {
			name,
			tick_policy,
			defaults: defaults.into_boxed_slice(),
		});
		self.actions.push(SinkAction {
			mode: Mode::Direct(tick_policy),
			r#type,
			mappings: Vec::new_in(allocator.clone()).into_boxed_slice(),
			handle: None,
			values: Vec::new_in(allocator),
		});
		self.install(collector, handle.index(), replacement.as_deref().unwrap_or(bindings));
		handle
	}

	/// Replaces the bindings of every action in `bindings`, as a player's saved controls.
	///
	/// Every binding is checked first, so an unknown trigger or an invalid button
	/// leaves this sink unchanged and returns an error that names the action and
	/// the binding. Actions this sink declares later start with their replacement,
	/// and actions the document leaves out keep their current bindings. Read a
	/// document with [`Bindings::read`] or [`Bindings::from_json`].
	pub fn apply<E: Allocator + Clone>(&mut self, collector: &InputCollector<E>, bindings: &Bindings) -> Result<(), String> {
		let mut resolved = Vec::with_capacity(bindings.actions.len());
		for (action, list) in &bindings.actions {
			let descriptions = list
				.iter()
				.enumerate()
				.map(|(position, binding)| {
					binding
						.description(collector)
						.map_err(|error| describe(action, position, &error))
				})
				.collect::<Result<Vec<_>, _>>()?;
			check(collector, action, &descriptions)?;
			resolved.push((action, descriptions));
		}
		for (action, descriptions) in resolved {
			self.replace(collector, action, &descriptions);
		}
		Ok(())
	}

	/// Replaces one action's bindings, for example with the control a player just pressed.
	///
	/// The replacement also applies to an action named `action` that this sink
	/// declares later. Any interaction the action holds ends as a cancellation.
	/// Next, save the replacements with [`Self::bindings`].
	///
	/// # Errors
	///
	/// Returns an error naming the binding when a trigger is unknown or a button is invalid, and changes nothing.
	pub fn rebind<E: Allocator + Clone>(
		&mut self,
		collector: &InputCollector<E>,
		action: &str,
		bindings: &[ActionBindingDescription],
	) -> Result<(), String> {
		check(collector, action, bindings)?;
		self.replace(collector, action, bindings);
		Ok(())
	}

	/// Restores one action's default bindings and forgets its replacement.
	pub fn reset<E: Allocator + Clone>(&mut self, collector: &InputCollector<E>, action: &str) {
		self.rebinding.overrides.retain(|replacement| &*replacement.action != action);
		for id in 0..self.actions.len() {
			if self.rebinding.declared[id].name != action {
				continue;
			}
			let defaults = self.rebinding.declared[id].defaults.to_vec();
			self.install(collector, id as u32, &defaults);
		}
	}

	/// Returns every replacement this sink holds, as a document to save.
	///
	/// Actions that use their defaults are left out, so the player bindings only hold
	/// what the player changed. Write it with [`Bindings::write`] or
	/// [`Bindings::to_json`].
	pub fn bindings<E: Allocator + Clone>(&self, collector: &InputCollector<E>) -> Bindings {
		let mut document = Bindings::default();
		for replacement in &self.rebinding.overrides {
			let list = replacement
				.bindings
				.iter()
				.filter_map(|binding| Binding::from_description(binding, collector))
				.collect();
			document.actions.insert(replacement.action.to_string(), list);
		}
		document
	}

	/// Stores a checked replacement and installs it on every action with that name.
	fn replace<E: Allocator + Clone>(
		&mut self,
		collector: &InputCollector<E>,
		action: &str,
		bindings: &[ActionBindingDescription],
	) {
		match self
			.rebinding
			.overrides
			.iter_mut()
			.find(|replacement| &*replacement.action == action)
		{
			Some(replacement) => replacement.bindings = bindings.into(),
			None => self.rebinding.overrides.push(Override {
				action: action.into(),
				bindings: bindings.into(),
			}),
		}
		for id in 0..self.actions.len() {
			if self.rebinding.declared[id].name == action {
				self.install(collector, id as u32, bindings);
			}
		}
	}

	/// Returns the replacement bindings set for an action name, if any.
	fn replacement(&self, action: &str) -> Option<&[ActionBindingDescription]> {
		self.rebinding
			.overrides
			.iter()
			.find(|replacement| &*replacement.action == action)
			.map(|replacement| &*replacement.bindings)
	}

	/// Resolves `bindings` into one action's mappings and indexes the controls that drive it.
	///
	/// Ends the action's held interactions first, so a control that no longer
	/// drives it can't leave a press or a drag active.
	// Declaring and rebinding are cold; keeping them out of line keeps `pull`'s record loop as compact as before.
	#[cold]
	#[inline(never)]
	fn install<E: Allocator + Clone>(&mut self, collector: &InputCollector<E>, id: u32, bindings: &[ActionBindingDescription]) {
		let allocator = self.actions.allocator().clone();
		let declared = &self.rebinding.declared[id as usize];
		let action = &mut self.actions[id as usize];
		action.cancel(&self.channel, |_, _| true, |_| {});
		let mut mappings = Vec::with_capacity_in(bindings.len(), allocator.clone());
		for binding in bindings {
			match collector.resolve_binding(binding) {
				Ok(mapping) => mappings.push(mapping),
				Err(error) => warn!("{error} Action: '{}'.", declared.name),
			}
		}
		action.mode = gesture::mode_for(&mappings, declared.tick_policy, allocator);
		self.interest.retain(|&(_, owner)| owner != id);
		for mapping in &mappings {
			for trigger in mapping.controls() {
				let entry = (trigger, id);
				if let Err(position) = self.interest.binary_search(&entry) {
					self.interest.insert(position, entry);
				}
			}
		}
		action.mappings = mappings.into_boxed_slice();
		// Rebuilt from every action, so an action's place decides ties and a dropped binding leaves nothing behind.
		self.combinations.clear();
		for mapping in self.actions.iter().flat_map(|action| &action.mappings) {
			let combination = Combination {
				key: mapping.key(),
				modifiers: mapping.modifiers,
			};
			if !combination.modifiers.is_empty() && !self.combinations.contains(&combination) {
				self.combinations.push(combination);
			}
		}
		self.combinations
			.sort_by_key(|combination| (combination.key, std::cmp::Reverse(combination.modifiers.iter().count())));
		self.drags = self.actions.iter().any(|action| matches!(action.mode, Mode::Drag(_)));
	}

	/// Returns the latest resolved value of one action for a seat and device.
	pub fn action_state(&self, seat: SeatHandle, action: ActionHandle, device: DeviceHandle) -> Value {
		let action = &self.actions[action.index() as usize];
		action
			.values
			.iter()
			.find(|held| held.seat == seat.index() && held.device == device.index())
			.map_or_else(|| action.r#type.default_value(), |held| held.value)
	}

	/// Resolves this sink's actions from the pending input, in arrival order.
	///
	/// `decide` receives every action value this sink resolves, including the
	/// held ones its tick policies repeat, and reports whether the consumer
	/// captured it. Capturing an action captures the record behind it, so no
	/// later sink turns the same input into another action; capturing a press
	/// keeps its control until release.
	///
	/// When a seat was reset since the last pull, such as by a window that lost focus, what the sink holds for it ends
	/// first: `decide` receives each held action with its neutral value and [`ActionPhase::Cancelled`].
	pub fn pull<E: Allocator + Clone>(
		&mut self,
		collector: &mut InputCollector<E>,
		mut decide: impl FnMut(&ResolvedAction) -> Capture,
	) {
		self.adopt_declarations(collector);
		self.tick = self.tick.wrapping_add(1);
		self.end_interrupted(collector.resets(), &mut decide);
		// A sink without drag bindings compiles the drag state machine out of its loop.
		if self.drags {
			self.pull_records::<true, E>(collector, &mut decide);
		} else {
			self.pull_records::<false, E>(collector, &mut decide);
		}
		let (classes, now) = collector.class_defaults_and_time();
		self.repeat(classes, now, &mut decide);
	}

	/// Cancels what the sink holds for each seat whose count in `resets` changed, and tells `decide`.
	fn end_interrupted(&mut self, resets: &[u32], decide: &mut impl FnMut(&ResolvedAction) -> Capture) {
		if self.resets == resets {
			return;
		}
		self.resets.resize(resets.len(), 0);
		for (seat, (answered, &count)) in (0..).zip(self.resets.iter_mut().zip(resets)) {
			if std::mem::replace(answered, count) == count {
				continue;
			}
			for (id, action) in (0..).zip(&mut self.actions) {
				let handle = action.handle;
				action.cancel(
					&self.channel,
					|owner, _| owner == seat,
					|value| {
						// There's no record behind it to capture.
						let _ = decide(&ResolvedAction {
							action: ActionHandle(super::super::HANDLE_TAG | id),
							handle,
							value,
							phase: ActionPhase::Cancelled,
							window: None,
							press: None,
						});
					},
				);
			}
		}
	}

	/// Offers every pending record to every action, capturing the records the consumer takes.
	fn pull_records<const DRAGS: bool, E: Allocator + Clone>(
		&mut self,
		collector: &mut InputCollector<E>,
		decide: &mut impl FnMut(&ResolvedAction) -> Capture,
	) {
		let sink = self.handle;
		let tick = self.tick;
		let now = collector.class_defaults_and_time().1;
		let (queue, analog) = collector.queue_and_analog();
		for index in queue.unseen(sink)..queue.len() {
			let Some(record) = queue.pending(sink, index) else {
				continue;
			};
			// The press decides what its key drives until release; a sink without combinations decides nothing.
			if record.value == Value::Bool(true) && !(self.combinations.is_empty() && self.claims.is_empty()) {
				let held = |trigger| {
					queue
						.visible(sink, index, &(record.seat, record.device, trigger))
						.is_some_and(|modifier| modifier.value == Value::Bool(true))
				};
				claim(&mut self.claims, &self.combinations, record, held);
			}
			let claims = Claims {
				held: &self.claims,
				seat: record.seat,
				device: record.device,
			};
			let mut captured = false;
			let first = self.interest.partition_point(|(trigger, _)| *trigger < record.trigger);
			for &(_, id) in self.interest[first..]
				.iter()
				.take_while(|(trigger, _)| *trigger == record.trigger)
			{
				let action = &mut self.actions[id as usize];
				let read = |trigger| queue.visible(sink, index + 1, &(record.seat, record.device, trigger));
				let was = action
					.values
					.iter()
					.find(|held| held.seat == record.seat && held.device == record.device)
					.map(|held| held.value);
				let Some(mut resolution) = gesture::resolve::<DRAGS, A>(
					action.r#type,
					&action.mappings,
					&mut action.mode,
					record,
					analog,
					was,
					claims,
					read,
				) else {
					continue;
				};
				// A Boolean action publishes only its edges, so an analog trigger moving while held, or settling
				// between its actuation points, presses once per pull. A toggle press always switches the action, and
				// each transient record is an impulse of its own.
				if action.r#type == Types::Boolean
					&& !resolution.toggle
					&& !record.transient
					&& matches!(action.mode, Mode::Direct(_))
					&& was.unwrap_or(Value::Bool(false)) == resolution.value
				{
					continue;
				}
				if resolution.toggle {
					resolution.value = action.toggle(record.seat, record.device, resolution.value);
				}
				let holds = matches!(action.mode, Mode::Direct(_)) && !record.transient;
				action.store(
					record.seat,
					record.device,
					resolution.value,
					holds,
					tick,
					resolution.class,
					now,
				);
				publish(&self.channel, action.handle, record.seat, resolution.value, resolution.phase);
				let taken = decide(&ResolvedAction {
					action: ActionHandle(super::super::HANDLE_TAG | id),
					handle: action.handle,
					value: resolution.value,
					phase: resolution.phase,
					window: record.window,
					press: Some(record.press),
				}) == Capture::Captured;
				captured |= taken;
				if DRAGS && let (Some(slot), Mode::Drag(drags)) = (resolution.drag, &mut action.mode) {
					// Capturing a drag keeps movement outside the original hit area captured.
					let drag = &mut drags[slot as usize];
					drag.captured |= taken;
					captured |= drag.captured;
				}
			}
			// The release was the claiming combination's too, so the key is only free after it resolved.
			if !self.claims.is_empty() && record.value == Value::Bool(false) {
				release(&mut self.claims, record);
			}
			if captured {
				queue.claim(sink, index);
			}
		}
		queue.advance(sink);
	}

	/// Captures every record this sink can still see, matched or not.
	///
	/// Use it for a context that must swallow input it has no action for, such as
	/// a modal dialog over a scene. Call it after [`Self::pull`], so this sink's
	/// own actions still resolve.
	pub fn capture_pending<E: Allocator + Clone>(&self, collector: &mut InputCollector<E>) {
		collector.claim_pending(self.handle);
	}

	/// Ends the interaction one action holds, without waiting for a release.
	///
	/// Use it when this sink's consumer loses focus: a drag publishes its last
	/// position; other actions publish their neutral value. Both set
	/// [`ActionEvent::is_cancelled`], stop repeating, and give their controls
	/// back to later sinks once they are released.
	pub fn cancel_action(&mut self, seat: SeatHandle, action: ActionHandle) {
		self.actions[action.index() as usize].cancel(&self.channel, |owner, _| owner == seat.index(), |_| {});
	}

	/// Ends this sink's held interactions for one seat. Captured controls stay
	/// with the sink until release, so another sink requires a fresh press.
	pub fn cancel_seat(&mut self, seat: SeatHandle) {
		for action in &mut self.actions {
			action.cancel(&self.channel, |owner, _| owner == seat.index(), |_| {});
		}
	}

	/// Ends this sink's held interactions on a suspended or disconnected device.
	pub fn cancel_device(&mut self, seat: SeatHandle, device: DeviceHandle) {
		for action in &mut self.actions {
			action.cancel(
				&self.channel,
				|owner, source| owner == seat.index() && source == device.index(),
				|_| {},
			);
		}
	}

	/// Repeats held values the tick policy asks for, once per tick, when no record drove them.
	///
	/// `WhileActive` and `Always` actions repeat every tick. `OnChangeAndRepeat` actions repeat when their mode's
	/// delay or interval has passed at `now`, with the phase [`ActionPhase::Repeated`]; see
	/// [Repeat](/docs/reference/input/actions#repeat). A repeat has no record, so it captures nothing.
	fn repeat(&mut self, classes: &[ClassDefaults], now: Duration, decide: &mut impl FnMut(&ResolvedAction) -> Capture) {
		for (id, action) in self.actions.iter_mut().enumerate() {
			let Mode::Direct(policy) = action.mode else {
				continue;
			};
			if policy == TickPolicy::OnChange {
				continue;
			}
			let action_handle = ActionHandle(super::super::HANDLE_TAG | id as u32);
			for held in &mut action.values {
				let phase = match policy {
					TickPolicy::OnChange => unreachable!(),
					TickPolicy::OnChangeAndRepeat(repeat) => {
						if !held.holding || held.tick == self.tick || held.value.is_default() {
							continue;
						}
						let timing = classes
							.get(held.class as usize)
							.and_then(|class| class.repeat)
							.unwrap_or_default();
						let due = match held.repeats.checked_sub(1) {
							// A class that doesn't repeat times its repeats at the end of time.
							None => held.changed_at.saturating_add(repeat.delay(timing)),
							Some(last) => held.repeated_at.saturating_add(repeat.interval(timing, last)),
						};
						if now < due {
							continue;
						}
						// Time between ticks doesn't add repeats up: the next interval counts from this tick.
						held.repeats = held.repeats.saturating_add(1);
						held.repeated_at = now;
						ActionPhase::Repeated
					}
					TickPolicy::WhileActive | TickPolicy::Always => {
						if !held.repeats(policy, self.tick) {
							continue;
						}
						ActionPhase::Updated
					}
				};
				publish(&self.channel, action.handle, held.seat, held.value, phase);
				// Repetition has no new record to capture.
				decide(&ResolvedAction {
					action: action_handle,
					handle: action.handle,
					value: held.value,
					phase,
					window: None,
					press: None,
				});
			}
		}
	}

	/// Adds the actions declared since the last pull.
	#[inline(never)]
	fn adopt_declarations<E: Allocator + Clone>(&mut self, collector: &InputCollector<E>) {
		while let Some(message) = self.declarations.as_mut().and_then(Listener::read) {
			let handle = message.handle();
			let action = message.into_data();

			let index = self.create_action(collector, action.name, action.r#type, &action.bindings, action.tick_policy);
			self.actions[index.index() as usize].handle = Some(handle);
		}
	}
}

/// The `SinkAction` struct keeps one action's binding policy and per-device values together.
struct SinkAction<A: Allocator> {
	mode: Mode<A>,
	r#type: Types,
	mappings: Box<[TriggerMapping], A>,
	handle: Option<Handle>,
	/// Values retain capacity between ticks in the action's allocator.
	values: Vec<Held, A>,
}

/// Gives a pressed key to the first of `combinations` whose modifiers are all `held`, or to its plain bindings.
///
/// `combinations` holds the ones with the most modifiers first. A claim left by a release that never arrived ends here.
fn claim<A: Allocator>(claims: &mut Vec<Claim, A>, combinations: &[Combination], press: &Record, held: impl Fn(u32) -> bool) {
	release(claims, press);
	let first = combinations.partition_point(|combination| combination.key < press.trigger);
	let winner = combinations[first..]
		.iter()
		.take_while(|combination| combination.key == press.trigger)
		.find(|combination| combination.modifiers.iter().all(&held));
	if let Some(&combination) = winner {
		claims.push(Claim {
			seat: press.seat,
			device: press.device,
			combination,
		});
	}
}

/// Frees the key `record` belongs to from the combination that claimed it, if any.
fn release<A: Allocator>(claims: &mut Vec<Claim, A>, record: &Record) {
	claims.retain(|claim| (claim.seat, claim.device, claim.combination.key) != record.source());
}

/// Checks that every binding of `action` resolves against `collector`'s triggers.
fn check<E: Allocator + Clone>(
	collector: &InputCollector<E>,
	action: &str,
	bindings: &[ActionBindingDescription],
) -> Result<(), String> {
	for (position, binding) in bindings.iter().enumerate() {
		collector
			.resolve_binding(binding)
			.map_err(|error| describe(action, position, &error))?;
	}
	Ok(())
}

/// Places a binding error in the action and the one-based binding position it came from.
fn describe(action: &str, position: usize, error: &str) -> String {
	format!("Action '{action}', binding {}: {error}", position + 1)
}

/// The `Declared` struct keeps what an action was declared with, for rebinding it by name and resetting it.
struct Declared<A: Allocator> {
	name: Cow<'static, str>,
	tick_policy: TickPolicy,
	/// The declared bindings, restored by [`InputSink::reset`].
	defaults: Box<[ActionBindingDescription], A>,
}

/// The `Held` struct is one device's last value of an action.
struct Held {
	seat: u32,
	device: u32,
	value: Value,
	/// A retained control drove the value, so a tick policy may repeat it.
	holding: bool,
	/// The pull that last stored the value, so the same pull does not repeat it.
	tick: u32,
	/// The device class of the binding that set the value, whose repeat timing it repeats at.
	class: u32,
	/// When the value last changed, which the first repeat is timed from.
	changed_at: Duration,
	/// When the value last repeated, which each later repeat is timed from.
	repeated_at: Duration,
	/// How many times the value repeated since it last changed.
	repeats: u32,
}

impl Held {
	/// Applies a tick policy to a value no record drove this pull.
	fn repeats(&self, policy: TickPolicy, tick: u32) -> bool {
		self.holding && self.tick != tick && !(policy == TickPolicy::WhileActive && self.value.is_default())
	}
}

impl<A: Allocator> SinkAction<A> {
	/// The value a toggle press gives the action for `seat` and `device`: `pressed` while it holds its default value,
	/// and its default value otherwise.
	fn toggle(&self, seat: u32, device: u32, pressed: Value) -> Value {
		let neutral = self.r#type.default_value();
		let held = self
			.values
			.iter()
			.find(|held| held.seat == seat && held.device == device)
			.map_or(neutral, |held| held.value);
		if held == neutral { pressed } else { neutral }
	}

	/// Stores a device's value beside its action. A changed value restarts its repeat timing at `now`.
	#[allow(clippy::too_many_arguments)]
	fn store(&mut self, seat: u32, device: u32, value: Value, holds: bool, tick: u32, class: u32, now: Duration) {
		if let Some(held) = self.values.iter_mut().find(|held| held.seat == seat && held.device == device) {
			if held.value != value {
				held.changed_at = now;
				held.repeats = 0;
			}
			held.value = value;
			held.holding |= holds;
			held.tick = tick;
			held.class = class;
		} else {
			self.values.push(Held {
				seat,
				device,
				value,
				holding: holds,
				tick,
				class,
				changed_at: now,
				repeated_at: now,
				repeats: 0,
			});
		}
	}

	/// Neutralizes matching values and reports each interrupted hold once, through the channel and to `ended`.
	fn cancel(
		&mut self,
		channel: &DefaultChannel<ActionEvent>,
		interrupted: impl Fn(u32, u32) -> bool,
		mut ended: impl FnMut(Value),
	) {
		if let Mode::Drag(drags) = &mut self.mode {
			for (seat, value) in gesture::cancel_drags(drags, &interrupted) {
				ended(value);
				if let Some(handle) = self.handle {
					channel.send(ActionEvent::cancelled(
						SeatHandle(super::super::HANDLE_TAG | seat),
						handle,
						value,
					));
				}
			}
		}
		for held in self.values.iter_mut().filter(|held| interrupted(held.seat, held.device)) {
			let active = held.holding && !held.value.is_default();
			held.holding = false;
			held.value = self.r#type.default_value();
			if !active {
				continue;
			}
			ended(held.value);
			if let Some(handle) = self.handle {
				channel.send(ActionEvent::cancelled(
					SeatHandle(super::super::HANDLE_TAG | held.seat),
					handle,
					held.value,
				));
			}
		}
	}
}

/// Publishes a value of the declared action `handle`, if it has one, through a sink's channel.
fn publish(channel: &DefaultChannel<ActionEvent>, handle: Option<Handle>, seat: u32, value: Value, phase: ActionPhase) {
	if let Some(handle) = handle {
		log::debug!(target: "byte_engine::input::actions", "Publishing input action: handle={handle:?}, seat={seat:?}, value={value:?}, phase={phase:?}");
		channel.send(ActionEvent::with_phase(
			SeatHandle(super::super::HANDLE_TAG | seat),
			handle,
			value,
			phase,
		));
	}
}
