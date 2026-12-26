//! Step one: every source event ends up in one [`InputCollector`].
//!
//! Window buttons, keys, pointer motion, gamepad controls, and replayed
//! [`SourceEvent`] samples are all recorded here as control values. Sinks then
//! pull from the collector in priority order; each record is dropped once
//! every sink has pulled past it.

use std::alloc::{Allocator, Global};
use std::time::Duration;

use log::warn;

use super::super::mapping::TriggerMapping;
use super::super::mapping::trigger::{TriggerDescription, TriggerReference};
use super::super::queue::Queue;
use super::super::queue::SinkHandle;
use super::super::registry::Registry;
use super::super::{
	ActionBindingDescription, Actuation, ClassDefaults, DeadZone, DeviceHandle, InputValue, RepeatTiming, SeatHandle,
	TriggerHandle, Value,
};
use super::device::DeviceClassHandle;

/// The `SourceEvent` struct provides a serializable control sample for remote input replay.
///
/// Read pending samples with [`InputCollector::source_events`] and serialize
/// them with Facet. Handles identify the sender's registry: map the seat,
/// device, and trigger to the receiver's registered handles before calling
/// [`InputCollector::record`]. Preserve arrival order; sequence numbers let the
/// transport detect duplicates or gaps but do not provide timestamps.
#[derive(Copy, Clone, Debug, PartialEq, facet::Facet)]
pub struct SourceEvent {
	/// The sender's player seat.
	pub seat_handle: SeatHandle,
	/// The sender's concrete input device.
	pub device_handle: DeviceHandle,
	/// The sender's registered control.
	pub trigger_handle: TriggerHandle,
	/// The recorded control value.
	pub value: Value,
	/// The increasing arrival sequence within the sender's input queue.
	pub sequence: u64,
}

/// The `InputCollector` struct is where every source event ends up before sinks act on it.
///
/// Register controls with [`Self::register_trigger`], create devices with
/// [`Self::create_device`], and queue their values with [`Self::record`]. Take
/// one [`SinkHandle`] per sink with [`Self::add_sink`]. Each tick, let the sinks
/// pull in priority order. Every sink must keep pulling: records stay queued
/// until the last sink has pulled past them.
pub struct InputCollector<A: Allocator + Clone = Global> {
	registry: Registry<A>,
	queue: Queue<A>,
	/// Each device class's dead zone, curve, actuation, and repeat timing, by class index, for its bindings and
	/// actions that set none of their own.
	analog: Vec<ClassDefaults, A>,
	/// The time of the current tick, which sinks pace held actions' repeats against.
	now: Duration,
}

impl<A: Allocator + Clone + Default> Default for InputCollector<A> {
	fn default() -> Self {
		Self::new_in(A::default())
	}
}

impl InputCollector {
	/// Creates an empty collector. Next, register controls with [`Self::register_trigger`].
	pub fn new() -> Self {
		Self::new_in(Global)
	}
}

impl<A: Allocator + Clone> InputCollector<A> {
	/// Creates a collector whose buffers and registered names use `allocator`.
	///
	/// Retain the allocator for the collector's lifetime; the queue reuses its
	/// storage and preserves held controls. Next, register controls through
	/// [`Self::register_trigger`] and create a device with [`Self::create_device`].
	///
	/// ```
	/// use byte_engine::{
	///     core::standalone,
	///     input::{ActionBindingDescription, Capture, InputCollector, InputSink,
	///         SeatHandle, TickPolicy, TriggerReference, Types, Value, utils},
	/// };
	///
	/// let arena = bumpalo::Bump::new();
	/// let mut collector = InputCollector::new_in(&arena);
	/// let keyboard = utils::register_keyboard_device_class(&mut collector);
	/// let device = collector.create_device(&keyboard);
	/// let mut sink = InputSink::new_in(collector.add_sink(), standalone::channel(), &arena);
	/// let action = sink.create_action(&collector, "Forward", Types::Boolean,
	///     &[ActionBindingDescription::new("Keyboard.W")], TickPolicy::WhileActive);
	/// collector.record(SeatHandle::stub(), device, TriggerReference::Name("Keyboard.W"), Value::Bool(true), None);
	/// sink.pull(&mut collector, |_| Capture::Captured);
	/// assert_eq!(sink.action_state(SeatHandle::stub(), action, device), Value::Bool(true));
	/// ```
	pub fn new_in(allocator: A) -> Self {
		Self {
			registry: Registry::new_in(allocator.clone()),
			queue: Queue::new_in(allocator.clone()),
			analog: Vec::new_in(allocator),
			now: Duration::ZERO,
		}
	}

	/// Registers a named device class, such as `Keyboard`.
	///
	/// Use PascalCase for `name` so trigger paths stay consistent. The helpers in
	/// [`utils`](super::super::utils) register the standard classes. Next, register the class's
	/// controls with [`Self::register_trigger`].
	pub fn register_device_class(&mut self, name: &str) -> DeviceClassHandle {
		let class = self.registry.register_device_class(name);
		self.analog.push(ClassDefaults::default());
		class
	}

	/// Sets the dead zone of every Float trigger of `class`, such as a gamepad's analog triggers, for each binding that
	/// sets none of its own. `None` removes it. It applies from the next pull.
	/// See [Dead zones](/docs/reference/input/value-mapping#dead-zones).
	pub fn set_float_dead_zone(&mut self, class: DeviceClassHandle, dead_zone: Option<DeadZone>) {
		self.analog[class.index() as usize].float_dead_zone = dead_zone;
	}

	/// Sets the dead zone of every Vector2 and Circle trigger of `class`, such as a gamepad's sticks, for each binding
	/// that sets none of its own. `None` removes it. It applies from the next pull.
	/// See [Dead zones](/docs/reference/input/value-mapping#dead-zones).
	pub fn set_vector_dead_zone(&mut self, class: DeviceClassHandle, dead_zone: Option<DeadZone>) {
		self.analog[class.index() as usize].vector_dead_zone = dead_zone;
	}

	/// Sets the press and release points of every Float trigger of `class` bound to a Boolean action, for each binding
	/// that sets none of its own, such as a gamepad's from the player's settings. `None` restores
	/// [`Actuation::DEFAULT`]. It applies from the next pull. See [Actuation](/docs/reference/input/value-mapping#actuation).
	pub fn set_actuation(&mut self, class: DeviceClassHandle, actuation: Option<Actuation>) {
		self.analog[class.index() as usize].actuation = actuation;
	}

	/// Sets the delay and interval held actions repeat at for values from `class`, where their [`Repeat`] mode sets
	/// none, such as the keyboard's from the operating system's settings. `None` restores [`RepeatTiming::DEFAULT`].
	/// It applies from the next change of a held value. See [Repeat modes](/docs/reference/input/actions#repeat-modes).
	///
	/// [`Repeat`]: super::super::Repeat
	pub fn set_repeat(&mut self, class: DeviceClassHandle, timing: Option<RepeatTiming>) {
		self.analog[class.index() as usize].repeat = timing;
	}

	/// Sets the time of the tick the sinks pull next, as time since any fixed start, such as the application's start.
	///
	/// Call it once per tick before the first sink pulls. Held actions repeat against it, so give it a clock that
	/// never goes back. See [Repeat](/docs/reference/input/actions#repeat).
	pub fn set_time(&mut self, now: Duration) {
		debug_assert!(
			now >= self.now,
			"Input time went back from {:?} to {now:?}. The most likely cause is a clock that isn't monotonic. Pass time since a fixed start, such as the application's elapsed time.",
			self.now
		);
		self.now = now;
	}

	/// Sets the response curve exponent of every Float and Vector2 trigger of `class`, for each binding that sets none
	/// of its own, such as a gamepad's from the player's settings. `None` removes it. It applies from the next pull.
	/// See [Response curves](/docs/reference/input/value-mapping#response-curves).
	///
	/// Panics when `exponent` isn't a finite number above 0.
	pub fn set_response_curve(&mut self, class: DeviceClassHandle, exponent: Option<f32>) {
		assert!(
			exponent.is_none_or(|exponent| exponent.is_finite() && exponent > 0.0),
			"The response curve exponent {exponent:?} can't shape a value. The most likely cause is a zero, negative, or unbounded exponent. Give a number above 0, such as 2."
		);
		self.analog[class.index() as usize].curve = exponent;
	}

	/// Registers a named trigger on a device class.
	///
	/// `description` defines the trigger's initial value, its valid Rust type,
	/// and whether records are impulses. Use the returned [`TriggerHandle`] to
	/// bind actions or record values.
	pub fn register_trigger<T: InputValue + Into<Value>>(
		&mut self,
		device_class: &DeviceClassHandle,
		name: &str,
		description: TriggerDescription<T>,
	) -> TriggerHandle {
		let trigger = self.registry.register_trigger(device_class, name, description);
		self.queue.layout(self.registry.device_count(), self.registry.trigger_count());
		trigger
	}

	/// Registers one sink. Pass its handle to [`InputSink::new`](super::super::InputSink::new).
	pub fn add_sink(&mut self) -> SinkHandle {
		self.queue.add_sink()
	}

	/// Queues one control value in arrival order. `window` is the window the control was used in, which the actions
	/// it resolves report; pass `None` for input from no window, such as a gamepad.
	///
	/// Unknown triggers and values of the wrong [`Types`](super::super::Types) are
	/// dropped with a warning. Next, let each [`InputSink`](super::super::InputSink) pull.
	pub fn record(
		&mut self,
		seat: SeatHandle,
		device: DeviceHandle,
		reference: TriggerReference,
		value: Value,
		window: Option<crate::core::handle::Handle>,
	) {
		self.push(seat, device, reference, value, window, None);
	}

	/// Queues a `character` typed on `device`'s `reference` trigger by `key`, the control whose press typed it, or `None`
	/// when no registered control did.
	///
	/// Record the key's press first: the character then belongs to it, so a sink that captures the press captures its
	/// text. See [Input layers](/docs/reference/input/actions#input-layers).
	pub fn record_text(
		&mut self,
		seat: SeatHandle,
		device: DeviceHandle,
		reference: TriggerReference,
		character: char,
		key: Option<TriggerReference>,
		window: Option<crate::core::handle::Handle>,
	) {
		let key = key.and_then(|key| self.registry.resolve(&key)).map(|(index, _)| index);
		self.push(seat, device, reference, character.into(), window, key);
	}

	/// Checks one record and queues it, as part of the press of `typed_by` for typed text.
	fn push(
		&mut self,
		seat: SeatHandle,
		device: DeviceHandle,
		reference: TriggerReference,
		value: Value,
		window: Option<crate::core::handle::Handle>,
		typed_by: Option<u32>,
	) {
		let Some((trigger_index, trigger)) = self.registry.resolve(&reference) else {
			warn!("Input trigger is unknown. The most likely cause is an unregistered trigger name or handle.");
			return;
		};
		if trigger.r#type != value.into() {
			warn!(
				"Input value type is incorrect. The trigger {} requires {:?}.",
				trigger.name, trigger.r#type
			);
			return;
		}
		if seat.0.get() & super::super::HANDLE_TAG.get() == 0 {
			warn!(
				"Input seat identity is unknown. The identity belongs to another input namespace. Use a seat supplied by this input system."
			);
			return;
		}
		if device.index() >= self.registry.device_count() {
			warn!("Input device is unknown. The most likely cause is a device handle from another collector.");
			return;
		}
		self.queue
			.push(seat, device, trigger_index, value, window, trigger.transient, typed_by);
	}

	/// Iterates over the queued source events in arrival order without allocating.
	///
	/// A sample stays queued until every sink has pulled past it, so skip the
	/// sequences already serialized. Capture by local sinks does not remove
	/// samples from this stream.
	pub fn source_events(&self) -> impl ExactSizeIterator<Item = SourceEvent> + '_ {
		self.queue.records().iter().map(|record| SourceEvent {
			seat_handle: SeatHandle(super::super::HANDLE_TAG | record.seat),
			device_handle: DeviceHandle(super::super::HANDLE_TAG | record.device),
			trigger_handle: TriggerHandle(super::super::HANDLE_TAG | record.trigger),
			value: record.value,
			sequence: record.sequence,
		})
	}

	/// Discards queued and held input for a seat that lost focus.
	///
	/// Resetting releases every capture even when the platform missed a button
	/// release. Each sink cancels the interactions it holds for the seat at its next
	/// [`InputSink::pull`](super::super::InputSink::pull).
	pub fn reset_seat(&mut self, seat: SeatHandle) {
		self.queue.reset_seat(seat);
	}

	/// Returns a control's latest value, or its default before the first record.
	pub fn value(&self, seat: SeatHandle, device: DeviceHandle, reference: TriggerReference) -> Result<Value, ()> {
		let (trigger_index, trigger) = self.registry.resolve(&reference).ok_or(())?;
		Ok(self
			.queue
			.latest(&(seat.index(), device.index(), trigger_index))
			.map_or(trigger.default, |record| record.value))
	}

	/// Creates one concrete device of a registered class.
	///
	/// Call this once for each physical or virtual device, such as each connected gamepad.
	pub fn create_device(&mut self, device_class: &DeviceClassHandle) -> DeviceHandle {
		let device = self.registry.create_device(device_class);
		self.queue.layout(self.registry.device_count(), self.registry.trigger_count());
		device
	}

	/// Returns every device that belongs to the named class.
	pub fn devices_by_class_name(&self, class_name: &str) -> Option<impl Iterator<Item = DeviceHandle> + '_> {
		self.registry.devices_by_class_name(class_name)
	}

	/// Resolves a control's handle, for recording without a name lookup each time.
	pub fn trigger(&self, reference: TriggerReference) -> Option<TriggerHandle> {
		self.registry
			.resolve(&reference)
			.map(|(index, _)| TriggerHandle(super::super::HANDLE_TAG | index))
	}

	/// Returns a trigger's full `Class.Trigger` name, such as `Keyboard.Space`.
	///
	/// Use it to show a player which control a binding uses, for example the
	/// trigger a [`SourceEvent`] reports while a rebinding screen waits for a press.
	pub fn trigger_name(&self, trigger: impl Into<TriggerReference>) -> Option<&str> {
		self.registry.name(&trigger.into())
	}

	/// Finds the trigger registered under a full `Class.Trigger` name read at run time.
	///
	/// Fails with an error that names the unknown trigger.
	pub(in super::super) fn find_trigger(&self, name: &str) -> Result<TriggerHandle, String> {
		self.registry
			.find(name)
			.map(|index| TriggerHandle(super::super::HANDLE_TAG | index))
			.ok_or_else(|| super::super::registry::unknown_trigger_name(name))
	}

	/// Resolves one binding's names into handles for a sink's action.
	pub(in super::super) fn resolve_binding(&self, binding: &ActionBindingDescription) -> Result<TriggerMapping, String> {
		self.registry.resolve_binding(binding)
	}

	/// How many times each seat was reset, by seat index.
	pub(super) fn resets(&self) -> &[u32] {
		self.queue.resets()
	}

	/// Claims every record `sink` can still see, matched or not; see [`InputSink::capture_pending`].
	///
	/// [`InputSink::capture_pending`]: super::super::InputSink::capture_pending
	pub(in super::super) fn claim_pending(&mut self, sink: SinkHandle) {
		self.queue.claim_pending(sink);
	}

	/// Lends the queue a sink pulls from together with the device class defaults it shapes and repeats values with.
	pub(in super::super) fn queue_and_analog(&mut self) -> (&mut Queue<A>, &[ClassDefaults]) {
		(&mut self.queue, &self.analog)
	}

	/// The device class defaults and the time of the current tick, which a sink repeats held values with.
	pub(in super::super) fn class_defaults_and_time(&self) -> (&[ClassDefaults], Duration) {
		(&self.analog, self.now)
	}
}
