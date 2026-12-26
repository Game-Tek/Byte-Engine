//! Input behavior, exercised end to end through the collector and sinks.

#![expect(
	clippy::disallowed_types,
	reason = "Not given one owner yet; see \"Give the remaining shared state one owner\" in todo.md"
)]

use std::time::Duration;

use math::Quaternion;
use utils::RGBA;

use crate::{
	core::{
		factory::Factory,
		handle::Handle,
		messaging::listener::{DefaultListener, Listener as _},
		standalone,
	},
	input::{
		Action, ActionBindingDescription, ActionEvent, ActionHandle, ActionPhase, Actuation, AngularField, Axis2, Axis3,
		Bindings, Capture, Circle, ConstantRepeat, DeadZone, DeviceHandle, ExponentialRepeat, Extract, Function, InputCollector,
		InputSink, Invert, Repeat, RepeatTiming, ResolvedAction, SeatHandle, Sphere, TickPolicy, TriggerHandle, TriggerMode,
		TriggerReference, Types, Value, ValueMapping,
		devices::device::DeviceClassHandle,
		mapping::trigger::TriggerDescription,
		utils::{register_gamepad_device_class, register_keyboard_device_class, register_pointer_device_class},
	},
};

fn bind(src: impl Into<TriggerReference>) -> ActionBindingDescription { ActionBindingDescription::new(src) }
fn save() -> ActionBindingDescription { bind("Keyboard.S").with("Keyboard.Shortcut") }
fn ms(n: u64) -> Duration { Duration::from_millis(n) }
fn v2(x: f32, y: f32) -> Value { Value::Vector2(Axis2::new(x, y)) }
fn pass(_: &ResolvedAction) -> bool { false }
fn handles(action: Handle) -> impl Fn(&ResolvedAction) -> bool { move |r| r.handle == Some(action) }
fn repeats(resolved: &[ResolvedAction]) -> Vec<&ResolvedAction> { resolved.iter().filter(|a| a.phase == ActionPhase::Repeated).collect() }

struct Fixture {
	collector: InputCollector,
	mouse: DeviceHandle,
	mouse_class: DeviceClassHandle,
	keyboard: DeviceHandle,
	keyboard_class: DeviceClassHandle,
	gamepad: DeviceHandle,
	gamepad_class: DeviceClassHandle,
}

struct Sink {
	actions: Factory<Action>,
	sink: InputSink,
	events: DefaultListener<ActionEvent>,
}

impl Fixture {
	fn new() -> Self {
		let mut collector = InputCollector::new();
		let mouse_class = register_pointer_device_class(&mut collector);
		let keyboard_class = register_keyboard_device_class(&mut collector);
		let gamepad_class = register_gamepad_device_class(&mut collector);
		let (mouse, keyboard, gamepad) = (
			collector.create_device(&mouse_class),
			collector.create_device(&keyboard_class),
			collector.create_device(&gamepad_class),
		);
		Self { collector, mouse, mouse_class, keyboard, keyboard_class, gamepad, gamepad_class }
	}

	fn with_sink() -> (Self, Sink) {
		let mut f = Self::new();
		let s = f.sink();
		(f, s)
	}

	fn with_two_sinks() -> (Self, Sink, Sink) {
		let mut f = Self::new();
		let (a, b) = (f.sink(), f.sink());
		(f, a, b)
	}

	fn sink(&mut self) -> Sink {
		let (actions, channel) = (standalone::factory(), standalone::channel());
		let events = channel.listener();
		let sink = InputSink::new(self.collector.add_sink(), channel).with_declarations(actions.listener());
		Sink { actions, sink, events }
	}

	fn device_for(&self, name: &str) -> DeviceHandle {
		if name.starts_with("Pointer.") { self.mouse }
		else if name.starts_with("Gamepad.") { self.gamepad }
		else { self.keyboard }
	}

	fn record(&mut self, name: &'static str, value: impl Into<Value>) {
		self.record_on(SeatHandle::stub(), self.device_for(name), name, value);
	}

	fn record_on(&mut self, seat: SeatHandle, device: DeviceHandle, name: &'static str, value: impl Into<Value>) {
		self.collector.record(seat, device, TriggerReference::Name(name), value.into(), None);
	}

	fn at(&mut self, milliseconds: u64) { self.collector.set_time(ms(milliseconds)); }

	fn value(&self, name: &'static str) -> Value {
		self.collector.value(SeatHandle::stub(), self.device_for(name), TriggerReference::Name(name)).unwrap()
	}

	fn pull(&mut self, sink: &mut Sink, capture: impl Fn(&ResolvedAction) -> bool) -> Vec<ResolvedAction> {
		let mut resolved = Vec::new();
		sink.sink.pull(&mut self.collector, |a| {
			resolved.push(*a);
			Capture::when(capture(a))
		});
		resolved
	}

	fn pull_pass(&mut self, sink: &mut Sink) -> Vec<ResolvedAction> { self.pull(sink, pass) }
	/// Records each control in order in one tick and returns what the sink's actions resolved to.
	fn play(&mut self, sink: &mut Sink, controls: &[(&'static str, bool)]) -> Vec<(Handle, Value)> {
		for &(name, pressed) in controls { self.record(name, pressed); }
		self.pull_pass(sink).into_iter().map(|a| (a.handle.unwrap(), a.value)).collect()
	}

	fn values(&mut self, sink: &mut Sink) -> Vec<Value> { self.pull_pass(sink).into_iter().map(|a| a.value).collect() }
	fn phases(&mut self, sink: &mut Sink) -> Vec<ActionPhase> { self.pull_pass(sink).into_iter().map(|a| a.phase).collect() }

	fn send(&mut self, sink: &mut Sink, trigger: &'static str, value: impl Into<Value>) -> Vec<Value> {
		self.record(trigger, value);
		self.values(sink)
	}

	fn tap(&mut self, sink: &mut Sink, trigger: &'static str, action: Handle) -> Vec<ActionEvent> {
		self.record(trigger, true);
		self.record(trigger, false);
		self.pull_pass(sink);
		sink.published().into_iter().filter(|e| e.handle() == action).collect()
	}

	fn sweep(&mut self, sink: &mut Sink, trigger: &'static str, pulls: &[f32]) -> Vec<Value> {
		pulls.iter().flat_map(|&p| self.send(sink, trigger, Value::Float(p))).collect()
	}

	fn repeat_times(&mut self, sink: &mut Sink, up_to_ms: u64) -> Vec<u64> {
		(1..=up_to_ms).filter(|&t| { self.at(t); !repeats(&self.pull_pass(sink)).is_empty() }).collect()
	}
}

impl Sink {
	fn action(&mut self, name: &'static str, bindings: &[ActionBindingDescription], kind: Types) -> Handle {
		self.actions.create(Action::new(name, bindings, kind))
	}

	fn action_with(&mut self, name: &'static str, bindings: &[ActionBindingDescription], kind: Types, policy: TickPolicy) -> Handle {
		self.actions.create(Action::new(name, bindings, kind).tick_policy(policy))
	}

	fn button(&mut self, trigger: &'static str, policy: TickPolicy) -> Handle {
		self.action_with("Action", &[bind(trigger)], Types::Boolean, policy)
	}

	fn named(&mut self, name: &'static str, trigger: &'static str) -> Handle {
		self.action(name, &[bind(trigger)], Types::Boolean)
	}

	fn drag(&mut self, policy: TickPolicy) -> Handle {
		self.action_with("Action", &[bind("Pointer.Position").dragged_by("Pointer.LeftButton")], Types::Vector2, policy)
	}

	fn wd_dir(&mut self) -> Handle {
		self.action(
			"Action",
			&[bind("Keyboard.W").mapped(Axis2::new(0.0, 1.0).into()), bind("Keyboard.D").mapped(Axis2::new(1.0, 0.0).into())],
			Types::Vector2,
		)
	}

	/// Declares forward and back flight on W and S, which repeats while held.
	fn fly(&mut self) -> Handle {
		self.action_with(
			"Fly",
			&[bind("Keyboard.W").mapped(1.0f32.into()), bind("Keyboard.S").mapped((-1.0f32).into())],
			Types::Float,
			TickPolicy::WhileActive,
		)
	}

	fn published(&mut self) -> Vec<ActionEvent> { self.events.to_vec() }

	fn count(&mut self, collector: &mut InputCollector) -> usize {
		self.sink.pull(collector, |_| Capture::Passed);
		self.published().len()
	}
}

fn register_headset(collector: &mut InputCollector) -> DeviceClassHandle {
	let class = collector.register_device_class("Headset");
	collector.register_trigger(&class, "Position", TriggerDescription::new(Axis3::new(0.0, 1.8, 0.0)));
	collector.register_trigger(&class, "Orientation", TriggerDescription::<Quaternion>::default());
	class
}

fn register_funky(collector: &mut InputCollector) -> DeviceClassHandle {
	let class = collector.register_device_class("Funky");
	collector.register_trigger(&class, "Int", TriggerDescription::new(0));
	collector.register_trigger(&class, "Rgba", TriggerDescription::new(RGBA::new(0.0, 0.0, 0.0, 0.0)));
	class
}

fn stick_directions(sink: &mut Sink, margin: f32) -> [Handle; 4] {
	[0.0, 90.0, 180.0, 270.0].map(|center| {
		let field = AngularField::new(center, 45.0).unwrap().margin(margin).unwrap();
		sink.action("Direction", &[bind("Gamepad.LeftStick").mapped(ValueMapping::from(false).field(field))], Types::Boolean)
	})
}

fn point(f: &mut Fixture, sink: &mut Sink, dirs: [Handle; 4], x: f32, y: f32) -> Vec<(usize, bool)> {
	f.record("Gamepad.LeftStick", Circle::new(x, y));
	f.pull_pass(sink)
		.into_iter()
		.map(|a| (dirs.iter().position(|h| a.handle == Some(*h)).unwrap(), a.value == Value::Bool(true)))
		.collect()
}

#[test]
fn trigger_queries_reject_unknown_handles_and_malformed_paths() {
	let f = Fixture::new();
	for reference in [
		TriggerReference::Handle(TriggerHandle::from_index(i32::MAX as u32)),
		TriggerReference::Name(""),
		TriggerReference::Name("Keyboard"),
		TriggerReference::Name("Keyboard."),
		TriggerReference::Name("Keyboard.Unknown.Up"),
		TriggerReference::Name("Unknown.Up"),
	] {
		assert!(f.collector.value(SeatHandle::stub(), f.keyboard, reference).is_err());
		assert!(f.collector.trigger(reference).is_none());
	}
	assert_eq!(f.value("Keyboard.Up"), Value::Bool(false));
}

#[test]
fn every_trigger_type_retains_its_last_value_and_rejects_other_types() {
	let mut f = Fixture::new();
	let headset_class = register_headset(&mut f.collector);
	let funky_class = register_funky(&mut f.collector);
	let headset = f.collector.create_device(&headset_class);
	let funky = f.collector.create_device(&funky_class);
	let seat = SeatHandle::stub();
	let cases: [(DeviceHandle, &str, Value, Value, Value); 8] = [
		(f.keyboard, "Keyboard.Up", false.into(), true.into(), 961f32.into()),
		(f.keyboard, "Keyboard.Character", '\0'.into(), 'a'.into(), true.into()),
		(funky, "Funky.Int", 0.into(), 1.into(), true.into()),
		(f.gamepad, "Gamepad.LeftTrigger", 0f32.into(), 1f32.into(), true.into()),
		(f.gamepad, "Gamepad.LeftStick", Circle::zero().into(), Circle::new(0.6, 0.8).into(), true.into()),
		(headset, "Headset.Position", Axis3::new(0.0, 1.8, 0.0).into(), Axis3::new(1.0, 1.0, 1.0).into(), true.into()),
		(headset, "Headset.Orientation", Quaternion::from_euler_angles(0.0, 0.0, 0.0).into(), Quaternion::from_euler_angles(1.0, 1.0, 1.0).into(), true.into()),
		(funky, "Funky.Rgba", RGBA::new(0.0, 0.0, 0.0, 0.0).into(), RGBA::new(1.0, 1.0, 1.0, 1.0).into(), true.into()),
	];
	for (dev, name, default, alt, wrong) in cases {
		let r = TriggerReference::Name(name);
		assert_eq!(f.collector.value(seat, dev, r).unwrap(), default, "{name} default");
		for (records, expected) in [(vec![alt], alt), (vec![default], default), (vec![default, alt], alt), (vec![wrong], alt)] {
			for val in records {
				f.collector.record(seat, dev, r, val, None);
			}
			assert_eq!(f.collector.value(seat, dev, r).unwrap(), expected, "{name}");
		}
	}
}

#[test]
fn opposing_scalar_bindings_follow_the_most_recent_press() {
	let (mut f, mut sink) = Fixture::with_sink();
	let action = sink.sink.create_action(
		&f.collector,
		"Action",
		Types::Float,
		&[
			bind("Keyboard.Up").mapped(ValueMapping::new(Function::Linear, 1f32)),
			bind("Keyboard.Down").mapped(ValueMapping::new(Function::Linear, -1f32)),
		],
		TickPolicy::OnChange,
	);
	let seat = SeatHandle::stub();
	assert_eq!(sink.sink.action_state(seat, action, f.keyboard), Value::Float(0.0));
	for (name, pressed, expected) in [
		("Keyboard.Up", true, 1.0), ("Keyboard.Up", false, 0.0), ("Keyboard.Up", true, 1.0),
		("Keyboard.Down", true, -1.0), ("Keyboard.Down", false, 1.0), ("Keyboard.Up", false, 0.0),
		("Keyboard.Up", true, 1.0), ("Keyboard.Down", true, -1.0), ("Keyboard.Up", false, -1.0),
		("Keyboard.Down", false, 0.0),
	] {
		f.record(name, pressed);
		f.pull_pass(&mut sink);
		assert_eq!(sink.sink.action_state(seat, action, f.keyboard), Value::Float(expected));
	}
}

#[test]
fn directional_bindings_sum_and_normalize_the_active_keys() {
	let (mut f, mut sink) = Fixture::with_sink();
	let action = sink.sink.create_action(
		&f.collector,
		"Action",
		Types::Vector2,
		&[
			bind("Keyboard.Up").mapped(ValueMapping::new(Function::Linear, Axis2::new(0.0, 1.0))),
			bind("Keyboard.Down").mapped(ValueMapping::new(Function::Linear, Axis2::new(0.0, -1.0))),
			bind("Keyboard.Left").mapped(ValueMapping::new(Function::Linear, Axis2::new(-1.0, 0.0))),
			bind("Keyboard.Right").mapped(ValueMapping::new(Function::Linear, Axis2::new(1.0, 0.0))),
		],
		TickPolicy::OnChange,
	);
	let diag = 1.0 / 2f32.sqrt();
	for (records, expected) in [
		([("Keyboard.Up", true), ("Keyboard.Right", true)], Axis2::new(diag, diag)),
		([("Keyboard.Up", false), ("Keyboard.Right", false)], Axis2::zero()),
		([("Keyboard.Left", true), ("Keyboard.Right", true)], Axis2::zero()),
	] {
		for (name, pressed) in records { f.record(name, pressed); }
		f.pull_pass(&mut sink);
		assert_eq!(sink.sink.action_state(SeatHandle::stub(), action, f.keyboard), Value::Vector2(expected));
	}
}

#[test]
fn tick_policies_decide_how_held_values_repeat() {
	for (policy, expected) in [
		(TickPolicy::OnChange, [0, 0, 1, 0, 0, 1, 0, 0]),
		(TickPolicy::WhileActive, [0, 0, 1, 1, 1, 1, 0, 0]),
		(TickPolicy::Always, [0, 0, 1, 1, 1, 1, 1, 1]),
	] {
		let (mut f, mut sink) = Fixture::with_sink();
		sink.action_with("Action", &[bind("Keyboard.Up").mapped(ValueMapping::new(Function::Linear, 1f32))], Types::Float, policy);
		let counts: [usize; 8] = std::array::from_fn(|tick| {
			if tick == 2 { f.record("Keyboard.Up", true); }
			if tick == 5 { f.record("Keyboard.Up", false); }
			sink.count(&mut f.collector)
		});
		assert_eq!(counts, expected, "{policy:?}");
	}
}

#[test]
fn source_events_expose_every_queued_record_until_every_sink_pulled() {
	let (mut f, mut ui) = Fixture::with_sink();
	ui.button("Pointer.LeftButton", TickPolicy::OnChange);
	f.record("Pointer.LeftButton", true);
	f.record("Pointer.Position", Axis2::new(0.5, 0.5));
	let events: Vec<_> = f.collector.source_events().collect();
	assert_eq!(events.len(), 2);
	assert_eq!((events[0].seat_handle, events[0].device_handle), (SeatHandle::stub(), f.mouse));
	assert_eq!(Some(events[0].trigger_handle), f.collector.trigger(TriggerReference::Name("Pointer.LeftButton")));
	assert_eq!((events[0].value, events[1].value), (Value::Bool(true), v2(0.5, 0.5)));
	assert!(events[0].sequence < events[1].sequence);
	f.pull(&mut ui, |_| true);
	assert_eq!(f.collector.source_events().len(), 0);
}

#[test]
fn an_action_reports_the_window_its_input_came_from() {
	let (mut f, mut sink) = Fixture::with_sink();
	sink.button("Keyboard.W", TickPolicy::OnChange);
	let (main, tool) = (Handle::new(), Handle::new());
	for (pressed, win) in [(true, Some(main)), (false, Some(tool)), (true, None)] {
		f.collector.record(SeatHandle::stub(), f.keyboard, TriggerReference::Name("Keyboard.W"), pressed.into(), win);
	}
	let windows: Vec<_> = f.pull(&mut sink, |_| true).iter().map(|a| a.window).collect();
	assert_eq!(windows, [Some(main), Some(tool), None]);
}

#[test]
fn resetting_a_seat_discards_interrupted_input_and_allows_a_new_press_without_a_release() {
	let (mut f, mut sink) = Fixture::with_sink();
	let button = sink.button("Pointer.LeftButton", TickPolicy::OnChange);
	f.record("Pointer.LeftButton", true);
	f.pull(&mut sink, handles(button));
	sink.published();

	f.record("Pointer.Position", Axis2::new(0.5, 0.5));
	f.record_on(SeatHandle::from_index(1), f.mouse, "Pointer.LeftButton", true);
	f.collector.reset_seat(SeatHandle::stub());

	f.record("Pointer.LeftButton", true);
	let resolved = f.pull(&mut sink, handles(button));
	assert_eq!(resolved.len(), 3);
	assert!(resolved[0].phase == ActionPhase::Cancelled && resolved[0].value == Value::Bool(false));
	let mut published = sink.published();
	assert!(published.remove(0).is_cancelled());
	assert_eq!((published[0].seat_handle(), published[1].seat_handle()), (SeatHandle::from_index(1), SeatHandle::stub()));
	assert!(published.iter().all(|e| e.value() == Value::Bool(true)));
	assert_eq!(f.value("Pointer.Position"), Value::Vector2(Axis2::zero()));
}

#[test]
fn a_capturing_sink_keeps_the_same_input_from_reaching_the_next_sink() {
	let (mut f, mut ui, mut game) = Fixture::with_two_sinks();
	let binding = bind("Pointer.Position").triggered_by("Pointer.LeftButton");
	let (panel, shoot) = (ui.action("Action", &[binding], Types::Vector2), game.action("Action", &[binding], Types::Vector2));

	let inside_panel = |r: &ResolvedAction| matches!(r.value, Value::Vector2(p) if p.x < 0.0);
	for x in [-0.5, 0.5, -0.25] {
		f.record("Pointer.Position", Axis2::new(x, 0.0));
		f.record("Pointer.LeftButton", true);
		f.record("Pointer.LeftButton", false);
	}
	let (ui_actions, game_actions) = (f.pull(&mut ui, inside_panel), f.pull_pass(&mut game));
	assert_eq!(ui_actions.iter().map(|r| r.value).collect::<Vec<_>>(), [-0.5, 0.5, -0.25].map(|x| v2(x, 0.0)));
	assert_eq!(game_actions.iter().map(|r| r.value).collect::<Vec<_>>(), [v2(0.5, 0.0)]);
	assert_eq!(ui.published().iter().map(ActionEvent::handle).collect::<Vec<_>>(), [panel, panel, panel]);
	assert_eq!(game.published().iter().map(ActionEvent::handle).collect::<Vec<_>>(), [shoot]);
}

#[test]
fn a_modal_sink_captures_input_no_action_of_its_own_matched() {
	let (mut f, mut modal, mut game) = Fixture::with_two_sinks();
	let close = modal.button("Keyboard.Escape", TickPolicy::OnChange);
	game.button("Pointer.LeftButton", TickPolicy::OnChange);
	f.record("Keyboard.Escape", true);
	f.record("Pointer.LeftButton", true);

	let resolved = f.pull(&mut modal, handles(close));
	modal.sink.capture_pending(&mut f.collector);
	assert_eq!(resolved.len(), 1);
	assert_eq!(resolved[0].handle, Some(close));
	assert!(f.pull_pass(&mut game).is_empty() && game.published().is_empty());
}

#[test]
fn a_repeated_down_record_does_not_start_a_second_interaction() {
	let (mut f, mut game) = Fixture::with_sink();
	game.button("Keyboard.W", TickPolicy::OnChange);
	f.record("Keyboard.W", true);
	f.record("Keyboard.W", true);
	assert_eq!(f.pull_pass(&mut game).len(), 1);
	f.record("Keyboard.W", true);
	assert!(f.pull_pass(&mut game).is_empty());
}

#[test]
fn a_held_value_repeats_after_the_delay_at_the_interval_only_for_actions_that_ask() {
	let (mut f, mut game) = Fixture::with_sink();
	let once = game.button("Keyboard.Down", TickPolicy::OnChange);
	let stepping = game.button("Keyboard.Down", TickPolicy::OnChangeAndRepeat(Repeat::default()));

	f.at(0);
	f.record("Keyboard.Down", true);
	assert_eq!(f.pull_pass(&mut game).len(), 2);
	game.published();

	f.at(499);
	assert!(f.pull_pass(&mut game).is_empty());
	f.at(500);
	let first = f.pull_pass(&mut game);
	assert_eq!(first.len(), 1);
	assert_eq!((first[0].handle, first[0].phase, first[0].value), (Some(stepping), ActionPhase::Repeated, Value::Bool(true)));
	assert!(game.published().iter().all(|e| e.phase() == ActionPhase::Repeated));

	f.at(599);
	assert!(f.pull_pass(&mut game).is_empty());
	f.at(600);
	assert_eq!(repeats(&f.pull_pass(&mut game)).len(), 1);

	// Late tick repeats once; next interval counts from it.
	f.at(1000);
	assert_eq!(repeats(&f.pull_pass(&mut game)).len(), 1);
	f.at(1099);
	assert!(f.pull_pass(&mut game).is_empty());

	// Platform repeat doesn't restart timing.
	f.record("Keyboard.Down", true);
	f.at(1100);
	assert_eq!(repeats(&f.pull_pass(&mut game)).len(), 1);

	f.record("Keyboard.Down", false);
	let released = f.pull_pass(&mut game);
	assert_eq!(released.len(), 2);
	assert!(released.iter().any(|a| a.handle == Some(once)));
	f.at(5000);
	assert!(f.pull_pass(&mut game).is_empty());
}

#[test]
fn an_exponential_repeat_speeds_up_to_its_shortest_interval() {
	let (mut f, mut game) = Fixture::with_sink();
	game.button(
		"Keyboard.Down",
		TickPolicy::OnChangeAndRepeat(Repeat::Exponential(ExponentialRepeat {
			delay: Some(ms(200)),
			first_interval: Some(ms(100)),
			factor: Some(0.5),
			shortest_interval: Some(ms(20)),
		})),
	);
	f.at(0);
	f.record("Keyboard.Down", true);
	f.pull_pass(&mut game);
	assert_eq!(f.repeat_times(&mut game, 450), [200, 300, 350, 375, 395, 415, 435]);
}

#[test]
fn a_device_class_sets_the_timing_an_action_leaves_unset() {
	let (mut f, mut game) = Fixture::with_sink();
	game.button("Keyboard.Down", TickPolicy::OnChangeAndRepeat(Repeat::Constant(ConstantRepeat { delay: None, interval: Some(ms(40)) })));
	f.collector.set_repeat(f.keyboard_class, Some(RepeatTiming { delay: ms(250), interval: ms(1000) }));
	f.at(0);
	f.record("Keyboard.Down", true);
	f.pull_pass(&mut game);
	assert_eq!(f.repeat_times(&mut game, 340), [250, 290, 330]);

	f.collector.set_repeat(f.keyboard_class, Some(RepeatTiming::OFF));
	f.record("Keyboard.Down", false);
	f.pull_pass(&mut game);
	f.record("Keyboard.Down", true);
	f.pull_pass(&mut game);
	f.at(100_000);
	assert!(f.pull_pass(&mut game).is_empty());
}

#[test]
fn a_change_of_value_restarts_the_repeat_delay() {
	let (mut f, mut game) = Fixture::with_sink();
	game.action_with("Action", &[bind("Pointer.Position")], Types::Vector2, TickPolicy::OnChangeAndRepeat(Repeat::default()));
	f.at(0);
	f.record("Pointer.Position", Axis2::new(1.0, 0.0));
	f.pull_pass(&mut game);
	f.at(400);
	f.record("Pointer.Position", Axis2::new(0.0, 1.0));
	f.pull_pass(&mut game);
	f.at(500);
	assert!(repeats(&f.pull_pass(&mut game)).is_empty());
	f.at(900);
	assert_eq!(repeats(&f.pull_pass(&mut game))[0].value, v2(0.0, 1.0));
}

#[test]
fn a_repeat_stays_with_the_sink_that_captured_the_press_and_stops_on_cancel() {
	let (mut f, mut ui, mut game) = Fixture::with_two_sinks();
	let list = ui.button("Keyboard.Down", TickPolicy::OnChangeAndRepeat(Repeat::default()));
	game.button("Keyboard.Down", TickPolicy::OnChangeAndRepeat(Repeat::default()));

	f.at(0);
	f.record("Keyboard.Down", true);
	f.pull(&mut ui, handles(list));
	f.pull_pass(&mut game);

	f.at(500);
	assert_eq!(f.pull_pass(&mut ui).len(), 1);
	assert!(f.pull_pass(&mut game).is_empty());

	ui.sink.cancel_seat(SeatHandle::stub());
	f.at(1000);
	assert!(f.pull_pass(&mut ui).is_empty());
}

#[test]
fn cancelling_a_sinks_action_neutralizes_it_and_requires_a_fresh_press() {
	let (mut f, mut game, mut ui) = Fixture::with_two_sinks();
	let movement = game.button("Keyboard.W", TickPolicy::WhileActive);
	let menu = ui.button("Keyboard.W", TickPolicy::OnChange);

	f.record("Keyboard.W", true);
	assert_eq!(f.pull(&mut game, handles(movement)).len(), 1);
	assert_eq!(f.pull(&mut game, handles(movement)).len(), 1);

	game.sink.cancel_action(SeatHandle::stub(), ActionHandle::from_index(0));
	let published = game.published();
	let last = published.last().unwrap();
	assert!(last.is_cancelled() && last.value() == Value::Bool(false));

	assert!(f.pull(&mut game, handles(movement)).is_empty());
	f.record("Keyboard.W", true);
	assert!(f.pull(&mut game, handles(movement)).is_empty());

	f.record("Keyboard.W", false);
	assert!(f.pull_pass(&mut ui).is_empty());
	f.record("Keyboard.W", true);
	f.pull_pass(&mut game);
	assert_eq!(f.pull(&mut ui, handles(menu)).len(), 1);
}

#[test]
fn cancelling_one_device_leaves_another_device_holding() {
	let (mut f, mut game) = Fixture::with_sink();
	let keys = game.button("Keyboard.W", TickPolicy::WhileActive);
	let click = game.button("Pointer.LeftButton", TickPolicy::WhileActive);
	f.record("Keyboard.W", true);
	f.record("Pointer.LeftButton", true);
	f.pull(&mut game, |_| true);
	game.published();

	game.sink.cancel_device(SeatHandle::stub(), f.keyboard);
	let held = f.pull_pass(&mut game);
	assert!(game.published().iter().any(|e| e.handle() == keys && e.is_cancelled()));
	assert!(held.iter().any(|r| r.handle == Some(click) && r.value == Value::Bool(true)));
	assert!(!held.iter().any(|r| r.handle == Some(keys)));
}

#[test]
fn a_captured_key_does_not_contribute_to_another_sinks_direction() {
	let (mut f, mut ui, mut game) = Fixture::with_two_sinks();
	let typing = ui.button("Keyboard.W", TickPolicy::OnChange);
	game.wd_dir();

	f.record("Keyboard.W", true);
	f.pull(&mut ui, handles(typing));
	f.pull_pass(&mut game);

	f.record("Keyboard.D", true);
	assert_eq!(f.values(&mut game), [v2(1.0, 0.0)]);
}

#[test]
fn impulses_keep_their_order_and_never_repeat_on_later_ticks() {
	let (mut f, mut sink) = Fixture::with_sink();
	sink.action_with("Action", &[bind("Pointer.Scroll")], Types::Float, TickPolicy::Always);
	sink.action_with("Action", &[bind("Keyboard.Character")], Types::Unicode, TickPolicy::WhileActive);

	f.record("Pointer.Scroll", 1.0f32);
	f.record("Keyboard.Character", 'a');
	f.record("Pointer.Scroll", -1.0f32);
	f.record("Keyboard.Character", 'b');

	assert_eq!(f.values(&mut sink), [Value::Float(1.0), Value::Unicode('a'), Value::Float(-1.0), Value::Unicode('b')]);
	assert!(f.pull_pass(&mut sink).is_empty());
}

#[test]
fn a_passed_release_still_ends_its_captured_press_before_the_next_press() {
	let (mut f, mut ui, mut game) = Fixture::with_two_sinks();
	ui.button("Pointer.LeftButton", TickPolicy::OnChange);
	game.button("Pointer.LeftButton", TickPolicy::OnChange);

	f.record("Pointer.LeftButton", true);
	f.pull(&mut ui, |_| true);
	assert!(f.pull_pass(&mut game).is_empty());

	for pressed in [false, true, false] { f.record("Pointer.LeftButton", pressed); }
	assert_eq!(f.values(&mut ui), [Value::Bool(false), Value::Bool(true), Value::Bool(false)]);
	assert_eq!(f.values(&mut game), [Value::Bool(true), Value::Bool(false)]);
}

#[test]
fn capturing_a_press_does_not_take_a_release_captured_by_an_earlier_sink() {
	let (mut f, mut ui, mut game) = Fixture::with_two_sinks();
	ui.button("Pointer.LeftButton", TickPolicy::OnChange);
	game.button("Pointer.LeftButton", TickPolicy::OnChange);
	f.record("Pointer.LeftButton", true);
	f.record("Pointer.LeftButton", false);
	f.pull(&mut ui, |a| a.value == Value::Bool(false));
	assert_eq!(f.pull(&mut game, |_| true).iter().map(|a| a.value).collect::<Vec<_>>(), [Value::Bool(true)]);
}

#[test]
fn a_sink_that_passed_a_press_sees_its_release_after_a_later_sink_captured_it() {
	// The last sink to pull is the first one created, as an application's own sink is.
	let (mut f, mut last, mut first) = Fixture::with_two_sinks();
	let mut after = f.sink();
	for sink in [&mut last, &mut first, &mut after] { sink.button("Keyboard.S", TickPolicy::OnChange); }

	for pressed in [true, false, true, false] {
		f.record("Keyboard.S", pressed);
		assert_eq!(f.values(&mut first), [Value::Bool(pressed)]);
		assert_eq!(f.pull(&mut last, |_| true).iter().map(|a| a.value).collect::<Vec<_>>(), [Value::Bool(pressed)]);
		assert!(f.pull_pass(&mut after).is_empty());
	}
}

#[test]
fn a_key_a_later_sink_captured_still_contributes_to_the_direction_of_the_sink_that_passed_it() {
	let (mut f, mut first, mut last) = Fixture::with_two_sinks();
	first.wd_dir();
	last.button("Keyboard.W", TickPolicy::OnChange);

	f.record("Keyboard.W", true);
	f.pull_pass(&mut first);
	f.pull(&mut last, |_| true);
	f.record("Keyboard.D", true);
	assert_eq!(f.values(&mut first), [Value::Vector2(Axis2::new(1.0, 1.0).normalized())]);
}

#[test]
fn an_earlier_sink_capturing_a_release_leaves_it_to_the_sink_that_captured_the_press() {
	let (mut f, mut first, mut last) = Fixture::with_two_sinks();
	first.button("Keyboard.S", TickPolicy::OnChange);
	last.button("Keyboard.S", TickPolicy::OnChange);

	f.record("Keyboard.S", true);
	f.pull_pass(&mut first);
	f.pull(&mut last, |_| true);
	f.record("Keyboard.S", false);
	f.pull(&mut first, |_| true);
	first.sink.capture_pending(&mut f.collector);
	assert_eq!(f.values(&mut last), [Value::Bool(false)]);
}

#[test]
fn a_later_capture_cannot_change_an_earlier_direction_in_the_same_tick() {
	let (mut f, mut ui, mut game) = Fixture::with_two_sinks();
	ui.button("Keyboard.W", TickPolicy::OnChange);
	game.wd_dir();
	for (name, pressed) in [("Keyboard.D", true), ("Keyboard.W", true), ("Keyboard.D", false), ("Keyboard.W", false), ("Keyboard.W", true)] {
		f.record(name, pressed);
	}
	let presses = std::cell::Cell::new(0);
	f.pull(&mut ui, |a| {
		if a.value == Value::Bool(true) {
			presses.set(presses.get() + 1);
			return presses.get() == 2;
		}
		false
	});
	assert_eq!(
		f.values(&mut game),
		[Axis2::new(1.0, 0.0), Axis2::new(1.0, 1.0).normalized(), Axis2::new(0.0, 1.0), Axis2::zero()].map(Value::Vector2)
	);
}

#[test]
fn cancelling_a_seat_preserves_other_seats_values_for_the_same_action() {
	let (mut f, mut sink) = Fixture::with_sink();
	sink.button("Keyboard.W", TickPolicy::WhileActive);
	let (second, third) = (f.collector.create_device(&f.keyboard_class), f.collector.create_device(&f.keyboard_class));
	let sources = [(SeatHandle::from_index(0), f.keyboard), (SeatHandle::from_index(0), second), (SeatHandle::from_index(1), third)];
	for (seat, dev) in sources { f.record_on(seat, dev, "Keyboard.W", true); }
	f.pull_pass(&mut sink);
	sink.published();

	sink.sink.cancel_seat(SeatHandle::from_index(0));
	sink.sink.cancel_seat(SeatHandle::from_index(0));
	assert_eq!(sink.published().iter().filter(|e| e.is_cancelled()).count(), 2);
	for (seat, dev) in sources {
		assert_eq!(sink.sink.action_state(seat, ActionHandle::from_index(0), dev), Value::Bool(seat == SeatHandle::from_index(1)));
	}
	assert_eq!(f.pull_pass(&mut sink).len(), 1);
	assert_eq!(sink.published()[0].seat_handle(), SeatHandle::from_index(1));
}

#[test]
fn transient_boolean_records_do_not_claim_or_repeat() {
	let mut f = Fixture::new();
	let class = f.collector.register_device_class("Impulse");
	let trigger = f.collector.register_trigger(&class, "Pulse", TriggerDescription::<bool>::default().transient());
	let device = f.collector.create_device(&class);
	let (mut ui, mut game) = (f.sink(), f.sink());
	ui.button("Impulse.Pulse", TickPolicy::Always);
	game.button("Impulse.Pulse", TickPolicy::Always);
	for capture in [true, false] {
		for _ in 0..2 {
			f.collector.record(SeatHandle::stub(), device, TriggerReference::Handle(trigger), Value::Bool(true), None);
		}
		assert_eq!(f.pull(&mut ui, |_| capture).len(), 2);
		assert_eq!(f.pull_pass(&mut game).len(), if capture { 0 } else { 2 });
		assert!(f.pull_pass(&mut ui).is_empty() && f.pull_pass(&mut game).is_empty());
	}
}

#[test]
fn snapshot_bindings_sample_each_press_in_queue_order() {
	let (mut f, mut sink) = Fixture::with_sink();
	let other_mouse = f.collector.create_device(&f.mouse_class);
	sink.action_with(
		"Action",
		&[bind("Pointer.Position").triggered_by("Pointer.LeftButton").trigger_on(TriggerMode::Press)],
		Types::Vector2,
		TickPolicy::Always,
	);
	f.record_on(SeatHandle::stub(), other_mouse, "Pointer.Position", Axis2::new(99.0, 99.0));
	f.record("Pointer.LeftButton", true);
	assert_eq!(sink.count(&mut f.collector), 0);

	for (src, val) in [
		("Pointer.LeftButton", Value::Bool(false)),
		("Pointer.Position", v2(1.0, 2.0)),
		("Pointer.LeftButton", Value::Bool(true)),
		("Pointer.LeftButton", Value::Bool(false)),
		("Pointer.Position", v2(3.0, 4.0)),
		("Pointer.LeftButton", Value::Bool(true)),
		("Pointer.Position", v2(5.0, 6.0)),
		("Pointer.LeftButton", Value::Bool(false)),
	] {
		f.record(src, val);
	}
	f.pull_pass(&mut sink);
	assert_eq!(sink.published().iter().map(ActionEvent::value).collect::<Vec<_>>(), [v2(1.0, 2.0), v2(3.0, 4.0)]);
	assert_eq!(sink.count(&mut f.collector), 0);

	f.record("Pointer.LeftButton", true);
	f.pull_pass(&mut sink);
	assert_eq!(sink.published().iter().map(ActionEvent::value).collect::<Vec<_>>(), [v2(5.0, 6.0)]);

	f.record("Pointer.Position", Axis2::new(7.0, 8.0));
	f.record_on(SeatHandle::from_index(42), f.mouse, "Pointer.LeftButton", true);
	assert_eq!(sink.count(&mut f.collector), 0);
}

#[test]
fn click_phase_selects_the_snapshot_across_ticks() {
	let (mut f, mut sink) = Fixture::with_sink();
	let binding = bind("Pointer.Position").triggered_by("Pointer.LeftButton");
	let release = sink.action_with("Action", &[binding], Types::Vector2, TickPolicy::Always);
	let press = sink.action("Action", &[binding.trigger_on(TriggerMode::Press)], Types::Vector2);

	f.record("Pointer.Position", Axis2::new(1.0, 2.0));
	f.record("Pointer.LeftButton", true);
	let actions = f.pull_pass(&mut sink);
	assert_eq!((actions.len(), actions[0].handle, actions[0].value), (1, Some(press), v2(1.0, 2.0)));
	assert!(f.pull_pass(&mut sink).is_empty());

	f.record("Pointer.Position", Axis2::new(3.0, 4.0));
	f.record("Pointer.LeftButton", false);
	let actions = f.pull_pass(&mut sink);
	assert_eq!((actions.len(), actions[0].handle, actions[0].value), (1, Some(release), v2(3.0, 4.0)));
	assert!(f.pull_pass(&mut sink).is_empty());
}

#[test]
fn drag_events_preserve_queue_order_and_do_not_repeat_when_held() {
	use ActionPhase::{Ended, Started, Updated};
	let (mut f, mut sink) = Fixture::with_sink();
	sink.drag(TickPolicy::Always);
	for (src, val) in [
		("Pointer.Position", v2(1.0, 2.0)),
		("Pointer.LeftButton", Value::Bool(true)),
		("Pointer.LeftButton", Value::Bool(true)),
		("Pointer.Position", v2(3.0, 4.0)),
		("Pointer.LeftButton", Value::Bool(false)),
		("Pointer.LeftButton", Value::Bool(false)),
		("Pointer.LeftButton", Value::Bool(true)),
	] {
		f.record(src, val);
	}
	f.pull_pass(&mut sink);
	assert_eq!(
		sink.published().iter().map(|e| (e.phase(), e.value())).collect::<Vec<_>>(),
		[(Started, v2(1.0, 2.0)), (Updated, v2(3.0, 4.0)), (Ended, v2(3.0, 4.0)), (Started, v2(3.0, 4.0))]
	);
	assert_eq!(sink.count(&mut f.collector), 0);

	sink.sink.cancel_seat(SeatHandle::stub());
	let cancelled = sink.published();
	assert_eq!(cancelled.len(), 1);
	assert!(cancelled[0].is_cancelled() && cancelled[0].value() == v2(3.0, 4.0));
	for pressed in [true, false] { f.record("Pointer.LeftButton", pressed); }
	assert_eq!(sink.count(&mut f.collector), 0);
}

#[test]
fn a_drag_captures_movement_until_release_and_then_allows_other_input() {
	use ActionPhase::{Ended, Started, Updated};
	let (mut f, mut ui, mut game) = Fixture::with_two_sinks();
	let drag = ui.drag(TickPolicy::Always);
	game.drag(TickPolicy::OnChange);
	let game_motion = game.action("Action", &[bind("Pointer.Position")], Types::Vector2);

	f.record("Pointer.Position", Axis2::new(-0.5, 0.0));
	f.record("Pointer.LeftButton", true);
	let actions = f.pull(&mut ui, |a| a.phase == Started);
	assert_eq!((actions.len(), actions[0].phase, actions[0].handle), (1, Started, Some(drag)));
	assert!(f.pull_pass(&mut game).iter().all(|a| a.handle == Some(game_motion)));
	assert!(f.pull_pass(&mut ui).is_empty());

	f.record("Pointer.Position", Axis2::new(0.8, 0.2));
	f.record("Pointer.LeftButton", false);
	let actions = f.pull_pass(&mut ui);
	assert_eq!(actions.iter().map(|a| (a.phase, a.value)).collect::<Vec<_>>(), [(Updated, v2(0.8, 0.2)), (Ended, v2(0.8, 0.2))]);
	assert!(f.pull_pass(&mut game).is_empty());
	assert_eq!(ui.published().iter().map(ActionEvent::phase).collect::<Vec<_>>(), [Started, Updated, Ended]);

	f.record("Pointer.Position", Axis2::new(0.9, 0.3));
	assert!(f.pull_pass(&mut ui).is_empty());
	assert_eq!(f.pull_pass(&mut game)[0].handle, Some(game_motion));
}

#[test]
fn cancelling_a_drag_at_the_origin_does_not_end_or_restart_it() {
	use ActionPhase::{Cancelled, Started};
	let (mut f, mut sink) = Fixture::with_sink();
	sink.drag(TickPolicy::OnChange);
	f.record("Pointer.Position", Axis2::zero());
	f.record("Pointer.LeftButton", true);
	f.pull(&mut sink, |_| true);
	sink.published();

	sink.sink.cancel_action(SeatHandle::stub(), ActionHandle::from_index(0));
	sink.sink.cancel_action(SeatHandle::stub(), ActionHandle::from_index(0));
	let cancelled = sink.published();
	assert_eq!(cancelled.len(), 1);
	assert!(cancelled[0].phase() == Cancelled && cancelled[0].is_cancelled() && cancelled[0].value() == Value::Vector2(Axis2::zero()));

	f.record("Pointer.LeftButton", true);
	f.record("Pointer.Position", Axis2::new(1.0, 2.0));
	f.record("Pointer.LeftButton", false);
	assert!(f.pull_pass(&mut sink).is_empty());
	f.record("Pointer.LeftButton", true);
	assert_eq!(f.phases(&mut sink), [Started]);
}

#[test]
fn drags_require_a_sample_at_press_and_keep_devices_and_seats_separate() {
	use ActionPhase::{Ended, Started, Updated};
	let (mut f, mut sink) = Fixture::with_sink();
	sink.drag(TickPolicy::OnChange);
	let (other, other_seat) = (f.collector.create_device(&f.mouse_class), SeatHandle::from_index(12));
	for (seat, dev) in [(SeatHandle::stub(), other), (other_seat, f.mouse)] {
		f.record_on(seat, dev, "Pointer.Position", Axis2::new(8.0, 9.0));
	}
	f.record("Pointer.LeftButton", true);
	f.record("Pointer.Position", Axis2::new(1.0, 2.0));
	f.record("Pointer.LeftButton", false);
	assert!(f.pull_pass(&mut sink).is_empty());

	let sources = [(SeatHandle::stub(), f.mouse), (SeatHandle::stub(), other), (other_seat, f.mouse)];
	for (seat, dev) in sources { f.record_on(seat, dev, "Pointer.LeftButton", true); }
	assert_eq!(f.phases(&mut sink), [Started; 3]);
	sink.published();

	sink.sink.cancel_device(SeatHandle::stub(), f.mouse);
	assert_eq!(sink.published().len(), 1);
	for (seat, dev) in sources {
		f.record_on(seat, dev, "Pointer.Position", Axis2::new(3.0, 4.0));
		f.record_on(seat, dev, "Pointer.LeftButton", false);
	}
	assert_eq!(f.phases(&mut sink), [Updated, Ended, Updated, Ended]);
}

#[test]
fn reflected_input_identities_reject_zero_and_round_trip_registered_seats() {
	assert!(facet_json::from_str::<SeatHandle>("0").is_err());
	assert!(facet_json::from_str::<DeviceHandle>("0").is_err());
	assert!(facet_json::from_str::<TriggerHandle>("0").is_err());
	let seat = SeatHandle::stub();
	assert_eq!(facet_json::from_str::<SeatHandle>(&facet_json::to_string(&seat).unwrap()).unwrap(), seat);
}

#[test]
fn unknown_seats_cannot_alias_retained_controls() {
	let (mut f, mut sink) = Fixture::with_sink();
	let class = f.collector.register_device_class("Bounds");
	let triggers: Vec<_> = (0..4)
		.map(|i| f.collector.register_trigger(&class, &format!("Key{i}"), TriggerDescription::<bool>::default()))
		.collect();
	let dev = f.collector.create_device(&class);
	f.collector.record(SeatHandle::stub(), dev, TriggerReference::Handle(triggers[0]), Value::Bool(true), None);
	f.pull_pass(&mut sink);
	f.pull_pass(&mut sink);
	assert_eq!(f.collector.value(SeatHandle::stub(), dev, TriggerReference::Handle(triggers[0])), Ok(Value::Bool(true)));
	assert_eq!(f.collector.value(SeatHandle::from_index(1 << 30), dev, TriggerReference::Handle(triggers[0])), Ok(Value::Bool(false)));
}

#[test]
fn repeated_actions_keep_the_registered_identity() {
	let (mut f, mut sink) = Fixture::with_sink();
	let action = sink.sink.create_action(&f.collector, "Action", Types::Boolean, &[bind("Keyboard.Up")], TickPolicy::WhileActive);
	f.record("Keyboard.Up", true);
	for _ in 0..3 {
		assert_eq!(f.pull_pass(&mut sink).iter().map(|r| r.action).collect::<Vec<_>>(), [action]);
	}
}

#[test]
fn applied_bindings_replace_an_actions_defaults_whether_it_was_declared_before_or_after() {
	for declared_first in [true, false] {
		let (mut f, mut game) = Fixture::with_sink();
		let doc = Bindings::from_json(r#"{ "actions": { "Jump": ["Keyboard.W"] } }"#).unwrap();
		if !declared_first { game.sink.apply(&f.collector, &doc).unwrap(); }
		let jump = game.named("Jump", "Keyboard.Space");
		f.pull_pass(&mut game);
		if declared_first { game.sink.apply(&f.collector, &doc).unwrap(); }

		assert!(f.tap(&mut game, "Keyboard.Space", jump).is_empty());
		assert_eq!(f.tap(&mut game, "Keyboard.W", jump).len(), 2);
	}
}

#[test]
fn bindings_with_an_unknown_trigger_change_nothing() {
	let (mut f, mut game) = Fixture::with_sink();
	let (jump, fire) = (game.named("Jump", "Keyboard.Space"), game.named("Fire", "Keyboard.Up"));
	f.pull_pass(&mut game);

	let doc = Bindings::from_json(r#"{ "actions": { "Fire": ["Keyboard.W"], "Jump": ["Keyboard.Nowhere"] } }"#).unwrap();
	let err = game.sink.apply(&f.collector, &doc).unwrap_err();
	assert!(err.contains("'Jump'") && err.contains("Keyboard.Nowhere"), "{err}");
	assert_eq!(f.tap(&mut game, "Keyboard.Space", jump).len(), 2);
	assert_eq!(f.tap(&mut game, "Keyboard.Up", fire).len(), 2);
}

#[test]
fn reset_restores_an_actions_defaults() {
	let (mut f, mut game) = Fixture::with_sink();
	let jump = game.named("Jump", "Keyboard.Space");
	f.pull_pass(&mut game);
	let w = f.collector.trigger(TriggerReference::Name("Keyboard.W")).unwrap();
	game.sink.rebind(&f.collector, "Jump", &[bind(w)]).unwrap();

	game.sink.reset(&f.collector, "Jump");
	assert!(f.tap(&mut game, "Keyboard.W", jump).is_empty());
	assert_eq!(f.tap(&mut game, "Keyboard.Space", jump).len(), 2);
	assert_eq!(game.sink.bindings(&f.collector), Bindings::default());
}

#[test]
fn rebinding_a_held_action_cancels_its_press() {
	let (mut f, mut game) = Fixture::with_sink();
	let jump = game.named("Jump", "Keyboard.Space");
	f.record("Keyboard.Space", true);
	f.pull_pass(&mut game);
	game.published();

	game.sink.rebind(&f.collector, "Jump", &[bind("Keyboard.W")]).unwrap();
	let events = game.published();
	assert_eq!(events.len(), 1);
	assert!(events[0].handle() == jump && events[0].is_cancelled() && events[0].value() == Value::Bool(false));
}

#[test]
fn saved_bindings_read_back_as_the_same_document() {
	let (mut f, mut game) = Fixture::with_sink();
	game.action("Move", &[bind("Keyboard.Up").mapped(Axis3::new(0.0, 0.0, 1.0).into())], Types::Vector3);
	game.action("Select", &[bind("Pointer.Position").dragged_by("Pointer.LeftButton")], Types::Vector2);
	game.named("Jump", "Keyboard.Space");
	f.pull_pass(&mut game);

	let doc = Bindings::from_json(
		r#"{ "actions": {
			"Jump": [],
			"Move": ["Keyboard.Down", { "source": "Keyboard.W", "value": [0, 0, 1] }],
			"Select": [{ "source": "Pointer.Position", "triggered_by": "Pointer.LeftButton", "on": "drag" }],
			"Crouch": [{ "source": "Keyboard.Space", "on": "toggle" }],
			"Save": [{ "source": "Keyboard.S", "with": ["Keyboard.Shortcut", "Keyboard.Alt"] }],
			"Look": [{ "source": "Pointer.Position", "dead_zone": [0.25, 0.75], "actuation": [0.75, 0.25], "curve": 2.0, "invert": ["y"] }],
			"Jump": [{ "source": "Pointer.Position", "field": [90.0, 45.0] }, { "source": "Pointer.Position", "field": [270.0, 22.5, 10.0] }]
		} }"#,
	)
	.unwrap();
	game.sink.apply(&f.collector, &doc).unwrap();
	let saved = game.sink.bindings(&f.collector);
	assert_eq!(saved, doc);
	assert_eq!(Bindings::from_json(&saved.to_json()).unwrap(), doc);
}

#[test]
fn bindings_documents_reject_unknown_members() {
	for (source, member) in [
		(r#"{ "binds": {} }"#, "'binds'"),
		(r#"{ "actions": { "Jump": [{ "source": "Keyboard.W", "key": "W" }] } }"#, "'key'"),
		(r#"{ "actions": { "Jump": [{ "triggered_by": "Keyboard.W" }] } }"#, "`source`"),
		(r#"{ "actions": { "Jump": [{ "source": "Keyboard.W", "on": "hold" }] } }"#, "`on`"),
		(r#"{ "actions": { "Jump": [{ "source": "Keyboard.W", "value": [1] }] } }"#, "`value`"),
		(r#"{ "actions": { "Save": [{ "source": "Keyboard.S", "with": "Keyboard.Shift" }] } }"#, "`with`"),
		(r#"{ "actions": { "Save": [{ "source": "Keyboard.S", "with": [] }] } }"#, "`with`"),
		(r#"{ "actions": { "Move": [{ "source": "Gamepad.LeftStick", "dead_zone": [0.9, 0.2] }] } }"#, "`dead_zone`"),
		(r#"{ "actions": { "Move": [{ "source": "Gamepad.LeftStick", "dead_zone": 0.2 }] } }"#, "`dead_zone`"),
		(r#"{ "actions": { "Fire": [{ "source": "Gamepad.RightTrigger", "actuation": [0.2, 0.9] }] } }"#, "`actuation`"),
		(r#"{ "actions": { "Move": [{ "source": "Gamepad.LeftStick", "curve": 0 }] } }"#, "`curve`"),
		(r#"{ "actions": { "Move": [{ "source": "Gamepad.LeftStick", "invert": ["z"] }] } }"#, "`invert`"),
		(r#"{ "actions": { "Up": [{ "source": "Gamepad.LeftStick", "field": [90, 0] }] } }"#, "`field`"),
		(r#"{ "actions": { "Up": [{ "source": "Gamepad.LeftStick", "field": [90, 45, 45] }] } }"#, "`field`"),
	] {
		let err = Bindings::from_json(source).unwrap_err();
		assert!(err.contains(member), "{source}: {err}");
	}
}

#[test]
fn a_toggle_press_switches_the_action_and_its_release_changes_nothing() {
	let (mut f, mut sink) = Fixture::with_sink();
	sink.action_with("Crouch", &[bind("Keyboard.Space").toggled()], Types::Boolean, TickPolicy::WhileActive);

	assert_eq!(f.send(&mut sink, "Keyboard.Space", true), [Value::Bool(true)]);
	assert_eq!(f.send(&mut sink, "Keyboard.Space", false), [Value::Bool(true)]);
	assert_eq!(f.send(&mut sink, "Keyboard.Space", true), [Value::Bool(false)]);
	assert!(f.send(&mut sink, "Keyboard.Space", false).is_empty());
}

#[test]
fn cancelling_a_seat_returns_a_toggled_action_to_its_default() {
	let (mut f, mut sink) = Fixture::with_sink();
	sink.action("Crouch", &[bind("Keyboard.Space").toggled()], Types::Boolean);
	f.record("Keyboard.Space", true);
	f.record("Keyboard.Space", false);
	f.pull_pass(&mut sink);
	sink.published();

	sink.sink.cancel_seat(SeatHandle::stub());
	let events = sink.published();
	assert_eq!(events.len(), 1);
	assert!(events[0].is_cancelled() && events[0].value() == Value::Bool(false));
	assert_eq!(f.send(&mut sink, "Keyboard.Space", true), [Value::Bool(true)]);
}

#[test]
fn a_toggle_without_a_button_needs_a_boolean_source() {
	let (mut f, mut sink) = Fixture::with_sink();
	sink.action("Aim", &[bind("Pointer.Position")], Types::Vector2);
	f.pull_pass(&mut sink);
	let doc = Bindings::from_json(r#"{ "actions": { "Aim": [{ "source": "Pointer.Position", "on": "toggle" }] } }"#).unwrap();
	assert!(sink.sink.apply(&f.collector, &doc).unwrap_err().contains("Pointer.Position"));
}

#[test]
fn an_analog_trigger_presses_once_per_pull_and_rearms_below_the_release_point() {
	let (mut f, mut sink) = Fixture::with_sink();
	sink.named("Fire", "Gamepad.RightTrigger");

	assert!(f.sweep(&mut sink, "Gamepad.RightTrigger", &[0.05, 0.3, 0.5, 0.2]).is_empty());
	assert_eq!(f.sweep(&mut sink, "Gamepad.RightTrigger", &[0.6, 0.9, 0.5, 0.7]), [Value::Bool(true)]);
	assert_eq!(f.sweep(&mut sink, "Gamepad.RightTrigger", &[0.4, 0.3, 0.6]), [Value::Bool(false), Value::Bool(true)]);
}

#[test]
fn a_bindings_actuation_wins_over_its_device_classs_which_wins_over_the_default() {
	let (mut f, mut sink) = Fixture::with_sink();
	sink.action("Light", &[bind("Gamepad.LeftTrigger").mapped(ValueMapping::from(false).actuation(Actuation::new(0.2, 0.1).unwrap()))], Types::Boolean);
	sink.named("Fire", "Gamepad.RightTrigger");

	assert!(f.sweep(&mut sink, "Gamepad.RightTrigger", &[0.4]).is_empty());
	f.collector.set_actuation(f.gamepad_class, Some(Actuation::new(0.35, 0.3).unwrap()));
	assert_eq!(f.sweep(&mut sink, "Gamepad.RightTrigger", &[0.4]), [Value::Bool(true)]);
	assert_eq!(f.sweep(&mut sink, "Gamepad.LeftTrigger", &[0.25]), [Value::Bool(true)]);
}

#[test]
fn an_actuation_needs_a_release_point_below_a_press_point_within_zero_to_one() {
	assert_eq!(Actuation::new(0.55, 0.45).map(Actuation::bounds), Ok((0.55, 0.45)));
	for (press, release) in [(0.5, 0.5), (0.4, 0.6), (1.2, 0.5), (0.5, -0.1), (f32::NAN, 0.2), (0.6, f32::NAN)] {
		assert!(Actuation::new(press, release).is_err(), "{press}, {release}");
	}
}

#[test]
fn a_dead_zone_zeroes_small_values_and_rescales_the_rest_to_full() {
	let (mut f, mut sink) = Fixture::with_sink();
	let dz = DeadZone::new(0.2, 0.8).unwrap();
	sink.action("Move", &[bind("Gamepad.LeftStick").mapped(ValueMapping::from(Axis2::zero()).dead_zone(dz))], Types::Vector2);
	sink.action("Fire", &[bind("Gamepad.LeftTrigger").mapped(ValueMapping::from(false).dead_zone(dz))], Types::Boolean);

	assert_eq!(f.send(&mut sink, "Gamepad.LeftStick", Circle::new(0.1, 0.1)), [Axis2::zero().into()]);
	let Value::Vector2(half) = f.send(&mut sink, "Gamepad.LeftStick", Circle::new(0.0, -0.5))[0] else { panic!("vector") };
	assert!(half.x.abs() < 1e-6 && (half.y + 0.5).abs() < 1e-6);
	assert_eq!(f.send(&mut sink, "Gamepad.LeftStick", Circle::new(0.9, 0.0)), [Axis2::new(1.0, 0.0).into()]);
	assert!(f.send(&mut sink, "Gamepad.LeftTrigger", 0.15f32).is_empty());
	assert_eq!(f.send(&mut sink, "Gamepad.LeftTrigger", 0.54f32), [Value::Bool(true)]);
}

#[test]
fn a_response_curve_raises_the_magnitude_after_the_dead_zone_and_inversion_flips_its_axes() {
	let (mut f, mut sink) = Fixture::with_sink();
	let look = ValueMapping::from(Axis2::zero()).dead_zone(DeadZone::new(0.2, 1.0).unwrap()).response_curve(2.0).invert(Invert { x: false, y: true });
	sink.action("Look", &[bind("Gamepad.RightStick").mapped(look)], Types::Vector2);
	sink.action("Throttle", &[bind("Gamepad.LeftTrigger").mapped(ValueMapping::from(0f32).response_curve(0.5))], Types::Float);

	let Value::Vector2(look) = f.send(&mut sink, "Gamepad.RightStick", Circle::new(0.0, 0.6))[0] else { panic!("vector") };
	assert!(look.x.abs() < 1e-6 && (look.y + 0.25).abs() < 1e-6);
	let Value::Float(throttle) = f.send(&mut sink, "Gamepad.LeftTrigger", 0.25f32)[0] else { panic!("float") };
	assert!((throttle - 0.5).abs() < 1e-6);
}

#[test]
fn bounded_actions_convert_as_their_vectors_do_and_stay_within_length_one() {
	let (mut f, mut sink) = Fixture::with_sink();
	sink.action("Aim", &[bind("Pointer.Position")], Types::Circle);
	sink.action("Fly", &[bind("Keyboard.Up").mapped(Axis3::new(0.0, 1.0, 0.0).into()), bind("Keyboard.Right").mapped(Sphere::new(1.0, 0.0, 0.0).into())], Types::Sphere);
	sink.action("Look", &[bind("Gamepad.RightStick").mapped(ValueMapping::new(Function::Sphere, Axis3::new(1.0, 1.0, 1.0)))], Types::Vector3);

	assert_eq!(f.send(&mut sink, "Pointer.Position", Axis2::new(3.0, 4.0)), [Value::Circle(Circle::new(0.6, 0.8))]);
	assert_eq!(f.send(&mut sink, "Pointer.Position", Axis2::new(0.25, -0.5)), [Value::Circle(Circle::new(0.25, -0.5))]);
	assert_eq!(f.send(&mut sink, "Keyboard.Up", true), [Value::Sphere(Sphere::new(0.0, 1.0, 0.0))]);

	let [Value::Sphere(fly)] = f.send(&mut sink, "Keyboard.Right", true)[..] else { panic!("sphere") };
	let diag = 1.0 / 2f32.sqrt();
	assert!((fly.x() - diag).abs() < 1e-6 && (fly.y() - diag).abs() < 1e-6 && fly.z() == 0.0);

	let [Value::Vector3(look)] = f.send(&mut sink, "Gamepad.RightStick", Circle::new(0.5, 0.0))[..] else { panic!("vector") };
	assert!((look.x - 1.0).abs() < 1e-6 && look.y.abs() < 1e-6 && look.z.abs() < 1e-6);
}

#[test]
fn a_quaternion_action_follows_its_quaternion_trigger_unchanged() {
	let (mut f, mut sink) = Fixture::with_sink();
	let headset_class = register_headset(&mut f.collector);
	let headset = f.collector.create_device(&headset_class);
	sink.action("View", &[bind("Headset.Orientation")], Types::Quaternion);

	let turned = Quaternion::from_euler_angles(0.2, -0.4, 0.1);
	f.record_on(SeatHandle::stub(), headset, "Headset.Orientation", turned);
	let resolved = f.values(&mut sink);
	assert_eq!(resolved, [Value::Quaternion(turned)]);
	let extracted: Quaternion = resolved[0].extract();
	assert_eq!(extracted, turned);
}

#[test]
fn a_device_class_dead_zone_and_curve_apply_where_a_binding_sets_none() {
	let (mut f, mut sink) = Fixture::with_sink();
	f.collector.set_vector_dead_zone(f.gamepad_class, Some(DeadZone::new(0.3, 1.0).unwrap()));
	f.collector.set_response_curve(f.gamepad_class, Some(2.0));
	let own = ValueMapping::from(Axis2::zero()).dead_zone(DeadZone::OFF).response_curve(1.0);
	sink.action("Move", &[bind("Gamepad.LeftStick")], Types::Vector2);
	sink.action("Look", &[bind("Gamepad.RightStick").mapped(own)], Types::Vector2);

	for (stick, expected) in [("Gamepad.LeftStick", [0.0, 0.25]), ("Gamepad.RightStick", [0.2, 0.65])] {
		for (val, exp) in [0.2, 0.65].into_iter().zip(expected) {
			let [Value::Vector2(r)] = f.send(&mut sink, stick, Circle::new(val, 0.0))[..] else { panic!("{stick}") };
			assert!((r.x - exp).abs() < 1e-6 && r.y == 0.0, "{stick} at {val}: {r:?}");
		}
	}
}

#[test]
fn a_device_class_keeps_its_triggers_dead_zone_apart_from_its_sticks() {
	let (mut f, mut sink) = Fixture::with_sink();
	sink.action("Throttle", &[bind("Gamepad.RightTrigger")], Types::Float);
	sink.action("Walk", &[bind("Gamepad.LeftStick")], Types::Vector2);

	f.collector.set_vector_dead_zone(f.gamepad_class, Some(DeadZone::new(0.15, 1.0).unwrap()));
	assert_eq!(f.send(&mut sink, "Gamepad.RightTrigger", 0.1f32), [Value::Float(0.1)]);
	assert_eq!(f.send(&mut sink, "Gamepad.LeftStick", Circle::new(0.03, -0.02)), [Axis2::zero().into()]);

	f.collector.set_float_dead_zone(f.gamepad_class, Some(DeadZone::new(0.2, 1.0).unwrap()));
	assert_eq!(f.send(&mut sink, "Gamepad.RightTrigger", 0.15f32), [Value::Float(0.0)]);
}

#[test]
fn four_angular_fields_turn_a_stick_into_four_directions() {
	let (mut f, mut sink) = Fixture::with_sink();
	let dirs = stick_directions(&mut sink, 0.0);
	let (right, up, left, down) = (0, 1, 2, 3);

	assert!(point(&mut f, &mut sink, dirs, 0.0, 0.5).is_empty());
	assert_eq!(point(&mut f, &mut sink, dirs, 0.1, 0.9), [(up, true)]);
	assert!(point(&mut f, &mut sink, dirs, 0.0, 1.0).is_empty());
	assert_eq!(point(&mut f, &mut sink, dirs, -0.9, 0.3), [(up, false), (left, true)]);
	assert_eq!(point(&mut f, &mut sink, dirs, 0.0, 0.0), [(left, false)]);
	assert_eq!(point(&mut f, &mut sink, dirs, 0.2, -0.8), [(down, true)]);
	assert_eq!(point(&mut f, &mut sink, dirs, 0.4, 0.0), [(down, false)]);
	assert!(point(&mut f, &mut sink, dirs, 0.7, 0.7).is_empty());
	assert_eq!(point(&mut f, &mut sink, dirs, 0.9, 0.0), [(right, true)]);
}

#[test]
fn an_angular_margin_keeps_a_stick_on_a_border_from_switching_fields_back_and_forth() {
	let (mut f, mut sink) = Fixture::with_sink();
	let dirs = stick_directions(&mut sink, 10.0);
	let (right, up) = (0, 1);
	let mut turn = |deg: f32| {
		let rad = deg.to_radians();
		point(&mut f, &mut sink, dirs, rad.cos(), rad.sin())
	};

	assert!(turn(50.0).is_empty());
	assert_eq!(turn(56.0), [(up, true)]);
	assert!(turn(46.0).is_empty());
	assert_eq!(turn(40.0), [(up, false)]);
	assert!(turn(46.0).is_empty());
	assert_eq!(turn(33.0), [(right, true)]);
}

#[test]
fn an_angular_field_needs_a_half_width_up_to_180_and_a_margin_of_zero_or_more() {
	assert_eq!(AngularField::new(-90.0, 45.0).map(AngularField::bounds), Ok((270.0, 45.0, 0.0)));
	assert!(AngularField::new(0.0, 180.0).is_ok());
	for (c, hw) in [(0.0, 0.0), (0.0, 181.0), (f32::NAN, 45.0), (0.0, f32::NAN)] {
		assert!(AngularField::new(c, hw).is_err(), "{c}, {hw}");
	}
	let field = AngularField::new(0.0, 45.0).unwrap();
	assert!(field.margin(44.0).is_ok());
	for m in [-1.0, 45.0, f32::NAN] {
		assert!(field.margin(m).is_err(), "{m}");
	}
}

const DOWN: Value = Value::Bool(true);
const UP: Value = Value::Bool(false);

#[test]
fn a_combination_keeps_its_key_from_plain_bindings_until_release_even_when_the_modifier_goes_first() {
	let (mut f, mut game) = Fixture::with_sink();
	let fly = game.fly();
	let save = game.action("Save", &[save()], Types::Boolean);

	assert_eq!(f.play(&mut game, &[("Keyboard.Shortcut", true), ("Keyboard.S", true)]), [(save, DOWN)]);
	assert!(f.play(&mut game, &[("Keyboard.Shortcut", false)]).is_empty());
	assert!(f.play(&mut game, &[]).is_empty());
	assert_eq!(f.play(&mut game, &[("Keyboard.S", false)]), [(save, UP)]);
	assert_eq!(f.play(&mut game, &[("Keyboard.S", true)]), [(fly, Value::Float(-1.0))]);
}

#[test]
fn a_combination_resolves_the_same_when_every_event_arrives_in_one_tick() {
	let (mut f, mut game) = Fixture::with_sink();
	let fly = game.fly();
	let save = game.action("Save", &[save()], Types::Boolean);
	let resolved = f.play(
		&mut game,
		&[
			("Keyboard.Shortcut", true),
			("Keyboard.S", true),
			("Keyboard.Shortcut", false),
			("Keyboard.S", false),
			("Keyboard.S", true),
		],
	);
	assert_eq!(resolved, [(save, DOWN), (save, UP), (fly, Value::Float(-1.0))]);
}

#[test]
fn a_key_already_down_when_the_modifier_goes_down_keeps_its_plain_binding() {
	let (mut f, mut game) = Fixture::with_sink();
	let fly = game.fly();
	game.action("Save", &[save()], Types::Boolean);

	assert_eq!(f.play(&mut game, &[("Keyboard.S", true)]), [(fly, Value::Float(-1.0))]);
	assert_eq!(f.play(&mut game, &[("Keyboard.Shortcut", true)]), [(fly, Value::Float(-1.0))]);
	assert_eq!(f.play(&mut game, &[("Keyboard.S", true)]), [(fly, Value::Float(-1.0))], "a key repeat");
	assert_eq!(f.play(&mut game, &[("Keyboard.S", false)]), [(fly, Value::Float(0.0))]);
}

#[test]
fn a_claimed_key_adds_nothing_to_the_values_other_keys_drive() {
	let (mut f, mut game) = Fixture::with_sink();
	let turn = game.wd_dir();
	game.action("Close", &[bind("Keyboard.W").with("Keyboard.Shortcut")], Types::Boolean);

	f.play(&mut game, &[("Keyboard.Shortcut", true), ("Keyboard.W", true)]);
	assert_eq!(f.play(&mut game, &[("Keyboard.D", true)]), [(turn, v2(1.0, 0.0))]);
}

#[test]
fn a_combinations_direction_only_counts_while_its_modifiers_started_it() {
	let (mut f, mut game) = Fixture::with_sink();
	let nudge = game.action(
		"Nudge",
		&[
			bind("Keyboard.W").with("Keyboard.Alt").mapped(Axis2::new(0.0, 1.0).into()),
			bind("Keyboard.D").mapped(Axis2::new(1.0, 0.0).into()),
		],
		Types::Vector2,
	);
	assert!(f.play(&mut game, &[("Keyboard.W", true)]).is_empty());
	assert_eq!(f.play(&mut game, &[("Keyboard.D", true)]), [(nudge, v2(1.0, 0.0))]);
}

#[test]
fn the_combination_with_the_most_held_modifiers_wins_and_leaves_modifiers_to_their_own_bindings() {
	let (mut f, mut game) = Fixture::with_sink();
	// The shorter combination comes first, so declaration order can't decide.
	let undo = game.action("Undo", &[bind("Keyboard.Z").with("Keyboard.Shortcut")], Types::Boolean);
	let redo = game.action("Redo", &[bind("Keyboard.Z").with("Keyboard.Shift").with("Keyboard.Shortcut")], Types::Boolean);
	let sneak = game.named("Sneak", "Keyboard.Shift");

	f.play(&mut game, &[("Keyboard.Shortcut", true)]);
	assert_eq!(f.play(&mut game, &[("Keyboard.Z", true), ("Keyboard.Z", false)]), [(undo, DOWN), (undo, UP)]);
	assert_eq!(f.play(&mut game, &[("Keyboard.Shift", true)]), [(sneak, DOWN)]);
	assert_eq!(f.play(&mut game, &[("Keyboard.Z", true), ("Keyboard.Z", false)]), [(redo, DOWN), (redo, UP)]);
	assert_eq!(f.play(&mut game, &[("Keyboard.Shift", false)]), [(sneak, UP)]);
}

#[test]
fn a_tie_goes_to_the_first_declared_and_other_held_controls_do_not_prevent_a_match() {
	let (mut f, mut game) = Fixture::with_sink();
	let first = game.action("First", &[bind("Keyboard.Z").with("Keyboard.Shift")], Types::Boolean);
	game.action("Second", &[bind("Keyboard.Z").with("Keyboard.Alt")], Types::Boolean);
	let twin = game.action("Twin", &[bind("Keyboard.Z").with("Keyboard.Shift")], Types::Boolean);

	let held = [("Keyboard.Alt", true), ("Keyboard.Shift", true), ("Keyboard.W", true), ("Keyboard.Z", true)];
	assert_eq!(f.play(&mut game, &held), [(first, DOWN), (twin, DOWN)]);
}

#[test]
fn a_held_combination_repeats_until_its_key_is_released() {
	let (mut f, mut game) = Fixture::with_sink();
	game.action_with("Undo", &[save()], Types::Boolean, TickPolicy::OnChangeAndRepeat(Repeat::default()));
	f.at(0);
	f.play(&mut game, &[("Keyboard.Shortcut", true), ("Keyboard.S", true), ("Keyboard.Shortcut", false)]);
	f.at(500);
	assert_eq!(repeats(&f.pull_pass(&mut game)).len(), 1);
	f.play(&mut game, &[("Keyboard.S", false)]);
	f.at(1000);
	assert!(f.pull_pass(&mut game).is_empty());
}

#[test]
fn a_combination_starts_a_drag_or_a_click_on_its_button_and_the_plain_one_stays_out() {
	let (mut f, mut game) = Fixture::with_sink();
	let position = bind("Pointer.Position");
	let pan = game.action("Pan", &[position.dragged_by("Pointer.LeftButton").with("Pointer.RightButton")], Types::Vector2);
	let select = game.action("Select", &[position.dragged_by("Pointer.LeftButton")], Types::Vector2);
	let click = game.action("Click", &[position.triggered_by("Pointer.LeftButton")], Types::Vector2);
	f.record("Pointer.Position", Axis2::new(0.5, 0.0));

	let at = v2(0.5, 0.0);
	let press = [("Pointer.LeftButton", true), ("Pointer.LeftButton", false)];
	assert_eq!(f.play(&mut game, &press), [(select, at), (select, at), (click, at)]);
	f.play(&mut game, &[("Pointer.RightButton", true)]);
	assert_eq!(f.play(&mut game, &press), [(pan, at), (pan, at)]);
}

#[test]
fn a_captured_combination_hides_its_key_from_later_sinks_and_a_passed_one_does_not() {
	for captures in [true, false] {
		let (mut f, mut tool, mut game) = Fixture::with_two_sinks();
		tool.action("Save", &[save()], Types::Boolean);
		game.button("Keyboard.S", TickPolicy::OnChange);

		f.record("Keyboard.Shortcut", true);
		f.record("Keyboard.S", true);
		f.pull(&mut tool, |_| captures);
		assert_eq!(f.values(&mut game), if captures { vec![] } else { vec![DOWN] });

		f.record("Keyboard.Shortcut", false);
		f.record("Keyboard.S", false);
		f.pull_pass(&mut tool);
		assert_eq!(f.values(&mut game), if captures { vec![] } else { vec![UP] });
	}
}

#[test]
fn a_modifier_an_earlier_sink_captured_does_not_count_as_held() {
	let (mut f, mut tool, mut game) = Fixture::with_two_sinks();
	tool.button("Keyboard.Shortcut", TickPolicy::OnChange);
	let fly = game.fly();
	game.action("Save", &[save()], Types::Boolean);

	f.record("Keyboard.Shortcut", true);
	f.pull(&mut tool, |_| true);
	f.pull_pass(&mut game);
	f.record("Keyboard.S", true);
	f.pull_pass(&mut tool);
	assert_eq!(f.play(&mut game, &[]), [(fly, Value::Float(-1.0))]);
}

#[test]
fn rebinding_or_cancelling_a_held_combination_ends_it_and_leaves_its_key_claimed_until_release() {
	for rebinds in [true, false] {
		let (mut f, mut game) = Fixture::with_sink();
		let fly = game.fly();
		game.action("Save", &[save()], Types::Boolean);
		f.play(&mut game, &[("Keyboard.Shortcut", true), ("Keyboard.S", true)]);
		game.published();

		if rebinds {
			game.sink.rebind(&f.collector, "Save", &[bind("Keyboard.S")]).unwrap();
		} else {
			game.sink.cancel_seat(SeatHandle::stub());
		}
		assert!(matches!(&*game.published(), [event] if event.is_cancelled() && event.value() == UP));
		f.record("Keyboard.W", true);
		assert_eq!(f.play(&mut game, &[]), [(fly, Value::Float(1.0))]);
		f.play(&mut game, &[("Keyboard.W", false), ("Keyboard.Shortcut", false), ("Keyboard.S", false)]);
		assert!(f.play(&mut game, &[("Keyboard.S", true)]).contains(&(fly, Value::Float(-1.0))));
	}
}

#[test]
fn a_key_whose_release_was_lost_is_free_again_on_its_next_press() {
	let (mut f, mut game) = Fixture::with_sink();
	let fly = game.fly();
	game.action("Save", &[save()], Types::Boolean);
	f.play(&mut game, &[("Keyboard.Shortcut", true), ("Keyboard.S", true)]);

	f.collector.reset_seat(SeatHandle::stub());
	f.play(&mut game, &[]);
	assert_eq!(f.play(&mut game, &[("Keyboard.S", true)]), [(fly, Value::Float(-1.0))]);
}

#[test]
fn applied_combinations_replace_an_actions_bindings() {
	let (mut f, mut game) = Fixture::with_sink();
	let save = game.named("Save", "Keyboard.S");
	let doc = Bindings::from_json(r#"{ "actions": { "Save": [{ "source": "Keyboard.W", "with": ["Keyboard.Alt"] }] } }"#).unwrap();
	game.sink.apply(&f.collector, &doc).unwrap();
	assert!(f.play(&mut game, &[("Keyboard.S", true), ("Keyboard.W", true), ("Keyboard.W", false)]).is_empty());
	assert_eq!(f.play(&mut game, &[("Keyboard.Alt", true), ("Keyboard.W", true)]), [(save, DOWN)]);
}

#[test]
fn a_combination_needs_distinct_held_boolean_controls_of_one_device_class() {
	let (f, mut game) = Fixture::with_sink();
	for (binding, name) in [
		(save().with("Keyboard.Nowhere"), "Keyboard.Nowhere"),
		(save().with("Keyboard.S"), "Keyboard.S"),
		(save().with("Keyboard.Shortcut"), "Keyboard.Shortcut"),
		(save().with("Pointer.LeftButton"), "Pointer.LeftButton"),
		(bind("Pointer.Scroll").with("Pointer.LeftButton"), "Pointer.Scroll"),
		(bind("Gamepad.A").with("Gamepad.LeftTrigger"), "Gamepad.LeftTrigger"),
	] {
		let error = game.sink.rebind(&f.collector, "Save", &[binding]).unwrap_err();
		assert!(error.contains(name), "{error}");
	}
}

#[test]
fn a_sink_that_captures_a_press_captures_the_text_it_types_until_its_release() {
	let (mut f, mut shortcuts, mut field) = Fixture::with_two_sinks();
	let open = shortcuts.action_with("Open", &[bind("Keyboard.W")], Types::Boolean, TickPolicy::OnChange);
	field.action_with("Type", &[bind("Keyboard.Character")], Types::Unicode, TickPolicy::OnChange);
	let typed = |f: &mut Fixture, character, key: Option<&'static str>| {
		let name = TriggerReference::Name;
		f.collector.record_text(SeatHandle::stub(), f.keyboard, name("Keyboard.Character"), character, key.map(name), None);
	};

	f.record("Keyboard.W", true);
	typed(&mut f, 'w', Some("Keyboard.W"));
	typed(&mut f, '/', None);
	f.pull(&mut shortcuts, handles(open));
	assert_eq!(f.values(&mut field), [Value::Unicode('/')], "text of another key isn't captured");

	// A key repeat types again on a later tick.
	typed(&mut f, 'w', Some("Keyboard.W"));
	f.pull_pass(&mut shortcuts);
	assert!(f.values(&mut field).is_empty());

	f.record("Keyboard.W", false);
	f.pull_pass(&mut shortcuts);
	f.pull_pass(&mut field);
	f.record("Keyboard.W", true);
	typed(&mut f, 'w', Some("Keyboard.W"));
	f.pull_pass(&mut shortcuts);
	let text = f.pull_pass(&mut field);
	assert_eq!(text.iter().map(|a| a.value).collect::<Vec<_>>(), [Value::Unicode('w')], "a press nothing captured types");
}

#[test]
fn an_action_names_one_press_for_a_key_and_its_text() {
	let (mut f, mut sink) = Fixture::with_sink();
	sink.action_with("Key", &[bind("Keyboard.W")], Types::Boolean, TickPolicy::OnChange);
	sink.action_with("Text", &[bind("Keyboard.Character")], Types::Unicode, TickPolicy::OnChange);
	let mut press = || {
		f.record("Keyboard.W", true);
		let key = Some(TriggerReference::Name("Keyboard.W"));
		f.collector.record_text(SeatHandle::stub(), f.keyboard, TriggerReference::Name("Keyboard.Character"), 'w', key, None);
		f.record("Keyboard.W", false);
		let presses: Vec<_> = f.pull_pass(&mut sink).into_iter().map(|a| a.press.unwrap()).collect();
		assert_eq!(presses.len(), 3);
		assert!(presses.iter().all(|press| *press == presses[0]));
		presses[0]
	};
	assert_ne!(press(), press());
}

#[test]
fn a_binding_mapped_to_a_character_presses_a_boolean_action_each_time_its_typed() {
	let (mut f, mut sink) = Fixture::with_sink();
	let doc = r#"{ "actions": { "Search": [{ "source": "Keyboard.Character", "value": "?" }] } }"#;
	sink.action_with("Search", &[bind("Keyboard.Character").mapped('/'.into())], Types::Boolean, TickPolicy::OnChange);
	for character in ['a', '/', '/', '?'] { f.record("Keyboard.Character", character); }
	assert_eq!(f.values(&mut sink), [Value::Bool(true); 2]);

	// A player can choose another character, which saves and loads.
	let bindings = Bindings::from_json(doc).unwrap();
	assert_eq!(Bindings::from_json(&bindings.to_json()).unwrap(), bindings);
	sink.sink.apply(&f.collector, &bindings).unwrap();
	for character in ['/', '?'] { f.record("Keyboard.Character", character); }
	assert_eq!(f.values(&mut sink), [Value::Bool(true)]);
}
