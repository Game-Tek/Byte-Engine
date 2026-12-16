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
	},
	input::{
		Action, ActionBindingDescription, ActionEvent, ActionHandle, ActionPhase, Actuation, AngularField, Axis2, Axis3,
		Bindings, Capture, Circle, ConstantRepeat, DeadZone, DeviceHandle, ExponentialRepeat, Function, InputCollector,
		InputSink, Invert, Repeat, RepeatTiming, ResolvedAction, SeatHandle, Sphere, TickPolicy, TriggerMode, TriggerReference,
		Types, Value, ValueMapping,
		devices::device::DeviceClassHandle,
		mapping::trigger::TriggerDescription,
		utils::{register_gamepad_device_class, register_keyboard_device_class, register_pointer_device_class},
	},
};

/// The `Fixture` struct runs sinks over one shared collector with a mouse and a keyboard.
struct Fixture {
	collector: InputCollector,
	mouse: DeviceHandle,
	mouse_class: DeviceClassHandle,
	keyboard: DeviceHandle,
	keyboard_class: DeviceClassHandle,
}

/// The `Sink` struct is one consumer: its action factory, sink, and published events.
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
		let mouse = collector.create_device(&mouse_class);
		let keyboard = collector.create_device(&keyboard_class);

		Self {
			collector,
			mouse,
			mouse_class,
			keyboard,
			keyboard_class,
		}
	}

	/// Adds one sink, in the order the application will pull them.
	fn sink(&mut self) -> Sink {
		let actions = crate::core::standalone::factory();
		let channel = crate::core::standalone::channel();
		let events = channel.listener();
		let sink = InputSink::new(self.collector.add_sink(), channel).with_declarations(actions.listener());

		Sink { actions, sink, events }
	}

	fn record(&mut self, name: &'static str, value: impl Into<Value>) {
		let device = if name.starts_with("Pointer.") {
			self.mouse
		} else {
			self.keyboard
		};
		self.collector
			.record(SeatHandle::stub(), device, TriggerReference::Name(name), value.into(), None);
	}

	/// Sets the time of the next pulls, in milliseconds since the start.
	fn at(&mut self, milliseconds: u64) {
		self.collector.set_time(Duration::from_millis(milliseconds));
	}

	fn value(&self, name: &'static str) -> Value {
		let device = if name.starts_with("Pointer.") {
			self.mouse
		} else {
			self.keyboard
		};
		self.collector
			.value(SeatHandle::stub(), device, TriggerReference::Name(name))
			.expect("registered trigger")
	}

	/// Pulls one sink and returns the actions it resolved this tick.
	///
	/// `capture` decides which actions the consumer handles, as an application's
	/// hit-testing or focus logic would.
	fn pull(&mut self, sink: &mut Sink, capture: impl Fn(&ResolvedAction) -> bool) -> Vec<ResolvedAction> {
		let mut resolved = Vec::new();
		sink.sink.pull(&mut self.collector, |action| {
			resolved.push(*action);
			Capture::when(capture(action))
		});

		resolved
	}
}

impl Sink {
	fn button(&mut self, trigger: &'static str, policy: TickPolicy) -> Handle {
		self.actions
			.create(Action::new("Action", &[ActionBindingDescription::new(trigger)], Types::Boolean).tick_policy(policy))
	}

	fn published(&mut self) -> Vec<ActionEvent> {
		self.events.to_vec()
	}

	/// Pulls with nothing captured and returns how many events were published.
	fn count(&mut self, collector: &mut InputCollector) -> usize {
		self.sink.pull(collector, |_| Capture::Passed);
		self.published().len()
	}
}

fn pass(_: &ResolvedAction) -> bool {
	false
}

fn handles(action: Handle) -> impl Fn(&ResolvedAction) -> bool {
	move |resolved: &ResolvedAction| resolved.handle == Some(action)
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

#[test]
fn trigger_queries_reject_unknown_handles_and_malformed_paths() {
	let fixture = Fixture::new();
	for reference in [
		TriggerReference::Handle(crate::input::TriggerHandle::from_index(i32::MAX as u32)),
		TriggerReference::Name(""),
		TriggerReference::Name("Keyboard"),
		TriggerReference::Name("Keyboard."),
		TriggerReference::Name("Keyboard.Unknown.Up"),
		TriggerReference::Name("Unknown.Up"),
	] {
		assert!(
			fixture
				.collector
				.value(SeatHandle::stub(), fixture.keyboard, reference)
				.is_err()
		);
		assert!(fixture.collector.trigger(reference).is_none());
	}
	assert_eq!(fixture.value("Keyboard.Up"), Value::Bool(false));
}

#[test]
fn every_trigger_type_retains_its_last_value_and_rejects_other_types() {
	let mut fixture = Fixture::new();
	let headset_class = register_headset(&mut fixture.collector);
	let funky_class = register_funky(&mut fixture.collector);
	let gamepad_class = register_gamepad_device_class(&mut fixture.collector);
	let headset = fixture.collector.create_device(&headset_class);
	let funky = fixture.collector.create_device(&funky_class);
	let gamepad = fixture.collector.create_device(&gamepad_class);
	let seat = SeatHandle::stub();
	let cases: [(DeviceHandle, &str, Value, Value, Value); 8] = [
		(fixture.keyboard, "Keyboard.Up", false.into(), true.into(), 961f32.into()),
		(fixture.keyboard, "Keyboard.Character", '\0'.into(), 'a'.into(), true.into()),
		(funky, "Funky.Int", 0.into(), 1.into(), true.into()),
		(gamepad, "Gamepad.LeftTrigger", 0f32.into(), 1f32.into(), true.into()),
		(
			gamepad,
			"Gamepad.LeftStick",
			Circle::zero().into(),
			Circle::new(0.6, 0.8).into(),
			true.into(),
		),
		(
			headset,
			"Headset.Position",
			Axis3::new(0.0, 1.8, 0.0).into(),
			Axis3::new(1.0, 1.0, 1.0).into(),
			true.into(),
		),
		(
			headset,
			"Headset.Orientation",
			Quaternion::from_euler_angles(0.0, 0.0, 0.0).into(),
			Quaternion::from_euler_angles(1.0, 1.0, 1.0).into(),
			true.into(),
		),
		(
			funky,
			"Funky.Rgba",
			RGBA::new(0.0, 0.0, 0.0, 0.0).into(),
			RGBA::new(1.0, 1.0, 1.0, 1.0).into(),
			true.into(),
		),
	];
	for (device, name, default, alternate, other_type) in cases {
		let reference = TriggerReference::Name(name);
		let value = |fixture: &Fixture| fixture.collector.value(seat, device, reference).unwrap();
		assert_eq!(value(&fixture), default, "{name} default");
		for (records, expected) in [
			(vec![alternate], alternate),
			(vec![default], default),
			(vec![default, alternate], alternate),
			(vec![other_type], alternate),
		] {
			for record in records {
				fixture.collector.record(seat, device, reference, record, None);
			}
			assert_eq!(value(&fixture), expected, "{name}");
		}
	}
}

#[test]
fn opposing_scalar_bindings_follow_the_most_recent_press() {
	let mut fixture = Fixture::new();
	let mut sink = InputSink::new(fixture.collector.add_sink(), crate::core::standalone::channel());
	let action = sink.create_action(
		&fixture.collector,
		"Action",
		Types::Float,
		&[
			ActionBindingDescription::new("Keyboard.Up").mapped(ValueMapping::new(Function::Linear, 1f32)),
			ActionBindingDescription::new("Keyboard.Down").mapped(ValueMapping::new(Function::Linear, -1f32)),
		],
		TickPolicy::OnChange,
	);
	let seat = SeatHandle::stub();
	assert_eq!(sink.action_state(seat, action, fixture.keyboard), Value::Float(0.0));
	for (name, pressed, expected) in [
		("Keyboard.Up", true, 1.0),
		("Keyboard.Up", false, 0.0),
		("Keyboard.Up", true, 1.0),
		("Keyboard.Down", true, -1.0),
		("Keyboard.Down", false, 1.0),
		("Keyboard.Up", false, 0.0),
		("Keyboard.Up", true, 1.0),
		("Keyboard.Down", true, -1.0),
		("Keyboard.Up", false, -1.0),
		("Keyboard.Down", false, 0.0),
	] {
		fixture.record(name, pressed);
		sink.pull(&mut fixture.collector, |_| Capture::Passed);
		assert_eq!(sink.action_state(seat, action, fixture.keyboard), Value::Float(expected));
	}
}

#[test]
fn directional_bindings_sum_and_normalize_the_active_keys() {
	let mut fixture = Fixture::new();
	let mut sink = InputSink::new(fixture.collector.add_sink(), crate::core::standalone::channel());
	let action = sink.create_action(
		&fixture.collector,
		"Action",
		Types::Vector2,
		&[
			ActionBindingDescription::new("Keyboard.Up").mapped(ValueMapping::new(Function::Linear, Axis2::new(0.0, 1.0))),
			ActionBindingDescription::new("Keyboard.Down").mapped(ValueMapping::new(Function::Linear, Axis2::new(0.0, -1.0))),
			ActionBindingDescription::new("Keyboard.Left").mapped(ValueMapping::new(Function::Linear, Axis2::new(-1.0, 0.0))),
			ActionBindingDescription::new("Keyboard.Right").mapped(ValueMapping::new(Function::Linear, Axis2::new(1.0, 0.0))),
		],
		TickPolicy::OnChange,
	);
	let seat = SeatHandle::stub();
	let diagonal = 1.0 / 2f32.sqrt();
	for (records, expected) in [
		(
			[("Keyboard.Up", true), ("Keyboard.Right", true)],
			Axis2::new(diagonal, diagonal),
		),
		([("Keyboard.Up", false), ("Keyboard.Right", false)], Axis2::zero()),
		([("Keyboard.Left", true), ("Keyboard.Right", true)], Axis2::zero()),
	] {
		for (name, pressed) in records {
			fixture.record(name, pressed);
		}
		sink.pull(&mut fixture.collector, |_| Capture::Passed);
		assert_eq!(sink.action_state(seat, action, fixture.keyboard), Value::Vector2(expected));
	}
}

#[test]
fn tick_policies_decide_how_held_values_repeat() {
	for (policy, expected) in [
		(TickPolicy::OnChange, [0, 0, 1, 0, 0, 1, 0, 0]),
		(TickPolicy::WhileActive, [0, 0, 1, 1, 1, 1, 0, 0]),
		(TickPolicy::Always, [0, 0, 1, 1, 1, 1, 1, 1]),
	] {
		let mut fixture = Fixture::new();
		let mut sink = fixture.sink();
		sink.actions.create(
			Action::new(
				"Action",
				&[ActionBindingDescription::new("Keyboard.Up").mapped(ValueMapping::new(Function::Linear, 1f32))],
				Types::Float,
			)
			.tick_policy(policy),
		);
		let mut counts = [0; 8];
		for (tick, count) in counts.iter_mut().enumerate() {
			if tick == 2 {
				fixture.record("Keyboard.Up", true);
			}
			if tick == 5 {
				fixture.record("Keyboard.Up", false);
			}
			*count = sink.count(&mut fixture.collector);
		}
		assert_eq!(counts, expected, "{policy:?}");
	}
}

#[test]
fn source_events_expose_every_queued_record_until_every_sink_pulled() {
	let mut fixture = Fixture::new();
	let mut ui = fixture.sink();
	ui.button("Pointer.LeftButton", TickPolicy::OnChange);
	fixture.record("Pointer.LeftButton", true);
	fixture.record("Pointer.Position", Axis2::new(0.5, 0.5));
	let events: Vec<_> = fixture.collector.source_events().collect();
	assert_eq!(events.len(), 2);
	assert_eq!(events[0].seat_handle, SeatHandle::stub());
	assert_eq!(events[0].device_handle, fixture.mouse);
	assert_eq!(
		Some(events[0].trigger_handle),
		fixture.collector.trigger(TriggerReference::Name("Pointer.LeftButton"))
	);
	assert_eq!(events[0].value, Value::Bool(true));
	assert_eq!(events[1].value, Value::Vector2(Axis2::new(0.5, 0.5)));
	assert!(events[0].sequence < events[1].sequence);
	// Capturing changes nothing; the samples leave once the last sink pulled past them.
	fixture.pull(&mut ui, |_| true);
	assert_eq!(fixture.collector.source_events().len(), 0);
}

#[test]
fn an_action_reports_the_window_its_input_came_from() {
	let mut fixture = Fixture::new();
	let mut sink = fixture.sink();
	sink.button("Keyboard.W", TickPolicy::OnChange);
	let (main, tool) = (Handle::new(), Handle::new());
	let mut press = |pressed: bool, window| {
		fixture.collector.record(
			SeatHandle::stub(),
			fixture.keyboard,
			TriggerReference::Name("Keyboard.W"),
			pressed.into(),
			window,
		);
	};
	press(true, Some(main));
	press(false, Some(tool));
	press(true, None);
	let windows: Vec<_> = fixture.pull(&mut sink, |_| true).iter().map(|action| action.window).collect();
	assert_eq!(windows, [Some(main), Some(tool), None]);
}

#[test]
fn resetting_a_seat_discards_interrupted_input_and_allows_a_new_press_without_a_release() {
	let mut fixture = Fixture::new();
	let mut sink = fixture.sink();
	let button = sink.button("Pointer.LeftButton", TickPolicy::OnChange);
	fixture.record("Pointer.LeftButton", true);
	fixture.pull(&mut sink, handles(button));
	sink.published();

	// A lost window may never receive this press's release. Its queued motion
	// and retained press must disappear while another seat keeps its input.
	fixture.record("Pointer.Position", Axis2::new(0.5, 0.5));
	fixture.collector.record(
		SeatHandle::from_index(1),
		fixture.mouse,
		TriggerReference::Name("Pointer.LeftButton"),
		true.into(),
		None,
	);
	fixture.collector.reset_seat(SeatHandle::stub());
	sink.sink.cancel_seat(SeatHandle::stub());
	assert!(sink.published()[0].is_cancelled());

	fixture.record("Pointer.LeftButton", true);
	let resolved = fixture.pull(&mut sink, handles(button));
	assert_eq!(resolved.len(), 2);
	let published = sink.published();
	assert_eq!(published[0].seat_handle(), SeatHandle::from_index(1));
	assert_eq!(published[1].seat_handle(), SeatHandle::stub());
	assert!(published.iter().all(|event| event.value() == Value::Bool(true)));
	assert_eq!(fixture.value("Pointer.Position"), Value::Vector2(Axis2::zero()));
}

#[test]
fn a_capturing_sink_keeps_the_same_input_from_reaching_the_next_sink() {
	let mut fixture = Fixture::new();
	let mut ui = fixture.sink();
	let mut game = fixture.sink();
	let binding = ActionBindingDescription::new("Pointer.Position").triggered_by("Pointer.LeftButton");
	let panel = ui.actions.create(Action::new("Action", &[binding], Types::Vector2));
	let shoot = game.actions.create(Action::new("Action", &[binding], Types::Vector2));

	// The UI only handles clicks on its own half of the window.
	let inside_panel = |resolved: &ResolvedAction| matches!(resolved.value, Value::Vector2(position) if position.x < 0.0);
	for x in [-0.5, 0.5, -0.25] {
		fixture.record("Pointer.Position", Axis2::new(x, 0.0));
		fixture.record("Pointer.LeftButton", true);
		fixture.record("Pointer.LeftButton", false);
	}

	let ui_actions = fixture.pull(&mut ui, inside_panel);
	let game_actions = fixture.pull(&mut game, pass);

	// Each click keeps the position it captured, and only the passed one falls through.
	assert_eq!(
		ui_actions.iter().map(|resolved| resolved.value).collect::<Vec<_>>(),
		[-0.5, 0.5, -0.25].map(|x| Value::Vector2(Axis2::new(x, 0.0)))
	);
	assert_eq!(
		game_actions.iter().map(|resolved| resolved.value).collect::<Vec<_>>(),
		[Value::Vector2(Axis2::new(0.5, 0.0))]
	);
	assert_eq!(
		ui.published().iter().map(ActionEvent::handle).collect::<Vec<_>>(),
		[panel, panel, panel]
	);
	assert_eq!(game.published().iter().map(ActionEvent::handle).collect::<Vec<_>>(), [shoot]);
}

#[test]
fn a_modal_sink_captures_input_no_action_of_its_own_matched() {
	let mut fixture = Fixture::new();
	let mut modal = fixture.sink();
	let mut game = fixture.sink();
	let close = modal.button("Keyboard.Escape", TickPolicy::OnChange);
	game.button("Pointer.LeftButton", TickPolicy::OnChange);

	fixture.record("Keyboard.Escape", true);
	fixture.record("Pointer.LeftButton", true);

	let resolved = fixture.pull(&mut modal, handles(close));
	// The modal swallows the click too, although it has no action bound to it.
	modal.sink.capture_pending(&mut fixture.collector);

	assert_eq!(resolved.len(), 1);
	assert_eq!(resolved[0].handle, Some(close));
	assert!(fixture.pull(&mut game, pass).is_empty());
	assert!(game.published().is_empty());
}

#[test]
fn a_repeated_down_record_does_not_start_a_second_interaction() {
	let mut fixture = Fixture::new();
	let mut game = fixture.sink();
	game.button("Keyboard.W", TickPolicy::OnChange);

	fixture.record("Keyboard.W", true);
	fixture.record("Keyboard.W", true);
	assert_eq!(fixture.pull(&mut game, pass).len(), 1);

	// The platform keeps repeating the held key, which is still one hold.
	fixture.record("Keyboard.W", true);
	assert!(fixture.pull(&mut game, pass).is_empty());
}

/// Returns the actions in `resolved` that repeated.
fn repeats(resolved: &[ResolvedAction]) -> Vec<&ResolvedAction> {
	resolved
		.iter()
		.filter(|action| action.phase == ActionPhase::Repeated)
		.collect()
}

#[test]
fn a_held_value_repeats_after_the_delay_at_the_interval_only_for_actions_that_ask() {
	let mut fixture = Fixture::new();
	let mut game = fixture.sink();
	let once = game.button("Keyboard.Down", TickPolicy::OnChange);
	let stepping = game.button("Keyboard.Down", TickPolicy::OnChangeAndRepeat(Repeat::default()));

	fixture.at(0);
	fixture.record("Keyboard.Down", true);
	assert_eq!(fixture.pull(&mut game, pass).len(), 2, "the press reaches both");
	game.published();

	// Without timing of its own, the keyboard class repeats after 0.5 seconds, then every 0.1 seconds.
	fixture.at(499);
	assert!(fixture.pull(&mut game, pass).is_empty());
	fixture.at(500);
	let first = fixture.pull(&mut game, pass);
	assert_eq!(first.len(), 1);
	assert!(
		first[0].handle == Some(stepping) && first[0].phase == ActionPhase::Repeated && first[0].value == Value::Bool(true)
	);
	assert!(game.published().iter().all(|event| event.phase() == ActionPhase::Repeated));
	fixture.at(599);
	assert!(fixture.pull(&mut game, pass).is_empty());
	fixture.at(600);
	assert_eq!(repeats(&fixture.pull(&mut game, pass)).len(), 1);

	// A late tick repeats once, and the next interval counts from it.
	fixture.at(1000);
	assert_eq!(
		repeats(&fixture.pull(&mut game, pass)).len(),
		1,
		"intervals that pass between ticks don't add up"
	);
	fixture.at(1099);
	assert!(fixture.pull(&mut game, pass).is_empty());

	// A platform key repeat is a down on a down control: it changes nothing and doesn't restart the timing.
	fixture.record("Keyboard.Down", true);
	fixture.at(1100);
	assert_eq!(repeats(&fixture.pull(&mut game, pass)).len(), 1);

	fixture.record("Keyboard.Down", false);
	let released = fixture.pull(&mut game, pass);
	assert_eq!(released.len(), 2, "the release reaches both");
	assert!(released.iter().any(|action| action.handle == Some(once)));
	fixture.at(5000);
	assert!(fixture.pull(&mut game, pass).is_empty(), "a released value doesn't repeat");
}

#[test]
fn an_exponential_repeat_speeds_up_to_its_shortest_interval() {
	let mut fixture = Fixture::new();
	let mut game = fixture.sink();
	game.button(
		"Keyboard.Down",
		TickPolicy::OnChangeAndRepeat(Repeat::Exponential(ExponentialRepeat {
			delay: Some(Duration::from_millis(200)),
			first_interval: Some(Duration::from_millis(100)),
			factor: Some(0.5),
			shortest_interval: Some(Duration::from_millis(20)),
		})),
	);
	fixture.at(0);
	fixture.record("Keyboard.Down", true);
	fixture.pull(&mut game, pass);

	// Ticks every millisecond find each repeat at the delay, then at 100, 50, 25, and the shortest 20 ms apart.
	let mut times = Vec::new();
	for now in 1..=450 {
		fixture.at(now);
		if !repeats(&fixture.pull(&mut game, pass)).is_empty() {
			times.push(now);
		}
	}
	assert_eq!(times, [200, 300, 350, 375, 395, 415, 435]);
}

#[test]
fn a_device_class_sets_the_timing_an_action_leaves_unset() {
	let mut fixture = Fixture::new();
	let mut game = fixture.sink();
	game.button(
		"Keyboard.Down",
		TickPolicy::OnChangeAndRepeat(Repeat::Constant(ConstantRepeat {
			delay: None,
			interval: Some(Duration::from_millis(40)),
		})),
	);
	fixture.collector.set_repeat(
		fixture.keyboard_class,
		Some(RepeatTiming {
			delay: Duration::from_millis(250),
			interval: Duration::from_millis(1000),
		}),
	);
	fixture.at(0);
	fixture.record("Keyboard.Down", true);
	fixture.pull(&mut game, pass);

	let mut times = Vec::new();
	for now in 1..=340 {
		fixture.at(now);
		if !repeats(&fixture.pull(&mut game, pass)).is_empty() {
			times.push(now);
		}
	}
	assert_eq!(times, [250, 290, 330], "the class's delay, then the action's own interval");

	// A class whose repeating is off repeats only what the action times itself.
	fixture.collector.set_repeat(fixture.keyboard_class, Some(RepeatTiming::OFF));
	fixture.record("Keyboard.Down", false);
	fixture.pull(&mut game, pass);
	fixture.record("Keyboard.Down", true);
	fixture.pull(&mut game, pass);
	fixture.at(100_000);
	assert!(fixture.pull(&mut game, pass).is_empty(), "the class's delay never passes");
}

#[test]
fn a_change_of_value_restarts_the_repeat_delay() {
	let mut fixture = Fixture::new();
	let mut game = fixture.sink();
	game.actions.create(
		Action::new("Action", &[ActionBindingDescription::new("Pointer.Position")], Types::Vector2)
			.tick_policy(TickPolicy::OnChangeAndRepeat(Repeat::default())),
	);
	fixture.at(0);
	fixture.record("Pointer.Position", Axis2::new(1.0, 0.0));
	fixture.pull(&mut game, pass);
	fixture.at(400);
	fixture.record("Pointer.Position", Axis2::new(0.0, 1.0));
	fixture.pull(&mut game, pass);
	fixture.at(500);
	assert!(
		repeats(&fixture.pull(&mut game, pass)).is_empty(),
		"the change at 400 ms restarted the delay"
	);
	fixture.at(900);
	assert_eq!(
		repeats(&fixture.pull(&mut game, pass))[0].value,
		Value::Vector2(Axis2::new(0.0, 1.0))
	);
}

#[test]
fn a_repeat_stays_with_the_sink_that_captured_the_press_and_stops_on_cancel() {
	let mut fixture = Fixture::new();
	let mut ui = fixture.sink();
	let mut game = fixture.sink();
	let list = ui.button("Keyboard.Down", TickPolicy::OnChangeAndRepeat(Repeat::default()));
	game.button("Keyboard.Down", TickPolicy::OnChangeAndRepeat(Repeat::default()));

	fixture.at(0);
	fixture.record("Keyboard.Down", true);
	fixture.pull(&mut ui, handles(list));
	fixture.pull(&mut game, pass);

	fixture.at(500);
	assert_eq!(fixture.pull(&mut ui, pass).len(), 1);
	assert!(fixture.pull(&mut game, pass).is_empty(), "the press's sink keeps its repeats");

	ui.sink.cancel_seat(SeatHandle::stub());
	fixture.at(1000);
	assert!(fixture.pull(&mut ui, pass).is_empty(), "a cancelled action stops repeating");
}

#[test]
fn cancelling_a_sinks_action_neutralizes_it_and_requires_a_fresh_press() {
	let mut fixture = Fixture::new();
	let mut game = fixture.sink();
	let mut ui = fixture.sink();
	let movement = game.button("Keyboard.W", TickPolicy::WhileActive);
	let menu = ui.button("Keyboard.W", TickPolicy::OnChange);

	// The press resolves the action once; the record's own event is this tick's emission.
	fixture.record("Keyboard.W", true);
	assert_eq!(fixture.pull(&mut game, handles(movement)).len(), 1);

	// The held action keeps repeating without new input.
	assert_eq!(fixture.pull(&mut game, handles(movement)).len(), 1);

	game.sink.cancel_action(SeatHandle::stub(), ActionHandle::from_index(0));
	let cancelled = game.published();
	let last = cancelled.last().expect("the cancelled action publishes its neutral value");
	assert!(last.is_cancelled());
	assert_eq!(last.value(), Value::Bool(false));

	// The cancelled action stops repeating, and the still-held key starts nothing.
	assert!(fixture.pull(&mut game, handles(movement)).is_empty());
	fixture.record("Keyboard.W", true);
	assert!(fixture.pull(&mut game, handles(movement)).is_empty());

	// Cancellation keeps the capture through release, even if the old sink stops pulling.
	fixture.record("Keyboard.W", false);
	assert!(fixture.pull(&mut ui, pass).is_empty());
	fixture.record("Keyboard.W", true);
	fixture.pull(&mut game, pass);
	assert_eq!(fixture.pull(&mut ui, handles(menu)).len(), 1);
}

#[test]
fn cancelling_one_device_leaves_another_device_holding() {
	let mut fixture = Fixture::new();
	let mut game = fixture.sink();
	let keys = game.button("Keyboard.W", TickPolicy::WhileActive);
	let click = game.button("Pointer.LeftButton", TickPolicy::WhileActive);

	fixture.record("Keyboard.W", true);
	fixture.record("Pointer.LeftButton", true);
	fixture.pull(&mut game, |_| true);
	let _ = game.published();

	game.sink.cancel_device(SeatHandle::stub(), fixture.keyboard);
	let held = fixture.pull(&mut game, pass);
	let published = game.published();

	assert!(published.iter().any(|event| event.handle() == keys && event.is_cancelled()));
	assert!(
		held.iter()
			.any(|resolved| resolved.handle == Some(click) && resolved.value == Value::Bool(true))
	);
	assert!(!held.iter().any(|resolved| resolved.handle == Some(keys)));
}

#[test]
fn a_captured_key_does_not_contribute_to_another_sinks_direction() {
	let mut fixture = Fixture::new();
	let mut ui = fixture.sink();
	let mut game = fixture.sink();
	let typing = ui.button("Keyboard.W", TickPolicy::OnChange);
	game.actions.create(Action::new(
		"Action",
		&[
			ActionBindingDescription::new("Keyboard.W").mapped(Axis2::new(0.0, 1.0).into()),
			ActionBindingDescription::new("Keyboard.D").mapped(Axis2::new(1.0, 0.0).into()),
		],
		Types::Vector2,
	));

	fixture.record("Keyboard.W", true);
	fixture.pull(&mut ui, handles(typing));
	fixture.pull(&mut game, pass);

	fixture.record("Keyboard.D", true);
	let movement = fixture.pull(&mut game, pass);

	// The captured `W` is invisible here, so it cannot join the direction vector.
	assert_eq!(movement.len(), 1);
	assert_eq!(movement[0].value, Value::Vector2(Axis2::new(1.0, 0.0)));
}

#[test]
fn impulses_keep_their_order_and_never_repeat_on_later_ticks() {
	let mut fixture = Fixture::new();
	let mut sink = fixture.sink();
	sink.actions.create(
		Action::new("Action", &[ActionBindingDescription::new("Pointer.Scroll")], Types::Float).tick_policy(TickPolicy::Always),
	);
	sink.actions.create(
		Action::new(
			"Action",
			&[ActionBindingDescription::new("Keyboard.Character")],
			Types::Unicode,
		)
		.tick_policy(TickPolicy::WhileActive),
	);

	fixture.record("Pointer.Scroll", 1.0f32);
	fixture.record("Keyboard.Character", 'a');
	fixture.record("Pointer.Scroll", -1.0f32);
	fixture.record("Keyboard.Character", 'b');

	let resolved = fixture.pull(&mut sink, pass);
	assert_eq!(
		resolved.iter().map(|resolved| resolved.value).collect::<Vec<_>>(),
		[
			Value::Float(1.0),
			Value::Unicode('a'),
			Value::Float(-1.0),
			Value::Unicode('b')
		]
	);

	assert!(fixture.pull(&mut sink, pass).is_empty());
}

#[test]
fn a_passed_release_still_ends_its_captured_press_before_the_next_press() {
	let mut fixture = Fixture::new();
	let mut ui = fixture.sink();
	let mut game = fixture.sink();
	ui.button("Pointer.LeftButton", TickPolicy::OnChange);
	game.button("Pointer.LeftButton", TickPolicy::OnChange);

	fixture.record("Pointer.LeftButton", true);
	fixture.pull(&mut ui, |_| true);
	assert!(fixture.pull(&mut game, pass).is_empty());

	// The capture includes the first release even when the UI passes it. The
	// next complete click in this same tick is available to gameplay.
	for pressed in [false, true, false] {
		fixture.record("Pointer.LeftButton", pressed);
	}
	let resolved = fixture.pull(&mut ui, pass);
	assert_eq!(
		resolved.iter().map(|action| action.value).collect::<Vec<_>>(),
		[Value::Bool(false), Value::Bool(true), Value::Bool(false)]
	);
	let resolved = fixture.pull(&mut game, pass);
	assert_eq!(
		resolved.iter().map(|action| action.value).collect::<Vec<_>>(),
		[Value::Bool(true), Value::Bool(false)]
	);
}

#[test]
fn capturing_a_press_does_not_take_a_release_captured_by_an_earlier_sink() {
	let mut fixture = Fixture::new();
	let mut ui = fixture.sink();
	let mut game = fixture.sink();
	ui.button("Pointer.LeftButton", TickPolicy::OnChange);
	game.button("Pointer.LeftButton", TickPolicy::OnChange);
	fixture.record("Pointer.LeftButton", true);
	fixture.record("Pointer.LeftButton", false);
	fixture.pull(&mut ui, |action| action.value == Value::Bool(false));
	let resolved = fixture.pull(&mut game, |_| true);
	assert_eq!(
		resolved.iter().map(|action| action.value).collect::<Vec<_>>(),
		[Value::Bool(true)]
	);
}

#[test]
fn a_later_capture_cannot_change_an_earlier_direction_in_the_same_tick() {
	let mut fixture = Fixture::new();
	let mut ui = fixture.sink();
	let mut game = fixture.sink();
	ui.button("Keyboard.W", TickPolicy::OnChange);
	game.actions.create(Action::new(
		"Action",
		&[
			ActionBindingDescription::new("Keyboard.W").mapped(Axis2::new(0.0, 1.0).into()),
			ActionBindingDescription::new("Keyboard.D").mapped(Axis2::new(1.0, 0.0).into()),
		],
		Types::Vector2,
	));
	for (name, pressed) in [
		("Keyboard.D", true),
		("Keyboard.W", true),
		("Keyboard.D", false),
		("Keyboard.W", false),
		("Keyboard.W", true),
	] {
		fixture.record(name, pressed);
	}
	let presses = std::cell::Cell::new(0);
	fixture.pull(&mut ui, |action| {
		if action.value == Value::Bool(true) {
			presses.set(presses.get() + 1);
			return presses.get() == 2;
		}
		false
	});
	let resolved = fixture.pull(&mut game, pass);
	assert_eq!(
		resolved.iter().map(|action| action.value).collect::<Vec<_>>(),
		[
			Axis2::new(1.0, 0.0),
			Axis2::new(1.0, 1.0).normalized(),
			Axis2::new(0.0, 1.0),
			Axis2::zero(),
		]
		.map(Value::Vector2)
	);
}

#[test]
fn cancelling_a_seat_preserves_other_seats_values_for_the_same_action() {
	let mut fixture = Fixture::new();
	let mut sink = fixture.sink();
	sink.button("Keyboard.W", TickPolicy::WhileActive);
	let second = fixture.collector.create_device(&fixture.keyboard_class);
	let third = fixture.collector.create_device(&fixture.keyboard_class);
	let sources = [
		(SeatHandle::from_index(0), fixture.keyboard),
		(SeatHandle::from_index(0), second),
		(SeatHandle::from_index(1), third),
	];
	for (seat, device) in sources {
		fixture
			.collector
			.record(seat, device, TriggerReference::Name("Keyboard.W"), Value::Bool(true), None);
	}
	fixture.pull(&mut sink, pass);
	let _ = sink.published();
	sink.sink.cancel_seat(SeatHandle::from_index(0));
	sink.sink.cancel_seat(SeatHandle::from_index(0));
	assert_eq!(sink.published().iter().filter(|event| event.is_cancelled()).count(), 2);
	for (seat, device) in sources {
		assert_eq!(
			sink.sink.action_state(seat, ActionHandle::from_index(0), device),
			Value::Bool(seat == SeatHandle::from_index(1))
		);
	}
	assert_eq!(fixture.pull(&mut sink, pass).len(), 1);
	assert_eq!(sink.published()[0].seat_handle(), SeatHandle::from_index(1));
}

#[test]
fn transient_boolean_records_do_not_claim_or_repeat() {
	let mut fixture = Fixture::new();
	let class = fixture.collector.register_device_class("Impulse");
	let trigger = fixture
		.collector
		.register_trigger(&class, "Pulse", TriggerDescription::<bool>::default().transient());
	let device = fixture.collector.create_device(&class);
	let mut ui = fixture.sink();
	let mut game = fixture.sink();
	ui.button("Impulse.Pulse", TickPolicy::Always);
	game.button("Impulse.Pulse", TickPolicy::Always);
	for capture in [true, false] {
		for _ in 0..2 {
			fixture.collector.record(
				SeatHandle::stub(),
				device,
				TriggerReference::Handle(trigger),
				Value::Bool(true),
				None,
			);
		}
		assert_eq!(fixture.pull(&mut ui, |_| capture).len(), 2);
		assert_eq!(fixture.pull(&mut game, pass).len(), if capture { 0 } else { 2 });
		assert!(fixture.pull(&mut ui, pass).is_empty());
		assert!(fixture.pull(&mut game, pass).is_empty());
	}
}

#[test]
fn snapshot_bindings_sample_each_press_in_queue_order() {
	let mut fixture = Fixture::new();
	let mut sink = fixture.sink();
	let other_mouse = fixture.collector.create_device(&fixture.mouse_class);
	sink.actions.create(
		Action::new(
			"Action",
			&[ActionBindingDescription::new("Pointer.Position")
				.triggered_by("Pointer.LeftButton")
				.trigger_on(TriggerMode::Press)],
			Types::Vector2,
		)
		.tick_policy(TickPolicy::Always),
	);
	let seat = SeatHandle::stub();
	// Neither a missing sample nor another device's position supplies a snapshot.
	fixture.collector.record(
		seat,
		other_mouse,
		TriggerReference::Name("Pointer.Position"),
		Value::Vector2(Axis2::new(99.0, 99.0)),
		None,
	);
	fixture.record("Pointer.LeftButton", true);
	assert_eq!(sink.count(&mut fixture.collector), 0);
	// The held button must be released first; a repeated press is not a new click.
	for (source, value) in [
		("Pointer.LeftButton", Value::Bool(false)),
		("Pointer.Position", Value::Vector2(Axis2::new(1.0, 2.0))),
		("Pointer.LeftButton", Value::Bool(true)),
		("Pointer.LeftButton", Value::Bool(false)),
		("Pointer.Position", Value::Vector2(Axis2::new(3.0, 4.0))),
		("Pointer.LeftButton", Value::Bool(true)),
		("Pointer.Position", Value::Vector2(Axis2::new(5.0, 6.0))),
		("Pointer.LeftButton", Value::Bool(false)),
	] {
		fixture.record(source, value);
	}
	fixture.pull(&mut sink, pass);
	assert_eq!(
		sink.published().iter().map(ActionEvent::value).collect::<Vec<_>>(),
		[Value::Vector2(Axis2::new(1.0, 2.0)), Value::Vector2(Axis2::new(3.0, 4.0))]
	);
	assert_eq!(sink.count(&mut fixture.collector), 0);
	// A later press samples the retained position without requiring more motion.
	fixture.record("Pointer.LeftButton", true);
	fixture.pull(&mut sink, pass);
	assert_eq!(
		sink.published().iter().map(ActionEvent::value).collect::<Vec<_>>(),
		[Value::Vector2(Axis2::new(5.0, 6.0))]
	);
	// Motion alone stays silent, and another seat cannot sample this seat's value.
	fixture.record("Pointer.Position", Axis2::new(7.0, 8.0));
	fixture.collector.record(
		SeatHandle::from_index(42),
		fixture.mouse,
		TriggerReference::Name("Pointer.LeftButton"),
		Value::Bool(true),
		None,
	);
	assert_eq!(sink.count(&mut fixture.collector), 0);
}

#[test]
fn click_phase_selects_the_snapshot_across_ticks() {
	let mut fixture = Fixture::new();
	let mut sink = fixture.sink();
	let binding = ActionBindingDescription::new("Pointer.Position").triggered_by("Pointer.LeftButton");
	let release = sink
		.actions
		.create(Action::new("Action", &[binding], Types::Vector2).tick_policy(TickPolicy::Always));
	let press = sink.actions.create(Action::new(
		"Action",
		&[binding.trigger_on(TriggerMode::Press)],
		Types::Vector2,
	));
	fixture.record("Pointer.Position", Axis2::new(1.0, 2.0));
	fixture.record("Pointer.LeftButton", true);
	let actions = fixture.pull(&mut sink, pass);
	assert_eq!(actions.len(), 1);
	assert_eq!(actions[0].handle, Some(press));
	assert_eq!(actions[0].value, Value::Vector2(Axis2::new(1.0, 2.0)));
	assert!(fixture.pull(&mut sink, pass).is_empty());
	fixture.record("Pointer.Position", Axis2::new(3.0, 4.0));
	fixture.record("Pointer.LeftButton", false);
	let actions = fixture.pull(&mut sink, pass);
	assert_eq!(actions.len(), 1);
	assert_eq!(actions[0].handle, Some(release));
	assert_eq!(actions[0].value, Value::Vector2(Axis2::new(3.0, 4.0)));
	assert!(fixture.pull(&mut sink, pass).is_empty());
}

#[test]
fn drag_events_preserve_queue_order_and_do_not_repeat_when_held() {
	use ActionPhase::{Ended, Started, Updated};
	let mut fixture = Fixture::new();
	let mut sink = fixture.sink();
	sink.actions.create(
		Action::new(
			"Action",
			&[ActionBindingDescription::new("Pointer.Position").dragged_by("Pointer.LeftButton")],
			Types::Vector2,
		)
		.tick_policy(TickPolicy::Always),
	);
	for (source, value) in [
		("Pointer.Position", Value::Vector2(Axis2::new(1.0, 2.0))),
		("Pointer.LeftButton", Value::Bool(true)),
		("Pointer.LeftButton", Value::Bool(true)),
		("Pointer.Position", Value::Vector2(Axis2::new(3.0, 4.0))),
		("Pointer.LeftButton", Value::Bool(false)),
		("Pointer.LeftButton", Value::Bool(false)),
		("Pointer.LeftButton", Value::Bool(true)),
	] {
		fixture.record(source, value);
	}
	fixture.pull(&mut sink, pass);
	assert_eq!(
		sink.published()
			.iter()
			.map(|event| (event.phase(), event.value()))
			.collect::<Vec<_>>(),
		[
			(Started, Value::Vector2(Axis2::new(1.0, 2.0))),
			(Updated, Value::Vector2(Axis2::new(3.0, 4.0))),
			(Ended, Value::Vector2(Axis2::new(3.0, 4.0))),
			(Started, Value::Vector2(Axis2::new(3.0, 4.0))),
		]
	);
	assert_eq!(sink.count(&mut fixture.collector), 0);
	sink.sink.cancel_seat(SeatHandle::stub());
	let cancelled = sink.published();
	assert_eq!(cancelled.len(), 1);
	assert!(cancelled[0].is_cancelled());
	assert_eq!(cancelled[0].value(), Value::Vector2(Axis2::new(3.0, 4.0)));
	// Neither the repeated press nor its release restarts the cancelled drag.
	for pressed in [true, false] {
		fixture.record("Pointer.LeftButton", pressed);
	}
	assert_eq!(sink.count(&mut fixture.collector), 0);
}

#[test]
fn a_drag_captures_movement_until_release_and_then_allows_other_input() {
	use ActionPhase::{Ended, Started, Updated};
	let mut fixture = Fixture::new();
	let mut ui = fixture.sink();
	let mut game = fixture.sink();
	let binding = ActionBindingDescription::new("Pointer.Position").dragged_by("Pointer.LeftButton");
	let drag = ui
		.actions
		.create(Action::new("Action", &[binding], Types::Vector2).tick_policy(TickPolicy::Always));
	game.actions.create(Action::new("Action", &[binding], Types::Vector2));
	let game_motion = game.actions.create(Action::new(
		"Action",
		&[ActionBindingDescription::new("Pointer.Position")],
		Types::Vector2,
	));
	// Only the start is accepted by hit testing. Capture must survive moving outside.
	let start = |action: &ResolvedAction| action.phase == Started;
	fixture.record("Pointer.Position", Axis2::new(-0.5, 0.0));
	fixture.record("Pointer.LeftButton", true);
	let actions = fixture.pull(&mut ui, start);
	assert_eq!(actions.len(), 1);
	assert_eq!(actions[0].phase, Started);
	assert_eq!(actions[0].handle, Some(drag));
	assert!(
		fixture
			.pull(&mut game, pass)
			.iter()
			.all(|action| action.handle == Some(game_motion))
	);
	assert!(fixture.pull(&mut ui, pass).is_empty());
	fixture.record("Pointer.Position", Axis2::new(0.8, 0.2));
	fixture.record("Pointer.LeftButton", false);
	let actions = fixture.pull(&mut ui, pass);
	assert_eq!(
		actions.iter().map(|action| (action.phase, action.value)).collect::<Vec<_>>(),
		[
			(Updated, Value::Vector2(Axis2::new(0.8, 0.2))),
			(Ended, Value::Vector2(Axis2::new(0.8, 0.2)))
		]
	);
	assert!(fixture.pull(&mut game, pass).is_empty());
	assert_eq!(
		ui.published().iter().map(ActionEvent::phase).collect::<Vec<_>>(),
		[Started, Updated, Ended]
	);
	fixture.record("Pointer.Position", Axis2::new(0.9, 0.3));
	assert!(fixture.pull(&mut ui, pass).is_empty());
	assert_eq!(fixture.pull(&mut game, pass)[0].handle, Some(game_motion));
}

#[test]
fn cancelling_a_drag_at_the_origin_does_not_end_or_restart_it() {
	use ActionPhase::{Cancelled, Started};
	let mut fixture = Fixture::new();
	let mut sink = fixture.sink();
	sink.actions.create(Action::new(
		"Action",
		&[ActionBindingDescription::new("Pointer.Position").dragged_by("Pointer.LeftButton")],
		Types::Vector2,
	));
	fixture.record("Pointer.Position", Axis2::zero());
	fixture.record("Pointer.LeftButton", true);
	fixture.pull(&mut sink, |_| true);
	sink.published();
	sink.sink.cancel_action(SeatHandle::stub(), ActionHandle::from_index(0));
	sink.sink.cancel_action(SeatHandle::stub(), ActionHandle::from_index(0));
	let cancelled = sink.published();
	assert_eq!(cancelled.len(), 1);
	assert_eq!(cancelled[0].phase(), Cancelled);
	assert!(cancelled[0].is_cancelled());
	assert_eq!(cancelled[0].value(), Value::Vector2(Axis2::zero()));
	fixture.record("Pointer.LeftButton", true); // Platform repeat is not a new drag.
	fixture.record("Pointer.Position", Axis2::new(1.0, 2.0));
	fixture.record("Pointer.LeftButton", false);
	assert!(fixture.pull(&mut sink, pass).is_empty());
	fixture.record("Pointer.LeftButton", true);
	assert_eq!(fixture.pull(&mut sink, pass)[0].phase, Started);
}

#[test]
fn drags_require_a_sample_at_press_and_keep_devices_and_seats_separate() {
	use ActionPhase::{Ended, Started, Updated};
	let mut fixture = Fixture::new();
	let mut sink = fixture.sink();
	sink.actions.create(Action::new(
		"Action",
		&[ActionBindingDescription::new("Pointer.Position").dragged_by("Pointer.LeftButton")],
		Types::Vector2,
	));
	let other = fixture.collector.create_device(&fixture.mouse_class);
	let other_seat = SeatHandle::from_index(12);
	// A value from another seat or device cannot supply a start position.
	for (seat, device) in [(SeatHandle::stub(), other), (other_seat, fixture.mouse)] {
		fixture.collector.record(
			seat,
			device,
			TriggerReference::Name("Pointer.Position"),
			Axis2::new(8.0, 9.0).into(),
			None,
		);
	}
	fixture.record("Pointer.LeftButton", true);
	fixture.record("Pointer.Position", Axis2::new(1.0, 2.0));
	fixture.record("Pointer.LeftButton", false);
	assert!(fixture.pull(&mut sink, pass).is_empty());
	let sources = [
		(SeatHandle::stub(), fixture.mouse),
		(SeatHandle::stub(), other),
		(other_seat, fixture.mouse),
	];
	for (seat, device) in sources {
		fixture
			.collector
			.record(seat, device, TriggerReference::Name("Pointer.LeftButton"), true.into(), None);
	}
	assert_eq!(
		fixture
			.pull(&mut sink, pass)
			.iter()
			.map(|action| action.phase)
			.collect::<Vec<_>>(),
		[Started; 3]
	);
	sink.published();
	sink.sink.cancel_device(SeatHandle::stub(), fixture.mouse);
	assert_eq!(sink.published().len(), 1);
	for (seat, device) in sources {
		fixture.collector.record(
			seat,
			device,
			TriggerReference::Name("Pointer.Position"),
			Axis2::new(3.0, 4.0).into(),
			None,
		);
		fixture
			.collector
			.record(seat, device, TriggerReference::Name("Pointer.LeftButton"), false.into(), None);
	}
	assert_eq!(
		fixture
			.pull(&mut sink, pass)
			.iter()
			.map(|action| action.phase)
			.collect::<Vec<_>>(),
		[Updated, Ended, Updated, Ended]
	);
}

#[test]
fn reflected_input_identities_reject_zero_and_round_trip_registered_seats() {
	assert!(facet_json::from_str::<SeatHandle>("0").is_err());
	assert!(facet_json::from_str::<DeviceHandle>("0").is_err());
	assert!(facet_json::from_str::<crate::input::TriggerHandle>("0").is_err());
	let seat = SeatHandle::stub();
	let json = facet_json::to_string(&seat).expect("serialize seat");
	assert_eq!(facet_json::from_str::<SeatHandle>(&json).expect("parse seat"), seat);
}

#[test]
fn unknown_seats_cannot_alias_retained_controls() {
	let mut collector = InputCollector::new();
	let class = collector.register_device_class("Bounds");
	let triggers: Vec<_> = (0..4)
		.map(|i| {
			collector.register_trigger(
				&class,
				&format!("Key{i}"),
				crate::input::mapping::trigger::TriggerDescription::<bool>::default(),
			)
		})
		.collect();
	let device = collector.create_device(&class);
	let mut sink = InputSink::new(collector.add_sink(), crate::core::standalone::channel());
	collector.record(
		SeatHandle::stub(),
		device,
		TriggerReference::Handle(triggers[0]),
		Value::Bool(true),
		None,
	);
	sink.pull(&mut collector, |_| Capture::Passed);
	sink.pull(&mut collector, |_| Capture::Passed);
	assert_eq!(
		collector.value(SeatHandle::stub(), device, TriggerReference::Handle(triggers[0])),
		Ok(Value::Bool(true))
	);
	assert_eq!(
		collector.value(SeatHandle::from_index(1 << 30), device, TriggerReference::Handle(triggers[0])),
		Ok(Value::Bool(false))
	);
}

#[test]
fn repeated_actions_keep_the_registered_identity() {
	let mut fixture = Fixture::new();
	let mut sink = InputSink::new(fixture.collector.add_sink(), crate::core::standalone::channel());
	let action = sink.create_action(
		&fixture.collector,
		"Action",
		Types::Boolean,
		&[ActionBindingDescription::new("Keyboard.Up")],
		TickPolicy::WhileActive,
	);
	fixture.record("Keyboard.Up", true);
	for _ in 0..3 {
		let mut identities = Vec::new();
		sink.pull(&mut fixture.collector, |resolved| {
			identities.push(resolved.action);
			Capture::Passed
		});
		assert_eq!(identities, [action]);
	}
}

impl Sink {
	/// Declares a Boolean action under `name` with one default binding.
	fn named(&mut self, name: &'static str, trigger: &'static str) -> Handle {
		self.actions
			.create(Action::new(name, &[ActionBindingDescription::new(trigger)], Types::Boolean))
	}
}

/// Records a press and release of `trigger`, then returns the events `sink` published for `action`.
fn tap(fixture: &mut Fixture, sink: &mut Sink, trigger: &'static str, action: Handle) -> Vec<ActionEvent> {
	fixture.record(trigger, true);
	fixture.record(trigger, false);
	fixture.pull(sink, pass);
	sink.published()
		.into_iter()
		.filter(|event| event.handle() == action)
		.collect()
}

#[test]
fn applied_bindings_replace_an_actions_defaults_whether_it_was_declared_before_or_after() {
	for declared_first in [true, false] {
		let mut fixture = Fixture::new();
		let mut game = fixture.sink();
		let document = Bindings::from_json(r#"{ "actions": { "Jump": ["Keyboard.W"] } }"#).unwrap();
		if !declared_first {
			game.sink.apply(&fixture.collector, &document).unwrap();
		}
		let jump = game.named("Jump", "Keyboard.Space");
		fixture.pull(&mut game, pass);
		if declared_first {
			game.sink.apply(&fixture.collector, &document).unwrap();
		}

		assert!(tap(&mut fixture, &mut game, "Keyboard.Space", jump).is_empty());
		assert_eq!(tap(&mut fixture, &mut game, "Keyboard.W", jump).len(), 2);
	}
}

#[test]
fn bindings_with_an_unknown_trigger_change_nothing() {
	let mut fixture = Fixture::new();
	let mut game = fixture.sink();
	let jump = game.named("Jump", "Keyboard.Space");
	let fire = game.named("Fire", "Keyboard.Up");
	fixture.pull(&mut game, pass);

	let document = Bindings::from_json(r#"{ "actions": { "Fire": ["Keyboard.W"], "Jump": ["Keyboard.Nowhere"] } }"#).unwrap();
	let error = game.sink.apply(&fixture.collector, &document).unwrap_err();

	assert!(error.contains("'Jump'") && error.contains("Keyboard.Nowhere"), "{error}");
	assert_eq!(tap(&mut fixture, &mut game, "Keyboard.Space", jump).len(), 2);
	assert_eq!(tap(&mut fixture, &mut game, "Keyboard.Up", fire).len(), 2);
}

#[test]
fn reset_restores_an_actions_defaults() {
	let mut fixture = Fixture::new();
	let mut game = fixture.sink();
	let jump = game.named("Jump", "Keyboard.Space");
	fixture.pull(&mut game, pass);
	let w = fixture.collector.trigger(TriggerReference::Name("Keyboard.W")).unwrap();
	game.sink
		.rebind(&fixture.collector, "Jump", &[ActionBindingDescription::new(w)])
		.unwrap();

	game.sink.reset(&fixture.collector, "Jump");

	assert!(tap(&mut fixture, &mut game, "Keyboard.W", jump).is_empty());
	assert_eq!(tap(&mut fixture, &mut game, "Keyboard.Space", jump).len(), 2);
	assert_eq!(game.sink.bindings(&fixture.collector), Bindings::default());
}

#[test]
fn rebinding_a_held_action_cancels_its_press() {
	let mut fixture = Fixture::new();
	let mut game = fixture.sink();
	let jump = game.named("Jump", "Keyboard.Space");
	fixture.record("Keyboard.Space", true);
	fixture.pull(&mut game, pass);
	game.published();

	game.sink
		.rebind(&fixture.collector, "Jump", &[ActionBindingDescription::new("Keyboard.W")])
		.unwrap();

	let events = game.published();
	assert_eq!(events.len(), 1);
	assert_eq!(events[0].handle(), jump);
	assert!(events[0].is_cancelled());
	assert_eq!(events[0].value(), Value::Bool(false));
}

#[test]
fn saved_bindings_read_back_as_the_same_document() {
	let mut fixture = Fixture::new();
	let mut game = fixture.sink();
	game.actions.create(Action::new(
		"Move",
		&[ActionBindingDescription::new("Keyboard.Up").mapped(Axis3::new(0.0, 0.0, 1.0).into())],
		Types::Vector3,
	));
	game.actions.create(Action::new(
		"Select",
		&[ActionBindingDescription::new("Pointer.Position").dragged_by("Pointer.LeftButton")],
		Types::Vector2,
	));
	game.named("Jump", "Keyboard.Space");
	fixture.pull(&mut game, pass);
	let document = Bindings::from_json(
		r#"{ "actions": {
			"Jump": [],
			"Move": ["Keyboard.Down", { "source": "Keyboard.W", "value": [0, 0, 1] }],
			"Select": [{ "source": "Pointer.Position", "triggered_by": "Pointer.LeftButton", "on": "drag" }],
			"Crouch": [{ "source": "Keyboard.Space", "on": "toggle" }],
			"Look": [{ "source": "Pointer.Position", "dead_zone": [0.25, 0.75], "actuation": [0.75, 0.25], "curve": 2.0, "invert": ["y"] }],
			"Jump": [{ "source": "Pointer.Position", "field": [90.0, 45.0] }, { "source": "Pointer.Position", "field": [270.0, 22.5, 10.0] }]
		} }"#,
	)
	.unwrap();

	game.sink.apply(&fixture.collector, &document).unwrap();
	let saved = game.sink.bindings(&fixture.collector);

	assert_eq!(saved, document);
	assert_eq!(Bindings::from_json(&saved.to_json()).unwrap(), document);
}

#[test]
fn bindings_documents_reject_unknown_members() {
	for (source, member) in [
		(r#"{ "binds": {} }"#, "'binds'"),
		(
			r#"{ "actions": { "Jump": [{ "source": "Keyboard.W", "key": "W" }] } }"#,
			"'key'",
		),
		(r#"{ "actions": { "Jump": [{ "triggered_by": "Keyboard.W" }] } }"#, "`source`"),
		(
			r#"{ "actions": { "Jump": [{ "source": "Keyboard.W", "on": "hold" }] } }"#,
			"`on`",
		),
		(
			r#"{ "actions": { "Jump": [{ "source": "Keyboard.W", "value": [1] }] } }"#,
			"`value`",
		),
		(
			r#"{ "actions": { "Move": [{ "source": "Gamepad.LeftStick", "dead_zone": [0.9, 0.2] }] } }"#,
			"`dead_zone`",
		),
		(
			r#"{ "actions": { "Move": [{ "source": "Gamepad.LeftStick", "dead_zone": 0.2 }] } }"#,
			"`dead_zone`",
		),
		(
			r#"{ "actions": { "Fire": [{ "source": "Gamepad.RightTrigger", "actuation": [0.2, 0.9] }] } }"#,
			"`actuation`",
		),
		(
			r#"{ "actions": { "Move": [{ "source": "Gamepad.LeftStick", "curve": 0 }] } }"#,
			"`curve`",
		),
		(
			r#"{ "actions": { "Move": [{ "source": "Gamepad.LeftStick", "invert": ["z"] }] } }"#,
			"`invert`",
		),
		(
			r#"{ "actions": { "Up": [{ "source": "Gamepad.LeftStick", "field": [90, 0] }] } }"#,
			"`field`",
		),
		(
			r#"{ "actions": { "Up": [{ "source": "Gamepad.LeftStick", "field": [90, 45, 45] }] } }"#,
			"`field`",
		),
	] {
		let error = Bindings::from_json(source).unwrap_err();
		assert!(error.contains(member), "{source}: {error}");
	}
}

/// Pulls `sink` once and returns the values it resolved for its actions.
fn values(fixture: &mut Fixture, sink: &mut Sink) -> Vec<Value> {
	fixture.pull(sink, pass).into_iter().map(|action| action.value).collect()
}

#[test]
fn a_toggle_press_switches_the_action_and_its_release_changes_nothing() {
	let mut fixture = Fixture::new();
	let mut sink = fixture.sink();
	sink.actions.create(
		Action::new(
			"Crouch",
			&[ActionBindingDescription::new("Keyboard.Space").toggled()],
			Types::Boolean,
		)
		.tick_policy(TickPolicy::WhileActive),
	);

	fixture.record("Keyboard.Space", true);
	assert_eq!(
		values(&mut fixture, &mut sink),
		[Value::Bool(true)],
		"the first press turns it on"
	);
	fixture.record("Keyboard.Space", false);
	assert_eq!(
		values(&mut fixture, &mut sink),
		[Value::Bool(true)],
		"the release changes nothing, and the held value repeats"
	);
	fixture.record("Keyboard.Space", true);
	assert_eq!(
		values(&mut fixture, &mut sink),
		[Value::Bool(false)],
		"the next press turns it off"
	);
	fixture.record("Keyboard.Space", false);
	assert!(
		values(&mut fixture, &mut sink).is_empty(),
		"an action back at its default doesn't repeat"
	);
}

#[test]
fn cancelling_a_seat_returns_a_toggled_action_to_its_default() {
	let mut fixture = Fixture::new();
	let mut sink = fixture.sink();
	sink.actions.create(Action::new(
		"Crouch",
		&[ActionBindingDescription::new("Keyboard.Space").toggled()],
		Types::Boolean,
	));
	fixture.record("Keyboard.Space", true);
	fixture.record("Keyboard.Space", false);
	fixture.pull(&mut sink, pass);
	sink.published();

	sink.sink.cancel_seat(SeatHandle::stub());
	let events = sink.published();
	assert_eq!(events.len(), 1);
	assert!(events[0].is_cancelled());
	assert_eq!(events[0].value(), Value::Bool(false));

	// The next press turns it on again, as the first one did.
	fixture.record("Keyboard.Space", true);
	assert_eq!(values(&mut fixture, &mut sink), [Value::Bool(true)]);
}

#[test]
fn a_toggle_without_a_button_needs_a_boolean_source() {
	let mut fixture = Fixture::new();
	let mut sink = fixture.sink();
	sink.actions.create(Action::new(
		"Aim",
		&[ActionBindingDescription::new("Pointer.Position")],
		Types::Vector2,
	));
	fixture.pull(&mut sink, pass);
	let document =
		Bindings::from_json(r#"{ "actions": { "Aim": [{ "source": "Pointer.Position", "on": "toggle" }] } }"#).unwrap();

	let error = sink.sink.apply(&fixture.collector, &document).unwrap_err();
	assert!(error.contains("Pointer.Position"), "{error}");
}

/// Records each Float of `pulls` on `trigger` of `device`, one pull each, and returns every value the sink published.
fn trigger_sweep(
	fixture: &mut Fixture,
	sink: &mut Sink,
	device: DeviceHandle,
	trigger: &'static str,
	pulls: &[f32],
) -> Vec<Value> {
	let mut published = Vec::new();
	for &pull in pulls {
		fixture.collector.record(
			SeatHandle::stub(),
			device,
			TriggerReference::Name(trigger),
			Value::Float(pull),
			None,
		);
		published.extend(values(fixture, sink));
	}
	published
}

#[test]
fn an_analog_trigger_presses_once_per_pull_and_rearms_below_the_release_point() {
	let mut fixture = Fixture::new();
	let gamepad_class = register_gamepad_device_class(&mut fixture.collector);
	let gamepad = fixture.collector.create_device(&gamepad_class);
	let mut sink = fixture.sink();
	sink.actions.create(Action::new(
		"Fire",
		&[ActionBindingDescription::new("Gamepad.RightTrigger")],
		Types::Boolean,
	));

	// Noise below the press point never presses.
	assert!(
		trigger_sweep(
			&mut fixture,
			&mut sink,
			gamepad,
			"Gamepad.RightTrigger",
			&[0.05, 0.3, 0.5, 0.2]
		)
		.is_empty()
	);
	// One pull presses once, however the trigger moves while held; dropping to 0.5 stays between the points.
	assert_eq!(
		trigger_sweep(
			&mut fixture,
			&mut sink,
			gamepad,
			"Gamepad.RightTrigger",
			&[0.6, 0.9, 0.5, 0.7]
		),
		[Value::Bool(true)]
	);
	// Releasing past 0.45 re-arms it, so the next pull presses again.
	assert_eq!(
		trigger_sweep(&mut fixture, &mut sink, gamepad, "Gamepad.RightTrigger", &[0.4, 0.3, 0.6]),
		[Value::Bool(false), Value::Bool(true)]
	);
}

#[test]
fn a_bindings_actuation_wins_over_its_device_classs_which_wins_over_the_default() {
	let mut fixture = Fixture::new();
	let gamepad_class = register_gamepad_device_class(&mut fixture.collector);
	let gamepad = fixture.collector.create_device(&gamepad_class);
	let mut sink = fixture.sink();
	sink.actions.create(Action::new(
		"Light",
		&[ActionBindingDescription::new("Gamepad.LeftTrigger")
			.mapped(ValueMapping::from(false).actuation(Actuation::new(0.2, 0.1).unwrap()))],
		Types::Boolean,
	));
	sink.actions.create(Action::new(
		"Fire",
		&[ActionBindingDescription::new("Gamepad.RightTrigger")],
		Types::Boolean,
	));

	// The default presses the right trigger at 0.55 only.
	assert!(trigger_sweep(&mut fixture, &mut sink, gamepad, "Gamepad.RightTrigger", &[0.4]).is_empty());
	fixture
		.collector
		.set_actuation(gamepad_class, Some(Actuation::new(0.35, 0.3).unwrap()));
	assert_eq!(
		trigger_sweep(&mut fixture, &mut sink, gamepad, "Gamepad.RightTrigger", &[0.4]),
		[Value::Bool(true)],
		"the class's press point"
	);
	// The left trigger's own press point, 0.2, wins over the class's 0.35.
	assert_eq!(
		trigger_sweep(&mut fixture, &mut sink, gamepad, "Gamepad.LeftTrigger", &[0.25]),
		[Value::Bool(true)]
	);
}

#[test]
fn an_actuation_needs_a_release_point_below_a_press_point_within_zero_to_one() {
	assert_eq!(Actuation::new(0.55, 0.45).map(Actuation::bounds), Ok((0.55, 0.45)));
	for (press, release) in [
		(0.5, 0.5),
		(0.4, 0.6),
		(1.2, 0.5),
		(0.5, -0.1),
		(f32::NAN, 0.2),
		(0.6, f32::NAN),
	] {
		assert!(Actuation::new(press, release).is_err(), "{press}, {release}");
	}
}

#[test]
fn a_dead_zone_zeroes_small_values_and_rescales_the_rest_to_full() {
	let mut fixture = Fixture::new();
	let gamepad_class = register_gamepad_device_class(&mut fixture.collector);
	let gamepad = fixture.collector.create_device(&gamepad_class);
	let mut sink = fixture.sink();
	let dead_zone = DeadZone::new(0.2, 0.8).unwrap();
	sink.actions.create(Action::new(
		"Move",
		&[ActionBindingDescription::new("Gamepad.LeftStick").mapped(ValueMapping::from(Axis2::zero()).dead_zone(dead_zone))],
		Types::Vector2,
	));
	sink.actions.create(Action::new(
		"Fire",
		&[ActionBindingDescription::new("Gamepad.LeftTrigger").mapped(ValueMapping::from(false).dead_zone(dead_zone))],
		Types::Boolean,
	));
	let mut record = |fixture: &mut Fixture, trigger, value: Value| {
		fixture
			.collector
			.record(SeatHandle::stub(), gamepad, TriggerReference::Name(trigger), value, None);
		values(fixture, &mut sink)
	};

	assert_eq!(
		record(&mut fixture, "Gamepad.LeftStick", Circle::new(0.1, 0.1).into()),
		[Axis2::zero().into()]
	);
	// Halfway between the bounds is half the full value, along the stick's own direction.
	let Value::Vector2(half) = record(&mut fixture, "Gamepad.LeftStick", Circle::new(0.0, -0.5).into())[0] else {
		panic!("a vector");
	};
	assert!(half.x.abs() < 1e-6 && (half.y + 0.5).abs() < 1e-6, "{half:?}");
	assert_eq!(
		record(&mut fixture, "Gamepad.LeftStick", Circle::new(0.9, 0.0).into()),
		[Axis2::new(1.0, 0.0).into()]
	);
	assert!(
		record(&mut fixture, "Gamepad.LeftTrigger", Value::Float(0.15)).is_empty(),
		"a resting trigger stays released"
	);
	// 0.54 is short of the default press point, but the dead zone rescales it to about 0.57 before actuation reads it.
	assert_eq!(
		record(&mut fixture, "Gamepad.LeftTrigger", Value::Float(0.54)),
		[Value::Bool(true)]
	);
}

/// Records `value` on a gamepad trigger and returns what `sink` resolved from it.
fn gamepad(fixture: &mut Fixture, sink: &mut Sink, device: DeviceHandle, trigger: &'static str, value: Value) -> Vec<Value> {
	fixture
		.collector
		.record(SeatHandle::stub(), device, TriggerReference::Name(trigger), value, None);
	values(fixture, sink)
}

#[test]
fn a_response_curve_raises_the_magnitude_after_the_dead_zone_and_inversion_flips_its_axes() {
	let mut fixture = Fixture::new();
	let gamepad_class = register_gamepad_device_class(&mut fixture.collector);
	let device = fixture.collector.create_device(&gamepad_class);
	let mut sink = fixture.sink();
	let look = ValueMapping::from(Axis2::zero())
		.dead_zone(DeadZone::new(0.2, 1.0).unwrap())
		.response_curve(2.0)
		.invert(Invert { x: false, y: true });
	sink.actions.create(Action::new(
		"Look",
		&[ActionBindingDescription::new("Gamepad.RightStick").mapped(look)],
		Types::Vector2,
	));
	sink.actions.create(Action::new(
		"Throttle",
		&[ActionBindingDescription::new("Gamepad.LeftTrigger").mapped(ValueMapping::from(0f32).response_curve(0.5))],
		Types::Float,
	));

	// 0.6 is halfway through the dead zone's range, and half squared is a quarter; y then flips.
	let Value::Vector2(look) = gamepad(
		&mut fixture,
		&mut sink,
		device,
		"Gamepad.RightStick",
		Circle::new(0.0, 0.6).into(),
	)[0] else {
		panic!("a vector");
	};
	assert!(look.x.abs() < 1e-6 && (look.y + 0.25).abs() < 1e-6, "{look:?}");
	let Value::Float(throttle) = gamepad(&mut fixture, &mut sink, device, "Gamepad.LeftTrigger", Value::Float(0.25))[0] else {
		panic!("a number");
	};
	assert!(
		(throttle - 0.5).abs() < 1e-6,
		"a square root curve lifts a quarter to a half: {throttle}"
	);
}

#[test]
fn bounded_actions_convert_as_their_vectors_do_and_stay_within_length_one() {
	let mut fixture = Fixture::new();
	let gamepad_class = register_gamepad_device_class(&mut fixture.collector);
	let gamepad = fixture.collector.create_device(&gamepad_class);
	let mut sink = fixture.sink();
	sink.actions.create(Action::new(
		"Aim",
		&[ActionBindingDescription::new("Pointer.Position")],
		Types::Circle,
	));
	sink.actions.create(Action::new(
		"Fly",
		&[
			ActionBindingDescription::new("Keyboard.Up").mapped(Axis3::new(0.0, 1.0, 0.0).into()),
			ActionBindingDescription::new("Keyboard.Right").mapped(Sphere::new(1.0, 0.0, 0.0).into()),
		],
		Types::Sphere,
	));
	sink.actions.create(Action::new(
		"Look",
		&[ActionBindingDescription::new("Gamepad.RightStick")
			.mapped(ValueMapping::new(Function::Sphere, Axis3::new(1.0, 1.0, 1.0)))],
		Types::Vector3,
	));

	// A pointer past the window's corner reaches the circle's edge along its own direction.
	fixture.record("Pointer.Position", Axis2::new(3.0, 4.0));
	assert_eq!(values(&mut fixture, &mut sink), [Value::Circle(Circle::new(0.6, 0.8))]);
	fixture.record("Pointer.Position", Axis2::new(0.25, -0.5));
	assert_eq!(values(&mut fixture, &mut sink), [Value::Circle(Circle::new(0.25, -0.5))]);

	// Vector3 and Sphere directions sum and normalize alike.
	fixture.record("Keyboard.Up", true);
	assert_eq!(values(&mut fixture, &mut sink), [Value::Sphere(Sphere::new(0.0, 1.0, 0.0))]);
	fixture.record("Keyboard.Right", true);
	let [Value::Sphere(fly)] = values(&mut fixture, &mut sink)[..] else {
		panic!("a sphere");
	};
	let diagonal = 1.0 / 2f32.sqrt();
	assert!(
		(fly.x() - diagonal).abs() < 1e-6 && (fly.y() - diagonal).abs() < 1e-6 && fly.z() == 0.0,
		"{fly:?}"
	);

	// A stick's Circle takes the spherical projection as a Vector2 does: halfway right faces along x.
	fixture.collector.record(
		SeatHandle::stub(),
		gamepad,
		TriggerReference::Name("Gamepad.RightStick"),
		Circle::new(0.5, 0.0).into(),
		None,
	);
	let [Value::Vector3(look)] = values(&mut fixture, &mut sink)[..] else {
		panic!("a vector");
	};
	assert!(
		(look.x - 1.0).abs() < 1e-6 && look.y.abs() < 1e-6 && look.z.abs() < 1e-6,
		"{look:?}"
	);
}

#[test]
fn a_quaternion_action_follows_its_quaternion_trigger_unchanged() {
	let mut fixture = Fixture::new();
	let headset_class = register_headset(&mut fixture.collector);
	let headset = fixture.collector.create_device(&headset_class);
	let mut sink = fixture.sink();
	sink.actions.create(Action::new(
		"View",
		&[ActionBindingDescription::new("Headset.Orientation")],
		Types::Quaternion,
	));

	let turned = Quaternion::from_euler_angles(0.2, -0.4, 0.1);
	let resolved = gamepad(&mut fixture, &mut sink, headset, "Headset.Orientation", turned.into());
	assert_eq!(resolved, [Value::Quaternion(turned)]);
	let extracted: Quaternion = crate::input::Extract::extract(&resolved[0]);
	assert_eq!(extracted, turned);
}

#[test]
fn a_device_class_dead_zone_and_curve_apply_where_a_binding_sets_none() {
	let mut fixture = Fixture::new();
	let gamepad_class = register_gamepad_device_class(&mut fixture.collector);
	let device = fixture.collector.create_device(&gamepad_class);
	fixture
		.collector
		.set_vector_dead_zone(gamepad_class, Some(DeadZone::new(0.3, 1.0).unwrap()));
	fixture.collector.set_response_curve(gamepad_class, Some(2.0));
	let mut sink = fixture.sink();
	let own = ValueMapping::from(Axis2::zero()).dead_zone(DeadZone::OFF).response_curve(1.0);
	for (name, binding) in [
		("Move", ActionBindingDescription::new("Gamepad.LeftStick")),
		("Look", ActionBindingDescription::new("Gamepad.RightStick").mapped(own)),
	] {
		sink.actions.create(Action::new(name, &[binding], Types::Vector2));
	}

	// The class's zone stops the left stick at 0.2, and 0.65 is halfway through it, which its curve squares. The right
	// stick's own zone and curve, which are off, let both through as they are.
	for (stick, class_shaped) in [("Gamepad.LeftStick", [0.0, 0.25]), ("Gamepad.RightStick", [0.2, 0.65])] {
		for (value, expected) in [0.2, 0.65].into_iter().zip(class_shaped) {
			let resolved = gamepad(&mut fixture, &mut sink, device, stick, Circle::new(value, 0.0).into());
			let [Value::Vector2(resolved)] = resolved[..] else {
				panic!("{stick}: {resolved:?}");
			};
			assert!(
				(resolved.x - expected).abs() < 1e-6 && resolved.y == 0.0,
				"{stick} at {value}: {resolved:?}"
			);
		}
	}
}

#[test]
fn a_device_class_keeps_its_triggers_dead_zone_apart_from_its_sticks() {
	let mut fixture = Fixture::new();
	let gamepad_class = register_gamepad_device_class(&mut fixture.collector);
	let device = fixture.collector.create_device(&gamepad_class);
	let mut sink = fixture.sink();
	sink.actions.create(Action::new(
		"Throttle",
		&[ActionBindingDescription::new("Gamepad.RightTrigger")],
		Types::Float,
	));
	sink.actions.create(Action::new(
		"Walk",
		&[ActionBindingDescription::new("Gamepad.LeftStick")],
		Types::Vector2,
	));

	// A wide stick dead zone leaves the trigger's travel whole, and zeroes a resting stick's drift.
	fixture
		.collector
		.set_vector_dead_zone(gamepad_class, Some(DeadZone::new(0.15, 1.0).unwrap()));
	assert_eq!(
		gamepad(&mut fixture, &mut sink, device, "Gamepad.RightTrigger", Value::Float(0.1)),
		[Value::Float(0.1)]
	);
	assert_eq!(
		gamepad(
			&mut fixture,
			&mut sink,
			device,
			"Gamepad.LeftStick",
			Circle::new(0.03, -0.02).into()
		),
		[Axis2::zero().into()]
	);

	// The triggers' own dead zone applies to them alone.
	fixture
		.collector
		.set_float_dead_zone(gamepad_class, Some(DeadZone::new(0.2, 1.0).unwrap()));
	assert_eq!(
		gamepad(&mut fixture, &mut sink, device, "Gamepad.RightTrigger", Value::Float(0.15)),
		[Value::Float(0.0)]
	);
}

/// Creates four Boolean actions, each pressed by the left stick pointing into one 45 degree field with `margin`, in the
/// order right, up, left, down.
fn stick_directions(sink: &mut Sink, margin: f32) -> [Handle; 4] {
	[0.0, 90.0, 180.0, 270.0].map(|center| {
		let field = AngularField::new(center, 45.0).unwrap().margin(margin).unwrap();
		sink.actions.create(Action::new(
			"Direction",
			&[ActionBindingDescription::new("Gamepad.LeftStick").mapped(ValueMapping::from(false).field(field))],
			Types::Boolean,
		))
	})
}

/// Records the left stick at (`x`, `y`) and returns which of `directions` changed, and to what.
fn point(
	fixture: &mut Fixture,
	sink: &mut Sink,
	device: DeviceHandle,
	directions: [Handle; 4],
	x: f32,
	y: f32,
) -> Vec<(usize, bool)> {
	fixture.collector.record(
		SeatHandle::stub(),
		device,
		TriggerReference::Name("Gamepad.LeftStick"),
		Circle::new(x, y).into(),
		None,
	);
	fixture
		.pull(sink, pass)
		.into_iter()
		.map(|action| {
			let index = directions.iter().position(|handle| action.handle == Some(*handle)).unwrap();
			(index, action.value == Value::Bool(true))
		})
		.collect()
}

#[test]
fn four_angular_fields_turn_a_stick_into_four_directions() {
	let mut fixture = Fixture::new();
	let gamepad_class = register_gamepad_device_class(&mut fixture.collector);
	let device = fixture.collector.create_device(&gamepad_class);
	let mut sink = fixture.sink();
	let directions = stick_directions(&mut sink, 0.0);
	let (right, up, left, down) = (0, 1, 2, 3);

	assert!(
		point(&mut fixture, &mut sink, device, directions, 0.0, 0.5).is_empty(),
		"short of the press point"
	);
	assert_eq!(point(&mut fixture, &mut sink, device, directions, 0.1, 0.9), [(up, true)]);
	assert!(
		point(&mut fixture, &mut sink, device, directions, 0.0, 1.0).is_empty(),
		"a held field publishes only edges"
	);
	// Crossing into another field releases one and presses the other; the dominant axis decides.
	assert_eq!(
		point(&mut fixture, &mut sink, device, directions, -0.9, 0.3),
		[(up, false), (left, true)]
	);
	assert_eq!(point(&mut fixture, &mut sink, device, directions, 0.0, 0.0), [(left, false)]);
	assert_eq!(point(&mut fixture, &mut sink, device, directions, 0.2, -0.8), [(down, true)]);
	assert_eq!(
		point(&mut fixture, &mut sink, device, directions, 0.4, 0.0),
		[(down, false)],
		"below the release point"
	);
	// A value exactly on the border between two fields presses neither.
	assert!(point(&mut fixture, &mut sink, device, directions, 0.7, 0.7).is_empty());
	assert_eq!(point(&mut fixture, &mut sink, device, directions, 0.9, 0.0), [(right, true)]);
}

#[test]
fn an_angular_margin_keeps_a_stick_on_a_border_from_switching_fields_back_and_forth() {
	let mut fixture = Fixture::new();
	let gamepad_class = register_gamepad_device_class(&mut fixture.collector);
	let device = fixture.collector.create_device(&gamepad_class);
	let mut sink = fixture.sink();
	let directions = stick_directions(&mut sink, 10.0);
	let (right, up) = (0, 1);
	let at = |degrees: f32| (degrees.to_radians().cos(), degrees.to_radians().sin());

	let mut turn = |degrees: f32| {
		let (x, y) = at(degrees);
		point(&mut fixture, &mut sink, device, directions, x, y)
	};

	// A released field presses only 10 degrees inside its 45 degree half-width.
	assert!(turn(50.0).is_empty(), "40 degrees from up's center");
	assert_eq!(turn(56.0), [(up, true)]);
	// A pressed field holds to its border, then the stick crosses into right's margin, which presses neither.
	assert!(turn(46.0).is_empty());
	assert_eq!(turn(40.0), [(up, false)]);
	assert!(turn(46.0).is_empty(), "wobbling back over the border doesn't press up again");
	assert_eq!(turn(33.0), [(right, true)]);
}

#[test]
fn an_angular_field_needs_a_half_width_up_to_180_and_a_margin_of_zero_or_more() {
	assert_eq!(
		AngularField::new(-90.0, 45.0).map(AngularField::bounds),
		Ok((270.0, 45.0, 0.0))
	);
	assert!(AngularField::new(0.0, 180.0).is_ok());
	for (center, half_width) in [(0.0, 0.0), (0.0, 181.0), (f32::NAN, 45.0), (0.0, f32::NAN)] {
		assert!(AngularField::new(center, half_width).is_err(), "{center}, {half_width}");
	}
	let field = AngularField::new(0.0, 45.0).unwrap();
	assert!(field.margin(44.0).is_ok());
	for margin in [-1.0, 45.0, f32::NAN] {
		assert!(field.margin(margin).is_err(), "{margin}");
	}
}
