use super::*;

#[test]
fn gamepad_analog_settings_keep_each_dead_zone_in_order_and_the_curve_above_zero() {
	use crate::configuration::{ConfigurationValue, apply_setting};
	let set = |analog, name, value: f64| {
		apply_setting(
			analog,
			GAMEPAD_SETTINGS,
			GAMEPAD_CONFIGURATION,
			name,
			&ConfigurationValue::Float(value),
		)
		.map(|(analog, _)| {
			(
				analog.stick_dead_zone.bounds(),
				analog.trigger_dead_zone.bounds(),
				analog.curve,
			)
		})
	};
	let narrow = GamepadAnalog {
		stick_dead_zone: input::DeadZone::new(0.1, 0.5).unwrap(),
		..GamepadAnalog::DEFAULT
	};

	// Sticks start with a dead zone and triggers without one.
	assert_eq!(
		set(GamepadAnalog::DEFAULT, "response-curve", 1.0),
		Ok(((0.15, 1.0), (0.0, 1.0), 1.0))
	);
	assert_eq!(
		set(GamepadAnalog::DEFAULT, "trigger-dead-zone.inner", 0.05),
		Ok(((0.15, 1.0), (0.05, 1.0), 1.0))
	);
	assert_eq!(set(narrow, "stick-dead-zone.outer", 0.9), Ok(((0.1, 0.9), (0.0, 1.0), 1.0)));
	assert!(
		set(narrow, "stick-dead-zone.inner", 0.5).is_err(),
		"an inner bound at the outer one"
	);
	assert!(
		set(narrow, "stick-dead-zone.outer", 0.05).is_err(),
		"an outer bound below the inner one"
	);
	assert!(set(narrow, "trigger-dead-zone.outer", 1.5).is_err(), "an outer bound above 1");
	assert_eq!(set(narrow, "response-curve", 2.0), Ok(((0.1, 0.5), (0.0, 1.0), 2.0)));
	assert_eq!(set(narrow, "response-curve", 10.0), Ok(((0.1, 0.5), (0.0, 1.0), 10.0)));
	assert!(set(narrow, "response-curve", 0.0).is_err(), "an exponent of 0");
	assert!(set(narrow, "response-curve", 10.1).is_err(), "an exponent above 10");
	assert!(set(narrow, "response-curve", 1e38).is_err(), "an extreme exponent");
	assert!(set(narrow, "response-curve", f64::INFINITY).is_err(), "infinite exponent");
}

#[test]
fn gamepad_actuation_settings_keep_the_release_point_below_the_press_point() {
	use crate::configuration::{ConfigurationValue, apply_setting};
	let set = |analog, name, value: f64| {
		apply_setting(
			analog,
			GAMEPAD_SETTINGS,
			GAMEPAD_CONFIGURATION,
			name,
			&ConfigurationValue::Float(value),
		)
		.map(|(analog, _)| analog.actuation.bounds())
	};

	assert_eq!(set(GamepadAnalog::DEFAULT, "actuation.press", 0.75), Ok((0.75, 0.45)));
	assert_eq!(set(GamepadAnalog::DEFAULT, "actuation.release", 0.25), Ok((0.55, 0.25)));
	assert!(
		set(GamepadAnalog::DEFAULT, "actuation.press", 0.4).is_err(),
		"a press point below the release one"
	);
	assert!(
		set(GamepadAnalog::DEFAULT, "actuation.release", 0.55).is_err(),
		"a release point at the press one"
	);
	assert!(
		set(GamepadAnalog::DEFAULT, "actuation.press", 1.5).is_err(),
		"a press point above 1"
	);
}

#[test]
fn idle_wait_runs_now_waits_for_the_earliest_deadline_or_waits_for_events() {
	use ghi::platform::window::Wait;
	let now = std::time::Instant::now();
	let soon = now + std::time::Duration::from_millis(5);
	let later = now + std::time::Duration::from_millis(50);
	assert_eq!(idle_wait(true, None, None, now), Wait::Immediate);
	assert_eq!(idle_wait(false, None, None, now), Wait::Forever);
	assert_eq!(idle_wait(false, Some(now), None, now), Wait::Immediate);
	assert_eq!(idle_wait(false, Some(later), None, now), Wait::Until(later));
	assert_eq!(idle_wait(false, Some(later), Some(soon), now), Wait::Until(soon));
	assert_eq!(idle_wait(false, None, Some(soon), now), Wait::Until(soon));
}

#[test]
fn unattended_period_is_one_frame_at_the_given_rate_and_a_missing_rate_stops_startup() {
	assert_eq!(unattended_period(None), None);
	assert_eq!(
		unattended_period(Some(&Parameter::new("unattended", "50"))),
		Some(std::time::Duration::from_millis(20))
	);
	for rate in ["", "0"] {
		let stopped = std::panic::catch_unwind(|| unattended_period(Some(&Parameter::new("unattended", rate))));
		assert!(stopped.is_err(), "{rate:?} is no rendering rate");
	}
}

#[test]
fn next_frame_deadline_keeps_the_rate_and_moves_after_a_stall() {
	let start = std::time::Instant::now();
	let period = std::time::Duration::from_millis(20);
	let overslept = start + std::time::Duration::from_millis(1);
	let stalled = start + std::time::Duration::from_millis(100);

	// Oversleeping a deadline does not push later deadlines back.
	assert_eq!(next_frame_deadline(start, period, overslept), start + period);
	// A stall restarts the schedule instead of owing the missed ticks.
	assert_eq!(next_frame_deadline(start, period, stalled), stalled);
}

#[test]
fn frame_delta_passes_ordinary_intervals_and_caps_waits_and_stalls() {
	let pace = MediaTime::from_micros(16_667);
	let frame = MediaTime::from_micros(20_000);
	let stall = MediaTime::from_seconds(1);

	// A tick that neither waited nor stalled steps by what it measured.
	assert_eq!(frame_delta(frame, pace, false), (frame, frame));
	// A stall advances the clock in full but steps systems by at most four paces.
	assert_eq!(frame_delta(stall, pace, false), (pace * STALL_FRAMES, stall));
	// An idle wait steps by at most one pace, while the clock still advances by the whole wait.
	assert_eq!(frame_delta(stall, pace, true), (pace, stall));
	assert_eq!(frame_delta(frame, pace, true), (pace, frame));
}

#[test]
fn simulation_steps_accumulate_without_drift_and_drop_the_debt_past_the_frame_budget() {
	let step = MediaTime::from_frames(1, 60).expect("expected test value");
	let delta = MediaTime::from_frames(1, 144).expect("expected test value");
	let mut pending = MediaTime::ZERO;
	let mut simulated = MediaTime::ZERO;

	for _ in 0..1_000 {
		pending += delta;
		let (steps, remainder) = simulation_steps(pending, step, 8);
		pending = remainder;
		simulated += step * i64::from(steps);
	}

	// Every frame's delta ends up either simulated or still pending, however the frame rate divides the step.
	assert_eq!(simulated + pending, delta * 1_000);

	// Debt past the frame budget is dropped.
	assert_eq!(simulation_steps(step * 20 + step / 2, step, 8), (8, step / 2));
}

#[test]
fn rates_are_tied_within_a_small_reported_difference() {
	let frame = |rate| MediaTime::from_frames(1, rate).expect("expected test value");

	assert!(rates_are_tied(frame(60), frame(60)));
	assert!(rates_are_tied(frame(60), MediaTime::from_seconds_f64(1.0 / 59.94)));
	assert!(!rates_are_tied(frame(60), frame(30)));
	assert!(!rates_are_tied(frame(60), frame(144)));
}

#[test]
fn startup_parameters_queue_only_configuration_under_the_prefix() {
	let configuration = Configuration::new();
	let port = configuration.register(RENDER_PASS_CONFIGURATION);
	let parameters = [
		Parameter::new("render.pass.bloom", "bypassed"),
		Parameter::new("audio.master.gain", "0.5"),
	];

	queue_startup_parameters(&parameters, &configuration, RENDER_PASS_CONFIGURATION);

	let update = port.read().expect("render-pass startup configuration");

	assert_eq!(update.parameter(), "bloom");
	assert_eq!(update.value(), &crate::configuration::ConfigurationValue::from("bypassed"));
	assert!(port.read().is_none());
	assert_eq!(configuration.events().len(), 1);
}

#[test]
fn paired_gamepad_settings_apply_regardless_of_key_order_in_a_batch() {
	use crate::configuration::{ConfigurationUpdateState, ConfigurationValue};

	// Alphabetical order: `actuation.press` before `actuation.release` when lowering both below old release (0.45).
	let configuration = Configuration::new();
	let port = configuration.register(GAMEPAD_CONFIGURATION);
	let press = configuration.update("input.gamepad.actuation.press", ConfigurationValue::Float(0.3));
	let release = configuration.update("input.gamepad.actuation.release", ConfigurationValue::Float(0.2));
	let mut analog = GamepadAnalog::DEFAULT;
	drain_gamepad_analog(&mut analog, &port);
	assert_eq!(analog.actuation.bounds(), (0.3, 0.2));
	assert!(matches!(configuration.event(press).unwrap().state(), ConfigurationUpdateState::Set { .. }));
	assert!(matches!(configuration.event(release).unwrap().state(), ConfigurationUpdateState::Set { .. }));

	// Reverse order when raising both above old press (0.3): `release` before `press`.
	let release2 = configuration.update("input.gamepad.actuation.release", ConfigurationValue::Float(0.7));
	let press2 = configuration.update("input.gamepad.actuation.press", ConfigurationValue::Float(0.8));
	drain_gamepad_analog(&mut analog, &port);
	assert_eq!(analog.actuation.bounds(), (0.8, 0.7));
	assert!(matches!(configuration.event(release2).unwrap().state(), ConfigurationUpdateState::Set { .. }));
	assert!(matches!(configuration.event(press2).unwrap().state(), ConfigurationUpdateState::Set { .. }));

	// Disjoint dead-zone shift: `inner` before `outer` and `outer` before `inner`.
	analog.stick_dead_zone = input::DeadZone::new(0.15, 0.4).unwrap();
	let inner = configuration.update("input.gamepad.stick-dead-zone.inner", ConfigurationValue::Float(0.6));
	let outer = configuration.update("input.gamepad.stick-dead-zone.outer", ConfigurationValue::Float(0.8));
	drain_gamepad_analog(&mut analog, &port);
	assert_eq!(analog.stick_dead_zone.bounds(), (0.6, 0.8));
	assert!(matches!(configuration.event(inner).unwrap().state(), ConfigurationUpdateState::Set { .. }));
	assert!(matches!(configuration.event(outer).unwrap().state(), ConfigurationUpdateState::Set { .. }));

	let outer2 = configuration.update("input.gamepad.stick-dead-zone.outer", ConfigurationValue::Float(0.3));
	let inner2 = configuration.update("input.gamepad.stick-dead-zone.inner", ConfigurationValue::Float(0.1));
	drain_gamepad_analog(&mut analog, &port);
	assert_eq!(analog.stick_dead_zone.bounds(), (0.1, 0.3));
	assert!(matches!(configuration.event(outer2).unwrap().state(), ConfigurationUpdateState::Set { .. }));
	assert!(matches!(configuration.event(inner2).unwrap().state(), ConfigurationUpdateState::Set { .. }));

	// A genuinely invalid pair still rejects the out-of-order bound.
	let bad_press = configuration.update("input.gamepad.actuation.press", ConfigurationValue::Float(0.2));
	let ok_release = configuration.update("input.gamepad.actuation.release", ConfigurationValue::Float(0.3));
	drain_gamepad_analog(&mut analog, &port);
	assert_eq!(analog.actuation.bounds(), (0.8, 0.3));
	assert!(matches!(configuration.event(bad_press).unwrap().state(), ConfigurationUpdateState::NotSet { .. }));
	assert!(matches!(configuration.event(ok_release).unwrap().state(), ConfigurationUpdateState::Set { .. }));
}

#[test]
fn rate_parameters_and_step_guards_reject_extreme_or_non_positive_values() {
	assert_eq!(parse_rate_hz(None), None);
	assert_eq!(parse_rate_hz(Some(&Parameter::new("max-frame-rate", "60"))), Some(60.0));
	assert_eq!(parse_rate_hz(Some(&Parameter::new("simulation-rate", "0.1"))), Some(0.1));
	assert_eq!(parse_rate_hz(Some(&Parameter::new("simulation-rate", "10000"))), Some(10_000.0));

	for invalid in ["", "0", "-60", "NaN", "inf", "-inf", "1e-308", "1e308", "0.05", "10000.1", "fast"] {
		assert_eq!(
			parse_rate_hz(Some(&Parameter::new("simulation-rate", invalid))),
			None,
			"rate {invalid:?} must be rejected"
		);
		let stopped = std::panic::catch_unwind(|| unattended_period(Some(&Parameter::new("unattended", invalid))));
		assert!(stopped.is_err(), "unattended {invalid:?} must be rejected");
	}

	// Non-positive simulation steps return cleanly without dividing by zero.
	assert_eq!(simulation_steps(MediaTime::from_millis(16), MediaTime::ZERO, 8), (0, MediaTime::ZERO));
	assert_eq!(
		simulation_steps(MediaTime::from_millis(16), MediaTime::from_ticks(-10), 8),
		(0, MediaTime::ZERO)
	);

	// Huge rate differences do not overflow `rates_are_tied`.
	assert!(!rates_are_tied(MediaTime::from_ticks(1), MediaTime::MAX));
	assert!(!rates_are_tied(MediaTime::MAX, MediaTime::from_ticks(1)));
	assert!(!rates_are_tied(MediaTime::ZERO, MediaTime::from_millis(16)));
}

#[test]
fn sequence_camera_cuts_do_not_override_active_debug_camera_and_restore_latest_shot_on_release() {
	use crate::core::handle::Handle;

	let main_window = Handle::new();
	let secondary_window = Handle::new();
	let gameplay_camera = Handle::new();
	let shot_1_camera = Handle::new();
	let shot_2_camera = Handle::new();
	let shot_3_camera = Handle::new();
	let other_window_camera = Handle::new();
	let debug_camera = Handle::new();

	let mut state = MainWindowCamera::default();
	state.register_window(main_window, Some(gameplay_camera));
	assert_eq!(state.game_camera, Some(gameplay_camera));

	// Before the editor takes over, shot 1 switches the main window normally and updates `game_camera`.
	assert_eq!(
		state.route_window_camera(main_window, shot_1_camera),
		Some((main_window, shot_1_camera))
	);
	assert_eq!(state.game_camera, Some(shot_1_camera));

	// Editor activates the debug camera override on the main window.
	assert_eq!(state.activate_debug_camera(debug_camera), Some((main_window, debug_camera)));
	assert_eq!(state.active_camera(None), Some(debug_camera));
	// Subsequent updates while already active do not re-emit a camera switch.
	assert_eq!(state.activate_debug_camera(debug_camera), None);

	// Sequence cuts to shot 2 while the editor camera is active: must NOT snap the main window,
	// while still tracking shot 2 as the game's latest camera.
	assert_eq!(state.route_window_camera(main_window, shot_2_camera), None);
	assert_eq!(state.game_camera, Some(shot_2_camera));
	assert_eq!(state.active_camera(None), Some(debug_camera));

	// Other windows are unaffected by the main window's debug camera override.
	assert_eq!(
		state.route_window_camera(secondary_window, other_window_camera),
		Some((secondary_window, other_window_camera))
	);

	// Releasing the debug camera restores the sequence's latest shot camera (`shot_2_camera`), not the stale initial one.
	assert_eq!(state.release_debug_camera(), Some((main_window, shot_2_camera)));
	assert_eq!(state.active_camera(None), Some(shot_2_camera));

	// Once released, further sequence cuts switch the main window normally again.
	assert_eq!(
		state.route_window_camera(main_window, shot_3_camera),
		Some((main_window, shot_3_camera))
	);
	assert_eq!(state.game_camera, Some(shot_3_camera));
}
