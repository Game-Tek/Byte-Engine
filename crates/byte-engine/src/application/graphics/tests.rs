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
	assert!(set(narrow, "response-curve", 0.0).is_err(), "an exponent of 0");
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
