#![no_main]

mod support;

use std::{convert::Infallible, time::Instant};

use betp::{
	packets::{Packets, Payload},
	server::Session,
};
use libfuzzer_sys::{arbitrary::Arbitrary, fuzz_target};
use support::{Operation, SessionHarness, run_session_fuzz};

/// The server lifecycle state selected after transport-owned handshake validation.
#[derive(Arbitrary, Debug)]
enum StartingState {
	Initial,
	Accepted,
	Disconnecting,
}

/// The `Input` struct exists to describe a bounded server lifecycle under hostile traffic.
#[derive(Arbitrary, Debug)]
struct Input {
	state: StartingState,
	connection_id: u64,
	operations: Vec<Operation>,
}

impl SessionHarness for Session {
	type Error = Infallible;

	const REFRESH_BEFORE_OTHER: bool = true;

	fn is_connected(&self) -> bool {
		Session::is_connected(self)
	}

	fn send(&mut self, reliable: bool, payload: Payload) {
		Session::send(self, reliable, payload);
	}

	fn disconnect(&mut self) {
		Session::disconnect(self);
	}

	fn update(&mut self, packets: &[Packets], current_time: Instant) -> Result<Vec<Packets>, Self::Error> {
		Ok(Session::update(self, packets, current_time))
	}

	fn assert_other_peer_result(result: Result<Vec<Packets>, Self::Error>) {
		assert!(result.is_ok());
	}
}

/// Builds a real post-handshake server session without moving transport-owned handshake policy into BETP.
fn make_session(state: &StartingState, connection_id: u64, current_time: Instant) -> (Session, Option<u64>) {
	let mut session = Session::new();
	if matches!(state, StartingState::Initial) {
		return (session, None);
	}

	session.accept(connection_id, current_time);
	if matches!(state, StartingState::Disconnecting) {
		session.disconnect();
	}

	(session, Some(connection_id))
}

fuzz_target!(|input: Input| {
	let current_time = Instant::now();
	let (session, connection_id) = make_session(&input.state, input.connection_id, current_time);
	run_session_fuzz(session, connection_id, current_time, &input.operations);
});
