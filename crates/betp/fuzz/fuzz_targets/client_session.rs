#![no_main]

mod support;

use std::time::Instant;

use betp::{
	client::{Errors, Session},
	packets::{Acknowledgement, ChallengePacket, KeepAlivePacket, Packets, Payload},
};
use libfuzzer_sys::{arbitrary::Arbitrary, fuzz_target};
use support::{Operation, SessionHarness, run_session_fuzz};

/// The reachable client lifecycle state selected before hostile operations are applied.
#[derive(Arbitrary, Debug)]
enum StartingState {
	Initial,
	Initiating,
	Connecting,
	Connected,
	Disconnecting,
}

/// The `Input` struct exists to describe a bounded client lifecycle under hostile traffic.
#[derive(Arbitrary, Debug)]
struct Input {
	state: StartingState,
	client_salt: u64,
	server_salt: u64,
	operations: Vec<Operation>,
}

impl SessionHarness for Session {
	type Error = Errors;

	const REFRESH_BEFORE_OTHER: bool = false;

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
		Session::update(self, packets, current_time)
	}

	fn assert_other_peer_result(result: Result<Vec<Packets>, Self::Error>) {
		assert!(matches!(result, Err(Errors::BadConnectionId)));
	}
}

/// Builds a real session in the selected state without duplicating any client transition logic in the harness.
fn make_session(state: &StartingState, client_salt: u64, server_salt: u64, current_time: Instant) -> (Session, Option<u64>) {
	let mut session = Session::new();
	if matches!(state, StartingState::Initial) {
		return (session, None);
	}

	session.connect(client_salt);
	if matches!(state, StartingState::Initiating) {
		return (session, None);
	}

	let connection_id = client_salt ^ server_salt;
	let challenge = ChallengePacket::new(client_salt, server_salt).into();

	assert!(session.update(&[challenge], current_time).is_ok());
	if matches!(state, StartingState::Connecting) {
		return (session, Some(connection_id));
	}

	// The server's first keepalive confirms the connection.
	assert!(
		session
			.update(
				&[KeepAlivePacket::new(connection_id, Acknowledgement::default()).into()],
				current_time
			)
			.is_ok()
	);
	assert!(session.is_connected());
	if matches!(state, StartingState::Disconnecting) {
		session.disconnect();
	}

	(session, Some(connection_id))
}

fuzz_target!(|input: Input| {
	let current_time = Instant::now();
	let (session, connection_id) = make_session(&input.state, input.client_salt, input.server_salt, current_time);
	run_session_fuzz(session, connection_id, current_time, &input.operations);
});
