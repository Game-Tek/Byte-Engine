use std::time::{Duration, Instant};

use betp::packets::{
	Acknowledgement, ChallengePacket, ChallengeResponsePacket, ConnectionRequestPacket, DataPacket, DisconnectPacket,
	KeepAlivePacket, MAX_PAYLOAD_SIZE, MessagePacket, Packets, Payload,
};
use libfuzzer_sys::arbitrary::Arbitrary;

/// Every message the window allows in flight, plus one unreliable payload for each bounded operation.
const MAX_SESSION_OUTPUT_PACKETS: usize = betp::WINDOW + 64;
const MAX_OPERATIONS: usize = 64;
const MAX_BATCH_SIZE: usize = 8;
const MAX_UPDATES: usize = 512;
const RETRY_QUIESCENCE_UPDATES: usize = 9;

/// A packet source that combines malformed wire input with valid packets containing arbitrary attacker-controlled fields.
#[derive(Arbitrary, Debug)]
pub enum PacketInput {
	Raw(Vec<u8>),
	ConnectionRequest {
		client_salt: u64,
	},
	Challenge {
		client_salt: u64,
		server_salt: u64,
	},
	ChallengeResponse {
		connection_id: u64,
	},
	Data {
		connection_id: u64,
		ack: u16,
		ack_bitfield: u32,
		fill: u8,
	},
	Message {
		connection_id: u64,
		sequence: u16,
		ack: u16,
		ack_bitfield: u32,
		fill: u8,
	},
	Disconnect {
		connection_id: u64,
	},
	KeepAlive {
		connection_id: u64,
		ack: u16,
		ack_bitfield: u32,
	},
}

impl PacketInput {
	/// Converts semantic input directly and sends raw input through the production decoder.
	pub fn to_packet(&self) -> Option<Packets> {
		match self {
			Self::Raw(bytes) => betp::read_packet(bytes).ok(),
			Self::ConnectionRequest { client_salt } => Some(ConnectionRequestPacket::new(*client_salt).into()),
			Self::Challenge {
				client_salt,
				server_salt,
			} => Some(ChallengePacket::new(*client_salt, *server_salt).into()),
			Self::ChallengeResponse { connection_id } => Some(ChallengeResponsePacket::new(*connection_id).into()),
			Self::Data {
				connection_id,
				ack,
				ack_bitfield,
				fill,
			} => Some(DataPacket::new(*connection_id, Acknowledgement::new(*ack, *ack_bitfield), fuzz_payload(*fill)).into()),
			Self::Message {
				connection_id,
				sequence,
				ack,
				ack_bitfield,
				fill,
			} => Some(make_message(*connection_id, *sequence, *ack, *ack_bitfield, *fill)),
			Self::Disconnect { connection_id } => Some(DisconnectPacket::new(*connection_id).into()),
			Self::KeepAlive {
				connection_id,
				ack,
				ack_bitfield,
			} => Some(KeepAlivePacket::new(*connection_id, Acknowledgement::new(*ack, *ack_bitfield)).into()),
		}
	}
}

/// A bounded state-machine action used by both session fuzz targets.
#[derive(Arbitrary, Debug)]
pub enum Operation {
	Packet(PacketInput),
	Batch(Vec<PacketInput>),
	Send {
		reliable: bool,
		fill: u8,
	},
	Tick(u16),
	AdvanceMilliseconds(u16),
	Disconnect,
	CurrentData {
		sequence: u16,
		ack: u16,
		ack_bitfield: u32,
		fill: u8,
	},
	OtherData {
		sequence: u16,
		ack: u16,
		ack_bitfield: u32,
		fill: u8,
	},
	DuplicateCurrentData {
		sequence: u16,
		ack: u16,
		ack_bitfield: u32,
		fill: u8,
	},
	CurrentDisconnect,
	OtherDisconnect,
}

/// Decodes at most `limit` packet descriptions so a single batch has bounded work and storage.
fn make_batch(inputs: &[PacketInput], limit: usize) -> Vec<Packets> {
	inputs.iter().take(limit).filter_map(PacketInput::to_packet).collect()
}

/// Builds a reliable message whose identity is chosen relative to the session by the caller.
fn make_message(connection_id: u64, sequence: u16, ack: u16, ack_bitfield: u32, fill: u8) -> Packets {
	MessagePacket::new(
		connection_id,
		sequence,
		Acknowledgement::new(ack, ack_bitfield),
		fuzz_payload(fill),
	)
	.into()
}

/// Builds a payload of `fill` bytes whose length also follows `fill`, so fuzzing covers empty, short, and nearly
/// full payloads without changing the operation format the seed corpus encodes.
fn fuzz_payload(fill: u8) -> Payload {
	let bytes = [fill; MAX_PAYLOAD_SIZE];
	Payload::new(&bytes[..usize::from(fill) * 4]).expect("at most 1020 bytes fit a payload")
}

/// Derives an identity that is guaranteed not to equal the active session identity.
fn other_connection_id(connection_id: u64) -> u64 {
	connection_id ^ 1
}

/// Checks the bounded-output and session-identity contracts shared by both state machines.
fn observe_session_output(packets: &[Packets], connection_id: &mut Option<u64>) {
	assert!(packets.len() <= MAX_SESSION_OUTPUT_PACKETS);

	for packet in packets {
		match packet {
			Packets::ChallengeResponse(packet) => match connection_id {
				Some(expected) => assert_eq!(*expected, packet.get_connection_id()),
				None => *connection_id = Some(packet.get_connection_id()),
			},
			Packets::Data(packet) => assert_eq!(Some(packet.get_connection_id()), *connection_id),
			Packets::Message(packet) => assert_eq!(Some(packet.get_connection_id()), *connection_id),
			Packets::Disconnect(packet) => assert_eq!(Some(packet.get_connection_id()), *connection_id),
			Packets::KeepAlive(packet) => assert_eq!(Some(packet.get_connection_id()), *connection_id),
			Packets::ConnectionRequest(_) | Packets::Challenge(_) => {}
		}
	}
}

/// Adapts a client or server BETP session for the shared bounded fuzz driver.
pub trait SessionHarness {
	type Error: std::fmt::Debug;

	/// Whether a valid refresh packet is sent before testing unrelated peer traffic so timeout policy cannot be
	/// mistaken for rejection.
	const REFRESH_BEFORE_OTHER: bool;

	fn is_connected(&self) -> bool;
	fn send(&mut self, reliable: bool, payload: Payload);
	fn disconnect(&mut self);
	fn update(&mut self, packets: &[Packets], current_time: Instant) -> Result<Vec<Packets>, Self::Error>;
	fn assert_other_peer_result(result: Result<Vec<Packets>, Self::Error>);
}

/// Applies one bounded update and validates every packet emitted by the session.
fn update_session<S: SessionHarness>(
	session: &mut S,
	packets: &[Packets],
	current_time: Instant,
	connection_id: &mut Option<u64>,
	updates_left: &mut usize,
) -> Option<Result<Vec<Packets>, S::Error>> {
	if *updates_left == 0 {
		return None;
	}

	*updates_left -= 1;
	let result = session.update(packets, current_time);
	if let Ok(output) = &result {
		observe_session_output(output, connection_id);
	}
	Some(result)
}

/// Proves buffered retries stop producing work within the protocol's bounded attempt budget.
fn assert_retry_quiescence<S: SessionHarness>(session: &mut S, current_time: Instant, connection_id: &mut Option<u64>) {
	if !session.is_connected() {
		return;
	}

	for _ in 0..RETRY_QUIESCENCE_UPDATES {
		let output = session
			.update(&[], current_time)
			.expect("connected session retry drain must remain usable");
		observe_session_output(&output, connection_id);
		if output.is_empty() {
			return;
		}
	}

	panic!("session retries did not become quiescent within the bounded attempt budget");
}

/// Runs the shared bounded fuzz loop and retry-quiescence oracle against `session`.
pub fn run_session_fuzz<S: SessionHarness>(
	mut session: S,
	mut connection_id: Option<u64>,
	mut current_time: Instant,
	operations: &[Operation],
) {
	// Reserve the final update calls for the retry-quiescence oracle so every generated scenario remains globally bounded.
	let mut updates_left = MAX_UPDATES - RETRY_QUIESCENCE_UPDATES;
	let other_peer_budget = if S::REFRESH_BEFORE_OTHER { 3 } else { 2 };

	for operation in operations.iter().take(MAX_OPERATIONS) {
		match operation {
			Operation::Packet(input) => {
				let packet = input.to_packet();
				let _ = update_session(
					&mut session,
					packet.as_slice(),
					current_time,
					&mut connection_id,
					&mut updates_left,
				);
			}
			Operation::Batch(inputs) => {
				let packets = make_batch(inputs, MAX_BATCH_SIZE);
				let _ = update_session(&mut session, &packets, current_time, &mut connection_id, &mut updates_left);
			}
			Operation::Send { reliable, fill } => {
				if session.is_connected() {
					session.send(*reliable, fuzz_payload(*fill));
					assert!(session.is_connected());
				}
			}
			Operation::Tick(count) => {
				for _ in 0..usize::from(*count).min(updates_left) {
					current_time += Duration::from_millis(1);
					let _ = update_session(&mut session, &[], current_time, &mut connection_id, &mut updates_left);
				}
			}
			Operation::AdvanceMilliseconds(milliseconds) => {
				current_time += Duration::from_millis(u64::from(*milliseconds));
				let _ = update_session(&mut session, &[], current_time, &mut connection_id, &mut updates_left);
			}
			Operation::Disconnect => {
				let was_connected = session.is_connected();
				session.disconnect();
				if was_connected {
					assert!(!session.is_connected());
				}
			}
			Operation::CurrentData {
				sequence,
				ack,
				ack_bitfield,
				fill,
			} => {
				let was_connected = session.is_connected();
				let packet = make_message(connection_id.unwrap_or_default(), *sequence, *ack, *ack_bitfield, *fill);
				let result = update_session(&mut session, &[packet], current_time, &mut connection_id, &mut updates_left);
				if was_connected && result.is_some() {
					assert!(result.is_some_and(|result| result.is_ok()));
					assert!(session.is_connected());
				}
			}
			Operation::OtherData {
				sequence,
				ack,
				ack_bitfield,
				fill,
			} => {
				if session.is_connected() && updates_left >= other_peer_budget {
					let id = connection_id.expect("connected session must have a negotiated identity");
					let valid_sequence = if S::REFRESH_BEFORE_OTHER {
						let refresh = make_message(id, *sequence, *ack, *ack_bitfield, *fill);
						let result = update_session(&mut session, &[refresh], current_time, &mut connection_id, &mut updates_left);
						assert!(result.is_some_and(|result| result.is_ok()));
						assert!(session.is_connected());
						sequence.wrapping_add(1)
					} else {
						*sequence
					};

					let invalid = make_message(other_connection_id(id), *sequence, *ack, *ack_bitfield, *fill);
					let result = update_session(&mut session, &[invalid], current_time, &mut connection_id, &mut updates_left);
					S::assert_other_peer_result(result.expect("budget checked above"));
					assert!(session.is_connected());

					// Valid traffic immediately after rejected or ignored traffic proves the session remains live.
					let valid = make_message(id, valid_sequence, *ack, *ack_bitfield, *fill);
					let result = update_session(&mut session, &[valid], current_time, &mut connection_id, &mut updates_left);
					assert!(result.is_some_and(|result| result.is_ok()));
					assert!(session.is_connected());
				} else {
					let id = other_connection_id(connection_id.unwrap_or_default());
					let packet = make_message(id, *sequence, *ack, *ack_bitfield, *fill);
					let _ = update_session(&mut session, &[packet], current_time, &mut connection_id, &mut updates_left);
				}
			}
			Operation::DuplicateCurrentData {
				sequence,
				ack,
				ack_bitfield,
				fill,
			} => {
				let was_connected = session.is_connected();
				let id = connection_id.unwrap_or_default();
				let packets = [
					make_message(id, *sequence, *ack, *ack_bitfield, *fill),
					make_message(id, *sequence, *ack, *ack_bitfield, *fill),
				];
				let result = update_session(&mut session, &packets, current_time, &mut connection_id, &mut updates_left);
				if was_connected && result.is_some() {
					assert!(result.is_some_and(|result| result.is_ok()));
					assert!(session.is_connected());
				}
			}
			Operation::CurrentDisconnect => {
				if session.is_connected() && updates_left > 0 {
					let id = connection_id.expect("connected session must have a negotiated identity");
					let packet = DisconnectPacket::new(id).into();
					let result = update_session(&mut session, &[packet], current_time, &mut connection_id, &mut updates_left);

					assert!(matches!(result, Some(Ok(output)) if output.is_empty()));
					assert!(!session.is_connected());

					if updates_left > 0 {
						let result = update_session(&mut session, &[], current_time, &mut connection_id, &mut updates_left);
						assert!(
							matches!(result, Some(Ok(output)) if matches!(output.as_slice(), [Packets::Disconnect(packet)] if packet.get_connection_id() == id))
						);
					}
				} else {
					let packet = DisconnectPacket::new(connection_id.unwrap_or_default()).into();
					let _ = update_session(&mut session, &[packet], current_time, &mut connection_id, &mut updates_left);
				}
			}
			Operation::OtherDisconnect => {
				if session.is_connected() && updates_left >= other_peer_budget {
					let id = connection_id.expect("connected session must have a negotiated identity");
					let valid_sequence = if S::REFRESH_BEFORE_OTHER {
						let refresh = make_message(id, 0, 0, 0, 0);
						let result = update_session(&mut session, &[refresh], current_time, &mut connection_id, &mut updates_left);
						assert!(result.is_some_and(|result| result.is_ok()));
						assert!(session.is_connected());
						1
					} else {
						0
					};

					let invalid = DisconnectPacket::new(other_connection_id(id)).into();
					let result = update_session(&mut session, &[invalid], current_time, &mut connection_id, &mut updates_left);
					S::assert_other_peer_result(result.expect("budget checked above"));
					assert!(session.is_connected());

					let valid = make_message(id, valid_sequence, 0, 0, 0);
					let result = update_session(&mut session, &[valid], current_time, &mut connection_id, &mut updates_left);
					assert!(result.is_some_and(|result| result.is_ok()));
					assert!(session.is_connected());
				} else {
					let id = other_connection_id(connection_id.unwrap_or_default());
					let packet = DisconnectPacket::new(id).into();
					let _ = update_session(&mut session, &[packet], current_time, &mut connection_id, &mut updates_left);
				}
			}
		}
	}

	assert_retry_quiescence(&mut session, current_time, &mut connection_id);
}
