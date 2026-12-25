//! Manages the protocol state for one BETP client connection.

/// The `Session` struct preserves the protocol state for one client connection.
pub struct Session {
	state: State,
	stream: Stream,
}

// Keep `Session` small on the stack so creating or moving client sessions never copies window buffers inline.
const _: () = assert!(std::mem::size_of::<Session>() <= 256);

impl Session {
	/// Creates an idle session in the [`State::Initial`] state.
	///
	/// Call [`Session::connect`] to start a connection.
	pub fn new() -> Self {
		Self {
			state: State::Initial,
			stream: Stream::new(),
		}
	}

	/// Transitions an idle session into handshake initiation using the caller-provided client `salt`.
	///
	/// Next, call [`Self::update`] on every application tick to drive the handshake and exchange payloads.
	pub fn connect(&mut self, salt: u64) {
		if let State::Initial = self.state {
			self.state = State::InitiatingConnection {
				salt,
				since: None,
				last_sent: None,
			}
		}
	}

	/// Handles the packets received since the last call and returns the packets to send now.
	///
	/// Call it on every application tick, with or without packets, so the session can resend unacknowledged
	/// messages, send keepalives, and end a connection whose server has gone quiet for [`crate::TIMEOUT`]. Read the
	/// payloads it delivered with [`Self::drain_received`].
	pub fn update(&mut self, packets: &[Packets], current_time: Instant) -> Result<Vec<Packets>, Errors> {
		match &mut self.state {
			State::Initial | State::Disconnected => Ok(Vec::new()),
			State::InitiatingConnection {
				salt,
				since,
				last_sent,
			} => {
				let salt = *salt;
				let since = *since.get_or_insert(current_time);
				let mut saw_bad_salt = false;

				for packet in packets {
					if let Packets::Challenge(challenge_packet) = packet {
						if salt == challenge_packet.get_client_salt() {
							let id = challenge_packet.get_client_salt() ^ challenge_packet.get_server_salt();
							self.state = State::Connecting {
								id,
								since: current_time,
								last_sent: Some(current_time),
							};

							return Ok(vec![ChallengeResponsePacket::new(id).into()]);
						}
						saw_bad_salt = true;
					}
				}

				if current_time.duration_since(since) > TIMEOUT {
					self.state = State::Disconnected;
					self.stream.clear_outbound();
					return Ok(Vec::new());
				}

				if saw_bad_salt {
					return Err(Errors::BadSalt);
				}

				if last_sent.is_none_or(|last| current_time.duration_since(last) >= RETRY_INTERVAL) {
					*last_sent = Some(current_time);
					return Ok(vec![ConnectionRequestPacket::new(salt).into()]);
				}

				Ok(Vec::new())
			}
			State::Connecting { id, since, last_sent } => {
				let id = *id;

				// The server only sends on this connection once it has accepted a challenge response. Until then any
				// response may have been lost, so resend it on each retry interval.
				if packets.iter().any(|packet| packet.connection_id() == Some(id)) {
					self.state = State::Connected {
						id,
						last_seen: current_time,
					};
					// The confirming packets may carry payloads or acknowledgements, so handle them as a connected session.
					return self.update(packets, current_time);
				}

				if current_time.duration_since(*since) > TIMEOUT {
					// The server may have accepted without any confirmation arriving, so tell it the attempt ended.
					self.state = State::Disconnecting {
						id,
						since: Some(current_time),
						last_sent: Some(current_time),
						sent: 1,
					};
					self.stream.clear_outbound();
					return Ok(vec![DisconnectPacket::new(id).into()]);
				}

				if last_sent.is_none_or(|last| current_time.duration_since(last) >= RETRY_INTERVAL) {
					*last_sent = Some(current_time);
					return Ok(vec![ChallengeResponsePacket::new(id).into()]);
				}

				Ok(Vec::new())
			}
			State::Connected { id, last_seen } => {
				let id = *id;
				for packet in packets {
					// Only packets for this session may mutate delivery, acknowledgement state, or liveness.
					if packet.connection_id() != Some(id) {
						continue;
					}
					if let Packets::Disconnect(_) = packet {
						self.state = State::Disconnecting {
							id,
							since: Some(current_time),
							last_sent: None,
							sent: 0,
						};
						self.stream.clear_outbound();
						return Ok(Vec::new());
					}

					self.stream.receive(packet);
					*last_seen = current_time;
				}

				if current_time.duration_since(*last_seen) > TIMEOUT {
					self.state = State::Disconnecting {
						id,
						since: Some(current_time),
						last_sent: Some(current_time),
						sent: 1,
					};
					self.stream.clear_outbound();
					return Ok(vec![DisconnectPacket::new(id).into()]);
				}

				Ok(self.stream.flush(id, current_time))
			}
			State::Disconnecting {
				id,
				since,
				last_sent,
				sent,
			} => {
				let id = *id;
				let since = *since.get_or_insert(current_time);
				if *sent >= MAX_DISCONNECT_RETRIES || current_time.duration_since(since) > TIMEOUT {
					self.state = State::Disconnected;
					return Ok(Vec::new());
				}

				if last_sent.is_none_or(|last| current_time.duration_since(last) >= RETRY_INTERVAL) {
					*last_sent = Some(current_time);
					*sent += 1;
					if *sent >= MAX_DISCONNECT_RETRIES {
						self.state = State::Disconnected;
					}
					return Ok(vec![DisconnectPacket::new(id).into()]);
				}

				Ok(Vec::new())
			}
		}
	}

	/// Queues a payload for the server, returning `false` if the session has ended or the outbound queue is full.
	///
	/// Reliable payloads are resent until the server acknowledges them and arrive in the order they were queued.
	/// Unreliable payloads are sent once. Payloads queued before the connection is established go out once it is.
	pub fn send(&mut self, reliable: bool, data: Payload) -> bool {
		if self.has_ended() {
			return false;
		}
		self.stream.send(reliable, data)
	}

	/// Removes and returns the payloads the server sent, reliable ones in order.
	pub fn drain_received(&mut self) -> impl Iterator<Item = Payload> + '_ {
		self.stream.drain_received()
	}

	/// Starts a voluntary disconnect from the server and discards any unsent outbound payloads.
	///
	/// Works during handshake initiation, confirmation, and established connections. Create a new session to reconnect.
	pub fn disconnect(&mut self) {
		match self.state {
			State::Initial => self.stream.clear_outbound(),
			State::InitiatingConnection { .. } => {
				self.state = State::Disconnected;
				self.stream.clear_outbound();
			}
			State::Connecting { id, .. } | State::Connected { id, .. } => {
				self.state = State::Disconnecting {
					id,
					since: None,
					last_sent: None,
					sent: 0,
				};
				self.stream.clear_outbound();
			}
			State::Disconnecting { .. } | State::Disconnected => {}
		}
	}

	/// Returns whether the handshake succeeded and the session is still open.
	pub fn is_connected(&self) -> bool {
		matches!(self.state, State::Connected { .. })
	}

	/// Returns whether the connection or the attempt to make it has ended, by either side or by a timeout.
	///
	/// Reconnect with a new session.
	pub fn has_ended(&self) -> bool {
		matches!(self.state, State::Disconnecting { .. } | State::Disconnected)
	}
}

impl Default for Session {
	fn default() -> Self {
		Self::new()
	}
}

/// The `State` enum identifies the current phase of a client session.
pub enum State {
	/// The client is idle and can start a connection.
	Initial,
	/// The client is waiting for the server's challenge.
	InitiatingConnection {
		/// A generated salt value used for the connection request.
		salt: u64,
		/// When the first handshake tick ran, which bounds how long the client waits for a challenge.
		since: Option<Instant>,
		/// When the last connection request was sent, pacing retries by [`crate::RETRY_INTERVAL`].
		last_sent: Option<Instant>,
	},
	/// The client sent its challenge response and is waiting for confirmation.
	Connecting {
		/// The connection ID generated from the challenge response.
		id: u64,
		/// When the challenge arrived, which bounds how long the client waits for confirmation.
		since: Instant,
		/// When the last challenge response was sent, pacing retries by [`crate::RETRY_INTERVAL`].
		last_sent: Option<Instant>,
	},
	/// The client can send and receive payloads.
	Connected {
		/// The established connection ID.
		id: u64,
		/// The last time a packet was received from the server.
		last_seen: Instant,
	},
	/// The client is ending the connection and emitting bounded disconnect notices.
	Disconnecting {
		/// The connection ID being disconnected.
		id: u64,
		/// When disconnecting began, bounding how long disconnect notices continue.
		since: Option<Instant>,
		/// When the last disconnect notice was sent, pacing retries by [`crate::RETRY_INTERVAL`].
		last_sent: Option<Instant>,
		/// How many disconnect notices have already been sent.
		sent: u8,
	},
	/// The connection has ended completely and emits no further packets.
	Disconnected,
}

#[cfg(test)]
mod tests {
	use std::time::Duration;

	use super::*;
	use crate::{
		KEEPALIVE_INTERVAL, MAX_DISCONNECT_RETRIES, RETRY_INTERVAL,
		packets::{Acknowledgement, ChallengePacket, DataPacket, KeepAlivePacket, MessagePacket},
	};

	/// Returns a session that answered the server's challenge for `connection_id` and awaits confirmation.
	fn challenged_session(connection_id: u64, start: Instant) -> Session {
		let client_salt = 5;
		let mut session = Session::new();
		session.connect(client_salt);
		session
			.update(
				&[ChallengePacket::new(client_salt, client_salt ^ connection_id).into()],
				start,
			)
			.unwrap();
		session
	}

	fn keep_alive(connection_id: u64) -> Packets {
		KeepAlivePacket::new(connection_id, Acknowledgement::default()).into()
	}

	fn connected_session(connection_id: u64, start: Instant) -> Session {
		let mut session = challenged_session(connection_id, start);
		session.update(&[keep_alive(connection_id)], start).unwrap();
		assert!(session.is_connected());
		session
	}

	#[test]
	fn test_establish_connection() {
		let start = Instant::now();
		let mut session = Session::new();

		session.connect(0);

		assert_eq!(session.update(&[], start), Ok(vec![ConnectionRequestPacket::new(0).into()]));
		assert_eq!(
			session.update(&[ChallengePacket::new(0, 0).into()], start),
			Ok(vec![ChallengeResponsePacket::new(0).into()])
		);
		assert!(!session.is_connected());

		// Confirmation answers with a keepalive, which tells the server the client is listening.
		assert_eq!(session.update(&[keep_alive(0)], start), Ok(vec![keep_alive(0)]));
		assert!(session.is_connected());
	}

	#[test]
	fn connection_identity_uses_xor_when_salts_have_overlapping_bits() {
		let start = Instant::now();
		let mut session = Session::new();
		session.connect(7);

		assert_eq!(
			session.update(&[ChallengePacket::new(7, 3).into()], start),
			Ok(vec![ChallengeResponsePacket::new(4).into()])
		);
	}

	#[test]
	fn the_challenge_response_is_resent_on_retry_interval_until_the_server_confirms_the_connection() {
		let start = Instant::now();
		let mut session = challenged_session(7, start);

		// Another connection's traffic does not confirm this one, and retries stay paced by RETRY_INTERVAL.
		assert_eq!(session.update(&[keep_alive(8)], start), Ok(Vec::new()));
		assert_eq!(session.update(&[], start + RETRY_INTERVAL / 2), Ok(Vec::new()));
		assert_eq!(
			session.update(&[], start + RETRY_INTERVAL),
			Ok(vec![ChallengeResponsePacket::new(7).into()])
		);
		assert!(!session.is_connected());

		session.update(&[keep_alive(7)], start + RETRY_INTERVAL).unwrap();

		assert!(session.is_connected());
	}

	#[test]
	fn a_confirming_message_is_delivered_and_payloads_queued_while_connecting_go_out() {
		let start = Instant::now();
		let mut session = challenged_session(7, start);
		assert!(session.send(true, Payload::filled(2)));
		let confirmation = MessagePacket::new(7, 0, Acknowledgement::default(), Payload::filled(1)).into();

		let sent = session.update(&[confirmation], start).unwrap();

		assert!(
			matches!(&sent[..], [Packets::Message(message)] if message.get_acknowledgement() == Acknowledgement::new(0, 1))
		);
		assert_eq!(session.drain_received().collect::<Vec<_>>(), [Payload::filled(1)]);
	}

	#[test]
	fn an_unconfirmed_connection_ends_after_the_timeout_and_emits_disconnect_immediately() {
		let start = Instant::now();
		let mut session = challenged_session(7, start);

		session.update(&[], start + TIMEOUT).unwrap();
		assert!(!session.has_ended());
		let timeout_tick = start + TIMEOUT + Duration::from_nanos(1);
		assert_eq!(
			session.update(&[], timeout_tick),
			Ok(vec![DisconnectPacket::new(7).into()])
		);

		assert!(session.has_ended());
		assert!(!session.is_connected());
		// Subsequent disconnect retries are paced and stop after MAX_DISCONNECT_RETRIES.
		assert_eq!(session.update(&[], timeout_tick + RETRY_INTERVAL / 2), Ok(Vec::new()));
		for step in 1..u32::from(MAX_DISCONNECT_RETRIES) {
			assert_eq!(
				session.update(&[], timeout_tick + RETRY_INTERVAL * step),
				Ok(vec![DisconnectPacket::new(7).into()])
			);
		}
		assert_eq!(
			session.update(&[], timeout_tick + RETRY_INTERVAL * u32::from(MAX_DISCONNECT_RETRIES)),
			Ok(Vec::new())
		);
	}

	#[test]
	fn wrong_disconnect_is_ignored_and_matching_disconnect_transitions() {
		let start = Instant::now();
		let mut session = connected_session(7, start);

		assert_eq!(session.update(&[DisconnectPacket::new(8).into()], start), Ok(Vec::new()));
		assert!(session.is_connected());
		assert_eq!(session.update(&[DisconnectPacket::new(7).into()], start), Ok(Vec::new()));
		assert!(session.has_ended());
		assert_eq!(session.update(&[], start), Ok(vec![DisconnectPacket::new(7).into()]));
	}

	#[test]
	fn an_idle_connection_sends_a_keepalive_once_per_interval() {
		let start = Instant::now();
		let mut session = connected_session(7, start);

		assert_eq!(session.update(&[], start + KEEPALIVE_INTERVAL / 2), Ok(Vec::new()));
		assert_eq!(session.update(&[], start + KEEPALIVE_INTERVAL), Ok(vec![keep_alive(7)]));
		assert_eq!(session.update(&[], start + KEEPALIVE_INTERVAL * 3 / 2), Ok(Vec::new()));
	}

	#[test]
	fn a_silent_server_ends_the_connection_after_the_timeout() {
		let start = Instant::now();
		let mut session = connected_session(7, start);

		session.update(&[], start + TIMEOUT).unwrap();
		assert!(session.is_connected());
		assert_eq!(
			session.update(&[], start + TIMEOUT + Duration::from_nanos(1)),
			Ok(vec![DisconnectPacket::new(7).into()])
		);
		assert!(!session.is_connected());
		assert!(session.has_ended());
	}

	#[test]
	fn only_matching_traffic_keeps_the_connection_alive() {
		let start = Instant::now();
		let mut session = connected_session(7, start);
		let heard = start + Duration::from_secs(4);
		let data = DataPacket::new(8, Acknowledgement::default(), Payload::filled(0)).into();

		assert!(session.update(&[data], heard).is_ok());
		assert!(session.update(&[keep_alive(8)], heard).is_ok());
		assert_eq!(session.drain_received().count(), 0);
		session.update(&[keep_alive(7)], heard).unwrap();
		session.update(&[], start + Duration::from_secs(6)).unwrap();

		assert!(session.is_connected());
	}

	#[test]
	fn unreachable_server_times_out_and_paces_connection_requests() {
		let start = Instant::now();
		let mut session = Session::new();
		session.connect(42);

		assert_eq!(session.update(&[], start), Ok(vec![ConnectionRequestPacket::new(42).into()]));
		assert_eq!(session.update(&[], start + RETRY_INTERVAL / 2), Ok(Vec::new()));
		assert_eq!(
			session.update(&[], start + RETRY_INTERVAL),
			Ok(vec![ConnectionRequestPacket::new(42).into()])
		);
		assert!(!session.has_ended());

		session.update(&[], start + TIMEOUT).unwrap();
		assert!(!session.has_ended());
		assert_eq!(session.update(&[], start + TIMEOUT + Duration::from_nanos(1)), Ok(Vec::new()));
		assert!(session.has_ended());
		assert!(!session.is_connected());
		// Once timed out without a connection ID, no further packets are emitted.
		assert_eq!(session.update(&[], start + TIMEOUT * 2), Ok(Vec::new()));
	}

	#[test]
	fn spoofed_challenges_do_not_drop_valid_challenge_or_prevent_handshake_timeout() {
		let start = Instant::now();
		let mut session = Session::new();
		session.connect(11);
		session.update(&[], start).unwrap();

		// A bad salt followed by a matching challenge in the same batch must still transition cleanly.
		let mixed = [
			ChallengePacket::new(999, 1).into(),
			ChallengePacket::new(11, 22).into(),
		];
		assert_eq!(
			session.update(&mixed, start + Duration::from_millis(10)),
			Ok(vec![ChallengeResponsePacket::new(11 ^ 22).into()])
		);

		// Under a bad-salt flood with no matching challenge, TIMEOUT must still end the attempt.
		let mut flooded = Session::new();
		flooded.connect(11);
		flooded.update(&[], start).unwrap();
		assert_eq!(
			flooded.update(&[ChallengePacket::new(999, 1).into()], start + Duration::from_secs(1)),
			Err(Errors::BadSalt)
		);
		assert_eq!(
			flooded.update(
				&[ChallengePacket::new(999, 1).into()],
				start + TIMEOUT + Duration::from_nanos(1)
			),
			Ok(Vec::new())
		);
		assert!(flooded.has_ended());
	}

	#[test]
	fn mismatched_packets_in_connecting_and_connected_batches_never_drop_valid_packets_or_skip_timeout_or_flush() {
		let start = Instant::now();
		let mut session = challenged_session(7, start);
		assert!(session.send(true, Payload::filled(9)));

		// A wrong-ID packet before the confirming message must not half-transition or drop the confirming message.
		let batch = [
			DataPacket::new(8, Acknowledgement::default(), Payload::filled(0xFF)).into(),
			MessagePacket::new(7, 0, Acknowledgement::default(), Payload::filled(1)).into(),
		];
		let sent = session.update(&batch, start).unwrap();
		assert!(session.is_connected());
		assert_eq!(session.drain_received().collect::<Vec<_>>(), [Payload::filled(1)]);
		assert!(
			matches!(&sent[..], [Packets::Message(message)] if message.get_acknowledgement() == Acknowledgement::new(0, 1))
		);

		// A wrong-ID packet between two valid messages must not drop the second message or skip ACK flush.
		let mixed = [
			MessagePacket::new(7, 1, Acknowledgement::new(0, 1), Payload::filled(2)).into(),
			DataPacket::new(99, Acknowledgement::default(), Payload::filled(0xEE)).into(),
			MessagePacket::new(7, 2, Acknowledgement::new(0, 1), Payload::filled(3)).into(),
		];
		let ack_tick = start + Duration::from_millis(10);
		let flushed = session.update(&mixed, ack_tick).unwrap();
		assert_eq!(
			session.drain_received().collect::<Vec<_>>(),
			[Payload::filled(2), Payload::filled(3)]
		);
		assert!(
			matches!(&flushed[..], [Packets::KeepAlive(ka)] if ka.get_acknowledgement() == Acknowledgement::new(2, 0b111))
		);

		// Spoofed wrong-ID packets at timeout must not prevent timeout or keepalive flush.
		let spoof = [DataPacket::new(99, Acknowledgement::default(), Payload::filled(0xDD)).into()];
		assert_eq!(
			session.update(&spoof, ack_tick + KEEPALIVE_INTERVAL),
			Ok(vec![KeepAlivePacket::new(7, Acknowledgement::new(2, 0b111)).into()])
		);
		assert_eq!(
			session.update(&spoof, ack_tick + TIMEOUT + Duration::from_nanos(1)),
			Ok(vec![DisconnectPacket::new(7).into()])
		);
		assert!(session.has_ended());
	}

	#[test]
	fn disconnect_works_during_handshake_and_stops_accepting_sends() {
		let start = Instant::now();

		// Disconnect during InitiatingConnection transitions straight to Disconnected with no packets.
		let mut initiating = Session::new();
		initiating.connect(5);
		assert!(initiating.send(true, Payload::filled(1)));
		initiating.disconnect();
		assert!(initiating.has_ended());
		assert!(!initiating.send(true, Payload::filled(2)));
		assert!(!initiating.send(false, Payload::filled(3)));
		assert_eq!(initiating.update(&[], start), Ok(Vec::new()));

		// Disconnect during Connecting emits bounded DisconnectPacket notices and discards queued sends.
		let mut connecting = challenged_session(7, start);
		assert!(connecting.send(true, Payload::filled(1)));
		connecting.disconnect();
		assert!(connecting.has_ended());
		assert!(!connecting.send(true, Payload::filled(2)));
		for step in 0..u32::from(MAX_DISCONNECT_RETRIES) {
			assert_eq!(
				connecting.update(&[], start + RETRY_INTERVAL * step),
				Ok(vec![DisconnectPacket::new(7).into()])
			);
		}
		assert_eq!(
			connecting.update(&[], start + RETRY_INTERVAL * u32::from(MAX_DISCONNECT_RETRIES)),
			Ok(Vec::new())
		);
	}

	#[test]
	fn disconnecting_stops_emitting_after_timeout_even_with_fewer_ticks() {
		let start = Instant::now();
		let mut session = connected_session(7, start);
		session.disconnect();
		assert_eq!(session.update(&[], start), Ok(vec![DisconnectPacket::new(7).into()]));
		assert_eq!(
			session.update(&[], start + TIMEOUT + Duration::from_nanos(1)),
			Ok(Vec::new())
		);
		assert_eq!(session.update(&[], start + TIMEOUT * 2), Ok(Vec::new()));
	}
}

use std::time::Instant;

use crate::{
	MAX_DISCONNECT_RETRIES, RETRY_INTERVAL, TIMEOUT,
	client::Errors,
	packets::{ChallengeResponsePacket, ConnectionRequestPacket, DisconnectPacket, Packets, Payload},
	stream::Stream,
};
