//! Manages the protocol state for one BETP server-side connection.

/// The `Session` struct preserves the protocol state for one server-side connection.
///
/// The server transport runs the handshake, then calls [`Self::accept`] and [`Self::update`] once per tick.
#[derive(Debug)]
pub struct Session {
	state: State,
	stream: Stream,
}

// Keep `Session` small on the stack so storing or moving server sessions never copies window buffers inline.
const _: () = assert!(std::mem::size_of::<Session>() <= 256);

impl Session {
	/// Creates a session with no connection. Call [`Self::accept`] once the client answers its challenge.
	pub fn new() -> Self {
		Self {
			state: State::Initial,
			stream: Stream::new(),
		}
	}

	/// Accepts a connection after its challenge response has been validated by
	/// the server transport.
	///
	/// The next [`Self::update`] sends a keepalive unless a payload goes out first. Either one tells the client
	/// that the server accepted it.
	pub fn accept(&mut self, connection_id: u64, current_time: Instant) {
		self.state = State::Connected {
			id: connection_id,
			last_seen: current_time,
		};
		self.stream.reset();
	}

	/// Handles the packets received since the last call and returns the packets to send now.
	///
	/// Call it on every application tick, with or without packets, so the session can resend unacknowledged
	/// messages, send keepalives, and end a connection whose client has gone quiet for [`crate::TIMEOUT`]. Read the
	/// payloads it delivered with [`Self::drain_received`].
	pub fn update(&mut self, packets: &[Packets], current_time: Instant) -> Vec<Packets> {
		match &mut self.state {
			State::Initial | State::Disconnected => Vec::new(),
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
						return Vec::new();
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
					return vec![DisconnectPacket::new(id).into()];
				}

				self.stream.flush(id, current_time)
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
					return Vec::new();
				}

				if last_sent.is_none_or(|last| current_time.duration_since(last) >= RETRY_INTERVAL) {
					*last_sent = Some(current_time);
					*sent += 1;
					if *sent >= MAX_DISCONNECT_RETRIES {
						self.state = State::Disconnected;
					}
					return vec![DisconnectPacket::new(id).into()];
				}

				Vec::new()
			}
		}
	}

	/// Queues a payload for the client, returning `false` if the session is not connected or the outbound queue is full.
	///
	/// Reliable payloads are resent until the client acknowledges them and arrive in the order they were queued.
	/// Unreliable payloads are sent once.
	pub fn send(&mut self, reliable: bool, data: Payload) -> bool {
		if !self.is_connected() {
			return false;
		}
		self.stream.send(reliable, data)
	}

	/// Removes and returns the payloads the client sent, reliable ones in order.
	pub fn drain_received(&mut self) -> impl Iterator<Item = Payload> + '_ {
		self.stream.drain_received()
	}

	/// Starts a voluntary disconnect from the client and discards any unsent outbound payloads.
	///
	/// Reconnect the session with [`Self::accept`] before sending or receiving more data.
	pub fn disconnect(&mut self) {
		match self.state {
			State::Initial => self.stream.clear_outbound(),
			State::Connected { id, .. } => {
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

	/// Returns whether the session is currently connected to a client.
	pub fn is_connected(&self) -> bool {
		matches!(self.state, State::Connected { .. })
	}

	/// Returns whether the connection has ended, by either side or by a timeout.
	///
	/// Discard this session or call [`Self::accept`] to reuse it for a new connection.
	pub fn has_ended(&self) -> bool {
		matches!(self.state, State::Disconnecting { .. } | State::Disconnected)
	}

	/// Returns the active connection ID while the session is connected.
	pub fn connection_id(&self) -> Option<u64> {
		match self.state {
			State::Connected { id, .. } => Some(id),
			_ => None,
		}
	}
}

impl Default for Session {
	fn default() -> Self {
		Self::new()
	}
}

/// The `State` enum identifies the current phase of a server-side session.
#[derive(Debug, Clone, Copy)]
pub enum State {
	/// The session has no connection yet.
	Initial,
	/// The session can send and receive payloads.
	Connected {
		/// The established connection ID.
		id: u64,
		/// The last time a packet was received from the client.
		last_seen: Instant,
	},
	/// The session is ending the connection and emitting bounded disconnect notices.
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

	fn keep_alive(connection_id: u64) -> Packets {
		KeepAlivePacket::new(connection_id, Acknowledgement::default()).into()
	}

	fn data(connection_id: u64) -> Packets {
		DataPacket::new(connection_id, Acknowledgement::default(), Payload::filled(0)).into()
	}

	#[test]
	fn an_accepted_connection_is_confirmed_at_once_then_kept_alive_once_per_interval() {
		let start = Instant::now();
		let mut session = Session::new();
		assert!(!session.has_ended());
		session.accept(7, start);
		assert!(!session.has_ended());

		assert_eq!(session.update(&[], start), vec![keep_alive(7)]);
		assert_eq!(session.update(&[], start + KEEPALIVE_INTERVAL / 2), Vec::new());
		assert_eq!(session.update(&[], start + KEEPALIVE_INTERVAL), vec![keep_alive(7)]);
	}

	#[test]
	fn a_payload_queued_at_acceptance_confirms_the_connection_without_a_keepalive() {
		let start = Instant::now();
		let mut session = Session::new();
		session.accept(7, start);
		assert!(session.send(false, Payload::filled(1)));

		assert!(matches!(session.update(&[], start)[..], [Packets::Data(_)]));
	}

	#[test]
	fn a_clients_message_is_delivered_and_acknowledged() {
		let start = Instant::now();
		let mut session = Session::new();
		session.accept(7, start);
		session.update(&[], start);
		let message = MessagePacket::new(7, 0, Acknowledgement::default(), Payload::filled(3)).into();

		let sent = session.update(&[message], start);

		assert_eq!(session.drain_received().collect::<Vec<_>>(), [Payload::filled(3)]);
		assert_eq!(sent, [KeepAlivePacket::new(7, Acknowledgement::new(0, 1)).into()]);
	}

	#[test]
	fn wrong_disconnect_is_ignored_and_matching_disconnect_transitions() {
		let now = Instant::now();
		let mut session = Session::new();
		session.accept(7, now);

		assert_eq!(session.update(&[DisconnectPacket::new(8).into()], now), vec![keep_alive(7)]);
		assert!(session.is_connected());
		assert!(!session.has_ended());
		assert_eq!(session.update(&[DisconnectPacket::new(7).into()], now), Vec::new());
		assert!(!session.is_connected());
		assert!(session.has_ended());
		assert_eq!(session.update(&[], now), vec![DisconnectPacket::new(7).into()]);
	}

	#[test]
	fn timeout_boundary_disconnects_only_after_the_configured_duration_and_emits_disconnect_immediately() {
		let start = Instant::now();
		let mut session = Session::new();
		session.accept(7, start);

		session.update(&[], start + TIMEOUT);
		assert!(session.is_connected());
		assert!(!session.has_ended());

		let timeout_tick = start + TIMEOUT + Duration::from_nanos(1);
		assert_eq!(session.update(&[], timeout_tick), vec![DisconnectPacket::new(7).into()]);
		assert!(!session.is_connected());
		assert!(session.has_ended());

		// Subsequent disconnect emissions are paced and stop after MAX_DISCONNECT_RETRIES.
		assert_eq!(session.update(&[], timeout_tick + RETRY_INTERVAL / 2), Vec::new());
		for step in 1..u32::from(MAX_DISCONNECT_RETRIES) {
			assert_eq!(
				session.update(&[], timeout_tick + RETRY_INTERVAL * step),
				vec![DisconnectPacket::new(7).into()]
			);
		}
		assert_eq!(
			session.update(&[], timeout_tick + RETRY_INTERVAL * u32::from(MAX_DISCONNECT_RETRIES)),
			Vec::new()
		);
		assert!(session.has_ended());
	}

	#[test]
	fn unauthenticated_packets_do_not_refresh_connection_timeout() {
		let start = Instant::now();
		let mut session = Session::new();
		session.accept(7, start);

		let packets = [
			data(8),
			DisconnectPacket::new(8).into(),
			keep_alive(8),
			ChallengePacket::new(1, 2).into(),
		];
		session.update(&packets, start + Duration::from_secs(4));
		assert_eq!(
			session.update(&[], start + Duration::from_secs(6)),
			vec![DisconnectPacket::new(7).into()]
		);

		assert!(!session.is_connected());
		assert!(session.has_ended());
		assert_eq!(session.drain_received().count(), 0);
	}

	#[test]
	fn matching_data_and_keepalives_refresh_connection_timeout() {
		let start = Instant::now();
		for packet in [data(7), keep_alive(7)] {
			let mut session = Session::new();
			session.accept(7, start);

			session.update(&[packet], start + Duration::from_secs(4));
			session.update(&[], start + Duration::from_secs(6));

			assert!(session.is_connected());
			assert!(!session.has_ended());
		}
	}

	#[test]
	fn send_is_rejected_before_accept_and_after_disconnect_and_disconnect_stops_emitting() {
		let start = Instant::now();
		let mut session = Session::new();
		assert!(!session.send(true, Payload::filled(1)));
		assert!(!session.send(false, Payload::filled(2)));

		session.accept(7, start);
		assert!(session.send(true, Payload::filled(3)));
		session.disconnect();
		assert!(session.has_ended());
		assert!(!session.is_connected());
		assert!(!session.send(true, Payload::filled(4)));
		assert!(!session.send(false, Payload::filled(5)));

		for step in 0..u32::from(MAX_DISCONNECT_RETRIES) {
			assert_eq!(
				session.update(&[], start + RETRY_INTERVAL * step),
				vec![DisconnectPacket::new(7).into()]
			);
		}
		assert_eq!(
			session.update(&[], start + RETRY_INTERVAL * u32::from(MAX_DISCONNECT_RETRIES)),
			Vec::new()
		);
		assert!(session.has_ended());
	}
}

use std::time::Instant;

use crate::{
	MAX_DISCONNECT_RETRIES, RETRY_INTERVAL, TIMEOUT,
	packets::{DisconnectPacket, Packets, Payload},
	stream::Stream,
};
