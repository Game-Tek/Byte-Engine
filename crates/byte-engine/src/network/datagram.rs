//! Pure BETP datagram processing for engine-owned transports.
//!
//! Socket and channel adapters can pass raw datagrams through these pipelines
//! before exposing application payloads. BETP remains the sans-I/O protocol
//! layer and decides delivery; this module owns framing and endpoint routing.

use std::time::Instant;

use betp::{
	PacketReadError,
	client::{Errors as ClientSessionError, Session as ClientSession},
	packets::{ChallengePacket, Packets, Payload},
	server::Session as ServerSession,
};

/// The largest canonical BETP wire packet, including its header.
pub const MAX_BETP_DATAGRAM_SIZE: usize = betp::MAX_PACKET_SIZE;

/// The `EncodedDatagram` struct provides transport adapters with one canonical
/// BETP packet and its exact wire length.
#[derive(Clone, PartialEq, Eq)]
pub struct EncodedDatagram {
	bytes: [u8; MAX_BETP_DATAGRAM_SIZE],
	len: usize,
}

impl EncodedDatagram {
	/// Encodes one typed packet without allocating storage for its bytes.
	pub fn encode(packet: Packets) -> Self {
		let len = packet.wire_size();
		let mut bytes = [0; MAX_BETP_DATAGRAM_SIZE];
		// A payload holds at most `MAX_PAYLOAD_SIZE` bytes, so every typed packet fits its own wire size.
		betp::write_packet(&mut bytes[..len], packet).expect("A typed BETP packet fits its wire size.");
		Self { bytes, len }
	}

	/// Returns the encoded packet without unused capacity.
	pub fn as_bytes(&self) -> &[u8] {
		&self.bytes[..self.len]
	}

	/// Returns the encoded packet length.
	pub fn len(&self) -> usize {
		self.len
	}

	/// Returns whether the encoded packet contains no bytes.
	pub fn is_empty(&self) -> bool {
		self.len == 0
	}
}

impl std::fmt::Debug for EncodedDatagram {
	fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
		formatter
			.debug_struct("EncodedDatagram")
			.field("len", &self.len)
			.finish_non_exhaustive()
	}
}

/// The `DatagramOutcome` enum gives transport adapters a bounded, typed result
/// for routing one peer datagram.
///
/// Payloads are not part of the outcome: one datagram can complete a run of reliable messages, so read them with
/// the pipeline's `drain_received` after each call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DatagramOutcome {
	/// The server accepted a client's handshake and established a session with this connection identifier. A
	/// client learns of its own connection through [`ClientDatagramPipeline::is_connected`] instead.
	Connected {
		/// The established connection identifier.
		id: u64,
	},
	/// A validated disconnect or timeout ended this session.
	Disconnected {
		/// The ended connection identifier, or `None` when a client handshake timed out before receiving a challenge.
		id: Option<u64>,
	},
	/// The packet was valid protocol traffic but produced no application event.
	Handled,
	/// The packet was rejected before it could become application-visible.
	Dropped(DatagramDrop),
}

/// The `DatagramDrop` enum helps transport adapters measure and contain invalid
/// peer traffic without turning it into an application failure.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DatagramDrop {
	/// The datagram exceeds every canonical BETP packet size.
	TooLarge {
		/// The received datagram length.
		actual: usize,
	},
	/// The datagram is not a canonical BETP packet.
	Decode(PacketReadError),
	/// The packet is not valid for this endpoint or lifecycle state.
	UnexpectedPacket,
	/// Session data arrived before a connection was established.
	SessionNotEstablished,
	/// The packet belongs to a different connection.
	ConnectionIdMismatch,
	/// The BETP client session rejected the packet.
	ClientSession(ClientSessionError),
}

/// Generates the shared inherent datagram pipeline methods for endpoints backed by a BETP `session` field.
macro_rules! impl_datagram_pipeline {
	($($ty:ident),+ $(,)?) => {
		$(
			impl $ty {
				/// Returns whether this endpoint has an established session.
				pub fn is_connected(&self) -> bool {
					self.session.is_connected()
				}

				/// Returns whether this session or handshake attempt has ended, by either side or by a timeout.
				pub fn has_ended(&self) -> bool {
					self.session.has_ended()
				}

				/// Routes one raw datagram through decoding and session validation before exposing any payload.
				pub fn process_datagram(
					&mut self,
					datagram: &[u8],
					current_time: Instant,
					outbound: &mut Vec<EncodedDatagram>,
				) -> DatagramOutcome {
					outbound.clear();
					let packet = match decode_datagram(datagram) {
						Ok(packet) => packet,
						Err(reason) => return DatagramOutcome::Dropped(reason),
					};
					match packet {
						packet @ (Packets::Data(_) | Packets::Message(_) | Packets::KeepAlive(_) | Packets::Disconnect(_)) => {
							let Some(id) = self.session_connection_id() else {
								return DatagramOutcome::Dropped(DatagramDrop::SessionNotEstablished);
							};
							if packet.connection_id() != Some(id) {
								return DatagramOutcome::Dropped(DatagramDrop::ConnectionIdMismatch);
							}
							let disconnect = matches!(packet, Packets::Disconnect(_));
							let packets = match self.update_session(std::slice::from_ref(&packet), current_time) {
								Ok(packets) => packets,
								Err(reason) => return DatagramOutcome::Dropped(reason),
							};
							encode_packets(packets, outbound);
							if disconnect {
								DatagramOutcome::Disconnected { id: Some(id) }
							} else {
								DatagramOutcome::Handled
							}
						}
						packet => self.handle_handshake(packet, current_time, outbound),
					}
				}

				/// Advances handshake, retry, keepalive, and timeout work when no datagram was received.
				pub fn advance(&mut self, current_time: Instant, outbound: &mut Vec<EncodedDatagram>) -> DatagramOutcome {
					outbound.clear();
					let was_ended = self.has_ended();
					let active_id = self.session_connection_id();
					let packets = match self.update_session(&[], current_time) {
						Ok(packets) => packets,
						Err(reason) => return DatagramOutcome::Dropped(reason),
					};
					encode_packets(packets, outbound);
					if !was_ended && self.has_ended() {
						DatagramOutcome::Disconnected { id: active_id }
					} else {
						DatagramOutcome::Handled
					}
				}

				/// Queues one application payload for reliable or unreliable delivery, returning `false` when the
				/// session cannot accept more outbound data.
				pub fn send(&mut self, reliable: bool, data: Payload) -> bool {
					self.session.send(reliable, data)
				}

				/// Removes and returns the payloads delivered so far, reliable ones in the order they were sent.
				pub fn drain_received(&mut self) -> impl Iterator<Item = Payload> + '_ {
					self.session.drain_received()
				}
			}
		)+
	};
}

/// The `ClientDatagramPipeline` struct isolates untrusted wire input from a
/// client application's accepted-payload boundary.
pub struct ClientDatagramPipeline {
	session: ClientSession,
	connection_id: Option<u64>,
}

impl ClientDatagramPipeline {
	/// Creates a client pipeline and begins a connection using the caller-owned salt.
	pub fn new(client_salt: u64) -> Self {
		let mut session = ClientSession::new();
		session.connect(client_salt);

		Self {
			session,
			connection_id: None,
		}
	}

	/// Returns the active connection identifier after the handshake completes.
	pub fn connection_id(&self) -> Option<u64> {
		self.connection_id.filter(|_| self.session.is_connected())
	}

	/// Returns the negotiated connection identifier while connecting or connected, until the session ends.
	pub(crate) fn session_connection_id(&self) -> Option<u64> {
		// The first packet the server sends on this connection is what confirms it, so it must reach the
		// session before `is_connected` turns true.
		self.connection_id.filter(|_| !self.session.has_ended())
	}

	fn update_session(&mut self, packets: &[Packets], current_time: Instant) -> Result<Vec<Packets>, DatagramDrop> {
		self.session
			.update(packets, current_time)
			.map_err(DatagramDrop::ClientSession)
	}

	fn handle_handshake(
		&mut self,
		packet: Packets,
		current_time: Instant,
		outbound: &mut Vec<EncodedDatagram>,
	) -> DatagramOutcome {
		match packet {
			Packets::Challenge(challenge) if self.connection_id.is_none() && !self.session.has_ended() => {
				let id = challenge.get_client_salt() ^ challenge.get_server_salt();
				let packets = match self.update_session(std::slice::from_ref(&Packets::Challenge(challenge)), current_time) {
					Ok(packets) => packets,
					Err(reason) => return DatagramOutcome::Dropped(reason),
				};
				encode_packets(packets, outbound);
				if self.session.has_ended() {
					return DatagramOutcome::Disconnected { id: None };
				}
				self.connection_id = Some(id);
				DatagramOutcome::Handled
			}
			_ => DatagramOutcome::Dropped(DatagramDrop::UnexpectedPacket),
		}
	}
}

/// The `ServerDatagramPipeline` struct gives one engine-owned peer route an
/// isolated handshake, session, and application delivery boundary.
pub struct ServerDatagramPipeline {
	session: ServerSession,
	server_salt: u64,
	pending_client_salt: Option<u64>,
}

impl ServerDatagramPipeline {
	/// Creates a server pipeline that challenges peers with the supplied salt.
	pub fn new(server_salt: u64) -> Self {
		Self {
			session: ServerSession::new(),
			server_salt,
			pending_client_salt: None,
		}
	}

	/// Returns the active connection identifier after the handshake completes.
	pub fn connection_id(&self) -> Option<u64> {
		self.session.connection_id()
	}

	fn session_connection_id(&self) -> Option<u64> {
		self.session.connection_id()
	}

	fn update_session(&mut self, packets: &[Packets], current_time: Instant) -> Result<Vec<Packets>, DatagramDrop> {
		Ok(self.session.update(packets, current_time))
	}

	fn handle_handshake(
		&mut self,
		packet: Packets,
		current_time: Instant,
		outbound: &mut Vec<EncodedDatagram>,
	) -> DatagramOutcome {
		if self.session.is_connected() || self.session.has_ended() {
			return DatagramOutcome::Dropped(DatagramDrop::UnexpectedPacket);
		}

		match packet {
			Packets::ConnectionRequest(request) => {
				let client_salt = request.get_client_salt();
				match self.pending_client_salt {
					None => self.pending_client_salt = Some(client_salt),
					// Allow retries of the same handshake request, but reject salt changes to prevent
					// connection-id forging and handshake disruption once `server_salt` is known.
					Some(existing) if existing == client_salt => {}
					Some(_) => return DatagramOutcome::Dropped(DatagramDrop::UnexpectedPacket),
				}
				outbound.push(EncodedDatagram::encode(
					ChallengePacket::new(client_salt, self.server_salt).into(),
				));
				DatagramOutcome::Handled
			}
			Packets::ChallengeResponse(response) => {
				let id = response.get_connection_id();
				let expected_id = self.pending_client_salt.map(|client_salt| client_salt ^ self.server_salt);
				if expected_id != Some(id) {
					return DatagramOutcome::Dropped(DatagramDrop::ConnectionIdMismatch);
				}

				self.session.accept(id, current_time);
				self.pending_client_salt = None;
				DatagramOutcome::Connected { id }
			}
			_ => DatagramOutcome::Dropped(DatagramDrop::UnexpectedPacket),
		}
	}
}

impl_datagram_pipeline!(ClientDatagramPipeline, ServerDatagramPipeline);

impl Default for ServerDatagramPipeline {
	fn default() -> Self {
		Self::new(crate::network::random_salt())
	}
}

/// Rejects oversized input early, then delegates canonical framing to BETP.
fn decode_datagram(datagram: &[u8]) -> Result<Packets, DatagramDrop> {
	if datagram.len() > MAX_BETP_DATAGRAM_SIZE {
		return Err(DatagramDrop::TooLarge { actual: datagram.len() });
	}

	betp::read_packet(datagram).map_err(DatagramDrop::Decode)
}

/// Serializes every session output into reusable, exact-length datagrams.
fn encode_packets(packets: Vec<Packets>, outbound: &mut Vec<EncodedDatagram>) {
	outbound.extend(packets.into_iter().map(EncodedDatagram::encode));
}

#[cfg(test)]
mod tests {
	use std::time::Duration;

	use betp::packets::{
		Acknowledgement, ChallengeResponsePacket, ConnectionRequestPacket, DataPacket, DisconnectPacket, MessagePacket,
	};

	use super::*;
	use crate::network::payload;

	const CLIENT_SALT: u64 = 0x1122_3344_5566_7788;
	const SERVER_SALT: u64 = 0x8877_6655_4433_2211;
	const CONNECTION_ID: u64 = CLIENT_SALT ^ SERVER_SALT;

	fn wire(packet: Packets) -> EncodedDatagram {
		EncodedDatagram::encode(packet)
	}

	/// Establishes both pipelines entirely through their raw datagram boundary.
	fn connected_pair(now: Instant) -> (ClientDatagramPipeline, ServerDatagramPipeline) {
		let mut client = ClientDatagramPipeline::new(CLIENT_SALT);
		let mut server = ServerDatagramPipeline::new(SERVER_SALT);
		let mut client_output = Vec::new();
		let mut server_output = Vec::new();

		assert_eq!(client.advance(now, &mut client_output), DatagramOutcome::Handled);
		assert_eq!(client_output.len(), 1);
		assert_eq!(
			server.process_datagram(client_output[0].as_bytes(), now, &mut server_output),
			DatagramOutcome::Handled
		);
		assert_eq!(server_output.len(), 1);
		assert_eq!(
			client.process_datagram(server_output[0].as_bytes(), now, &mut client_output),
			DatagramOutcome::Handled
		);
		assert_eq!(client_output.len(), 1);
		assert_eq!(
			server.process_datagram(client_output[0].as_bytes(), now, &mut server_output),
			DatagramOutcome::Connected { id: CONNECTION_ID }
		);
		// The server's first keepalive confirms the connection to the client.
		server.advance(now, &mut server_output);
		assert_eq!(
			client.process_datagram(server_output[0].as_bytes(), now, &mut client_output),
			DatagramOutcome::Handled
		);
		assert!(client.is_connected());

		(client, server)
	}

	#[test]
	fn handshake_uses_exact_canonical_datagram_lengths() {
		let now = Instant::now();
		let mut client = ClientDatagramPipeline::new(CLIENT_SALT);
		let mut server = ServerDatagramPipeline::new(SERVER_SALT);
		let mut client_output = Vec::new();
		let mut server_output = Vec::new();

		client.advance(now, &mut client_output);

		assert_eq!(client_output[0].len(), 13);
		server.process_datagram(client_output[0].as_bytes(), now, &mut server_output);

		assert_eq!(server_output[0].len(), 21);
		client.process_datagram(server_output[0].as_bytes(), now, &mut client_output);

		assert_eq!(client_output[0].len(), 13);
	}

	fn data(connection_id: u64, fill: u8) -> EncodedDatagram {
		wire(DataPacket::new(connection_id, Acknowledgement::default(), payload(fill)).into())
	}

	fn message(sequence: u16, fill: u8) -> EncodedDatagram {
		wire(MessagePacket::new(CONNECTION_ID, sequence, Acknowledgement::default(), payload(fill)).into())
	}

	#[test]
	fn payload_datagrams_are_as_long_as_their_payload() {
		let short = Payload::new(&[1, 2, 3]).unwrap();

		assert_eq!(
			wire(DataPacket::new(CONNECTION_ID, Acknowledgement::default(), short).into()).len(),
			19 + 3
		);
		assert_eq!(
			wire(MessagePacket::new(CONNECTION_ID, 0, Acknowledgement::default(), short).into()).len(),
			21 + 3
		);
	}

	#[test]
	fn pre_handshake_data_never_becomes_application_visible() {
		let now = Instant::now();
		let mut client = ClientDatagramPipeline::new(CLIENT_SALT);
		let mut server = ServerDatagramPipeline::new(SERVER_SALT);
		let mut outbound = Vec::new();
		let datagram = data(CONNECTION_ID, 7);

		assert_eq!(
			client.process_datagram(datagram.as_bytes(), now, &mut outbound),
			DatagramOutcome::Dropped(DatagramDrop::SessionNotEstablished)
		);
		assert_eq!(
			server.process_datagram(datagram.as_bytes(), now, &mut outbound),
			DatagramOutcome::Dropped(DatagramDrop::SessionNotEstablished)
		);
		assert!(outbound.is_empty());
		assert_eq!(client.drain_received().count() + server.drain_received().count(), 0);
	}

	#[test]
	fn wrong_session_data_is_dropped_and_later_matching_data_is_delivered() {
		let now = Instant::now();
		let (mut client, mut server) = connected_pair(now);
		let mut outbound = Vec::new();
		let wrong = data(!CONNECTION_ID, 1);
		let matching = data(CONNECTION_ID, 2);

		assert_eq!(
			client.process_datagram(wrong.as_bytes(), now, &mut outbound),
			DatagramOutcome::Dropped(DatagramDrop::ConnectionIdMismatch)
		);
		assert_eq!(
			server.process_datagram(wrong.as_bytes(), now, &mut outbound),
			DatagramOutcome::Dropped(DatagramDrop::ConnectionIdMismatch)
		);
		assert_eq!(
			client.process_datagram(matching.as_bytes(), now, &mut outbound),
			DatagramOutcome::Handled
		);
		assert_eq!(
			server.process_datagram(matching.as_bytes(), now, &mut outbound),
			DatagramOutcome::Handled
		);
		assert_eq!(client.drain_received().collect::<Vec<_>>(), [payload(2)]);
		assert_eq!(server.drain_received().collect::<Vec<_>>(), [payload(2)]);
	}

	#[test]
	fn messages_are_delivered_once_and_in_sequence_order_across_datagrams() {
		let now = Instant::now();
		let (mut client, mut server) = connected_pair(now);
		let mut outbound = Vec::new();

		for datagram in [message(1, 1), message(1, 1), message(0, 0)] {
			client.process_datagram(datagram.as_bytes(), now, &mut outbound);
			server.process_datagram(datagram.as_bytes(), now, &mut outbound);
		}

		for received in [client.drain_received().collect::<Vec<_>>(), server.drain_received().collect()] {
			assert_eq!(received, [payload(0), payload(1)]);
		}
	}

	#[test]
	fn a_message_beyond_the_receive_window_is_not_delivered() {
		let now = Instant::now();
		let (mut client, mut server) = connected_pair(now);
		let mut outbound = Vec::new();
		let ahead = message(2_000, 6);

		client.process_datagram(ahead.as_bytes(), now, &mut outbound);
		server.process_datagram(ahead.as_bytes(), now, &mut outbound);

		assert_eq!(client.drain_received().count() + server.drain_received().count(), 0);
	}

	#[test]
	fn malformed_and_oversized_datagrams_have_typed_peer_local_outcomes() {
		let now = Instant::now();
		let mut server = ServerDatagramPipeline::new(SERVER_SALT);
		let mut outbound = vec![wire(betp::packets::ConnectionRequestPacket::new(CLIENT_SALT).into())];

		assert!(matches!(
			server.process_datagram(b"not BETP", now, &mut outbound),
			DatagramOutcome::Dropped(DatagramDrop::Decode(_))
		));
		assert!(outbound.is_empty());
		assert_eq!(
			server.process_datagram(&[0; MAX_BETP_DATAGRAM_SIZE + 1], now, &mut outbound),
			DatagramOutcome::Dropped(DatagramDrop::TooLarge {
				actual: MAX_BETP_DATAGRAM_SIZE + 1,
			})
		);
	}

	#[test]
	fn default_server_pipeline_uses_fresh_random_salts() {
		let now = Instant::now();
		let request = wire(ConnectionRequestPacket::new(CLIENT_SALT).into());
		let mut first = ServerDatagramPipeline::default();
		let mut second = ServerDatagramPipeline::default();
		let mut out_a = Vec::new();
		let mut out_b = Vec::new();

		assert_eq!(
			first.process_datagram(request.as_bytes(), now, &mut out_a),
			DatagramOutcome::Handled
		);
		assert_eq!(
			second.process_datagram(request.as_bytes(), now, &mut out_b),
			DatagramOutcome::Handled
		);

		let Packets::Challenge(challenge_a) = betp::read_packet(out_a[0].as_bytes()).unwrap() else {
			panic!("expected challenge packet");
		};
		let Packets::Challenge(challenge_b) = betp::read_packet(out_b[0].as_bytes()).unwrap() else {
			panic!("expected challenge packet");
		};
		assert_ne!(challenge_a.get_server_salt(), challenge_b.get_server_salt());
		assert_ne!(challenge_a.get_server_salt(), 0x4254_4550);
	}

	#[test]
	fn pending_handshake_rejects_mismatched_client_salt_and_prevents_connection_id_forging() {
		let now = Instant::now();
		let mut server = ServerDatagramPipeline::new(SERVER_SALT);
		let mut outbound = Vec::new();

		// Legitimate client begins handshake and learns `SERVER_SALT` from the challenge.
		let initial_request = wire(ConnectionRequestPacket::new(CLIENT_SALT).into());
		assert_eq!(
			server.process_datagram(initial_request.as_bytes(), now, &mut outbound),
			DatagramOutcome::Handled
		);
		assert_eq!(outbound.len(), 1);

		// An attacker tries to overwrite the pending salt to force a chosen `target_id`.
		let target_id = 0xDEAD_BEEF_CAFE_BABEu64;
		let forged_salt = target_id ^ SERVER_SALT;
		assert_ne!(forged_salt, CLIENT_SALT);
		let forged_request = wire(ConnectionRequestPacket::new(forged_salt).into());
		assert_eq!(
			server.process_datagram(forged_request.as_bytes(), now, &mut outbound),
			DatagramOutcome::Dropped(DatagramDrop::UnexpectedPacket)
		);
		assert!(outbound.is_empty());

		// Answering with the forged `target_id` must be rejected.
		let forged_response = wire(ChallengeResponsePacket::new(target_id).into());
		assert_eq!(
			server.process_datagram(forged_response.as_bytes(), now, &mut outbound),
			DatagramOutcome::Dropped(DatagramDrop::ConnectionIdMismatch)
		);
		assert!(!server.is_connected());

		// A retry from the original client with the original salt still succeeds and completes cleanly.
		assert_eq!(
			server.process_datagram(initial_request.as_bytes(), now, &mut outbound),
			DatagramOutcome::Handled
		);
		assert_eq!(outbound.len(), 1);
		let valid_response = wire(ChallengeResponsePacket::new(CONNECTION_ID).into());
		assert_eq!(
			server.process_datagram(valid_response.as_bytes(), now, &mut outbound),
			DatagramOutcome::Connected { id: CONNECTION_ID }
		);
	}

	#[test]
	fn disconnected_server_pipeline_never_resurrects_on_new_connection_request() {
		let start = Instant::now();
		let (_client, mut server) = connected_pair(start);
		let mut outbound = Vec::new();

		let disconnect = wire(DisconnectPacket::new(CONNECTION_ID).into());
		assert_eq!(
			server.process_datagram(disconnect.as_bytes(), start, &mut outbound),
			DatagramOutcome::Disconnected {
				id: Some(CONNECTION_ID),
			}
		);
		assert!(server.has_ended());
		assert!(!server.is_connected());

		let new_salt = 0x9999_8888_7777_6666;
		let request = wire(ConnectionRequestPacket::new(new_salt).into());
		assert_eq!(
			server.process_datagram(request.as_bytes(), start, &mut outbound),
			DatagramOutcome::Dropped(DatagramDrop::UnexpectedPacket)
		);
		assert!(outbound.is_empty());

		let response = wire(ChallengeResponsePacket::new(new_salt ^ SERVER_SALT).into());
		assert_eq!(
			server.process_datagram(response.as_bytes(), start, &mut outbound),
			DatagramOutcome::Dropped(DatagramDrop::UnexpectedPacket)
		);
		assert!(!server.is_connected());
		assert!(server.has_ended());
	}

	#[test]
	fn client_pipeline_reports_disconnected_when_initiating_handshake_times_out() {
		let start = Instant::now();
		let mut client = ClientDatagramPipeline::new(CLIENT_SALT);
		let mut outbound = Vec::new();

		assert_eq!(client.advance(start, &mut outbound), DatagramOutcome::Handled);
		assert_eq!(outbound.len(), 1);
		assert!(!client.has_ended());

		let expired = start + betp::TIMEOUT + Duration::from_nanos(1);
		assert_eq!(
			client.advance(expired, &mut outbound),
			DatagramOutcome::Disconnected { id: None }
		);
		assert!(outbound.is_empty());
		assert!(client.has_ended());
		assert!(!client.is_connected());

		// Subsequent advances stay quiet and late challenges cannot revive the timed-out attempt.
		assert_eq!(
			client.advance(expired + Duration::from_secs(1), &mut outbound),
			DatagramOutcome::Handled
		);
		assert!(outbound.is_empty());
		let late_challenge = wire(ChallengePacket::new(CLIENT_SALT, SERVER_SALT).into());
		assert_eq!(
			client.process_datagram(late_challenge.as_bytes(), expired + Duration::from_secs(1), &mut outbound),
			DatagramOutcome::Dropped(DatagramDrop::UnexpectedPacket)
		);
	}

	#[test]
	fn client_pipeline_rejects_bad_challenge_arriving_after_timeout_without_recording_connection_id() {
		let start = Instant::now();
		let mut client = ClientDatagramPipeline::new(CLIENT_SALT);
		let mut outbound = Vec::new();

		assert_eq!(client.advance(start, &mut outbound), DatagramOutcome::Handled);
		let expired = start + betp::TIMEOUT + Duration::from_nanos(1);
		let bad_challenge = wire(ChallengePacket::new(!CLIENT_SALT, SERVER_SALT).into());

		assert_eq!(
			client.process_datagram(bad_challenge.as_bytes(), expired, &mut outbound),
			DatagramOutcome::Disconnected { id: None }
		);
		assert!(client.has_ended());
		assert_eq!(client.connection_id(), None);
		assert_eq!(client.session_connection_id(), None);
	}

	#[test]
	fn server_pipeline_emits_disconnect_packet_on_timeout() {
		let start = Instant::now();
		let (_client, mut server) = connected_pair(start);
		let mut outbound = Vec::new();

		let expired = start + betp::TIMEOUT + Duration::from_nanos(1);
		assert_eq!(
			server.advance(expired, &mut outbound),
			DatagramOutcome::Disconnected {
				id: Some(CONNECTION_ID),
			}
		);
		assert!(server.has_ended());
		assert_eq!(outbound.len(), 1);
		assert_eq!(
			betp::read_packet(outbound[0].as_bytes()),
			Ok(DisconnectPacket::new(CONNECTION_ID).into())
		);
	}
}
