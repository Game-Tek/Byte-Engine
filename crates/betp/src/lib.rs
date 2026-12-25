//! Use the Byte Engine Transport Protocol (BETP) to exchange reliable, ordered
//! data between a multiplayer client and an authoritative server.
//!
//! BETP runs over UDP but does not perform network I/O. Your application supplies
//! the I/O layer, so you can use BETP with different networking runtimes.
//!
//! # Modules
//!
//! - [`server`] manages authoritative protocol sessions.
//! - [`client`] manages client protocol sessions.
//! - [`packets`] defines the protocol's wire types.
//!
//! # Connection sequence
//!
//! 1. The client requests a connection.
//! 2. The server sends a challenge.
//! 3. The client responds to the challenge.
//! 4. The client and server exchange data.
//! 5. Either endpoint can end the connection.
//!
//! Reliable payloads travel as numbered messages, which the receiver delivers
//! once and in order, and which the sender resends until acknowledged.
//! Unreliable payloads are sent once and delivered as they arrive.
//!
//! Start with [`client::Session`] or [`server::Session`]. Queue payloads on it,
//! then call its `update` method from the application's regular tick.

#![allow(clippy::items_after_test_module)]
// Protocol state transitions stay explicit so packet validation order remains auditable.
#![allow(clippy::cognitive_complexity, clippy::excessive_nesting, clippy::too_many_lines)]

pub mod client;
pub mod server;

mod stream;

pub mod packets;

/// An error that prevents BETP packet decoding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PacketReadError {
	/// The packet header bytes could not be read from the source buffer.
	ShortHeader,
	/// The header protocol id does not match BETP.
	WrongProtocol,
	/// The packet type byte does not map to a supported BETP packet type.
	UnknownPacketType,
	/// The reserved default packet type cannot appear as a complete wire packet.
	ReservedPacketType,
	/// The packet length is outside the wire sizes its packet type allows. Only payload packets have a range;
	/// every other type has one exact size, so `min` equals `max`.
	InvalidPacketLength { min: usize, max: usize, actual: usize },
}

impl std::fmt::Display for PacketReadError {
	fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
		match self {
			Self::ShortHeader => write!(
				formatter,
				"Packet header is incomplete. The most likely cause is that the input buffer is shorter than the BETP header. Discard the datagram and verify the sender transmits complete BETP packets."
			),
			Self::WrongProtocol => write!(
				formatter,
				"Packet protocol id is invalid. The most likely cause is that the input buffer does not contain a BETP packet. Discard the datagram and verify that the peer speaks BETP on this endpoint."
			),
			Self::UnknownPacketType => write!(
				formatter,
				"Packet type is unknown. The most likely cause is that the input buffer contains malformed or unsupported BETP data. Discard the datagram and ensure both peers run compatible BETP versions."
			),
			Self::ReservedPacketType => write!(
				formatter,
				"Packet type is reserved. The most likely cause is that the default packet type was sent as a complete BETP packet. Discard the datagram and encode packets only through `write_packet`."
			),
			Self::InvalidPacketLength { min, max, actual } if min == max => write!(
				formatter,
				"Packet length is invalid: expected {min} bytes but received {actual}. The most likely cause is that the packet body is truncated or contains trailing bytes. Discard the datagram and slice outbound buffers to `Packets::wire_size`."
			),
			Self::InvalidPacketLength { min, max, actual } => write!(
				formatter,
				"Packet length is invalid: expected {min} to {max} bytes but received {actual}. The most likely cause is that the packet is truncated or its payload exceeds the limit. Discard the datagram and keep payloads within `MAX_PAYLOAD_SIZE`."
			),
		}
	}
}

impl std::error::Error for PacketReadError {}

/// Returns whether `s1` follows `s2` in the wrapping sequence-number space.
pub(crate) fn sequence_greater_than(s1: u16, s2: u16) -> bool {
	((s1 > s2) && (s1 - s2 <= 32768u16)) || ((s1 < s2) && (s2 - s1 > 32768u16))
}

/// How long a connected session may send nothing before it sends a [`packets::KeepAlivePacket`].
pub const KEEPALIVE_INTERVAL: std::time::Duration = std::time::Duration::from_millis(250);
/// How long a connected session waits to hear from its peer before it ends the connection.
pub const TIMEOUT: std::time::Duration = std::time::Duration::from_secs(5);
/// How long a session waits for a reliable message's acknowledgement before it sends the message again.
pub const RETRY_INTERVAL: std::time::Duration = std::time::Duration::from_millis(100);
/// How many reliable messages a session may have unacknowledged at once. Later messages wait their turn.
///
/// It matches the 32 messages a [`packets::Acknowledgement`] covers, so every message in flight can be acknowledged.
pub const WINDOW: usize = 32;
/// How many unsent reliable payloads a session buffers behind its in-flight [`WINDOW`].
///
/// Additional reliable sends beyond this limit are rejected until earlier messages are acknowledged.
pub const MAX_QUEUED_MESSAGES: usize = 256;
/// How many unreliable payloads a session buffers for its next flush.
///
/// Additional unreliable sends beyond this limit are rejected until the session flushes.
pub const MAX_UNRELIABLE_MESSAGES: usize = 64;
/// How many delivered payloads a session buffers until the application drains them.
///
/// Once full, new unreliable payloads are dropped and new reliable messages are left unacknowledged so the peer
/// retries them after the application drains.
pub const MAX_RECEIVED_MESSAGES: usize = 256;
/// How many [`packets::DisconnectPacket`] notices a disconnecting session emits (paced by [`RETRY_INTERVAL`]) before
/// entering the terminal disconnected state.
pub const MAX_DISCONNECT_RETRIES: u8 = 3;

const PACKET_HEADER_SIZE: usize = 5;
const ACKNOWLEDGEMENT_SIZE: usize = 6;
const CONNECTION_PACKET_SIZE: usize = PACKET_HEADER_SIZE + 8;
const CHALLENGE_PACKET_SIZE: usize = PACKET_HEADER_SIZE + 16;
const KEEP_ALIVE_PACKET_SIZE: usize = CONNECTION_PACKET_SIZE + ACKNOWLEDGEMENT_SIZE;
/// The length of a data packet before its payload.
const DATA_HEADER_SIZE: usize = KEEP_ALIVE_PACKET_SIZE;
/// The length of a message packet before its payload, which adds the sequence to a data packet's.
const MESSAGE_HEADER_SIZE: usize = DATA_HEADER_SIZE + 2;
/// The largest packet BETP sends: a message with a full payload.
pub const MAX_PACKET_SIZE: usize = MESSAGE_HEADER_SIZE + MAX_PAYLOAD_SIZE;

impl Packets {
	/// Returns the packet's exact length on the wire, which for a payload packet depends on its payload.
	pub fn wire_size(&self) -> usize {
		match self {
			Packets::Data(packet) => DATA_HEADER_SIZE + packet.get_data().len(),
			Packets::Message(packet) => MESSAGE_HEADER_SIZE + packet.get_data().len(),
			_ => wire_sizes(self.packet_type()).0,
		}
	}
}

/// Returns the shortest and longest wire lengths a packet of type `packet_type` may have.
fn wire_sizes(packet_type: PacketType) -> (usize, usize) {
	let exact = |size| (size, size);
	match packet_type {
		PacketType::Default => exact(PACKET_HEADER_SIZE),
		PacketType::ConnectionRequest | PacketType::ChallengeResponse | PacketType::Disconnect => exact(CONNECTION_PACKET_SIZE),
		PacketType::Challenge => exact(CHALLENGE_PACKET_SIZE),
		PacketType::KeepAlive => exact(KEEP_ALIVE_PACKET_SIZE),
		PacketType::Data => (DATA_HEADER_SIZE, DATA_HEADER_SIZE + MAX_PAYLOAD_SIZE),
		PacketType::Message => (MESSAGE_HEADER_SIZE, MAX_PACKET_SIZE),
	}
}

fn write_bytes(buffer: &mut [u8], offset: &mut usize, bytes: &[u8]) -> Option<()> {
	let end = offset.checked_add(bytes.len())?;
	let destination = buffer.get_mut(*offset..end)?;
	destination.copy_from_slice(bytes);
	*offset = end;
	Some(())
}

fn write_u64(buffer: &mut [u8], offset: &mut usize, value: u64) -> Option<()> {
	write_bytes(buffer, offset, &value.to_le_bytes())
}

pub(crate) fn write_packet_header(buffer: &mut [u8], packet_header: PacketHeader) -> Option<()> {
	// Validate capacity upfront so an undersized buffer never receives a partial header write.
	if buffer.len() < PACKET_HEADER_SIZE {
		return None;
	}
	let mut offset = 0;
	write_bytes(buffer, &mut offset, &packet_header.protocol_id)?;
	write_bytes(buffer, &mut offset, &[packet_header.r#type as u8])?;

	Some(())
}

fn write_acknowledgement(buffer: &mut [u8], offset: &mut usize, acknowledgement: Acknowledgement) -> Option<()> {
	write_bytes(buffer, offset, &acknowledgement.ack.to_le_bytes())?;
	write_bytes(buffer, offset, &acknowledgement.ack_bitfield.to_le_bytes())
}

/// Serializes `packet` into the start of `buffer`, returning `None` without modifying `buffer` if `buffer` is smaller
/// than [`Packets::wire_size`].
///
/// Slice `buffer` to `packet.wire_size()` before sending it on the wire so no trailing bytes accompany the datagram.
pub fn write_packet(buffer: &mut [u8], packet: Packets) -> Option<()> {
	let expected_size = packet.wire_size();
	// Validate capacity first so a failed serialization never leaves a partial packet in the caller's buffer.
	if buffer.len() < expected_size {
		return None;
	}

	write_packet_header(buffer, PacketHeader::new(packet.packet_type()))?;
	let mut offset = PACKET_HEADER_SIZE;

	match packet {
		Packets::ConnectionRequest(packet) => write_u64(buffer, &mut offset, packet.get_client_salt())?,
		Packets::Challenge(packet) => {
			write_u64(buffer, &mut offset, packet.get_client_salt())?;
			write_u64(buffer, &mut offset, packet.get_server_salt())?;
		}
		Packets::ChallengeResponse(packet) => write_u64(buffer, &mut offset, packet.get_connection_id())?,
		Packets::Data(packet) => {
			write_u64(buffer, &mut offset, packet.get_connection_id())?;
			write_acknowledgement(buffer, &mut offset, packet.get_acknowledgement())?;
			write_bytes(buffer, &mut offset, packet.get_data().as_bytes())?;
		}
		Packets::Message(packet) => {
			write_u64(buffer, &mut offset, packet.get_connection_id())?;
			write_bytes(buffer, &mut offset, &packet.get_sequence().to_le_bytes())?;
			write_acknowledgement(buffer, &mut offset, packet.get_acknowledgement())?;
			write_bytes(buffer, &mut offset, packet.get_data().as_bytes())?;
		}
		Packets::Disconnect(packet) => write_u64(buffer, &mut offset, packet.get_connection_id())?,
		Packets::KeepAlive(packet) => {
			write_u64(buffer, &mut offset, packet.get_connection_id())?;
			write_acknowledgement(buffer, &mut offset, packet.get_acknowledgement())?;
		}
	}

	debug_assert_eq!(offset, expected_size);
	Some(())
}

/// Decodes and validates the 5-byte BETP packet header at the start of `buffer`.
///
/// Call [`read_packet`] to decode a complete datagram including its body and length checks.
pub fn read_packet_header(buffer: &[u8]) -> Result<PacketHeader, PacketReadError> {
	let [p0, p1, p2, p3, kind, ..] = *buffer else {
		return Err(PacketReadError::ShortHeader);
	};

	let protocol_id = [p0, p1, p2, p3];
	if protocol_id != *b"BETP" {
		return Err(PacketReadError::WrongProtocol);
	}

	let r#type = match kind {
		0 => PacketType::Default,
		1 => PacketType::ConnectionRequest,
		2 => PacketType::Challenge,
		3 => PacketType::ChallengeResponse,
		4 => PacketType::Data,
		5 => PacketType::Disconnect,
		6 => PacketType::KeepAlive,
		7 => PacketType::Message,
		_ => return Err(PacketReadError::UnknownPacketType),
	};

	Ok(PacketHeader { protocol_id, r#type })
}

/// Reads one fixed-width field without indexing outside the source packet.
fn read_field<const N: usize>(buffer: &[u8], offset: &mut usize) -> Option<[u8; N]> {
	let end = offset.checked_add(N)?;
	let field = buffer.get(*offset..end)?.try_into().ok()?;
	*offset = end;
	Some(field)
}

fn read_u64(buffer: &[u8], offset: &mut usize) -> Option<u64> {
	Some(u64::from_le_bytes(read_field(buffer, offset)?))
}

/// Reads the payload that fills the rest of a payload packet.
fn read_payload(buffer: &[u8], offset: usize) -> Option<Payload> {
	Payload::new(buffer.get(offset..)?).ok()
}

fn read_acknowledgement(buffer: &[u8], offset: &mut usize) -> Option<Acknowledgement> {
	let ack = u16::from_le_bytes(read_field(buffer, offset)?);
	let ack_bitfield = u32::from_le_bytes(read_field(buffer, offset)?);
	Some(Acknowledgement::new(ack, ack_bitfield))
}

fn read_packet_body(packet_type: PacketType, buffer: &[u8]) -> Option<Packets> {
	let mut offset = PACKET_HEADER_SIZE;
	let packet = match packet_type {
		PacketType::Default => return None,
		PacketType::ConnectionRequest => ConnectionRequestPacket::new(read_u64(buffer, &mut offset)?).into(),
		PacketType::Challenge => {
			let client_salt = read_u64(buffer, &mut offset)?;
			let server_salt = read_u64(buffer, &mut offset)?;
			ChallengePacket::new(client_salt, server_salt).into()
		}
		PacketType::ChallengeResponse => ChallengeResponsePacket::new(read_u64(buffer, &mut offset)?).into(),
		PacketType::Data => {
			let connection_id = read_u64(buffer, &mut offset)?;
			let acknowledgement = read_acknowledgement(buffer, &mut offset)?;
			let data = read_payload(buffer, offset)?;
			offset += data.len();
			DataPacket::new(connection_id, acknowledgement, data).into()
		}
		PacketType::Message => {
			let connection_id = read_u64(buffer, &mut offset)?;
			let sequence = u16::from_le_bytes(read_field(buffer, &mut offset)?);
			let acknowledgement = read_acknowledgement(buffer, &mut offset)?;
			let data = read_payload(buffer, offset)?;
			offset += data.len();
			MessagePacket::new(connection_id, sequence, acknowledgement, data).into()
		}
		PacketType::Disconnect => DisconnectPacket::new(read_u64(buffer, &mut offset)?).into(),
		PacketType::KeepAlive => {
			let connection_id = read_u64(buffer, &mut offset)?;
			let acknowledgement = read_acknowledgement(buffer, &mut offset)?;
			KeepAlivePacket::new(connection_id, acknowledgement).into()
		}
	};
	debug_assert_eq!(offset, buffer.len());
	Some(packet)
}

/// Decodes one complete BETP datagram into its typed packet representation.
///
/// Each BETP packet type has an exact wire length, except payload packets, whose payload fills the rest of the
/// datagram up to [`packets::MAX_PAYLOAD_SIZE`]. Packets outside their type's lengths are rejected before any body
/// field is read.
pub fn read_packet(buffer: &[u8]) -> Result<Packets, PacketReadError> {
	let header = read_packet_header(buffer)?;
	if header.r#type == PacketType::Default {
		return Err(PacketReadError::ReservedPacketType);
	}
	let (min, max) = wire_sizes(header.r#type);
	let invalid_length = || PacketReadError::InvalidPacketLength {
		min,
		max,
		actual: buffer.len(),
	};

	if !(min..=max).contains(&buffer.len()) {
		return Err(invalid_length());
	}

	read_packet_body(header.r#type, buffer).ok_or_else(invalid_length)
}

use crate::packets::{
	Acknowledgement, ChallengePacket, ChallengeResponsePacket, ConnectionRequestPacket, DataPacket, DisconnectPacket,
	KeepAlivePacket, MAX_PAYLOAD_SIZE, MessagePacket, PacketHeader, PacketType, Packets, Payload,
};

#[cfg(test)]
mod tests {
	use super::{
		CHALLENGE_PACKET_SIZE, CONNECTION_PACKET_SIZE, DATA_HEADER_SIZE, KEEP_ALIVE_PACKET_SIZE, MAX_PACKET_SIZE,
		MESSAGE_HEADER_SIZE, PACKET_HEADER_SIZE, PacketReadError, read_packet, sequence_greater_than, write_packet,
		write_packet_header,
	};
	use crate::packets::{
		Acknowledgement, ChallengePacket, ChallengeResponsePacket, ConnectionRequestPacket, DataPacket, DisconnectPacket,
		KeepAlivePacket, MAX_PAYLOAD_SIZE, MessagePacket, PacketHeader, PacketType, Packets, Payload,
	};

	fn assert_packet_round_trip(packet: Packets, expected: Packets, packet_size: usize) {
		let mut bytes = [0u8; MAX_PACKET_SIZE];
		assert_eq!(packet.wire_size(), packet_size);
		write_packet(&mut bytes[..packet_size], packet).expect("the exact packet capacity must serialize");

		assert_eq!(read_packet(&bytes[..packet_size]), Ok(expected));
	}

	#[test]
	fn every_packet_variant_round_trips_through_the_canonical_wire_format() {
		assert_eq!(CONNECTION_PACKET_SIZE, 13);
		assert_eq!(CHALLENGE_PACKET_SIZE, 21);
		assert_eq!(KEEP_ALIVE_PACKET_SIZE, 19);
		assert_eq!(DATA_HEADER_SIZE, 19);
		assert_eq!(MESSAGE_HEADER_SIZE, 21);
		assert_eq!(MAX_PACKET_SIZE, 1045);

		assert_packet_round_trip(
			ConnectionRequestPacket::new(0x0102_0304_0506_0708).into(),
			ConnectionRequestPacket::new(0x0102_0304_0506_0708).into(),
			CONNECTION_PACKET_SIZE,
		);
		assert_packet_round_trip(
			ChallengePacket::new(0x1112_1314_1516_1718, 0x2122_2324_2526_2728).into(),
			ChallengePacket::new(0x1112_1314_1516_1718, 0x2122_2324_2526_2728).into(),
			CHALLENGE_PACKET_SIZE,
		);
		assert_packet_round_trip(
			ChallengeResponsePacket::new(0x3132_3334_3536_3738).into(),
			ChallengeResponsePacket::new(0x3132_3334_3536_3738).into(),
			CONNECTION_PACKET_SIZE,
		);

		// Payload packets are as long as their payload, from empty to full.
		let acknowledgement = Acknowledgement::new(0x4344, 0x4546_4748);
		for payload in [Payload::default(), Payload::new(&[1, 2, 3]).unwrap(), Payload::filled(0xA5)] {
			assert_packet_round_trip(
				DataPacket::new(0x5152_5354_5556_5758, acknowledgement, payload).into(),
				DataPacket::new(0x5152_5354_5556_5758, acknowledgement, payload).into(),
				DATA_HEADER_SIZE + payload.len(),
			);
			assert_packet_round_trip(
				MessagePacket::new(0x5152_5354_5556_5758, 0x4142, acknowledgement, payload).into(),
				MessagePacket::new(0x5152_5354_5556_5758, 0x4142, acknowledgement, payload).into(),
				MESSAGE_HEADER_SIZE + payload.len(),
			);
		}
		assert_packet_round_trip(
			DisconnectPacket::new(0x6162_6364_6566_6768).into(),
			DisconnectPacket::new(0x6162_6364_6566_6768).into(),
			CONNECTION_PACKET_SIZE,
		);
		assert_packet_round_trip(
			KeepAlivePacket::new(0x7172_7374_7576_7778, acknowledgement).into(),
			KeepAlivePacket::new(0x7172_7374_7576_7778, acknowledgement).into(),
			KEEP_ALIVE_PACKET_SIZE,
		);
	}

	/// Checks that `packet` decodes only when its length lies within `min..=max`, with its header intact.
	fn assert_lengths_outside_the_range_are_rejected(packet: Packets, min: usize, max: usize) {
		let mut bytes = [0u8; MAX_PACKET_SIZE + 1];
		write_packet(&mut bytes[..min], packet).expect("the shortest packet of the type must serialize");

		for actual in [min - 1, max + 1] {
			assert_eq!(
				read_packet(&bytes[..actual]),
				Err(PacketReadError::InvalidPacketLength { min, max, actual })
			);
		}
	}

	#[test]
	fn packet_bodies_require_a_length_their_type_allows() {
		assert_lengths_outside_the_range_are_rejected(
			ConnectionRequestPacket::new(1).into(),
			CONNECTION_PACKET_SIZE,
			CONNECTION_PACKET_SIZE,
		);
		assert_lengths_outside_the_range_are_rejected(
			ChallengePacket::new(2, 3).into(),
			CHALLENGE_PACKET_SIZE,
			CHALLENGE_PACKET_SIZE,
		);
		assert_lengths_outside_the_range_are_rejected(
			ChallengeResponsePacket::new(4).into(),
			CONNECTION_PACKET_SIZE,
			CONNECTION_PACKET_SIZE,
		);
		let acknowledgement = Acknowledgement::new(7, 8);
		assert_lengths_outside_the_range_are_rejected(
			DataPacket::new(5, acknowledgement, Payload::default()).into(),
			DATA_HEADER_SIZE,
			DATA_HEADER_SIZE + MAX_PAYLOAD_SIZE,
		);
		assert_lengths_outside_the_range_are_rejected(
			MessagePacket::new(5, 6, acknowledgement, Payload::default()).into(),
			MESSAGE_HEADER_SIZE,
			MAX_PACKET_SIZE,
		);
		assert_lengths_outside_the_range_are_rejected(
			DisconnectPacket::new(10).into(),
			CONNECTION_PACKET_SIZE,
			CONNECTION_PACKET_SIZE,
		);
		assert_lengths_outside_the_range_are_rejected(
			KeepAlivePacket::new(11, acknowledgement).into(),
			KEEP_ALIVE_PACKET_SIZE,
			KEEP_ALIVE_PACKET_SIZE,
		);
	}

	#[test]
	fn a_payload_larger_than_a_packet_holds_is_refused() {
		assert!(Payload::new(&[0; MAX_PAYLOAD_SIZE]).is_ok());
		assert_eq!(
			Payload::new(&[0; MAX_PAYLOAD_SIZE + 1]).map(|payload| payload.len()),
			Err(crate::packets::PayloadTooLarge {
				size: MAX_PAYLOAD_SIZE + 1
			})
		);
	}

	#[test]
	fn complete_packet_decoding_rejects_malformed_headers_and_the_reserved_type() {
		assert_eq!(read_packet(b"BET"), Err(PacketReadError::ShortHeader));
		assert_eq!(read_packet(b"NOPE\x01\0\0\0\0\0\0\0\0"), Err(PacketReadError::WrongProtocol));
		assert_eq!(read_packet(b"BETP\xff"), Err(PacketReadError::UnknownPacketType));
		assert_eq!(read_packet(b"BETP\x00"), Err(PacketReadError::ReservedPacketType));
	}

	#[test]
	fn every_packet_variant_serializes_header_and_complete_payload() {
		let mut request = [0u8; 13];
		write_packet(&mut request, Packets::from(ConnectionRequestPacket::new(0x0102030405060708))).unwrap();

		assert_eq!(&request[..5], b"BETP\x01");
		assert_eq!(&request[5..], &0x0102030405060708u64.to_le_bytes());

		let mut challenge = [0u8; 21];
		write_packet(&mut challenge, Packets::from(ChallengePacket::new(11, 22))).unwrap();

		assert_eq!(&challenge[..5], b"BETP\x02");
		assert_eq!(&challenge[5..13], &11u64.to_le_bytes());
		assert_eq!(&challenge[13..21], &22u64.to_le_bytes());

		let mut response = [0u8; 13];
		write_packet(&mut response, Packets::from(ChallengeResponsePacket::new(33))).unwrap();

		assert_eq!(&response[..5], b"BETP\x03");
		assert_eq!(&response[5..], &33u64.to_le_bytes());

		let acknowledgement = Acknowledgement::new(0x3344, 0x55667788);
		let payload = Payload::new(&[0xAB, 0xCD, 0xEF]).unwrap();
		let mut data = [0u8; 5 + 8 + 6 + 3];
		write_packet(&mut data, DataPacket::new(44, acknowledgement, payload).into()).unwrap();

		assert_eq!(&data[..5], b"BETP\x04");
		assert_eq!(&data[5..13], &44u64.to_le_bytes());
		assert_eq!(&data[13..19], &[0x44, 0x33, 0x88, 0x77, 0x66, 0x55]);
		assert_eq!(&data[19..], &[0xAB, 0xCD, 0xEF]);

		let mut message = [0u8; 5 + 8 + 2 + 6 + 3];
		write_packet(&mut message, MessagePacket::new(44, 0x1122, acknowledgement, payload).into()).unwrap();

		assert_eq!(&message[..5], b"BETP\x07");
		assert_eq!(&message[5..13], &44u64.to_le_bytes());
		assert_eq!(&message[13..21], &[0x22, 0x11, 0x44, 0x33, 0x88, 0x77, 0x66, 0x55]);
		assert_eq!(&message[21..], &[0xAB, 0xCD, 0xEF]);

		let mut disconnect = [0u8; 13];
		write_packet(&mut disconnect, Packets::from(DisconnectPacket::new(55))).unwrap();

		assert_eq!(&disconnect[..5], b"BETP\x05");
		assert_eq!(&disconnect[5..], &55u64.to_le_bytes());

		let mut keep_alive = [0u8; 19];
		write_packet(&mut keep_alive, KeepAlivePacket::new(66, acknowledgement).into()).unwrap();

		assert_eq!(&keep_alive[..5], b"BETP\x06");
		assert_eq!(&keep_alive[5..13], &66u64.to_le_bytes());
		assert_eq!(&keep_alive[13..], &[0x44, 0x33, 0x88, 0x77, 0x66, 0x55]);
	}

	#[test]
	fn insufficient_packet_capacity_fails_without_partial_writes() {
		let mut bytes = [0xCC; 12];

		assert_eq!(write_packet(&mut bytes, Packets::from(ConnectionRequestPacket::new(1))), None);
		assert_eq!(bytes, [0xCC; 12]);

		let mut header = [0xCC; PACKET_HEADER_SIZE - 1];

		assert_eq!(write_packet_header(&mut header, PacketHeader::new(PacketType::Data)), None);
		assert_eq!(header, [0xCC; PACKET_HEADER_SIZE - 1]);
	}

	#[test]
	fn short_buffers_always_report_short_header_regardless_of_prefix_bytes() {
		for sample in [&b""[..], b"N", b"NOPE", b"BETP"] {
			assert_eq!(read_packet(sample), Err(PacketReadError::ShortHeader));
		}
	}

	#[test]
	fn write_packet_into_oversized_buffer_writes_only_wire_size_prefix() {
		let mut bytes = [0xEE; MAX_PACKET_SIZE];
		let packet: Packets = KeepAlivePacket::new(0x1122_3344_5566_7788, Acknowledgement::new(3, 7)).into();
		let wire_size = packet.wire_size();

		assert_eq!(write_packet(&mut bytes, packet), Some(()));
		assert_eq!(
			read_packet(&bytes[..wire_size]),
			Ok(KeepAlivePacket::new(0x1122_3344_5566_7788, Acknowledgement::new(3, 7)).into())
		);
		// Trailing bytes in the caller's scratch buffer stay untouched, and passing them to `read_packet` fails.
		assert!(bytes[wire_size..].iter().all(|&byte| byte == 0xEE));
		assert_eq!(
			read_packet(&bytes[..wire_size + 1]),
			Err(PacketReadError::InvalidPacketLength {
				min: KEEP_ALIVE_PACKET_SIZE,
				max: KEEP_ALIVE_PACKET_SIZE,
				actual: wire_size + 1,
			})
		);
	}

	#[test]
	fn sequence_order_is_antisymmetric_across_wraparound() {
		assert!(!sequence_greater_than(7, 7));
		assert!(sequence_greater_than(1, 0));
		assert!(sequence_greater_than(0, u16::MAX));
		assert!(!sequence_greater_than(u16::MAX, 0));
		// The ambiguous half-range is resolved toward the numerically larger value so ordering remains antisymmetric.

		assert!(sequence_greater_than(32_768, 0));
		assert!(!sequence_greater_than(0, 32_768));

		for base in [0u16, 1, 1024, 32767, 65534, 65535] {
			for delta in [1u16, 2, 127, 32767] {
				let newer = base.wrapping_add(delta);

				assert!(sequence_greater_than(newer, base), "base={base}, delta={delta}");
				assert!(!sequence_greater_than(base, newer), "base={base}, delta={delta}");
			}
		}
	}
}
