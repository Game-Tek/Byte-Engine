//! The payload traffic of one established connection, shared by client and server sessions.

use std::{collections::VecDeque, time::Instant};

use crate::{
	KEEPALIVE_INTERVAL, MAX_QUEUED_MESSAGES, MAX_RECEIVED_MESSAGES, MAX_UNRELIABLE_MESSAGES, RETRY_INTERVAL, WINDOW,
	packets::{Acknowledgement, DataPacket, KeepAlivePacket, MessagePacket, Packets, Payload},
	sequence_greater_than,
};

/// The `Stream` struct gives client and server sessions one set of delivery rules for their payloads.
///
/// Reliable messages are numbered, resent every [`RETRY_INTERVAL`] until acknowledged, and delivered once and in
/// order. Unreliable payloads are sent once and delivered as they arrive. Queue payloads with [`Self::send`], hand
/// every packet of the connection to [`Self::receive`], and send what [`Self::flush`] returns.
#[derive(Debug)]
pub(crate) struct Stream {
	/// Reliable messages waiting for room in the window, bounded by [`MAX_QUEUED_MESSAGES`].
	queued: VecDeque<Payload>,
	/// Unacknowledged reliable messages, each at `sequence % WINDOW`, heap-allocated to keep `Stream` small on the stack.
	in_flight: Box<[Option<InFlight>; WINDOW]>,
	/// The sequence the next admitted message takes.
	next_sequence: u16,
	/// Unreliable payloads for the next flush, bounded by [`MAX_UNRELIABLE_MESSAGES`].
	unreliable: Vec<Payload>,
	/// Reliable messages that arrived ahead of a missing one, each at `sequence % WINDOW`, heap-allocated.
	held: Box<[Option<Payload>; WINDOW]>,
	/// The sequence of the next reliable message to deliver.
	next_expected: u16,
	/// What the next packet acknowledges: the newest message received and which of the ones before it arrived.
	acknowledgement: Acknowledgement,
	/// Set when a valid or recently duplicated message arrived, so the next flush acknowledges it promptly.
	acknowledgement_due: bool,
	/// Payloads ready for the application, in delivery order, bounded by [`MAX_RECEIVED_MESSAGES`].
	received: VecDeque<Payload>,
	/// When the stream last sent anything, which decides when a keepalive is due.
	last_sent: Option<Instant>,
}

// Keep `Stream` small on the stack so creating or moving sessions never places ~66 KB arrays on the call stack.
const _: () = assert!(std::mem::size_of::<Stream>() <= 256);

#[derive(Debug, Clone, Copy)]
struct InFlight {
	sequence: u16,
	data: Payload,
	last_sent: Option<Instant>,
}

/// Allocates a window-sized array directly on the heap without staging a large temporary array on the stack.
fn boxed_window<T: Copy>() -> Box<[Option<T>; WINDOW]> {
	let boxed_slice: Box<[Option<T>]> = vec![None; WINDOW].into_boxed_slice();
	boxed_slice
		.try_into()
		.unwrap_or_else(|_| unreachable!("allocated exactly WINDOW slots"))
}

impl Stream {
	pub fn new() -> Self {
		Self {
			queued: VecDeque::new(),
			in_flight: boxed_window(),
			next_sequence: 0,
			unreliable: Vec::new(),
			held: boxed_window(),
			next_expected: 0,
			acknowledgement: Acknowledgement::default(),
			acknowledgement_due: false,
			received: VecDeque::new(),
			last_sent: None,
		}
	}

	/// Clears outbound queues, in-flight retries, and un-delivered gaps while keeping already-delivered payloads.
	pub fn clear_outbound(&mut self) {
		self.queued.clear();
		self.unreliable.clear();
		self.in_flight.fill(None);
		self.held.fill(None);
		self.acknowledgement_due = false;
	}

	/// Resets every sequence, acknowledgement, and queue so a reused session starts clean without reallocating windows.
	pub fn reset(&mut self) {
		self.clear_outbound();
		self.received.clear();
		self.next_sequence = 0;
		self.next_expected = 0;
		self.acknowledgement = Acknowledgement::default();
		self.last_sent = None;
	}

	/// Queues a payload for the next [`Self::flush`], returning `false` when the queue is at capacity.
	pub fn send(&mut self, reliable: bool, data: Payload) -> bool {
		if reliable {
			if self.queued.len() >= MAX_QUEUED_MESSAGES {
				return false;
			}
			self.queued.push_back(data);
		} else {
			if self.unreliable.len() >= MAX_UNRELIABLE_MESSAGES {
				return false;
			}
			self.unreliable.push(data);
		}
		true
	}

	/// Takes in one packet that the session matched to this connection.
	pub fn receive(&mut self, packet: &Packets) {
		match packet {
			Packets::Data(packet) => {
				self.acknowledge(packet.get_acknowledgement());
				if self.received.len() < MAX_RECEIVED_MESSAGES {
					self.received.push_back(*packet.get_data());
				}
			}
			Packets::Message(packet) => {
				self.acknowledge(packet.get_acknowledgement());
				self.hold(packet.get_sequence(), *packet.get_data());
			}
			Packets::KeepAlive(packet) => self.acknowledge(packet.get_acknowledgement()),
			_ => {}
		}
	}

	/// Removes and returns the payloads delivered so far, promoting any contiguous held messages as room opens.
	pub fn drain_received(&mut self) -> impl Iterator<Item = Payload> + '_ {
		std::iter::from_fn(|| {
			if let Some(payload) = self.received.pop_front() {
				self.promote_held();
				return Some(payload);
			}
			self.promote_held();
			self.received.pop_front()
		})
	}

	/// Returns the packets to send now: new and overdue messages, unreliable payloads, and a keepalive when nothing
	/// else carries the acknowledgement or the peer has heard nothing for [`KEEPALIVE_INTERVAL`].
	pub fn flush(&mut self, connection_id: u64, current_time: Instant) -> Vec<Packets> {
		// Admit queued messages while the receiver has room for them: a message may only be sent once the one a
		// window before it was acknowledged.
		while self.in_flight[slot(self.next_sequence)].is_none()
			&& let Some(data) = self.queued.pop_front()
		{
			self.in_flight[slot(self.next_sequence)] = Some(InFlight {
				sequence: self.next_sequence,
				data,
				last_sent: None,
			});
			self.next_sequence = self.next_sequence.wrapping_add(1);
		}

		let acknowledgement = self.acknowledgement;
		let mut packets = Vec::new();
		for message in self.in_flight.iter_mut().flatten() {
			if message
				.last_sent
				.is_none_or(|last_sent| current_time.duration_since(last_sent) >= RETRY_INTERVAL)
			{
				packets.push(MessagePacket::new(connection_id, message.sequence, acknowledgement, message.data).into());
				message.last_sent = Some(current_time);
			}
		}
		packets.extend(
			self.unreliable
				.drain(..)
				.map(|data| DataPacket::new(connection_id, acknowledgement, data).into()),
		);

		let quiet = self
			.last_sent
			.is_none_or(|last_sent| current_time.duration_since(last_sent) >= KEEPALIVE_INTERVAL);
		if packets.is_empty() && (self.acknowledgement_due || quiet) {
			packets.push(KeepAlivePacket::new(connection_id, acknowledgement).into());
		}
		if !packets.is_empty() {
			self.acknowledgement_due = false;
			self.last_sent = Some(current_time);
		}
		packets
	}

	/// Stops resending the messages the peer acknowledged.
	fn acknowledge(&mut self, acknowledgement: Acknowledgement) {
		for sequence in acknowledgement.sequences() {
			let message = &mut self.in_flight[slot(sequence)];
			if message.is_some_and(|message| message.sequence == sequence) {
				*message = None;
			}
		}
	}

	/// Holds a reliable message until every earlier one has arrived, then delivers the run of messages it completes.
	fn hold(&mut self, sequence: u16, data: Payload) {
		let forward_distance = usize::from(sequence.wrapping_sub(self.next_expected));
		if forward_distance >= WINDOW {
			// Acknowledge only a recent duplicate we already accepted, so far-future or bogus sequences cannot
			// trigger an acknowledgement storm.
			let backward_distance = usize::from(self.next_expected.wrapping_sub(sequence));
			if (1..=WINDOW).contains(&backward_distance) && self.acknowledgement.contains(sequence) {
				self.acknowledgement_due = true;
			}
			return;
		}

		// A duplicate that is already held in the window still needs an acknowledgement in case the earlier one was lost.
		if self.acknowledgement.contains(sequence) {
			self.acknowledgement_due = true;
			return;
		}

		// Apply backpressure when the delivery buffer is full: leave the message unacknowledged so the peer retries it
		// once the application drains received payloads.
		if self.received.len() >= MAX_RECEIVED_MESSAGES {
			return;
		}

		self.acknowledgement_due = true;

		// The window keeps every held message within 32 of the newest one. Before any message, the empty
		// acknowledgement at 0 marks message 0 as the newest when it arrives first.
		let Acknowledgement { ack, ack_bitfield } = self.acknowledgement;
		self.acknowledgement = if sequence_greater_than(sequence, ack) {
			let advance = u32::from(sequence.wrapping_sub(ack));
			Acknowledgement::new(sequence, ack_bitfield.checked_shl(advance).unwrap_or(0) | 1)
		} else {
			let bit = 1u32.checked_shl(u32::from(ack.wrapping_sub(sequence))).unwrap_or(0);
			Acknowledgement::new(ack, ack_bitfield | bit)
		};
		self.held[slot(sequence)] = Some(data);
		self.promote_held();
	}

	/// Moves contiguous held messages into the bounded delivery queue while capacity remains.
	fn promote_held(&mut self) {
		while self.received.len() < MAX_RECEIVED_MESSAGES
			&& let Some(data) = self.held[slot(self.next_expected)].take()
		{
			self.received.push_back(data);
			self.next_expected = self.next_expected.wrapping_add(1);
		}
	}
}

/// Returns where a message with `sequence` lives in a window-sized buffer.
fn slot(sequence: u16) -> usize {
	usize::from(sequence) % WINDOW
}

#[cfg(test)]
mod tests {
	use std::time::Duration;

	use super::*;

	const ID: u64 = 7;

	/// Delivers every packet `from` flushes to `to`, as a lossless link would.
	fn deliver(from: &mut Stream, to: &mut Stream, current_time: Instant) -> usize {
		let packets = from.flush(ID, current_time);
		for packet in &packets {
			to.receive(packet);
		}
		packets.len()
	}

	fn message(packet: &Packets) -> u16 {
		match packet {
			Packets::Message(message) => message.get_sequence(),
			_ => panic!("expected a message, got {packet:?}"),
		}
	}

	#[test]
	fn reliable_messages_are_delivered_in_order_when_an_earlier_one_is_lost() {
		let start = Instant::now();
		let (mut sender, mut receiver) = (Stream::new(), Stream::new());
		for fill in 0..3 {
			sender.send(true, Payload::filled(fill));
		}

		let first = sender.flush(ID, start);
		assert_eq!(first.iter().map(message).collect::<Vec<_>>(), [0, 1, 2]);
		receiver.receive(&first[2]);
		receiver.receive(&first[1]);
		assert_eq!(receiver.drain_received().count(), 0);

		// The receiver acknowledges what it holds, so only the lost message is sent again.
		deliver(&mut receiver, &mut sender, start);
		let retry = sender.flush(ID, start + RETRY_INTERVAL);
		assert_eq!(retry.iter().map(message).collect::<Vec<_>>(), [0]);
		receiver.receive(&retry[0]);

		assert_eq!(
			receiver.drain_received().collect::<Vec<_>>(),
			[Payload::filled(0), Payload::filled(1), Payload::filled(2)]
		);
	}

	#[test]
	fn a_message_is_resent_each_retry_interval_until_acknowledged_and_delivered_once() {
		let start = Instant::now();
		let (mut sender, mut receiver) = (Stream::new(), Stream::new());
		sender.send(true, Payload::filled(1));

		let first = sender.flush(ID, start);
		receiver.receive(&first[0]);
		assert_eq!(sender.flush(ID, start + RETRY_INTERVAL / 2), []);

		// The acknowledgement was lost, so the message comes again and is not delivered twice.
		let retry = sender.flush(ID, start + RETRY_INTERVAL);
		assert_eq!(retry, first);
		receiver.receive(&retry[0]);
		assert_eq!(receiver.drain_received().count(), 1);

		deliver(&mut receiver, &mut sender, start + RETRY_INTERVAL);
		assert_eq!(sender.flush(ID, start + RETRY_INTERVAL * 2), []);
	}

	#[test]
	fn messages_beyond_the_window_wait_until_the_oldest_is_acknowledged() {
		let start = Instant::now();
		let (mut sender, mut receiver) = (Stream::new(), Stream::new());
		for _ in 0..=WINDOW {
			sender.send(true, Payload::filled(0));
		}

		let first = sender.flush(ID, start);
		assert_eq!(first.len(), WINDOW);
		// Every message but the oldest arrives, which leaves no room for another.
		for packet in &first[1..] {
			receiver.receive(packet);
		}
		deliver(&mut receiver, &mut sender, start);
		assert_eq!(
			sender
				.flush(ID, start + RETRY_INTERVAL)
				.iter()
				.map(message)
				.collect::<Vec<_>>(),
			[0]
		);

		receiver.receive(&first[0]);
		deliver(&mut receiver, &mut sender, start + RETRY_INTERVAL);
		assert_eq!(
			sender
				.flush(ID, start + RETRY_INTERVAL)
				.iter()
				.map(message)
				.collect::<Vec<_>>(),
			[WINDOW as u16]
		);
		assert_eq!(receiver.drain_received().count(), WINDOW);
	}

	#[test]
	fn unreliable_payloads_are_sent_once_and_delivered_as_they_arrive() {
		let start = Instant::now();
		let (mut sender, mut receiver) = (Stream::new(), Stream::new());
		sender.send(false, Payload::filled(1));
		sender.send(false, Payload::filled(2));

		let packets = sender.flush(ID, start);
		receiver.receive(&packets[1]);
		receiver.receive(&packets[0]);

		assert_eq!(
			receiver.drain_received().collect::<Vec<_>>(),
			[Payload::filled(2), Payload::filled(1)]
		);
		assert_eq!(sender.flush(ID, start + RETRY_INTERVAL), []);
	}

	#[test]
	fn a_received_message_is_acknowledged_at_once_and_otherwise_a_keepalive_goes_out_per_interval() {
		let start = Instant::now();
		let (mut sender, mut receiver) = (Stream::new(), Stream::new());
		assert!(matches!(receiver.flush(ID, start)[..], [Packets::KeepAlive(_)]));
		assert_eq!(receiver.flush(ID, start + KEEPALIVE_INTERVAL / 2), []);

		sender.send(true, Payload::filled(1));
		deliver(&mut sender, &mut receiver, start);
		let acknowledgement = receiver.flush(ID, start + Duration::from_millis(1));

		assert!(
			matches!(&acknowledgement[..], [Packets::KeepAlive(packet)] if packet.get_acknowledgement() == Acknowledgement::new(0, 1))
		);
		assert_eq!(receiver.flush(ID, start + Duration::from_millis(2)), []);
	}

	#[test]
	fn outbound_reliable_and_unreliable_queues_enforce_strict_capacities() {
		let start = Instant::now();
		let mut stream = Stream::new();

		for index in 0..MAX_QUEUED_MESSAGES {
			assert!(stream.send(true, Payload::filled(index as u8)));
		}
		assert!(!stream.send(true, Payload::filled(0xFF)));

		for index in 0..MAX_UNRELIABLE_MESSAGES {
			assert!(stream.send(false, Payload::filled(index as u8)));
		}
		assert!(!stream.send(false, Payload::filled(0xEE)));

		let flushed = stream.flush(ID, start);
		// Flushing admits one WINDOW of reliable messages and drains all queued unreliable payloads.
		assert_eq!(flushed.len(), WINDOW + MAX_UNRELIABLE_MESSAGES);
		// Room reopened in both queues.
		assert!(stream.send(true, Payload::filled(1)));
		assert!(stream.send(false, Payload::filled(2)));
	}

	#[test]
	fn unreliable_flood_is_capped_at_max_received_while_still_processing_acknowledgements() {
		let start = Instant::now();
		let mut stream = Stream::new();
		assert!(stream.send(true, Payload::filled(0xAA)));
		let sent = stream.flush(ID, start);
		assert_eq!(sent.len(), 1);

		for index in 0..MAX_RECEIVED_MESSAGES {
			let packet = DataPacket::new(ID, Acknowledgement::default(), Payload::filled(index as u8)).into();
			stream.receive(&packet);
		}
		// Excess unreliable payload is dropped, yet its acknowledgement still retires message 0.
		let excess = DataPacket::new(ID, Acknowledgement::new(0, 1), Payload::filled(0xFF)).into();
		stream.receive(&excess);

		let delivered = stream.drain_received().collect::<Vec<_>>();
		assert_eq!(delivered.len(), MAX_RECEIVED_MESSAGES);
		assert_eq!(delivered[0], Payload::filled(0));
		assert_eq!(delivered[MAX_RECEIVED_MESSAGES - 1], Payload::filled((MAX_RECEIVED_MESSAGES - 1) as u8));
		assert_eq!(stream.flush(ID, start + RETRY_INTERVAL), []);
	}

	#[test]
	fn reliable_messages_apply_backpressure_when_received_is_full_and_deliver_after_drain() {
		let start = Instant::now();
		let (mut sender, mut receiver) = (Stream::new(), Stream::new());
		// Prime receiver keepalive timer so only explicit ACK-due traffic flushes immediately.
		let _ = receiver.flush(ID, start);

		// Fill the receiver's delivery buffer with unreliable data.
		for index in 0..MAX_RECEIVED_MESSAGES {
			let packet = DataPacket::new(ID, Acknowledgement::default(), Payload::filled(index as u8)).into();
			receiver.receive(&packet);
		}

		// Reliable message 0 arrives while full: it must not be dropped-and-ACKed.
		assert!(sender.send(true, Payload::filled(0x77)));
		let first = sender.flush(ID, start);
		receiver.receive(&first[0]);
		assert_eq!(receiver.flush(ID, start + Duration::from_millis(1)), []);

		// Once the application drains, the sender's retry delivers message 0 cleanly.
		assert_eq!(receiver.drain_received().count(), MAX_RECEIVED_MESSAGES);
		let retry = sender.flush(ID, start + RETRY_INTERVAL);
		assert_eq!(retry, first);
		receiver.receive(&retry[0]);
		assert_eq!(receiver.drain_received().collect::<Vec<_>>(), [Payload::filled(0x77)]);
		assert!(matches!(
			&receiver.flush(ID, start + RETRY_INTERVAL)[..],
			[Packets::KeepAlive(ka)] if ka.get_acknowledgement() == Acknowledgement::new(0, 1)
		));
	}

	#[test]
	fn held_messages_crossing_received_capacity_boundary_are_promoted_on_drain_in_order() {
		let mut stream = Stream::new();

		// Fill to MAX_RECEIVED_MESSAGES - 1 with unreliable data.
		for _ in 0..(MAX_RECEIVED_MESSAGES - 1) {
			let packet = DataPacket::new(ID, Acknowledgement::default(), Payload::filled(0)).into();
			stream.receive(&packet);
		}

		// Hold out-of-order reliable messages 1 and 2, then complete the run with 0.
		stream.receive(&MessagePacket::new(ID, 1, Acknowledgement::default(), Payload::filled(11)).into());
		stream.receive(&MessagePacket::new(ID, 2, Acknowledgement::default(), Payload::filled(22)).into());
		stream.receive(&MessagePacket::new(ID, 0, Acknowledgement::default(), Payload::filled(10)).into());

		let delivered = stream.drain_received().collect::<Vec<_>>();
		assert_eq!(delivered.len(), MAX_RECEIVED_MESSAGES + 2);
		assert_eq!(
			&delivered[MAX_RECEIVED_MESSAGES - 1..],
			&[Payload::filled(10), Payload::filled(11), Payload::filled(22)]
		);
	}

	#[test]
	fn out_of_window_and_unseen_sequences_do_not_trigger_acknowledgement_storms() {
		let start = Instant::now();
		let mut receiver = Stream::new();
		// Consume the initial keepalive so any packet sent before KEEPALIVE_INTERVAL proves acknowledgement_due was set.
		let _ = receiver.flush(ID, start);

		// Bogus far-future and pre-first-message wraparound sequences must be ignored completely.
		for bogus_sequence in [WINDOW as u16, 2_000, 32_767, u16::MAX - 5, u16::MAX] {
			let packet = MessagePacket::new(ID, bogus_sequence, Acknowledgement::default(), Payload::filled(9)).into();
			receiver.receive(&packet);
			assert_eq!(
				receiver.flush(ID, start + Duration::from_millis(1)),
				[],
				"bogus sequence {bogus_sequence} must not trigger an ACK"
			);
		}

		// Deliver a genuine message, consume its ACK, then verify a real duplicate IS acknowledged while far-future is not.
		let valid = MessagePacket::new(ID, 0, Acknowledgement::default(), Payload::filled(1)).into();
		receiver.receive(&valid);
		assert!(matches!(
			&receiver.flush(ID, start + Duration::from_millis(2))[..],
			[Packets::KeepAlive(ka)] if ka.get_acknowledgement() == Acknowledgement::new(0, 1)
		));

		// Far-future sequence still does not trigger an ACK.
		let far_future = MessagePacket::new(ID, (WINDOW + 1) as u16, Acknowledgement::default(), Payload::filled(2)).into();
		receiver.receive(&far_future);
		assert_eq!(receiver.flush(ID, start + Duration::from_millis(3)), []);

		// Recent duplicate of message 0 DOES trigger an ACK so the peer stops retrying.
		receiver.receive(&valid);
		assert!(matches!(
			&receiver.flush(ID, start + Duration::from_millis(4))[..],
			[Packets::KeepAlive(ka)] if ka.get_acknowledgement() == Acknowledgement::new(0, 1)
		));
	}
}
