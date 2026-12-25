//! UDP transport for an authoritative BETP server.

use std::{
	io::ErrorKind,
	net::{SocketAddr, ToSocketAddrs, UdpSocket},
	time::{Duration, Instant},
};

use betp::{
	packets::{DisconnectPacket, Packets, Payload},
	server::Events,
};

use crate::network::{
	MAX_DATAGRAMS_PER_TICK, MAX_TRANSIENT_ERRORS_PER_TICK,
	datagram::{DatagramOutcome, EncodedDatagram, MAX_BETP_DATAGRAM_SIZE, ServerDatagramPipeline},
	is_transient, random_salt,
};

/// The most established clients the server tracks at once.
const MAX_PEERS: usize = 64;
/// The most unverified handshakes the server tracks at once, separate from [`MAX_PEERS`].
const MAX_PENDING_PEERS: usize = 32;
/// The most connection events buffered before the application drains them.
const MAX_SERVER_EVENTS: usize = 1024;
/// The most received payloads buffered across all clients before the application drains them.
const MAX_SERVER_RECEIVED: usize = 4096;
/// How long a peer may take to finish the handshake before its slot is freed.
const HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(5);

/// The `ServerCreateError` enum separates failures that callers can report while opening a server socket.
#[derive(Debug)]
pub enum ServerCreateError {
	Bind(std::io::Error),
	Configure(std::io::Error),
}

impl std::fmt::Display for ServerCreateError {
	fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
		match self {
			Self::Bind(error) => write!(
				formatter,
				"Failed to bind UDP server socket: {error}. The most likely cause is that another process already uses the port."
			),
			Self::Configure(error) => write!(
				formatter,
				"Failed to configure nonblocking UDP I/O: {error}. The most likely cause is that the operating system rejected the socket mode."
			),
		}
	}
}

impl std::error::Error for ServerCreateError {
	fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
		match self {
			Self::Bind(error) | Self::Configure(error) => Some(error),
		}
	}
}

/// The `Server` struct lets an application host one BETP session per client on a single UDP socket.
///
/// Create it with [`Self::bind`], then call [`Self::update`] once per application tick. After each update, handle
/// [`Self::drain_events`] and [`Self::drain_received`], and queue payloads with [`Self::send`] or
/// [`Self::send_to_client`]. Dropping the server tells every connected client that the session ended.
pub struct Server {
	socket: UdpSocket,
	peers: Vec<Peer>,
	events: Vec<Events>,
	received: Vec<(u64, Payload)>,
	outbound: Vec<EncodedDatagram>,
	/// Monotonic tie-breaker for FIFO eviction of stale pending handshakes when timestamps match.
	next_peer_order: u64,
}

/// One remote address and the session it is negotiating or using.
struct Peer {
	address: SocketAddr,
	pipeline: ServerDatagramPipeline,
	opened: Instant,
	opened_order: u64,
	/// Set when the session times out, so the update forgets the peer once every peer has advanced.
	timed_out: bool,
}

impl Server {
	/// Opens a nonblocking server socket on `address`.
	///
	/// Bind port `0` to let the operating system pick a free port, and read it back with [`Self::local_addr`].
	/// Next, call [`Self::update`] on every application tick so clients can connect.
	pub fn bind<A: ToSocketAddrs>(address: A) -> Result<Self, ServerCreateError> {
		let socket = UdpSocket::bind(address).map_err(ServerCreateError::Bind)?;
		socket.set_nonblocking(true).map_err(ServerCreateError::Configure)?;

		Ok(Self {
			socket,
			peers: Vec::with_capacity(MAX_PEERS),
			events: Vec::new(),
			received: Vec::new(),
			outbound: Vec::new(),
			next_peer_order: 0,
		})
	}

	/// Returns the address clients connect to.
	pub fn local_addr(&self) -> std::io::Result<SocketAddr> {
		self.socket.local_addr()
	}

	/// Reads every pending datagram, then advances retries, keepalives, and timeouts for each peer.
	///
	/// A client that sends nothing, not even a keepalive, for [`betp::TIMEOUT`] is disconnected.
	///
	/// Afterwards, [`Self::drain_events`] reports connected and disconnected clients and [`Self::drain_received`]
	/// returns their payloads. Returns an error only when the socket itself fails.
	pub fn update(&mut self, current_time: Instant) -> std::io::Result<()> {
		// One spare byte lets the pipeline reject an oversized datagram instead of reading a truncated one.
		let mut buffer = [0u8; MAX_BETP_DATAGRAM_SIZE + 1];
		let mut received_datagrams = 0usize;
		let mut transient_errors = 0usize;
		while received_datagrams < MAX_DATAGRAMS_PER_TICK && transient_errors < MAX_TRANSIENT_ERRORS_PER_TICK {
			let (length, address) = match self.socket.recv_from(&mut buffer) {
				Ok(received) => {
					received_datagrams += 1;
					received
				}
				Err(error) if error.kind() == ErrorKind::WouldBlock => break,
				Err(error) if is_transient(&error) => {
					transient_errors += 1;
					continue;
				}
				Err(error) => return Err(error),
			};
			self.route(address, &buffer[..length], current_time);
		}

		for peer in &mut self.peers {
			// `ServerSession::update` already emits `DisconnectPacket` into `self.outbound` on timeout transitions.
			let outcome = peer.pipeline.advance(current_time, &mut self.outbound);
			send_datagrams(&self.socket, peer.address, &self.outbound);
			if let Some(id) = peer.pipeline.connection_id() {
				collect_received(&mut self.received, id, &mut peer.pipeline);
			}
			if let DatagramOutcome::Disconnected { id: Some(id) } = outcome {
				push_event(&mut self.events, Events::ClientDisconnected { id });
				peer.timed_out = true;
			}
		}

		self.peers.retain(|peer| {
			!peer.timed_out
				&& !peer.pipeline.has_ended()
				&& (peer.pipeline.is_connected() || current_time.duration_since(peer.opened) < HANDSHAKE_TIMEOUT)
		});

		Ok(())
	}

	/// Feeds one datagram to the session of the address that sent it. A new address gets a session only when its
	/// datagram is a canonical connection request, so stray traffic cannot allocate peer state or hold client slots.
	fn route(&mut self, address: SocketAddr, datagram: &[u8], current_time: Instant) {
		let index = match self.peers.iter().position(|peer| peer.address == address) {
			Some(index) => index,
			None => {
				// Reject anything other than a canonical `ConnectionRequest` before allocating a peer or drawing a salt.
				if datagram.len() > MAX_BETP_DATAGRAM_SIZE {
					log::debug!("Dropped an oversized datagram from unknown peer {address}.");
					return;
				}
				if !matches!(betp::read_packet(datagram), Ok(Packets::ConnectionRequest(_))) {
					log::debug!("Dropped a non-connection-request datagram from unknown peer {address}.");
					return;
				}

				if self.connected_clients() >= MAX_PEERS {
					log::debug!("Ignored a connection request from {address} because every client slot is in use.");
					return;
				}

				let pending_count = self.peers.iter().filter(|peer| !peer.pipeline.is_connected()).count();
				if pending_count >= MAX_PENDING_PEERS
					&& let Some(oldest_index) = self
						.peers
						.iter()
						.enumerate()
						.filter(|(_, peer)| !peer.pipeline.is_connected())
						.min_by_key(|(_, peer)| (peer.opened, peer.opened_order))
						.map(|(index, _)| index)
				{
					self.peers.swap_remove(oldest_index);
				}

				let opened_order = self.next_peer_order;
				self.next_peer_order = self.next_peer_order.wrapping_add(1);
				self.peers.push(Peer {
					address,
					pipeline: ServerDatagramPipeline::new(random_salt()),
					opened: current_time,
					opened_order,
					timed_out: false,
				});
				self.peers.len() - 1
			}
		};

		let outcome = self.peers[index]
			.pipeline
			.process_datagram(datagram, current_time, &mut self.outbound);
		send_datagrams(&self.socket, address, &self.outbound);

		match outcome {
			DatagramOutcome::Connected { id } => {
				let collides = self
					.peers
					.iter()
					.enumerate()
					.any(|(other, peer)| other != index && peer.pipeline.connection_id() == Some(id));
				let at_capacity = self
					.peers
					.iter()
					.enumerate()
					.filter(|(other, peer)| *other != index && peer.pipeline.is_connected())
					.count()
					>= MAX_PEERS;
				if collides || at_capacity {
					if collides {
						log::warn!(
							"Rejected duplicate connection id {id} from {address}. The most likely cause is a handshake salt collision with an active peer. Retry the connection with a fresh client salt."
						);
					} else {
						log::debug!("Rejected handshake completion from {address} because every client slot is in use.");
					}
					send_disconnect(&self.socket, address, id);
					self.peers.swap_remove(index);
					return;
				}
				push_event(&mut self.events, Events::ClientConnected { id });
			}
			DatagramOutcome::Disconnected { id: Some(id) } => {
				push_event(&mut self.events, Events::ClientDisconnected { id });
				self.peers.swap_remove(index);
			}
			DatagramOutcome::Disconnected { id: None } => {
				self.peers.swap_remove(index);
			}
			DatagramOutcome::Handled => {
				if let Some(id) = self.peers[index].pipeline.connection_id() {
					collect_received(&mut self.received, id, &mut self.peers[index].pipeline);
				}
			}
			DatagramOutcome::Dropped(reason) => log::debug!("Dropped a datagram from {address}: {reason:?}"),
		}
	}

	/// Removes the connection events gathered by [`Self::update`] and [`Self::disconnect_client`].
	pub fn drain_events(&mut self) -> impl Iterator<Item = Events> + '_ {
		self.events.drain(..)
	}

	/// Removes every payload received since the last drain, each with the connection id of its sender. Each client's
	/// reliable payloads come in the order that client sent them.
	pub fn drain_received(&mut self) -> impl Iterator<Item = (u64, Payload)> + '_ {
		self.received.drain(..)
	}

	/// Returns how many clients finished the handshake and have not disconnected.
	pub fn connected_clients(&self) -> usize {
		self.connected().count()
	}

	/// Queues a payload for every connected client. The next [`Self::update`] sends it.
	pub fn send(&mut self, reliable: bool, data: Payload) {
		for peer in self.peers.iter_mut().filter(|peer| peer.pipeline.is_connected()) {
			let _ = peer.pipeline.send(reliable, data);
		}
	}

	/// Queues a payload for one connected client, returning `false` if the client is unknown or its outbound queue is
	/// full.
	pub fn send_to_client(&mut self, connection_id: u64, reliable: bool, data: Payload) -> bool {
		let Some(peer) = self
			.peers
			.iter_mut()
			.find(|peer| peer.pipeline.connection_id() == Some(connection_id))
		else {
			return false;
		};
		peer.pipeline.send(reliable, data)
	}

	/// Ends one client's session now and reports it through [`Self::drain_events`].
	pub fn disconnect_client(&mut self, connection_id: u64) {
		if let Some(index) = self
			.peers
			.iter()
			.position(|peer| peer.pipeline.connection_id() == Some(connection_id))
		{
			let peer = self.peers.swap_remove(index);
			send_disconnect(&self.socket, peer.address, connection_id);
			push_event(&mut self.events, Events::ClientDisconnected { id: connection_id });
		}
	}

	fn connected(&self) -> impl Iterator<Item = (SocketAddr, u64)> + '_ {
		self.peers
			.iter()
			.filter_map(|peer| Some((peer.address, peer.pipeline.connection_id()?)))
	}
}

impl Drop for Server {
	/// Tells every connected client that the session ended, so none waits for a timeout.
	fn drop(&mut self) {
		for (address, id) in self.connected() {
			send_disconnect(&self.socket, address, id);
		}
	}
}

/// Records one connection event unless the server event buffer reached [`MAX_SERVER_EVENTS`].
fn push_event(events: &mut Vec<Events>, event: Events) {
	if events.len() < MAX_SERVER_EVENTS {
		events.push(event);
	} else {
		log::warn!(
			"Dropped server event {event:?} because the event queue reached its {MAX_SERVER_EVENTS}-entry limit. The most likely cause is that the application did not call `Server::drain_events` each tick. Call `drain_events` after every `Server::update`."
		);
	}
}

/// Pulls delivered payloads from `pipeline` up to [`MAX_SERVER_RECEIVED`], leaving any overflow buffered in the peer's
/// bounded receive queue until the application drains.
fn collect_received(received: &mut Vec<(u64, Payload)>, id: u64, pipeline: &mut ServerDatagramPipeline) {
	let remaining = MAX_SERVER_RECEIVED.saturating_sub(received.len());
	if remaining > 0 {
		received.extend(pipeline.drain_received().take(remaining).map(|data| (id, data)));
	}
}

/// Sends one best-effort disconnect. A lost one leaves the peer to notice through its own timeout.
fn send_disconnect(socket: &UdpSocket, address: SocketAddr, connection_id: u64) {
	let datagram = EncodedDatagram::encode(DisconnectPacket::new(connection_id).into());
	send_datagrams(socket, address, std::slice::from_ref(&datagram));
}

/// Sends datagrams to one peer best effort. UDP may lose any of them anyway, and BETP retries the reliable ones.
fn send_datagrams(socket: &UdpSocket, address: SocketAddr, datagrams: &[EncodedDatagram]) {
	for datagram in datagrams {
		let _ = socket.send_to(datagram.as_bytes(), address);
	}
}

#[cfg(test)]
mod tests {
	use betp::packets::{Acknowledgement, ChallengeResponsePacket, ConnectionRequestPacket, DataPacket};

	use super::*;
	use crate::network::{Client, payload};

	#[test]
	fn duplicate_connection_id_is_rejected_and_disconnected_without_affecting_existing_peer() {
		let mut server = Server::bind("127.0.0.1:0").unwrap();
		let address = server.local_addr().unwrap();
		let mut client_a = Client::connect(address).unwrap();
		let now = Instant::now();

		for _ in 0..10 {
			client_a.update(now).unwrap();
			server.update(now).unwrap();
			std::thread::sleep(Duration::from_millis(1));
		}
		assert!(client_a.is_connected());
		let id_a = client_a.connection_id().unwrap();
		let _ = server.drain_events().count();

		// Simulate a second peer whose handshake salt happens to derive the same connection id as `client_a`.
		let collider = UdpSocket::bind("127.0.0.1:0").unwrap();
		collider.connect(address).unwrap();
		collider.set_read_timeout(Some(Duration::from_millis(200))).unwrap();
		let collider_addr = collider.local_addr().unwrap();

		let mut colliding_pipeline = ServerDatagramPipeline::new(id_a);
		let mut scratch = Vec::new();
		let request = EncodedDatagram::encode(ConnectionRequestPacket::new(0).into());
		assert_eq!(
			colliding_pipeline.process_datagram(request.as_bytes(), now, &mut scratch),
			DatagramOutcome::Handled
		);
		server.peers.push(Peer {
			address: collider_addr,
			pipeline: colliding_pipeline,
			opened: now,
			opened_order: server.next_peer_order,
			timed_out: false,
		});
		server.next_peer_order += 1;

		let response = EncodedDatagram::encode(ChallengeResponsePacket::new(id_a).into());
		collider.send(response.as_bytes()).unwrap();
		std::thread::sleep(Duration::from_millis(2));
		server.update(now).unwrap();
		std::thread::sleep(Duration::from_millis(2));

		// Server must reject the colliding peer, notify it with Disconnect, and keep `client_a` intact.
		assert_eq!(server.connected_clients(), 1);
		assert_eq!(server.drain_events().count(), 0);
		let mut buffer = [0u8; MAX_BETP_DATAGRAM_SIZE + 1];
		let len = collider
			.recv(&mut buffer)
			.expect("rejected duplicate peer must receive DisconnectPacket");
		assert_eq!(
			betp::read_packet(&buffer[..len]),
			Ok(DisconnectPacket::new(id_a).into())
		);

		assert!(client_a.send(true, payload(0x44)));
		for _ in 0..5 {
			client_a.update(now).unwrap();
			server.update(now).unwrap();
			std::thread::sleep(Duration::from_millis(1));
		}
		assert_eq!(server.drain_received().collect::<Vec<_>>(), [(id_a, payload(0x44))]);
	}

	#[test]
	fn server_event_and_received_queues_enforce_hard_caps() {
		let mut events = Vec::new();
		for id in 0..(MAX_SERVER_EVENTS as u64 + 32) {
			push_event(&mut events, Events::ClientConnected { id });
		}
		assert_eq!(events.len(), MAX_SERVER_EVENTS);

		let now = Instant::now();
		let mut pipeline = ServerDatagramPipeline::new(0x1111);
		let mut scratch = Vec::new();
		let request = EncodedDatagram::encode(ConnectionRequestPacket::new(0x2222).into());
		pipeline.process_datagram(request.as_bytes(), now, &mut scratch);
		let id = 0x1111 ^ 0x2222;
		let response = EncodedDatagram::encode(ChallengeResponsePacket::new(id).into());
		assert_eq!(
			pipeline.process_datagram(response.as_bytes(), now, &mut scratch),
			DatagramOutcome::Connected { id }
		);

		let mut received = vec![(id, payload(0)); MAX_SERVER_RECEIVED - 1];
		for fill in 1..=5u8 {
			let data = EncodedDatagram::encode(DataPacket::new(id, Acknowledgement::default(), payload(fill)).into());
			pipeline.process_datagram(data.as_bytes(), now, &mut scratch);
		}
		collect_received(&mut received, id, &mut pipeline);
		assert_eq!(received.len(), MAX_SERVER_RECEIVED);
		assert_eq!(received.last(), Some(&(id, payload(1))));

		// Overflow payloads remain buffered in the pipeline and deliver once the server queue is drained.
		received.clear();
		collect_received(&mut received, id, &mut pipeline);
		assert_eq!(
			received,
			vec![
				(id, payload(2)),
				(id, payload(3)),
				(id, payload(4)),
				(id, payload(5)),
			]
		);
	}
}
