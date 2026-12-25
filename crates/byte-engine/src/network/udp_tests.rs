//! Loopback tests for the UDP [`Client`] and [`Server`] through real sockets.

use std::{
	io::ErrorKind,
	net::{SocketAddr, UdpSocket},
	time::{Duration, Instant},
};

use betp::{
	packets::{
		Acknowledgement, ChallengeResponsePacket, ConnectionRequestPacket, DataPacket, DisconnectPacket, Packets,
	},
	server::Events,
};

use super::{
	Client, MAX_DATAGRAMS_PER_TICK, Server,
	datagram::{EncodedDatagram, MAX_BETP_DATAGRAM_SIZE},
	payload,
};

/// Runs enough client and server updates for loopback datagrams to finish a handshake or a payload round trip.
fn exchange(server: &mut Server, clients: &mut [&mut Client]) {
	for _ in 0..10 {
		for client in clients.iter_mut() {
			client
				.update(Instant::now())
				.expect("loopback client socket should stay usable");
		}
		server
			.update(Instant::now())
			.expect("loopback server socket should stay usable");
		std::thread::sleep(Duration::from_millis(1));
	}
}

fn loopback_server() -> (Server, SocketAddr) {
	let server = Server::bind("127.0.0.1:0").expect("a loopback port should be free");
	let address = server.local_addr().expect("a bound socket has an address");
	(server, address)
}

fn connected(server: &mut Server, address: SocketAddr) -> Client {
	let mut client = Client::connect(address).expect("a loopback client should bind");
	exchange(server, &mut [&mut client]);
	assert!(client.is_connected());
	client
}

#[test]
fn a_client_connects_and_exchanges_each_payload_once_in_both_directions() {
	let (mut server, address) = loopback_server();
	let mut client = connected(&mut server, address);
	let id = client.connection_id().expect("a connected client has an id");

	assert!(
		matches!(server.drain_events().collect::<Vec<_>>()[..], [Events::ClientConnected { id: connected }] if connected == id)
	);

	client.send(true, payload(7));
	server.send_to_client(id, true, payload(9));
	exchange(&mut server, &mut [&mut client]);
	// More updates retry any unacknowledged reliable send, which must not deliver it again.
	exchange(&mut server, &mut [&mut client]);

	assert_eq!(server.drain_received().collect::<Vec<_>>(), [(id, payload(7))]);
	assert_eq!(client.drain_received().collect::<Vec<_>>(), [payload(9)]);
}

#[test]
fn two_clients_share_one_server_socket_without_crossing_sessions() {
	let (mut server, address) = loopback_server();
	let mut client_a = connected(&mut server, address);
	let mut client_b = connected(&mut server, address);
	let (id_a, id_b) = (client_a.connection_id().unwrap(), client_b.connection_id().unwrap());

	assert_ne!(id_a, id_b);
	assert_eq!(server.connected_clients(), 2);

	client_a.send(false, payload(1));
	client_b.send(false, payload(2));
	server.send(false, payload(3));
	exchange(&mut server, &mut [&mut client_a, &mut client_b]);

	let mut received = server.drain_received().collect::<Vec<_>>();
	received.sort_by_key(|(_, data)| data[0]);
	assert_eq!(received, [(id_a, payload(1)), (id_b, payload(2))]);
	assert_eq!(client_a.drain_received().collect::<Vec<_>>(), [payload(3)]);
	assert_eq!(client_b.drain_received().collect::<Vec<_>>(), [payload(3)]);
}

#[test]
fn a_dropped_client_is_reported_disconnected_without_a_timeout() {
	let (mut server, address) = loopback_server();
	let client = connected(&mut server, address);
	let id = client.connection_id().unwrap();
	let _ = server.drain_events().count();

	drop(client);
	exchange(&mut server, &mut []);

	assert!(matches!(server.drain_events().collect::<Vec<_>>()[..], [Events::ClientDisconnected { id: gone }] if gone == id));
	assert_eq!(server.connected_clients(), 0);
}

#[test]
fn the_server_times_out_a_silent_client_and_tells_it_the_session_ended() {
	let (mut server, address) = loopback_server();
	let mut client = connected(&mut server, address);
	let id = client.connection_id().unwrap();
	let _ = server.drain_events().count();

	server.update(Instant::now() + Duration::from_secs(6)).unwrap();
	exchange(&mut server, &mut [&mut client]);

	assert!(matches!(server.drain_events().collect::<Vec<_>>()[..], [Events::ClientDisconnected { id: gone }] if gone == id));
	assert!(!client.is_connected());
}

#[test]
fn a_dropped_server_ends_its_clients_sessions() {
	let (mut server, address) = loopback_server();
	let mut client = connected(&mut server, address);

	drop(server);
	for _ in 0..10 {
		client.update(Instant::now()).unwrap();
		std::thread::sleep(Duration::from_millis(1));
	}

	assert!(!client.is_connected());
}

#[test]
fn a_client_started_before_the_server_connects_once_the_server_listens() {
	// Reserve a free port, then release it so the client first talks to a closed port.
	let address = UdpSocket::bind("127.0.0.1:0").unwrap().local_addr().unwrap();
	let start = Instant::now();
	let mut client = Client::connect(address).unwrap();
	for _ in 0..3 {
		client.update(start).unwrap();
		std::thread::sleep(Duration::from_millis(1));
	}

	let mut server = Server::bind(address).expect("the released port should still be free");
	// Handshake retries are paced by `betp::RETRY_INTERVAL`, so advance past one retry window.
	let retry_time = start + betp::RETRY_INTERVAL;
	for _ in 0..10 {
		client.update(retry_time).unwrap();
		server.update(retry_time).unwrap();
		std::thread::sleep(Duration::from_millis(1));
	}

	assert!(client.is_connected());
	assert_eq!(server.connected_clients(), 1);
}

#[test]
fn keepalives_hold_an_idle_session_open_past_the_timeout_without_reaching_the_application() {
	let (mut server, address) = loopback_server();
	let mut client = connected(&mut server, address);
	let _ = server.drain_events().count();
	let start = Instant::now();

	// Neither side has anything to send for longer than the timeout.
	for step in 1..=60 {
		let now = start + Duration::from_millis(100) * step;
		client.update(now).unwrap();
		server.update(now).unwrap();
		std::thread::sleep(Duration::from_millis(1));
	}

	assert!(client.is_connected());
	assert_eq!(server.connected_clients(), 1);
	assert_eq!(server.drain_events().count(), 0);
	assert_eq!(server.drain_received().count(), 0);
	assert_eq!(client.drain_received().count(), 0);
}

#[test]
fn a_client_ends_its_session_when_the_server_goes_quiet() {
	let (mut server, address) = loopback_server();
	let mut client = connected(&mut server, address);

	// The server stays bound but stops answering, as a frozen or crashed host would.
	client.update(Instant::now() + Duration::from_secs(6)).unwrap();

	assert!(!client.is_connected());
	assert_eq!(client.connection_id(), None);
}

#[test]
fn a_burst_of_reliable_payloads_larger_than_the_window_arrives_complete_and_in_order() {
	let (mut server, address) = loopback_server();
	let mut client = connected(&mut server, address);
	let count = betp::WINDOW * 3 + 5;

	for index in 0..count {
		client.send(true, payload(index as u8));
	}
	exchange(&mut server, &mut [&mut client]);

	let received = server.drain_received().map(|(_, data)| data[0]).collect::<Vec<_>>();
	assert_eq!(received, (0..count).map(|index| index as u8).collect::<Vec<_>>());
}

#[test]
fn dropping_a_connecting_client_frees_the_server_slot_without_waiting_for_timeout() {
	let (mut server, address) = loopback_server();
	let mut client = Client::connect(address).unwrap();
	let now = Instant::now();

	// Advance until the server accepts `ChallengeResponse`, stopping before the client reads confirmation.
	for _ in 0..20 {
		client.update(now).unwrap();
		std::thread::sleep(Duration::from_millis(1));
		server.update(now).unwrap();
		if server.connected_clients() == 1 {
			break;
		}
		std::thread::sleep(Duration::from_millis(1));
	}

	assert!(!client.is_connected());
	assert_eq!(client.connection_id(), None);
	assert_eq!(server.connected_clients(), 1);
	let connected_id = match server.drain_events().collect::<Vec<_>>()[..] {
		[Events::ClientConnected { id }] => id,
		ref other => panic!("expected one ClientConnected event, got {other:?}"),
	};

	// Dropping the client during Connecting must still send DisconnectPacket so the server drops the peer now.
	drop(client);
	exchange(&mut server, &mut []);

	assert_eq!(server.connected_clients(), 0);
	assert!(
		matches!(server.drain_events().collect::<Vec<_>>()[..], [Events::ClientDisconnected { id }] if id == connected_id)
	);
}

#[test]
fn client_ends_on_unreachable_server_timeout_and_rejects_post_disconnect_sends() {
	// Hold a silent socket open so the client never receives a Challenge.
	let blackhole = UdpSocket::bind("127.0.0.1:0").unwrap();
	let address = blackhole.local_addr().unwrap();
	let start = Instant::now();
	let mut client = Client::connect(address).unwrap();

	client.update(start).unwrap();
	assert!(!client.has_ended());
	assert!(client.send(true, payload(1)));

	client.update(start + betp::TIMEOUT + Duration::from_millis(1)).unwrap();
	assert!(client.has_ended());
	assert!(!client.is_connected());
	assert!(!client.send(true, payload(2)));
	assert!(!client.send(false, payload(3)));
}

#[test]
fn server_timeout_emits_single_disconnect_packet_without_duplicates() {
	let (mut server, address) = loopback_server();
	let raw = UdpSocket::bind("127.0.0.1:0").unwrap();
	raw.connect(address).unwrap();
	raw.set_read_timeout(Some(Duration::from_millis(200))).unwrap();

	let start = Instant::now();
	let client_salt = 0x55AA_1234_9876_0001u64;
	let request = EncodedDatagram::encode(ConnectionRequestPacket::new(client_salt).into());
	raw.send(request.as_bytes()).unwrap();
	for _ in 0..10 {
		std::thread::sleep(Duration::from_millis(1));
		server.update(start).unwrap();
	}

	let mut buffer = [0u8; MAX_BETP_DATAGRAM_SIZE + 1];
	let len = raw.recv(&mut buffer).expect("server must reply with Challenge");
	let Packets::Challenge(challenge) = betp::read_packet(&buffer[..len]).unwrap() else {
		panic!("expected Challenge packet");
	};
	let connection_id = client_salt ^ challenge.get_server_salt();
	let response = EncodedDatagram::encode(ChallengeResponsePacket::new(connection_id).into());
	raw.send(response.as_bytes()).unwrap();
	for _ in 0..10 {
		std::thread::sleep(Duration::from_millis(1));
		server.update(start).unwrap();
		if server.connected_clients() == 1 {
			break;
		}
	}
	assert_eq!(server.connected_clients(), 1);

	// Drain initial keepalive confirmation before triggering timeout.
	raw.set_nonblocking(true).unwrap();
	std::thread::sleep(Duration::from_millis(2));
	while raw.recv(&mut buffer).is_ok() {}

	server.update(start + betp::TIMEOUT + Duration::from_secs(1)).unwrap();
	std::thread::sleep(Duration::from_millis(5));

	let mut received = Vec::new();
	loop {
		match raw.recv(&mut buffer) {
			Ok(len) => received.push(betp::read_packet(&buffer[..len]).unwrap()),
			Err(error) if error.kind() == ErrorKind::WouldBlock => break,
			Err(error) => panic!("unexpected socket error: {error}"),
		}
	}
	assert_eq!(received, vec![Packets::Disconnect(DisconnectPacket::new(connection_id))]);
}

#[test]
fn stray_non_handshake_packets_from_unknown_addresses_cannot_fill_server_slots() {
	let (mut server, address) = loopback_server();
	let now = Instant::now();
	let data_packet = EncodedDatagram::encode(DataPacket::new(42, Acknowledgement::default(), payload(9)).into());
	let disconnect_packet = EncodedDatagram::encode(DisconnectPacket::new(42).into());
	let oversized = [0xABu8; MAX_BETP_DATAGRAM_SIZE + 2];

	// Send non-ConnectionRequest datagrams from more distinct addresses than MAX_PEERS.
	let mut attackers = Vec::with_capacity(72);
	for index in 0..72 {
		let socket = UdpSocket::bind("127.0.0.1:0").unwrap();
		let payload_bytes: &[u8] = match index % 4 {
			0 => b"garbage",
			1 => data_packet.as_bytes(),
			2 => disconnect_packet.as_bytes(),
			_ => &oversized,
		};
		socket.send_to(payload_bytes, address).unwrap();
		attackers.push(socket);
	}
	std::thread::sleep(Duration::from_millis(2));
	server.update(now).unwrap();
	drop(attackers);

	// A legitimate client must still connect and exchange payloads immediately.
	let mut client = connected(&mut server, address);
	client.send(true, payload(0x77));
	exchange(&mut server, &mut [&mut client]);
	assert_eq!(
		server.drain_received().collect::<Vec<_>>(),
		[(client.connection_id().unwrap(), payload(0x77))]
	);
}

#[test]
fn unverified_connection_request_flood_cannot_lock_out_established_or_new_clients() {
	let (mut server, address) = loopback_server();
	let mut existing = connected(&mut server, address);
	let existing_id = existing.connection_id().unwrap();
	let now = Instant::now();

	// Flood more unverified ConnectionRequests than the pending handshake budget.
	let mut attackers = Vec::with_capacity(48);
	for index in 0..48u64 {
		let socket = UdpSocket::bind("127.0.0.1:0").unwrap();
		let request = EncodedDatagram::encode(ConnectionRequestPacket::new(index + 100).into());
		socket.send_to(request.as_bytes(), address).unwrap();
		attackers.push(socket);
	}
	std::thread::sleep(Duration::from_millis(2));
	server.update(now).unwrap();
	drop(attackers);

	// The existing client remains connected and a brand-new client can still connect immediately.
	let mut newcomer = connected(&mut server, address);
	let newcomer_id = newcomer.connection_id().unwrap();
	assert_eq!(server.connected_clients(), 2);

	existing.send(true, payload(1));
	newcomer.send(true, payload(2));
	exchange(&mut server, &mut [&mut existing, &mut newcomer]);

	let mut received = server.drain_received().collect::<Vec<_>>();
	received.sort_by_key(|(_, data)| data[0]);
	assert_eq!(received, [(existing_id, payload(1)), (newcomer_id, payload(2))]);
}

#[test]
fn oversized_udp_datagram_does_not_abort_server_update_or_disrupt_clients() {
	let (mut server, address) = loopback_server();
	let mut client = connected(&mut server, address);
	let attacker = UdpSocket::bind("127.0.0.1:0").unwrap();

	let oversized = [0xFFu8; MAX_BETP_DATAGRAM_SIZE + 2];
	attacker.send_to(&oversized, address).unwrap();
	std::thread::sleep(Duration::from_millis(2));
	server.update(Instant::now()).unwrap();

	client.send(true, payload(0x55));
	exchange(&mut server, &mut [&mut client]);
	assert_eq!(
		server.drain_received().collect::<Vec<_>>(),
		[(client.connection_id().unwrap(), payload(0x55))]
	);
}

#[test]
fn udp_flood_exceeding_per_tick_cap_still_runs_server_advance_and_timeouts() {
	let (mut server, address) = loopback_server();
	let client = connected(&mut server, address);
	let id = client.connection_id().unwrap();
	let _ = server.drain_events().count();
	let attacker = UdpSocket::bind("127.0.0.1:0").unwrap();

	// Queue more datagrams than one update drains, then advance past timeout in a single tick.
	for _ in 0..(MAX_DATAGRAMS_PER_TICK + 128) {
		let _ = attacker.send_to(b"flood", address);
	}
	std::thread::sleep(Duration::from_millis(2));

	server.update(Instant::now() + betp::TIMEOUT + Duration::from_secs(1)).unwrap();
	assert_eq!(server.connected_clients(), 0);
	assert!(matches!(server.drain_events().collect::<Vec<_>>()[..], [Events::ClientDisconnected { id: gone }] if gone == id));
	drop(client);
}
