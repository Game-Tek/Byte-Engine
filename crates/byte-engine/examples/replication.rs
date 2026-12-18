//! Creates connected replication endpoints as a networking smoke test.

use std::{
	sync::mpsc::{Receiver, Sender, channel},
	time::Instant,
};

use byte_engine::{
	network::{
		Payload, Replicable,
		datagram::{ClientDatagramPipeline, EncodedDatagram, ServerDatagramPipeline},
	},
	simulation::space::Positionable,
};
use math::Point;
use serde::{Deserialize, Serialize};

fn main() {
	let mut server = ChannelServer::default();
	let mut client_a = server.client();
	let mut client_b = server.client();
	let mut update = || {
		client_a.update(Instant::now());
		client_b.update(Instant::now());
		server.update(Instant::now());
	};

	let replicable_factory = byte_engine::core::standalone::factory();
	replicable_factory.create(Object {
		position: Point::new(0.5, 0.5, 0.5),
		payload: Commands::Spawn as u8,
	});
	update();
	update();
	update();

	server.send(true, Payload::new(&[Commands::Spawn as u8]).unwrap());
	client_a.update(Instant::now());
	client_b.update(Instant::now());
	server.update(Instant::now());
	for (_, data) in server.drain_received() {
		if data[0] == Commands::Spawn as u8 {
			println!("Requested spawn");
		}
	}
}

struct Endpoint<P> {
	pipeline: P,
	incoming: Receiver<EncodedDatagram>,
	outgoing: Sender<EncodedDatagram>,
	outbound: Vec<EncodedDatagram>,
}

impl<P> Endpoint<P> {
	fn send_outbound(&mut self) {
		for datagram in self.outbound.drain(..) {
			let _ = self.outgoing.send(datagram);
		}
	}
}

#[derive(Default)]
struct ChannelServer {
	peers: Vec<Endpoint<ServerDatagramPipeline>>,
	received: Vec<(u64, Payload)>,
}

impl ChannelServer {
	fn client(&mut self) -> ChannelClient {
		let (to_client, client_incoming) = channel();
		let (to_server, server_incoming) = channel();
		let salt = self.peers.len() as u64 + 1;
		self.peers.push(Endpoint {
			pipeline: ServerDatagramPipeline::default(),
			incoming: server_incoming,
			outgoing: to_client,
			outbound: Vec::new(),
		});
		ChannelClient(Endpoint {
			pipeline: ClientDatagramPipeline::new(salt),
			incoming: client_incoming,
			outgoing: to_server,
			outbound: Vec::new(),
		})
	}

	fn update(&mut self, current_time: Instant) {
		for peer in &mut self.peers {
			while let Ok(datagram) = peer.incoming.try_recv() {
				peer.pipeline
					.process_datagram(datagram.as_bytes(), current_time, &mut peer.outbound);
				peer.send_outbound();
			}
			peer.pipeline.advance(current_time, &mut peer.outbound);
			peer.send_outbound();
			if let Some(id) = peer.pipeline.connection_id() {
				self.received.extend(peer.pipeline.drain_received().map(|data| (id, data)));
			}
		}
	}

	fn send(&mut self, reliable: bool, data: Payload) {
		for peer in self.peers.iter_mut().filter(|peer| peer.pipeline.is_connected()) {
			peer.pipeline.send(reliable, data);
		}
	}

	fn drain_received(&mut self) -> impl Iterator<Item = (u64, Payload)> + '_ {
		self.received.drain(..)
	}
}

struct ChannelClient(Endpoint<ClientDatagramPipeline>);

impl ChannelClient {
	fn update(&mut self, current_time: Instant) {
		let endpoint = &mut self.0;
		while let Ok(datagram) = endpoint.incoming.try_recv() {
			endpoint
				.pipeline
				.process_datagram(datagram.as_bytes(), current_time, &mut endpoint.outbound);
			endpoint.send_outbound();
		}
		endpoint.pipeline.advance(current_time, &mut endpoint.outbound);
		endpoint.send_outbound();
	}
}

#[repr(u8)]
#[derive(Debug, Clone, Serialize, Deserialize)]
enum Commands {
	Spawn,
}

#[derive(Clone)]
struct Object {
	position: Point,
	payload: u8,
}

impl Positionable for Object {
	fn position(&self) -> Point {
		self.position
	}
	fn set_position(&mut self, position: Point) {
		self.position = position;
	}
}

impl Replicable for Object {
	fn payload(&self) -> &u8 {
		&self.payload
	}
}
