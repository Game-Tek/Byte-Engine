//! BETP client/server integration and replication contracts.
//!
//! Host a session with [`Server::bind`] and join it with [`Client::connect`].
//! Both run over UDP and route every datagram through the [`datagram`]
//! pipelines. Implement [`Replicable`] on application messages that need retry
//! and importance semantics.

#[cfg(test)]
mod adverse_tests;
#[cfg(test)]
mod channel;
pub mod client;
/// Raw BETP datagram processing for transport adapters and defensive tests.
pub mod datagram;
pub mod replicable;
pub mod server;

/// Application data for one send, up to [`betp::packets::MAX_PAYLOAD_SIZE`] bytes.
pub use betp::packets::{MAX_PAYLOAD_SIZE, Payload, PayloadTooLarge};
/// The connection events [`Server::drain_events`] reports.
pub use betp::server::Events as ServerEvents;
pub use client::{Client, ClientCreateError};
pub use replicable::Importance;
pub use replicable::Replicable;
pub use server::{Server, ServerCreateError};

/// A one-byte payload of `fill`, for tests.
#[cfg(test)]
fn payload(fill: u8) -> Payload {
	Payload::new(&[fill]).expect("one byte fits a payload")
}

#[cfg(test)]
mod udp_tests;

/// The most UDP datagrams one `update` call drains before running session timers and retries.
pub(crate) const MAX_DATAGRAMS_PER_TICK: usize = 1024;
/// The most transient socket errors (such as ICMP unreachable or oversized datagrams) tolerated in one `update` call.
pub(crate) const MAX_TRANSIENT_ERRORS_PER_TICK: usize = 64;
/// Windows socket error `WSAEMSGSIZE`: one received UDP datagram was larger than the receive buffer.
#[cfg(windows)]
const WSAEMSGSIZE: i32 = 10040;

/// Returns a fresh handshake salt. Both peers' salts make up the connection id, so each session draws unpredictable
/// entropy from the operating system's CSPRNG when available.
fn random_salt() -> u64 {
	if let Ok(salt) = getrandom::u64() {
		return salt;
	}

	use std::hash::BuildHasher;

	let now = std::time::SystemTime::now();
	let instant = std::time::Instant::now();
	std::hash::RandomState::new().hash_one((now, instant))
}

/// Returns whether a socket error reports a past datagram or oversized UDP packet rather than a broken socket.
/// Datagrams to a closed port or larger than the receive buffer come back as these on the next call, and they must
/// not end the session.
fn is_transient(error: &std::io::Error) -> bool {
	if matches!(
		error.kind(),
		std::io::ErrorKind::ConnectionRefused | std::io::ErrorKind::ConnectionReset | std::io::ErrorKind::Interrupted
	) {
		return true;
	}

	#[cfg(windows)]
	if error.raw_os_error() == Some(WSAEMSGSIZE) {
		return true;
	}

	false
}

#[cfg(test)]
mod tests {
	use std::io::{Error, ErrorKind};

	use super::*;

	#[test]
	fn random_salt_produces_distinct_values_across_consecutive_calls() {
		let mut salts: Vec<u64> = (0..64).map(|_| random_salt()).collect();
		salts.sort_unstable();
		salts.dedup();
		assert_eq!(salts.len(), 64);
	}

	#[test]
	fn is_transient_classifies_icmp_interrupted_and_fatal_socket_errors() {
		for kind in [
			ErrorKind::ConnectionRefused,
			ErrorKind::ConnectionReset,
			ErrorKind::Interrupted,
		] {
			assert!(is_transient(&Error::from(kind)), "{kind:?} should be transient");
		}
		for kind in [ErrorKind::WouldBlock, ErrorKind::PermissionDenied, ErrorKind::BrokenPipe] {
			assert!(!is_transient(&Error::from(kind)), "{kind:?} should not be transient");
		}
		#[cfg(windows)]
		assert!(is_transient(&Error::from_raw_os_error(WSAEMSGSIZE)));
	}
}
