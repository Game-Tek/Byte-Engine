//! Provides the API and protocol state for BETP clients.

pub mod session;

pub use session::Session;

/// An error returned by [`Session::update`] when a received packet fails session validation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Errors {
	/// A server challenge carried a client salt that does not match this session.
	BadSalt,
	/// A packet carried a connection ID that does not match this session.
	BadConnectionId,
}

impl std::fmt::Display for Errors {
	fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
		match self {
			Self::BadSalt => write!(
				formatter,
				"Challenge packet salt did not match the active client session. The most likely cause is a stale, misrouted, or spoofed handshake packet. Discard the datagram and wait for a challenge matching the client salt."
			),
			Self::BadConnectionId => write!(
				formatter,
				"Packet connection ID did not match the active client session. The most likely cause is traffic from another peer or a prior session. Discard the datagram and keep routing only matching session traffic."
			),
		}
	}
}

impl std::error::Error for Errors {}
