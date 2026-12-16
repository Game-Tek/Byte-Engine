//! Where input comes from: devices, gamepads, seats, the collector that reads them, and the sink that receives events.

pub mod device;
// Gamepads are read through the window system, which only headed builds have.
pub(super) mod collector;
#[cfg(feature = "headed")]
pub(crate) mod gamepad;
pub(super) mod seat;
pub(super) mod sink;
// Only the headed application sends outputs to devices.
#[cfg(feature = "headed")]
pub(crate) mod outputs;
