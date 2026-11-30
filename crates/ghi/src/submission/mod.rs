//! Recording and submitting GPU work: command buffers, queues, frames, per-frame resources, and the counters that time them.

pub mod command_buffer;
pub mod queue;
pub mod frame;
pub mod frame_resources;
pub(crate) mod counters;
