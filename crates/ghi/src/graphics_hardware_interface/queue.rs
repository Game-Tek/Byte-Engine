//! Backend-independent GHI queue types.

use crate::WorkloadTypes;

/// The `QueueSelection` struct asks device creation for a queue that runs one kind of work, so each workload, such as
/// rendering or uploads, submits on a queue the GPU runs it well on.
///
/// Pass one for each queue you need, next to the handle it fills, to the platform instance's `create_device`. Next,
/// submit on the filled handle with [`crate::context::Context::queue`] or [`crate::context::Context::record`].
pub struct QueueSelection {
	pub(crate) r#type: WorkloadTypes,
}

impl QueueSelection {
	pub fn new(r#type: WorkloadTypes) -> Self {
		Self { r#type }
	}
}
