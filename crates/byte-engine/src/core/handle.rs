//! Entity identities shared by every creation stream and message that names an entity.

use std::sync::atomic::{AtomicU32, Ordering};

// ALLOW: The counter stays process-wide for now: entity handles from every world share one identity space, and no single
// owner creates every factory and message-backed component yet. Moving it into that owner is listed in todo.md.
static COUNTER: AtomicU32 = AtomicU32::new(0);

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
/// The `Handle` struct identifies one creation stream entry across consuming
/// systems.
///
/// Get one from `Factory::create`, then use `Factory::derive` to share its identity across representations.
/// Allocation terminates the process if the nonzero 32-bit identity space is exhausted.
#[repr(transparent)]
pub struct Handle(std::num::NonZeroU32);

const _: () = assert!(size_of::<Option<Handle>>() == size_of::<u32>());

impl Handle {
	/// Allocates an identity shared by factory creations and message-backed components.
	pub(crate) fn new() -> Self {
		// Identity exhaustion is terminal: issuing another identity could reuse a live entity's ID.
		let id = std::num::NonZeroU32::new(COUNTER.fetch_add(1, Ordering::Relaxed).wrapping_add(1))
			.unwrap_or_else(|| Self::exhausted());
		Self(id)
	}

	/// Allocates `count` consecutive identities and returns the first, so each of the others is the first plus its
	/// offset. `count` must be at least one.
	pub(crate) fn run(count: u32) -> Self {
		debug_assert!(count > 0, "A handle run must hold at least one handle.");
		let previous = COUNTER.fetch_add(count, Ordering::Relaxed);
		// The run's last identity, `previous + count`, must fit, or it would wrap onto identities already handed out.
		if previous.checked_add(count).is_none() {
			Self::exhausted();
		}
		Self::from_id(previous + 1)
	}

	/// Stops the process when no unique identity remains.
	#[cold]
	fn exhausted() -> ! {
		eprintln!("Factory identity allocation failed. The process exhausted its 32-bit identities. Restart the application.");
		std::process::abort();
	}

	/// Returns the process-local numeric identity used by inspection and diagnostics.
	pub fn id(self) -> u32 {
		self.0.get()
	}

	/// Restores an identity supplied by a trusted engine protocol adapter.
	pub(crate) fn from_id(id: u32) -> Self {
		Self(
			std::num::NonZeroU32::new(id).expect(
				"Entity identity is invalid. Zero is reserved for absent entities. Use an identity returned by a factory.",
			),
		)
	}
}
