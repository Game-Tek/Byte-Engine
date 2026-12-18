//! Asking the renderer when entities can draw.
//!
//! The rules a query and its answer follow are specified under
//! [Draw ready queries](/docs/reference/rendering/visibility#draw-ready-queries).

use crate::core::handle::Handle;

/// The `DrawReadyQuery` struct asks when a run of entities can draw, so an application can keep something else on screen
/// until then, such as a loading screen or a distant stand-in.
///
/// Create it after the entities, through [`crate::core::messaging::message_bus::MessageScope::factory`] on the world
/// scope, and keep the handle the creation returns. Next, listen to the world's [`DrawReady`] factory and match
/// [`DrawReady::query`] to it: the visibility pipeline answers every query exactly once.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DrawReadyQuery {
	first: Handle,
	count: u32,
}

impl DrawReadyQuery {
	/// Asks when the `count` entities whose handles run from `first` can draw.
	///
	/// For a spawned level, pass its root and [`Loaded::handle_count`](crate::gameplay::Loaded::handle_count). For one
	/// entity, pass its handle and 1.
	pub fn new(first: Handle, count: u32) -> Self {
		Self { first, count }
	}

	/// The handle of the first entity of the run.
	pub fn first(&self) -> Handle {
		self.first
	}

	/// How many consecutive handles the run holds.
	pub fn count(&self) -> u32 {
		self.count
	}
}

/// The `DrawReady` struct answers one [`DrawReadyQuery`], so the application learns that its entities draw now.
///
/// The visibility pipeline creates it on the world scope in the first frame that draws them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DrawReady {
	query: Handle,
}

impl DrawReady {
	/// Answers `query`.
	pub fn new(query: Handle) -> Self {
		Self { query }
	}

	/// The handle the answered query was created with.
	pub fn query(&self) -> Handle {
		self.query
	}
}
