//! Broadcast channels used to connect engine systems without direct ownership.
//!
//! Create a [`DefaultChannel`], clone it for producers, and create one
//! [`crate::core::messaging::listener::DefaultListener`] per consumer. Use
//! `crate::core::factory::Factory` instead when messages represent entity
//! creation and require stable handles. Application-owned channels should come
//! from a shared [`crate::core::messaging::message_bus::MessageScope`].

#![expect(
	clippy::disallowed_types,
	reason = "Not given one owner yet; see \"Give the remaining shared state one owner\" in todo.md"
)]

use std::{panic::Location, sync::Arc};

use crate::core::{
	handle::Handle,
	messaging::listener::DefaultListener,
	messaging::message_bus::{MessageBus, MessageBusConfig, MessageRouteError, MessageScope, Topic},
};

/// Pool size of a channel that owns its own bus instead of sharing an application bus.
const STANDALONE_CAPACITY: usize = 4 * 1024 * 1024;

/// The `Channel` trait defines message publication independently of the underlying transport.
pub trait Channel<M> {
	fn send(&self, message: M);

	/// Publishes every one of `messages`, in order.
	///
	/// Use it when one publisher has many messages at once, as a system that publishes one for each entity does: a
	/// transport can make room for all of them at once.
	fn send_many(&self, messages: impl ExactSizeIterator<Item = M>)
	where
		Self: Sized,
	{
		messages.for_each(|message| self.send(message));
	}
}

/// The `DefaultChannel` struct provides a cached typed route into shared message-bus storage.
///
/// Create a [`Self::listener`] for each consumer before calling
/// [`Channel::send`]. Use `crate::core::factory::Factory` instead when the
/// message must include a stable creation handle.
pub struct DefaultChannel<M>
where
	M: Clone + Send + Sync + 'static,
{
	pub(crate) topic: Arc<Topic<M>>,
}

impl<M> Clone for DefaultChannel<M>
where
	M: Clone + Send + Sync + 'static,
{
	fn clone(&self) -> Self {
		Self {
			topic: Arc::clone(&self.topic),
		}
	}
}

impl<M> Default for DefaultChannel<M>
where
	M: Clone + Send + Sync + 'static,
{
	fn default() -> Self {
		Self::new()
	}
}

impl<M> DefaultChannel<M>
where
	M: Clone + Send + Sync + 'static,
{
	/// Creates an independent channel with its own 4 MiB message pool.
	///
	/// The private bus has no ticks, so its listeners are future-only.
	/// Next, create each consumer with [`Self::listener`] before producers start
	/// calling [`Channel::send`]. Use a shared message scope for application-owned
	/// channels that should appear in unified diagnostics.
	pub fn new() -> Self {
		let bus = MessageBus::new(MessageBusConfig {
			capacity: STANDALONE_CAPACITY,
			ticks: false,
			observed: false,
		})
		.unwrap_or_else(|error| panic!("{error}"));
		bus.root_scope("standalone").channel()
	}

	/// Creates a listener that starts at the current tick's first message.
	///
	/// On an application bus this includes messages sent earlier in the same
	/// tick. Next, keep the listener with the consuming system and call
	/// [`crate::core::messaging::listener::Listener::read`] during that system's update.
	/// Drop the listener when the system stops reading, so the storage behind
	/// it returns to the pool.
	#[track_caller]
	pub fn listener(&self) -> DefaultListener<M> {
		DefaultListener::from_token(self.topic.subscribe(Location::caller()))
	}

	pub(crate) fn from_topic(topic: Arc<Topic<M>>) -> Self {
		Self { topic }
	}

	/// Installs the route's one diagnostics watcher, which sees every later publication on this route.
	///
	/// Every channel and factory of the same scope and message type shares the route,
	/// so the watcher sees their sends too. Keep it short: it runs on the sender's thread.
	pub(crate) fn watch(&self, watcher: impl Fn(&M) + Send + Sync + 'static) {
		self.topic.watch(watcher);
	}

	/// Removes one terminally deleted handle from this bus's optional diagnostics catalog.
	#[inline(always)]
	pub(crate) fn forget_entity(&self, handle: Handle) {
		self.topic.forget_entity(handle);
	}
}

impl<M> Channel<M> for DefaultChannel<M>
where
	M: Clone + Send + Sync + 'static,
{
	/// Publishes one message. Waits only when the bus's pool has no free chunk.
	fn send(&self, message: M) {
		self.topic.send(message);
	}

	/// Publishes every message, reserving room for a run of them at once. Messages of other publishers can come
	/// between two runs.
	fn send_many(&self, messages: impl ExactSizeIterator<Item = M>) {
		self.topic.send_many(messages);
	}
}

// A scope hands out channels over its routes. The accessors live with the channel so the bus stays below it.
impl MessageScope {
	/// Acquires the canonical typed channel in this scope, registering it on first use.
	///
	/// Next, create listeners before publishing messages that they must observe.
	pub fn channel<M>(&self) -> DefaultChannel<M>
	where
		M: Clone + Send + Sync + 'static,
	{
		self.try_channel().unwrap_or_else(|error| panic!("{error}"))
	}

	/// Tries to acquire the canonical typed channel in this scope.
	pub fn try_channel<M>(&self) -> Result<DefaultChannel<M>, MessageRouteError>
	where
		M: Clone + Send + Sync + 'static,
	{
		self.topic().map(DefaultChannel::from_topic)
	}
}
