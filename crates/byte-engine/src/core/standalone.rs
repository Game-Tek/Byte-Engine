//! Channels and factories on a private bus, for a test, a tool, or a benchmark that has no application scope.
//!
//! Applications take theirs from a world scope with [`MessageScope::channel`] and [`MessageScope::factory`], so their
//! messages appear in unified diagnostics.
//!
//! [`MessageScope::channel`]: crate::core::messaging::message_bus::MessageScope::channel
//! [`MessageScope::factory`]: crate::core::messaging::message_bus::MessageScope::factory

use crate::core::factory::{CreateMessage, Factory};
use crate::core::messaging::channel::DefaultChannel;
use crate::core::messaging::message_bus::{MessageBus, MessageBusConfig};

/// Pool size of a channel that owns its own bus instead of sharing an application bus.
const STANDALONE_CAPACITY: usize = 4 * 1024 * 1024;

/// Creates an independent channel on a private bus with its own 4 MiB message pool.
///
/// The private bus has no ticks, so its listeners are future-only. Next, create each consumer with
/// [`DefaultChannel::listener`] before producers start calling
/// [`Channel::send`](crate::core::messaging::channel::Channel::send).
pub fn channel<M>() -> DefaultChannel<M>
where
	M: Clone + Send + Sync + 'static,
{
	let bus = MessageBus::new(MessageBusConfig {
		capacity: STANDALONE_CAPACITY,
		ticks: false,
		observed: false,
	})
	.unwrap_or_else(|error| panic!("{error}"));
	bus.root_scope("standalone").channel()
}

/// Creates an empty creation stream on a private bus.
///
/// Next, call [`Factory::listener`] for each system that mirrors created values, then publish values through
/// [`Factory::create`].
pub fn factory<T>() -> Factory<T>
where
	T: Clone + Send + Sync + 'static,
{
	Factory::from_channel(channel::<CreateMessage<T>>())
}
