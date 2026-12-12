//! Driven entities: entities whose transform an outside driver publishes, which the systems that would move them
//! leave alone. See [driven entities](/docs/reference/world#driven-entities).

use crate::core::handle::Handle;

/// The `Driven` struct marks an entity another entity drives, such as a character a cutscene moves, so physics and
/// navigation don't fight the driver.
///
/// Publish it on the entity's handle with `world.factory::<Driven>().derive(entity, Driven::by(driver))` when
/// driving starts, and [`Driven::released`] when it ends. [Sequence players](crate::sequence::SequencePlayer) publish
/// it on the entities they bind. Read it like any other component to keep gameplay from moving a driven entity.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Driven {
	driver: Option<Handle>,
}

impl Driven {
	/// Marks an entity `driver` drives.
	pub fn by(driver: Handle) -> Self {
		Self { driver: Some(driver) }
	}

	/// Marks an entity nothing drives anymore.
	pub fn released() -> Self {
		Self { driver: None }
	}

	/// Returns the entity driving it, or `None` when it's released.
	pub fn driver(&self) -> Option<Handle> {
		self.driver
	}
}
