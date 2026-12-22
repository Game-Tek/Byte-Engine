//! Anchors attach an entity to something it must follow, such as another entity or a bone of an animated one.
//!
//! Create an [`Anchor`] on the world scope with the source to follow and the target that follows. The system that
//! understands the source adopts it: [`AnchorSystem`] for entity sources, and the
//! [animation system](crate::animation::system::AnimationSystem) for [bones](crate::animation::system::Bone). The
//! rules are specified under [anchors](/docs/reference/world#anchors).

use utils::hash::HashMap;

use crate::{
	core::{
		factory::CreateMessage,
		handle::Handle,
		messaging::{
			channel::{Channel as _, DefaultChannel},
			listener::{DefaultListener, Listener as _},
			message::DeleteMessage,
			message_bus::MessageScope,
		},
	},
	simulation::space::{ParentedTransformationUpdate, Transform, UnparentTransformation},
};

/// The `Anchor` struct is the one way gameplay attaches something to something else, like a lamp to a cart or a
/// weapon to a hand, without moving it by hand every frame.
///
/// `Source` is what the target follows and picks the system that keeps it there: a [`Handle`] for another entity,
/// served by [`AnchorSystem`], or a [`Bone`](crate::animation::system::Bone), served by the animation system.
/// `Target` is what follows, usually an entity's [`Handle`]. A [`Bone`](crate::animation::system::Bone) target follows
/// an entity instead, as a ragdoll's limbs follow physics bodies. Create it on the world scope with
/// `world.create(Anchor::new(source, target))`; delete its handle to detach the target.
#[derive(Clone, Debug, PartialEq)]
pub struct Anchor<Source, Target> {
	source: Source,
	target: Target,
	offset: Transform,
}

impl<Source, Target> Anchor<Source, Target> {
	/// Attaches `target` to `source` with no offset.
	pub fn new(source: Source, target: Target) -> Self {
		Self {
			source,
			target,
			offset: Transform::identity(),
		}
	}

	/// Places the target at `offset` in the source's space.
	pub fn with_offset(mut self, offset: Transform) -> Self {
		self.offset = offset;
		self
	}

	/// Returns what the target follows.
	pub fn source(&self) -> &Source {
		&self.source
	}

	/// Returns what follows the source.
	pub fn target(&self) -> &Target {
		&self.target
	}

	/// Returns the target's transform in the source's space.
	pub fn offset(&self) -> &Transform {
		&self.offset
	}
}

/// Drops the anchors of `anchors` that the deletion of `deleted` ends, for every system that serves anchors.
/// `sides` returns an anchor's source entity and its target.
///
/// Returns the target to send an [`UnparentTransformation`] for when `deleted` was an anchor. A deleted source or
/// target ends its anchors without one: shown transforms already rest the target, or forget it.
pub(crate) fn retire_anchors<Slot>(
	anchors: &mut HashMap<Handle, Slot>,
	deleted: Handle,
	sides: impl Fn(&Slot) -> (Handle, Handle),
) -> Option<Handle> {
	let unparent = anchors.remove(&deleted).map(|slot| sides(&slot).1);
	anchors.retain(|_, slot| {
		let (source, target) = sides(slot);
		source != deleted && target != deleted
	});
	unparent
}

/// The `AnchorSystem` struct keeps entities anchored to other entities, so gameplay attaches one entity to another
/// with an [`Anchor`] instead of copying transforms every frame.
///
/// Create it with [`Self::new`] on the world scope before the anchors it serves, then call [`Self::step`] once per
/// tick. It posts each anchor's offset as a [`ParentedTransformationUpdate`] once, and frames keep the target on its
/// source from then on.
pub struct AnchorSystem {
	created: DefaultListener<CreateMessage<Anchor<Handle, Handle>>>,
	deletions: DefaultListener<DeleteMessage>,
	parented: DefaultChannel<ParentedTransformationUpdate>,
	unparented: DefaultChannel<UnparentTransformation>,
	/// Each live anchor's source and target, by the anchor's handle, to unparent the target when the anchor is
	/// deleted.
	anchors: HashMap<Handle, (Handle, Handle)>,
}

impl AnchorSystem {
	/// Creates the system for the entity anchors created in `scope` from now on.
	pub fn new(scope: &MessageScope) -> Self {
		Self {
			created: scope.factory().listener(),
			deletions: scope.channel::<DeleteMessage>().listener(),
			parented: scope.channel::<ParentedTransformationUpdate>(),
			unparented: scope.channel::<UnparentTransformation>(),
			anchors: HashMap::default(),
		}
	}

	/// Adopts the anchors created since the last step and releases the deleted ones.
	///
	/// Deletions apply first, so an anchor created and deleted in one tick never posts.
	pub fn step(&mut self) {
		while let Some(deletion) = self.deletions.read() {
			if let Some(target) = retire_anchors(&mut self.anchors, deletion.into_handle(), |sides| *sides) {
				self.unparented.send(UnparentTransformation::new(target));
			}
		}
		while let Some(created) = self.created.read() {
			let handle = created.handle();
			let anchor = created.into_data();
			// Created again under its handle, an anchor replaces itself.
			self.anchors.insert(handle, (anchor.source, anchor.target));
			self.parented
				.send(ParentedTransformationUpdate::new(anchor.target, anchor.source, anchor.offset));
		}
	}
}

#[cfg(test)]
mod tests {
	use super::*;
	use crate::core::Creator as _;

	fn at(x: f32) -> Transform {
		Transform::from_position(math::Point::new(x, 0.0, 0.0))
	}

	struct Rig {
		world: MessageScope,
		system: AnchorSystem,
		parented: DefaultListener<ParentedTransformationUpdate>,
		unparented: DefaultListener<UnparentTransformation>,
	}

	impl Rig {
		fn new() -> Self {
			let world = MessageScope::standalone("anchors");
			Self {
				system: AnchorSystem::new(&world),
				parented: world.channel::<ParentedTransformationUpdate>().listener(),
				unparented: world.channel::<UnparentTransformation>().listener(),
				world,
			}
		}
	}

	#[test]
	fn an_anchor_parents_its_target_once_and_again_when_replaced() {
		let mut rig = Rig::new();
		let (cart, lamp) = (Handle::new(), Handle::new());
		let anchor = rig.world.create(Anchor::new(cart, lamp).with_offset(at(2.0))).handle();
		rig.system.step();
		assert_eq!(
			rig.parented.to_vec(),
			[ParentedTransformationUpdate::new(lamp, cart, at(2.0))]
		);
		rig.system.step();
		assert!(rig.parented.to_vec().is_empty());

		rig.world
			.factory::<Anchor<Handle, Handle>>()
			.derive(anchor, Anchor::new(cart, lamp).with_offset(at(3.0)));
		rig.system.step();
		assert_eq!(
			rig.parented.to_vec(),
			[ParentedTransformationUpdate::new(lamp, cart, at(3.0))]
		);
	}

	#[test]
	fn deleting_an_anchor_unparents_its_target_but_deleting_a_side_does_not() {
		let mut rig = Rig::new();
		let (cart, lamp, flag) = (Handle::new(), Handle::new(), Handle::new());
		let lamp_anchor = rig.world.create(Anchor::new(cart, lamp)).handle();
		let flag_anchor = rig.world.create(Anchor::new(cart, flag)).handle();
		rig.system.step();

		rig.world.channel::<DeleteMessage>().send(DeleteMessage::new(lamp_anchor));
		rig.system.step();
		assert_eq!(rig.unparented.to_vec(), [UnparentTransformation::new(lamp)]);

		rig.world.channel::<DeleteMessage>().send(DeleteMessage::new(cart));
		rig.world.channel::<DeleteMessage>().send(DeleteMessage::new(flag_anchor));
		rig.system.step();
		assert!(rig.unparented.to_vec().is_empty());
	}
}
