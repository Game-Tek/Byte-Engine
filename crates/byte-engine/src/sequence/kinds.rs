//! The open set of track kinds: what a track's `kind` names, how its payload decodes, and what it publishes each step.
//!
//! The engine registers its kinds with [`TrackKinds::with_engine_kinds`]; an application adds its own with
//! [`TrackKinds::register`], the same way a level's spawner takes application component kinds.

use std::{borrow::Cow, collections::HashMap};

use crate::{
	MediaTime,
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
	simulation::space::{PlaceTransformation, Transform, TransformationUpdate},
};

/// The `Track` trait is one decoded track or override of one player, which publishes its target's value as the
/// player's time moves.
///
/// A [`TrackKinds`] decoder returns it once, when the player is created. Keep everything a step needs inside it, so
/// [`Track::evaluate`] allocates nothing.
pub trait Track: Send {
	/// Publishes the target's value at [`Evaluation::time`]. The system calls it at the player's start and at every
	/// step its time moves; an override is evaluated once, when its setup activates.
	fn evaluate(&mut self, evaluation: &Evaluation<'_>);

	/// Ends what must not outlive the player, such as a sound still playing. The system calls it when the world
	/// deletes the player. Values the track published keep their last value.
	fn release(&mut self, _evaluation: &Evaluation<'_>) {}
}

/// The `Form` enum says whether a payload is written as a track over time or as a setup's constant override.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Form {
	Track,
	Override,
}

/// The `Motion` enum says how a player's time got where it's evaluated, so a track can tell continuous playback from a
/// jump.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Motion {
	/// The player's first evaluation, or an override's activation.
	Start,
	/// An advance by a step, forward or backward.
	Advance,
	/// A seek or skip: nothing between the previous time and this one played.
	Jump,
}

/// The `Evaluation` struct is what a [`Track`] reads to publish one value: the player's time, the target, and the
/// world to publish on.
pub struct Evaluation<'a> {
	pub(crate) time: MediaTime,
	pub(crate) previous: MediaTime,
	pub(crate) motion: Motion,
	pub(crate) target: Option<Handle>,
	pub(crate) player: Handle,
	/// Whether the target's next transform must show at once instead of blending from the last one.
	pub(crate) place: bool,
	pub(crate) world: &'a MessageScope,
	/// The clips the player's sequence loaded, which tracks sample by resource ID.
	pub(crate) animations: &'a super::Animations,
	pub(crate) skeletons: &'a super::Skeletons,
	pub(crate) latest: &'a Latest,
	pub(crate) transforms: &'a DefaultChannel<TransformationUpdate>,
	pub(crate) placements: &'a DefaultChannel<PlaceTransformation>,
}

impl Evaluation<'_> {
	/// The clip `id` the sequence loaded, which [`Decoding::animation`] found when the track was decoded.
	pub fn animation(&self, id: &str) -> Option<&resource_management::resources::geometry::animation::Animation> {
		self.animations.get(id)
	}

	/// The skeleton `id` a loaded clip names, which sampling the clip needs.
	pub fn skeleton(&self, id: &str) -> Option<&resource_management::resources::geometry::skeleton::Skeleton> {
		self.skeletons.get(id)
	}

	/// The player's time.
	pub fn time(&self) -> MediaTime {
		self.time
	}

	/// The player's time in seconds, the unit curves are keyed in.
	pub fn seconds(&self) -> f64 {
		self.time.as_seconds_f64()
	}

	/// The time the player was last evaluated at; equal to [`Self::time`] at the start.
	pub fn previous(&self) -> MediaTime {
		self.previous
	}

	/// How the player's time got to [`Self::time`].
	pub fn motion(&self) -> Motion {
		self.motion
	}

	/// The entity the track's `slot` resolved to, or `None` for a track that targets nothing.
	pub fn target(&self) -> Option<Handle> {
		self.target
	}

	/// The player entity, which owns everything the sequence spawns.
	pub fn player(&self) -> Handle {
		self.player
	}

	/// The world scope the player plays on.
	pub fn world(&self) -> &MessageScope {
		self.world
	}

	/// The value of `T` the world last published for `handle`, for a track that changes only some of its fields.
	pub fn latest<T: Mirrored>(&self, handle: Handle) -> Option<&T> {
		T::latest(self.latest, handle)
	}

	/// Publishes `transform` for `handle`, shown at once when the player jumped or cut to it.
	pub fn publish_transform(&self, handle: Handle, transform: Transform) {
		if self.place {
			self.placements.send(PlaceTransformation::new(handle));
		}
		self.transforms.send(TransformationUpdate::new(handle, transform));
	}
}

/// The `Mirrored` trait names the components the sequence system keeps the latest value of, so a track can republish
/// one with only the fields it animates replaced.
pub trait Mirrored: Sized {
	#[doc(hidden)]
	fn latest(latest: &Latest, handle: Handle) -> Option<&Self>;
}

/// Declares [`Latest`] with one [`Mirror`] per listed component, and the [`Mirrored`] implementation that reads it,
/// so a mirrored component is one line here.
macro_rules! latest {
	($($(#[$cfg:meta])? $field:ident: $type:ty),* $(,)?) => {
		/// The `Latest` struct mirrors the last published value of each [`Mirrored`] component, from listeners the
		/// sequence system creates with it.
		pub struct Latest {
			$($(#[$cfg])? $field: Mirror<$type>,)*
			deletions: DefaultListener<DeleteMessage>,
		}

		impl Latest {
			pub(crate) fn new(world: &MessageScope) -> Self {
				Self {
					$($(#[$cfg])? $field: Mirror::new(world),)*
					deletions: world.channel::<DeleteMessage>().listener(),
				}
			}

			/// Reads every value published since the last update and forgets deleted entities.
			pub(crate) fn update(&mut self) {
				$($(#[$cfg])? self.$field.update();)*
				while let Some(deletion) = self.deletions.read() {
					let handle = *deletion.handle();
					$($(#[$cfg])? self.$field.forget(handle);)*
				}
			}
		}

		$(
			$(#[$cfg])?
			impl Mirrored for $type {
				fn latest(latest: &Latest, handle: Handle) -> Option<&Self> {
					latest.$field.values.get(&handle)
				}
			}
		)*
	};
}

latest! {
	transforms: Transform,
	#[cfg(feature = "headed")]
	cameras: crate::rendering::Camera,
	#[cfg(feature = "headed")]
	point_lights: crate::rendering::PointLight,
	#[cfg(feature = "headed")]
	cone_lights: crate::rendering::ConeLight,
	#[cfg(feature = "headed")]
	directional_lights: crate::rendering::DirectionalLight,
}

/// The `Mirror` struct keeps the last value of one component type for every entity that has one.
struct Mirror<T: Clone + Send + Sync + 'static> {
	listener: DefaultListener<CreateMessage<T>>,
	values: utils::hash::HashMap<Handle, T>,
}

impl<T: Clone + Send + Sync + 'static> Mirror<T> {
	fn new(world: &MessageScope) -> Self {
		Self {
			listener: world.factory::<T>().listener(),
			values: Default::default(),
		}
	}

	fn update(&mut self) {
		while let Some(message) = self.listener.read() {
			let handle = message.handle();
			self.values.insert(handle, message.into_data());
		}
	}

	/// Drops the value of `handle`, an entity the world deleted.
	fn forget(&mut self, handle: Handle) {
		self.values.remove(&handle);
	}
}

/// A kind's decoder: turns one payload, without its `kind` and `slot`, into a track. Return the cause and fix as a
/// sentence that completes "the track doesn't fit its kind:".
pub type Decode = dyn Fn(&serde_json::Value, &Decoding<'_>) -> Result<Box<dyn Track>, String> + Send + Sync;

/// The `Decoding` struct is what a [`Decode`] reads besides the payload: the form it's written in, the clips the
/// sequence loaded, and the world the player plays on.
pub struct Decoding<'a> {
	pub(crate) form: Form,
	pub(crate) animations: &'a super::Animations,
	pub(crate) skeletons: &'a super::Skeletons,
	pub(crate) world: &'a MessageScope,
}

impl Decoding<'_> {
	/// Whether the payload is a track over time or a setup's constant override.
	pub fn form(&self) -> Form {
		self.form
	}

	/// The world scope the player plays on. Acquire the channels and factories a track publishes to here, once, and
	/// keep them in the track, so [`Track::evaluate`] doesn't look them up every step.
	pub fn world(&self) -> &MessageScope {
		self.world
	}

	/// The clip `id`, when a `transform` track of the sequence names it; loading the sequence loaded it.
	pub fn animation(&self, id: &str) -> Option<&resource_management::resources::geometry::animation::Animation> {
		self.animations.get(id)
	}

	/// The skeleton `id` a loaded clip names; loading the sequence loaded it with the clip.
	pub fn skeleton(&self, id: &str) -> Option<&resource_management::resources::geometry::skeleton::Skeleton> {
		self.skeletons.get(id)
	}
}

/// The `TrackKinds` struct is the registry of everything a sequence's tracks and setups' overrides can drive.
///
/// Build it once at startup: start from [`Self::with_engine_kinds`], add your application's kinds with
/// [`Self::register`], then hand it to [`SequenceSystem::new`](super::SequenceSystem::new).
#[derive(Default)]
pub struct TrackKinds {
	kinds: HashMap<Cow<'static, str>, Box<Decode>>,
}

impl TrackKinds {
	/// Creates a registry with no kinds. Most applications start from [`Self::with_engine_kinds`] instead.
	pub fn new() -> Self {
		Self::default()
	}

	/// Creates a registry with every engine kind the [reference](/docs/reference/sequences#track-kinds) lists.
	pub fn with_engine_kinds() -> Self {
		let mut kinds = Self::new();
		super::tracks::register_engine_kinds(&mut kinds);
		kinds
	}

	/// Registers `kind`, whose payloads `decode` turns into tracks.
	///
	/// `decode` runs once per track and player, before the player starts, so an `Err` fails the player instead of
	/// one of its steps. Reject the [`Form::Override`] form when the kind only makes sense over time.
	pub fn register(
		&mut self,
		kind: impl Into<Cow<'static, str>>,
		decode: impl Fn(&serde_json::Value, &Decoding<'_>) -> Result<Box<dyn Track>, String> + Send + Sync + 'static,
	) -> Result<(), String> {
		let kind = kind.into();
		// The format's own `setup` kind bakes into setup sections, so a decoder of that name would never run.
		if kind.is_empty() || kind == resource_management::resources::sequence::SETUP_KIND {
			return Err(format!(
				"Track kind '{kind}' could not be registered. The most likely cause is that its name is empty or one the sequence format defines itself. Pick another name."
			));
		}
		if self.kinds.contains_key(&kind) {
			return Err(format!(
				"Track kind '{kind}' could not be registered. The most likely cause is that it's already registered. Register each kind once, or pick another name."
			));
		}
		self.kinds.insert(kind, Box::new(decode));
		Ok(())
	}

	/// Decodes a payload of `kind` in `form`.
	pub(crate) fn decode(
		&self,
		kind: &str,
		payload: &serde_json::Value,
		decoding: &Decoding<'_>,
	) -> Result<Box<dyn Track>, String> {
		let decode = self.kinds.get(kind).ok_or_else(|| {
			format!("The most likely cause is that kind '{kind}' isn't registered. Register it with `TrackKinds::register`.")
		})?;
		decode(payload, decoding)
	}
}
