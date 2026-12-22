//! Sequences: authored cutscenes and scripted moments that drive entities of the world together on one clock.
//!
//! Load a `.sequence` with [`LoadedSequence::load`] (or build one with [`SequenceBuilder`]), register it with a
//! [`SequenceSystem`], and create a [`SequencePlayer`] that binds the sequence's slots to entities. The system cuts the
//! window between the shots' cameras, brings setups into the world while shots use them, drives the bound entities
//! through the sequence's tracks, and posts [`SequenceStarted`], [`SequenceShot`], [`SequenceMarker`],
//! [`SequenceHeld`], and [`SequenceStopped`] for gameplay tasks to await. The rules are in the
//! [sequences reference](/docs/reference/sequences); to play one, see
//! [Play a cutscene with a sequence](/docs/use/sequences).

mod animation;
mod clock;
pub mod curve;
mod kinds;
mod system;
mod tracks;

#[cfg(test)]
mod tests;

use std::borrow::Cow;

pub use kinds::{Decode, Decoding, Evaluation, Form, Mirrored, Motion, Track, TrackKinds};
use resource_management::{
	ResourceManager,
	resources::{
		geometry::animation::Animation,
		geometry::skeleton::Skeleton,
		sequence::{Sequence, Setup, SetupSource},
	},
};
use serde::Deserialize as _;
pub use system::{SequenceLoadWorker, SequenceSystem};
use utils::hash::HashMap;

use crate::{
	core::{handle::Handle, messaging::message::Message, messaging::message_bus::MessageScope},
	gameplay::{Loaded, level::ResourceRef},
};

/// The clips a sequence's `transform` and `animation` tracks name, by resource ID.
pub type Animations = HashMap<String, Animation>;

/// The skeletons those clips name, by resource ID. Clips that share a skeleton share its entry.
pub type Skeletons = HashMap<String, Skeleton>;

/// The `SequenceId` struct names a sequence a [`SequenceSystem`] holds, so players refer to it without holding it.
///
/// Get one from [`SequenceSystem::register`], then pass it to [`SequencePlayer::new`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SequenceId(pub(crate) u32);

/// The `LoadedSequence` struct holds a sequence and everything its players need ready: its setups, their prefabs, and
/// the clips its tracks sample, so a player starts without loading anything.
///
/// Load it with [`Self::load`] at startup or before a level that plays it spawns, then hand it to
/// [`SequenceSystem::register`]. Tests and code-built sequences use [`Self::new`] and add what they place with
/// [`Self::with_prefab`] and [`Self::with_animation`].
pub struct LoadedSequence {
	/// The resource ID the sequence was loaded by, which level kinds name it with.
	pub(crate) id: Option<String>,
	pub(crate) sequence: Sequence,
	/// Each of the sequence's setups, in its order.
	pub(crate) setups: Vec<Setup>,
	/// The prefabs the setups spawn, by resource ID.
	pub(crate) prefabs: HashMap<String, Loaded>,
	pub(crate) animations: Animations,
	pub(crate) skeletons: Skeletons,
}

impl LoadedSequence {
	/// Holds `sequence`, built in code, whose setups are all written in place. Add the prefabs and clips it names with
	/// [`Self::with_prefab`] and [`Self::with_animation`].
	///
	/// Returns the cause and fix when a setup is a `.setup` resource, which only [`Self::load`] reads.
	pub fn new(sequence: Sequence) -> Result<Self, String> {
		let setups = sequence
			.setups
			.iter()
			.map(|named| match &named.source {
				SetupSource::Inline(setup) => Ok(setup.clone()),
				SetupSource::Resource(id) => Err(format!(
					"The sequence could not be held. The most likely cause is that setup '{}' is the resource '{id}', which only `LoadedSequence::load` reads. Load the sequence, or write the setup in place.",
					named.name
				)),
			})
			.collect::<Result<_, _>>()?;
		Ok(Self {
			id: None,
			sequence,
			setups,
			prefabs: HashMap::default(),
			animations: HashMap::default(),
			skeletons: HashMap::default(),
		})
	}

	/// Adds the prefab `id` a setup spawns, loaded or baked in memory.
	pub fn with_prefab(mut self, id: impl Into<String>, prefab: Loaded) -> Self {
		self.prefabs.insert(id.into(), prefab);
		self
	}

	/// Adds the clip `id` a `transform` or `animation` track samples, and `skeleton`, the skeleton it names.
	pub fn with_animation(mut self, id: impl Into<String>, animation: Animation, skeleton: Skeleton) -> Self {
		self.skeletons.insert(animation.skeleton.to_string(), skeleton);
		self.animations.insert(id.into(), animation);
		self
	}

	/// Requests the sequence `id` from `resources`, then its `.setup` resources, their prefabs, and the clips its
	/// `transform` and `animation` tracks name.
	///
	/// Await it on the thread that owns the world, as for [`Loaded::load`], then register the result.
	pub async fn load(resources: &ResourceManager, id: &str) -> Result<Self, String> {
		let unavailable = |what: &str, which: &str, error: String| {
			format!(
				"Sequence '{id}' could not be loaded. The most likely cause is that {what} '{which}' isn't baked or its ID is wrong ({error}). Bake it, or fix the ID."
			)
		};
		let sequence = resources
			.request::<Sequence>(id)
			.await
			.map_err(|error| unavailable("the sequence", id, format!("{error:?}")))?
			.into_resource();
		let mut loaded = Self {
			id: Some(id.to_string()),
			setups: Vec::with_capacity(sequence.setups.len()),
			prefabs: HashMap::default(),
			animations: HashMap::default(),
			skeletons: HashMap::default(),
			sequence,
		};
		for named in &loaded.sequence.setups {
			let setup = match &named.source {
				SetupSource::Inline(setup) => setup.clone(),
				SetupSource::Resource(setup_id) => resources
					.request::<Setup>(setup_id.as_str())
					.await
					.map_err(|error| unavailable("the setup", setup_id.as_str(), format!("{error:?}")))?
					.into_resource(),
			};
			loaded.setups.push(setup);
		}
		for prefab in loaded.setups.iter().filter_map(|setup| Some(setup.prefab.as_ref()?.to_string())) {
			if let std::collections::hash_map::Entry::Vacant(slot) = loaded.prefabs.entry(prefab) {
				let template = Loaded::load(resources, slot.key()).await?;
				slot.insert(template);
			}
		}
		for clip in loaded.clips() {
			let animation = resources
				.request::<Animation>(&clip)
				.await
				.map_err(|error| unavailable("the clip", &clip, format!("{error:?}")))?
				.into_resource();
			// A clip names its skeleton by ID, so clips that share one read it once.
			if !loaded.skeletons.contains_key(animation.skeleton.as_str()) {
				let skeleton = resources
					.request::<Skeleton>(animation.skeleton.as_str())
					.await
					.map_err(|error| unavailable("the skeleton", animation.skeleton.as_str(), format!("{error:?}")))?
					.into_resource();
				loaded.skeletons.insert(animation.skeleton.to_string(), skeleton);
			}
			loaded.animations.insert(clip, animation);
		}
		Ok(loaded)
	}

	/// Lists the clips the sequence's `transform` and `animation` tracks name, once each.
	fn clips(&self) -> Vec<String> {
		let mut clips = Vec::new();
		for track in &self.sequence.tracks {
			let Ok(payload) = serde_json::from_str::<serde_json::Value>(&track.payload) else {
				continue;
			};
			let mut push = |clip: Option<&serde_json::Value>| {
				// A clip that isn't a resource reference fails its track's decode, which reports it.
				if let Some(clip) = clip.and_then(|clip| ResourceRef::deserialize(clip).ok())
					&& !clips.iter().any(|known| known == clip.id())
				{
					clips.push(clip.into_id());
				}
			};
			match track.kind.as_str() {
				"transform" => push(payload.get("clip")),
				"animation" => {
					for section in payload
						.get("sections")
						.and_then(|sections| sections.as_array())
						.into_iter()
						.flatten()
					{
						push(section.get("clip"));
					}
				}
				_ => {}
			}
		}
		clips
	}
}

/// The `SequenceBuilder` struct lets code build a sequence with the same rules a `.sequence` file is baked with, for
/// tests and sequences assembled at runtime.
///
/// Start with [`Self::new`], add what the sequence holds, then [`Self::build`] it and hold it with
/// [`LoadedSequence::new`]. Each method takes the value a file would write, so the
/// [reference](/docs/reference/sequences#files) describes every argument.
pub struct SequenceBuilder {
	source: serde_json::Map<String, serde_json::Value>,
}

impl SequenceBuilder {
	/// Starts a sequence `duration` seconds long.
	pub fn new(duration: f64) -> Self {
		let mut source = serde_json::Map::new();
		source.insert("duration".into(), duration.into());
		Self { source }
	}

	/// Appends `value` to the list field `field`.
	fn push(mut self, field: &str, value: serde_json::Value) -> Self {
		let list = self
			.source
			.entry(field)
			.or_insert_with(|| serde_json::Value::Array(Vec::new()));
		list.as_array_mut().expect("list fields hold arrays").push(value);
		self
	}

	/// Sets `name` in the object field `field` to `value`.
	fn insert(mut self, field: &str, name: &str, value: serde_json::Value) -> Self {
		let object = self
			.source
			.entry(field)
			.or_insert_with(|| serde_json::Value::Object(Default::default()));
		object
			.as_object_mut()
			.expect("named fields hold objects")
			.insert(name.into(), value);
		self
	}

	/// Declares the slot `name`, which a player binds to an entity.
	pub fn slot(self, name: &str) -> Self {
		self.push("slots", name.into())
	}

	/// Adds the setup `name`, written as a `.setup` file's object would be.
	pub fn setup(self, name: &str, setup: serde_json::Value) -> Self {
		self.insert("setups", name, setup)
	}

	/// Adds the sequence camera `name`, written as the file's camera object would be.
	pub fn camera(self, name: &str, camera: serde_json::Value) -> Self {
		self.insert("cameras", name, camera)
	}

	/// Adds a shot starting at `start` seconds, looking through `camera`, with `setups` active.
	pub fn shot(self, name: &str, start: f64, camera: &str, setups: &[&str]) -> Self {
		self.push(
			"shots",
			serde_json::json!({ "name": name, "start": start, "camera": camera, "setups": setups }),
		)
	}

	/// Adds a marker at `time` seconds; a `required` one also fires when the player is skipped past it.
	pub fn marker(self, name: &str, time: f64, required: bool) -> Self {
		self.push(
			"markers",
			serde_json::json!({ "name": name, "time": time, "required": required }),
		)
	}

	/// Adds a hold at `time` seconds.
	pub fn hold(self, name: &str, time: f64) -> Self {
		self.push("holds", serde_json::json!({ "name": name, "time": time }))
	}

	/// Adds a track of `kind` targeting `slot`, with the kind's `payload` fields.
	pub fn track(self, kind: &str, slot: Option<&str>, payload: serde_json::Value) -> Self {
		let mut track = match payload {
			serde_json::Value::Object(fields) => fields,
			_ => serde_json::Map::new(),
		};
		track.insert("kind".into(), kind.into());
		if let Some(slot) = slot {
			track.insert("slot".into(), slot.into());
		}
		self.push("tracks", serde_json::Value::Object(track))
	}

	/// Checks the sequence as baking checks a file and returns it.
	pub fn build(self) -> Result<Sequence, String> {
		let source = serde_json::Value::Object(self.source).to_string();
		resource_management::asset::handler::implementations::sequence::bake_sequence(source.as_bytes())
			.map_err(|cause| format!("The sequence could not be built. {cause}"))
	}
}

/// The `SequenceRef` enum names the sequence a player plays: one registered in code, or one loaded by resource ID,
/// as a level's `sequence` kind names it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SequenceRef {
	Id(SequenceId),
	Resource(Cow<'static, str>),
}

/// The `SequencePlayer` struct plays one sequence against entities of the world, created as an entity of its own.
///
/// Build it with [`Self::new`], bind every slot of the sequence with [`Self::bind`], and create it on the world
/// scope: `world.create(SequencePlayer::new(id).bind("hero", hero))`. Control it with [`SequenceControl`]s sent with
/// `world.set(control).on(player)`, and stop it by deleting it. Everything the sequence spawns belongs to it.
#[derive(Clone, Debug, PartialEq)]
pub struct SequencePlayer {
	pub(crate) sequence: SequenceRef,
	pub(crate) bindings: smallvec::SmallVec<[(Cow<'static, str>, Handle); 4]>,
	/// Whether the player waits for [`SequenceControl::Resume`] before it advances.
	pub(crate) paused: bool,
}

impl SequencePlayer {
	/// Plays the sequence `sequence`, which [`SequenceSystem::register`] returned.
	pub fn new(sequence: SequenceId) -> Self {
		Self {
			sequence: SequenceRef::Id(sequence),
			bindings: Default::default(),
			paused: false,
		}
	}

	/// Plays the sequence loaded by the resource ID `id`, once a [`LoadedSequence`] of it is registered.
	pub fn named(id: impl Into<Cow<'static, str>>) -> Self {
		Self {
			sequence: SequenceRef::Resource(id.into()),
			bindings: Default::default(),
			paused: false,
		}
	}

	/// Binds the slot `slot` to `entity`. Bind the `window` slot to the handle a window was created with.
	pub fn bind(mut self, slot: impl Into<Cow<'static, str>>, entity: Handle) -> Self {
		self.bindings.push((slot.into(), entity));
		self
	}

	/// Starts the player paused at time 0, waiting for [`SequenceControl::Resume`].
	pub fn paused(mut self) -> Self {
		self.paused = true;
		self
	}
}

/// Creates `player` on `world` and resolves once it stops, with the player's handle and why it stopped, so a gameplay
/// task can play a cutscene and then carry on.
///
/// A finished or skipped player still shows its last shot: set the window's camera, then delete the handle. To react
/// to markers or holds while it plays, read [`SequenceMarker`] and [`SequenceHeld`] from listeners of your own.
pub async fn play(world: &MessageScope, player: SequencePlayer) -> (Handle, StopReason) {
	use crate::core::factory::Creator as _;

	// Listen before creating, so a player that fails at its first step is still heard.
	let mut stopped = world.channel::<SequenceStopped>().listener();
	let handle = world.create(player).handle();
	let stop = stopped.recv_where(|stop| stop.player == handle).await;
	(handle, stop.reason)
}

/// The `SequenceControl` enum is what gameplay tells a playing [`SequencePlayer`], such as releasing a hold once the
/// player made a choice.
///
/// Send it with `world.set(control).on(player)`; controls apply at the player's next step, in the order sent. See
/// [controls](/docs/reference/sequences#controls).
#[derive(Clone, Debug, PartialEq)]
pub enum SequenceControl {
	/// Sets the rate to 0, remembering the rate it had.
	Pause,
	/// Sets the rate back to the one the last pause remembered.
	Resume,
	/// Sets the rate: 1 plays forward, 0 pauses, a negative rate plays backward.
	Rate(f32),
	/// Sets the time, clamped to the sequence, without firing the markers it jumps over.
	Seek(crate::MediaTime),
	/// Releases the named hold.
	Release(Cow<'static, str>),
	/// Fires the required markers ahead, jumps to the end, and stops.
	Skip,
}

/// The `SequenceMarkerId` struct identifies a marker by the FNV-1a hash of its name, so code compares markers without
/// comparing strings.
///
/// Build one with [`Self::named`], usually in a `const`, and compare it with [`SequenceMarker::marker`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SequenceMarkerId(pub u64);

impl SequenceMarkerId {
	/// Hashes `name` as the sequence system does.
	pub const fn named(name: &str) -> Self {
		Self(crate::animation::event::fnv1a(name))
	}
}

/// The `SequenceStarted` struct tells gameplay a player started, after its sequence and setups were ready.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SequenceStarted {
	pub player: Handle,
	pub sequence: SequenceId,
}

/// The `SequenceShot` struct tells gameplay a player cut to another shot, such as to show subtitles per shot.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SequenceShot {
	pub player: Handle,
	/// The shot's index in the sequence's shots.
	pub index: u32,
	pub name: String,
}

/// The `SequenceMarker` struct tells gameplay a player passed a named moment, such as a door opening.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SequenceMarker {
	pub player: Handle,
	pub marker: SequenceMarkerId,
}

/// The `SequenceHeld` struct tells gameplay a player reached a hold and waits for [`SequenceControl::Release`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SequenceHeld {
	pub player: Handle,
	pub hold: String,
}

/// The `StopReason` enum says why a player stopped.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StopReason {
	/// Its time reached the sequence's duration.
	Finished,
	/// It was sent [`SequenceControl::Skip`].
	Skipped,
	/// The world deleted it.
	Stopped,
	/// Its sequence, a binding, or a track couldn't play; the log says why.
	Failed,
}

/// The `SequenceStopped` struct tells gameplay a player stopped, so it can take its actors and camera back.
///
/// A finished or skipped player holds its last values, its cameras, and its active setups until the world deletes
/// it: set the window's camera, then delete the player.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SequenceStopped {
	pub player: Handle,
	pub reason: StopReason,
}

impl Message for SequenceStarted {}
impl Message for SequenceShot {}
impl Message for SequenceMarker {}
impl Message for SequenceHeld {}
impl Message for SequenceStopped {}
