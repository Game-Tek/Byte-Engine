//! Baked sequences and setups: shots, cameras, markers, holds, and tracks on one clock, ready for a sequence player.
//!
//! Author a `.sequence` file, and `.setup` files for the setups several sequences share, and bake them into a
//! [`Sequence`] and [`Setup`]s. The engine's sequence system requests the sequence, the setups it references, and the
//! prefabs and clips they name, then plays it against the entities a player binds. Track payloads stay as JSON text:
//! the kinds a player decodes them with are registered by the application, so baking can't know them.
//!
//! Every time is in seconds from the sequence's start. See [sequences](/docs/reference/sequences).

use crate::{Link, resources::geometry::prefab::Prefab};

/// The track kind the sequence format defines itself: baking turns its tracks into [`Sequence::setup_sections`], so no
/// application kind may take its name.
pub const SETUP_KIND: &str = "setup";

/// The `Sequence` struct lets the engine's sequence system play an authored cutscene without parsing text.
///
/// Request it by the `.sequence` file's ID and register it with the sequence system, or build one in code with
/// [`Sequence::builder`] for tests and procedural sequences. Names are checked by baking, so every reference a shot or
/// track makes names something the sequence defines.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
pub struct Sequence {
	/// Seconds, above zero.
	pub duration: f64,
	/// The names of the entities a player binds.
	pub slots: Vec<String>,
	/// The setups shots and setup sections activate, by name.
	pub setups: Vec<NamedSetup>,
	/// The cameras the sequence owns while it plays.
	pub cameras: Vec<SequenceCamera>,
	/// Contiguous shots in time order; the first starts at 0.
	pub shots: Vec<Shot>,
	/// Named moments gameplay hears of, in time order.
	pub markers: Vec<Marker>,
	/// Points where playback waits for gameplay, in time order.
	pub holds: Vec<Hold>,
	/// The ranges the file's `setup` tracks activate setups over, in file order.
	pub setup_sections: Vec<SetupSection>,
	/// The tracks other than `setup` tracks, in file order.
	pub tracks: Vec<Track>,
	/// Every distinct resource the sequence and its in-place setups reference, so baking the sequence starts their bakes.
	pub resources: Vec<Link>,
}

super::impl_direct_resource!(Sequence, "Sequence", references = sequence_resources);

/// Lists the resources the sequence references, so tools can follow them.
fn sequence_resources(sequence: &Sequence) -> Vec<&str> {
	sequence.resources.iter().map(|link| link.id().as_str()).collect()
}

/// The `NamedSetup` struct pairs a setup's name in a sequence with where the setup comes from.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
pub struct NamedSetup {
	pub name: String,
	pub source: SetupSource,
}

/// The `SetupSource` enum says whether a sequence's setup is shared through its own `.setup` file or written in place.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
pub enum SetupSource {
	/// The ID of a `.setup` resource.
	Resource(Link<Setup>),
	/// A setup written in the sequence.
	Inline(Setup),
}

/// The `Setup` struct lets several shots, and several sequences, share the world state a shot needs: the lights of a
/// shot, the props on a table, a dimmer sun.
///
/// Request it by the `.setup` file's ID, or read it from [`SetupSource::Inline`]. The engine spawns its prefab and
/// applies its overrides when a shot or `setup` track activates it, and deletes what it spawned when none does.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
pub struct Setup {
	/// The ID of the prefab the setup spawns.
	pub prefab: Option<Link<Prefab>>,
	/// Where the prefab spawns.
	pub transform: SequenceTransform,
	/// The prefab's parameter values, as a JSON object.
	pub parameters: String,
	/// Constant values applied when the setup activates, written as tracks.
	pub overrides: Vec<Track>,
	/// The slots the overrides target.
	pub slots: Vec<String>,
	/// Every distinct resource the setup references.
	pub resources: Vec<Link>,
}

super::impl_direct_resource!(Setup, "Setup", references = setup_resources);

/// Lists the resources the setup references, so tools can follow them.
fn setup_resources(setup: &Setup) -> Vec<&str> {
	setup.resources.iter().map(|link| link.id().as_str()).collect()
}

/// The `SequenceTransform` struct is a transform as a level's `transform` payload writes it, so the resource crate
/// stays free of the engine's math types.
#[derive(
	Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize,
)]
#[serde(deny_unknown_fields, default)]
pub struct SequenceTransform {
	pub position: [f32; 3],
	/// A quaternion in x, y, z, w order.
	pub orientation: [f32; 4],
	pub scale: [f32; 3],
}

impl Default for SequenceTransform {
	fn default() -> Self {
		Self {
			position: [0.0; 3],
			orientation: [0.0, 0.0, 0.0, 1.0],
			scale: [1.0; 3],
		}
	}
}

/// The `SequenceCamera` struct describes a camera a sequence owns, so shots can look through cameras that aren't part
/// of the level.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
pub struct SequenceCamera {
	pub name: String,
	pub transform: SequenceTransform,
	/// Vertical, in degrees.
	pub fov: f32,
	/// Meters.
	pub near: f32,
	/// Meters.
	pub far: f32,
	/// `None` for a pinhole.
	pub f_number: Option<f32>,
	/// Meters.
	pub focus_distance: f32,
	/// Meters.
	pub sensor_height: f32,
	/// Stops.
	pub exposure: f32,
}

/// The `Shot` struct is one contiguous range of a sequence, seen through one camera with a set of setups active.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
pub struct Shot {
	pub name: String,
	/// Seconds.
	pub start: f64,
	/// A sequence camera's name, a slot's name, or `setup/id`.
	pub camera: String,
	/// Indices into [`Sequence::setups`].
	pub setups: Vec<u32>,
}

/// The `SetupSection` struct is one section of a `setup` track: a range of the sequence a setup is active over,
/// whichever shot plays.
#[derive(
	Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize,
)]
pub struct SetupSection {
	/// An index into [`Sequence::setups`].
	pub setup: u32,
	/// Seconds.
	pub start: f64,
	/// Seconds, after `start`.
	pub end: f64,
}

/// The `Marker` struct names a moment of a sequence gameplay reacts to, such as a door opening.
///
/// Baking reads it as the file writes it.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Marker {
	pub name: String,
	/// Seconds.
	pub time: f64,
	/// Whether skipping past it still fires it.
	#[serde(default)]
	pub required: bool,
}

/// The `Hold` struct names a point where playback waits until gameplay releases it, such as for a player's input.
///
/// Baking reads it as the file writes it.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Hold {
	pub name: String,
	/// Seconds.
	pub time: f64,
}

/// The `Track` struct is one track or override as written, kept as text because the kind that decodes its payload is
/// registered by the application.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
pub struct Track {
	pub kind: String,
	/// The target's reference: a slot, a sequence camera, or `setup/id`.
	pub slot: Option<String>,
	/// The payload's other fields, as a JSON object.
	pub payload: String,
}
