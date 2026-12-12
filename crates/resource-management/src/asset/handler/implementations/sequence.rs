//! Sequence and setup asset baking.
//!
//! Baking parses a `.sequence` or `.setup` file's JSON5, checks every rule one file can break (names, references,
//! time order, limits), and stores the result with each track's payload kept as JSON text for the kind the
//! application registers. Every `$resource` the file names, at any depth, becomes a link, so baking the sequence
//! starts the bakes of its clips, prefabs, setups, and audio graphs. See [sequences](/docs/reference/sequences).

use std::collections::HashSet;

use serde_json::{Map, Value};

use super::super::{
	ResourceId,
	handler::{AssetHandler, BakeContext, LoadErrors},
};
use crate::{
	Link, ProcessedAsset,
	resources::sequence::{
		Hold, Marker, NamedSetup, Sequence, SequenceCamera, SequenceTransform, Setup, SetupSource, Shot, Track,
	},
};

/// The longest sequence, in seconds: one day.
pub const MAX_DURATION: f64 = 86_400.0;
/// The most slots, setups, cameras, shots, or holds one sequence declares, each.
pub const MAX_NAMED: usize = 256;
/// The most markers one sequence declares.
pub const MAX_MARKERS: usize = 4096;
/// The most tracks one sequence declares.
pub const MAX_TRACKS: usize = 1024;

/// The track kinds that only make sense over time, so a setup can't apply them as overrides.
const TRACK_ONLY_KINDS: [&str; 3] = ["animation", "setup", "audio"];

/// The field that turns an object into a resource reference.
const RESOURCE_REFERENCE: &str = "$resource";

/// The `SequenceAssetHandler` struct exists to bake `.sequence` files into sequences a player plays without parsing
/// text.
pub struct SequenceAssetHandler;

/// The `SetupAssetHandler` struct exists to bake `.setup` files that several sequences share.
pub struct SetupAssetHandler;

impl AssetHandler for SequenceAssetHandler {
	fn can_handle(&self, r#type: &str) -> bool {
		r#type == "sequence"
	}

	async fn bake<'a>(&'a self, context: BakeContext<'a>, id: ResourceId<'a>) -> Result<(), LoadErrors> {
		let source = context.resolve(id).await?;
		let sequence = bake_sequence(&source).map_err(|cause| {
			log::error!("Sequence '{}' could not be baked. {cause}", id.as_ref());
			LoadErrors::FailedToProcess
		})?;
		for link in &sequence.resources {
			context.link(link.id().as_ref());
		}
		context.store(ProcessedAsset::new(id, sequence), &[]).await.map(drop)
	}
}

impl AssetHandler for SetupAssetHandler {
	fn can_handle(&self, r#type: &str) -> bool {
		r#type == "setup"
	}

	async fn bake<'a>(&'a self, context: BakeContext<'a>, id: ResourceId<'a>) -> Result<(), LoadErrors> {
		let source = context.resolve(id).await?;
		let setup = bake_setup(&source).map_err(|cause| {
			log::error!("Setup '{}' could not be baked. {cause}", id.as_ref());
			LoadErrors::FailedToProcess
		})?;
		for link in &setup.resources {
			context.link(link.id().as_ref());
		}
		context.store(ProcessedAsset::new(id, setup), &[]).await.map(drop)
	}
}

/// Parses a `.sequence` source, checks it, and lays it out as a baked [`Sequence`].
///
/// Returns the cause and fix of the first problem found, ready to follow a statement of what failed.
pub fn bake_sequence(source: &[u8]) -> Result<Sequence, String> {
	let source: SequenceSource = parse(source, "a sequence")?;
	let mut resources = Resources::default();

	if !(source.duration.is_finite() && source.duration > 0.0 && source.duration <= MAX_DURATION) {
		return Err(format!(
			"The most likely cause is that `duration` is {}, outside (0, {MAX_DURATION}] seconds. Give a positive duration of at most a day.",
			source.duration
		));
	}
	let duration = source.duration;

	// Slots, setups, and cameras share one namespace, since shots and tracks name any of them the same way.
	let mut names = HashSet::new();
	let slots = source.slots.unwrap_or_default();
	limit("slots", slots.len(), MAX_NAMED)?;
	for slot in &slots {
		declare(&mut names, slot, "slot")?;
	}

	let setup_values = source.setups.map_or_else(Vec::new, |entries| entries.0);
	limit("setups", setup_values.len(), MAX_NAMED)?;
	let mut setups = Vec::with_capacity(setup_values.len());
	for (name, value) in setup_values {
		declare(&mut names, &name, "setup")?;
		let source = if let Some(id) = resource_reference(&value) {
			resources.add(id);
			SetupSource::Resource(id.to_string())
		} else {
			let setup = setup_from(value).map_err(|cause| format!("Setup '{name}' doesn't fit. {cause}"))?;
			for slot in &setup.slots {
				if !slots.contains(slot) {
					return Err(format!(
						"The most likely cause is that setup '{name}' targets slot '{slot}', which `slots` doesn't declare. Declare it in the sequence's `slots`."
					));
				}
			}
			for link in &setup.resources {
				resources.add(link.id().as_ref());
			}
			SetupSource::Inline(setup)
		};
		setups.push(NamedSetup { name, source });
	}

	let camera_values = source.cameras.map_or_else(Vec::new, |entries| entries.0);
	limit("cameras", camera_values.len(), MAX_NAMED)?;
	let mut cameras = Vec::with_capacity(camera_values.len());
	for (name, camera) in camera_values {
		declare(&mut names, &name, "camera")?;
		cameras.push(camera.into_camera(name)?);
	}

	let setup_index = |name: &str| setups.iter().position(|setup| setup.name == name);
	// Checks that `reference` names a slot, a camera, or an entity of a setup in `active`, when it's given.
	let resolves = |reference: &str, active: Option<&[u32]>| -> bool {
		match reference.split_once('/') {
			Some((setup, id)) => {
				!id.is_empty()
					&& setup_index(setup).is_some_and(|index| active.is_none_or(|active| active.contains(&(index as u32))))
			}
			None => slots.iter().any(|slot| slot == reference) || cameras.iter().any(|camera| camera.name == reference),
		}
	};

	let shot_sources = source.shots.unwrap_or_default();
	limit("shots", shot_sources.len(), MAX_NAMED)?;
	if !shot_sources.is_empty() && !slots.iter().any(|slot| slot == "window") {
		return Err(
			"The most likely cause is that the sequence has shots but no `window` slot, the window they cut. Add \"window\" to `slots`."
				.to_string(),
		);
	}
	let mut shots = Vec::with_capacity(shot_sources.len());
	let mut shot_names = HashSet::new();
	for (index, shot) in shot_sources.into_iter().enumerate() {
		let place = format!("shot '{}'", shot.name);
		if shot.name.is_empty() || !shot_names.insert(shot.name.clone()) {
			return Err(format!(
				"The most likely cause is that shot {index} has an empty name or one another shot uses. Give every shot a unique name."
			));
		}
		let previous = shots.last().map(|previous: &Shot| previous.start);
		let in_order = match previous {
			None => shot.start == 0.0,
			Some(previous) => shot.start > previous && shot.start < duration,
		};
		if !in_order {
			return Err(format!(
				"The most likely cause is that {place} starts at {}: the first shot starts at 0 and each later one after the one before it and before the duration. Fix its `start`.",
				shot.start
			));
		}
		let mut active = Vec::new();
		for setup in shot.setups.unwrap_or_default() {
			let index = setup_index(&setup).ok_or_else(|| {
				format!(
					"The most likely cause is that {place} names setup '{setup}', which `setups` doesn't define. Define it or fix the name."
				)
			})?;
			active.push(index as u32);
		}
		if !resolves(&shot.camera, Some(&active)) {
			return Err(format!(
				"The most likely cause is that {place}'s camera '{}' names no sequence camera, slot, or entity of a setup the shot activates. Fix the name, or add the setup to the shot's `setups`.",
				shot.camera
			));
		}
		shots.push(Shot {
			name: shot.name,
			start: shot.start,
			camera: shot.camera,
			setups: active,
		});
	}

	let mut markers = source.markers.unwrap_or_default();
	limit("markers", markers.len(), MAX_MARKERS)?;
	for marker in &markers {
		if marker.name.is_empty() || !(0.0..=duration).contains(&marker.time) {
			return Err(format!(
				"The most likely cause is that marker '{}' has an empty name or a time of {} outside [0, {duration}]. Fix the marker.",
				marker.name, marker.time
			));
		}
	}
	// A stable sort keeps markers at the same time in file order, the order they fire in.
	markers.sort_by(|a, b| a.time.total_cmp(&b.time));

	let mut holds = source.holds.unwrap_or_default();
	limit("holds", holds.len(), MAX_NAMED)?;
	let mut hold_names = HashSet::new();
	for hold in &holds {
		if hold.name.is_empty() || !hold_names.insert(hold.name.as_str()) || !(0.0..duration).contains(&hold.time) {
			return Err(format!(
				"The most likely cause is that hold '{}' has an empty or repeated name, or a time of {} outside [0, {duration}). Fix the hold.",
				hold.name, hold.time
			));
		}
	}
	holds.sort_by(|a, b| a.time.total_cmp(&b.time));

	let track_values = source.tracks.unwrap_or_default();
	limit("tracks", track_values.len(), MAX_TRACKS)?;
	let mut tracks = Vec::with_capacity(track_values.len());
	for (index, value) in track_values.into_iter().enumerate() {
		let track = track_from(value, &mut resources).map_err(|cause| format!("Track {index} doesn't fit. {cause}"))?;
		if let Some(slot) = &track.slot
			&& !resolves(slot, None)
		{
			return Err(format!(
				"The most likely cause is that track {index} targets '{slot}', which names no slot, sequence camera, or setup. Fix its `slot`."
			));
		}
		if track.kind == "setup" {
			check_setup_sections(&track, index, |name| setup_index(name).is_some())?;
		}
		tracks.push(track);
	}

	Ok(Sequence {
		duration,
		slots,
		setups,
		cameras,
		shots,
		markers: markers
			.into_iter()
			.map(|marker| Marker {
				name: marker.name,
				time: marker.time,
				required: marker.required,
			})
			.collect(),
		holds: holds
			.into_iter()
			.map(|hold| Hold {
				name: hold.name,
				time: hold.time,
			})
			.collect(),
		tracks,
		resources: resources.into_links(),
	})
}

/// Parses a `.setup` source, checks it, and lays it out as a baked [`Setup`].
///
/// Returns the cause and fix of the first problem found, ready to follow a statement of what failed.
pub fn bake_setup(source: &[u8]) -> Result<Setup, String> {
	let mut value: Value = parse(source, "a setup")?;
	if let Some(object) = value.as_object_mut() {
		object.remove("$schema");
	}
	setup_from(value)
}

/// Checks and lays out one setup, from a `.setup` file or written in a sequence.
fn setup_from(value: Value) -> Result<Setup, String> {
	let source: SetupFields = serde_json::from_value(value).map_err(|error| {
		format!("The most likely cause is that a field doesn't fit a setup: {error}. Fix the reported field.")
	})?;
	let mut resources = Resources::default();
	let prefab = source
		.prefab
		.map(|value| {
			resource_reference(&value).map(str::to_string).ok_or_else(|| {
				"The most likely cause is that `prefab` isn't a resource reference. Write it as { \"$resource\": \"<prefab ID>\" }.".to_string()
			})
		})
		.transpose()?;
	if let Some(prefab) = &prefab {
		resources.add(prefab);
	}

	let slots = source.slots.unwrap_or_default();
	let mut names = HashSet::new();
	for slot in &slots {
		declare(&mut names, slot, "slot")?;
	}

	let parameters = source.parameters.unwrap_or_else(|| Value::Object(Map::new()));
	if !parameters.is_object() {
		return Err("The most likely cause is that `parameters` isn't an object. Write it as { name: value }.".to_string());
	}
	collect_resources(&parameters, &mut resources);

	let mut overrides = Vec::new();
	for (index, value) in source.overrides.unwrap_or_default().into_iter().enumerate() {
		let track = track_from(value, &mut resources).map_err(|cause| format!("Override {index} doesn't fit. {cause}"))?;
		if TRACK_ONLY_KINDS.contains(&track.kind.as_str()) {
			return Err(format!(
				"The most likely cause is that override {index} is a `{}` track, which only plays over time. Move it to the sequence's `tracks`.",
				track.kind
			));
		}
		match &track.slot {
			Some(slot) if slots.contains(slot) => {}
			Some(slot) => {
				return Err(format!(
					"The most likely cause is that override {index} targets '{slot}', which the setup's `slots` doesn't declare. Declare it."
				));
			}
			None => {}
		}
		overrides.push(track);
	}

	Ok(Setup {
		prefab,
		transform: source.transform.unwrap_or_default(),
		parameters: parameters.to_string(),
		overrides,
		slots,
		resources: resources.into_links(),
	})
}

/// Splits a track's `kind` and `slot` from its payload and links every resource the payload references.
fn track_from(value: Value, resources: &mut Resources) -> Result<Track, String> {
	let Value::Object(mut fields) = value else {
		return Err("The most likely cause is that it isn't an object. Write it as { kind: \"<kind>\", ... }.".to_string());
	};
	let kind = match fields.remove("kind") {
		Some(Value::String(kind)) if !kind.is_empty() => kind,
		_ => {
			return Err(
				"The most likely cause is that its `kind` is missing or isn't a non-empty string. Name the kind.".to_string(),
			);
		}
	};
	let slot = match fields.remove("slot") {
		None => None,
		Some(Value::String(slot)) if !slot.is_empty() => Some(slot),
		Some(_) => {
			return Err("The most likely cause is that its `slot` isn't a non-empty string. Name the target.".to_string());
		}
	};
	let payload = Value::Object(fields);
	collect_resources(&payload, resources);
	Ok(Track {
		kind,
		slot,
		payload: payload.to_string(),
	})
}

/// Checks that every section of a `setup` track names a defined setup and has a range inside the sequence.
fn check_setup_sections(track: &Track, index: usize, defined: impl Fn(&str) -> bool) -> Result<(), String> {
	#[derive(serde::Deserialize)]
	#[serde(deny_unknown_fields)]
	struct Sections {
		sections: Vec<Section>,
	}
	#[derive(serde::Deserialize)]
	#[serde(deny_unknown_fields)]
	struct Section {
		setup: String,
		start: f64,
		end: f64,
	}
	let sections: Sections = serde_json::from_str(&track.payload).map_err(|error| {
		format!("The most likely cause is that setup track {index} doesn't fit its kind: {error}. Fix the reported field.")
	})?;
	for section in sections.sections {
		if !defined(&section.setup) || !(section.start >= 0.0 && section.end > section.start) {
			return Err(format!(
				"The most likely cause is that a section of setup track {index} names undefined setup '{}' or ends at or before it starts. Fix the section.",
				section.setup
			));
		}
	}
	Ok(())
}

/// Parses `source` as JSON5 into `T`, describing it as `what` in the error.
fn parse<T: serde::de::DeserializeOwned>(source: &[u8], what: &str) -> Result<T, String> {
	let text = std::str::from_utf8(source)
		.map_err(|_| "The most likely cause is that the file isn't UTF-8 text. Save it as UTF-8.".to_string())?;
	json5::from_str(text).map_err(|error| {
		format!("The most likely cause is that the file doesn't hold {what}: {error}. Fix the reported field.")
	})
}

/// Adds `name` to the namespace the sequence's references resolve in, rejecting empty, repeated, and nested names.
fn declare(names: &mut HashSet<String>, name: &str, what: &str) -> Result<(), String> {
	if name.is_empty() || name.contains('/') {
		return Err(format!(
			"The most likely cause is that {what} '{name}' is empty or holds `/`, which separates a setup from its entity. Rename it."
		));
	}
	if !names.insert(name.to_string()) {
		return Err(format!(
			"The most likely cause is that {what} '{name}' reuses a name another slot, setup, or camera has. Give each a unique name."
		));
	}
	Ok(())
}

/// Rejects a list longer than `max`.
fn limit(what: &str, count: usize, max: usize) -> Result<(), String> {
	if count > max {
		return Err(format!(
			"The most likely cause is that the sequence declares {count} {what}, more than the {max} allowed. Split it into several sequences."
		));
	}
	Ok(())
}

/// Returns the ID of `value` when it's a resource reference.
fn resource_reference(value: &Value) -> Option<&str> {
	let object = value.as_object()?;
	if object.len() != 1 {
		return None;
	}
	object.get(RESOURCE_REFERENCE)?.as_str().filter(|id| !id.is_empty())
}

/// Adds every resource reference inside `value`, at any depth, to `resources`.
fn collect_resources(value: &Value, resources: &mut Resources) {
	match value {
		Value::Object(object) => {
			if let Some(id) = resource_reference(value) {
				resources.add(id);
			} else {
				object.values().for_each(|value| collect_resources(value, resources));
			}
		}
		Value::Array(values) => values.iter().for_each(|value| collect_resources(value, resources)),
		_ => {}
	}
}

/// The `Resources` struct gathers the distinct resource IDs a file references, for its links.
#[derive(Default)]
struct Resources {
	ids: Vec<String>,
}

impl Resources {
	fn add(&mut self, id: &str) {
		self.ids.push(id.to_string());
	}

	fn into_links(mut self) -> Vec<Link> {
		self.ids.sort_unstable();
		self.ids.dedup();
		self.ids.into_iter().map(Link::new).collect()
	}
}

/// The `SequenceSource` struct is a `.sequence` file as written.
#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct SequenceSource {
	#[serde(rename = "$schema")]
	#[expect(dead_code, reason = "Accepted for editor completion only.")]
	schema: Option<String>,
	duration: f64,
	slots: Option<Vec<String>>,
	/// Kept in file order, so setups and cameras keep the indices an author sees.
	setups: Option<Entries<Value>>,
	cameras: Option<Entries<CameraSource>>,
	shots: Option<Vec<ShotSource>>,
	markers: Option<Vec<MarkerSource>>,
	holds: Option<Vec<HoldSource>>,
	tracks: Option<Vec<Value>>,
}

/// The `SetupFields` struct is a setup as written, in a `.setup` file or in place.
#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct SetupFields {
	prefab: Option<Value>,
	transform: Option<SequenceTransform>,
	parameters: Option<Value>,
	overrides: Option<Vec<Value>>,
	slots: Option<Vec<String>>,
}

/// The `CameraSource` struct is a sequence camera as written, with the engine camera's defaults.
#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct CameraSource {
	transform: Option<SequenceTransform>,
	fov: Option<f32>,
	near: Option<f32>,
	far: Option<f32>,
	f_number: Option<f32>,
	focus_distance: Option<f32>,
	sensor_height: Option<f32>,
	exposure: Option<f32>,
}

impl CameraSource {
	/// Fills the defaults the engine's camera starts with and checks every value is in range.
	fn into_camera(self, name: String) -> Result<SequenceCamera, String> {
		let camera = SequenceCamera {
			transform: self.transform.unwrap_or_default(),
			fov: self.fov.unwrap_or(45.0),
			near: self.near.unwrap_or(0.1),
			far: self.far.unwrap_or(100.0),
			f_number: self.f_number,
			focus_distance: self.focus_distance.unwrap_or(10.0),
			sensor_height: self.sensor_height.unwrap_or(0.024),
			exposure: self.exposure.unwrap_or(0.0),
			name,
		};
		let positive = |value: f32| value > 0.0 && value.is_finite();
		let valid = positive(camera.fov)
			&& camera.fov < 180.0
			&& positive(camera.near)
			&& positive(camera.far)
			&& camera.near < camera.far
			&& camera.f_number.is_none_or(|f_number| f_number > 0.0 && !f_number.is_nan())
			&& positive(camera.focus_distance)
			&& positive(camera.sensor_height)
			&& camera.exposure.is_finite();
		if !valid {
			return Err(format!(
				"The most likely cause is that camera '{}' has a value out of range: a field of view outside (0, 180), clip planes not 0 < near < far, or a lens value at or below zero. Fix the camera.",
				camera.name
			));
		}
		Ok(camera)
	}
}

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct ShotSource {
	name: String,
	start: f64,
	camera: String,
	setups: Option<Vec<String>>,
}

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct MarkerSource {
	name: String,
	time: f64,
	#[serde(default)]
	required: bool,
}

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct HoldSource {
	name: String,
	time: f64,
}

/// The `Entries` struct reads a JSON object's fields in file order, so names keep the order an author wrote them in.
struct Entries<T>(Vec<(String, T)>);

impl<'de, T: serde::Deserialize<'de>> serde::Deserialize<'de> for Entries<T> {
	fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
		struct Visitor<T>(std::marker::PhantomData<T>);

		impl<'de, T: serde::Deserialize<'de>> serde::de::Visitor<'de> for Visitor<T> {
			type Value = Entries<T>;

			fn expecting(&self, formatter: &mut std::fmt::Formatter) -> std::fmt::Result {
				formatter.write_str("an object from name to value")
			}

			fn visit_map<A: serde::de::MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
				let mut entries = Vec::with_capacity(map.size_hint().unwrap_or(0));
				while let Some(entry) = map.next_entry()? {
					entries.push(entry);
				}
				Ok(Entries(entries))
			}
		}

		deserializer.deserialize_map(Visitor(std::marker::PhantomData))
	}
}

#[cfg(test)]
mod tests;
