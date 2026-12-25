//! The engine's track kinds: transforms, cameras, lights, material parameters, audio, and animation.
//!
//! Each kind decodes its payload once into a [`Track`] that holds its curves and scratch, so evaluating it every
//! step allocates nothing. See [track kinds](/docs/reference/sequences#track-kinds).

use math::{Orientation, Point, Scale};
use serde::Deserialize as _;
use serde_json::Value;

use super::{
	curve::Curve,
	kinds::{Decoding, Evaluation, Form, Motion, Track, TrackKinds},
};
use crate::{
	animation::math::{NodeLookup, unique_node},
	core::{
		factory::Creator as _,
		handle::Handle,
		messaging::{
			channel::{Channel as _, DefaultChannel},
			message::DeleteMessage,
		},
	},
	gameplay::level::ResourceRef,
	simulation::space::Transform,
};

/// Registers every engine kind in `kinds`.
pub(super) fn register_engine_kinds(kinds: &mut TrackKinds) {
	let register =
		|kinds: &mut TrackKinds, name: &'static str, decode: fn(&Value, &Decoding<'_>) -> Result<Box<dyn Track>, String>| {
			kinds
				.register(name, decode)
				.expect("engine kinds have distinct names the format doesn't reserve");
		};
	register(kinds, "transform", TransformTrack::decode);
	register(kinds, "audio", AudioTrack::decode);
	register(kinds, "animation", super::animation::AnimationTrack::decode);
	#[cfg(feature = "headed")]
	{
		register(kinds, "camera", headed::CameraTrack::decode);
		register(
			kinds,
			"point_light",
			headed::LightTrack::<crate::rendering::PointLight>::decode,
		);
		register(kinds, "cone_light", headed::LightTrack::<crate::rendering::ConeLight>::decode);
		register(
			kinds,
			"directional_light",
			headed::LightTrack::<crate::rendering::DirectionalLight>::decode,
		);
		register(kinds, "material_parameter", headed::MaterialParameterTrack::decode);
	}
}

/// The `Property` enum is one field a track drives: a curve over time, or a constant of an override.
pub(super) enum Property<const N: usize> {
	Curve(Curve),
	Constant([f32; N]),
}

impl<const N: usize> Property<N> {
	/// Decodes the optional field `name` of `payload` in `form`, as a curve of `N` components or a constant.
	pub(super) fn field(payload: &Value, name: &str, form: Form) -> Result<Option<Self>, String> {
		let Some(value) = payload.get(name) else {
			return Ok(None);
		};
		let property = match form {
			Form::Track => Self::Curve(
				Curve::from_value(value)
					.and_then(|curve| curve.expect_stride(N, name))
					.map_err(|cause| format!("`{name}` isn't a curve. {cause}"))?,
			),
			Form::Override => Self::Constant(constant(value).ok_or_else(|| {
				format!(
					"The most likely cause is that `{name}` isn't a constant of {N} numbers. Write it as a number or an array of {N}."
				)
			})?),
		};
		Ok(Some(property))
	}

	/// The value at `seconds`, with curves interpolated component by component.
	pub(super) fn at(&self, seconds: f64) -> [f32; N] {
		match self {
			Self::Curve(curve) => curve.sample_array(seconds),
			Self::Constant(value) => *value,
		}
	}
}

impl Property<4> {
	/// The orientation at `seconds`, with linear curves on the spherical path; one that doesn't normalize is the
	/// identity.
	fn orientation_at(&self, seconds: f64) -> Orientation {
		match self {
			Self::Curve(curve) => curve.sample_orientation(seconds),
			Self::Constant(value) => Orientation::try_from_array(*value).unwrap_or_default(),
		}
	}
}

/// Reads a constant of `N` numbers: a bare number when `N` is 1, or an array of `N`.
fn constant<const N: usize>(value: &Value) -> Option<[f32; N]> {
	let number = |value: &Value| value.as_f64().filter(|value| value.is_finite()).map(|value| value as f32);
	match value {
		Value::Array(values) if values.len() == N => {
			let mut out = [0.0; N];
			for (out, value) in out.iter_mut().zip(values) {
				*out = number(value)?;
			}
			Some(out)
		}
		value if N == 1 => Some([number(value)?; N]),
		_ => None,
	}
}

/// Rejects payload fields a kind doesn't define, so a misspelled field fails the player instead of doing nothing.
pub(super) fn only_fields(payload: &Value, allowed: &[&str]) -> Result<(), String> {
	let object = payload
		.as_object()
		.ok_or_else(|| "The most likely cause is that the payload isn't an object.".to_string())?;
	match object.keys().find(|key| !allowed.contains(&key.as_str())) {
		Some(key) => Err(format!(
			"The most likely cause is that `{key}` isn't a field of the kind. Use only {}.",
			allowed.join(", ")
		)),
		None => Ok(()),
	}
}

/// Rejects the override form for a kind that only plays over time.
pub(super) fn track_only(decoding: &Decoding<'_>, kind: &str) -> Result<(), String> {
	match decoding.form() {
		Form::Track => Ok(()),
		Form::Override => Err(format!(
			"The most likely cause is that `{kind}` only plays over time. Move it to the sequence's `tracks`."
		)),
	}
}

/// The `TransformTrack` struct moves an entity along inline curves or along one node of a clip, such as a camera's
/// dolly authored in a DCC tool.
struct TransformTrack {
	position: Option<Property<3>>,
	orientation: Option<Property<4>>,
	scale: Option<Property<3>>,
	node: Option<ClipNode>,
}

/// The `ClipNode` struct follows one node of a clip, sampled at the sequence's time plus an offset.
struct ClipNode {
	/// The clip's resource ID, which [`Evaluation::animation`] finds it by.
	clip: String,
	/// The followed node and its ancestors, root first, each paired with its resolved index in `animation.tracks`.
	chain: Vec<(usize, Option<usize>)>,
	offset: f64,
}

impl ClipNode {
	/// Resolves `node` of the clip `clip` names, with every fact a step needs that the clip alone sets.
	fn decode(clip: &Value, node: &str, offset: Option<&Value>, decoding: &Decoding<'_>) -> Result<Self, String> {
		let clip = ResourceRef::deserialize(clip).map_err(|_| {
			"The most likely cause is that `clip` isn't a resource reference. Write it as { \"$resource\": \"<clip ID>\" }."
				.to_string()
		})?;
		let id = clip.id();
		let animation = decoding.animation(id).ok_or_else(|| {
			format!("The most likely cause is that clip '{id}' isn't loaded. Load the sequence with `LoadedSequence::load`, which loads the clips its transform tracks name.")
		})?;
		let skeleton = decoding.skeleton(animation.skeleton.as_str()).ok_or_else(|| {
			format!("The most likely cause is that the skeleton of clip '{id}' isn't loaded. Load the sequence with `LoadedSequence::load`, or pass the skeleton to `LoadedSequence::with_animation`.")
		})?;
		let followed = unique_node(skeleton, node).map_err(|lookup| match lookup {
			NodeLookup::Missing => format!(
				"The most likely cause is that clip '{id}''s skeleton has no node named '{node}'. Use the node's name in the source file."
			),
			NodeLookup::Duplicate => format!(
				"The most likely cause is that clip '{id}''s skeleton has more than one node named '{node}'. Rename the nodes in the source file so the followed one is unique."
			),
		})?;
		let offset = offset
			.map_or(Some(0.0), Value::as_f64)
			.ok_or_else(|| "The most likely cause is that `offset` isn't a number of seconds.".to_string())?;
		let mut chain = Vec::new();
		let mut visited = vec![false; skeleton.nodes.len()];
		let mut current = Some(followed);
		while let Some(node) = current {
			if node >= skeleton.nodes.len() {
				return Err(format!(
					"The most likely cause is that clip '{id}''s skeleton has a node parent index ({node}) outside its {} nodes. Re-export the skeleton.",
					skeleton.nodes.len()
				));
			}
			if visited[node] {
				return Err(format!(
					"The most likely cause is that clip '{id}''s skeleton contains a parent cycle involving node {node}. Fix the skeleton hierarchy and re-export it."
				));
			}
			visited[node] = true;
			let track = animation.tracks.iter().position(|track| track.node as usize == node);
			chain.push((node, track));
			current = skeleton.nodes[node].parent.map(|parent| parent as usize);
		}
		chain.reverse();
		Ok(Self {
			clip: clip.into_id(),
			chain,
			offset,
		})
	}

	/// Returns the followed node's transform at `seconds`, or `None` when the clip is gone or the node's transform has
	/// no scale, rotation, and translation.
	fn at(&self, seconds: f64, evaluation: &Evaluation<'_>) -> Option<Transform> {
		let animation = evaluation.animation(&self.clip)?;
		let time = (seconds + self.offset) as f32;
		let skeleton = evaluation.skeleton(animation.skeleton.as_str())?;
		// Composes the chain root first, as the global pose does, so the node's transform matches it.
		let mut global: Option<math::AffineMatrix> = None;
		for &(node, track) in &self.chain {
			let rest = skeleton.nodes.get(node)?.rest_local;
			let track = track.and_then(|index| animation.tracks.get(index));
			let local = crate::animation::skeletal::sample_node(rest, track, time);
			let matrix = math::AffineMatrix::from_scale_rotation_translation(local.scale, local.rotation, local.translation);
			global = Some(match global {
				Some(parent) => parent * matrix,
				None => matrix,
			});
		}
		let global = global?;
		let (scale, rotation, translation) = global.to_scale_rotation_translation::<math::WorldSpace>()?;
		Some(Transform::new(Point::origin() + translation, scale, rotation))
	}
}

impl TransformTrack {
	fn decode(payload: &Value, decoding: &Decoding<'_>) -> Result<Box<dyn Track>, String> {
		only_fields(payload, &["position", "orientation", "scale", "clip", "node", "offset"])?;
		let form = decoding.form();
		let node = match (payload.get("clip"), payload.get("node")) {
			(None, None) => None,
			(Some(clip), Some(Value::String(node))) if form == Form::Track => {
				Some(ClipNode::decode(clip, node, payload.get("offset"), decoding)?)
			}
			_ => {
				return Err("The most likely cause is that `clip` and `node` aren't given together, or are given in an override. Name both on a track.".to_string());
			}
		};
		Ok(Box::new(Self {
			position: Property::field(payload, "position", form)?,
			orientation: Property::field(payload, "orientation", form)?,
			scale: Property::field(payload, "scale", form)?,
			node,
		}))
	}
}

impl Track for TransformTrack {
	fn evaluate(&mut self, evaluation: &Evaluation<'_>) {
		let Some(target) = evaluation.target() else {
			return;
		};
		let seconds = evaluation.seconds();
		let mut transform = evaluation.latest::<Transform>(target).cloned().unwrap_or_default();
		if let Some(node) = self.node.as_ref().and_then(|node| node.at(seconds, evaluation)) {
			transform = node;
		}
		if let Some(position) = &self.position {
			let [x, y, z] = position.at(seconds);
			transform.set_position(Point::new(x, y, z));
		}
		if let Some(orientation) = &self.orientation {
			transform.set_orientation(orientation.orientation_at(seconds));
		}
		if let Some(scale) = &self.scale {
			let [x, y, z] = scale.at(seconds);
			transform.set_scale(Scale::new(x, y, z));
		}
		evaluation.publish_transform(target, transform);
	}
}

/// The `AudioSection` struct is one span of an audio track: a graph and when it plays.
#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct AudioSection {
	graph: crate::gameplay::level::ResourceRef,
	start: f64,
	end: Option<f64>,
	channel: Option<String>,
}

/// The `AudioTrack` struct plays audio graphs over sections of a sequence, such as a bell at a door opening.
struct AudioTrack {
	sections: Vec<AudioSection>,
	/// The section playing and the spawn playing it.
	playing: Option<(usize, Handle)>,
	/// Where stopping a section deletes its spawn.
	deletions: DefaultChannel<DeleteMessage>,
}

impl AudioTrack {
	fn decode(payload: &Value, decoding: &Decoding<'_>) -> Result<Box<dyn Track>, String> {
		track_only(decoding, "audio")?;
		#[derive(serde::Deserialize)]
		#[serde(deny_unknown_fields)]
		struct Payload {
			sections: Vec<AudioSection>,
		}
		let Payload { mut sections } = Payload::deserialize(payload)
			.map_err(|error| format!("The most likely cause is a field that doesn't fit: {error}. Fix the reported field."))?;
		sections.sort_by(|a, b| a.start.total_cmp(&b.start));
		check_sections(sections.iter().map(|section| (section.start, section.end)))?;
		Ok(Box::new(Self {
			sections,
			playing: None,
			deletions: decoding.world().channel(),
		}))
	}

	fn stop(&mut self) {
		if let Some((_, spawn)) = self.playing.take() {
			self.deletions.send(DeleteMessage::new(spawn));
		}
	}
}

impl Track for AudioTrack {
	fn evaluate(&mut self, evaluation: &Evaluation<'_>) {
		let now = evaluation.seconds();
		// A section ends at its end, and a jump or backward move leaves whatever played.
		let ended = self.playing.is_some_and(|(index, _)| {
			let section = &self.sections[index];
			section.end.is_some_and(|end| now >= end) || now < section.start || evaluation.motion() == Motion::Jump
		});
		if ended {
			self.stop();
		}
		let previous = evaluation.previous().as_seconds_f64();
		let starts: fn(f64, f64, f64) -> bool = match evaluation.motion() {
			// The start spawns what starts at the very beginning; an advance what it crosses forward.
			Motion::Start => |start: f64, previous: f64, now: f64| start >= previous && start <= now,
			Motion::Advance => |start: f64, previous: f64, now: f64| start > previous && start <= now,
			Motion::Jump => return,
		};
		let Some(index) = self.sections.iter().rposition(|section| starts(section.start, previous, now)) else {
			return;
		};
		self.stop();
		let section = &self.sections[index];
		let mut asset = crate::audio::graph::AudioGraphAsset::new(section.graph.id().to_string());
		if let Some(channel) = &section.channel {
			asset = asset.channel(channel.clone());
		}
		let world = evaluation.world();
		let spawn = match evaluation.target().and_then(|target| evaluation.latest::<Transform>(target)) {
			Some(transform) => world.create(asset).with(transform.clone()).handle(),
			None => world.create(asset).handle(),
		};
		self.playing = Some((index, spawn));
	}

	fn release(&mut self, _evaluation: &Evaluation<'_>) {
		self.stop();
	}
}

/// Checks that sections, given as `(start, end)` in start order, start at zero or later, end after they start, and
/// don't overlap.
pub(super) fn check_sections(sections: impl Iterator<Item = (f64, Option<f64>)>) -> Result<(), String> {
	let mut previous_end = f64::NEG_INFINITY;
	for (index, (start, end)) in sections.enumerate() {
		if !(start.is_finite() && start >= 0.0)
			|| end.is_some_and(|end| end.partial_cmp(&start) != Some(std::cmp::Ordering::Greater))
			|| start < previous_end
		{
			return Err(format!(
				"The most likely cause is that section {index} starts before zero or before the previous section ends, or ends at or before it starts. Fix its `start` and `end`."
			));
		}
		previous_end = end.unwrap_or(f64::INFINITY);
	}
	Ok(())
}

#[cfg(feature = "headed")]
mod headed {
	//! The kinds that drive what only headed builds render: cameras, lights, and material parameters.

	use serde_json::Value;

	use super::{Property, only_fields};
	use crate::{
		core::{
			factory::Factory,
			messaging::channel::{Channel as _, DefaultChannel},
		},
		rendering::{Camera, LightColor, SetMaterialParameter, lighting::lights::Emissive},
		sequence::kinds::{Decoding, Evaluation, Mirrored, Track},
	};

	/// The `CameraTrack` struct animates a camera's lens and exposure, such as a focus pull.
	pub(super) struct CameraTrack {
		fov: Option<Property<1>>,
		focus_distance: Option<Property<1>>,
		f_number: Option<Property<1>>,
		exposure: Option<Property<1>>,
		cameras: Factory<Camera>,
	}

	impl CameraTrack {
		pub(super) fn decode(payload: &Value, decoding: &Decoding<'_>) -> Result<Box<dyn Track>, String> {
			only_fields(payload, &["fov", "focus_distance", "f_number", "exposure"])?;
			let form = decoding.form();
			Ok(Box::new(Self {
				fov: Property::field(payload, "fov", form)?,
				focus_distance: Property::field(payload, "focus_distance", form)?,
				f_number: Property::field(payload, "f_number", form)?,
				exposure: Property::field(payload, "exposure", form)?,
				cameras: decoding.world().factory(),
			}))
		}
	}

	impl Track for CameraTrack {
		fn evaluate(&mut self, evaluation: &Evaluation<'_>) {
			let Some(target) = evaluation.target() else {
				return;
			};
			let seconds = evaluation.seconds();
			let mut camera = evaluation.latest::<Camera>(target).cloned().unwrap_or_else(Camera::new);
			// Values out of a camera's range are skipped rather than published, so a curve's overshoot can't break it.
			let positive = |value: f32| (value > 0.0 && value.is_finite()).then_some(value);
			if let Some(fov) = self.fov.as_ref().and_then(|fov| positive(fov.at(seconds)[0])) {
				camera.set_fov(math::Degrees::new(fov.min(179.0)));
			}
			if let Some(distance) = self.focus_distance.as_ref().and_then(|value| positive(value.at(seconds)[0])) {
				camera.set_focus_distance(distance);
			}
			if let Some(f_number) = self.f_number.as_ref().and_then(|value| positive(value.at(seconds)[0])) {
				camera.set_f_number(f_number);
			}
			if let Some(exposure) = &self.exposure {
				camera.set_exposure(exposure.at(seconds)[0]);
			}
			self.cameras.derive(target, camera);
		}
	}

	/// The `LightTrack` struct fades and tints a light of kind `L`, keeping how its intensity was authored.
	pub(super) struct LightTrack<L: Emissive> {
		intensity: Option<Property<1>>,
		color: Option<Property<3>>,
		lights: Factory<L>,
	}

	impl<L: Emissive + Mirrored> LightTrack<L> {
		pub(super) fn decode(payload: &Value, decoding: &Decoding<'_>) -> Result<Box<dyn Track>, String> {
			only_fields(payload, &["intensity", "color"])?;
			let form = decoding.form();
			Ok(Box::new(Self {
				intensity: Property::field(payload, "intensity", form)?,
				color: Property::field(payload, "color", form)?,
				lights: decoding.world().factory(),
			}))
		}
	}

	impl<L: Emissive + Mirrored> Track for LightTrack<L> {
		fn evaluate(&mut self, evaluation: &Evaluation<'_>) {
			let Some(target) = evaluation.target() else {
				return;
			};
			let Some(light) = evaluation.latest::<L>(target) else {
				// A light that was never published has no authored intensity to keep; there's nothing to animate.
				return;
			};
			let seconds = evaluation.seconds();
			let color = self.color.as_ref().map_or(light.color(), |color| {
				let [r, g, b] = color.at(seconds);
				LightColor::linear_srgb(r, g, b)
			});
			let intensity = self.intensity.as_ref().map_or_else(
				|| light.intensity().clone(),
				|value| light.intensity().with_magnitude(value.at(seconds)[0]),
			);
			match light.with_emission(color, intensity) {
				Ok(light) => self.lights.derive(target, light),
				Err(error) => log::warn!("A light track skipped a value the light can't take: {error}"),
			}
		}
	}

	/// The `MaterialParameterTrack` struct animates one dynamic material parameter of an entity, such as a screen's
	/// emission.
	pub(super) struct MaterialParameterTrack {
		name: std::borrow::Cow<'static, str>,
		value: Value4,
		parameters: DefaultChannel<SetMaterialParameter>,
	}
	/// The `Value4` enum holds a parameter's property at the width its values have.
	enum Value4 {
		Float(Property<1>),
		Vector2(Property<2>),
		Vector3(Property<3>),
		Vector4(Property<4>),
	}

	impl MaterialParameterTrack {
		pub(super) fn decode(payload: &Value, decoding: &Decoding<'_>) -> Result<Box<dyn Track>, String> {
			only_fields(payload, &["name", "value"])?;
			let name = payload
				.get("name")
				.and_then(Value::as_str)
				.filter(|name| !name.is_empty())
				.ok_or_else(|| "The most likely cause is that `name` is missing or empty. Name the parameter.".to_string())?;
			let value = payload
				.get("value")
				.ok_or_else(|| "The most likely cause is that `value` is missing.".to_string())?;
			// The width of a curve's or a constant's values sets the parameter's type.
			let width = match value {
				Value::Array(values) if decoding.form() == crate::sequence::kinds::Form::Override => values.len(),
				Value::Object(_) => super::Curve::from_value(value)?.stride(),
				_ => 1,
			};
			let form = decoding.form();
			let field = |payload| -> Result<Value4, String> {
				Ok(match width {
					1 => Value4::Float(Property::field(payload, "value", form)?.expect("value is present")),
					2 => Value4::Vector2(Property::field(payload, "value", form)?.expect("value is present")),
					3 => Value4::Vector3(Property::field(payload, "value", form)?.expect("value is present")),
					4 => Value4::Vector4(Property::field(payload, "value", form)?.expect("value is present")),
					_ => {
						return Err(
							"The most likely cause is that `value` has more than 4 components. Give 1 to 4.".to_string(),
						);
					}
				})
			};
			Ok(Box::new(Self {
				name: name.to_string().into(),
				value: field(payload)?,
				parameters: decoding.world().channel(),
			}))
		}
	}

	impl Track for MaterialParameterTrack {
		fn evaluate(&mut self, evaluation: &Evaluation<'_>) {
			let Some(target) = evaluation.target() else {
				return;
			};
			let seconds = evaluation.seconds();
			let value: resource_management::formats::bemx::Value = match &self.value {
				Value4::Float(property) => property.at(seconds)[0].into(),
				Value4::Vector2(property) => resource_management::formats::bemx::Value::Vector2(property.at(seconds)),
				Value4::Vector3(property) => resource_management::formats::bemx::Value::Vector3(property.at(seconds)),
				Value4::Vector4(property) => resource_management::formats::bemx::Value::Vector4(property.at(seconds)),
			};
			// The message owns its name, so each step clones the parameter's name into it.
			self.parameters
				.send(SetMaterialParameter::new(target, self.name.clone(), value));
		}
	}
}
