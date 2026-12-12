//! The engine's track kinds: transforms, cameras, lights, material parameters, audio, and animation.
//!
//! Each kind decodes its payload once into a [`Track`] that holds its curves and scratch, so evaluating it every
//! step allocates nothing. See [track kinds](/docs/reference/sequences#track-kinds).

use math::{Orientation, Point, Scale};
use resource_management::resources::geometry::skeleton::LocalTransform;
use serde_json::Value;

use super::{
	curve::Curve,
	kinds::{Decoding, Evaluation, Form, Motion, Track, TrackKinds},
};
use crate::{
	core::{
		factory::Creator as _,
		handle::Handle,
		messaging::{channel::Channel as _, message::DeleteMessage},
	},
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
		register(kinds, "point_light", headed::LightTrack::decode_point);
		register(kinds, "cone_light", headed::LightTrack::decode_cone);
		register(kinds, "directional_light", headed::LightTrack::decode_directional);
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

	/// The value at `seconds`.
	pub(super) fn at(&self, seconds: f64) -> [f32; N] {
		match self {
			Self::Curve(curve) if N == 4 => {
				// Four components are only ever orientations among the engine's kinds, which take the spherical path.
				let orientation = curve.sample_orientation(seconds);
				std::array::from_fn(|index| orientation[index])
			}
			Self::Curve(curve) => curve.sample_array(seconds),
			Self::Constant(value) => *value,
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

/// Turns an orientation's components into an orientation, the identity for one that doesn't normalize.
fn orientation([x, y, z, w]: [f32; 4]) -> Orientation {
	Orientation::try_from_maths(math::Quaternion::new(x, y, z, w)).unwrap_or_else(|_| Transform::identity().get_orientation())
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
	node: usize,
	offset: f64,
	/// Scratch the pose samples into, kept so evaluation allocates nothing.
	local: Vec<LocalTransform>,
	global: Vec<math::AffineMatrix>,
}

impl TransformTrack {
	fn decode(payload: &Value, decoding: &Decoding<'_>) -> Result<Box<dyn Track>, String> {
		only_fields(payload, &["position", "orientation", "scale", "clip", "node", "offset"])?;
		let form = decoding.form();
		let node = match (payload.get("clip"), payload.get("node")) {
			(None, None) => None,
			(Some(clip), Some(Value::String(name))) if form == Form::Track => {
				let id = clip.get("$resource").and_then(Value::as_str).ok_or_else(|| {
					"The most likely cause is that `clip` isn't a resource reference. Write it as { \"$resource\": \"<clip ID>\" }.".to_string()
				})?;
				let animation = decoding.animation(id).ok_or_else(|| {
					format!("The most likely cause is that clip '{id}' isn't loaded. Load the sequence with `LoadedSequence::load`, which loads the clips its transform tracks name.")
				})?;
				let nodes = &animation.skeleton.resource().nodes;
				let node = nodes.iter().position(|node| node.name.as_deref() == Some(name.as_str())).ok_or_else(|| {
					format!("The most likely cause is that clip '{id}''s skeleton has no node named '{name}'. Use the node's name in the source file.")
				})?;
				let offset = payload
					.get("offset")
					.map_or(Some(0.0), Value::as_f64)
					.ok_or_else(|| "The most likely cause is that `offset` isn't a number of seconds.".to_string())?;
				Some(ClipNode {
					clip: id.to_string(),
					node,
					offset,
					local: Vec::with_capacity(nodes.len()),
					global: Vec::with_capacity(nodes.len()),
				})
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
		if let Some(clip) = &mut self.node
			&& let Some(animation) = evaluation.animation(&clip.clip)
		{
			let time = (seconds + clip.offset) as f32;
			crate::animation::skeletal::sample_local_pose(animation, time, &mut clip.local);
			crate::animation::skeletal::write_global_pose(animation.skeleton.resource(), &clip.local, &mut clip.global);
			if let Some((scale, rotation, translation)) =
				clip.global[clip.node].to_scale_rotation_translation::<math::WorldSpace>()
			{
				transform = Transform::new(Point::origin() + translation, scale, rotation);
			}
		}
		if let Some(position) = &self.position {
			let [x, y, z] = position.at(seconds);
			transform.set_position(Point::new(x, y, z));
		}
		if let Some(value) = &self.orientation {
			transform.set_orientation(orientation(value.at(seconds)));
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
		Ok(Box::new(Self { sections, playing: None }))
	}

	fn stop(&mut self, evaluation: &Evaluation<'_>) {
		if let Some((_, spawn)) = self.playing.take() {
			evaluation.world().channel::<DeleteMessage>().send(DeleteMessage::new(spawn));
		}
	}
}

use serde::Deserialize as _;

impl Track for AudioTrack {
	fn evaluate(&mut self, evaluation: &Evaluation<'_>) {
		let now = evaluation.seconds();
		// A section ends at its end, and a jump or backward move leaves whatever played.
		let ended = self.playing.is_some_and(|(index, _)| {
			let section = &self.sections[index];
			section.end.is_some_and(|end| now >= end) || now < section.start || evaluation.motion() == Motion::Jump
		});
		if ended {
			self.stop(evaluation);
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
		self.stop(evaluation);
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

	fn release(&mut self, evaluation: &Evaluation<'_>) {
		self.stop(evaluation);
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
		core::messaging::channel::Channel as _,
		rendering::{Camera, ConeLight, DirectionalLight, LightColor, PointLight, SetMaterialParameter},
		sequence::kinds::{Decoding, Evaluation, Track},
	};

	/// The `CameraTrack` struct animates a camera's lens and exposure, such as a focus pull.
	pub(super) struct CameraTrack {
		fov: Option<Property<1>>,
		focus_distance: Option<Property<1>>,
		f_number: Option<Property<1>>,
		exposure: Option<Property<1>>,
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
			evaluation.world().factory::<Camera>().derive(target, camera);
		}
	}

	/// The `LightTrack` struct fades and tints a light of one kind, keeping how its intensity was authored.
	pub(super) struct LightTrack {
		shape: Shape,
		intensity: Option<Property<1>>,
		color: Option<Property<3>>,
	}

	/// The `Shape` enum names which light component a [`LightTrack`] republishes.
	#[derive(Clone, Copy)]
	enum Shape {
		Point,
		Cone,
		Directional,
	}

	impl LightTrack {
		fn decode(payload: &Value, decoding: &Decoding<'_>, shape: Shape) -> Result<Box<dyn Track>, String> {
			only_fields(payload, &["intensity", "color"])?;
			let form = decoding.form();
			Ok(Box::new(Self {
				shape,
				intensity: Property::field(payload, "intensity", form)?,
				color: Property::field(payload, "color", form)?,
			}))
		}

		pub(super) fn decode_point(payload: &Value, decoding: &Decoding<'_>) -> Result<Box<dyn Track>, String> {
			Self::decode(payload, decoding, Shape::Point)
		}

		pub(super) fn decode_cone(payload: &Value, decoding: &Decoding<'_>) -> Result<Box<dyn Track>, String> {
			Self::decode(payload, decoding, Shape::Cone)
		}

		pub(super) fn decode_directional(payload: &Value, decoding: &Decoding<'_>) -> Result<Box<dyn Track>, String> {
			Self::decode(payload, decoding, Shape::Directional)
		}
	}

	/// Publishes `light` with its color and intensity replaced as the track says, or reports why it can't.
	macro_rules! republish {
		($evaluation:expr, $target:expr, $light:ty, $seconds:expr, $track:expr) => {{
			let Some(light) = $evaluation.latest::<$light>($target) else {
				// A light that was never published has no authored intensity to keep; there's nothing to animate.
				return;
			};
			let color = $track.color.as_ref().map_or(light.color(), |color| {
				let [r, g, b] = color.at($seconds);
				LightColor::linear_srgb(r, g, b)
			});
			let intensity = $track.intensity.as_ref().map_or_else(
				|| light.intensity().clone(),
				|value| light.intensity().with_magnitude(value.at($seconds)[0]),
			);
			match light.with_emission(color, intensity) {
				Ok(light) => $evaluation.world().factory::<$light>().derive($target, light),
				Err(error) => log::warn!("A light track skipped a value the light can't take: {error}"),
			}
		}};
	}

	impl Track for LightTrack {
		fn evaluate(&mut self, evaluation: &Evaluation<'_>) {
			let Some(target) = evaluation.target() else {
				return;
			};
			let seconds = evaluation.seconds();
			match self.shape {
				Shape::Point => republish!(evaluation, target, PointLight, seconds, self),
				Shape::Cone => republish!(evaluation, target, ConeLight, seconds, self),
				Shape::Directional => republish!(evaluation, target, DirectionalLight, seconds, self),
			}
		}
	}

	/// The `MaterialParameterTrack` struct animates one dynamic material parameter of an entity, such as a screen's
	/// emission.
	pub(super) struct MaterialParameterTrack {
		name: std::borrow::Cow<'static, str>,
		value: Value4,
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
			}))
		}
	}

	impl Track for MaterialParameterTrack {
		fn evaluate(&mut self, evaluation: &Evaluation<'_>) {
			let Some(target) = evaluation.target() else {
				return;
			};
			let seconds = evaluation.seconds();
			// The four-component case reads its curve linearly: parameters aren't orientations.
			let value: resource_management::formats::bemx::Value = match &self.value {
				Value4::Float(property) => property.at(seconds)[0].into(),
				Value4::Vector2(property) => resource_management::formats::bemx::Value::Vector2(property.at(seconds)),
				Value4::Vector3(property) => resource_management::formats::bemx::Value::Vector3(property.at(seconds)),
				Value4::Vector4(property) => resource_management::formats::bemx::Value::Vector4(match property {
					Property::Curve(curve) => curve.sample_array(seconds),
					Property::Constant(value) => *value,
				}),
			};
			evaluation
				.world()
				.channel::<SetMaterialParameter>()
				.send(SetMaterialParameter::new(target, self.name.clone(), value));
		}
	}
}
