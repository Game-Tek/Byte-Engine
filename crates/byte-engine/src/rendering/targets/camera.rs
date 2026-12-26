/// The `Camera` struct provides scene-owned world-space view settings to render sinks and inspection tools.
///
/// Besides the view and exposure, it describes a thin lens: an f-number, a focus distance, and a sensor height, which
/// together set how far each depth is out of focus. See [`Self::set_f_number`].
///
/// Create one on the world with a transform. To change it later, create it again under its own handle, as a
/// [`CameraUpdate`]. Facet and serde read and write it as the
/// [`CameraUpdate` payload](/docs/reference/inspector#entities-and-messages).
#[derive(Clone, Debug, PartialEq, facet::Facet)]
#[facet(opaque, proxy = SerializableCamera)]
pub struct Camera {
	fov: Degrees,
	/// The distances in meters of the nearest and farthest surfaces the camera shows.
	near: f32,
	far: f32,
	f_number: f32,
	focus_distance: f32,
	sensor_height: f32,
	exposure: f32,
	/// How the camera adapts its exposure to the light it sees, or `None` to keep `exposure`; see
	/// [`Self::with_auto_exposure`].
	auto_exposure: Option<AutoExposure>,
	/// The detail level every mesh draws at, or `None` to select levels by distance; see [`Self::with_detail_level`].
	detail_level: Option<DetailLevel>,
}

impl Camera {
	/// Creates a camera with a world-origin position, default perspective settings, neutral exposure, and a pinhole
	/// lens that keeps every depth in focus.
	pub fn new() -> Self {
		Self {
			fov: Degrees::new(45.0),
			near: 0.1,
			far: 100.0,
			f_number: f32::INFINITY,
			focus_distance: 10.0,
			sensor_height: 0.024,
			exposure: 0.0,
			auto_exposure: None,
			detail_level: None,
		}
	}

	/// Returns the camera's vertical field of view.
	pub fn vertical_fov(&self) -> Degrees {
		self.fov
	}

	/// Returns the distance in meters of the nearest surface the camera shows. See [`Self::set_clip_planes`].
	pub fn near(&self) -> f32 {
		self.near
	}

	/// Returns the distance in meters of the farthest surface the camera shows. See [`Self::set_clip_planes`].
	pub fn far(&self) -> f32 {
		self.far
	}

	/// Sets the clip planes. See [`Self::set_clip_planes`].
	pub fn with_clip_planes(mut self, near: f32, far: f32) -> Self {
		self.set_clip_planes(near, far);
		self
	}

	/// Sets the distances in meters, along the view direction, of the nearest and farthest surfaces the camera
	/// shows. Anything closer than `near` or beyond `far` is cut away. The defaults are `0.1` and `100.0`.
	///
	/// Shadow cascades and depth of field spread over this range, so keep `far` no larger than the scene needs.
	pub fn set_clip_planes(&mut self, near: f32, far: f32) {
		const MIN_CLIP: f32 = 1e-6;
		const MAX_NEAR: f32 = 1e15;
		const MAX_FAR: f32 = 1e16;
		let near = if near.is_finite() && near > 0.0 {
			near.clamp(MIN_CLIP, MAX_NEAR)
		} else {
			0.1
		};
		let far = if far.is_finite() && far > near {
			far.min(MAX_FAR)
		} else {
			(near * 2.0).max(near + 0.1).min(MAX_FAR)
		};
		self.near = near;
		self.far = far;
	}

	/// Returns the lens f-number. See [`Self::set_f_number`].
	pub fn f_number(&self) -> f32 {
		self.f_number
	}

	/// Sets the lens f-number. See [`Self::set_f_number`].
	pub fn with_f_number(mut self, f_number: f32) -> Self {
		self.set_f_number(f_number);
		self
	}

	/// Sets the lens f-number: the focal length divided by the aperture's diameter.
	///
	/// Lower numbers open the aperture and blur what lies away from the [focus distance](Self::set_focus_distance)
	/// more: `1.8` gives a portrait lens's shallow focus, `8.0` keeps most of a scene sharp, and `f32::INFINITY`, the
	/// default, is a pinhole that keeps every depth in focus. Numbers below about `0.7` have no real lens, but they
	/// give a scene the shallow focus of a miniature. The depth-of-field pass, installed with
	/// `crate::application::graphics::GraphicsApplication::setup_depth_of_field_render_pass`, reads it.
	pub fn set_f_number(&mut self, f_number: f32) {
		self.f_number = if !f_number.is_nan() && f_number > 0.0 {
			f_number
		} else {
			f32::INFINITY
		};
	}

	/// Returns the distance in meters that is in focus. See [`Self::set_focus_distance`].
	pub fn focus_distance(&self) -> f32 {
		self.focus_distance
	}

	/// Sets the distance in meters that is in focus. See [`Self::set_focus_distance`].
	pub fn with_focus_distance(mut self, meters: f32) -> Self {
		self.set_focus_distance(meters);
		self
	}

	/// Sets the distance in meters, along the view direction, at which surfaces are in focus. Surfaces nearer or
	/// farther blur by how open the [f-number](Self::set_f_number) is. The default is `10.0`.
	pub fn set_focus_distance(&mut self, meters: f32) {
		self.focus_distance = if meters.is_finite() && meters > 0.0 {
			meters.max(1e-6)
		} else {
			10.0
		};
	}

	/// Returns the sensor height in meters. See [`Self::set_sensor_height`].
	pub fn sensor_height(&self) -> f32 {
		self.sensor_height
	}

	/// Sets the sensor height in meters. See [`Self::set_sensor_height`].
	pub fn with_sensor_height(mut self, meters: f32) -> Self {
		self.set_sensor_height(meters);
		self
	}

	/// Sets the height in meters of the sensor the lens projects onto. With the field of view it sets the focal
	/// length, so at the same field of view and f-number a larger sensor blurs more. The default, `0.024`, is a full
	/// frame sensor's height.
	pub fn set_sensor_height(&mut self, meters: f32) {
		self.sensor_height = if meters.is_finite() && meters > 0.0 {
			meters.max(1e-6)
		} else {
			0.024
		};
	}

	/// Sets the vertical field of view used by perspective rendering.
	pub fn with_fov(mut self, fov: Degrees) -> Self {
		self.set_fov(fov);
		self
	}

	/// Sets the vertical field of view used by perspective rendering.
	pub fn set_fov(&mut self, fov: Degrees) {
		let value = fov.value();
		let clamped = if value.is_finite() {
			value.clamp(0.001, 179.999)
		} else {
			45.0
		};
		self.fov = Degrees::new(clamped);
	}

	/// Returns the camera exposure in stops. See [`Self::set_exposure`].
	pub fn exposure(&self) -> f32 {
		self.exposure
	}

	/// Returns the linear factor that the camera exposure applies to scene light, `2^exposure`.
	pub fn exposure_scale(&self) -> f32 {
		self.exposure.exp2()
	}

	/// Sets the camera exposure in stops. See [`Self::set_exposure`].
	pub fn with_exposure(mut self, stops: f32) -> Self {
		self.set_exposure(stops);
		self
	}

	/// Sets how much the camera brightens or darkens scene light before it is mapped to the display.
	///
	/// Each stop doubles or halves the light: `0.0` shows scene values unchanged, `-1.0` halves them, and `1.0`
	/// doubles them. Scenes lit with real-world values need a matching photographic exposure: a camera at EV100 `e`
	/// uses `-(e + log2(1.2))` stops, so a sunny day at EV100 15 is about `-15.26`.
	///
	/// The PBR visibility pipeline, set up by
	/// `crate::application::graphics::GraphicsApplication::setup_pbr_visibility_shading_render_pipeline`, and the atmosphere sky apply it
	/// as they write scene light. Storing light already exposed keeps real-world intensities within the half-float
	/// range of the scene color target. Scenes drawn with other pipelines ignore it.
	pub fn set_exposure(&mut self, stops: f32) {
		self.exposure = if stops.is_finite() {
			stops.clamp(-64.0, 64.0)
		} else {
			0.0
		};
	}

	/// Returns how the camera adapts its exposure, or `None` while it keeps its own. See [`Self::with_auto_exposure`].
	pub fn auto_exposure(&self) -> Option<AutoExposure> {
		self.auto_exposure
	}

	/// Adapts the camera's exposure to the light it sees with `auto_exposure`, or keeps [`Self::exposure`] for
	/// `None`. See [`Self::set_auto_exposure`].
	pub fn with_auto_exposure(mut self, auto_exposure: Option<AutoExposure>) -> Self {
		self.set_auto_exposure(auto_exposure);
		self
	}

	/// Makes the camera meter the light it sees and adapt its exposure to it over time, the way an eye adapts, or keeps
	/// its own exposure for `None`, the default.
	///
	/// While it adapts, the metered exposure replaces [`Self::exposure`], which applies again for the first few frames
	/// the camera is shown and whenever metering stops. The meter is a render pass: install it once with
	/// `crate::application::graphics::GraphicsApplication::setup_auto_exposure_render_pass`, and it meters every sink
	/// whose camera sets this. Without it, the camera keeps its own exposure. See
	/// [Auto exposure](/docs/reference/rendering#auto-exposure).
	///
	/// # Panics
	///
	/// Panics when `auto_exposure` breaks a rule [`AutoExposure::validate`] checks.
	pub fn set_auto_exposure(&mut self, auto_exposure: Option<AutoExposure>) {
		if let Some(Err(error)) = auto_exposure.as_ref().map(AutoExposure::validate) {
			panic!("{error}");
		}
		self.auto_exposure = auto_exposure;
	}

	/// Returns the detail level the camera draws meshes at, or `None` while it selects them by distance. See
	/// [`Self::with_detail_level`].
	pub fn detail_level(&self) -> Option<DetailLevel> {
		self.detail_level
	}

	/// Draws every mesh at detail `level` whatever its distance, or by distance again for `None`, such as to inspect a
	/// mesh's levels or its impostor in a preview. It applies while the camera shows the first sink of its scene,
	/// whose view selects levels, and takes precedence over the `render.lod.force` runtime setting. See
	/// [detail level rules](/docs/reference/rendering/visibility#detail-levels).
	pub fn with_detail_level(mut self, level: Option<DetailLevel>) -> Self {
		self.detail_level = level;
		self
	}
}

impl Default for Camera {
	fn default() -> Self {
		Self::new()
	}
}

/// The `AutoExposure` struct says how a camera adapts its exposure to the light it sees: the range it may move
/// through, which part of the picture it meters, and how fast it follows.
///
/// Give it to a camera with [`Camera::with_auto_exposure`]. Every EV100 is the exposure value at ISO 100: a camera at
/// EV100 `e` takes `-(e + log2(1.2))` stops, as [`Camera::set_exposure`] describes. A moonlit night is about EV100 -2,
/// an interior 5 to 8, and a sunny day 15.
#[derive(Clone, Copy, Debug, PartialEq, facet::Facet, serde::Deserialize, serde::Serialize)]
#[facet(deny_unknown_fields)]
#[serde(deny_unknown_fields, default)]
pub struct AutoExposure {
	/// The darkest scene, in EV100, the camera adapts to. Darker scenes show darker than mid grey.
	#[facet(default = -10.0f32)]
	pub min_ev100: f32,
	/// The brightest scene, in EV100, the camera adapts to. Brighter scenes show brighter than mid grey.
	#[facet(default = 20.0f32)]
	pub max_ev100: f32,
	/// The EV100 at the lower edge of the meter's histogram. Darker samples count as this dark.
	#[facet(default = -10.0f32)]
	pub histogram_min_ev100: f32,
	/// The EV100 at the upper edge of the meter's histogram. Brighter samples count as this bright.
	#[facet(default = 20.0f32)]
	pub histogram_max_ev100: f32,
	/// The percentage of the darkest samples the meter leaves out, so black corners and shadows don't brighten the
	/// picture.
	#[facet(default = 10.0f32)]
	pub low_percent: f32,
	/// The percentage, from the darkest, at which the meter stops counting samples, so a small bright light such as
	/// the sun doesn't darken the picture.
	#[facet(default = 90.0f32)]
	pub high_percent: f32,
	/// How fast, per second, the exposure follows a brighter scene. Higher is faster; 0 holds it.
	#[facet(default = 3.0f32)]
	pub speed_up: f32,
	/// How fast, per second, the exposure follows a darker scene. Eyes adapt to dark more slowly than to light.
	#[facet(default = 1.0f32)]
	pub speed_down: f32,
	/// Stops added to the metered exposure. `1` shows the scene twice as bright.
	#[facet(default)]
	pub compensation: f32,
}

impl Default for AutoExposure {
	/// Unreal Engine's eye adaptation defaults: the full range from starlight to direct sun, the middle 80 % of the
	/// samples, and faster adaptation to light than to dark.
	fn default() -> Self {
		Self {
			min_ev100: -10.0,
			max_ev100: 20.0,
			histogram_min_ev100: -10.0,
			histogram_max_ev100: 20.0,
			low_percent: 10.0,
			high_percent: 90.0,
			speed_up: 3.0,
			speed_down: 1.0,
			compensation: 0.0,
		}
	}
}

impl AutoExposure {
	/// Checks the settings against the rules the meter needs, and returns the error to report for the first one
	/// broken.
	pub fn validate(&self) -> Result<(), String> {
		let values = [
			self.min_ev100,
			self.max_ev100,
			self.histogram_min_ev100,
			self.histogram_max_ev100,
			self.low_percent,
			self.high_percent,
			self.speed_up,
			self.speed_down,
			self.compensation,
		];
		let checks: [(&str, bool, &str); 5] = [
			(
				"values",
				values.iter().all(|value| value.is_finite()),
				"finite numbers in every field",
			),
			(
				"EV100 limits",
				self.min_ev100 <= self.max_ev100,
				"a min_ev100 at or below max_ev100",
			),
			(
				"histogram range",
				self.histogram_min_ev100 < self.histogram_max_ev100,
				"a histogram_min_ev100 below histogram_max_ev100",
			),
			(
				"percentiles",
				0.0 <= self.low_percent && self.low_percent < self.high_percent && self.high_percent <= 100.0,
				"a low_percent below high_percent, both within 0 to 100",
			),
			(
				"speeds",
				self.speed_up >= 0.0 && self.speed_down >= 0.0,
				"speed_up and speed_down of 0 or more",
			),
		];
		match checks.into_iter().find(|(_, valid, _)| !valid) {
			Some((name, _, fix)) => Err(format!(
				"Auto exposure {name} are invalid in {self:?}. The most likely cause is a setting outside the range the meter defines. Set AutoExposure to {fix}."
			)),
			None => Ok(()),
		}
	}
}

use math::Degrees;

use crate::core::factory::CreateMessage;

/// The `DetailLevel` enum names what a camera draws of every mesh whatever its distance, so a tool can inspect one level
/// at a time. Set it with [`Camera::with_detail_level`]. See
/// [detail level rules](/docs/reference/rendering/visibility#detail-levels).
#[derive(Clone, Copy, Debug, PartialEq, Eq, facet::Facet, serde::Deserialize, serde::Serialize)]
#[facet(rename_all = "snake_case")]
#[serde(rename_all = "snake_case")]
#[repr(u8)]
pub enum DetailLevel {
	/// This level, from 0, full detail, or a primitive's coarsest when it has fewer.
	Level(u32),
	/// The primitives that take over from others of their mesh at a distance, such as an impostor or a billboard, in
	/// place of those others. A mesh without any draws its coarsest level.
	Takeover,
}

/// The `CameraUpdate` type replaces a camera's settings: a camera created again under the handle of the camera it
/// replaces. The inspector posts it as `CameraUpdate`.
pub type CameraUpdate = CreateMessage<Camera>;

/// The `SerializableCamera` struct is the checked reflection boundary of [`Camera`], in the `CameraUpdate` payload's
/// shape.
///
/// A missing field takes a new camera's value, so a payload names only what it changes, and a null `f_number` is a
/// pinhole, since JSON has no infinity.
#[derive(facet::Facet, serde::Deserialize, serde::Serialize)]
#[facet(deny_unknown_fields)]
#[serde(deny_unknown_fields, default)]
pub(crate) struct SerializableCamera {
	#[facet(default = 45.0f32)]
	fov: f32,
	#[facet(default = 0.1f32)]
	near: f32,
	#[facet(default = 100.0f32)]
	far: f32,
	#[facet(default)]
	f_number: Option<f32>,
	#[facet(default = 10.0f32)]
	focus_distance: f32,
	#[facet(default = 0.024f32)]
	sensor_height: f32,
	#[facet(default)]
	exposure: f32,
	#[facet(default)]
	auto_exposure: Option<AutoExposure>,
	#[facet(default)]
	detail_level: Option<DetailLevel>,
}

impl Default for SerializableCamera {
	/// A new camera's payload, which every missing field takes its value from.
	fn default() -> Self {
		Self::from(&Camera::new())
	}
}

impl TryFrom<SerializableCamera> for Camera {
	type Error = String;

	/// Checks every field against the camera's rules before building it, so a payload never reaches the setters'
	/// assertions.
	fn try_from(value: SerializableCamera) -> Result<Self, Self::Error> {
		let invalid = |field: &str, rule: &str| {
			format!("Camera payload is invalid. The most likely cause is that `{field}` is outside its range. Send {rule}.")
		};
		let positive = |number: f32| number > 0.0 && number.is_finite();
		if !(value.fov > 0.0 && value.fov < 180.0) {
			return Err(invalid("fov", "a vertical field of view in degrees above 0 and below 180"));
		}
		if !(positive(value.near) && positive(value.far) && value.near < value.far) {
			return Err(invalid(
				"near` or `far",
				"a near plane above 0 and below a finite far plane, in meters",
			));
		}
		if value.f_number.is_some_and(|f_number| !positive(f_number)) {
			return Err(invalid("f_number", "an f-number above 0, or null for a pinhole"));
		}
		if !positive(value.focus_distance) {
			return Err(invalid("focus_distance", "a distance in meters above 0"));
		}
		if !positive(value.sensor_height) {
			return Err(invalid("sensor_height", "a height in meters above 0"));
		}
		if !(value.exposure.is_finite() && value.exposure.abs() <= 64.0) {
			return Err(invalid("exposure", "a number of stops within ±64"));
		}
		if let Some(auto_exposure) = &value.auto_exposure {
			auto_exposure.validate()?;
		}
		Ok(Camera {
			fov: Degrees::new(value.fov),
			near: value.near,
			far: value.far,
			f_number: value.f_number.unwrap_or(f32::INFINITY),
			focus_distance: value.focus_distance,
			sensor_height: value.sensor_height,
			exposure: value.exposure,
			auto_exposure: value.auto_exposure,
			detail_level: value.detail_level,
		})
	}
}

impl From<&Camera> for SerializableCamera {
	fn from(camera: &Camera) -> Self {
		Self {
			fov: camera.fov.value(),
			near: camera.near,
			far: camera.far,
			f_number: camera.f_number.is_finite().then_some(camera.f_number),
			focus_distance: camera.focus_distance,
			sensor_height: camera.sensor_height,
			exposure: camera.exposure,
			auto_exposure: camera.auto_exposure,
			detail_level: camera.detail_level,
		}
	}
}

impl serde::Serialize for Camera {
	fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
		SerializableCamera::from(self).serialize(serializer)
	}
}

impl<'de> serde::Deserialize<'de> for Camera {
	fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
		Camera::try_from(SerializableCamera::deserialize(deserializer)?).map_err(serde::de::Error::custom)
	}
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn a_camera_payload_round_trips_and_names_only_what_it_changes() {
		let camera = Camera::new()
			.with_f_number(1.8)
			.with_exposure(-2.0)
			.with_auto_exposure(Some(AutoExposure {
				compensation: 0.5,
				..Default::default()
			}))
			.with_clip_planes(0.5, 300.0)
			.with_detail_level(Some(DetailLevel::Level(2)));
		let json = serde_json::to_value(&camera).unwrap();
		assert_eq!(json["f_number"], 1.8f32);
		assert_eq!(json["detail_level"], serde_json::json!({ "level": 2 }));
		assert_eq!(serde_json::from_value::<Camera>(json).unwrap(), camera);

		// A missing field keeps a new camera's value, and null is a pinhole.
		let camera: Camera = serde_json::from_str(r#"{ "fov": 60, "f_number": null }"#).unwrap();
		assert_eq!(camera.vertical_fov(), Degrees::new(60.0));
		assert_eq!(camera.f_number(), f32::INFINITY);
		assert_eq!((camera.near(), camera.far()), (0.1, 100.0));
		assert!(serde_json::to_value(&camera).unwrap()["f_number"].is_null());
		assert_eq!(camera.auto_exposure(), None);

		let camera: Camera = serde_json::from_str(r#"{ "detail_level": "takeover" }"#).unwrap();
		assert_eq!(camera.detail_level(), Some(DetailLevel::Takeover));

		// An auto exposure object names only what it changes too.
		let camera: Camera = serde_json::from_str(r#"{ "auto_exposure": { "speed_up": 5 } }"#).unwrap();
		assert_eq!(
			camera.auto_exposure(),
			Some(AutoExposure {
				speed_up: 5.0,
				..Default::default()
			})
		);
	}

	#[test]
	fn a_camera_payload_outside_the_camera_rules_is_rejected() {
		for payload in [
			r#"{ "fov": 0 }"#,
			r#"{ "fov": 180 }"#,
			r#"{ "near": 0 }"#,
			r#"{ "near": 5, "far": 5 }"#,
			r#"{ "f_number": 0 }"#,
			r#"{ "focus_distance": -1 }"#,
			r#"{ "sensor_height": 0 }"#,
			r#"{ "exposure": 65 }"#,
			r#"{ "auto_exposure": { "low_percent": 90, "high_percent": 10 } }"#,
			r#"{ "auto_exposure": { "min_ev100": 5, "max_ev100": 2 } }"#,
			r#"{ "auto_exposure": { "speed_down": -1 } }"#,
			r#"{ "auto_exposure": { "key": 1 } }"#,
			r#"{ "aspect_ratio": 1.5 }"#,
		] {
			assert!(serde_json::from_str::<Camera>(payload).is_err(), "{payload}");
		}
	}

	#[test]
	fn camera_setters_sanitize_degenerate_and_non_finite_values() {
		let camera = Camera::new()
			.with_fov(Degrees::new(0.0))
			.with_clip_planes(-1.0, f32::NAN)
			.with_f_number(-2.0)
			.with_focus_distance(0.0)
			.with_sensor_height(f32::NAN)
			.with_exposure(f32::INFINITY);

		assert!(camera.vertical_fov().value() > 0.0 && camera.vertical_fov().value() < 180.0);
		assert!(camera.near() > 0.0 && camera.far() > camera.near() && camera.far().is_finite());
		assert_eq!(camera.f_number(), f32::INFINITY);
		assert!(camera.focus_distance() > 0.0 && camera.focus_distance().is_finite());
		assert!(camera.sensor_height() > 0.0 && camera.sensor_height().is_finite());
		assert!(camera.exposure().is_finite() && camera.exposure().abs() <= 64.0);

		let inverted = Camera::new()
			.with_fov(Degrees::new(180.0))
			.with_clip_planes(50.0, 10.0)
			.with_exposure(-1000.0);
		assert!(inverted.vertical_fov().value() < 180.0);
		assert!(inverted.far() > inverted.near());
		assert_eq!(inverted.exposure(), -64.0);
	}
}
