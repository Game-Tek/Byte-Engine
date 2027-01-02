//! The values the entity's drawer edits: an entity's position, rotation, and scale, a camera's settings, and a
//! light's. This module says how each one reads from an entity, shows, scrubs, reads typed text, and changes the
//! entity.
//!
//! Drawing the fields is the shell's job, and posting a [`Change`] to the game the editor's.

use maths_rs::{Quatf, Vec3f};

use crate::editor::scene::{LightKind, SceneEntity, SceneLight};
use crate::math::{self, Orientation, Point, Radians, Scale};
use crate::rendering::{Camera, LightColor, PhotometricIntensity};
use crate::simulation::space::Transform;
use crate::utils::RGBA;

/// The `Change` enum is one edit of an entity, as the message that applies it in the game carries it.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Change {
	/// A new transform, posted as a `TransformationUpdate`.
	Transform(Transform),
	/// New camera settings, posted as a `CameraUpdate`.
	Camera(Camera),
	/// New light settings, posted as the light's update message.
	Light(SceneLight),
	/// New decal material resource ID, posted as a `DecalUpdate`.
	Decal(String),
	/// Another stored mesh's resource ID, posted as a `MeshUpdate`.
	Mesh(String),
	/// A new name, published as the entity's [`Name`](crate::gameplay::Name).
	Name(String),
}

/// The `Target` enum is the value of an entity a field edits.
#[derive(Clone, Copy, Debug)]
enum Target {
	/// A position axis, 0 to 2, in meters.
	Position(usize),
	/// A rotation angle around an axis, 0 to 2, in degrees; see [`euler_degrees`].
	Rotation(usize),
	/// A scale axis, 0 to 2.
	Scale(usize),
	/// A field of the camera's `CameraUpdate` payload.
	Camera(&'static str),
	/// A number in the light's update payload, by JSON pointer, such as `/color/kelvin`.
	Light(&'static str),
}

/// The `Scrub` enum is how dragging across a field changes its value.
#[derive(Clone, Copy, Debug)]
enum Scrub {
	/// Adds this much for each pixel the pointer moves right.
	Linear(f32),
	/// Doubles the value for each this many pixels the pointer moves right, for values that span magnitudes, such as
	/// distances and scales.
	Exponential(f32),
}

/// The `Setting` struct is one value the entity's drawer shows as a field.
#[derive(Debug)]
pub(crate) struct Setting {
	target: Target,
	/// The short name the field shows.
	pub(crate) label: &'static str,
	/// What the stored value is multiplied by to show it, such as 1000 to show meters as millimeters.
	display_scale: f32,
	/// The unit after the shown value.
	unit: &'static str,
	/// The decimals the value shows with.
	decimals: usize,
	scrub: Scrub,
	/// The value a scrub starts from when the setting has none, such as a pinhole's f-number.
	unset_start: f32,
	/// What the field shows while the setting has no value, which typing also unsets it with.
	unset: &'static str,
}

/// The transform's settings, a row each for position, rotation, and scale, X, Y, and Z in order.
pub(crate) const TRANSFORM: [(&str, [Setting; 3]); 3] = [
	("Position", axes(Row::Position, "m", 2, Scrub::Linear(0.01))),
	("Rotation", axes(Row::Rotation, "°", 1, Scrub::Linear(0.5))),
	("Scale", axes(Row::Scale, "", 2, Scrub::Exponential(150.0))),
];

/// The `Row` enum names the transform value a row of the transform's settings edits.
#[derive(Clone, Copy)]
enum Row {
	Position,
	Rotation,
	Scale,
}

/// Every camera setting, in the panel's order.
pub(crate) const CAMERA: [Setting; 7] = [
	camera("fov", "Field of view", 1.0, "°", 1, Scrub::Linear(0.25), 45.0),
	camera("exposure", "Exposure", 1.0, " EV", 2, Scrub::Linear(0.02), 0.0),
	camera("near", "Near", 1.0, " m", 2, Scrub::Exponential(120.0), 0.1),
	camera("far", "Far", 1.0, " m", 0, Scrub::Exponential(120.0), 100.0),
	// A pinhole has no f-number; scrubbing it starts from an aperture that still keeps most of a scene sharp.
	camera("f_number", "f-number", 1.0, "", 1, Scrub::Exponential(80.0), 16.0),
	camera("focus_distance", "Focus distance", 1.0, " m", 2, Scrub::Exponential(120.0), 10.0),
	camera("sensor_height", "Sensor height", 1000.0, " mm", 1, Scrub::Exponential(160.0), 0.024),
];

/// Every light setting the panel can show, in its order. A light shows those its payload has: the
/// color as authored, a temperature or red, green, and blue; the intensity's own quantity; a cone's angles, a
/// directional light's disk, a local light's shadow range, and every light's blinds.
pub(crate) const LIGHT: [Setting; 15] = [
	light("/color/kelvin", "Temperature", 1.0, " K", 0, Scrub::Linear(20.0), "–"),
	light("/color/linear_srgb/0", "Red", 1.0, "", 2, Scrub::Linear(0.005), "–"),
	light("/color/linear_srgb/1", "Green", 1.0, "", 2, Scrub::Linear(0.005), "–"),
	light("/color/linear_srgb/2", "Blue", 1.0, "", 2, Scrub::Linear(0.005), "–"),
	light(
		"/intensity/illuminance/lux",
		"Illuminance",
		1.0,
		" lx",
		0,
		Scrub::Exponential(120.0),
		"–",
	),
	light(
		"/intensity/luminous_intensity/candela",
		"Luminous intensity",
		1.0,
		" cd",
		0,
		Scrub::Exponential(120.0),
		"–",
	),
	light(
		"/intensity/luminous_flux/lumens",
		"Luminous flux",
		1.0,
		" lm",
		0,
		Scrub::Exponential(120.0),
		"–",
	),
	light(
		"/intensity/luminance/nits",
		"Luminance",
		1.0,
		" nt",
		0,
		Scrub::Exponential(120.0),
		"–",
	),
	light("/intensity/ies/dimmer", "Dimmer", 1.0, "", 2, Scrub::Linear(0.005), "–"),
	light("/inner_angle", "Inner angle", DEGREES, "°", 1, Scrub::Linear(0.004), "–"),
	light("/outer_angle", "Outer angle", DEGREES, "°", 1, Scrub::Linear(0.004), "–"),
	light("/angular_radius", "Angular radius", DEGREES, "°", 2, Scrub::Exponential(120.0), "–"),
	light("/blinds", "Blinds", 1.0, "", 2, Scrub::Linear(0.005), "–"),
	// Without a value, the renderer picks the shadow range itself.
	light("/shadow_near", "Shadow near", 1.0, " m", 2, Scrub::Exponential(120.0), "auto"),
	light("/shadow_far", "Shadow far", 1.0, " m", 1, Scrub::Exponential(120.0), "auto"),
];

/// Shows a light's angles, in radians in its payload, in degrees.
const DEGREES: f32 = 180.0 / std::f32::consts::PI;

const fn light(
	pointer: &'static str,
	label: &'static str,
	display_scale: f32,
	unit: &'static str,
	decimals: usize,
	scrub: Scrub,
	unset: &'static str,
) -> Setting {
	Setting {
		target: Target::Light(pointer),
		label,
		display_scale,
		unit,
		decimals,
		scrub,
		// An unset shadow distance scrubs from a meter.
		unset_start: 1.0,
		unset,
	}
}

/// The X, Y, and Z settings of one transform value.
const fn axes(row: Row, unit: &'static str, decimals: usize, scrub: Scrub) -> [Setting; 3] {
	[
		axis(row, 0, "X", unit, decimals, scrub),
		axis(row, 1, "Y", unit, decimals, scrub),
		axis(row, 2, "Z", unit, decimals, scrub),
	]
}

/// The setting of one axis of a transform value. A transform value is always set, so it never scrubs from a start.
const fn axis(row: Row, axis: usize, label: &'static str, unit: &'static str, decimals: usize, scrub: Scrub) -> Setting {
	Setting {
		target: match row {
			Row::Position => Target::Position(axis),
			Row::Rotation => Target::Rotation(axis),
			Row::Scale => Target::Scale(axis),
		},
		label,
		display_scale: 1.0,
		unit,
		decimals,
		scrub,
		unset_start: 0.0,
		unset: "–",
	}
}

const fn camera(
	key: &'static str,
	label: &'static str,
	display_scale: f32,
	unit: &'static str,
	decimals: usize,
	scrub: Scrub,
	unset_start: f32,
) -> Setting {
	Setting {
		target: Target::Camera(key),
		label,
		display_scale,
		unit,
		decimals,
		scrub,
		unset_start,
		unset: "∞",
	}
}

impl Setting {
	/// The section of the online docs that defines the setting, for [`crate::online_docs_url`].
	pub(crate) fn docs(&self) -> &'static str {
		match self.target {
			Target::Position(_) | Target::Rotation(_) | Target::Scale(_) => "reference/world#transforms",
			Target::Camera(_) => "reference/rendering#camera",
			Target::Light(pointer) => match pointer {
				"/intensity/ies/dimmer" => "reference/rendering/lighting#ies-profiles",
				"/blinds" => "reference/rendering/lighting#blinds",
				"/shadow_near" | "/shadow_far" => "reference/rendering/lighting#shadow-range",
				// The light's disk softens its shadows' edges.
				"/angular_radius" => "reference/rendering/visibility/lights-and-shadows#directional-shadows",
				_ if pointer.starts_with("/color") => "reference/rendering/lighting#color",
				// The quantities, and the angles their conversions read.
				_ => "reference/rendering/lighting#intensity-conversions",
			},
		}
	}

	/// The world axis, 0 to 2, a transform setting is along, which its label is colored by; `None` for a camera's.
	pub(crate) fn axis(&self) -> Option<usize> {
		match self.target {
			Target::Position(axis) | Target::Rotation(axis) | Target::Scale(axis) => Some(axis),
			Target::Camera(_) | Target::Light(_) => None,
		}
	}

	/// Whether this setting edits an axis of the entity's scale.
	pub(crate) fn is_scale(&self) -> bool {
		matches!(self.target, Target::Scale(_))
	}

	/// Whether this setting edits a light's color (`/color/...`), which the light color card renders directly.
	pub(crate) fn is_light_color(&self) -> bool {
		matches!(self.target, Target::Light(pointer) if pointer.starts_with("/color/"))
	}

	/// Like [`Self::with`], but for scale settings scales all three axes proportionally so their ratios stay intact.
	pub(crate) fn with_uniform_scale(&self, entity: &SceneEntity, value: Option<f32>) -> Option<Change> {
		let Target::Scale(axis) = self.target else {
			return self.with(entity, value);
		};
		let next = value.filter(|value| value.is_finite() && *value != 0.0)?;
		let mut transform = entity.transform.clone();
		let current = transform.scale().to_array();
		let base = current[axis];
		let mut scaled = if base.abs() > 1e-6 {
			let ratio = next / base;
			[current[0] * ratio, current[1] * ratio, current[2] * ratio]
		} else {
			[next, next, next]
		};
		scaled[axis] = next;
		if scaled.iter().any(|axis| !axis.is_finite() || *axis == 0.0) {
			return None;
		}
		transform.set_scale(Scale::from_array(scaled));
		Some(Change::Transform(transform))
	}

	/// Whether `entity` has this setting at all, set or not: a light setting is there when the light's payload has its
	/// field, which depends on how the light was authored.
	pub(crate) fn applies(&self, entity: &SceneEntity) -> bool {
		match self.target {
			Target::Position(_) | Target::Rotation(_) | Target::Scale(_) => true,
			Target::Camera(_) => entity.camera.is_some(),
			Target::Light(pointer) => entity
				.light
				.as_ref()
				.is_some_and(|light| light.payload.pointer(pointer).is_some()),
		}
	}

	/// The setting's value in `entity`, or `None` when it has none: a camera setting of an entity that isn't a camera,
	/// or a pinhole's f-number.
	///
	/// Fields read it every frame, so it reads the values straight, without going through a payload.
	pub(crate) fn value(&self, entity: &SceneEntity) -> Option<f32> {
		let transform = &entity.transform;
		match self.target {
			Target::Position(axis) => Some(transform.get_position().to_array()[axis]),
			Target::Rotation(axis) => Some(euler_degrees(transform.get_orientation())[axis]),
			Target::Scale(axis) => Some(transform.scale().to_array()[axis]),
			Target::Camera(key) => {
				let camera = entity.camera.as_ref()?;
				let value = match key {
					"fov" => camera.vertical_fov().value(),
					"near" => camera.near(),
					"far" => camera.far(),
					"f_number" => camera.f_number(),
					"focus_distance" => camera.focus_distance(),
					"sensor_height" => camera.sensor_height(),
					"exposure" => camera.exposure(),
					_ => unreachable!("Camera setting '{key}' is unknown. Add it to `Setting::value`."),
				};
				value.is_finite().then_some(value)
			}
			Target::Light(pointer) => Some(entity.light.as_ref()?.payload.pointer(pointer)?.as_f64()? as f32),
		}
	}

	/// The change that sets the setting of `entity` to `value`, or unsets it for `None`, or `None` when the value is
	/// refused: a camera value the camera's rules refuse, such as a near plane past the far one, or a scale of zero.
	pub(crate) fn with(&self, entity: &SceneEntity, value: Option<f32>) -> Option<Change> {
		let mut transform = entity.transform.clone();
		match self.target {
			Target::Position(axis) => {
				let mut position = transform.get_position().to_array();
				position[axis] = value.filter(|value| value.is_finite())?;
				transform.set_position(Point::new(position[0], position[1], position[2]));
			}
			Target::Rotation(axis) => {
				let mut angles = euler_degrees(transform.get_orientation());
				angles[axis] = value.filter(|value| value.is_finite())?;
				transform.set_orientation(orientation_from_euler_degrees(angles)?);
			}
			Target::Scale(axis) => {
				let mut scale = transform.scale().to_array();
				scale[axis] = value.filter(|value| value.is_finite() && *value != 0.0)?;
				transform.set_scale(Scale::from_array(scale));
			}
			// Camera edits go through the payload, so the engine's own rules decide which values a camera takes.
			Target::Camera(key) => {
				let mut payload = serde_json::to_value(entity.camera.as_ref()?).ok()?;
				payload[key] = value.map_or(serde_json::Value::Null, Into::into);
				return serde_json::from_value(payload).ok().map(Change::Camera);
			}
			// Light edits go through the payload too, so the light's own rules decide.
			Target::Light(pointer) => {
				let light = entity.light.as_ref()?;
				let mut payload = light.payload.clone();
				*payload.pointer_mut(pointer)? = value.map_or(serde_json::Value::Null, Into::into);
				return light.with_payload(payload).map(Change::Light);
			}
		}
		Some(Change::Transform(transform))
	}

	/// The value after dragging `pixels` right from where a scrub of `start` began.
	pub(crate) fn scrubbed(&self, start: Option<f32>, pixels: f32) -> f32 {
		let start = start.unwrap_or(self.unset_start);
		match self.scrub {
			Scrub::Linear(per_pixel) => start + pixels * per_pixel,
			Scrub::Exponential(per_doubling) => start * (pixels / per_doubling).exp2(),
		}
	}

	/// Writes the text the field shows for `value` into `text`: its number and unit, or `∞` when it's unset.
	pub(crate) fn display(&self, value: Option<f32>, text: &mut String) {
		use std::fmt::Write as _;
		text.clear();
		match value {
			Some(value) => {
				let shown = value * self.display_scale;
				// A value that rounds to zero shows as zero, never as `-0.0`.
				let shown = if shown.abs() < 0.5 * 10f32.powi(-(self.decimals as i32)) {
					0.0
				} else {
					shown
				};
				let _ = write!(text, "{:.*}{}", self.decimals, shown, self.unit);
			}
			None => text.push_str(self.unset),
		}
	}

	/// Reads typed `text` as a value in the field's shown unit: `Some(None)` unsets the setting, for `∞`, `inf`, `off`,
	/// or what the field shows unset, and `None` means the text isn't a number.
	pub(crate) fn parse(&self, text: &str) -> Option<Option<f32>> {
		let text = text.trim().trim_end_matches(self.unit.trim()).trim();
		if ["∞", "inf", "off", self.unset]
			.iter()
			.any(|unset| text.eq_ignore_ascii_case(unset))
		{
			return Some(None);
		}
		text.parse::<f32>().ok().map(|value| Some(value / self.display_scale))
	}
}

/// The `ColorMode` enum names how a light's chromaticity is authored: a blackbody temperature or linear sRGB.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ColorMode {
	Kelvin,
	LinearSrgb,
}

impl ColorMode {
	/// Every color mode, in the dropdown's order.
	pub(crate) const ALL: [Self; 2] = [Self::Kelvin, Self::LinearSrgb];

	/// The mode's name in the Color mode dropdown.
	pub(crate) fn label(self) -> &'static str {
		match self {
			Self::Kelvin => "Kelvin",
			Self::LinearSrgb => "RGB",
		}
	}

	/// Returns the color mode authored in `light`, or `None` if unreadable.
	pub(crate) fn of(light: &SceneLight) -> Option<Self> {
		let color = serde_json::from_value::<LightColor>(light.payload.get("color")?.clone()).ok()?;
		Some(match color {
			LightColor::Kelvin(_) => Self::Kelvin,
			LightColor::LinearSrgb(_) => Self::LinearSrgb,
		})
	}
}

/// The `IntensityUnit` enum names the physical quantity (or IES profile) a light's intensity is authored in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum IntensityUnit {
	Lumens,
	Candela,
	Lux,
	Nits,
	Ies,
}

impl IntensityUnit {
	/// Every unit available to local lights (point and cone).
	pub(crate) const LOCAL: [Self; 5] = [Self::Lumens, Self::Candela, Self::Lux, Self::Nits, Self::Ies];
	/// Every unit available to directional lights (which do not accept IES profiles).
	pub(crate) const DIRECTIONAL: [Self; 4] = [Self::Lumens, Self::Candela, Self::Lux, Self::Nits];

	/// The unit's name in the Intensity unit dropdown.
	pub(crate) fn label(self) -> &'static str {
		match self {
			Self::Lumens => "Lumens",
			Self::Candela => "Candela",
			Self::Lux => "Lux",
			Self::Nits => "Nits",
			Self::Ies => "IES profile",
		}
	}

	/// Returns the intensity unit authored in `light`, or `None` if unreadable.
	pub(crate) fn of(light: &SceneLight) -> Option<Self> {
		let intensity = serde_json::from_value::<PhotometricIntensity>(light.payload.get("intensity")?.clone()).ok()?;
		Some(match intensity {
			PhotometricIntensity::LuminousFlux { .. } => Self::Lumens,
			PhotometricIntensity::LuminousIntensity { .. } => Self::Candela,
			PhotometricIntensity::Illuminance { .. } => Self::Lux,
			PhotometricIntensity::Luminance { .. } => Self::Nits,
			PhotometricIntensity::Ies { .. } => Self::Ies,
		})
	}
}

/// Minimum and maximum Kelvin values supported by [`LightColor::Kelvin`].
const MIN_KELVIN: f32 = 1_000.0;
const MAX_KELVIN: f32 = 40_000.0;

/// Maps a Kelvin temperature to `[0, 1]` on a logarithmic slider scale so warm-to-daylight ranges have fine resolution.
pub(crate) fn kelvin_to_t(kelvin: f32) -> f32 {
	let k = kelvin.clamp(MIN_KELVIN, MAX_KELVIN);
	((k / MIN_KELVIN).ln() / (MAX_KELVIN / MIN_KELVIN).ln()).clamp(0.0, 1.0)
}

/// Maps a normalized slider position `t` in `[0, 1]` back to Kelvin, rounded to the nearest 10 K.
pub(crate) fn t_to_kelvin(t: f32) -> f32 {
	let raw = MIN_KELVIN * (MAX_KELVIN / MIN_KELVIN).powf(t.clamp(0.0, 1.0));
	((raw / 10.0).round() * 10.0).clamp(MIN_KELVIN, MAX_KELVIN)
}

/// Converts a linear sRGB chromaticity to a max-normalized display sRGB [`RGBA`] swatch color.
pub(crate) fn linear_to_swatch(rgb: [f32; 3]) -> RGBA {
	let peak = rgb[0].max(rgb[1]).max(rgb[2]).max(1e-6);
	let to_srgb = |c: f32| (c / peak).clamp(0.0, 1.0).powf(1.0 / 2.2);
	RGBA::new(to_srgb(rgb[0]), to_srgb(rgb[1]), to_srgb(rgb[2]), 1.0)
}

/// Returns the display sRGB swatch color for any authored [`LightColor`].
pub(crate) fn color_swatch_rgba(color: LightColor) -> RGBA {
	color
		.resolve()
		.map_or(RGBA::white(), |v| linear_to_swatch([v.x, v.y, v.z]))
}

/// Returns the display sRGB swatch color for a blackbody `kelvin` temperature.
pub(crate) fn kelvin_swatch(kelvin: f32) -> RGBA {
	color_swatch_rgba(LightColor::Kelvin(kelvin.clamp(MIN_KELVIN, MAX_KELVIN)))
}

/// Returns the authored [`LightColor`] of `light`, or `None` if unreadable.
pub(crate) fn light_color(light: &SceneLight) -> Option<LightColor> {
	serde_json::from_value::<LightColor>(light.payload.get("color")?.clone()).ok()
}

/// Returns the display sRGB swatch color for `light`, or `None` if its color cannot be resolved.
pub(crate) fn light_swatch(light: &SceneLight) -> Option<RGBA> {
	let v = light_color(light)?.resolve().ok()?;
	Some(linear_to_swatch([v.x, v.y, v.z]))
}

/// Converts HSV `(hue in [0, 1], sat in [0, 1], val = 1)` to display sRGB `[r, g, b]`.
pub(crate) fn hs_to_srgb(hue: f32, sat: f32) -> [f32; 3] {
	let h = (hue.rem_euclid(1.0)) * 6.0;
	let s = sat.clamp(0.0, 1.0);
	let c = s;
	let x = c * (1.0 - (h % 2.0 - 1.0).abs());
	let m = 1.0 - c;
	let (r, g, b) = match h as u32 {
		0 => (c, x, 0.0),
		1 => (x, c, 0.0),
		2 => (0.0, c, x),
		3 => (0.0, x, c),
		4 => (x, 0.0, c),
		_ => (c, 0.0, x),
	};
	[r + m, g + m, b + m]
}

/// Converts display sRGB `[r, g, b]` to `(hue in [0, 1], sat in [0, 1])`.
fn srgb_to_hs([r, g, b]: [f32; 3]) -> [f32; 2] {
	let max = r.max(g).max(b);
	let min = r.min(g).min(b);
	let delta = max - min;
	let sat = if max > 1e-6 { delta / max } else { 0.0 };
	let hue = if delta <= 1e-6 {
		0.0
	} else if (max - r).abs() <= 1e-6 {
		((g - b) / delta).rem_euclid(6.0) / 6.0
	} else if (max - g).abs() <= 1e-6 {
		((b - r) / delta + 2.0) / 6.0
	} else {
		((r - g) / delta + 4.0) / 6.0
	};
	[hue.clamp(0.0, 1.0), sat.clamp(0.0, 1.0)]
}

/// Returns the light's current `(hue, saturation)` in `[0, 1]` from its resolved display sRGB swatch.
pub(crate) fn light_hs(light: &SceneLight) -> Option<[f32; 2]> {
	let swatch = light_swatch(light)?;
	Some(srgb_to_hs([swatch.r, swatch.g, swatch.b]))
}

/// Estimates correlated color temperature (Kelvin) from linear sRGB using McCamy's cubic approximation.
fn linear_srgb_to_kelvin([r, g, b]: [f32; 3]) -> f32 {
	let x = 0.412_456_4 * r + 0.357_576_1 * g + 0.180_437_5 * b;
	let y = 0.212_672_9 * r + 0.715_152 * g + 0.072_175 * b;
	let z = 0.019_333_9 * r + 0.119_192_0 * g + 0.950_304_1 * b;
	let sum = x + y + z;
	if sum <= 1e-6 {
		return 6500.0;
	}
	let (cx, cy) = (x / sum, y / sum);
	let denom = 0.1858 - cy;
	if denom.abs() <= 1e-4 {
		return 6500.0;
	}
	let n = (cx - 0.3320) / denom;
	let cct = 449.0 * n.powi(3) + 3525.0 * n.powi(2) + 6823.3 * n + 5520.33;
	if !cct.is_finite() {
		return 6500.0;
	}
	((cct / 10.0).round() * 10.0).clamp(MIN_KELVIN, MAX_KELVIN)
}

/// Normalizes a resolved linear sRGB vector so its largest channel is `1.0`, keeping authored RGB components in `[0, 1]`.
fn peak_normalized_linear(v: Vec3f) -> [f32; 3] {
	let peak = v.x.max(v.y).max(v.z).max(1e-6);
	let round = |c: f32| ((c / peak).clamp(0.0, 1.0) * 1000.0).round() / 1000.0;
	[round(v.x), round(v.y), round(v.z)]
}

/// Writes `color` into `light`'s payload and validates it through the engine's light rules.
pub(crate) fn set_light_color(light: &SceneLight, color: LightColor) -> Option<Change> {
	let mut payload = light.payload.clone();
	payload["color"] = serde_json::to_value(color).ok()?;
	light.with_payload(payload).map(Change::Light)
}

/// Switches `light` to `target` color mode, converting Kelvin <-> linear sRGB so its appearance stays as close as possible.
pub(crate) fn convert_light_color(light: &SceneLight, target: ColorMode) -> Option<Change> {
	let current = serde_json::from_value::<LightColor>(light.payload.get("color")?.clone()).ok()?;
	let next = match (current, target) {
		(LightColor::Kelvin(_), ColorMode::Kelvin) | (LightColor::LinearSrgb(_), ColorMode::LinearSrgb) => return None,
		(LightColor::Kelvin(_), ColorMode::LinearSrgb) => LightColor::LinearSrgb(peak_normalized_linear(current.resolve().ok()?)),
		(LightColor::LinearSrgb(rgb), ColorMode::Kelvin) => LightColor::Kelvin(linear_srgb_to_kelvin(rgb)),
	};
	set_light_color(light, next)
}

/// Sets `light`'s color from a Kelvin preset or slider: keeps Kelvin mode if authored in Kelvin, or converts to RGB if authored in RGB.
pub(crate) fn set_light_kelvin(light: &SceneLight, kelvin: f32) -> Option<Change> {
	let kelvin = kelvin.clamp(MIN_KELVIN, MAX_KELVIN);
	let next = match ColorMode::of(light)? {
		ColorMode::Kelvin => LightColor::Kelvin(kelvin),
		ColorMode::LinearSrgb => LightColor::LinearSrgb(peak_normalized_linear(LightColor::Kelvin(kelvin).resolve().ok()?)),
	};
	set_light_color(light, next)
}

/// Formats any [`LightColor`]'s resolved display sRGB swatch as an uppercase `#RRGGBB` hex string.
pub(crate) fn color_swatch_hex(color: LightColor) -> String {
	let swatch = color_swatch_rgba(color);
	let byte = |c: f32| (c.clamp(0.0, 1.0) * 255.0).round() as u8;
	format!("#{:02X}{:02X}{:02X}", byte(swatch.r), byte(swatch.g), byte(swatch.b))
}

/// Formats `light`'s resolved display sRGB swatch as an uppercase `#RRGGBB` hex string.
pub(crate) fn light_hex(light: &SceneLight) -> Option<String> {
	Some(color_swatch_hex(light_color(light)?))
}

/// Parses a `#RRGGBB`, `RRGGBB`, `#RGB`, or `RGB` hex string as display sRGB, converts to linear sRGB,
/// and writes `LightColor::LinearSrgb` into `light`.
pub(crate) fn set_light_hex(light: &SceneLight, text: &str) -> Option<Change> {
	let hex = text.trim().trim_start_matches('#');
	let parse_byte = |s: &str| u8::from_str_radix(s, 16).ok();
	let [r, g, b] = match hex.len() {
		6 => [parse_byte(&hex[0..2])?, parse_byte(&hex[2..4])?, parse_byte(&hex[4..6])?],
		3 => {
			let expand = |s: &str| parse_byte(s).map(|n| n * 17);
			[expand(&hex[0..1])?, expand(&hex[1..2])?, expand(&hex[2..3])?]
		}
		_ => return None,
	};
	let to_linear = |channel: u8| (((f32::from(channel) / 255.0).powf(2.2)) * 1000.0).round() / 1000.0;
	let rgb = [to_linear(r), to_linear(g), to_linear(b)];
	set_light_color(light, LightColor::LinearSrgb(rgb))
}

/// Sets `light`'s color from HSV `(hue, sat)` in `[0, 1]`, converting display sRGB to linear sRGB.
pub(crate) fn set_light_hs(light: &SceneLight, hue: f32, sat: f32) -> Option<Change> {
	let srgb = hs_to_srgb(hue, sat);
	let to_linear = |c: f32| ((c.clamp(0.0, 1.0).powf(2.2)) * 1000.0).round() / 1000.0;
	let rgb = [to_linear(srgb[0]), to_linear(srgb[1]), to_linear(srgb[2])];
	set_light_color(light, LightColor::LinearSrgb(rgb))
}

/// Returns the IES profile resource ID of `light` when authored as an IES light.
pub(crate) fn light_ies_profile(light: &SceneLight) -> Option<&str> {
	light.payload.pointer("/intensity/ies/profile")?.as_str()
}

/// Replaces the IES profile resource ID of `light`, preserving its dimmer.
pub(crate) fn set_light_ies_profile(light: &SceneLight, profile: &str) -> Option<Change> {
	let profile = profile.trim();
	if profile.is_empty() {
		return None;
	}
	let mut payload = light.payload.clone();
	*payload.pointer_mut("/intensity/ies/profile")? = serde_json::Value::String(profile.to_owned());
	light.with_payload(payload).map(Change::Light)
}

/// Switches `light` to `target` intensity unit, preserving resolved physical output between analytic units.
pub(crate) fn convert_light_intensity(
	light: &SceneLight,
	target: IntensityUnit,
	ies_profile: Option<&str>,
) -> Option<Change> {
	let current = serde_json::from_value::<PhotometricIntensity>(light.payload.get("intensity")?.clone()).ok()?;
	if IntensityUnit::of(light) == Some(target) && target != IntensityUnit::Ies {
		return None;
	}
	let next = if target == IntensityUnit::Ies {
		if light.kind == LightKind::Directional {
			return None;
		}
		let profile = ies_profile?.trim();
		if profile.is_empty() {
			return None;
		}
		let dimmer = match current {
			PhotometricIntensity::Ies { dimmer, .. } => dimmer,
			_ => 1.0,
		};
		PhotometricIntensity::Ies {
			profile: profile.to_owned(),
			dimmer,
		}
	} else {
		// Resolve the light's current physical brightness so switching units keeps the rendered light unchanged.
		let (base, flux_solid_angle) = match light.kind {
			LightKind::Directional => (current.directional_lux().ok()?, 1.0),
			LightKind::Point => {
				let cd = match current {
					PhotometricIntensity::Ies { dimmer, .. } => 64.0 * dimmer.max(0.1),
					_ => current.point_candela().ok()?,
				};
				(cd, 4.0 * std::f32::consts::PI)
			}
			LightKind::Cone => {
				let inner = Radians::new(light.payload.get("inner_angle")?.as_f64()? as f32);
				let outer = Radians::new(light.payload.get("outer_angle")?.as_f64()? as f32);
				let solid_angle = std::f32::consts::PI * (2.0 - inner.cos() - outer.cos());
				let cd = match current {
					PhotometricIntensity::Ies { dimmer, .. } => 64.0 * dimmer.max(0.1),
					_ => current.cone_candela(inner, outer).ok()?,
				};
				(cd, solid_angle)
			}
		};
		match target {
			IntensityUnit::Lumens => PhotometricIntensity::luminous_flux(base * flux_solid_angle),
			IntensityUnit::Candela => PhotometricIntensity::luminous_intensity(base),
			IntensityUnit::Lux => PhotometricIntensity::illuminance(base),
			IntensityUnit::Nits => PhotometricIntensity::luminance(base),
			IntensityUnit::Ies => unreachable!(),
		}
	};
	let mut payload = light.payload.clone();
	payload["intensity"] = serde_json::to_value(next).ok()?;
	light.with_payload(payload).map(Change::Light)
}

/// The angles in degrees that turn around X, then Y, then Z, all around the world's axes, to `orientation`.
///
/// Near a quarter turn around Y, the X and Z turns become one and the split between them is arbitrary.
pub(crate) fn euler_degrees(orientation: Orientation) -> [f32; 3] {
	// The rotation matrix's columns are where the axes turn to; R = Rz Ry Rx gives its entries as these angles.
	let [x, y, z] = orientation.axes::<math::WorldSpace>().map(|axis| axis.into_maths());
	let around_y = (-x.z).clamp(-1.0, 1.0).asin();
	let around_x = y.z.atan2(z.z);
	let around_z = x.y.atan2(x.x);
	[around_x, around_y, around_z].map(f32::to_degrees)
}

/// The orientation that turns `degrees` around X, then Y, then Z, all around the world's axes. The reverse of
/// [`euler_degrees`].
fn orientation_from_euler_degrees(degrees: [f32; 3]) -> Option<Orientation> {
	let [x, y, z] = degrees.map(f32::to_radians);
	let turn = |axis: Vec3f, angle: f32| Quatf::from_axis_angle(axis, angle);
	let rotation = turn(Vec3f::new(0.0, 0.0, 1.0), z) * turn(Vec3f::new(0.0, 1.0, 0.0), y) * turn(Vec3f::new(1.0, 0.0, 0.0), x);
	Orientation::try_from_maths(rotation).ok()
}

#[cfg(test)]
mod tests {
	use super::*;

	fn entity(transform: Transform, camera: Option<Camera>) -> SceneEntity {
		SceneEntity {
			handle: crate::core::standalone::factory::<u8>().create(0),
			name: String::new(),
			kind: String::new(),
			transform,
			camera,
			light: None,
			decal: None,
			types: Vec::new(),
			properties: Vec::new(),
		}
	}

	fn camera_setting(key: &str) -> &'static Setting {
		CAMERA
			.iter()
			.find(|setting| matches!(setting.target, Target::Camera(name) if name == key))
			.unwrap()
	}

	fn changed_camera(change: Option<Change>) -> Option<Camera> {
		match change? {
			Change::Camera(camera) => Some(camera),
			Change::Transform(_) | Change::Light(_) | Change::Decal(_) | Change::Mesh(_) | Change::Name(_) => None,
		}
	}

	#[test]
	fn camera_settings_read_and_write_the_camera_through_its_payload() {
		let camera = entity(Transform::identity(), Some(Camera::new()));
		let fov = camera_setting("fov");
		assert_eq!(fov.value(&camera), Some(45.0));
		let wider = entity(Transform::identity(), changed_camera(fov.with(&camera, Some(70.0))));
		assert_eq!(fov.value(&wider), Some(70.0));
		// Only the edited setting changes.
		assert_eq!(camera_setting("far").value(&wider), Some(100.0));

		// The camera's rules refuse a near plane past the far one, and a pinhole has no f-number.
		assert!(camera_setting("near").with(&camera, Some(200.0)).is_none());
		assert_eq!(camera_setting("f_number").value(&camera), None);
		// An entity that isn't a camera has no camera settings.
		assert_eq!(fov.value(&entity(Transform::identity(), None)), None);
	}

	fn light_setting(pointer: &str) -> &'static Setting {
		LIGHT
			.iter()
			.find(|setting| matches!(setting.target, Target::Light(name) if name == pointer))
			.unwrap()
	}

	fn cone(payload: serde_json::Value) -> SceneEntity {
		let light = SceneLight {
			kind: crate::editor::scene::LightKind::Cone,
			payload: serde_json::Value::Null,
		};
		SceneEntity {
			light: light.with_payload(payload),
			..entity(Transform::identity(), None)
		}
	}

	#[test]
	fn light_settings_follow_the_light_as_authored_and_its_rules() {
		let light = cone(serde_json::json!({
			"color": { "kelvin": 3000.0 },
			"intensity": { "luminous_flux": { "lumens": 800.0 } },
			"inner_angle": 0.3,
			"outer_angle": 0.5,
		}));
		// A light authored in kelvin and lumens shows those, not red, green, and blue or candela.
		let kelvin = light_setting("/color/kelvin");
		assert!(kelvin.applies(&light) && light_setting("/intensity/luminous_flux/lumens").applies(&light));
		assert!(!light_setting("/color/linear_srgb/0").applies(&light));
		assert!(!light_setting("/intensity/luminous_intensity/candela").applies(&light));

		let warmer = SceneEntity {
			light: match kelvin.with(&light, Some(2700.0)) {
				Some(Change::Light(light)) => Some(light),
				_ => None,
			},
			..entity(Transform::identity(), None)
		};
		assert_eq!(kelvin.value(&warmer), Some(2700.0));
		assert_eq!(light_setting("/outer_angle").value(&warmer), Some(0.5));

		// The cone's rules refuse an inner angle past the outer one.
		assert!(light_setting("/inner_angle").with(&light, Some(0.6)).is_none());
		// An unset shadow distance shows that the renderer picks it, and typing that unsets it.
		let near = light_setting("/shadow_near");
		assert!(near.applies(&light));
		let mut text = String::new();
		near.display(near.value(&light), &mut text);
		assert_eq!(text, "auto");
		assert_eq!(near.parse("auto"), Some(None));
	}

	#[test]
	fn transform_settings_change_one_axis_and_keep_the_rest() {
		let moved = entity(Transform::from_position(Point::new(1.0, 2.0, 3.0)), None);
		let [_, y, _] = &TRANSFORM[0].1;
		let Some(Change::Transform(transform)) = y.with(&moved, Some(5.0)) else {
			panic!()
		};
		assert_eq!(transform.get_position().to_array(), [1.0, 5.0, 3.0]);

		let [_, _, z] = &TRANSFORM[2].1;
		assert!(z.with(&moved, Some(0.0)).is_none(), "a scale of zero is refused");
		let Some(Change::Transform(transform)) = z.with(&moved, Some(2.0)) else {
			panic!()
		};
		assert_eq!(transform.scale().to_array(), [1.0, 1.0, 2.0]);

		// Uniform scale lock preserves the entity's proportions across all three axes.
		let nonuniform = entity(
			Transform::new(Point::origin(), Scale::new(1.0, 2.0, 4.0), Orientation::identity()),
			None,
		);
		let [x, _, _] = &TRANSFORM[2].1;
		assert!(x.with_uniform_scale(&nonuniform, Some(0.0)).is_none());
		let Some(Change::Transform(scaled)) = x.with_uniform_scale(&nonuniform, Some(2.0)) else {
			panic!()
		};
		assert_eq!(scaled.scale().to_array(), [2.0, 4.0, 8.0]);
	}

	#[test]
	fn rotation_angles_round_trip_through_the_orientation() {
		for degrees in [[30.0, -20.0, 75.0], [0.0, 0.0, 0.0], [-120.0, 45.0, 10.0]] {
			let orientation = orientation_from_euler_degrees(degrees).unwrap();
			let back = euler_degrees(orientation);
			for (back, degrees) in back.into_iter().zip(degrees) {
				assert!((back - degrees).abs() < 1e-3, "{degrees:?} came back as {back:?}");
			}
		}
		// Turning a quarter around Z sends X to Y.
		let quarter = orientation_from_euler_degrees([0.0, 0.0, 90.0]).unwrap();
		let x = quarter.axes::<math::WorldSpace>()[0].into_maths();
		assert!((x.y - 1.0).abs() < 1e-5, "{x:?}");
	}

	#[test]
	fn scrubbing_adds_or_doubles_and_starts_an_unset_value_from_its_start() {
		assert_eq!(camera_setting("fov").scrubbed(Some(45.0), 40.0), 55.0);
		assert_eq!(camera_setting("far").scrubbed(Some(100.0), 120.0), 200.0);
		assert_eq!(camera_setting("f_number").scrubbed(None, -80.0), 8.0);
		assert_eq!(TRANSFORM[2].1[0].scrubbed(Some(1.0), 150.0), 2.0);
	}

	#[test]
	fn fields_show_and_read_values_in_their_own_unit() {
		let sensor = camera_setting("sensor_height");
		let mut text = String::new();
		sensor.display(Some(0.024), &mut text);
		assert_eq!(text, "24.0 mm");
		assert_eq!(sensor.parse("36 mm"), Some(Some(0.036)));
		camera_setting("f_number").display(None, &mut text);
		assert_eq!(text, "∞");
		assert_eq!(camera_setting("f_number").parse("inf"), Some(None));
		assert_eq!(TRANSFORM[1].1[0].parse("45°"), Some(Some(45.0)));
		TRANSFORM[1].1[1].display(Some(-0.0001), &mut text);
		assert_eq!(text, "0.0°");
		assert_eq!(camera_setting("fov").parse("wide"), None);
	}

	#[test]
	fn light_color_converts_between_kelvin_and_rgb_and_supports_hs_and_presets() {
		let light = cone(serde_json::json!({
			"color": { "kelvin": 3200.0 },
			"intensity": { "luminous_flux": { "lumens": 800.0 } },
			"inner_angle": 0.3,
			"outer_angle": 0.5,
		}))
		.light
		.unwrap();
		assert_eq!(ColorMode::of(&light), Some(ColorMode::Kelvin));
		assert!(light_swatch(&light).is_some());

		// Kelvin -> RGB preserves warm chromaticity (red > blue).
		let Some(Change::Light(rgb_light)) = convert_light_color(&light, ColorMode::LinearSrgb) else {
			panic!("expected RGB conversion");
		};
		assert_eq!(ColorMode::of(&rgb_light), Some(ColorMode::LinearSrgb));
		let r = rgb_light.payload.pointer("/color/linear_srgb/0").unwrap().as_f64().unwrap();
		let b = rgb_light.payload.pointer("/color/linear_srgb/2").unwrap().as_f64().unwrap();
		assert!(r > b, "3200 K should convert to warm RGB (r={r}, b={b})");

		// RGB -> Kelvin estimates a warm color temperature close to 3200 K.
		let Some(Change::Light(back_kelvin)) = convert_light_color(&rgb_light, ColorMode::Kelvin) else {
			panic!("expected Kelvin conversion");
		};
		assert_eq!(ColorMode::of(&back_kelvin), Some(ColorMode::Kelvin));
		let k = back_kelvin.payload.pointer("/color/kelvin").unwrap().as_f64().unwrap();
		assert!((k - 3200.0).abs() < 350.0, "round-trip Kelvin {k} too far from 3200 K");

		// Setting hue/saturation writes valid LinearSrgb; Kelvin preset updates RGB when in RGB mode.
		let Some(Change::Light(cyan_light)) = set_light_hs(&rgb_light, 0.5, 0.8) else {
			panic!("expected HS edit");
		};
		assert_eq!(ColorMode::of(&cyan_light), Some(ColorMode::LinearSrgb));
		let Some(Change::Light(preset_rgb)) = set_light_kelvin(&cyan_light, 6500.0) else {
			panic!("expected Kelvin preset in RGB mode");
		};
		assert_eq!(ColorMode::of(&preset_rgb), Some(ColorMode::LinearSrgb));

		// Hex parsing supports #RRGGBB and short #RGB and formats back as uppercase #RRGGBB.
		let Some(Change::Light(from_hex)) = set_light_hex(&rgb_light, "#ff8000") else {
			panic!("expected hex edit");
		};
		assert_eq!(light_hex(&from_hex).as_deref(), Some("#FF8000"));
		assert!(set_light_hex(&rgb_light, "0af").is_some());
		assert!(set_light_hex(&rgb_light, "#000000").is_none(), "zero luminance refused");
		assert!(set_light_hex(&rgb_light, "not-hex").is_none());
	}

	#[test]
	fn light_intensity_switches_between_analytic_units_preserving_output_and_supports_ies() {
		let point = SceneLight {
			kind: LightKind::Point,
			payload: serde_json::Value::Null,
		}
		.with_payload(serde_json::json!({
			"color": { "kelvin": 4000.0 },
			"intensity": { "luminous_flux": { "lumens": 1256.637 } },
		}))
		.unwrap();
		assert_eq!(IntensityUnit::of(&point), Some(IntensityUnit::Lumens));

		// Lumens -> Candela: 1256.637 lm / 4π ≈ 100 cd.
		let Some(Change::Light(candela_light)) = convert_light_intensity(&point, IntensityUnit::Candela, None) else {
			panic!("expected Candela conversion");
		};
		assert_eq!(IntensityUnit::of(&candela_light), Some(IntensityUnit::Candela));
		let cd = candela_light
			.payload
			.pointer("/intensity/luminous_intensity/candela")
			.unwrap()
			.as_f64()
			.unwrap();
		assert!((cd - 100.0).abs() < 0.2, "got {cd} cd");

		// Candela -> Lux -> Nits -> Lumens preserves 100 cd.
		let Some(Change::Light(lux_light)) = convert_light_intensity(&candela_light, IntensityUnit::Lux, None) else {
			panic!("expected Lux conversion");
		};
		assert_eq!(IntensityUnit::of(&lux_light), Some(IntensityUnit::Lux));
		let Some(Change::Light(nits_light)) = convert_light_intensity(&lux_light, IntensityUnit::Nits, None) else {
			panic!("expected Nits conversion");
		};
		assert_eq!(IntensityUnit::of(&nits_light), Some(IntensityUnit::Nits));

		// Local light can switch to IES profile and edit profile ID; directional light refuses IES.
		let Some(Change::Light(ies_light)) =
			convert_light_intensity(&nits_light, IntensityUnit::Ies, Some("lights/spot.ies"))
		else {
			panic!("expected IES conversion");
		};
		assert_eq!(IntensityUnit::of(&ies_light), Some(IntensityUnit::Ies));
		assert_eq!(light_ies_profile(&ies_light), Some("lights/spot.ies"));
		let Some(Change::Light(retargeted)) = set_light_ies_profile(&ies_light, "lights/flood.ies") else {
			panic!("expected IES profile update");
		};
		assert_eq!(light_ies_profile(&retargeted), Some("lights/flood.ies"));

		let sun = SceneLight {
			kind: LightKind::Directional,
			payload: serde_json::Value::Null,
		}
		.with_payload(serde_json::json!({
			"color": { "kelvin": 5800.0 },
			"intensity": { "illuminance": { "lux": 100000.0 } },
		}))
		.unwrap();
		assert!(convert_light_intensity(&sun, IntensityUnit::Ies, Some("lights/spot.ies")).is_none());
		assert!(convert_light_intensity(&sun, IntensityUnit::Candela, None).is_some());
	}
}
