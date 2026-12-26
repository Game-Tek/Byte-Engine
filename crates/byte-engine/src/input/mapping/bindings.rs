//! Player bindings: the replacement bindings a player chose, as JSON an application reads, edits, and saves.
//!
//! A [`Bindings`] value is plain data: action names mapped to the triggers that
//! replace their defaults. It doesn't know where it is stored. Convert it with
//! [`Bindings::from_json`] and [`Bindings::to_json`] to keep it in any settings
//! storage, or use [`Bindings::read`] and [`Bindings::write`] for a file. Give it
//! to [`InputSink::apply`](super::super::InputSink::apply), and take a sink's current
//! replacements back with [`InputSink::bindings`](super::super::InputSink::bindings).
//!
//! See [Player bindings](/docs/reference/input/bindings) for the JSON format.

use std::alloc::Allocator;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use math::Quaternion;
use resource_management::parameters::Parameters;
use serde_json::{Map, Value as Json};

use super::super::{
	ActionBindingDescription, Actuation, AngularField, Axis2, Axis3, DeadZone, Function, InputCollector, Invert, TriggerMode,
	Value, ValueMapping,
};
use super::MAX_MODIFIERS;
use crate::configuration::resolve_application_path;

/// The `Bindings` struct holds the bindings a player chose in place of actions' defaults.
///
/// Load it from your settings storage, pass it to
/// [`InputSink::apply`](super::super::InputSink::apply) at startup, and save what
/// [`InputSink::bindings`](super::super::InputSink::bindings) returns after the player
/// changes a control.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Bindings {
	/// The replacement bindings, by action name. An empty list unbinds the action.
	pub actions: BTreeMap<String, Vec<Binding>>,
}

/// The `Binding` struct is one replacement binding in [`Bindings`], with triggers named as text.
///
/// It mirrors [`ActionBindingDescription`], which a sink builds from it once the
/// trigger names resolve against an [`InputCollector`].
#[derive(Clone, Debug, PartialEq)]
pub struct Binding {
	/// The `Class.Trigger` name whose value the binding contributes.
	pub source: String,
	/// The `Class.Trigger` name of the button that decides when the source is published, if any.
	pub triggered_by: Option<String>,
	/// When [`Self::triggered_by`] drives the binding.
	pub on: TriggerMode,
	/// The `Class.Trigger` names of the modifiers that must be held when the binding's key goes down, at most four.
	pub with: Vec<String>,
	/// How the source's value maps into the action's value.
	pub mapping: ValueMapping,
}

impl Binding {
	/// Creates a binding that follows one trigger, such as `Keyboard.Space`.
	pub fn new(source: impl Into<String>) -> Self {
		Self {
			source: source.into(),
			triggered_by: None,
			on: TriggerMode::default(),
			with: Vec::new(),
			mapping: false.into(),
		}
	}

	/// Resolves the trigger names into a binding description for `collector`'s triggers.
	pub(in super::super) fn description<A: Allocator + Clone>(
		&self,
		collector: &InputCollector<A>,
	) -> Result<ActionBindingDescription, String> {
		let mut description = ActionBindingDescription::new(collector.find_trigger(&self.source)?).mapped(self.mapping);
		if let Some(button) = &self.triggered_by {
			description = description.triggered_by(collector.find_trigger(button)?);
		}
		if self.with.len() > MAX_MODIFIERS {
			return Err(invalid("`with`", MODIFIERS_FORM));
		}
		for modifier in &self.with {
			description = description.with(collector.find_trigger(modifier)?);
		}
		Ok(description.trigger_on(self.on))
	}

	/// Names a binding description's triggers, or returns `None` when one isn't registered with `collector`.
	pub(in super::super) fn from_description<A: Allocator + Clone>(
		description: &ActionBindingDescription,
		collector: &InputCollector<A>,
	) -> Option<Self> {
		let triggered_by = match &description.trigger {
			Some(button) => Some(collector.trigger_name(*button)?.to_string()),
			None => None,
		};
		let with = description
			.modifiers
			.iter()
			.flatten()
			.map(|modifier| collector.trigger_name(*modifier).map(str::to_string))
			.collect::<Option<_>>()?;
		Some(Self {
			source: collector.trigger_name(description.input_source)?.to_string(),
			triggered_by,
			on: description.trigger_mode,
			with,
			mapping: description.mapping,
		})
	}
}

impl Bindings {
	/// Parses player bindings from JSON text.
	///
	/// Trigger names aren't checked here, because they depend on the triggers an
	/// application registers; [`InputSink::apply`](super::super::InputSink::apply)
	/// checks them.
	///
	/// # Errors
	///
	/// Returns a message naming the action and binding when the text isn't valid player bindings JSON.
	pub fn from_json(source: &str) -> Result<Self, String> {
		let document: Json = serde_json::from_str(source).map_err(|error| {
			format!(
				"Input bindings aren't valid JSON: {error}. The most likely cause is a hand edit that left a syntax error. Fix the text, or delete the file to restore the default bindings."
			)
		})?;
		let Json::Object(document) = document else {
			return Err(invalid("The player bindings", "an object with an `actions` member"));
		};
		let mut bindings = Self::default();
		for (key, value) in document {
			if key != "actions" {
				return Err(invalid(&format!("Member '{key}'"), "absent; player bindings only have `actions`"));
			}
			let Json::Object(actions) = value else {
				return Err(invalid("`actions`", "an object of action names"));
			};
			for (action, list) in actions {
				let Json::Array(list) = list else {
					return Err(invalid(&format!("Action '{action}'"), "an array of bindings"));
				};
				let list = list
					.iter()
					.enumerate()
					.map(|(position, binding)| {
						parse_binding(binding).map_err(|error| format!("Action '{action}', binding {}: {error}", position + 1))
					})
					.collect::<Result<_, _>>()?;
				bindings.actions.insert(action, list);
			}
		}
		Ok(bindings)
	}

	/// Writes these player bindings as indented JSON text, writing a binding that only has a source as a string.
	pub fn to_json(&self) -> String {
		let actions = self
			.actions
			.iter()
			.map(|(action, list)| (action.clone(), Json::Array(list.iter().map(write_binding).collect())))
			.collect::<Map<_, _>>();
		let mut document = Map::new();
		document.insert("actions".to_string(), Json::Object(actions));
		serde_json::to_string_pretty(&Json::Object(document)).expect("JSON values always serialize")
	}

	/// Reads a bindings file, or returns empty player bindings when the file doesn't exist.
	///
	/// Find the application's file with [`Self::path`].
	///
	/// # Errors
	///
	/// Returns a message when the file exists but can't be read or isn't valid player bindings JSON.
	pub fn read(path: &Path) -> Result<Self, String> {
		match std::fs::read_to_string(path) {
			Ok(source) => Self::from_json(&source).map_err(|error| format!("{error} File: '{}'.", path.display())),
			Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(Self::default()),
			Err(error) => Err(format!(
				"Input bindings file '{}' couldn't be read: {error}. The most likely cause is missing read permission. Give the application read access to the file, or set `input.bindings` to another path.",
				path.display()
			)),
		}
	}

	/// Replaces a bindings file with these player bindings.
	///
	/// Missing directories are created, and an interrupted write keeps the
	/// previous file; see [`utils::file::write_atomically`].
	///
	/// # Errors
	///
	/// Returns a message when the file can't be written.
	pub fn write(&self, path: &Path) -> Result<(), String> {
		utils::file::write_atomically(path, self.to_json().as_bytes()).map_err(|error| {
			format!(
				"Input bindings file '{}' couldn't be written: {error}. The most likely cause is a directory without write permission. Set `input.bindings` to a path the application can write.",
				path.display()
			)
		})
	}

	/// Returns where the application keeps its bindings file: the `input.bindings`
	/// parameter, or `bindings.json` in the application directory.
	pub fn path(parameters: &impl Parameters) -> PathBuf {
		resolve_application_path(parameters.get_parameter("input.bindings"), "bindings.json")
	}
}

/// What a binding's `with` member holds, for errors.
const MODIFIERS_FORM: &str = "an array of 1 to 4 trigger names";

/// Describes a player bindings member whose JSON type is wrong.
fn invalid(member: &str, expected: &str) -> String {
	format!(
		"{member} in the input bindings has the wrong form. It must be {expected}. Correct it as the input bindings reference describes."
	)
}

/// Parses one binding: a trigger name, or an object with `source` and optional members.
fn parse_binding(binding: &Json) -> Result<Binding, String> {
	let object = match binding {
		Json::String(source) => return Ok(Binding::new(source.clone())),
		Json::Object(object) => object,
		_ => return Err(invalid("The binding", "a trigger name or an object")),
	};
	let text = |key: &str| match object.get(key) {
		None => Ok(None),
		Some(Json::String(text)) => Ok(Some(text.clone())),
		Some(_) => Err(invalid(&format!("`{key}`"), "a string")),
	};
	let mut parsed = Binding::new(text("source")?.ok_or_else(|| invalid("`source`", "present"))?);
	parsed.triggered_by = text("triggered_by")?;
	parsed.on = match text("on")?.as_deref() {
		None | Some("release") => TriggerMode::Release,
		Some("press") => TriggerMode::Press,
		Some("drag") => TriggerMode::Drag,
		Some("toggle") => TriggerMode::Toggle,
		Some(_) => return Err(invalid("`on`", "`release`, `press`, `drag`, or `toggle`")),
	};
	if let Some(modifiers) = object.get("with") {
		parsed.with = modifiers
			.as_array()
			.filter(|modifiers| (1..=MAX_MODIFIERS).contains(&modifiers.len()))
			.and_then(|modifiers| modifiers.iter().map(|name| name.as_str().map(str::to_string)).collect())
			.ok_or_else(|| invalid("`with`", MODIFIERS_FORM))?;
	}
	let function = match text("function")?.as_deref() {
		None | Some("linear") => Function::Linear,
		Some("sphere") => Function::Sphere,
		Some(_) => return Err(invalid("`function`", "`linear` or `sphere`")),
	};
	let value = match object.get("value") {
		None => Value::Bool(false),
		Some(value) => parse_value(value)?,
	};
	parsed.mapping = ValueMapping::new(function, value);
	if let Some(dead_zone) = object.get("dead_zone") {
		let expected = "an array of 2 numbers, `[inner, outer]`, with 0 ≤ inner < outer ≤ 1";
		let bounds = match dead_zone.as_array().map(Vec::as_slice) {
			Some([inner, outer]) => inner.as_f64().zip(outer.as_f64()),
			_ => None,
		};
		let dead_zone = bounds
			.and_then(|(inner, outer)| DeadZone::new(inner as f32, outer as f32).ok())
			.ok_or_else(|| invalid("`dead_zone`", expected))?;
		parsed.mapping = parsed.mapping.dead_zone(dead_zone);
	}
	if let Some(actuation) = object.get("actuation") {
		let expected = "an array of 2 numbers, `[press, release]`, with 0 ≤ release < press ≤ 1";
		let points = match actuation.as_array().map(Vec::as_slice) {
			Some([press, release]) => press.as_f64().zip(release.as_f64()),
			_ => None,
		};
		let actuation = points
			.and_then(|(press, release)| Actuation::new(press as f32, release as f32).ok())
			.ok_or_else(|| invalid("`actuation`", expected))?;
		parsed.mapping = parsed.mapping.actuation(actuation);
	}
	if let Some(field) = object.get("field") {
		let expected = "an array of 2 or 3 numbers, `[center, half_width]` or `[center, half_width, margin]`, in degrees, with 0 < half_width ≤ 180 and 0 ≤ margin < half_width";
		let numbers = field.as_array().map(|numbers| {
			numbers
				.iter()
				.map(|number| number.as_f64().map(|number| number as f32))
				.collect::<Option<Vec<_>>>()
		});
		let field = match numbers.flatten().as_deref() {
			Some(&[center, half_width]) => AngularField::new(center, half_width).ok(),
			Some(&[center, half_width, margin]) => AngularField::new(center, half_width)
				.and_then(|field| field.margin(margin))
				.ok(),
			_ => None,
		}
		.ok_or_else(|| invalid("`field`", expected))?;
		parsed.mapping = parsed.mapping.field(field);
	}
	if let Some(curve) = object.get("curve") {
		let exponent = curve
			.as_f64()
			.map(|exponent| exponent as f32)
			.filter(|exponent| exponent.is_finite() && *exponent > 0.0)
			.ok_or_else(|| invalid("`curve`", "a number above 0"))?;
		parsed.mapping = parsed.mapping.response_curve(exponent);
	}
	if let Some(axes) = object.get("invert") {
		let expected = "an array of `\"x\"`, `\"y\"`, or both";
		let mut invert = Invert::default();
		for axis in axes.as_array().ok_or_else(|| invalid("`invert`", expected))? {
			match axis.as_str() {
				Some("x") => invert.x = true,
				Some("y") => invert.y = true,
				_ => return Err(invalid("`invert`", expected)),
			}
		}
		parsed.mapping = parsed.mapping.invert(invert);
	}
	if let Some(key) = object.keys().find(|key| {
		!matches!(
			key.as_str(),
			"source"
				| "triggered_by"
				| "on"
				| "with"
				| "function"
				| "value"
				| "dead_zone"
				| "actuation"
				| "field"
				| "curve"
				| "invert"
		)
	}) {
		return Err(invalid(
			&format!("Member '{key}'"),
			"absent; a binding only has `source`, `triggered_by`, `on`, `with`, `function`, `value`, `dead_zone`, `actuation`, `field`, `curve`, and `invert`",
		));
	}
	Ok(parsed)
}

/// Reads a mapping value, whose JSON type selects the input value type.
fn parse_value(value: &Json) -> Result<Value, String> {
	let expected = "a Boolean, a number, a string of one character, or an array of 2, 3, or 4 numbers";
	let numbers = |elements: &[Json]| {
		elements
			.iter()
			.map(|element| element.as_f64().map(|number| number as f32))
			.collect::<Option<Vec<_>>>()
			.ok_or_else(|| invalid("`value`", expected))
	};
	Ok(match value {
		Json::Bool(value) => Value::Bool(*value),
		Json::Number(number) => Value::Float(number.as_f64().unwrap_or_default() as f32),
		Json::String(text) => {
			let mut characters = text.chars();
			match (characters.next(), characters.next()) {
				(Some(character), None) => Value::Unicode(character),
				_ => return Err(invalid("`value`", expected)),
			}
		}
		Json::Array(elements) => match *numbers(elements)?.as_slice() {
			[x, y] => Value::Vector2(Axis2::new(x, y)),
			[x, y, z] => Value::Vector3(Axis3::new(x, y, z)),
			[x, y, z, w] => Value::Quaternion(Quaternion::new(x, y, z, w)),
			_ => return Err(invalid("`value`", expected)),
		},
		_ => return Err(invalid("`value`", expected)),
	})
}

/// Writes one binding, as its source's name alone when every other member has its default.
fn write_binding(binding: &Binding) -> Json {
	let default_mapping = ValueMapping::from(false);
	let toggle = binding.on == TriggerMode::Toggle;
	if binding.triggered_by.is_none() && !toggle && binding.with.is_empty() && binding.mapping == default_mapping {
		return Json::String(binding.source.clone());
	}
	let mut object = Map::new();
	object.insert("source".into(), binding.source.clone().into());
	if let Some(button) = &binding.triggered_by {
		object.insert("triggered_by".into(), button.clone().into());
	}
	// Without a button, only a toggle's mode means anything.
	let on = match binding.on {
		TriggerMode::Toggle => Some("toggle"),
		_ if binding.triggered_by.is_none() => None,
		TriggerMode::Release => None,
		TriggerMode::Press => Some("press"),
		TriggerMode::Drag => Some("drag"),
	};
	if let Some(on) = on {
		object.insert("on".into(), on.into());
	}
	if !binding.with.is_empty() {
		object.insert(
			"with".into(),
			binding.with.iter().map(|name| Json::from(name.as_str())).collect(),
		);
	}
	if let Some(dead_zone) = binding.mapping.dead_zone {
		let (inner, outer) = dead_zone.bounds();
		object.insert("dead_zone".into(), Json::Array(vec![inner.into(), outer.into()]));
	}
	if let Some(actuation) = binding.mapping.actuation {
		let (press, release) = actuation.bounds();
		object.insert("actuation".into(), Json::Array(vec![press.into(), release.into()]));
	}
	if let Some(field) = binding.mapping.field {
		let (center, half_width, margin) = field.bounds();
		let mut numbers = vec![center.into(), half_width.into()];
		if margin != 0.0 {
			numbers.push(margin.into());
		}
		object.insert("field".into(), Json::Array(numbers));
	}
	if let Some(exponent) = binding.mapping.curve {
		object.insert("curve".into(), exponent.into());
	}
	let Invert { x, y } = binding.mapping.invert;
	if x || y {
		let axes = [(x, "x"), (y, "y")].into_iter().filter(|(inverted, _)| *inverted);
		object.insert("invert".into(), axes.map(|(_, axis)| Json::from(axis)).collect());
	}
	if binding.mapping.function == Function::Sphere {
		object.insert("function".into(), "sphere".into());
	}
	if binding.mapping.value != Value::Bool(false) {
		object.insert("value".into(), write_value(binding.mapping.value));
	}
	Json::Object(object)
}

/// Writes a mapping value; types player bindings can't hold become the number a Float action reads from them.
fn write_value(value: Value) -> Json {
	let numbers = |elements: &[f32]| Json::Array(elements.iter().map(|&number| Json::from(number)).collect());
	match value {
		Value::Bool(value) => value.into(),
		Value::Float(value) => value.into(),
		Value::Int(value) => (value as f32).into(),
		Value::Rgba(value) => value.r.into(),
		Value::Unicode(value) => value.to_string().into(),
		Value::Vector2(value) => numbers(&[value.x, value.y]),
		Value::Vector3(value) => numbers(&[value.x, value.y, value.z]),
		Value::Quaternion(value) => numbers(&[value.x, value.y, value.z, value.w]),
		// Player bindings have no bounded vectors; the Vector2 or Vector3 they read back as resolves the same way.
		Value::Circle(value) => numbers(&[value.x(), value.y()]),
		Value::Sphere(value) => numbers(&[value.x(), value.y(), value.z()]),
	}
}
