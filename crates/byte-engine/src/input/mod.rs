//! Input identities are opaque and zero is invalid. Seats, device classes, devices, triggers, and actions
//! use 31-bit registration indices. Reuse declarations across ticks.
//!
//! Device-independent input actions, collected once and pulled by layered sinks.
//!
//! Input runs in two steps. Every source event, whether a window key, a mouse
//! button, a gamepad control, or a replayed sample, is recorded into one
//! [`InputCollector`]. Then each consumer owns an [`InputSink`] that declares
//! its actions and pulls them from the collector once per tick. The sink's
//! consumer answers [`Capture::Captured`] for the actions it handles, which
//! keeps the source event from reaching later sinks. That is how a UI takes a
//! click before gameplay sees it.
//!
//! Typical headed applications call `GraphicsApplication::setup_default_input`, let
//! `GraphicsApplication` record window and gamepad events, and declare
//! [`Action`] values through
//! `GraphicsApplication::world`.
//! Applications that layer input own the collector and its sinks; translate
//! window events with `process_default_window_input`. Use [`utils`] to
//! register the standard mouse, keyboard, or gamepad classes.
//!
//! [`Value`] is the erased value passed through the runtime; typed action
//! declarations use [`mapping::trigger::InputValue`] to constrain supported value types.
//!
//! See [Respond to input](/docs/use/input) for the action and sink workflow,
//! and [Input](/docs/reference/input) for the device, trigger, and action model.

use super::utils::RGBA;
use crate::core::handle::Handle;

/// Declares an input identity: a 31-bit registration index behind [`HANDLE_TAG`], so no identity is zero.
macro_rules! input_handle {
	($(#[$meta:meta])* $name:ident) => {
		$(#[$meta])*
		#[repr(transparent)]
		pub struct $name(pub(crate) std::num::NonZeroU32);

		impl $name {
			/// Encodes a bounded registration index as a nonzero identity.
			pub(crate) fn from_index(index: u32) -> Self {
				assert!(
					index < crate::input::HANDLE_TAG.get(),
					"Input handle capacity exceeded. A local index exhausted its 31-bit space. Reuse existing input declarations."
				);
				Self(crate::input::HANDLE_TAG | index)
			}

			pub(crate) const fn index(self) -> u32 {
				self.0.get() ^ crate::input::HANDLE_TAG.get()
			}
		}

		const _: () = assert!(size_of::<Option<$name>>() == size_of::<u32>());
	};
}

pub mod devices;
pub mod mapping;
mod queue;
mod registry;

pub mod utils;

pub use devices::collector::{InputCollector, SourceEvent};
pub use devices::device::{DeviceHandle, OutputTarget, SetDeviceOutput};
pub use devices::seat::SeatHandle;
pub use devices::sink::{Capture, InputSink, ResolvedAction};
pub use mapping::action::Action;
pub use mapping::action::ActionBindingDescription;
pub use mapping::action::ActionHandle;
pub use mapping::action::TriggerMode;
pub use mapping::axis::{Axis2, Axis3, Circle, Sphere};
pub use mapping::bindings::{Binding, Bindings};
pub use mapping::repeat::{ConstantRepeat, ExponentialRepeat, Repeat, RepeatTiming};
use mapping::trigger::InputValue;
pub use mapping::trigger::{TriggerHandle, TriggerReference};
use math::Quaternion;
pub use queue::SinkHandle;

/// The [`Types`] enum identifies the value representation accepted by input
/// triggers and actions.
///
/// It serializes as the `type` tag of a reflected [`Value`], such as `"Vector3"`, so an inspector client can build a
/// `TriggerAction` payload an action accepts.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
// Match Value's discriminator order so runtime type checks need no remapping table.
pub enum Types {
	/// A boolean value.
	Boolean,
	/// A Unicode character.
	Unicode,
	/// A floating point value.
	Float,
	/// An integer value.
	Int,
	/// An RGBA color value.
	Rgba,
	/// A two-channel input value.
	Vector2,
	/// A three-channel input value.
	Vector3,
	/// A quaternion.
	Quaternion,
	/// A two-channel input value no longer than 1, such as a stick.
	Circle,
	/// A three-channel input value no longer than 1.
	Sphere,
}

#[derive(Debug, Copy, Clone, PartialEq, facet::Facet)]
#[repr(C)]
#[facet(opaque, proxy = SerializableValue)]
/// The [`Value`] enum carries device and action values through the non-generic
/// input runtime.
pub enum Value {
	/// A boolean value.
	Bool(bool),
	/// A Unicode character.
	Unicode(char),
	/// A floating point value.
	Float(f32),
	/// An integer value.
	Int(i32),
	/// An RGBA color value.
	Rgba(RGBA),
	/// A two-channel input value.
	Vector2(Axis2),
	/// A 3D input value.
	Vector3(Axis3),
	/// A quaternion.
	Quaternion(Quaternion),
	/// A two-channel input value no longer than 1, such as a stick.
	Circle(Circle),
	/// A three-channel input value no longer than 1.
	Sphere(Sphere),
}

/// The `SerializableValue` enum defines the reflected JSON boundary for input values.
#[derive(facet::Facet)]
#[repr(u8)]
#[facet(tag = "type", content = "value")]
enum SerializableValue {
	Boolean(bool),
	Unicode(char),
	Float(f32),
	Integer(i32),
	Rgba([f32; 4]),
	Vector2([f32; 2]),
	Vector3([f32; 3]),
	Quaternion([f32; 4]),
	Circle([f32; 2]),
	Sphere([f32; 3]),
}

impl TryFrom<SerializableValue> for Value {
	type Error = String;

	fn try_from(value: SerializableValue) -> Result<Self, Self::Error> {
		Ok(match value {
			SerializableValue::Boolean(value) => Self::Bool(value),
			SerializableValue::Unicode(value) => Self::Unicode(value),
			SerializableValue::Float(value) => Self::Float(value),
			SerializableValue::Integer(value) => Self::Int(value),
			SerializableValue::Rgba([r, g, b, a]) => Self::Rgba(RGBA::new(r, g, b, a)),
			SerializableValue::Vector2([x, y]) => Self::Vector2(Axis2::new(x, y)),
			SerializableValue::Vector3([x, y, z]) => Self::Vector3(Axis3::new(x, y, z)),
			SerializableValue::Quaternion([x, y, z, w]) => Self::Quaternion(Quaternion::new(x, y, z, w)),
			SerializableValue::Circle([x, y]) => Self::Circle(Circle::new(x, y)),
			SerializableValue::Sphere([x, y, z]) => Self::Sphere(Sphere::new(x, y, z)),
		})
	}
}

impl From<&Value> for SerializableValue {
	fn from(value: &Value) -> Self {
		match *value {
			Value::Bool(value) => Self::Boolean(value),
			Value::Unicode(value) => Self::Unicode(value),
			Value::Float(value) => Self::Float(value),
			Value::Int(value) => Self::Integer(value),
			Value::Rgba(value) => Self::Rgba([value.r, value.g, value.b, value.a]),
			Value::Vector2(value) => Self::Vector2([value.x, value.y]),
			Value::Vector3(value) => Self::Vector3([value.x, value.y, value.z]),
			Value::Quaternion(value) => Self::Quaternion([value.x, value.y, value.z, value.w]),
			Value::Circle(value) => Self::Circle([value.x(), value.y()]),
			Value::Sphere(value) => Self::Sphere([value.x(), value.y(), value.z()]),
		}
	}
}

impl From<bool> for Value {
	fn from(val: bool) -> Self {
		Value::Bool(val)
	}
}

impl From<char> for Value {
	fn from(val: char) -> Self {
		Value::Unicode(val)
	}
}

impl From<f32> for Value {
	fn from(val: f32) -> Self {
		Value::Float(val)
	}
}

impl From<i32> for Value {
	fn from(val: i32) -> Self {
		Value::Int(val)
	}
}

impl From<RGBA> for Value {
	fn from(val: RGBA) -> Self {
		Value::Rgba(val)
	}
}

impl From<Axis2> for Value {
	fn from(val: Axis2) -> Self {
		Value::Vector2(val)
	}
}

impl From<Axis3> for Value {
	fn from(val: Axis3) -> Self {
		Value::Vector3(val)
	}
}

impl From<Quaternion> for Value {
	fn from(val: Quaternion) -> Self {
		Value::Quaternion(val)
	}
}

impl From<Circle> for Value {
	fn from(val: Circle) -> Self {
		Value::Circle(val)
	}
}

impl From<Sphere> for Value {
	fn from(val: Sphere) -> Self {
		Value::Sphere(val)
	}
}

impl Value {
	/// Returns `true` if this value is equal to the default value for its type.
	///
	/// Used by `TickPolicy::WhileActive` to determine whether to emit events.
	pub fn is_default(&self) -> bool {
		match self {
			Value::Bool(v) => !v,
			Value::Unicode(v) => *v == '\0',
			Value::Float(v) => *v == 0.0,
			Value::Int(v) => *v == 0,
			Value::Rgba(v) => v.r == 0.0 && v.g == 0.0 && v.b == 0.0 && v.a == 0.0,
			Value::Vector2(v) => v.x == 0.0 && v.y == 0.0,
			Value::Vector3(v) => v.x == 0.0 && v.y == 0.0 && v.z == 0.0,
			Value::Quaternion(v) => *v == Quaternion::identity(),
			Value::Circle(v) => *v == Circle::zero(),
			Value::Sphere(v) => *v == Sphere::zero(),
		}
	}
}

impl Types {
	/// Returns the `type` tag a reflected [`Value`] of this type carries, such as `Vector3`.
	pub(crate) fn tag(self) -> &'static str {
		match self {
			Types::Boolean => "Boolean",
			Types::Unicode => "Unicode",
			Types::Float => "Float",
			Types::Int => "Integer",
			Types::Rgba => "Rgba",
			Types::Vector2 => "Vector2",
			Types::Vector3 => "Vector3",
			Types::Quaternion => "Quaternion",
			Types::Circle => "Circle",
			Types::Sphere => "Sphere",
		}
	}
}

impl serde::Serialize for Types {
	fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
		serializer.serialize_str(self.tag())
	}
}

impl From<Value> for Types {
	fn from(val: Value) -> Self {
		match val {
			Value::Bool(_) => Types::Boolean,
			Value::Unicode(_) => Types::Unicode,
			Value::Float(_) => Types::Float,
			Value::Int(_) => Types::Int,
			Value::Rgba(_) => Types::Rgba,
			Value::Vector2(_) => Types::Vector2,
			Value::Vector3(_) => Types::Vector3,
			Value::Quaternion(_) => Types::Quaternion,
			Value::Circle(_) => Types::Circle,
			Value::Sphere(_) => Types::Sphere,
		}
	}
}

impl Types {
	/// Returns the neutral value used before a trigger or action produces input.
	pub fn default_value(&self) -> Value {
		match self {
			Types::Boolean => Value::Bool(false),
			Types::Unicode => Value::Unicode('\0'),
			Types::Float => Value::Float(0.0),
			Types::Int => Value::Int(0),
			Types::Rgba => Value::Rgba(RGBA::new(0.0, 0.0, 0.0, 1.0)),
			Types::Vector2 => Value::Vector2(Axis2::zero()),
			Types::Vector3 => Value::Vector3(Axis3::zero()),
			Types::Quaternion => Value::Quaternion(Quaternion::identity()),
			Types::Circle => Value::Circle(Circle::zero()),
			Types::Sphere => Value::Sphere(Sphere::zero()),
		}
	}
}

/// The `Function` enum identifies how an input value is transformed before it
/// reaches an action.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Function {
	/// Passes the mapped value through without curve-specific remapping.
	Linear,
	/// Maps a 2D point to a 3D point on a sphere.
	Sphere,
}

/// The `TickPolicy` enum controls how frequently an action emits events through the event channel.
///
/// Applications use this policy to choose event-driven or poll-driven handling
/// for each action.
#[derive(Copy, Clone, Debug, PartialEq, Default)]
pub enum TickPolicy {
	/// Emits events only when a trigger value changes. This is the default.
	#[default]
	OnChange,
	/// Emits events when a trigger value changes, and again while the value is held, paced by the [`Repeat`] mode,
	/// with the phase [`ActionPhase::Repeated`]. Use it for actions that step through something while a control is
	/// held, such as deleting text or moving through a list; `OnChangeAndRepeat(Repeat::default())` suits most. See
	/// [Repeat](/docs/reference/input/actions#repeat).
	OnChangeAndRepeat(Repeat),
	/// Emits events every frame while the action's resolved value is non-default
	/// (e.g. while a key is held, while a stick is displaced from center).
	WhileActive,
	/// Emits events every frame, regardless of the action's current value.
	Always,
}

/// The `Extract` trait recovers typed values from the input runtime's
/// erased [`Value`] representation.
pub trait Extract<T: InputValue> {
	/// Returns the stored value as the requested input type.
	fn extract(&self) -> T;
}

/// Panics because an action's value was read as another type than it carries.
fn wrong_type(expected: Types, value: &Value) -> ! {
	panic!(
		"An input value could not be read as {}. The most likely cause is that the code reads an action of type {} as another type. Read it as the type the action was declared with in `Action::new`.",
		expected.tag(),
		Types::from(*value).tag()
	)
}

impl Extract<bool> for Value {
	fn extract(&self) -> bool {
		match self {
			Value::Bool(value) => *value,
			value => wrong_type(Types::Boolean, value),
		}
	}
}

impl Extract<f32> for Value {
	fn extract(&self) -> f32 {
		match self {
			Value::Float(value) => *value,
			value => wrong_type(Types::Float, value),
		}
	}
}

impl Extract<math::Quaternion> for Value {
	fn extract(&self) -> math::Quaternion {
		match self {
			Value::Quaternion(value) => *value,
			value => wrong_type(Types::Quaternion, value),
		}
	}
}

impl Extract<Axis2> for Value {
	fn extract(&self) -> Axis2 {
		match self {
			Value::Vector2(value) => *value,
			value => wrong_type(Types::Vector2, value),
		}
	}
}

impl Extract<Axis3> for Value {
	fn extract(&self) -> Axis3 {
		match self {
			Value::Vector3(value) => *value,
			value => wrong_type(Types::Vector3, value),
		}
	}
}

impl Extract<Circle> for Value {
	fn extract(&self) -> Circle {
		match self {
			Value::Circle(value) => *value,
			value => wrong_type(Types::Circle, value),
		}
	}
}

impl Extract<Sphere> for Value {
	fn extract(&self) -> Sphere {
		match self {
			Value::Sphere(value) => *value,
			value => wrong_type(Types::Sphere, value),
		}
	}
}

/// The `ValueMapping` struct binds a trigger value to the transform
/// used before action evaluation.
///
/// `From` implementations for values use [`Function::Linear`] as the default
/// transform, so callers can pass plain values when no custom mapping is needed.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct ValueMapping {
	pub(crate) function: Function,
	pub(crate) value: Value,
	/// The binding's own dead zone, or `None` to take its source's device class dead zone.
	pub(crate) dead_zone: Option<DeadZone>,
	/// The binding's own response curve exponent, or `None` to take its source's device class exponent.
	pub(crate) curve: Option<f32>,
	/// The binding's own press and release points, or `None` to take its source's device class actuation.
	pub(crate) actuation: Option<Actuation>,
	/// The axes the binding inverts.
	pub(crate) invert: Invert,
	/// The directions where a Vector2 or Circle source presses a Boolean action.
	pub(crate) field: Option<AngularField>,
}

/// The `Invert` struct names the axes a binding flips, such as a look stick's vertical axis for a player who expects
/// pushing up to look down.
///
/// Give it to a binding with [`ValueMapping::invert`]. See [Axis inversion](/docs/reference/input/value-mapping#axis-inversion).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct Invert {
	/// Whether a Float's value, or a Vector2's or Circle's `x`, changes sign.
	pub x: bool,
	/// Whether a Vector2's or Circle's `y` changes sign.
	pub y: bool,
}

/// The `ClassDefaults` struct holds what a device class's triggers take where a binding or an action sets none of its
/// own, such as a gamepad's dead zone and curve from the player's settings, or the keyboard's repeat timing.
///
/// Set them with [`InputCollector::set_float_dead_zone`], [`InputCollector::set_vector_dead_zone`],
/// [`InputCollector::set_response_curve`], [`InputCollector::set_actuation`], and [`InputCollector::set_repeat`].
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub(crate) struct ClassDefaults {
	/// The dead zone of Float values, such as triggers.
	pub(crate) float_dead_zone: Option<DeadZone>,
	/// The dead zone of Vector2 and Circle values, such as sticks.
	pub(crate) vector_dead_zone: Option<DeadZone>,
	pub(crate) curve: Option<f32>,
	pub(crate) actuation: Option<Actuation>,
	/// The timing held actions repeat at, where their [`Repeat`] mode sets none.
	pub(crate) repeat: Option<RepeatTiming>,
}

/// The `DeadZone` struct keeps a resting stick or trigger from moving anything, and lets a worn one still reach its
/// full value, for players whose controllers drift or whose hands can't push a stick all the way.
///
/// Give one to a binding with [`ValueMapping::dead_zone`], or to every stick or every analog trigger of a device class
/// with [`InputCollector::set_vector_dead_zone`] or [`InputCollector::set_float_dead_zone`]. See [Dead zones](/docs/reference/input/value-mapping#dead-zones).
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct DeadZone {
	/// The magnitude at and below which a value is zero.
	pub(crate) inner: f32,
	/// The magnitude at and above which a value has magnitude 1.
	pub(crate) outer: f32,
}

impl DeadZone {
	/// The dead zone from 0 to 1, which leaves every value as it is.
	pub const OFF: Self = Self { inner: 0.0, outer: 1.0 };

	/// Creates a dead zone that zeroes magnitudes up to `inner` and reaches magnitude 1 at `outer`, or returns why the
	/// bounds can't make one.
	pub fn new(inner: f32, outer: f32) -> Result<Self, String> {
		if (0.0..outer).contains(&inner) && outer <= 1.0 {
			Ok(Self { inner, outer })
		} else {
			Err(format!(
				"The dead zone from {inner} to {outer} can't be used. The most likely cause is bounds out of order or outside 0 to 1. Give an inner bound from 0 up to the outer one, and an outer bound of at most 1, such as 0.15 and 0.95."
			))
		}
	}

	/// The inner and outer bounds.
	pub fn bounds(self) -> (f32, f32) {
		(self.inner, self.outer)
	}

	/// The magnitude the scaled radial rule gives a value of `magnitude`: zero up to the inner bound, then rising to 1
	/// at the outer one.
	pub(crate) fn magnitude(self, magnitude: f32) -> f32 {
		if magnitude <= self.inner {
			0.0
		} else {
			((magnitude - self.inner) / (self.outer - self.inner)).min(1.0)
		}
	}
}

/// The `AngularField` struct lets a stick, or any two-axis source, press a Boolean action while it points one way, so
/// a stick can move through a menu as a D-pad does.
///
/// Give one to each binding with [`ValueMapping::field`]: four fields of half-width 45 make four directions, and
/// eight of half-width 22.5 make eight. How far the stick must be pushed comes from the binding's [`Actuation`]. See
/// [Angular fields](/docs/reference/input/value-mapping#angular-fields).
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct AngularField {
	/// The angle the field points at, in degrees counter-clockwise from right, in `[0, 360)`.
	center: f32,
	/// How far the field reaches on either side of its center, in degrees.
	half_width: f32,
	/// How far inside its half-width a released field needs the value before it presses, in degrees.
	margin: f32,
}

impl AngularField {
	/// Creates a field centered on `center` degrees, counter-clockwise from right with `y` up, reaching
	/// `half_width` degrees to either side, or returns why it can't make one.
	///
	/// Next, give it a margin with [`Self::margin`] to keep a stick held near a border from switching fields back and
	/// forth.
	pub fn new(center: f32, half_width: f32) -> Result<Self, String> {
		if !center.is_finite() || !(half_width > 0.0 && half_width <= 180.0) {
			return Err(format!(
				"The angular field centered on {center} with half-width {half_width} can't be used. The most likely cause is a half-width outside 0 to 180 degrees or a center that isn't a number. Give a finite center and a half-width above 0 and at most 180, such as 90 and 45."
			));
		}
		Ok(Self {
			center: center.rem_euclid(360.0),
			half_width,
			margin: 0.0,
		})
	}

	/// Makes a released field press only once the value points `margin` degrees inside its half-width, while it still
	/// releases at the half-width, so a stick resting on the border between two fields presses neither again and
	/// again. Returns why the margin can't be used.
	pub fn margin(self, margin: f32) -> Result<Self, String> {
		if !(margin >= 0.0 && margin < self.half_width) {
			return Err(format!(
				"The angular field margin {margin} can't be used with half-width {}. The most likely cause is a negative margin, or one that leaves the field nothing to press in. Give a margin from 0 up to less than the half-width, such as 10.",
				self.half_width
			));
		}
		Ok(Self { margin, ..self })
	}

	/// The center, the half-width, and the margin, in degrees.
	pub fn bounds(self) -> (f32, f32, f32) {
		(self.center, self.half_width, self.margin)
	}

	/// Returns whether a value at (`x`, `y`) holds the action pressed, given whether it was pressed and the points
	/// that decide how far the value must reach.
	pub(crate) fn pressed(self, x: f32, y: f32, actuation: Actuation, was_pressed: bool) -> bool {
		let magnitude = x.hypot(y);
		// The smaller of the two angles between the value and the center, from 0 to 180 degrees.
		let distance = {
			let apart = (y.atan2(x).to_degrees() - self.center).rem_euclid(360.0);
			apart.min(360.0 - apart)
		};
		if was_pressed {
			magnitude > actuation.release && distance <= self.half_width
		} else {
			let reach = self.half_width - self.margin;
			magnitude >= actuation.press && (distance < reach || reach >= 180.0)
		}
	}
}

/// The `Actuation` struct makes an analog trigger press a Boolean action once per pull, such as a gamepad's right
/// trigger that fires, so noise near rest and movement while held don't press it again.
///
/// Give one to a binding with [`ValueMapping::actuation`], or to every trigger of a device class with
/// [`InputCollector::set_actuation`]. See [Actuation](/docs/reference/input/value-mapping#actuation).
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Actuation {
	/// The magnitude at and above which a released action becomes `true`.
	pub(crate) press: f32,
	/// The magnitude at and below which a pressed action becomes `false`.
	pub(crate) release: f32,
}

impl Actuation {
	/// The points a binding takes when neither it nor its device class sets any: press at 0.55, release at 0.45.
	pub const DEFAULT: Self = Self {
		press: 0.55,
		release: 0.45,
	};

	/// Creates an actuation that presses at `press` and releases at `release`, or returns why the points can't make
	/// one.
	pub fn new(press: f32, release: f32) -> Result<Self, String> {
		if (0.0..press).contains(&release) && press <= 1.0 {
			Ok(Self { press, release })
		} else {
			Err(format!(
				"The actuation pressing at {press} and releasing at {release} can't be used. The most likely cause is points out of order or outside 0 to 1. Give a release point from 0 up to the press point, and a press point of at most 1, such as 0.55 and 0.45."
			))
		}
	}

	/// The press and release points.
	pub fn bounds(self) -> (f32, f32) {
		(self.press, self.release)
	}

	/// Returns whether a trigger at `magnitude` holds the action pressed, given whether it was pressed. Between the
	/// points the action keeps `was_pressed`, which is what keeps a held trigger from pressing again.
	pub(crate) fn pressed(self, magnitude: f32, was_pressed: bool) -> bool {
		if was_pressed {
			magnitude > self.release
		} else {
			magnitude >= self.press
		}
	}
}

impl ValueMapping {
	/// Creates a mapping from a transform function and a compatible input value.
	pub fn new<V: Into<Value>>(function: Function, value: V) -> Self {
		Self {
			function,
			value: value.into(),
			dead_zone: None,
			curve: None,
			actuation: None,
			invert: Invert { x: false, y: false },
			field: None,
		}
	}

	/// Gives this binding its own response curve exponent in place of its device class's: above 1 for finer control
	/// near rest, below 1 for quicker response off rest. 1 turns the curve off for the binding.
	///
	/// Panics when `exponent` isn't a finite number above 0.
	pub fn response_curve(mut self, exponent: f32) -> Self {
		assert!(
			exponent.is_finite() && exponent > 0.0,
			"The response curve exponent {exponent} can't shape a value. The most likely cause is a zero, negative, or unbounded exponent. Give a number above 0, such as 2."
		);
		self.curve = Some(exponent);
		self
	}

	/// Flips the axes `invert` names, such as `y` for a look stick. See
	/// [Axis inversion](/docs/reference/input/value-mapping#axis-inversion).
	pub fn invert(mut self, invert: Invert) -> Self {
		self.invert = invert;
		self
	}

	/// Gives this binding its own dead zone in place of its device class's, such as for a stick that needs a wider
	/// one. A [`DeadZone`] from 0 to 1 turns dead zones off for the binding.
	pub fn dead_zone(mut self, dead_zone: DeadZone) -> Self {
		self.dead_zone = Some(dead_zone);
		self
	}

	/// Gives this binding its own press and release points in place of its device class's, such as a lighter pull
	/// for a trigger that fires. See [Actuation](/docs/reference/input/value-mapping#actuation).
	pub fn actuation(mut self, actuation: Actuation) -> Self {
		self.actuation = Some(actuation);
		self
	}

	/// Makes a Vector2 or Circle source, such as a stick, press a Boolean action while it points into `field`, such as
	/// up for a menu. See [Angular fields](/docs/reference/input/value-mapping#angular-fields).
	pub fn field(mut self, field: AngularField) -> Self {
		self.field = Some(field);
		self
	}

	/// Replaces the transform function used by this mapping.
	pub fn function(mut self, function: Function) -> Self {
		self.function = function;
		self
	}

	/// Replaces the input value used by this mapping.
	pub fn value(mut self, value: Value) -> Self {
		self.value = value;
		self
	}
}

impl From<bool> for ValueMapping {
	fn from(val: bool) -> Self {
		ValueMapping::new(Function::Linear, val)
	}
}

impl From<Axis2> for ValueMapping {
	fn from(val: Axis2) -> Self {
		ValueMapping::new(Function::Linear, val)
	}
}

impl From<Axis3> for ValueMapping {
	fn from(val: Axis3) -> Self {
		ValueMapping::new(Function::Linear, val)
	}
}

impl From<Circle> for ValueMapping {
	fn from(val: Circle) -> Self {
		ValueMapping::new(Function::Linear, val)
	}
}

impl From<Sphere> for ValueMapping {
	fn from(val: Sphere) -> Self {
		ValueMapping::new(Function::Linear, val)
	}
}

impl From<Quaternion> for ValueMapping {
	fn from(val: Quaternion) -> Self {
		ValueMapping::new(Function::Linear, val)
	}
}

impl From<f32> for ValueMapping {
	fn from(val: f32) -> Self {
		ValueMapping::new(Function::Linear, val)
	}
}

impl From<Value> for ValueMapping {
	fn from(val: Value) -> Self {
		ValueMapping::new(Function::Linear, val)
	}
}

/// Identifies the stage of an input interaction.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum ActionPhase {
	/// A drag begins at the current source value.
	Started,
	/// A value changes. Ordinary actions and click snapshots also use this phase.
	#[default]
	Updated,
	/// A drag finishes on button release, carrying its final source value.
	Ended,
	/// An interaction is interrupted and must not be committed.
	Cancelled,
	/// A held value repeated; the value is the one it holds. Only [`TickPolicy::OnChangeAndRepeat`] actions emit it.
	Repeated,
}

#[derive(Clone, Debug)]
/// The `ActionEvent` struct carries resolved action input to application code.
///
/// Inspector clients can target a named action with a reflected [`Value`]
/// payload. Those posts use the same event channel as physical input.
pub struct ActionEvent {
	/// The seat that triggered the action event.
	seat_handle: SeatHandle,
	/// The handle of the action that triggered the event.
	handle: Handle,
	/// The value of the action that triggered the event.
	value: Value,
	/// Identifies the interaction stage for drag and cancellation handling.
	phase: ActionPhase,
}

impl ActionEvent {
	/// Creates an action event for dispatch through the input event channel.
	pub fn new(seat_handle: SeatHandle, handle: Handle, value: Value) -> Self {
		Self {
			seat_handle,
			handle,
			value,
			phase: ActionPhase::Updated,
		}
	}

	/// Creates an action event at a chosen interaction stage.
	pub(super) fn with_phase(seat_handle: SeatHandle, handle: Handle, value: Value, phase: ActionPhase) -> Self {
		Self {
			seat_handle,
			handle,
			value,
			phase,
		}
	}

	/// Reports an interaction its sink ended instead of a physical release.
	///
	/// A cancelled drag carries its last position; other actions carry their neutral
	/// value. Check it before committing
	/// an interaction that a release would normally complete, such as a drag.
	pub fn is_cancelled(&self) -> bool {
		self.phase == ActionPhase::Cancelled
	}

	/// Creates the event that reports an interrupted interaction.
	pub(super) fn cancelled(seat_handle: SeatHandle, handle: Handle, value: Value) -> Self {
		Self {
			seat_handle,
			handle,
			value,
			phase: ActionPhase::Cancelled,
		}
	}

	/// Returns the interaction stage. Use it to begin, update, or finish a drag.
	pub fn phase(&self) -> ActionPhase {
		self.phase
	}

	/// Returns the seat that produced the action value.
	pub fn seat_handle(&self) -> SeatHandle {
		self.seat_handle
	}

	/// Returns the action handle associated with the event.
	pub fn handle(&self) -> Handle {
		self.handle
	}

	/// Returns the resolved action value.
	pub fn value(&self) -> Value {
		self.value
	}
}

impl crate::core::messaging::message::Message for ActionEvent {}

impl crate::core::messaging::targeted_message::TargetedMessage for ActionEvent {
	type Payload = Value;

	fn from_handle_and_payload(handle: Handle, value: Self::Payload) -> Self {
		Self::new(SeatHandle::stub(), handle, value)
	}
}

#[cfg(test)]
mod tests;

// A tag preserves the index bits while proving construction nonzero without checked addition.
const HANDLE_TAG: std::num::NonZeroU32 = std::num::NonZeroU32::new(1 << 31)
	.expect("Input identity tag is invalid. Zero cannot mark an identity. Use a nonzero tag bit.");
