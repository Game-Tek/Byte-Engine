//! Device-independent input: source events record into [`InputCollector`], and layered [`InputSink`]s pull and [`Capture::Captured`] actions per tick.
//! Handles are nonzero 31-bit registration indices; reuse declarations across ticks. [`Value`] is the runtime-erased payload.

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

/// Value representation accepted by triggers and actions; serializes as the reflected [`Value`] `type` tag.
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
/// Erased device and action value carried through the non-generic input runtime.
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
		let check_finite = |components: &[f32], kind: &str| {
			if components.iter().all(|component| component.is_finite()) {
				Ok(())
			} else {
				Err(format!(
					"Input {kind} value is invalid. The most likely cause is a NaN or infinite component. Send finite floating-point numbers."
				))
			}
		};
		Ok(match value {
			SerializableValue::Boolean(value) => Self::Bool(value),
			SerializableValue::Unicode(value) => Self::Unicode(value),
			SerializableValue::Float(value) => {
				check_finite(&[value], "Float")?;
				Self::Float(value)
			}
			SerializableValue::Integer(value) => Self::Int(value),
			SerializableValue::Rgba([r, g, b, a]) => {
				check_finite(&[r, g, b, a], "Rgba")?;
				Self::Rgba(RGBA::new(r, g, b, a))
			}
			SerializableValue::Vector2([x, y]) => {
				check_finite(&[x, y], "Vector2")?;
				Self::Vector2(Axis2::new(x, y))
			}
			SerializableValue::Vector3([x, y, z]) => {
				check_finite(&[x, y, z], "Vector3")?;
				Self::Vector3(Axis3::new(x, y, z))
			}
			SerializableValue::Quaternion([x, y, z, w]) => {
				check_finite(&[x, y, z, w], "Quaternion")?;
				let norm_squared = f64::from(x) * f64::from(x)
					+ f64::from(y) * f64::from(y)
					+ f64::from(z) * f64::from(z)
					+ f64::from(w) * f64::from(w);
				if norm_squared == 0.0 || !norm_squared.is_finite() {
					return Err(
						"Input Quaternion value is invalid. The most likely cause is a zero-length quaternion. Send a non-zero finite quaternion, such as [0, 0, 0, 1]."
							.to_string(),
					);
				}
				Self::Quaternion(Quaternion::new(x, y, z, w))
			}
			SerializableValue::Circle([x, y]) => {
				check_finite(&[x, y], "Circle")?;
				Self::Circle(Circle::new(x, y))
			}
			SerializableValue::Sphere([x, y, z]) => {
				check_finite(&[x, y, z], "Sphere")?;
				Self::Sphere(Sphere::new(x, y, z))
			}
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

macro_rules! impl_from_value {
	($($ty:ty => $variant:ident),+ $(,)?) => {
		$(
			impl From<$ty> for Value {
				fn from(val: $ty) -> Self {
					Value::$variant(val)
				}
			}
		)+
	};
}

impl_from_value!(
	bool => Bool,
	char => Unicode,
	f32 => Float,
	i32 => Int,
	RGBA => Rgba,
	Axis2 => Vector2,
	Axis3 => Vector3,
	Quaternion => Quaternion,
	Circle => Circle,
	Sphere => Sphere,
);

impl Value {
	/// Returns `true` when equal to its type's neutral value (used by `TickPolicy::WhileActive`).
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

/// How an input value is transformed before action evaluation.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Function {
	/// Passes the mapped value through without curve-specific remapping.
	Linear,
	/// Maps a 2D point to a 3D point on a sphere.
	Sphere,
}

/// Controls how frequently an action emits events (event-driven vs poll-driven).
#[derive(Copy, Clone, Debug, PartialEq, Default)]
pub enum TickPolicy {
	/// Emits events only when a trigger value changes. This is the default.
	#[default]
	OnChange,
	/// Emits on change and periodically while held via [`Repeat`] with [`ActionPhase::Repeated`].
	OnChangeAndRepeat(Repeat),
	/// Emits every frame while the resolved value is non-default.
	WhileActive,
	/// Emits events every frame, regardless of the action's current value.
	Always,
}

/// Recovers a typed value from an erased runtime [`Value`].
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

macro_rules! impl_extract_value {
	($($ty:ty => $variant:ident, $kind:ident),+ $(,)?) => {
		$(
			impl Extract<$ty> for Value {
				fn extract(&self) -> $ty {
					match self {
						Value::$variant(value) => *value,
						value => wrong_type(Types::$kind, value),
					}
				}
			}
		)+
	};
}

impl_extract_value!(
	bool => Bool, Boolean,
	f32 => Float, Float,
	math::Quaternion => Quaternion, Quaternion,
	Axis2 => Vector2, Vector2,
	Axis3 => Vector3, Vector3,
	Circle => Circle, Circle,
	Sphere => Sphere, Sphere,
);

/// Trigger value transform applied before action evaluation; `From` defaults to [`Function::Linear`].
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

/// Axes flipped by a binding via [`ValueMapping::invert`].
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct Invert {
	/// Whether a Float's value, or a Vector2's or Circle's `x`, changes sign.
	pub x: bool,
	/// Whether a Vector2's or Circle's `y` changes sign.
	pub y: bool,
}

/// Per-device-class fallback settings (dead zones, curve, actuation, repeat) used when a binding omits its own.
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

/// Radial dead zone eliminating stick/trigger drift below `inner` and saturating to 1 at `outer`.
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

	/// Creates a dead zone (`0 <= inner < outer <= 1`), or returns an error describing invalid bounds.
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

	/// Applies scaled radial remapping: 0 up to `inner`, rising linearly to 1 at `outer`.
	pub(crate) fn magnitude(self, magnitude: f32) -> f32 {
		if magnitude <= self.inner {
			0.0
		} else {
			((magnitude - self.inner) / (self.outer - self.inner)).min(1.0)
		}
	}
}

/// Directional sector letting a 2-axis source actuate a Boolean action via [`ValueMapping::field`] and [`Actuation`].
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
	/// Creates a field at `center` degrees (CCW from right) with `half_width` in `(0, 180]`; add hysteresis via [`Self::margin`].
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

	/// Adds entry hysteresis `margin` (degrees inside `half_width`) so sticks near a border don't chatter.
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

	/// Returns whether `(x, y)` holds the field pressed using actuation and angular hysteresis.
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

/// Hysteresis thresholds for converting an analog trigger into a single Boolean press without chatter.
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

	/// Creates an actuation (`0 <= release < press <= 1`), or returns an error for invalid bounds.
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

	/// Applies press/release hysteresis so values between thresholds preserve `was_pressed`.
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

	/// Overrides the device class response curve exponent (> 0; 1 disables); panics if non-finite or <= 0.
	pub fn response_curve(mut self, exponent: f32) -> Self {
		assert!(
			exponent.is_finite() && exponent > 0.0,
			"The response curve exponent {exponent} can't shape a value. The most likely cause is a zero, negative, or unbounded exponent. Give a number above 0, such as 2."
		);
		self.curve = Some(exponent);
		self
	}

	/// Flips the axes specified by `invert`.
	pub fn invert(mut self, invert: Invert) -> Self {
		self.invert = invert;
		self
	}

	/// Overrides the device class dead zone (`DeadZone::OFF` disables it for this binding).
	pub fn dead_zone(mut self, dead_zone: DeadZone) -> Self {
		self.dead_zone = Some(dead_zone);
		self
	}

	/// Overrides the device class press/release actuation thresholds for this binding.
	pub fn actuation(mut self, actuation: Actuation) -> Self {
		self.actuation = Some(actuation);
		self
	}

	/// Maps a 2-axis source pointing into `field` to a Boolean press.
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

macro_rules! impl_from_value_mapping {
	($($ty:ty),+ $(,)?) => {
		$(
			impl From<$ty> for ValueMapping {
				fn from(val: $ty) -> Self {
					ValueMapping::new(Function::Linear, val)
				}
			}
		)+
	};
}

impl_from_value_mapping!(bool, char, Axis2, Axis3, Circle, Sphere, Quaternion, f32, Value);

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
/// Resolved action input dispatched to application code (also used by inspector reflected [`Value`] posts).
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

	/// Returns `true` when the sink cancelled the interaction instead of a physical release; do not commit drags.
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
