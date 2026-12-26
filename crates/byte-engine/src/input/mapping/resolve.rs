//! Pure conversion of control values into an action's value type.
//!
//! The caller supplies `read`, which returns the control values its sink may
//! see. Nothing here touches the queue or the registry.

use std::f32::consts::PI;

use super::super::mapping::{Claims, TriggerMapping};
use super::super::queue::Record;
use super::super::{Actuation, Axis2, Axis3, Circle, ClassDefaults, DeadZone, Function, Invert, Types, Value};

/// Resolves one action value from the record driving `mapping` and the visible control state.
///
/// `was` is the action's value for the record's seat and device before this record, which a Float turning into a
/// Boolean needs to keep its state between its [actuation](super::super::Actuation) points.
#[allow(clippy::too_many_arguments)]
pub(in super::super) fn resolve_value<'records>(
	kind: Types,
	mappings: &[TriggerMapping],
	mapping: &TriggerMapping,
	record: &Record,
	analog: &[ClassDefaults],
	was: Option<Value>,
	claims: Claims,
	read: &impl Fn(u32) -> Option<&'records Record>,
) -> Option<Value> {
	// A gated binding converts the source value visible at the button's place in the queue.
	// A source event already supplies the visible sample; button events still need their snapshot lookup.
	let record = if mapping.gated() && mapping.source != record.trigger {
		read(mapping.source)?
	} else {
		record
	};
	// An analog value is shaped by its binding's dead zone, curve, and inversion, or its device class's, before it
	// converts. A value nothing shapes skips the copy.
	let class = analog.get(mapping.class as usize).copied().unwrap_or_default();
	let own = &mapping.mapping;
	let shaped;
	let record = match record.value {
		Value::Float(_) | Value::Vector2(_) | Value::Circle(_) => {
			// A device class keeps its triggers' dead zone apart from its sticks'.
			let class_dead_zone = match record.value {
				Value::Float(_) => class.float_dead_zone,
				_ => class.vector_dead_zone,
			};
			let dead_zone = own.dead_zone.or(class_dead_zone);
			let curve = own.curve.or(class.curve).filter(|exponent| *exponent != 1.0);
			if dead_zone.is_none() && curve.is_none() && own.invert == Invert::default() {
				record
			} else {
				let mut copy = *record;
				copy.value = shape(record.value, dead_zone, curve, own.invert);
				shaped = copy;
				&shaped
			}
		}
		_ => record,
	};
	match kind {
		Types::Boolean => match record.value {
			Value::Bool(value) => Some(Value::Bool(value)),
			// The binding follows only the character it's mapped to, so typing it is a press.
			Value::Unicode(_) if matches!(own.value, Value::Unicode(_)) => Some(Value::Bool(true)),
			Value::Float(value) => {
				let actuation = own.actuation.or(class.actuation).unwrap_or(Actuation::DEFAULT);
				Some(Value::Bool(actuation.pressed(value.abs(), was == Some(Value::Bool(true)))))
			}
			// A two-axis source presses while it points into its binding's angular field.
			Value::Vector2(_) | Value::Circle(_) => {
				let field = own.field.or_else(unsupported_conversion)?;
				let value = planar(record.value)?;
				let actuation = own.actuation.or(class.actuation).unwrap_or(Actuation::DEFAULT);
				Some(Value::Bool(field.pressed(
					value.x,
					value.y,
					actuation,
					was == Some(Value::Bool(true)),
				)))
			}
			_ => unsupported_conversion(),
		},
		Types::Unicode => match record.value {
			Value::Unicode(value) => Some(Value::Unicode(value)),
			_ => unsupported_conversion(),
		},
		Types::Float => resolve_float(mappings, mapping, record, claims, read).map(Value::Float),
		// A bounded action resolves as its vector does, then takes the bound.
		Types::Vector2 => resolve_vector2(mappings, record, claims, read).map(Value::Vector2),
		Types::Circle => resolve_vector2(mappings, record, claims, read).map(|value| Value::Circle(value.into())),
		Types::Vector3 => resolve_vector3(mappings, mapping, record, claims, read).map(Value::Vector3),
		Types::Sphere => resolve_vector3(mappings, mapping, record, claims, read).map(|value| Value::Sphere(value.into())),
		Types::Quaternion => match record.value {
			Value::Quaternion(value) => Some(Value::Quaternion(value)),
			_ => unsupported_conversion(),
		},
		_ => unsupported_conversion(),
	}
}

/// Shapes a Float, Vector2, or Circle `value`: its magnitude passes `dead_zone`, then becomes its `curve` power, keeping the
/// value's direction or sign, and then the axes `invert` names change sign. Other values pass through.
fn shape(value: Value, dead_zone: Option<DeadZone>, curve: Option<f32>, invert: Invert) -> Value {
	let (x, y) = match value {
		Value::Float(x) => (x, 0.0),
		Value::Vector2(value) => (value.x, value.y),
		Value::Circle(value) => (value.x(), value.y()),
		value => return value,
	};
	let magnitude = x.hypot(y);
	let shaped = dead_zone.map_or(magnitude, |dead_zone| dead_zone.magnitude(magnitude));
	let shaped = curve.map_or(shaped, |exponent| shaped.powf(exponent));
	// A value at rest has no direction to keep.
	let scale = if magnitude > 0.0 { shaped / magnitude } else { 0.0 };
	let sign = |inverted: bool| if inverted { -scale } else { scale };
	match value {
		Value::Float(_) => Value::Float(x * sign(invert.x)),
		Value::Circle(_) => Value::Circle(Circle::new(x * sign(invert.x), y * sign(invert.y))),
		_ => Value::Vector2(Axis2::new(x * sign(invert.x), y * sign(invert.y))),
	}
}

/// Resolves a scalar, giving the most recently pressed boolean binding priority.
fn resolve_float<'records>(
	mappings: &[TriggerMapping],
	mapping: &TriggerMapping,
	record: &Record,
	claims: Claims,
	read: &impl Fn(u32) -> Option<&'records Record>,
) -> Option<f32> {
	match record.value {
		Value::Bool(record_value) => {
			// Opposing scalar bindings follow the most recently pressed control.
			if let Some((active_mapping, _)) =
				active_boolean_mappings(mappings, claims, read).max_by_key(|(_, record)| record.sequence)
			{
				Some(value_as_float(active_mapping.mapping.value, true))
			} else {
				Some(value_as_float(mapping.mapping.value, record_value))
			}
		}
		Value::Float(value) => Some(value),
		_ => unsupported_conversion(),
	}
}

/// Applies one boolean binding to a scalar output.
fn value_as_float(value: Value, record_value: bool) -> f32 {
	match value {
		Value::Bool(value) => u32::from(value) as f32,
		Value::Unicode(_) => 0.0,
		Value::Float(value) => value * u32::from(record_value) as f32,
		Value::Int(value) => value as f32,
		Value::Rgba(value) => value.r,
		Value::Vector2(value) => value.x,
		Value::Vector3(value) => value.x,
		Value::Quaternion(value) => value[0],
		Value::Circle(value) => value.x(),
		Value::Sphere(value) => value.x(),
	}
}

/// Combines active directional bindings or converts a recorded vector, bounded or not, to two channels.
fn resolve_vector2<'records>(
	mappings: &[TriggerMapping],
	record: &Record,
	claims: Claims,
	read: &impl Fn(u32) -> Option<&'records Record>,
) -> Option<Axis2> {
	match record.value {
		Value::Bool(_) => {
			let value = active_boolean_mappings(mappings, claims, read).fold(Axis2::zero(), |sum, (mapping, _)| {
				planar(mapping.mapping.value).map_or(sum, |value| sum + value)
			});
			Some(value.normalized())
		}
		// Three channels keep `x` and `y`.
		value => planar(value)
			.or_else(|| spatial(value).map(|value| Axis2::new(value.x, value.y)))
			.or_else(unsupported_conversion),
	}
}

/// Reads a two-channel value, bounded or not.
fn planar(value: Value) -> Option<Axis2> {
	match value {
		Value::Vector2(value) => Some(value),
		Value::Circle(value) => Some(value.into()),
		_ => None,
	}
}

/// Reads a three-channel value, bounded or not.
fn spatial(value: Value) -> Option<Axis3> {
	match value {
		Value::Vector3(value) => Some(value),
		Value::Sphere(value) => Some(value.into()),
		_ => None,
	}
}

/// Combines directional bindings or applies the configured spherical projection.
fn resolve_vector3<'records>(
	mappings: &[TriggerMapping],
	mapping: &TriggerMapping,
	record: &Record,
	claims: Claims,
	read: &impl Fn(u32) -> Option<&'records Record>,
) -> Option<Axis3> {
	match record.value {
		Value::Bool(_) => {
			let value = active_boolean_mappings(mappings, claims, read).fold(Axis3::zero(), |sum, (mapping, _)| {
				spatial(mapping.mapping.value).map_or(sum, |value| sum + value)
			});
			Some(value.normalized())
		}
		// Only the spherical projection lifts two channels to three.
		value => spatial(value).or_else(
			|| match (planar(value), mapping.mapping.function, spatial(mapping.mapping.value)) {
				(Some(value), Function::Sphere, Some(transformation)) => {
					let x_angle = value.x * PI;
					let y_angle = value.y * PI * 0.5;
					let direction = Axis3::new(x_angle.sin() * y_angle.cos(), y_angle.sin(), x_angle.cos() * y_angle.cos());
					Some(direction * transformation)
				}
				_ => unsupported_conversion(),
			},
		),
	}
}

/// Borrows active bindings directly; vector sums and scalar priority need no scratch storage.
fn active_boolean_mappings<'a, 'records: 'a>(
	mappings: &'a [TriggerMapping],
	claims: Claims<'a>,
	read: &'a impl Fn(u32) -> Option<&'records Record>,
) -> impl Iterator<Item = (&'a TriggerMapping, &'records Record)> + 'a {
	mappings.iter().filter_map(move |mapping| {
		let record = read(mapping.source)?;
		// A claimed key is down, but only for the bindings of the combination that claimed it.
		(record.value == Value::Bool(true) && claims.drives(mapping)).then_some((mapping, record))
	})
}

/// Reports a binding whose value cannot be converted to the requested output type.
fn unsupported_conversion<T>() -> Option<T> {
	log::error!(
		"Input action conversion is not implemented for this value combination. The most likely cause is that a trigger mapping produces a value that the action output type cannot accept. See {}.",
		crate::online_docs_url("reference/input")
	);
	None
}
