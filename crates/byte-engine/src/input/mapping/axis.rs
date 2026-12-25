//! Input-domain axis values used by device triggers and actions.

use std::ops::{Add, Mul};

use math::{NormalizationError, UnitVector, Vector};

/// The `Axis2` struct carries a two-channel input value such as a mouse delta or gamepad stick.
///
/// Use `Axis2` for device-relative values passed through [`super::super::Value`]. It
/// deliberately has no world-space meaning. Next, use it in a
/// [`super::trigger::TriggerDescription`] or an action [`super::super::ValueMapping`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Axis2 {
	/// The horizontal input channel.
	pub x: f32,
	/// The vertical input channel.
	pub y: f32,
}

impl Axis2 {
	/// Creates a two-channel input value from its horizontal and vertical components.
	pub const fn new(x: f32, y: f32) -> Self {
		Self { x, y }
	}

	/// Returns the neutral two-channel input value.
	pub const fn zero() -> Self {
		Self::new(0.0, 0.0)
	}

	/// Scales a non-zero axis to unit length while preserving a neutral axis.
	pub fn normalized(self) -> Self {
		let length_squared = self.x * self.x + self.y * self.y;
		if length_squared == 0.0 {
			return self;
		}

		let inverse_length = length_squared.sqrt().recip();
		Self::new(self.x * inverse_length, self.y * inverse_length)
	}
}

impl Add for Axis2 {
	type Output = Self;

	fn add(self, rhs: Self) -> Self::Output {
		Self::new(self.x + rhs.x, self.y + rhs.y)
	}
}

/// The `Axis3` struct carries a three-channel input value such as a headset position or directional command.
///
/// Use `Axis3` for device-relative values passed through [`super::super::Value`]. It
/// deliberately has no world-space meaning. Next, use it in a
/// [`super::trigger::TriggerDescription`] or an action [`super::super::ValueMapping`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Axis3 {
	/// The first input channel, conventionally horizontal.
	pub x: f32,
	/// The second input channel, conventionally vertical.
	pub y: f32,
	/// The third input channel, conventionally depth.
	pub z: f32,
}

impl Axis3 {
	/// Creates a three-channel input value from its components.
	pub const fn new(x: f32, y: f32, z: f32) -> Self {
		Self { x, y, z }
	}

	/// Returns the neutral three-channel input value.
	pub const fn zero() -> Self {
		Self::new(0.0, 0.0, 0.0)
	}

	/// Scales a non-zero axis to unit length while preserving a neutral axis.
	pub fn normalized(self) -> Self {
		let length_squared = self.x * self.x + self.y * self.y + self.z * self.z;
		if length_squared == 0.0 {
			return self;
		}

		let inverse_length = length_squared.sqrt().recip();
		Self::new(self.x * inverse_length, self.y * inverse_length, self.z * inverse_length)
	}
}

impl Add for Axis3 {
	type Output = Self;

	fn add(self, rhs: Self) -> Self::Output {
		Self::new(self.x + rhs.x, self.y + rhs.y, self.z + rhs.z)
	}
}

impl Mul for Axis3 {
	type Output = Self;

	fn mul(self, rhs: Self) -> Self::Output {
		Self::new(self.x * rhs.x, self.y * rhs.y, self.z * rhs.z)
	}
}

impl From<UnitVector> for Axis3 {
	fn from(value: UnitVector) -> Self {
		Self::new(value.x(), value.y(), value.z())
	}
}

impl TryFrom<Axis3> for UnitVector {
	type Error = NormalizationError;

	fn try_from(value: Axis3) -> Result<Self, NormalizationError> {
		Vector::new(value.x, value.y, value.z).normalized()
	}
}

/// The `Circle` struct carries a two-channel input value that never leaves the unit circle, such as a gamepad stick.
///
/// Use `Circle` in place of [`Axis2`] when a control's value is bounded to length 1, so the code that reads it can rely
/// on that bound instead of clamping it again. Next, register it with a
/// [`super::trigger::TriggerDescription`] or declare a [`super::super::Types::Circle`] action. See
/// [Vector values](/docs/reference/input#vector-values).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Circle {
	// Private so every value passes through the bound in `new`.
	x: f32,
	y: f32,
}

impl Circle {
	/// Creates a value from its components, scaled along their direction to length 1 when they are longer.
	pub fn new(x: f32, y: f32) -> Self {
		let [x, y] = bounded([x, y]);
		Self { x, y }
	}

	/// Returns the neutral value at the circle's center.
	pub const fn zero() -> Self {
		Self { x: 0.0, y: 0.0 }
	}

	/// Returns the horizontal channel.
	pub const fn x(self) -> f32 {
		self.x
	}

	/// Returns the vertical channel.
	pub const fn y(self) -> f32 {
		self.y
	}
}

impl From<Axis2> for Circle {
	fn from(value: Axis2) -> Self {
		Self::new(value.x, value.y)
	}
}

impl From<Circle> for Axis2 {
	fn from(value: Circle) -> Self {
		Self::new(value.x, value.y)
	}
}

/// The `Sphere` struct carries a three-channel input value that never leaves the unit sphere, such as a direction.
///
/// Use `Sphere` in place of [`Axis3`] when a value is bounded to length 1, so the code that reads it can rely on that
/// bound instead of clamping it again. Next, register it with a [`super::trigger::TriggerDescription`] or declare a
/// [`super::super::Types::Sphere`] action. See [Vector values](/docs/reference/input#vector-values).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Sphere {
	// Private so every value passes through the bound in `new`.
	x: f32,
	y: f32,
	z: f32,
}

impl Sphere {
	/// Creates a value from its components, scaled along their direction to length 1 when they are longer.
	pub fn new(x: f32, y: f32, z: f32) -> Self {
		let [x, y, z] = bounded([x, y, z]);
		Self { x, y, z }
	}

	/// Returns the neutral value at the sphere's center.
	pub const fn zero() -> Self {
		Self { x: 0.0, y: 0.0, z: 0.0 }
	}

	/// Returns the first channel, conventionally horizontal.
	pub const fn x(self) -> f32 {
		self.x
	}

	/// Returns the second channel, conventionally vertical.
	pub const fn y(self) -> f32 {
		self.y
	}

	/// Returns the third channel, conventionally depth.
	pub const fn z(self) -> f32 {
		self.z
	}
}

impl From<Axis3> for Sphere {
	fn from(value: Axis3) -> Self {
		Self::new(value.x, value.y, value.z)
	}
}

impl From<Sphere> for Axis3 {
	fn from(value: Sphere) -> Self {
		Self::new(value.x, value.y, value.z)
	}
}

/// Scales `components` along their direction to length 1 when they are longer, and keeps them otherwise.
/// Non-finite inputs collapse to zero so bounded axis types never carry `NaN` or infinities.
fn bounded<const N: usize>(components: [f32; N]) -> [f32; N] {
	if !components.iter().all(|component| component.is_finite()) {
		return [0.0; N];
	}
	let length_squared: f64 = components
		.iter()
		.map(|&component| {
			let value = f64::from(component);
			value * value
		})
		.sum();
	if length_squared <= 1.0 {
		return components;
	}
	let length = length_squared.sqrt();
	components.map(|component| (f64::from(component) / length) as f32)
}

#[cfg(test)]
mod tests {
	use super::{Axis2, Axis3, Circle, Sphere};

	#[test]
	fn normalization_preserves_neutral_axes() {
		assert_eq!(Axis2::zero().normalized(), Axis2::zero());
		assert_eq!(Axis3::zero().normalized(), Axis3::zero());
	}

	#[test]
	fn bounded_values_keep_short_components_and_scale_long_ones_to_length_one() {
		assert_eq!(Circle::new(0.3, -0.4), Circle::from(Axis2::new(0.3, -0.4)));
		assert_eq!((Circle::new(0.3, -0.4).x(), Circle::new(0.3, -0.4).y()), (0.3, -0.4));
		let corner = Circle::new(3.0, 4.0);
		assert!(
			(corner.x() - 0.6).abs() < 1e-6 && (corner.y() - 0.8).abs() < 1e-6,
			"{corner:?}"
		);
		let far = Sphere::new(0.0, 0.0, -5.0);
		assert_eq!((far.x(), far.y(), far.z()), (0.0, 0.0, -1.0));
		assert_eq!(Sphere::new(0.1, 0.2, 0.3), Sphere::from(Axis3::new(0.1, 0.2, 0.3)));
	}

	#[test]
	fn bounded_values_handle_huge_magnitudes_and_reject_non_finite_components() {
		// Values whose square overflows f32 still normalize cleanly along their direction.
		let huge_circle = Circle::new(1e20, 0.0);
		assert_eq!((huge_circle.x(), huge_circle.y()), (1.0, 0.0));
		let max_circle = Circle::new(f32::MAX, f32::MAX);
		assert!(max_circle.x().is_finite() && max_circle.y().is_finite());
		assert!(((max_circle.x().hypot(max_circle.y())) - 1.0).abs() < 1e-5);

		let huge_sphere = Sphere::new(0.0, -1e30, 0.0);
		assert_eq!((huge_sphere.x(), huge_sphere.y(), huge_sphere.z()), (0.0, -1.0, 0.0));

		// Non-finite inputs collapse to zero rather than propagating NaN or infinity.
		assert_eq!(Circle::new(f32::NAN, 0.5), Circle::zero());
		assert_eq!(Circle::new(f32::INFINITY, 0.0), Circle::zero());
		assert_eq!(Sphere::new(0.0, f32::NEG_INFINITY, 0.0), Sphere::zero());
		assert_eq!(Sphere::new(f32::NAN, f32::NAN, f32::NAN), Sphere::zero());
	}
}
