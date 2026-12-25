/// The `Transform` struct stores an entity's world location, scale, and orientation.
///
/// Use this type for gameplay entities that implement [`crate::simulation::space::Transformable`].
/// Facet serializes it as `position: [x, y, z]`, `scale: [x, y, z]`, and
/// `orientation: [x, y, z, w]`. Deserialization fills a missing field with the
/// identity's value and rejects unknown fields, non-finite components, and
/// invalid orientations.
#[derive(Debug, Clone, PartialEq, facet::Facet)]
#[facet(opaque, proxy = SerializableTransform)]
pub struct Transform {
	position: Point,
	scale: Scale,
	orientation: Orientation,
}

/// The `SerializableTransform` struct defines the checked reflection boundary for engine transforms.
///
/// A missing field takes the identity's value, so a payload names only what it changes. Facet reads it for the
/// inspector, and serde for levels and for the inspector's `transform` property.
#[derive(facet::Facet, serde::Deserialize, serde::Serialize)]
#[facet(deny_unknown_fields)]
#[serde(deny_unknown_fields)]
pub(crate) struct SerializableTransform {
	#[facet(default = [0.0f32; 3])]
	#[serde(default)]
	pub(crate) position: [f32; 3],
	#[facet(default = [1.0f32; 3])]
	#[serde(default = "identity_scale")]
	pub(crate) scale: [f32; 3],
	#[facet(default = [0.0f32, 0.0, 0.0, 1.0])]
	#[serde(default = "identity_orientation")]
	pub(crate) orientation: [f32; 4],
}

fn identity_scale() -> [f32; 3] {
	[1.0; 3]
}

fn identity_orientation() -> [f32; 4] {
	[0.0, 0.0, 0.0, 1.0]
}

impl TryFrom<SerializableTransform> for Transform {
	type Error = String;

	fn try_from(value: SerializableTransform) -> Result<Self, Self::Error> {
		if !value.position.into_iter().all(f32::is_finite)
			|| !value.scale.into_iter().all(f32::is_finite)
			|| !value.orientation.into_iter().all(f32::is_finite)
		{
			return Err(
				"Transform payload is invalid. The most likely cause is that a position, scale, or orientation component is not finite."
					.to_string(),
			);
		}

		let [x, y, z, w] = value.orientation;
		let orientation = Orientation::try_from_maths(math::Quaternion::new(x, y, z, w)).map_err(|error| {
			format!(
				"Transform orientation is invalid. The most likely cause is that the quaternion is zero-length or non-finite: {error}"
			)
		})?;
		let [x, y, z] = value.position;
		let position = Point::new(x, y, z);
		let [x, y, z] = value.scale;

		Ok(Self::new(position, Scale::new(x, y, z), orientation))
	}
}

impl From<&Transform> for SerializableTransform {
	fn from(value: &Transform) -> Self {
		let orientation = value.orientation.into_maths();
		Self {
			position: [value.position.x(), value.position.y(), value.position.z()],
			scale: [value.scale.x(), value.scale.y(), value.scale.z()],
			orientation: [orientation.x, orientation.y, orientation.z, orientation.w],
		}
	}
}

/// A transform serializes in its payload's shape, as the inspector's `transform` property shows it.
impl serde::Serialize for Transform {
	fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
		SerializableTransform::from(self).serialize(serializer)
	}
}

/// A transform deserializes from its payload's shape, with the same defaults and checks as a posted one.
impl<'de> serde::Deserialize<'de> for Transform {
	fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
		Transform::try_from(SerializableTransform::deserialize(deserializer)?).map_err(serde::de::Error::custom)
	}
}

impl Default for Transform {
	fn default() -> Self {
		Self::identity()
	}
}

impl Transform {
	/// Creates an identity transform at the world origin.
	pub fn identity() -> Self {
		Self::new(Point::origin(), Scale::identity(), Orientation::identity())
	}

	/// Creates a transform from a world position, scale, and orientation.
	pub fn new(position: Point, scale: Scale, orientation: Orientation) -> Self {
		Self {
			position,
			scale,
			orientation,
		}
	}

	/// Returns this transform with a replacement world position.
	pub fn position(self, position: Point) -> Self {
		Self { position, ..self }
	}

	/// Returns this transform with a replacement orientation.
	pub fn rotation(self, orientation: Orientation) -> Self {
		Self { orientation, ..self }
	}

	/// Creates an identity-oriented transform at `position`.
	pub fn from_position(position: Point) -> Self {
		Self::new(position, Scale::identity(), Orientation::identity())
	}

	/// Creates a transform that changes only the scale.
	pub fn from_scale(scale: Scale) -> Self {
		Self::new(Point::origin(), scale, Orientation::identity())
	}

	/// Creates a transform that changes only the orientation.
	pub fn from_rotation(orientation: Orientation) -> Self {
		Self::new(Point::origin(), Scale::identity(), orientation)
	}

	/// Returns `local`, a transform relative to this one, as a transform in the space this one is in.
	///
	/// Spawning uses it to place a prefab's entities at their instance. Scale composes axis by axis, so a non-uniform
	/// scale combined with a rotated `local` keeps each axis's scale instead of shearing.
	pub fn compose(&self, local: &Self) -> Self {
		let offset = self
			.orientation
			.rotate_vector(self.scale * (local.position - Point::origin()));
		Self::new(
			self.position + offset,
			self.scale * local.scale,
			self.orientation.compose(local.orientation),
		)
	}

	/// Returns this transform relative to `parent`, so that `parent.compose(&relative)` places it back here.
	///
	/// Use it to find the offset that keeps something where it is when it starts to follow `parent`, such as the
	/// offset of an [`Anchor`](crate::gameplay::Anchor). Any axis where `parent` has a zero or degenerate scale maps
	/// to zero instead of producing non-finite values.
	pub fn relative_to(&self, parent: &Self) -> Self {
		let turn_back = parent.orientation.inverse();
		let safe_recip = |axis: f32| {
			if axis == 0.0 || !axis.is_finite() {
				0.0
			} else {
				let inv = axis.recip();
				if inv.is_finite() { inv } else { 0.0 }
			}
		};
		let scale = Scale::new(
			safe_recip(parent.scale.x()),
			safe_recip(parent.scale.y()),
			safe_recip(parent.scale.z()),
		);
		Self::new(
			Point::origin() + scale * turn_back.rotate_vector(self.position - parent.position),
			scale * self.scale,
			turn_back.compose(self.orientation),
		)
	}

	/// Builds the renderer-facing affine matrix with scale applied before rotation and translation.
	pub fn get_matrix(&self) -> Matrix {
		Matrix::from_translation(self.position.into_maths())
			* self.orientation.into_matrix()
			* Matrix::from_scale(self.scale.into_maths())
	}

	/// Replaces the world position.
	pub fn set_position(&mut self, position: Point) {
		self.position = position;
	}

	/// Returns the world position.
	pub fn get_position(&self) -> Point {
		self.position
	}

	/// Replaces the scale.
	pub fn set_scale(&mut self, scale: Scale) {
		self.scale = scale;
	}

	/// Returns the scale.
	pub fn scale(&self) -> Scale {
		self.scale
	}

	/// Replaces the orientation.
	pub fn set_orientation(&mut self, orientation: Orientation) {
		self.orientation = orientation;
	}

	/// Returns the orientation.
	pub fn get_orientation(&self) -> Orientation {
		self.orientation
	}

	/// Returns the transform `alpha` of the way from this one to `target`.
	///
	/// Position and scale move in a straight line and the orientation follows the shortest arc, so a display can
	/// show where an object was between two simulation samples. `alpha` is expected in `0..=1`.
	pub fn interpolate(&self, target: &Self, alpha: f32) -> Self {
		let orientation = maths_rs::slerp(self.orientation.into_maths(), target.orientation.into_maths(), alpha);
		Self::new(
			Point::from_maths(maths_rs::lerp(
				self.position.into_maths(),
				target.position.into_maths(),
				alpha,
			)),
			Scale::from_maths(maths_rs::lerp(self.scale.into_maths(), target.scale.into_maths(), alpha)),
			Orientation::try_from_maths(orientation).unwrap_or(target.orientation),
		)
	}
}

impl From<&Transform> for Matrix {
	fn from(transform: &Transform) -> Self {
		transform.get_matrix()
	}
}

impl Positionable for Transform {
	fn position(&self) -> Point {
		self.position
	}

	fn set_position(&mut self, position: Point) {
		self.position = position;
	}
}

impl Orientable for Transform {
	fn orientation(&self) -> Orientation {
		self.orientation
	}

	fn set_orientation(&mut self, orientation: Orientation) {
		self.orientation = orientation;
	}
}

/// The `TransformationUpdate` type keeps transform creation and replacement on one typed route with a reflected payload.
pub type TransformationUpdate = CreateMessage<Transform>;

impl CreateMessage<Transform> {
	/// Returns the transform payload.
	pub fn transform(&self) -> &Transform {
		self.data()
	}
}

/// The `ParentedTransformationUpdate` struct places an entity relative to another one, so frames show it following
/// its parent without the publisher knowing where the parent is shown.
///
/// [Anchors](crate::gameplay::Anchor) send it for you; send it yourself on the scope's
/// `channel::<ParentedTransformationUpdate>()` only for attachments no anchor covers. Frames show the entity at its
/// parent's shown transform composed with [`Self::local`], until an [`UnparentTransformation`] or a plain
/// [`TransformationUpdate`] for it. Systems other than rendering, such as physics, don't follow parenting.
#[derive(Clone, Debug, PartialEq)]
pub struct ParentedTransformationUpdate {
	handle: Handle,
	parent: Handle,
	local: Transform,
}

impl ParentedTransformationUpdate {
	/// Places `handle` at `local` in the space of `parent`.
	pub const fn new(handle: Handle, parent: Handle, local: Transform) -> Self {
		Self { handle, parent, local }
	}

	/// Returns the entity that follows its parent.
	pub const fn handle(&self) -> Handle {
		self.handle
	}

	/// Returns the entity followed.
	pub const fn parent(&self) -> Handle {
		self.parent
	}

	/// Returns the entity's transform in its parent's space.
	pub const fn local(&self) -> &Transform {
		&self.local
	}
}

impl Message for ParentedTransformationUpdate {}

/// The `UnparentTransformation` struct ends a [`ParentedTransformationUpdate`], so a detached entity stays where it
/// was last shown instead of jumping to a stale world transform.
///
/// Anchors send it when they're deleted. Send it on the scope's `channel::<UnparentTransformation>()`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UnparentTransformation {
	handle: Handle,
}

impl UnparentTransformation {
	/// Ends the parenting of `handle`.
	pub const fn new(handle: Handle) -> Self {
		Self { handle }
	}

	/// Returns the entity that stops following its parent.
	pub const fn handle(&self) -> Handle {
		self.handle
	}
}

impl Message for UnparentTransformation {}

/// The `PlaceTransformation` struct makes the next [`TransformationUpdate`] of one entity show at once, instead of
/// blending from where frames last showed it, for a jump that must not smear across frames, such as a camera cut.
///
/// Send it on the scope's `channel::<PlaceTransformation>()` in the same step as the transform it places, before or
/// after it. Frames show the placed transform from the next frame on; see
/// [shown transforms](/docs/reference/rendering#shown-transforms).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PlaceTransformation {
	handle: Handle,
}

impl PlaceTransformation {
	/// Places the next transform of `handle`.
	pub const fn new(handle: Handle) -> Self {
		Self { handle }
	}

	/// Returns the entity whose next transform shows at once.
	pub const fn handle(&self) -> Handle {
		self.handle
	}
}

impl Message for PlaceTransformation {}

#[cfg(test)]
mod tests {
	use math::{Orientation, Point, Scale, UnitVector, WorldSpace};
	use maths_rs::Vec4f;

	use super::Transform;

	#[test]
	fn interpolation_moves_position_and_scale_linearly_and_turns_along_the_shortest_arc() {
		let start = Transform::new(Point::new(0.0, 0.0, 0.0), Scale::new(1.0, 1.0, 1.0), Orientation::identity());
		let quarter_turn =
			Orientation::try_from_axis_angle(UnitVector::<WorldSpace>::y_axis(), math::Degrees::new(90.0).into())
				.expect("expected test value");
		let end = Transform::new(Point::new(4.0, 2.0, 0.0), Scale::new(3.0, 1.0, 1.0), quarter_turn);

		let middle = start.interpolate(&end, 0.5);

		let position = middle.get_position();
		assert!((position.x() - 2.0).abs() < 1e-5 && (position.y() - 1.0).abs() < 1e-5);
		assert!((middle.scale().x() - 2.0).abs() < 1e-5);
		// Halfway through a quarter turn about Y, the X axis points 45 degrees toward -Z.
		let turned = middle
			.get_orientation()
			.rotate_vector(math::Vector::<WorldSpace>::new(1.0, 0.0, 0.0));
		assert!((turned.x() - std::f32::consts::FRAC_1_SQRT_2).abs() < 1e-4);
		assert!((turned.z().abs() - std::f32::consts::FRAC_1_SQRT_2).abs() < 1e-4);
		assert!((start.interpolate(&end, 1.0).get_position().x() - 4.0).abs() < 1e-5);
	}

	#[test]
	fn matrix_applies_scale_before_translation() {
		let transform = Transform::new(
			Point::new(10.0, 20.0, 30.0),
			Scale::new(2.0, 3.0, 4.0),
			Orientation::identity(),
		);

		assert_eq!(
			transform.get_matrix() * Vec4f::new(1.0, 1.0, 1.0, 1.0),
			Vec4f::new(12.0, 23.0, 34.0, 1.0)
		);
	}

	#[test]
	fn compose_places_a_local_transform_in_its_parent_space() {
		let quarter_turn =
			Orientation::try_from_array([0.0, std::f32::consts::FRAC_1_SQRT_2, 0.0, std::f32::consts::FRAC_1_SQRT_2]).unwrap();
		let parent = Transform::new(Point::new(1.0, 0.0, 0.0), Scale::new(2.0, 2.0, 2.0), quarter_turn);
		let local = Transform::from_position(Point::new(1.0, 0.0, 0.0));

		let placed = parent.compose(&local);

		// A quarter turn about +Y sends +X to -Z, after the scale doubles the offset.
		assert!(placed.get_position().distance_to(Point::new(1.0, 0.0, -2.0)) < 1e-5);
		assert_eq!(placed.scale(), Scale::new(2.0, 2.0, 2.0));
		assert_eq!(placed.get_orientation(), quarter_turn);
		assert_eq!(Transform::identity().compose(&local), local, "the identity places nothing");
	}

	#[test]
	fn relative_to_produces_finite_transforms_even_with_zero_or_subnormal_parent_scale() {
		let child = Transform::new(
			Point::new(4.0, -2.0, 6.0),
			Scale::new(2.0, 3.0, 4.0),
			Orientation::identity(),
		);
		for parent_scale in [
			Scale::new(0.0, 0.0, 0.0),
			Scale::new(0.0, 2.0, -3.0),
			Scale::new(f32::MIN_POSITIVE * 1e-4, 1.0, 0.0),
		] {
			let parent = Transform::new(Point::new(1.0, 2.0, 3.0), parent_scale, Orientation::identity());
			let relative = child.relative_to(&parent);
			assert!(math::is_finite(relative.get_position()), "scale={parent_scale:?}");
			assert!(
				relative.scale().x().is_finite()
					&& relative.scale().y().is_finite()
					&& relative.scale().z().is_finite(),
				"scale={parent_scale:?}"
			);
		}
		// Non-zero scales still invert compose accurately.
		let parent = Transform::new(
			Point::new(1.0, -2.0, 3.0),
			Scale::new(2.0, 4.0, -2.0),
			Orientation::identity(),
		);
		let round_trip = parent.compose(&child.relative_to(&parent));
		assert!(round_trip.get_position().distance_to(child.get_position()) < 1e-5);
		assert_eq!(round_trip.scale(), child.scale());
	}
}

use math::{Matrix, Orientation, Point, Scale};
use maths_rs::mat::{MatScale as _, MatTranslate as _};

use crate::{
	core::{factory::CreateMessage, handle::Handle, messaging::message::Message},
	simulation::space::{Orientable, Positionable},
};
