//! Decals: images projected onto the surfaces inside a box, such as bullet holes or scorch marks.

/// The `Decal` struct marks the surfaces inside a box with an image, such as a bullet hole where a shot landed.
///
/// Create one through [`crate::core::factory::Creator::create`] together with a
/// [`crate::simulation::space::Transform`]. The transform's scale is the box's size, and the decal projects along the
/// box's local `-Z` axis, so point the transform's `+Z` axis out of the surface; [`math::orientation_from_direction`]
/// turns a surface normal into that orientation. Delete the handle to remove the decal. Only `deferred` material
/// evaluation draws decals; see the [decals reference](/docs/reference/rendering/visibility/materials#decals) for how they blend.
///
/// ```
/// # use byte_engine::rendering::Decal;
/// let hole = Decal::new("decals/hole.png").roughness(0.9);
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct Decal {
	/// The ID of the image whose color the decal paints and whose alpha is its coverage.
	pub(crate) albedo: String,
	/// The ID of an optional tangent-space normal image.
	pub(crate) normal: Option<String>,
	pub(crate) roughness: f32,
}

impl Decal {
	/// Creates a decal that paints the image `albedo`, with a roughness of 0.5 and no normal image.
	///
	/// Next, set [`Self::roughness`] or [`Self::normal`], then create it with a transform.
	pub fn new(albedo: impl Into<String>) -> Self {
		Self {
			albedo: albedo.into(),
			normal: None,
			roughness: 0.5,
		}
	}

	/// Returns this decal with the roughness it gives the surfaces it covers, held to the range 0 to 1.
	pub fn roughness(self, roughness: f32) -> Self {
		Self {
			roughness: if roughness.is_finite() {
				roughness.clamp(0.0, 1.0)
			} else {
				0.5
			},
			..self
		}
	}

	/// Returns this decal with the tangent-space normal image `normal`, whose red channel points along the box's `+X`
	/// axis and green channel along its `+Y` axis.
	pub fn normal(self, normal: impl Into<String>) -> Self {
		Self {
			normal: Some(normal.into()),
			..self
		}
	}
}
