//! Decals: images projected onto the surfaces inside a box, such as bullet holes or scorch marks.

/// The domain of the materials decals draw with. A material's `domain` names it, and the
/// [BEMX reference](/docs/reference/assets/bemx#decal-domain) specifies what its graph reads and sets.
pub const DECAL_DOMAIN: &str = "Decal";

/// The `Decal` struct marks the surfaces inside a box with a material, such as a bullet hole where a shot landed.
///
/// Its material is a variant of a [`DECAL_DOMAIN`] material, whose graph says what the decal changes of the surfaces
/// under it. Create a decal through [`crate::core::factory::Creator::create`] together with a
/// [`crate::simulation::space::Transform`]. The transform's scale is the box's size, and the decal projects along the
/// box's local `-Z` axis, so point the transform's `+Z` axis out of the surface; [`math::orientation_from_direction`]
/// turns a surface normal into that orientation. Delete the handle to remove the decal. Every material evaluation mode
/// draws decals unless the project leaves them out with `render.decals.enabled = false`; see the
/// [decals reference](/docs/reference/rendering/visibility/materials#decals) for how they blend and what they cost.
///
/// Next, change one decal's dynamic parameters with
/// [`SetMaterialParameter`](crate::rendering::SetMaterialParameter) on its handle.
///
/// ```
/// # use byte_engine::rendering::Decal;
/// let hole = Decal::new("decals/hole.bema");
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct Decal {
	/// The ID of the `Decal` domain material variant the decal draws with.
	pub(crate) material: String,
}

impl Decal {
	/// Creates a decal that draws with the material variant `material`, whose root material's `domain` is
	/// [`DECAL_DOMAIN`].
	///
	/// Next, create it with a transform.
	pub fn new(material: impl Into<String>) -> Self {
		Self {
			material: material.into(),
		}
	}
}
