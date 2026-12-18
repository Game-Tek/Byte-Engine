/// The `Lightmap` struct names the baked lightmap that lights a spawned level's static meshes.
///
/// A level publishes it through its `lightmap` kind, on the entity that holds the kind, so most applications never
/// create one. The visibility pipeline loads the lightmap and lights every primitive the lightmap gives a rectangle,
/// on the entities of the same spawn, when `render.gi.technique` is `baked`. See the
/// [lightmap format](/docs/reference/assets#lightmaps) and [lightmap lookups](/docs/reference/rendering/visibility/indirect-light#lightmaps).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Lightmap {
	resource_id: String,
}

impl Lightmap {
	/// Creates a lightmap backed by the named `.lightmap.bead` resource.
	///
	/// Publish it on the level entity that the lightmap's bake found the `lightmap` kind on, through
	/// [`crate::core::messaging::message_bus::MessageScope::factory`], so the pipeline finds the entities the lightmap names.
	pub fn new(resource_id: impl Into<String>) -> Self {
		Self {
			resource_id: resource_id.into(),
		}
	}

	/// Returns the baked lightmap resource this component names.
	pub fn resource_id(&self) -> &str {
		&self.resource_id
	}

	/// Returns the resource ID by value, so the pipeline that keeps it takes it without a copy.
	pub(crate) fn into_resource_id(self) -> String {
		self.resource_id
	}
}
