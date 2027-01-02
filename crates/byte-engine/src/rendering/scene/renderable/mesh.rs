//! Renderable mesh payloads and their geometry sources.
//!
//! Use [`RenderableMesh`] to publish resource-backed or generated geometry to a
//! rendering pipeline. Transform updates are published separately through the
//! world transform channel.

#![expect(
	clippy::disallowed_types,
	reason = "Not given one owner yet; see \"Give the remaining shared state one owner\" in todo.md"
)]

use std::hash::{Hash as _, Hasher as _};
use std::sync::Arc;

use maths_rs::Vec3f;

use crate::core::factory::CreateMessage;
use crate::rendering::debug::helpers::SelectionBounds;
use crate::rendering::mesh::generator::{BoxMeshGenerator, CapsuleMeshGenerator, MeshGenerator, SphereMeshGenerator};

/// The `MeshUpdate` type gives an entity another mesh: one created again under its handle replaces what it drew.
pub type MeshUpdate = CreateMessage<RenderableMesh>;

/// The `RenderableMesh` struct carries geometry source data from gameplay to rendering.
#[derive(Clone, facet::Facet)]
#[facet(opaque, proxy = SerializableMesh)]
pub struct RenderableMesh {
	source: MeshSource,
}

/// The `SerializableMesh` struct is a [`RenderableMesh`] as a tool sends one: only a stored mesh has an ID to send.
#[derive(facet::Facet)]
#[facet(deny_unknown_fields)]
struct SerializableMesh {
	resource: Option<String>,
}

impl TryFrom<SerializableMesh> for RenderableMesh {
	type Error = String;

	fn try_from(value: SerializableMesh) -> Result<Self, Self::Error> {
		value.resource.filter(|id| !id.is_empty()).map(Self::resource).ok_or_else(|| {
			"The mesh has no resource ID. The most likely cause is an empty `MeshUpdate` payload. Send the ID of a stored mesh as `resource`."
				.to_owned()
		})
	}
}

impl From<&RenderableMesh> for SerializableMesh {
	fn from(mesh: &RenderableMesh) -> Self {
		Self {
			resource: match &mesh.source {
				MeshSource::Resource(id) => Some(id.to_string()),
				MeshSource::Generated(_) => None,
			},
		}
	}
}

impl RenderableMesh {
	/// Creates a renderable mesh backed by a named resource.
	///
	/// The ID is shared, not copied, by every system that reads the mesh, so pass an `Arc<str>` to share one ID
	/// between many meshes.
	pub fn resource(id: impl Into<Arc<str>>) -> Self {
		Self {
			source: MeshSource::Resource(id.into()),
		}
	}

	/// Creates a renderable mesh backed by a procedural mesh generator.
	pub fn generated(generator: Box<dyn MeshGenerator>) -> Self {
		Self {
			source: MeshSource::Generated(generator),
		}
	}

	/// Creates a procedurally generated sphere with the requested radius.
	pub fn sphere(radius: f32) -> Self {
		Self::generated(Box::new(SphereMeshGenerator::from_radius(radius)))
	}

	/// Creates a procedurally generated box from unbranded mesh-space half extents.
	pub fn r#box(size: Vec3f) -> Self {
		Self::generated(Box::new(BoxMeshGenerator::from_size(size)))
	}

	/// Returns the geometry source consumed by the rendering pipeline.
	pub fn source(&self) -> &MeshSource {
		&self.source
	}
}

/// Serializes as the inspector's `mesh` property, which an editor reads to find what an entity draws, such as to
/// frame it by its bounds: `{ "resource": id }` for one stored mesh, whose bounds its resource holds, and
/// `{ "bounds": ... }`, a [`SelectionBounds`], for generated geometry, which has no ID to look up.
impl serde::Serialize for RenderableMesh {
	fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
		use serde::ser::SerializeMap as _;

		let mut map = serializer.serialize_map(None)?;
		match &self.source {
			MeshSource::Resource(id) => map.serialize_entry("resource", id.as_ref())?,
			MeshSource::Generated(generator) => {
				if let Some(bounds) = SelectionBounds::around(generator.positions().iter().map(|&(x, y, z)| [x, y, z])) {
					map.serialize_entry("bounds", &bounds)?;
				}
			}
		}
		map.end()
	}
}

/// The `MeshSource` enum selects resource-backed or procedurally generated geometry.
#[derive(Clone)]
pub enum MeshSource {
	// Shared, not owned: the bus clones this ID into every listener, and the render thread, loader tasks, and inspector
	// each keep it in long-lived maps. A numeric key cannot replace the string, since debug builds bake from it on demand.
	Resource(Arc<str>),
	Generated(Box<dyn MeshGenerator>),
}

impl From<BoxMeshGenerator> for MeshSource {
	fn from(value: BoxMeshGenerator) -> Self {
		MeshSource::Generated(Box::new(value))
	}
}

impl From<SphereMeshGenerator> for MeshSource {
	fn from(value: SphereMeshGenerator) -> Self {
		MeshSource::Generated(Box::new(value))
	}
}

impl From<CapsuleMeshGenerator> for MeshSource {
	fn from(value: CapsuleMeshGenerator) -> Self {
		MeshSource::Generated(Box::new(value))
	}
}

/// The `MeshKey` enum identifies one geometry source independently of renderer storage or scene instances.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub(crate) enum MeshKey {
	/// A resource mesh, by the hash of its ID, so the key stays `Copy` and hashes as fast as a generated one.
	Resource(u64),
	Generated(u64),
}

impl std::fmt::Display for MeshKey {
	fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
		match self {
			Self::Resource(hash) => write!(formatter, "resource:{hash:016x}"),
			Self::Generated(hash) => write!(formatter, "generated:{hash}"),
		}
	}
}

impl MeshSource {
	/// Returns the allocation-free logical key shared by every renderer implementation.
	pub(crate) fn key(&self) -> MeshKey {
		match self {
			Self::Resource(id) => MeshKey::Resource(resource_key(id)),
			Self::Generated(generator) => MeshKey::Generated(generator.hash()),
		}
	}

	pub fn sphere(radius: f32) -> Self {
		MeshSource::Generated(Box::new(SphereMeshGenerator::from_radius(radius)))
	}

	/// Creates a generated box from unbranded mesh-space half extents.
	pub fn r#box(size: Vec3f) -> Self {
		MeshSource::Generated(Box::new(BoxMeshGenerator::from_size(size)))
	}
}

/// Hashes a resource mesh's ID into its key, the way generators hash their parameters.
pub(crate) fn resource_key(id: &str) -> u64 {
	let mut hasher = std::hash::DefaultHasher::new();
	id.hash(&mut hasher);
	hasher.finish()
}

impl From<Box<dyn MeshGenerator>> for MeshSource {
	fn from(generator: Box<dyn MeshGenerator>) -> Self {
		MeshSource::Generated(generator)
	}
}
