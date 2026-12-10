//! Debug thumbnails: small pictures of baked images, materials, and meshes that tools show without a renderer.
//!
//! See [thumbnails](/docs/reference/assets#thumbnails) for what each one shows.

/// The side, in pixels, of every thumbnail.
pub const THUMBNAIL_EXTENT: u32 = 128;

/// The stream that holds a thumbnail's pixels: 8-bit RGBA, sRGB encoded, rows from the top.
pub const THUMBNAIL_PIXELS_STREAM: &str = "pixels";

/// The bytes of a thumbnail's pixels.
pub const THUMBNAIL_BYTES: usize = (THUMBNAIL_EXTENT * THUMBNAIL_EXTENT * 4) as usize;

/// The suffix a thumbnail's ID adds to its source's file part.
const THUMBNAIL_SUFFIX: &str = ".thumbnail";

/// The `Thumbnail` struct lets debug tools, such as BELD and the editor's explorer, show what a baked resource looks
/// like by reading a small picture instead of loading the resource into a renderer.
///
/// Find the thumbnail of a resource with [`thumbnail_id`], or by querying the `Thumbnail` class for its `source`.
/// Its pixels are in the [`THUMBNAIL_PIXELS_STREAM`] stream.
#[derive(
	Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize,
)]
pub struct Thumbnail {
	/// The ID of the resource the thumbnail shows.
	pub source: String,
	/// The width and height of the pixels, in pixels.
	pub extent: [u32; 2],
}

super::impl_direct_resource!(
	Thumbnail,
	"Thumbnail",
	references = thumbnail_references,
	queryable = thumbnail_properties
);

/// Lists the resource the thumbnail shows.
fn thumbnail_references(thumbnail: &Thumbnail) -> Vec<&str> {
	vec![thumbnail.source.as_str()]
}

/// Indexes the thumbnail by its own ID, as every resource is, and by the resource it shows.
fn thumbnail_properties(thumbnail: &Thumbnail, id: &str) -> Vec<crate::QueryableProperty> {
	let property = |name: &str, value: &str| crate::QueryableProperty {
		name: name.to_string(),
		value: crate::QueryableValue::String(value.to_string()),
	};
	vec![property("name", id), property("source", &thumbnail.source)]
}

/// Returns the ID of the thumbnail of the resource `source`: `.thumbnail` added to the end of its file part, before any
/// fragment, so the asset manager hands it to the thumbnail handler instead of the source's own.
pub fn thumbnail_id(source: &str) -> String {
	let (base, fragment) = split_fragment(source);
	let mut id = String::with_capacity(source.len() + THUMBNAIL_SUFFIX.len());
	id.push_str(base);
	id.push_str(THUMBNAIL_SUFFIX);
	id.push_str(fragment);
	id
}

/// Returns the ID of the resource the thumbnail `id` shows, or `None` when `id` names no thumbnail.
pub fn thumbnail_source(id: &str) -> Option<String> {
	let (base, fragment) = split_fragment(id);
	let source = base.strip_suffix(THUMBNAIL_SUFFIX).filter(|source| !source.is_empty())?;
	let mut source = source.to_string();
	source.push_str(fragment);
	Some(source)
}

/// Splits an ID into its file part and its fragment, which keeps its leading `#`.
fn split_fragment(id: &str) -> (&str, &str) {
	id.split_at(id.find('#').unwrap_or(id.len()))
}

#[cfg(test)]
mod tests {
	use super::*;
	use crate::{
		Model as _, ProcessedAsset, ResourceId,
		resource::{
			ReadStorageBackend as _, WriteStorageBackend as _,
			storage_backend::{MemoryStorageBackend, Query},
		},
	};

	#[test]
	fn thumbnail_ids_add_the_suffix_before_the_fragment_and_round_trip() {
		assert_eq!(thumbnail_id("textures/wood.png"), "textures/wood.png.thumbnail");
		assert_eq!(thumbnail_id("models/crate.gltf#Crate"), "models/crate.gltf.thumbnail#Crate");
		assert_eq!(
			ResourceId::new(&thumbnail_id("models/crate.gltf#Crate")).get_asset_type(),
			"thumbnail"
		);

		for source in ["textures/wood.png", "models/crate.gltf#Crate", "a.bema"] {
			assert_eq!(thumbnail_source(&thumbnail_id(source)).as_deref(), Some(source));
		}
		assert_eq!(thumbnail_source("textures/wood.png"), None);
		assert_eq!(thumbnail_source(".thumbnail"), None);
	}

	#[test]
	fn thumbnails_reference_and_index_their_source() {
		let thumbnail = Thumbnail {
			source: "textures/wood.png".to_string(),
			extent: [THUMBNAIL_EXTENT, THUMBNAIL_EXTENT],
		};
		assert_eq!(thumbnail.references(), ["textures/wood.png"]);
		let properties = thumbnail.queryable_properties("textures/wood.png.thumbnail");
		assert!(properties.iter().any(|property| property.name == "source"
			&& property.value == crate::QueryableValue::String("textures/wood.png".to_string())));
	}

	#[crate::r#async::test]
	async fn a_stored_thumbnail_is_found_by_its_source() {
		let storage = MemoryStorageBackend::new();
		let thumbnail = Thumbnail {
			source: "textures/wood.png".to_string(),
			extent: [THUMBNAIL_EXTENT, THUMBNAIL_EXTENT],
		};
		let id = thumbnail_id(&thumbnail.source);
		storage
			.store(ProcessedAsset::new(ResourceId::new(&id), thumbnail), &[0; THUMBNAIL_BYTES])
			.await
			.expect("The memory store should accept a thumbnail.");

		let found = storage
			.query(Query::new("Thumbnail").eq("source", "textures/wood.png"))
			.await
			.expect("The memory store should answer queries.");
		let found: Vec<&str> = found.items.iter().map(|(resource, _)| resource.id()).collect();
		assert_eq!(found, [id.as_str()]);
	}
}
