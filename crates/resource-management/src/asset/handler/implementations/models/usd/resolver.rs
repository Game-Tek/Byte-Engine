//! Maps the asset paths a USD layer authors to engine resource IDs, and reads the layers through the bake.

use std::io;

use openusd::ar;

use crate::asset::handler::SourceReader;

/// The `SourceResolver` struct lets OpenUSD composition open layers from the bake's asset storage instead of the file
/// system, so every layer a stage reaches is read, and recorded, as a source of the resource.
///
/// An identifier is the layer's resource ID: an asset path joined to the directory of the layer that names it. Pass
/// one to [`openusd::usd::StageBuilder::resolver`].
pub(super) struct SourceResolver {
	reader: SourceReader,
}

impl SourceResolver {
	pub(super) fn new(reader: SourceReader) -> Self {
		Self { reader }
	}
}

/// Returns the resource ID that `asset_path` names when the layer `anchor` names it, or `None` for an asset path the
/// engine doesn't resolve: one with a URI scheme, one that starts with `/`, or one that leaves the mount through `..`.
pub(super) fn resource_id(asset_path: &str, anchor: Option<&str>) -> Option<String> {
	if asset_path.is_empty() || asset_path.starts_with('/') || asset_path.contains(':') {
		return None;
	}
	let directory = anchor.and_then(|anchor| anchor.rsplit_once('/')).map_or("", |(directory, _)| directory);
	let mut segments: Vec<&str> = directory.split('/').filter(|segment| !segment.is_empty()).collect();
	for segment in asset_path.split('/') {
		match segment {
			"" | "." => {}
			".." => {
				segments.pop()?;
			}
			segment => segments.push(segment),
		}
	}
	Some(segments.join("/"))
}

impl ar::Resolver for SourceResolver {
	fn create_identifier(&self, asset_path: &str, anchor: Option<&ar::ResolvedPath>) -> String {
		let anchor = anchor.and_then(|anchor| anchor.to_str());
		// An asset path the engine doesn't resolve keeps its spelling, so the composition error names it as authored.
		resource_id(asset_path, anchor).unwrap_or_else(|| asset_path.to_string())
	}

	fn resolve(&self, asset_path: &str) -> Option<ar::ResolvedPath> {
		// Identifiers are already resource IDs; one that isn't stays unresolved.
		(resource_id(asset_path, None).as_deref() == Some(asset_path)).then(|| ar::ResolvedPath::new(asset_path))
	}

	fn resolve_for_new_asset(&self, _asset_path: &str) -> Option<ar::ResolvedPath> {
		// Baking only reads layers.
		None
	}

	fn open_asset(&self, resolved_path: &ar::ResolvedPath) -> io::Result<Box<dyn ar::Asset>> {
		let id = resolved_path
			.to_str()
			.ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "a layer ID isn't UTF-8"))?;
		let bytes = self
			.reader
			.read(id)
			.map_err(|error| io::Error::new(io::ErrorKind::NotFound, format!("{error:?}")))?;
		Ok(Box::new(io::Cursor::new(bytes)))
	}
}

#[cfg(test)]
mod tests {
	use super::resource_id;

	#[test]
	fn asset_paths_resolve_against_the_directory_of_the_layer_that_names_them() {
		assert_eq!(
			resource_id("./map_source/island.usd", Some("caldera/caldera.usda")).as_deref(),
			Some("caldera/map_source/island.usd")
		);
		assert_eq!(
			resource_id("../../assets/rock.usd", Some("caldera/map_source/prefabs/hill.usd")).as_deref(),
			Some("caldera/assets/rock.usd")
		);
		assert_eq!(resource_id("root.usda", None).as_deref(), Some("root.usda"));
	}

	#[test]
	fn absolute_paths_uris_and_paths_that_leave_the_mount_resolve_to_nothing() {
		assert_eq!(resource_id("/abs/rock.usd", Some("a/b.usd")), None);
		assert_eq!(resource_id("https://example.com/rock.usd", Some("a/b.usd")), None);
		assert_eq!(resource_id("../../rock.usd", Some("a/b.usd")), None);
	}
}
