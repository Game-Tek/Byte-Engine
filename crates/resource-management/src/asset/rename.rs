//! Giving an asset another name, with every file that refers to it kept right.
//!
//! An asset's ID is its path, so a new name is a new ID. [`AssetManager::rename_source`] moves the files that belong to
//! the asset and changes its ID in the project's other files. Code that names the ID isn't changed.
//! [Renamed assets](/docs/reference/assets#renamed-assets) specifies what moves and what changes.

use std::collections::BTreeSet;

use super::{
	ResourceId,
	handler::implementations::models::gltf::MESH_FILE_ASSET_TYPE,
	import::{file_stem, is_model, is_stage, is_texture, level},
	manager::AssetManager,
};

/// The types of the files that name other assets in JSON5.
const NAMING: [&str; 19] = [
	"audiograph",
	"bema",
	"bemx",
	"environment.bead",
	"flipbook",
	"fusion",
	"fusions",
	"level",
	"lightmap.bead",
	MESH_FILE_ASSET_TYPE,
	"motion.bead",
	"particles",
	"pipeline",
	"prefab",
	"sequence",
	"setup",
	"terrain.bead",
	"uber",
	"variants",
];

/// The `Renamed` struct tells a tool what a rename changed, so it can follow the asset in what it keeps itself.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Renamed {
	/// The asset's new ID.
	pub id: String,
	/// Every file that moved, by its ID before and after. Pass it to [`with_new_ids`] for text kept elsewhere.
	pub moved: Vec<(String, String)>,
	/// The other files that now use the new IDs.
	pub updated: Vec<String>,
}

/// Splits `id` into its folder, the name a rename changes, and the end that it keeps: the extension, with the detail
/// level of an FBX file before it, as in `plants/`, `fern`, and `_LOD0.fbx`.
pub fn split_name(id: &str) -> (&str, &str, &str) {
	let (folder, file) = id.split_at(id.rfind(['/', ':']).map_or(0, |end| end + 1));
	let extension = ResourceId::new(file).get_asset_type();
	let stem = file.len().saturating_sub(extension.len() + 1);
	let name = match level(&file[..stem]) {
		Some((name, ..)) if extension.eq_ignore_ascii_case("fbx") => name.len(),
		_ => stem,
	};
	(folder, &file[..name], &file[name..])
}

/// Whether the files with the ends `a` and `b` and the same name are one asset: a material and its graph, or the detail
/// levels of an FBX model and the [mesh file](/docs/reference/assets/mesh-parts) they make.
fn belong(a: &str, b: &str) -> bool {
	let graph = |end: &str| matches!(end, ".bema" | ".bemx");
	// The first four bytes are `.fbx`, or a separator and `LOD`, which the number follows.
	let levels = || a.ends_with(".fbx") && b.ends_with(".fbx") && a[..4] == b[..4];
	let is_mesh = |end: &str| end.strip_prefix('.') == Some(MESH_FILE_ASSET_TYPE);
	let is_level = |end: &str| end.ends_with(".fbx") && end != ".fbx";
	a == b || (graph(a) && graph(b)) || levels() || (is_mesh(a) && is_level(b)) || (is_level(a) && is_mesh(b))
}

/// Returns the JSON5 `text` of the file `id` with the ID of each file that `moved` replaced in its strings, or `None`
/// when it names none of them. Comments and formatting stay.
pub fn with_new_ids(id: &str, text: &str, moved: &[(String, String)]) -> Option<String> {
	let mut changed = String::new();
	// How much of the text was copied.
	let mut copied = 0;
	let mut at = 0;
	while let Some(found) = text[at..].find(['"', '\'', '/']) {
		let start = at + found;
		let rest = &text[start..];
		if rest.starts_with('/') {
			let end = match rest.as_bytes().get(1) {
				Some(b'/') => rest.find('\n'),
				Some(b'*') => rest[2..].find("*/").map(|end| end + 4),
				_ => Some(1),
			};
			at = start + end.unwrap_or(rest.len());
			continue;
		}
		let mut escaped = false;
		let quote = rest.as_bytes()[0];
		let closes = |byte: &u8| {
			let closes = *byte == quote && !escaped;
			escaped = *byte == b'\\' && !escaped;
			closes
		};
		let Some(length) = rest.as_bytes()[1..].iter().position(closes) else {
			break;
		};
		at = start + length + 2;
		let literal = &text[start..at];
		if let Ok(serde_json::Value::String(named)) = super::parse_json(literal)
			&& let Some(new) = new_id(id, &named, moved)
		{
			changed.push_str(&text[copied..start]);
			changed.push_str(&serde_json::Value::String(new).to_string());
			copied = at;
		}
	}
	(copied > 0).then(|| changed + &text[copied..])
}

/// What the file `id` calls by `named` once the files in `moved` have their new IDs, or `None` when that's the same.
///
/// Next, use [`with_new_ids`] for a whole file.
pub fn new_id(id: &str, named: &str, moved: &[(String, String)]) -> Option<String> {
	let (path, fragment) = named.split_at(named.find('#').unwrap_or(named.len()));
	let id = ResourceId::new(id);
	let relative = path.starts_with("./") || path.starts_with("../") || id.get_asset_type() == MESH_FILE_ASSET_TYPE;
	let (from, to) = (moved.iter()).find(|(from, _)| path == from || (relative && id.resolve_relative(path) == *from))?;
	// Only the file's name differs, so a relative path keeps its folders.
	let folder = split_name(from).0.len();
	let start = path.strip_suffix(&from[folder..])?;
	Some(format!("{start}{}{fragment}", &to[folder..]))
}

impl AssetManager {
	/// Gives the asset `id` another `name`, in the folder it's in and with its extension, and changes its ID in the
	/// project's files that refer to it.
	///
	/// What belongs to the asset moves with it: its sidecar, a material's graph or a graph's material, and a model's
	/// detail levels. Fails without changing anything when the name is taken, or when a model file names the asset, as
	/// exported models do their images. Next, request the new ID, which bakes the asset.
	pub async fn rename_source(&self, id: &str, name: &str) -> Result<Renamed, String> {
		let (folder, old, end) = split_name(id);
		let name = file_stem(name, old);
		let new = format!("{folder}{name}{end}");
		let sources = self.storage_backend.discover().await?;
		let mut moved = Vec::new();
		for source in &sources {
			let (in_folder, named, its_end) = split_name(source.id());
			if (in_folder, named) == (folder, old) && belong(end, its_end) {
				let to = format!("{folder}{name}{its_end}");
				if source.has_sidecar() {
					moved.push((format!("{}.bead", source.id()), format!("{to}.bead")));
				}
				moved.push((source.id().to_owned(), to));
			}
		}
		if !moved.iter().any(|(from, _)| from == id) {
			return Err(format!(
				"'{id}' wasn't renamed. The most likely cause is that its file was moved or deleted outside the editor. List the assets again to find it."
			));
		}
		if name == old {
			return Ok(Renamed {
				id: new,
				moved: Vec::new(),
				updated: Vec::new(),
			});
		}
		// Names that differ only in case are one file on macOS and Windows.
		let taken = sources.iter().map(super::AssetSource::id).find(|source| {
			moved.iter().any(|(_, to)| to.eq_ignore_ascii_case(source)) && !moved.iter().any(|(from, _)| from == source)
		});
		if let Some(taken) = taken {
			return Err(format!(
				"'{id}' wasn't renamed. The most likely cause is that '{taken}' has the name already. Pick another name."
			));
		}
		if is_texture(id.as_ref()) || is_stage(id.as_ref()) {
			for source in sources.iter().map(super::AssetSource::id) {
				if folder.starts_with(split_name(source).0) && self.model_names(source, id).await {
					return Err(format!(
						"'{id}' wasn't renamed. The most likely cause is that '{source}' names it inside the file, where the name can't be changed. Rename it in the modeling tool and export the model again."
					));
				}
			}
		}

		let mut edits = Vec::new();
		for file in naming_files(&sources) {
			// A file that isn't there, as most folders' defaults aren't, or isn't text names nothing.
			let Ok(before) = self.read_source(&file).await else { continue };
			let after = std::str::from_utf8(&before)
				.ok()
				.and_then(|text| with_new_ids(&file, text, &moved));
			if let Some(after) = after {
				let now = moved.iter().find(|(from, _)| *from == file).map(|(_, to)| to.clone());
				edits.push((now.unwrap_or(file), before, after));
			}
		}

		let mut done = (0, 0);
		if let Err(error) = self.carry_out(&moved, &edits, &mut done).await {
			// What can't be put back either is reported by the first error.
			for (file, before, _) in &edits[..done.1] {
				let _ = self.write_source(file, before).await;
			}
			for (from, to) in moved[..done.0].iter().rev() {
				let _ = self.move_source(to, from).await;
			}
			return Err(error);
		}
		let updated = edits.into_iter().map(|(file, ..)| file);
		let updated = updated.filter(|file| !moved.iter().any(|(_, to)| to == file)).collect();
		Ok(Renamed { id: new, moved, updated })
	}

	/// Moves the files in `moved`, then writes `edits`, each a file's ID with its text before and after. Counts both in
	/// `done`, so the caller can undo what was done before an error.
	async fn carry_out(
		&self,
		moved: &[(String, String)],
		edits: &[(String, Vec<u8>, String)],
		done: &mut (usize, usize),
	) -> Result<(), String> {
		for (from, to) in moved {
			self.move_source(from, to).await?;
			done.0 += 1;
		}
		for (file, _, after) in edits {
			self.write_source(file, after.as_bytes()).await?;
			done.1 += 1;
		}
		Ok(())
	}

	/// Whether the model file `model`, or a file that it reads, names the file `id`. One that can't be read names none.
	async fn model_names(&self, model: &str, id: &str) -> bool {
		if model == id || !(is_model(model.as_ref()) || is_stage(model.as_ref())) {
			return false;
		}
		let asset_type = ResourceId::new(model).get_asset_type();
		let Some(handler) = (self.handlers()).find(|handler| handler.imports().contains(&asset_type)) else {
			return false;
		};
		let mut seen = BTreeSet::from([model.to_owned()]);
		let mut unread = vec![model.to_owned()];
		while let Some(file) = unread.pop() {
			let url = ResourceId::new(&file);
			let Ok(bytes) = self.read_source(&file).await else { continue };
			let Ok(outline) = handler.outline(url, &bytes) else { continue };
			for named in outline.files {
				let named = url.resolve_relative(&named);
				if named == id {
					return true;
				}
				if handler.reads_dependencies(ResourceId::new(&named).get_asset_type()) && seen.insert(named.clone()) {
					unread.push(named);
				}
			}
		}
		false
	}
}

/// The files that can name others: those of a [naming](NAMING) type, each sidecar, and the defaults of each folder.
fn naming_files(sources: &[super::AssetSource]) -> BTreeSet<String> {
	let mut files = BTreeSet::new();
	for source in sources {
		let id = source.id();
		if NAMING.contains(&ResourceId::new(id).get_asset_type()) {
			files.insert(id.to_owned());
		}
		if source.has_sidecar() {
			files.insert(format!("{id}.bead"));
		}
		files.extend(super::storage_backend::directory_default_paths(id));
	}
	files
}

#[cfg(test)]
mod tests {
	use serde_json::json;

	use super::*;
	use crate::{
		asset::{
			FileStorageBackend,
			handler::implementations::{GLTFAssetHandler, ImageAssetHandler},
		},
		resource::storage_backend::MemoryStorageBackend,
	};

	/// The `Project` struct gives a test an asset directory with `files` in it.
	struct Project {
		directory: std::path::PathBuf,
		assets: AssetManager,
	}

	impl Project {
		fn new(name: &str, files: &[(&str, &str)]) -> Self {
			let directory = std::env::temp_dir().join(format!("byte-engine-rename-{name}-{}", std::process::id()));
			let _ = std::fs::remove_dir_all(&directory);
			for (id, text) in files {
				let path = directory.join(id);
				std::fs::create_dir_all(path.parent().unwrap()).unwrap();
				std::fs::write(path, text).unwrap();
			}
			let mut assets = AssetManager::new(FileStorageBackend::new(directory.clone()), MemoryStorageBackend::new());
			assets.add_asset_handler(GLTFAssetHandler::default());
			assets.add_asset_handler(ImageAssetHandler);
			Self { directory, assets }
		}

		fn text(&self, id: &str) -> String {
			std::fs::read_to_string(self.directory.join(id)).unwrap_or_else(|error| panic!("{id}: {error}"))
		}

		async fn sources(&self) -> Vec<String> {
			self.assets.sources().await.unwrap()
		}
	}

	impl Drop for Project {
		fn drop(&mut self) {
			let _ = std::fs::remove_dir_all(&self.directory);
		}
	}

	#[crate::r#async::test]
	async fn a_renamed_mesh_takes_its_detail_level_files_along() {
		let mesh = r#"{ "source": "fern_LOD0.fbx", "levels": [null, "fern_LOD2.fbx"] }"#;
		let project = Project::new(
			"levels",
			&[
				("plants/fern.mesh.bead", mesh),
				("plants/fern_LOD0.fbx", "fbx"),
				("plants/fern_LOD2.fbx", "fbx"),
				("plants/fern.png", "png"),
				("forest.level", r#"{ "mesh": "plants/fern.mesh.bead" }"#),
			],
		);
		let renamed = project.assets.rename_source("plants/fern.mesh.bead", "bracken").await.unwrap();
		assert_eq!(renamed.id, "plants/bracken.mesh.bead");
		let text = project.text("plants/bracken.mesh.bead");
		assert_eq!(text, mesh.replace("fern", "bracken"));
		let mut sources = project.sources().await;
		sources.sort();
		assert_eq!(
			sources,
			[
				"forest.level",
				"plants/bracken.mesh.bead",
				"plants/bracken_LOD0.fbx",
				"plants/bracken_LOD2.fbx",
				"plants/fern.png"
			]
		);
		assert!(project.text("forest.level").contains("plants/bracken.mesh.bead"));
	}

	#[crate::r#async::test]
	async fn a_renamed_model_keeps_its_settings_and_what_refers_to_it() {
		let project = Project::new(
			"model",
			&[
				("props/chair.glb", "glb"),
				("props/chair.glb.bead", "{ scale: 2 }"),
				("props/leg.mesh.bead", "{ source: 'chair.glb', node: 'chair.glb leg' }"),
				(
					"room.level",
					"{ entities: [\n\t// props/chair.glb by the door\n\t{ components: { mesh: { $resource: 'props/chair.glb' } } },\n\t{ components: { mesh: { $resource: \"props/chair.glb#seat\" }, name: 'chair.glb' } },\n] }",
				),
				("other/chair.glb", "another"),
			],
		);
		let renamed = project.assets.rename_source("props/chair.glb", "stool").await.unwrap();
		assert_eq!(renamed.id, "props/stool.glb");
		assert_eq!(renamed.updated, ["props/leg.mesh.bead", "room.level"]);
		assert_eq!(
			project.sources().await,
			["other/chair.glb", "props/leg.mesh.bead", "props/stool.glb", "room.level"]
		);
		assert_eq!(project.text("props/stool.glb.bead"), "{ scale: 2 }");
		assert_eq!(
			project.text("props/leg.mesh.bead"),
			"{ source: \"stool.glb\", node: 'chair.glb leg' }"
		);
		assert_eq!(
			project.text("room.level"),
			"{ entities: [\n\t// props/chair.glb by the door\n\t{ components: { mesh: { $resource: \"props/stool.glb\" } } },\n\t{ components: { mesh: { $resource: \"props/stool.glb#seat\" }, name: 'chair.glb' } },\n] }"
		);
	}

	#[crate::r#async::test]
	async fn files_that_make_one_asset_are_renamed_together() {
		let project = Project::new(
			"together",
			&[
				("paint.bema", "{ domain: 'World', graph: 'paint.bemx', variables: [] }"),
				("paint.bemx", "{ nodes: [] }"),
				("paint.png", "png"),
				("fern_LOD0.fbx", "0"),
				("fern_LOD1.fbx", "1"),
				("fern.fbx", "another"),
			],
		);
		project.assets.rename_source("paint.bemx", "varnish").await.unwrap();
		project.assets.rename_source("fern_LOD0.fbx", "moss").await.unwrap();
		assert_eq!(
			project.sources().await,
			[
				"fern.fbx",
				"moss_LOD0.fbx",
				"moss_LOD1.fbx",
				"paint.png",
				"varnish.bema",
				"varnish.bemx"
			]
		);
		assert!(project.text("varnish.bema").contains("\"varnish.bemx\""));
	}

	#[crate::r#async::test]
	async fn a_name_that_cant_be_given_changes_nothing() {
		let model = json!({ "asset": { "version": "2.0" }, "images": [{ "uri": "textures/wood%20a.png" }] });
		let files = [
			("chair.png", "png"),
			("stool.PNG", "png"),
			("stool.png.bead", "{}"),
			("table.gltf", &model.to_string()),
			("textures/wood a.png", "png"),
		];
		let project = Project::new("refused", &files);
		let before = project.sources().await;
		let taken = project.assets.rename_source("chair.png", "Table").await.unwrap();
		assert_eq!(
			taken.id, "Table.png",
			"another type of file has the name, which is free for an image"
		);
		project.assets.rename_source("Table.png", "chair").await.unwrap();

		let error = project.assets.rename_source("textures/wood a.png", "oak").await.unwrap_err();
		assert!(error.contains("'table.gltf' names it"), "{error}");
		let error = project.assets.rename_source("gone.png", "oak").await.unwrap_err();
		assert!(error.contains("'gone.png' wasn't renamed"), "{error}");
		assert_eq!(project.sources().await, before);

		let project = Project::new("taken", &[("a.png", "a"), ("b.png", "b")]);
		let error = project.assets.rename_source("a.png", "B").await.unwrap_err();
		assert!(error.contains("'b.png' has the name"), "{error}");
		// Another case of its own name is free, also where both name one file.
		project.assets.rename_source("a.png", "A").await.unwrap();
		assert_eq!(project.sources().await, ["A.png", "b.png"]);
	}
}
