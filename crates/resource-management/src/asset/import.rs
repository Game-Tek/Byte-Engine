//! Bringing a model from outside a project into its asset directory, and making assets of the model's parts.
//!
//! A tool, such as the editor when files are dropped on it, starts with [`check_model`], which says whether a file can be
//! added before the user picks a folder for it, and continues with [`AssetManager::import_model`]. Next, request the
//! model it added, which bakes it, and read what it holds with [`AssetManager::model`]. To place one of its nodes on
//! its own, call [`AssetManager::create_model_parts`]. Everything here writes ordinary source files, so
//! [`AssetManager::remove_source`] undoes it.

use std::path::{Path, PathBuf};

use super::{
	ResourceId,
	handler::implementations::models::gltf::{MESH_PART_ASSET_TYPE, MeshPart, parse_gltf},
	manager::AssetManager,
};

/// The extensions, in lowercase, of the model files [`AssetManager::import_model`] takes.
pub const IMPORTED_EXTENSIONS: [&str; 2] = ["glb", "gltf"];

/// The characters an asset ID, or a file name on one of the platforms, gives another meaning.
const RESERVED: [char; 10] = ['#', ':', '/', '\\', '?', '*', '"', '<', '>', '|'];

/// The `ModelImport` enum tells a tool whether a model was added, or what to ask the user first.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ModelImport {
	/// The model is in the asset directory, ready to bake.
	Added {
		/// The model's asset ID.
		id: String,
		/// The files the import added. Those that were there with the same contents aren't listed.
		created: Vec<String>,
	},
	/// Nothing was written, because these assets exist with other contents. Import again to replace them, or pick
	/// another folder.
	Taken(Vec<String>),
}

/// The `ModelSummary` struct tells the user what a model outside the project holds, before they pick a folder for it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ModelSummary {
	/// How many of its nodes draw a mesh.
	pub meshes: usize,
	/// How many animation clips it holds.
	pub clips: usize,
	/// The bytes its file takes with the buffers and images it names.
	pub bytes: u64,
}

/// The `ModelPart` struct names an asset made of one node of a model, for a tool that lists or creates them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModelPart {
	/// The part's asset ID, such as `props/Chair.mesh.bead`.
	pub id: String,
	/// The name of its node.
	pub node: String,
}

/// The first of `base`, `base 2`, `base 3`, and so on, in `folder`, for which `taken` is false. The asset directory's
/// own folder, `/`, adds nothing to the ID.
pub fn free_stem(folder: &str, base: &str, taken: impl Fn(&str) -> bool) -> String {
	let folder = folder.strip_prefix('/').unwrap_or(folder);
	(1..)
		.map(|n| match n {
			1 => format!("{folder}{base}"),
			n => format!("{folder}{base} {n}"),
		})
		.find(|stem| !taken(stem))
		.expect("An unbounded count always finds a free name.")
}

/// Reads the `.glb` or `.gltf` at `file`, from outside a project, and checks that the files it names are there. Writes
/// nothing, and fails for a model [`AssetManager::import_model`] couldn't add to any folder, which is what to call next.
pub async fn check_model(file: &Path) -> Result<ModelSummary, String> {
	let bytes = read_file(file).await?;
	let id = model_id(file, "/")?;
	let (gltf, references) = model_references(file, &id, &bytes)?;
	let mut summary = ModelSummary {
		meshes: gltf.nodes().filter(|node| node.mesh().is_some()).count(),
		clips: gltf.animations().count(),
		bytes: bytes.len() as u64,
	};
	for (_, path) in references {
		let size = offloaded(&path, |path| std::fs::metadata(path).map(|metadata| metadata.len()));
		summary.bytes += size.await?;
	}
	Ok(summary)
}

impl AssetManager {
	/// Copies the `.glb` or `.gltf` at `file` into `folder`, as `/` or a folder ID such as `props/`, with the buffers
	/// and images it names, which keep their places beside it.
	///
	/// Every target is checked before anything is written. Files that exist with other contents are replaced only with
	/// `replace`; without it the import returns [`ModelImport::Taken`]. The model's settings are left as they are. Next,
	/// request the returned ID, which bakes the model, and describe it with [`Self::model`].
	pub async fn import_model(&self, file: &Path, folder: &str, replace: bool) -> Result<ModelImport, String> {
		let bytes = read_file(file).await?;
		let sources = self.sources().await?;
		// Names that differ only in case are one file on macOS and Windows. A model that's there under one keeps it, since
		// its settings and the levels that place it use that ID.
		let existing = |target: &str| sources.iter().find(|id| id.eq_ignore_ascii_case(target)).cloned();
		let id = model_id(file, folder)?;
		let id = existing(&id).unwrap_or(id);

		// The model goes last, so a bake that starts as soon as it appears finds the rest.
		let mut files = Vec::new();
		for (target, path) in model_references(file, &id, &bytes)?.1 {
			let bytes = read_file(&path).await?;
			files.push((target, bytes));
		}
		files.push((id, bytes));

		let mut taken = Vec::new();
		let mut writes = Vec::new();
		for (target, bytes) in files {
			let existing = existing(&target);
			if let Some(existing) = &existing {
				if *existing == target && self.read_source(existing).await? == bytes {
					writes.push((target, None, false));
					continue;
				}
				taken.push(existing.clone());
			}
			writes.push((target, Some(bytes), existing.is_none()));
		}
		if !replace && !taken.is_empty() {
			return Ok(ModelImport::Taken(taken));
		}
		// Any other replaced file takes the new spelling, which is the one the model names it by.
		for old in taken.iter().filter(|old| !writes.iter().any(|(target, ..)| target == *old)) {
			self.remove_source(old).await?;
		}

		let mut created: Vec<String> = Vec::new();
		let mut id = String::new();
		for (target, bytes, new) in writes {
			if let Some(bytes) = bytes
				&& let Err(error) = self.write_source(&target, &bytes).await
			{
				// Half a model is worse than none. What can't be deleted either is reported by the first error.
				for id in &created {
					let _ = self.remove_source(id).await;
				}
				return Err(error);
			}
			if new {
				created.push(target.clone());
			}
			id = target;
		}
		Ok(ModelImport::Added { id, created })
	}

	/// Lists the assets made of parts of the model `id`, in ID order. A part whose file can't be read is left out.
	pub async fn model_parts(&self, id: &str) -> Result<Vec<ModelPart>, String> {
		let mut parts = Vec::new();
		for source in self.sources().await? {
			let url = ResourceId::new(&source);
			if url.get_asset_type() != MESH_PART_ASSET_TYPE {
				continue;
			}
			let Ok(bytes) = self.read_source(&source).await else {
				continue;
			};
			if let Ok(part) = MeshPart::parse(url, &bytes)
				&& part.source == id
			{
				parts.push(ModelPart {
					node: part.node,
					id: source,
				});
			}
		}
		Ok(parts)
	}

	/// Makes an asset of each of the `nodes`, by name, of the model `id`, beside the model, and returns those it created.
	///
	/// An asset is named after its node, with a number when the name is taken. A node that is an asset already is
	/// skipped. Fails without writing when a node can't be a part; [`Self::model`] says which can. Next, request a
	/// returned ID to bake it.
	pub async fn create_model_parts(&self, id: &str, nodes: &[String]) -> Result<Vec<ModelPart>, String> {
		let model = self.model(id).await?;
		for node in nodes {
			let problem = match model.nodes.iter().find(|listed| listed.name == *node) {
				Some(listed) => listed.problem.clone(),
				None => Some(super::handler::implementations::models::gltf::PartProblem::Missing),
			};
			if let Some(problem) = problem {
				return Err(format!("Node '{node}' of '{id}' can't be an asset: {problem}"));
			}
		}
		let existing = self.model_parts(id).await?;
		let mut sources = self.sources().await?;
		let (folder, file) = id.rsplit_once('/').map_or(("", id), |(folder, file)| (folder, file));
		let folder = if folder.is_empty() {
			"/".to_string()
		} else {
			format!("{folder}/")
		};

		let mut created: Vec<ModelPart> = Vec::new();
		for node in nodes {
			if existing.iter().chain(&created).any(|part| part.node == *node) {
				continue;
			}
			let part = |stem: &str| format!("{stem}.{MESH_PART_ASSET_TYPE}");
			let stem = free_stem(&folder, &file_stem(node), |stem| {
				let id = part(stem);
				sources.iter().any(|source| source.eq_ignore_ascii_case(&id))
			});
			let part = ModelPart {
				id: part(&stem),
				node: node.clone(),
			};
			let text = serde_json::to_string_pretty(&serde_json::json!({ "source": file, "node": node }))
				.expect("Two strings always serialize.");
			self.write_source(&part.id, text.as_bytes()).await?;
			sources.push(part.id.clone());
			created.push(part);
		}
		Ok(created)
	}
}

/// The file name for the node `name`, without characters that file names or asset IDs reserve.
fn file_stem(name: &str) -> String {
	let name: String = name
		.chars()
		.map(|character| {
			if RESERVED.contains(&character) || character.is_control() {
				'_'
			} else {
				character
			}
		})
		.collect();
	// A leading dot hides a file, and Windows drops a trailing dot or space.
	let name = name.trim().trim_matches('.').trim();
	if name.is_empty() {
		"part".to_string()
	} else {
		name.to_string()
	}
}

/// The asset ID the model `file` gets in `folder`: its name, with the extension in lowercase, which picks its handler.
fn model_id(file: &Path, folder: &str) -> Result<String, String> {
	let name = file.file_name().and_then(|name| name.to_str()).unwrap_or_default();
	let Some((stem, extension)) = name
		.rsplit_once('.')
		.map(|(stem, extension)| (stem, extension.to_ascii_lowercase()))
		.filter(|(stem, extension)| !stem.is_empty() && IMPORTED_EXTENSIONS.contains(&extension.as_str()))
	else {
		return Err(format!(
			"'{}' was not added. The most likely cause is a file that isn't a glTF model. Export the model as `.glb` or `.gltf`.",
			file.display()
		));
	};
	if stem.contains(RESERVED) {
		return Err(format!(
			"'{name}' was not added. The most likely cause is a character in its name that asset IDs reserve, such as `#` or `:`. Rename the file, then add it again."
		));
	}
	Ok(format!("{}{stem}.{extension}", folder.strip_prefix('/').unwrap_or(folder)))
}

/// Returns the model at `file`, whose contents are `bytes`, and the files it reads, each once: the asset ID each gets, so
/// the model finds it as the asset `id`, and its path.
fn model_references(file: &Path, id: &str, bytes: &[u8]) -> Result<(gltf::Gltf, Vec<(String, PathBuf)>), String> {
	let url = ResourceId::new(id);
	let (gltf, _) = parse_gltf(url, bytes).map_err(|_| {
		format!(
			"'{}' was not added. The most likely cause is a damaged file, or one that isn't glTF 2.0. Export the model again.",
			file.display()
		)
	})?;
	let buffers = gltf.buffers().filter_map(|buffer| match buffer.source() {
		gltf::buffer::Source::Uri(uri) => Some(uri),
		gltf::buffer::Source::Bin => None,
	});
	let images = gltf.images().filter_map(|image| match image.source() {
		gltf::image::Source::Uri { uri, .. } => Some(uri),
		gltf::image::Source::View { .. } => None,
	});

	let mut references: Vec<(String, PathBuf)> = Vec::new();
	for uri in buffers.chain(images).filter(|uri| !uri.starts_with("data:")) {
		let relative = urlencoding::decode(uri).ok().filter(|path| {
			// `:` marks a URL, a drive, or an asset mount, and the reserved `#` a part of a file.
			!path.contains([':', '#']) && !path.starts_with(['/', '\\']) && !path.split(['/', '\\']).any(|part| part == "..")
		});
		let Some(relative) = relative else {
			return Err(format!(
				"'{}' was not added. The most likely cause is a file it reads from outside its own folder, '{uri}'. Export the model as `.glb`, which holds everything in one file.",
				file.display()
			));
		};
		let target = url.resolve_relative(&relative);
		if !references.iter().any(|(id, _)| *id == target) {
			references.push((target, file.with_file_name("").join(&*relative)));
		}
	}
	Ok((gltf, references))
}

/// Reads the file at `path`, outside the asset directory, without blocking the runtime.
async fn read_file(path: &Path) -> Result<Vec<u8>, String> {
	offloaded(path, std::fs::read).await
}

/// Runs `work` on the file at `path`, which is a model's or one a model names, without blocking the runtime.
async fn offloaded<T: Send + 'static>(path: &Path, work: fn(PathBuf) -> std::io::Result<T>) -> Result<T, String> {
	let owned = path.to_path_buf();
	let done = match crate::r#async::offload(move || work(owned)).await {
		Ok(done) => done,
		Err(error) => {
			error.resume_unwind();
			Err(std::io::Error::from(std::io::ErrorKind::Interrupted))
		}
	};
	done.map_err(|error| {
		format!(
			"'{}' could not be read ({error}). The most likely cause is a file that was moved, or that the model names but wasn't exported with it. Export the model again, then add it.",
			path.display()
		)
	})
}

#[cfg(test)]
mod tests {
	use serde_json::json;

	use super::*;
	use crate::{asset::FileStorageBackend, resource::storage_backend::MemoryStorageBackend};

	/// The `Project` struct gives a test an empty asset directory with a folder of exported files beside it.
	struct Project {
		directory: PathBuf,
		assets: AssetManager,
	}

	impl Project {
		fn new(name: &str) -> Self {
			let directory = std::env::temp_dir().join(format!("byte-engine-import-{name}-{}", std::process::id()));
			let _ = std::fs::remove_dir_all(&directory);
			std::fs::create_dir_all(directory.join("assets")).unwrap();
			std::fs::create_dir_all(directory.join("export/textures")).unwrap();
			let assets = AssetManager::new(FileStorageBackend::new(directory.join("assets")), MemoryStorageBackend::new());
			Self { directory, assets }
		}

		/// Writes the exported file `name` and returns its path.
		fn export(&self, name: &str, contents: impl AsRef<[u8]>) -> PathBuf {
			let path = self.directory.join("export").join(name);
			std::fs::write(&path, contents).unwrap();
			path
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

	/// A glTF whose triangle's buffer is at `buffer` and whose one image is at `image`, with the nodes `names`.
	fn model(buffer: &str, image: &str, names: &[&str]) -> Vec<u8> {
		let nodes: Vec<_> = names.iter().map(|name| json!({ "name": name, "mesh": 0 })).collect();
		serde_json::to_vec(&json!({
			"asset": { "version": "2.0" },
			"scene": 0, "scenes": [{ "nodes": (0..names.len()).collect::<Vec<_>>() }], "nodes": nodes,
			"buffers": [{ "uri": buffer, "byteLength": 36 }],
			"bufferViews": [{ "buffer": 0, "byteLength": 36 }],
			"accessors": [{ "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3", "min": [0, 0, 0], "max": [1, 1, 0] }],
			"meshes": [{ "primitives": [{ "attributes": { "POSITION": 0 } }] }],
			"images": [{ "uri": image }],
		}))
		.unwrap()
	}

	#[crate::r#async::test]
	async fn a_model_brings_the_files_it_names_and_lists_what_it_created() {
		let project = Project::new("files");
		project.export("kit.bin", [0; 36]);
		project.export("textures/oak wood.png", "png");
		let file = project.export("Kit.GLTF", model("kit.bin", "textures/oak%20wood.png", &["Chair"]));

		let added = project.assets.import_model(&file, "props/", false).await.unwrap();
		let created = ["props/kit.bin", "props/textures/oak wood.png", "props/Kit.gltf"].map(String::from);
		assert_eq!(
			added,
			ModelImport::Added {
				id: "props/Kit.gltf".into(),
				created: created.to_vec()
			}
		);
		assert_eq!(
			project.assets.read_source("props/textures/oak wood.png").await.unwrap(),
			b"png"
		);

		// The same files again change nothing, so removing that import's files would remove none.
		assert_eq!(
			project.assets.import_model(&file, "props/", false).await.unwrap(),
			ModelImport::Added {
				id: "props/Kit.gltf".into(),
				created: Vec::new()
			}
		);
	}

	#[crate::r#async::test]
	async fn a_file_with_other_contents_is_replaced_only_when_asked() {
		let project = Project::new("taken");
		project.export("kit.bin", [0; 36]);
		project.export("textures/wood.png", "new");
		let file = project.export("kit.gltf", model("kit.bin", "textures/wood.png", &["Chair"]));
		project.assets.write_source("Textures/Wood.png", b"old").await.unwrap();

		assert_eq!(
			project.assets.import_model(&file, "/", false).await.unwrap(),
			ModelImport::Taken(vec!["Textures/Wood.png".into()])
		);
		assert_eq!(
			project.sources().await,
			["Textures/Wood.png"],
			"nothing is written before the user decides"
		);

		let replaced = project.assets.import_model(&file, "/", true).await.unwrap();
		assert_eq!(
			replaced,
			ModelImport::Added {
				id: "kit.gltf".into(),
				created: vec!["kit.bin".into(), "kit.gltf".into()]
			}
		);
	}

	#[crate::r#async::test]
	async fn a_checked_model_says_what_it_holds_or_what_is_missing() {
		let project = Project::new("checked");
		let file = project.export("kit.gltf", model("kit.bin", "textures/wood.png", &["Chair", "Table"]));
		let missing = check_model(&file).await.unwrap_err();
		assert!(missing.contains("kit.bin"), "{missing}");

		project.export("kit.bin", [0; 36]);
		project.export("textures/wood.png", "wood");
		let summary = check_model(&file).await.unwrap();
		let bytes = std::fs::metadata(&file).unwrap().len() + 36 + 4;
		assert_eq!(
			summary,
			ModelSummary {
				meshes: 2,
				clips: 0,
				bytes
			}
		);
		assert!(project.sources().await.is_empty(), "checking adds nothing");
	}

	#[crate::r#async::test]
	async fn a_model_that_cannot_come_whole_adds_nothing() {
		let project = Project::new("refused");
		project.export("kit.bin", [0; 36]);
		let outside = [
			"../wood.png",
			"/wood.png",
			"https://a.b/wood.png",
			"C:/wood.png",
			"%2E%2E/wood.png",
		];
		for (index, image) in outside.into_iter().enumerate() {
			let file = project.export(&format!("{index}.gltf"), model("kit.bin", image, &["Chair"]));
			let error = project.assets.import_model(&file, "/", false).await.unwrap_err();
			assert!(error.contains(image) && error.contains(".glb"), "{error}");
		}
		let missing = project.export("missing.gltf", model("kit.bin", "gone.png", &["Chair"]));
		assert!(
			project
				.assets
				.import_model(&missing, "/", false)
				.await
				.unwrap_err()
				.contains("gone.png")
		);
		for (name, contents) in [("damaged.glb", "glTF"), ("picture.png", "png"), ("a#b.gltf", "{}")] {
			let file = project.export(name, contents);
			assert!(
				project
					.assets
					.import_model(&file, "/", false)
					.await
					.unwrap_err()
					.contains(name)
			);
		}
		assert_eq!(project.sources().await, Vec::<String>::new());
	}

	#[crate::r#async::test]
	async fn parts_are_named_after_their_nodes_and_made_once() {
		let project = Project::new("parts");
		project.export("kit.bin", [0; 36]);
		project.export("textures/wood.png", "png");
		let nodes = ["Chair", "chair", "Oak/Table", "Twin", "Twin"];
		let file = project.export("kit.gltf", model("kit.bin", "textures/wood.png", &nodes));
		project.assets.import_model(&file, "props/", false).await.unwrap();

		let names = |names: &[&str]| names.iter().map(|name| name.to_string()).collect::<Vec<_>>();
		let part = |id: &str, node: &str| ModelPart {
			id: id.into(),
			node: node.into(),
		};
		let created = project
			.assets
			.create_model_parts("props/kit.gltf", &names(&["Chair", "chair", "Oak/Table"]))
			.await
			.unwrap();
		assert_eq!(
			created,
			[
				part("props/Chair.mesh.bead", "Chair"),
				part("props/chair 2.mesh.bead", "chair"),
				part("props/Oak_Table.mesh.bead", "Oak/Table"),
			]
		);
		let mut listed = project.assets.model_parts("props/kit.gltf").await.unwrap();
		listed.sort_by_key(|part| created.iter().position(|created| created == part));
		assert_eq!(listed, created);
		assert_eq!(
			project.assets.model(&created[0].id).await.unwrap().part.as_deref(),
			Some("Chair")
		);

		// A node that is an asset already isn't made one again.
		let again = project.assets.create_model_parts("props/kit.gltf", &names(&["Chair"])).await;
		assert_eq!(again.unwrap(), []);
		let twin = project.assets.create_model_parts("props/kit.gltf", &names(&["Twin"])).await;
		assert!(twin.unwrap_err().contains("2 nodes share the name"));
	}

	#[test]
	fn a_new_asset_takes_the_first_name_free_in_its_folder() {
		assert_eq!(free_stem("/", "untitled", |_| false), "untitled");
		let taken = ["levels/untitled", "levels/untitled 2", "untitled 3"];
		assert_eq!(
			free_stem("levels/", "untitled", |stem| taken.contains(&stem)),
			"levels/untitled 3"
		);
	}
}
