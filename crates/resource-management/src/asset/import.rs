//! Bringing a file from outside a project into its asset directory, and making assets of a model's parts.
//!
//! Review dropped files with [`AssetManager::check_drop`], adjust the [`ImportPlan`] for each asset, then call
//! [`AssetManager::import_plan`]. To accept the defaults for a single file, call [`AssetManager::import_file`]. Next,
//! request the asset it added, which bakes it. For a model, read what it holds with [`AssetManager::model`], and call
//! [`AssetManager::create_model_parts`] to place one of its nodes on its own. Everything here writes ordinary source
//! files, so [`AssetManager::remove_source`] undoes it.
//!
//! Which files can come, and which others each needs, is up to the handler that bakes them; see
//! [`AssetHandler::imports`](super::handler::AssetHandler::imports).

mod archive;
mod discovery;

use std::{
	collections::HashSet,
	path::{Path, PathBuf},
};

pub(super) use discovery::level;
pub use discovery::{ImportPlan, TextureSlot, fit_textures, is_model, is_stage, is_texture};

use super::{
	ResourceId,
	handler::{
		DynAssetHandler,
		implementations::{
			models::gltf::{MESH_FILE_ASSET_TYPE, MeshFile},
			shaders::bema::SURFACE_FIELDS,
		},
	},
	manager::AssetManager,
	rename::split_name,
	settings::SettingChange,
};

/// The characters an asset ID, or a file name on one of the platforms, gives another meaning.
const RESERVED: [char; 10] = ['#', ':', '/', '\\', '?', '*', '"', '<', '>', '|'];

/// The `FileImport` enum tells a tool whether a file was added, or what to ask the user first.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FileImport {
	/// The file is in the asset directory, ready to bake.
	Added {
		/// The file's asset ID.
		id: String,
		/// The files the import added. Those that were there with the same contents aren't listed.
		created: Vec<String>,
		/// Every class the file can bake to, as its handler's
		/// [`classes`](super::handler::AssetHandler::classes) names them.
		classes: &'static [&'static str],
	},
	/// Nothing was written, because these assets exist with other contents. Import again to replace them, or pick
	/// another folder.
	Taken(Vec<String>),
}

/// The `Held` struct counts one kind of thing a file holds, for a tool to say so.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Held {
	pub count: usize,
	/// The name of one, such as `mesh`.
	pub one: &'static str,
	/// The name of several, such as `meshes`.
	pub many: &'static str,
}

/// The `Outline` struct is what a handler reads in a file from outside the project before it's added.
///
/// Return one from [`AssetHandler::outline`](super::handler::AssetHandler::outline).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Outline {
	/// The materials a mesh draws with that the file gives no textures, which images beside it can fill. See [`plain`].
	pub plain: Vec<String>,
	pub holds: Vec<Held>,
	/// The files its bake reads, by the paths it names them by, relative to its own folder.
	pub files: Vec<String>,
}

/// The names among `materials`, each with whether it draws with a texture, that name exactly one, which draws with none.
/// Settings bind a material by its name, so one that shares it can't get textures of its own.
pub(crate) fn plain<'a>(materials: impl Iterator<Item = (Option<&'a str>, bool)>) -> Vec<String> {
	let materials: Vec<_> = materials.collect();
	let only = |name| materials.iter().filter(|(other, _)| *other == Some(name)).count() == 1;
	(materials.iter())
		.filter(|(_, textured)| !textured)
		.filter_map(|(name, _)| *name)
		.filter(|name| !name.is_empty() && *name != "*" && only(name))
		.map(str::to_owned)
		.collect()
}

/// The `DropCheck` struct says what a drop makes, so a tool can show it before anything is copied.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DropCheck {
	/// Each asset by its file, or why it can't be added.
	pub assets: Vec<(PathBuf, Result<(FileCheck, ImportPlan), String>)>,
	/// The dropped model without its detail levels and the images beside it, when [`Self::assets`] adds any of those. Ask
	/// the user which of the two they want.
	pub alone: Option<(FileCheck, ImportPlan)>,
	/// Every file in the drop, in order, also those that no asset uses.
	pub files: Vec<PathBuf>,
}

/// The `Selection` struct is what the user chose for an asset, kept to add a changed file the same way again.
#[derive(Clone, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct Selection {
	pub levels: Vec<String>,
	/// Each filled slot's material and role, with its image.
	pub textures: Vec<(String, String, PathBuf)>,
}

/// The `FileCheck` struct tells the user what a file outside the project holds, before they pick a folder for it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FileCheck {
	pub holds: Vec<Held>,
	/// The bytes the file takes with [`Self::files`].
	pub bytes: u64,
	/// The detail levels and the files it names, by their paths relative to its folder.
	pub files: Vec<String>,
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

/// The variant that gives the material `parent` its `textures`, as a model's settings hold it.
pub fn inline_variant(parent: &str, textures: impl Iterator<Item = (String, String)>) -> serde_json::Value {
	let variables: serde_json::Map<_, _> = textures.map(|(name, image)| (name, image.into())).collect();
	serde_json::json!({ "parent": parent, "variables": variables })
}

/// The material an imported model's other materials specialize when its images aren't its file's own.
pub const STANDARD_SURFACE: &str = "byte_engine/rendering/standard.bema";

impl AssetManager {
	/// Lists the extensions, in lowercase, accepted by [`Self::check_drop`].
	pub fn imported_extensions(&self) -> Vec<&'static str> {
		let mut extensions: Vec<_> = self.handlers().flat_map(|handler| handler.imports()).copied().collect();
		if !extensions.is_empty() {
			extensions.push("zip");
		}
		extensions
	}

	/// Reads the file at `file`, from outside the project, and checks that the files it names are there. Writes nothing,
	/// and fails for a file [`Self::import_file`] couldn't add to any folder, which is what to call next.
	pub async fn check_file(&self, file: &Path) -> Result<FileCheck, String> {
		let plan = ImportPlan::for_file(file).await?;
		Ok(self.review(plan, &mut archive::Source::default()).await?.0)
	}

	/// Checks `plan` and gives the images beside it their slots.
	async fn review(&self, mut plan: ImportPlan, source: &mut archive::Source) -> Result<(FileCheck, ImportPlan), String> {
		let (mut check, plain) = self.check_group(&plan, source).await?;
		plan.assign(&plain, &check.files);
		for (_, image) in plan.chosen() {
			check.bytes += source.size(image).await?;
		}
		Ok((check, plan))
	}

	/// Checks every level's explicit references and counts shared files only once. Returns the
	/// [plain](Outline::plain) materials with it.
	async fn check_group(&self, group: &ImportPlan, source: &mut archive::Source) -> Result<(FileCheck, Vec<String>), String> {
		let file = &group.file;
		let (name, handler) = self.importer(file)?;
		let mut check = FileCheck {
			holds: Vec::new(),
			bytes: source.size(file).await?,
			files: Vec::new(),
		};
		let mut plain = Vec::new();
		let mut seen = HashSet::from([name.clone()]);
		// The files to read for the ones they name, each with the file on disk.
		let mut unread = vec![(name.clone(), file.to_path_buf())];
		for (level, included) in &group.levels {
			if !included {
				continue;
			}
			let path = file.with_file_name(level);
			check.bytes += source.size(&path).await?;
			seen.insert(level.clone());
			check.files.push(level.clone());
			unread.push((level.clone(), path));
		}
		while let Some((namer, path)) = unread.pop() {
			let bytes = source.read(&path).await?;
			let outline = handler
				.outline(ResourceId::new(&namer), &bytes)
				.map_err(|problem| format!("'{}' was not added. {problem}", path.display()))?;
			for named in outline.files {
				let Some(relative) = path_beside(&namer, &named) else {
					return Err(format!(
						"'{}' was not added. The most likely cause is a file it reads from outside its own folder, '{named}'. Export it again with everything in one file, such as a `.glb`, or with that file beside it.",
						file.display()
					));
				};
				if !seen.insert(relative.clone()) {
					continue;
				}
				let path = file.with_file_name(&relative);
				check.bytes += source.size(&path).await?;
				// A companion file, such as a stage layer or material library, may name more.
				if handler.reads_dependencies(ResourceId::new(&relative).get_asset_type()) {
					unread.push((relative.clone(), path));
				}
				check.files.push(relative);
			}
			if namer == name {
				check.holds = outline.holds;
				plain = outline.plain;
			}
		}
		let included = group.levels.iter().filter(|(_, enabled)| *enabled).count();
		if included > 0 {
			check.holds.push(Held {
				count: included + 1,
				one: "detail level",
				many: "detail levels",
			});
		}
		Ok((check, plain))
	}

	/// Copies the file at `file` into `folder`, as `/` or a folder ID such as `props/`, with the files it names, which
	/// keep their places beside it.
	///
	/// Every target is checked before anything is written. Files that exist with other contents are replaced only with
	/// `replace`; without it the import returns [`FileImport::Taken`]. Textured FBX, OBJ, and glTF materials without an explicit
	/// binding get editable variants beside the model. Reimport keeps existing bindings and variant edits. Next,
	/// request the returned ID, which bakes the asset.
	pub async fn import_file(&self, file: &Path, folder: &str, replace: bool) -> Result<FileImport, String> {
		let plan = ImportPlan::for_file(file).await?;
		let (_, plan) = self.review(plan, &mut archive::Source::default()).await?;
		self.import_plan(plan, folder, replace).await
	}

	/// Copies what `group` says into `folder`, as [`Self::import_file`] does, after checking again that it's all there.
	///
	/// A model that brings detail levels is added as a [mesh file](/docs/reference/assets/mesh-parts), named after it
	/// without its level, which lists them.
	pub async fn import_plan(&self, group: ImportPlan, folder: &str, replace: bool) -> Result<FileImport, String> {
		let mut source = archive::Source::for_plan(&group).await?;
		let needed = self.check_group(&group, &mut source).await?.0.files;
		for (_, image) in group.chosen() {
			source.size(image).await?;
		}
		let file = &group.file;
		let name = group.named(&self.importer(file)?.0);
		let sources = self.sources().await?;
		// Names that differ only in case are one file on macOS and Windows. An asset that's there under one keeps it,
		// since its settings and the levels that use it name that ID.
		let existing = |target: &str| sources.iter().find(|id| id.eq_ignore_ascii_case(target)).cloned();
		let id = format!("{}{}{name}", folder.strip_prefix('/').unwrap_or(folder), group.folder);
		let id = existing(&id).unwrap_or(id);

		// The file itself goes last, so a bake that starts as soon as it appears finds the rest.
		let mut targets: Vec<(String, PathBuf)> = needed
			.iter()
			.map(|path| {
				// The level reader uses the primary model's name and normalized extension on every level.
				let level = (group.levels.iter().any(|(level, _)| level == path))
					.then(|| group.named(&format!("{}fbx", &path[..path.len() - 3])));
				let target = ResourceId::new(&id).resolve_relative(level.as_ref().unwrap_or(path));
				(target, file.with_file_name(path))
			})
			.collect();
		for (_, image) in group.chosen() {
			let target = ResourceId::new(&id).resolve_relative(&group.beside(image));
			// One image can fill several slots.
			if !targets.iter().any(|(known, _)| *known == target) {
				targets.push((target, image.to_owned()));
			}
		}
		targets.push((id.clone(), file.to_path_buf()));

		// What tells the mesh from the files it's made of.
		let levels: Vec<Option<String>> = (group.level_names().into_iter())
			.map(|level| level.map(|level| group.named(&format!("{}fbx", &level[..level.len() - 3]))))
			.collect();
		let mesh = (!levels.is_empty()).then(|| {
			let mesh = format!("{}{}", split_name(&id).0, group.name());
			existing(&mesh).unwrap_or(mesh)
		});

		let mut taken = Vec::new();
		let mut writes = Vec::new();
		for (target, path) in targets {
			let existing = existing(&target);
			if let Some(existing) = &existing {
				if *existing == target && self.read_source(existing).await? == source.read(&path).await? {
					continue;
				}
				taken.push(existing.clone());
			}
			writes.push((target, path, existing.is_none()));
		}
		// A mesh file of the same model keeps its settings. Another asset's is taken.
		let mut keeps_mesh = false;
		if let Some(mesh) = mesh.as_ref().filter(|mesh| sources.contains(mesh)) {
			let bytes = self.read_source(mesh).await?;
			keeps_mesh = MeshFile::parse(ResourceId::new(mesh), &bytes).is_ok_and(|file| file.source == id);
			if !keeps_mesh && !replace {
				taken.push(mesh.clone());
			}
		}
		if !replace && !taken.is_empty() {
			return Ok(FileImport::Taken(taken));
		}
		// Any other replaced file takes the new spelling, which is the one the file names it by.
		for old in taken.iter().filter(|old| !writes.iter().any(|(target, ..)| target == *old)) {
			self.remove_source(old).await?;
		}

		let mut created: Vec<String> = Vec::new();
		for (target, path, new) in writes {
			let written = match source.read(&path).await {
				Ok(bytes) => self.write_source(&target, &bytes).await,
				Err(error) => Err(error),
			};
			if let Err(error) = written {
				// Half an asset is worse than none. What can't be deleted either is reported by the first error.
				for id in &created {
					let _ = self.remove_source(id).await;
				}
				return Err(error);
			}
			if new {
				created.push(target);
			}
		}
		let mut bound = Ok(());
		let id = match mesh {
			Some(mesh) => {
				let levels = serde_json::json!(levels);
				bound = if keeps_mesh {
					self.set_settings(&mesh, &[(vec!["levels".to_owned()], Some(levels))]).await
				} else {
					let text = serde_json::json!({ "source": split_file(&id).1, "levels": levels });
					let text = serde_json::to_vec_pretty(&text).expect("Strings always serialize.");
					self.write_source(&mesh, &text).await
				};
				if bound.is_ok() && !sources.contains(&mesh) {
					created.push(mesh.clone());
				}
				mesh
			}
			None => id,
		};
		if bound.is_ok()
			&& matches!(
				ResourceId::new(&id).get_asset_type(),
				"fbx" | "obj" | "gltf" | "glb" | MESH_FILE_ASSET_TYPE
			) {
			bound = self.bind_model(&id, &group, &mut created).await;
		}
		if let Err(error) = bound {
			for source in &created {
				let _ = self.remove_source(source).await;
			}
			return Err(error);
		}
		for (material, role, image) in group.level_maps() {
			log::warn!(
				"'{id}' was imported without a `{role}` map for its material '{material}'. The most likely cause is a map for each detail level, such as '{}', while a material draws every level with the same one. Import the model again and pick that map in its details, or give it to `{role}` in the material's settings. See {}.",
				group.beside(image),
				crate::online_docs_url("reference/assets#matching-maps")
			);
		}
		let classes = self.source_classes(&id);
		Ok(FileImport::Added { id, created, classes })
	}

	/// Writes a variant for each textured material of the model `id` into its settings, where its textures can be changed.
	async fn bind_model(&self, id: &str, group: &ImportPlan, created: &mut Vec<String>) -> Result<(), String> {
		let model = self.model(id, &[]).await?;
		let mut changes = Vec::new();
		for material in &model.materials {
			let Some(name) = material.name.as_deref() else { continue };
			// A name several materials share can't select their distinct textures.
			let shared = model.materials.iter().filter(|other| other.name == material.name).count() > 1;
			if material.binding != super::ModelMaterialBinding::Generated || shared || name == "*" {
				continue;
			}
			let mut variant = if material.textures.is_empty() {
				// The images in a material's slots make a variant of the standard surface for it.
				let slots = || group.chosen().filter(|(slot, _)| slot.material() == name);
				let textures = slots().map(|(slot, image)| {
					let id = ResourceId::new(id).resolve_relative(&group.beside(image));
					(slot.parameter(image).to_owned(), id)
				});
				let mut variant = inline_variant(STANDARD_SURFACE, textures);
				if slots().any(|(slot, _)| slot.role() == "opacity") {
					variant["alpha_mode"] = "Mask".into();
					// Megascans vegetation variants use a shared cutout atlas on thin leaf cards.
					if group.shared.is_some() {
						variant["double_sided"] = true.into();
					}
				}
				variant
			} else {
				// Authored texture slots keep the graph and ordering provided by the model.
				inline_variant(&material.original, material.textures.iter().cloned())
			};
			let Some(variables) = variant["variables"].as_object_mut().filter(|variables| !variables.is_empty()) else {
				continue;
			};
			// Settings read braces as templates, so they can't name these files.
			variables.retain(|parameter, image| {
				let named = image.as_str().is_some_and(|image| !image.contains(['{', '}']));
				if !named {
					log::warn!(
						"Model '{id}' was imported without the `{parameter}` map of its material '{name}'. The most likely cause is an image whose name or folder has a brace, such as `{{` or `}}`, which model settings read as a template. Rename it, then pick it in the material's settings. See {}.",
						crate::online_docs_url("reference/assets#binding-templates")
					);
				}
				named
			});
			changes.push((vec!["asset".to_owned(), name.to_owned()], Some(variant)));
		}
		if !changes.is_empty() {
			self.set_settings(id, &changes).await?;
			if model.own.is_none() {
				created.push(format!("{id}.bead"));
			}
		}
		Ok(())
	}

	/// Makes a `.bema` variant of the [inline](super::ModelMaterialBinding::Inline) one that the settings of the model `id`,
	/// with `changes` made, hold for its `material`, so other models can draw with it too. Returns the new file's asset ID.
	///
	/// The file goes beside the model, under a free name made of both. The model's settings stay as they are. Next, give its
	/// `asset.<material>` the value `{ asset: <ID> }` with [`Self::set_settings`].
	pub async fn hoist_material(&self, id: &str, changes: &[SettingChange], material: &str) -> Result<String, String> {
		let model = self.model(id, changes).await?;
		let binding = (model.materials.iter().find(|of| of.name.as_deref() == Some(material))).map(|of| &of.binding);
		let Some(super::ModelMaterialBinding::Inline { parent, parameters }) = binding else {
			return Err(format!(
				"The material '{material}' of '{id}' has no variant to save. The most likely cause is a model whose settings changed since. Set the material up in the model's settings first."
			));
		};
		// A variant file has to give every parameter a value, where one in the settings can leave it to the parent.
		let variables: Vec<_> = (parameters.iter().filter(|parameter| !parameter.value.is_null()))
			.map(|parameter| serde_json::json!({ "name": parameter.name, "value": parameter.value }))
			.collect();
		let mut variant = serde_json::json!({ "parent": parent, "variables": variables });
		for field in SURFACE_FIELDS {
			let value = &model.settings["asset"][material][field];
			if !value.is_null() {
				variant[field] = value.clone();
			}
		}

		let (folder, name, _) = split_name(id);
		let sources = self.sources().await?;
		let stem = free_stem(folder, &format!("{name} {}", file_stem(material, "material")), |stem| {
			let path = format!("{stem}.bema");
			sources.iter().any(|source| source.eq_ignore_ascii_case(&path))
		});
		let path = format!("{stem}.bema");
		let text = serde_json::to_vec_pretty(&variant).expect("A JSON value always serializes.");
		self.write_source(&path, &text).await?;
		Ok(path)
	}

	/// Returns the name `file` gets in the asset directory, with its extension in lowercase, which picks its handler, and
	/// that handler.
	fn importer(&self, file: &Path) -> Result<(String, &dyn DynAssetHandler), String> {
		let name = file.file_name().and_then(|name| name.to_str()).unwrap_or_default();
		let named = name
			.rsplit_once('.')
			.filter(|(stem, _)| !stem.is_empty())
			.map(|(stem, extension)| (stem, extension.to_ascii_lowercase()));
		let Some((stem, extension, handler)) = named.and_then(|(stem, extension)| {
			let handler = self.handlers().find(|handler| handler.imports().contains(&extension.as_str()))?;
			Some((stem, extension, handler))
		}) else {
			return Err(format!(
				"'{}' was not added. The most likely cause is a type of file the project doesn't bake. Export it in one of the formats the assets reference lists. See {}.",
				file.display(),
				crate::online_docs_url("reference/assets#files-from-outside-a-project")
			));
		};
		if stem.contains(RESERVED) {
			return Err(format!(
				"'{name}' was not added. The most likely cause is a character in its name that asset IDs reserve, such as `#` or `:`. Rename the file, then add it again."
			));
		}
		Ok((format!("{stem}.{extension}"), handler))
	}

	/// Lists the assets made of parts of the model `id`, in ID order. A part whose file can't be read is left out.
	pub async fn model_parts(&self, id: &str) -> Result<Vec<ModelPart>, String> {
		let mut parts = Vec::new();
		for source in self.sources().await? {
			let url = ResourceId::new(&source);
			if url.get_asset_type() != MESH_FILE_ASSET_TYPE {
				continue;
			}
			let Ok(bytes) = self.read_source(&source).await else {
				continue;
			};
			if let Ok(part) = MeshFile::parse(url, &bytes)
				&& part.source == id
				&& let Some(node) = part.node
			{
				parts.push(ModelPart {
					node,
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
		let model = self.model(id, &[]).await?;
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
			let part = |stem: &str| format!("{stem}.{MESH_FILE_ASSET_TYPE}");
			let stem = free_stem(&folder, &file_stem(node, "part"), |stem| {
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

/// The file name, without an extension, for what a user or a file calls `name`: without the characters that file names or
/// asset IDs reserve, or `unnamed` when that leaves nothing. Pass it to [`free_stem`] to keep it from replacing a file.
pub fn file_stem(name: &str, unnamed: &str) -> String {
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
	if name.is_empty() { unnamed } else { name }.to_string()
}

/// Splits `id` into its folder, which ends in `/` or is empty, and its file's name.
fn split_file(id: &str) -> (&str, &str) {
	id.split_at(id.rfind('/').map_or(0, |index| index + 1))
}

/// Where the file that `namer` names as `named` lies. Both paths are relative to the folder of the file being added, and
/// `None` is a path that leads out of it.
fn path_beside(namer: &str, named: &str) -> Option<String> {
	// `:` marks a URL, a drive, or an asset mount, and the reserved `#` a part of a file.
	if named.contains([':', '#']) || named.starts_with(['/', '\\']) {
		return None;
	}
	let path = ResourceId::new(namer).resolve_relative(named);
	(path.split('/').next() != Some("..")).then_some(path)
}

/// Runs `work` on the file at `path`, outside the asset directory, without blocking the runtime.
async fn offloaded<T: Send + 'static>(
	path: &Path,
	work: impl FnOnce(PathBuf) -> std::io::Result<T> + Send + 'static,
) -> Result<T, String> {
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
			"'{}' could not be read ({error}). The most likely cause is a file that was moved, or that another file names but wasn't exported with it. Export it again, then add it.",
			path.display()
		)
	})
}

#[cfg(test)]
mod tests {
	use serde_json::json;

	use super::*;
	use crate::{
		asset::{
			FileStorageBackend,
			handler::implementations::{
				FBXAssetHandler, FontAssetHandler, GLTFAssetHandler, ImageAssetHandler, UsdAssetHandler,
			},
		},
		resource::storage_backend::MemoryStorageBackend,
	};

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
			let mut assets =
				AssetManager::new(FileStorageBackend::new(directory.join("assets")), MemoryStorageBackend::new());
			assets.add_asset_handler(GLTFAssetHandler::default());
			assets.add_asset_handler(FBXAssetHandler::default());
			assets.add_asset_handler(UsdAssetHandler);
			assets.add_asset_handler(ImageAssetHandler);
			assets.add_asset_handler(FontAssetHandler);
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

	/// The filled slots of `plan`, each with the name of its image.
	fn filled(plan: &ImportPlan) -> Vec<(&str, &str)> {
		plan.chosen()
			.map(|(slot, image)| (slot.role(), image.file_name().unwrap().to_str().unwrap()))
			.collect()
	}

	/// Build an ordinary compressed export with the same relative names as a downloaded bundle.
	fn bundle(project: &Project, entries: &[(&str, &[u8])]) -> PathBuf {
		use std::io::Write;
		let path = project.export("plants.ZIP", []);
		let mut writer = zip::ZipWriter::new(std::fs::File::create(&path).unwrap());
		for &(name, data) in entries {
			writer.start_file(name, zip::write::SimpleFileOptions::default()).unwrap();
			writer.write_all(data).unwrap();
		}
		writer.finish().unwrap();
		path
	}

	#[test]
	fn a_materials_parameters_take_the_images_named_after_the_same_maps() {
		let images = [
			"rocks/Rock_Albedo_2K.png",
			"rocks/Rock_Albedo_4K.png",
			"rocks/Rock_Height.png",
			"rocks/Rock_Normal.png",
			"rocks/Rock_Roughness.png",
			"rocks/Moss_Roughness.png",
		]
		.map(PathBuf::from);
		let fits = |parameters: &[&str]| {
			let fits = fit_textures(parameters, &images).into_iter();
			fits.map(|(index, image)| (parameters[index].to_owned(), image.to_str().unwrap().to_owned()))
				.collect::<Vec<_>>()
		};
		let pair = |parameter: &str, image: &str| (parameter.to_owned(), image.to_owned());
		assert_eq!(
			fits(&["base_color", "normal_map", "detail", "emission"]),
			[
				pair("base_color", "rocks/Rock_Albedo_4K.png"),
				pair("normal_map", "rocks/Rock_Normal.png")
			]
		);
		// Nothing tells which of two rocks the roughness is, or which of two normals the image is for.
		assert_eq!(fits(&["roughness", "rock_normal", "moss_normal"]), []);
		// An image with the roughness alone can't replace one that also holds the metalness.
		assert_eq!(
			fit_textures(&["metallic_roughness_packed"], &["Rock_Roughness.png", "Rock_ORM.png"].map(PathBuf::from)),
			[]
		);
	}

	#[crate::r#async::test]
	async fn megascans_variants_share_maps_and_keep_separate_levels() {
		let project = Project::new("zipped-plants");
		let fine = include_bytes!("test_data/leaf_lod0_ascii.fbx");
		let coarse = include_bytes!("test_data/leaf_lod1_ascii.fbx");
		let png = crate::asset::handler::implementations::models::test_helpers::generated_rgba8_png(4, 4, &[127; 64]);
		let path = bundle(
			&project,
			&[
				("plants/uddmcgbia_VarA_LOD0.fbx", fine),
				("plants/uddmcgbia_VarA_LOD1.fbx", coarse),
				("plants/uddmcgbia_VarB_LOD0.fbx", fine),
				("plants/uddmcgbia_4K_Basecolor.png", &png),
				("plants/uddmcgbia_4K_Billboard_Normal.png", &png),
				("plants/uddmcgbia_4K_Opacity.png", &png),
				("plants/other_4K_Normal.png", &png),
			],
		);
		let DropCheck { mut assets, files, .. } = project.assets.check_drop(&path).await.unwrap();
		assert_eq!((assets.len(), files.len()), (2, 7), "the files no asset uses are listed too");
		assert!(project.sources().await.is_empty());
		let (_, second) = assets.pop().unwrap().1.unwrap();
		let (_, first) = assets.pop().unwrap().1.unwrap();
		assert_eq!(first.levels(), &[("uddmcgbia_VarA_LOD1.fbx".into(), true)]);
		assert!(second.levels().is_empty());
		assert_eq!(first.slots(), second.slots());
		assert_eq!(
			filled(&first),
			[
				("base_color", "uddmcgbia_4K_Basecolor.png"),
				("opacity", "uddmcgbia_4K_Opacity.png")
			]
		);
		let FileImport::Added { id, created, .. } = project.assets.import_plan(first, "plants/", false).await.unwrap() else {
			panic!()
		};
		assert_eq!(id, "plants/uddmcgbia_VarA.mesh.bead");
		assert!(
			!created.iter().any(|name| name.ends_with(".bema")),
			"the mesh holds its material: {created:?}"
		);
		let model = project.assets.model(&id, &[]).await.unwrap();
		let material = &model.settings["asset"][model.materials[0].name.as_deref().unwrap()];
		assert_eq!(material["alpha_mode"], "Mask");
		assert_eq!(material["double_sided"], true);
		assert!(created.contains(&"plants/uddmcgbia_4K_Basecolor.png".into()));
		assert!(created.contains(&"plants/uddmcgbia_VarA_LOD1.fbx".into()));
	}

	#[crate::r#async::test]
	async fn a_map_for_each_detail_level_is_left_to_the_user() {
		let project = Project::new("level-maps");
		let mesh = include_bytes!("test_data/leaf_lod0_ascii.fbx");
		let path = bundle(
			&project,
			&[
				("leaf/Leaf_lod0.fbx", mesh),
				("leaf/Leaf_2K_Albedo.png", b"albedo"),
				("leaf/Leaf_2K_Albedo_LOD4.png", b"coarse albedo"),
				("leaf/Leaf_2K_Normal_LOD0.png", b"normal"),
				("leaf/Leaf_2K_Normal_LOD1.png", b"coarse normal"),
			],
		);
		let (_, mut plan) = project.assets.check_drop(&path).await.unwrap().assets.remove(0).1.unwrap();
		assert_eq!(filled(&plan), [("base_color", "Leaf_2K_Albedo.png")]);
		let maps = plan.level_maps();
		let [(_, "normal", image)] = maps[..] else {
			panic!("only the normal map is missing: {maps:?}")
		};
		assert!(image.ends_with("Leaf_2K_Normal_LOD0.png"));

		let image = image.to_owned();
		let normal = plan.slots().iter().position(|slot| slot.role() == "normal").unwrap();
		plan.choose(normal, Some(image));
		assert_eq!(plan.level_maps(), [], "the user picked one for every level");
	}

	#[crate::r#async::test]
	async fn a_repacked_archive_updates_the_selected_map_and_preserves_material_edits() {
		let project = Project::new("repacked");
		let mesh = include_bytes!("test_data/leaf_lod0_ascii.fbx");
		let pack = |pixels: &[u8]| bundle(&project, &[
			("objects/Leaf.fbx", mesh),
			("objects/Leaf_ORM.png", b"other"),
			("objects/Leaf_RMA.png", pixels),
		]);
		let path = pack(b"original");
		let (_, mut plan) = project.assets.check_drop(&path).await.unwrap().assets.remove(0).1.unwrap();
		let packed = plan.slots().iter().position(|slot| slot.role() == "packed").unwrap();
		assert!(plan.slots()[packed].asks(), "nothing tells which of the two is right");
		assert_eq!(plan.slots()[packed].chosen(), None);
		let rma = plan.slots()[packed]
			.matches()
			.iter()
			.find(|image| image.ends_with("Leaf_RMA.png"))
			.cloned();
		plan.choose(packed, rma);
		let selection = plan.selection();
		let (_, mut plan) = project.assets.check_drop(&path).await.unwrap().assets.remove(0).1.unwrap();
		assert!(plan.restore(&selection), "the choice is taken again");
		let FileImport::Added { id, .. } = project.assets.import_plan(plan.clone(), "plants/", false).await.unwrap() else {
			panic!("first import must succeed");
		};
		let model = project.assets.model(&id, &[]).await.unwrap();
		let material = model.materials[0].name.clone().unwrap();
		assert_eq!(
			model.settings["asset"][&material]["variables"],
			json!({ "rma": "plants/Leaf_RMA.png" })
		);
		let edit = (
			vec!["asset".to_owned(), material, "double_sided".to_owned()],
			Some(json!(true)),
		);
		project.assets.set_settings(&id, &[edit]).await.unwrap();
		let edited = project.assets.model(&id, &[]).await.unwrap();
		pack(b"updated");
		assert!(matches!(
			project.assets.import_plan(plan, "plants/", true).await.unwrap(),
			FileImport::Added { .. }
		));
		assert_eq!(project.assets.model(&id, &[]).await.unwrap(), edited);
		assert_eq!(project.assets.read_source("plants/Leaf_RMA.png").await.unwrap(), b"updated");
	}

	/// A glTF triangle per name in `materials`, each drawn with its own material that has no textures.
	fn painted(materials: &[&str]) -> String {
		let primitives: Vec<_> = (0..materials.len())
			.map(|material| json!({ "attributes": { "POSITION": 0 }, "material": material }))
			.collect();
		let mut source: serde_json::Value = serde_json::from_slice(&model("shared.bin", "unused.png", &["Kit"])).unwrap();
		source["buffers"][0]["uri"] = json!(format!("data:application/octet-stream;base64,{}", "A".repeat(48)));
		source["images"] = json!([]);
		source["materials"] = materials.iter().map(|name| json!({ "name": name })).collect();
		source["meshes"][0]["primitives"] = json!(primitives);
		source.to_string()
	}

	#[crate::r#async::test]
	async fn images_go_on_the_material_their_name_says() {
		let project = Project::new("materials");
		let file = project.export("Kit.gltf", painted(&["Oak", "Iron"]));
		for name in [
			"Oak_Albedo.png",
			// The standard material takes the base color, so nothing has to be asked.
			"Oak_Diffuse.png",
			"Kit_Iron_Albedo.png",
			"Iron_ORM.png",
			"Kit_Normal.png",
			"Brass_Albedo.png",
		] {
			project.export(name, "png");
		}
		let (_, plan) = project.assets.check_drop(&file).await.unwrap().assets.remove(0).1.unwrap();
		let taken: Vec<_> = plan
			.chosen()
			.map(|(slot, image)| (slot.material(), slot.role(), image.file_name().unwrap().to_str().unwrap()))
			.collect();
		// What's named after the whole model could go on either, so neither takes it.
		assert_eq!(
			taken,
			[
				("Oak", "base_color", "Oak_Albedo.png"),
				("Iron", "base_color", "Kit_Iron_Albedo.png"),
				("Iron", "packed", "Iron_ORM.png"),
			]
		);
		let FileImport::Added { id, created, .. } = project.assets.import_plan(plan, "props/", false).await.unwrap() else {
			panic!("the folder is empty");
		};
		assert!(!created.contains(&"props/Kit_Normal.png".to_owned()), "{created:?}");
		let model = project.assets.model(&id, &[]).await.unwrap();
		for (material, image) in [("Oak", "props/Oak_Albedo.png"), ("Iron", "props/Kit_Iron_Albedo.png")] {
			let material = model
				.materials
				.iter()
				.find(|other| other.name.as_deref() == Some(material))
				.unwrap();
			let name = material.name.as_deref().unwrap();
			assert_eq!(model.settings["asset"][name]["variables"]["base_color"], image);
		}
	}

	#[crate::r#async::test]
	async fn a_models_material_is_hoisted_into_a_variant_that_gives_every_parameter() {
		let project = Project::new("hoist");
		let parent = "{ domain: 'World', graph: 'paint.bemx', variables: [
			{ name: 'base_color', data_type: 'Texture2D', fallback: [1, 1, 1] },
			{ name: 'normal', data_type: 'Texture2D', fallback: [0, 0, 1] },
			{ name: 'shine', data_type: 'float', value: 0.5 },
		] }";
		project.assets.write_source("paint.bema", parent.as_bytes()).await.unwrap();
		project
			.assets
			.write_source("props/kit.gltf", painted(&["Oak/2"]).as_bytes())
			.await
			.unwrap();
		project.assets.write_source("props/kit Oak_2.bema", b"{}").await.unwrap();
		let change = |binding| [(vec!["asset".to_owned(), "Oak/2".to_owned()], Some(binding))];
		let binding = json!({ "parent": "paint.bema", "double_sided": true, "variables": { "base_color": "./oak.png" } });

		let id = project
			.assets
			.hoist_material("props/kit.gltf", &change(binding), "Oak/2")
			.await
			.unwrap();
		assert_eq!(id, "props/kit Oak_2 2.bema", "another asset has the first name");
		let source: serde_json::Value = serde_json::from_slice(&project.assets.read_source(&id).await.unwrap()).unwrap();
		assert_eq!(
			source,
			json!({
				"parent": "paint.bema",
				"double_sided": true,
				"variables": [{ "name": "base_color", "value": "props/oak.png" }, { "name": "shine", "value": 0.5 }],
			})
		);
		// A variant with patterns is its author's to change.
		let pattern = json!({ "parent": "paint.bema", "variables": { "base_color": "./{stem}.png" } });
		for binding in [pattern, json!({ "asset": id })] {
			assert!(
				project
					.assets
					.hoist_material("props/kit.gltf", &change(binding), "Oak/2")
					.await
					.is_err()
			);
		}
	}

	#[crate::r#async::test]
	async fn an_asset_goes_in_under_the_name_the_user_gives_it() {
		let project = Project::new("named");
		let file = project.export("Kit.gltf", painted(&["Oak"]));
		project.export("Oak_Albedo.png", "png");
		let (_, mut plan) = project.assets.check_drop(&file).await.unwrap().assets.remove(0).1.unwrap();
		assert_eq!(plan.name(), "Kit.gltf");
		plan.rename("Garden: shed");
		assert_eq!(plan.name(), "Garden_ shed.gltf");
		let imported = project.assets.import_plan(plan, "props/", false).await.unwrap();
		assert!(
			matches!(imported, FileImport::Added { ref id, .. } if id == "props/Garden_ shed.gltf"),
			"{imported:?}"
		);
		// The image keeps its own name.
		assert_eq!(project.sources().await, ["props/Garden_ shed.gltf", "props/Oak_Albedo.png"]);
	}

	#[crate::r#async::test]
	async fn files_of_one_name_keep_the_folders_they_came_in() {
		let project = Project::new("folders");
		for folder in ["a", "b"] {
			std::fs::create_dir_all(project.directory.join("export/pack").join(folder)).unwrap();
			project.export(&format!("pack/{folder}/Rock.gltf"), painted(&[folder]));
		}
		let dropped = project
			.assets
			.check_drop(&project.directory.join("export/pack"))
			.await
			.unwrap();
		for (_, asset) in dropped.assets {
			let imported = project.assets.import_plan(asset.unwrap().1, "props/", false).await.unwrap();
			assert!(matches!(imported, FileImport::Added { .. }), "{imported:?}");
		}
		assert_eq!(project.sources().await, ["props/a/Rock.gltf", "props/b/Rock.gltf"]);
	}

	#[crate::r#async::test]
	async fn rejects_a_bundle_with_parent_traversal() {
		let project = Project::new("zip-traversal");
		let path = bundle(&project, &[("valid.png", b"image"), ("../outside.png", b"outside")]);
		assert!(project.assets.check_drop(&path).await.is_err());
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

		let added = project.assets.import_file(&file, "props/", false).await.unwrap();
		let created = ["props/kit.bin", "props/textures/oak wood.png", "props/Kit.gltf"].map(String::from);
		assert_eq!(
			added,
			FileImport::Added {
				id: "props/Kit.gltf".into(),
				created: created.to_vec(),
				classes: &["Mesh", "Animation"],
			}
		);
		assert_eq!(
			project.assets.read_source("props/textures/oak wood.png").await.unwrap(),
			b"png"
		);

		// The same files again change nothing, so removing that import's files would remove none.
		assert_eq!(
			project.assets.import_file(&file, "props/", false).await.unwrap(),
			FileImport::Added {
				id: "props/Kit.gltf".into(),
				created: Vec::new(),
				classes: &["Mesh", "Animation"],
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
			project.assets.import_file(&file, "/", false).await.unwrap(),
			FileImport::Taken(vec!["Textures/Wood.png".into()])
		);
		assert_eq!(
			project.sources().await,
			["Textures/Wood.png"],
			"nothing is written before the user decides"
		);

		let replaced = project.assets.import_file(&file, "/", true).await.unwrap();
		assert_eq!(
			replaced,
			FileImport::Added {
				id: "kit.gltf".into(),
				created: vec!["kit.bin".into(), "kit.gltf".into()],
				classes: &["Mesh", "Animation"],
			}
		);
	}

	#[crate::r#async::test]
	async fn a_checked_model_says_what_it_holds_or_what_is_missing() {
		let project = Project::new("checked");
		let file = project.export("kit.gltf", model("kit.bin", "textures/wood.png", &["Chair", "Table"]));
		let missing = project.assets.check_file(&file).await.unwrap_err();
		assert!(missing.contains("kit.bin"), "{missing}");

		project.export("kit.bin", [0; 36]);
		project.export("textures/wood.png", "wood");
		let summary = project.assets.check_file(&file).await.unwrap();
		let bytes = std::fs::metadata(&file).unwrap().len() + 36 + 4;
		assert_eq!(
			summary,
			FileCheck {
				holds: vec![Held { count: 2, one: "mesh", many: "meshes" }],
				bytes,
				files: vec!["kit.bin".into(), "textures/wood.png".into()],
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
			"textures/%2E%2E/../wood.png",
		];
		for (index, image) in outside.into_iter().enumerate() {
			let file = project.export(&format!("{index}.gltf"), model("kit.bin", image, &["Chair"]));
			let error = project.assets.import_file(&file, "/", false).await.unwrap_err();
			let named = urlencoding::decode(image).unwrap();
			assert!(error.contains(&*named) && error.contains(".glb"), "{error}");
		}
		let missing = project.export("missing.gltf", model("kit.bin", "gone.png", &["Chair"]));
		assert!(
			project
				.assets
				.import_file(&missing, "/", false)
				.await
				.unwrap_err()
				.contains("gone.png")
		);
		for (name, contents) in [("damaged.glb", "glTF"), ("notes.txt", "text"), ("a#b.gltf", "{}")] {
			let file = project.export(name, contents);
			assert!(
				project
					.assets
					.import_file(&file, "/", false)
					.await
					.unwrap_err()
					.contains(name)
			);
		}
		assert_eq!(project.sources().await, Vec::<String>::new());
	}

	#[crate::r#async::test]
	async fn a_stage_brings_every_layer_it_reaches() {
		let project = Project::new("stage");
		std::fs::create_dir_all(project.directory.join("export/parts")).unwrap();
		project.export("base.usda", "#usda 1.0\n");
		project.export(
			"parts/chair.usda",
			"#usda 1.0\n(\n    subLayers = [@../base.usda@]\n)\ndef \"Chair\" (\n    variants = { string size = \"big\" }\n    prepend variantSets = \"size\"\n)\n{\n    variantSet \"size\" = {\n        \"big\" {\n        }\n        \"small\" (\n            references = @./small.usda@\n        ) {\n        }\n    }\n}\n",
		);
		project.export("parts/small.usda", "#usda 1.0\n");
		// A texture isn't a layer, and the bake reads none.
		let file = project.export(
			"room.usda",
			"#usda 1.0\ndef \"Chair\" (\n    references = @parts/chair.usda@\n)\n{\n    custom asset picture = @gone.png@\n}\n",
		);

		let FileImport::Added { id, created, .. } = project.assets.import_file(&file, "sets/", false).await.unwrap() else {
			panic!("the folder is empty");
		};
		assert_eq!((id.as_str(), created.last().unwrap().as_str()), ("sets/room.usda", "sets/room.usda"));
		assert_eq!(
			project.sources().await,
			["sets/base.usda", "sets/parts/chair.usda", "sets/parts/small.usda", "sets/room.usda"]
		);

		project.export("room.usda", "#usda 1.0\n(\n    subLayers = [@../outside.usda@]\n)\n");
		assert!(project.assets.check_file(&file).await.unwrap_err().contains("../outside.usda"));
	}

	#[crate::r#async::test]
	async fn obj_import_copies_the_library_and_its_maps() {
		let project = Project::new("obj");
		let file = project.export(
			"chair.OBJ",
			"mtllib mats/chair.mtl\no Seat\nv 0 0 0\nv 1 0 0\nv 0 1 0\nusemtl Wood\nf 1 2 3\n",
		);
		std::fs::create_dir_all(project.directory.join("export/mats")).unwrap();
		project.export("mats/chair.mtl", "newmtl Wood\nKd 1 1 1\nmap_Kd grain.png\n");
		project.export("mats/grain.png", "png");
		let FileImport::Added { id, created, .. } = project.assets.import_file(&file, "props/", false).await.unwrap() else {
			panic!("the folder is empty");
		};
		assert!(created.contains(&"props/mats/chair.mtl".to_owned()));
		assert!(created.contains(&"props/mats/grain.png".to_owned()));
		assert!(created.contains(&"props/chair.obj".to_owned()));
		let model = project.assets.model(&id, &[]).await.unwrap();
		assert!(model.nodes.iter().any(|node| node.triangles == 1));
		assert_eq!(model.materials[0].name.as_deref(), Some("Wood"));
		assert!(matches!(
			&model.materials[0].binding,
			crate::asset::ModelMaterialBinding::Inline { parent, .. } if *parent == model.materials[0].original
		));
	}

	#[crate::r#async::test]
	async fn a_coarse_drop_and_its_folder_identify_the_same_textured_model() {
		use crate::asset::handler::implementations::{
			models::test_helpers::{generated_rgba8_png, stored_model},
			shaders::bema::{BEMAAssetHandler, tests::MinimalTestShaderGenerator},
		};
		use crate::resources::{
			geometry::mesh::MeshModel,
			shading::material::{ValueModel, VariantModel},
		};
		let mut project = Project::new("siblings");
		let engine = project.directory.join("assets/byte_engine/rendering");
		std::fs::create_dir_all(&engine).unwrap();
		for file in ["standard.bema", "standard.bemx"] {
			std::fs::copy(
				Path::new(env!("CARGO_MANIFEST_DIR"))
					.join("../byte-engine/assets/rendering")
					.join(file),
				engine.join(file),
			)
			.unwrap();
		}
		project.assets.set_program_generator("World", MinimalTestShaderGenerator);
		project.assets.add_asset_handler(BEMAAssetHandler);
		let fine = project.export("Fern_LOD0.FBX", include_bytes!("test_data/leaf_lod0_ascii.fbx"));
		let coarse = project.export("Fern_LOD1.FBX", include_bytes!("test_data/leaf_lod1_ascii.fbx"));
		let png = generated_rgba8_png(4, 4, &[127; 64]);
		for name in [
			"Fern_4K_Albedo.png",
			"textures/Fern_Normal_4K.png",
			"Fern_Roughness.png",
			"Fern_AO.png",
			"Fern_Metallic.png",
			"Fern_Opacity.png",
			"Fern_2K_Emissive.png",
			"Fern_4K_Emissive.png",
			"Fern_Pot_Normal.png",
			"Other_Albedo.png",
		] {
			project.export(name, &png);
		}
		let folder = project.assets.check_drop(fine.parent().unwrap()).await.unwrap().assets;
		assert_eq!(folder.len(), 1);
		assert_eq!(folder[0].0, fine);
		let dropped = project.assets.check_drop(&coarse).await.unwrap();
		assert_eq!(folder, dropped.assets);
		// A file dropped by itself can also come without what's beside it.
		let (alone, plan) = dropped.alone.unwrap();
		assert_eq!((plan.file(), plan.levels(), filled(&plan)), (coarse.as_path(), &[][..], vec![]));
		assert!(alone.files.is_empty());
		let (check, original) = folder[0].1.as_ref().unwrap();
		assert_eq!(check.files, ["Fern_LOD1.FBX"]);
		// Of two sizes of one image the larger is taken, and the user's choice wins over it.
		assert!(filled(original).contains(&("emission", "Fern_4K_Emissive.png")));
		let mut plan = original.clone();
		plan.toggle_level(0);
		let emission = plan.slots().iter().position(|slot| slot.role() == "emission").unwrap();
		plan.choose(emission, Some(fine.with_file_name("Fern_2K_Emissive.png")));
		let chosen = "Fern_2K_Emissive.png";
		let FileImport::Added { id, created, .. } = project.assets.import_plan(plan, "review/", false).await.unwrap() else {
			panic!("the destination is empty");
		};
		assert!(created.contains(&format!("review/{chosen}")));
		assert!(!created.contains(&"review/Fern_LOD1.fbx".to_owned()));
		assert_eq!(id, "review/Fern_LOD0.fbx", "without its levels it's a plain model");
		let FileImport::Added { id, created, .. } = project.assets.import_file(&coarse, "plants/", false).await.unwrap() else {
			panic!("the project was empty");
		};
		assert_eq!(id, "plants/Fern.mesh.bead");
		assert!(created.contains(&"plants/Fern_LOD1.fbx".to_owned()));
		let model = project.assets.model(&id, &[]).await.unwrap();
		assert_eq!(model.levels, [Some("plants/Fern_LOD1.fbx".to_owned())]);
		// The files it's made of aren't meshes to pick or to bake on their own.
		let meshes = project.assets.assets(&["Mesh"]).await.unwrap();
		let meshes: Vec<_> = meshes.iter().map(|asset| asset.id.as_str()).collect();
		assert_eq!(meshes, [id.as_str(), "review/Fern_LOD0.fbx"]);
		let discovered = project.assets.discover().await.unwrap();
		assert!(discovered.contains(&id) && !discovered.iter().any(|id| id.starts_with("plants/Fern_LOD")));
		project.assets.bake(&id).await.unwrap();
		let mesh: MeshModel = stored_model(&project.assets, &id);
		assert_eq!(mesh.primitives[0].lods.last().unwrap().vertex_count, 4);
		assert!(mesh.primitives[0].lods.iter().all(|level| level.authored));
		// The mesh file's settings hold the variant, so it's the file's own, and bakes the same when it's asked for alone.
		let variant_id = mesh.materials[0].id().as_ref().to_owned();
		assert!(variant_id.starts_with("plants/Fern.mesh.bead#materials/"), "{variant_id}");
		project.assets.bake(&variant_id).await.unwrap();
		let variant: VariantModel = stored_model(&project.assets, &variant_id);
		assert_eq!(variant.alpha_mode, crate::types::AlphaMode::Mask(0.5));
		let mut bound = variant
			.variables
			.iter()
			.map(|v| match &v.value {
				ValueModel::Image(image) => image.id().as_ref().to_string(),
				_ => panic!("expected a texture"),
			})
			.collect::<Vec<_>>();
		bound.sort();
		assert_eq!(
			bound,
			[
				"plants/Fern_4K_Albedo.png",
				"plants/Fern_4K_Emissive.png",
				"plants/Fern_AO.png",
				"plants/Fern_Metallic.png",
				"plants/Fern_Opacity.png",
				"plants/Fern_Roughness.png",
				"plants/textures/Fern_Normal_4K.png"
			]
		);
		let FileImport::Added { created, .. } = project.assets.import_file(&fine, "plants/", false).await.unwrap() else {
			panic!("unchanged imports have no conflicts");
		};
		assert!(created.is_empty());
	}

	#[crate::r#async::test]
	async fn a_fbx_brings_the_textures_its_materials_draw_with() {
		let mut project = Project::new("fbx");
		use crate::asset::handler::implementations::shaders::bema::{BEMAAssetHandler, tests::MinimalTestShaderGenerator};
		project.assets.set_program_generator("World", MinimalTestShaderGenerator);
		project.assets.add_asset_handler(BEMAAssetHandler);
		let file = project.export(
			"chair.FBX",
			include_bytes!("test_data/textured_material_ascii.fbx"),
		);
		let missing = project.assets.check_file(&file).await.unwrap_err();
		assert!(missing.contains(".png"), "{missing}");

		std::fs::create_dir_all(project.directory.join("export/textures")).unwrap();
		let textures = ["base", "normal", "rough", "cutout"].map(|name| format!("textures/{name}.png"));
		for texture in &textures {
			project.export(
				texture,
				crate::asset::handler::implementations::models::test_helpers::generated_rgba8_png(1, 1, &[128; 4]),
			);
		}
		let FileImport::Added { id, created, .. } = project.assets.import_file(&file, "props/", false).await.unwrap() else {
			panic!("the folder is empty");
		};
		assert_eq!(id, "props/chair.fbx");
		assert!(created.contains(&id) && created.contains(&format!("{id}.bead")));
		assert!(
			created
				.iter()
				.any(|id| textures.iter().any(|texture| *id == format!("props/{texture}")))
		);

		let model = project.assets.model("props/chair.fbx", &[]).await.unwrap();
		assert!(model.nodes.iter().any(|node| node.triangles > 0) && !model.materials.is_empty());
		let material = model.materials[0].name.clone().unwrap();
		let crate::asset::ModelMaterialBinding::Inline { parameters, .. } = &model.materials[0].binding else {
			panic!("the textured material should have an editable variant");
		};
		assert!(parameters[0].value.as_str().unwrap().starts_with("props/chair.fbx#images/"));
		project.assets.bake(&id).await.unwrap();
		let parameter = ["asset", &material, "variables", &parameters[0].name].map(str::to_owned);
		let edit = (parameter.into(), Some(serde_json::json!("props/textures/normal.png")));
		project.assets.set_settings(&id, &[edit]).await.unwrap();
		let edited = project.assets.model(&id, &[]).await.unwrap();
		let FileImport::Added { created, .. } = project.assets.import_file(&file, "props/", false).await.unwrap() else {
			panic!("the same model should import without conflicts");
		};
		assert!(created.is_empty());
		assert_eq!(project.assets.model(&id, &[]).await.unwrap(), edited);
		// Parts are made of a glTF's nodes only.
		assert!(model.nodes.iter().all(|node| node.problem == Some(crate::asset::PartProblem::Format)));
		assert!(!model.ignored.contains(&"skeleton"));
	}

	#[crate::r#async::test]
	async fn a_file_that_could_never_bake_is_refused() {
		let project = Project::new("never");
		let font = project.export("theme.ttf", "not a font");
		let error = project.assets.check_file(&font).await.unwrap_err();
		assert!(error.contains("theme.ttf"), "{error}");

		let picture = project.export("wood.PNG", "png");
		assert_eq!(
			project.assets.import_file(&picture, "/", false).await.unwrap(),
			FileImport::Added {
				id: "wood.png".into(),
				created: vec!["wood.png".into()],
				classes: &["Image", "Flipbook"],
			}
		);
	}

	#[crate::r#async::test]
	async fn parts_are_named_after_their_nodes_and_made_once() {
		let project = Project::new("parts");
		project.export("kit.bin", [0; 36]);
		project.export("textures/wood.png", "png");
		let nodes = ["Chair", "chair", "Oak/Table", "Twin", "Twin"];
		let file = project.export("kit.gltf", model("kit.bin", "textures/wood.png", &nodes));
		project.assets.import_file(&file, "props/", false).await.unwrap();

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
			project.assets.model(&created[0].id, &[]).await.unwrap().part.as_deref(),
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
