//! Group dropped files before copying them. Only explicit model references and unambiguous sibling names join a model.

use super::*;
use crate::asset::rename::split_name;
use crate::processing::processors::image::{Semantic, guess_semantic_from_name, resolution};
use crate::resources::geometry::mesh::MAX_PRIMITIVE_LODS;

/// The `ImportPlan` struct is one asset a drop makes, with what comes with it, so a tool can show it and let the user
/// change it. [`AssetManager::check_drop`] makes the plans, and [`AssetManager::import_plan`] carries one out.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ImportPlan {
	pub(super) file: PathBuf,
	pub(super) archive: Option<PathBuf>,
	/// Where the file goes under the folder the user picks: empty, or a folder ID such as `rocks/`. It keeps files of one
	/// name from different folders apart.
	pub(super) folder: String,
	pub(super) levels: Vec<(String, bool)>,
	pub(super) slots: Vec<TextureSlot>,
	/// The model's name without its detail level, which its textures' names start with.
	base: String,
	/// The name several variants of one scanned plant share, which their common textures' names start with.
	pub(super) shared: Option<String>,
	/// The images beside the model that the model itself doesn't name.
	images: Vec<PathBuf>,
	/// The name the user gave it instead of its file's.
	name: Option<String>,
}

/// The `TextureSlot` struct is one texture a model's material can draw with, for a tool to show and fill.
///
/// Only a material that the file gives no textures has slots, so an image in one is always drawn.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TextureSlot {
	pub(super) material: String,
	role: &'static str,
	matches: Vec<PathBuf>,
	chosen: Option<PathBuf>,
	asks: bool,
}

impl TextureSlot {
	pub fn material(&self) -> &str {
		&self.material
	}

	/// The input of the standard material it fills, such as `base_color`, or `packed` for a texture with several.
	pub fn role(&self) -> &'static str {
		self.role
	}

	/// The images whose names fit the slot.
	pub fn matches(&self) -> &[PathBuf] {
		&self.matches
	}

	pub fn chosen(&self) -> Option<&Path> {
		self.chosen.as_deref()
	}

	/// Whether several images fit and nothing tells which is right, so the user has to say.
	pub fn asks(&self) -> bool {
		self.asks
	}

	/// What the channels of `image` hold, in their order, when the slot takes an image with several maps in it.
	pub fn packing(&self, image: &Path) -> Option<&'static str> {
		match semantic(image) {
			_ if self.role != "packed" => None,
			Semantic::Rma => Some("Roughness, metalness, occlusion"),
			Semantic::Orm => Some("Occlusion, roughness, metalness"),
			_ => None,
		}
	}

	/// The parameter of the standard material that `image` sets in this slot.
	pub(super) fn parameter(&self, image: &Path) -> &'static str {
		if self.role != "packed" {
			return self.role;
		}
		match semantic(image) {
			Semantic::Rma => "rma",
			_ => "orm",
		}
	}
}

/// What a texture's name says it holds.
fn semantic(image: &Path) -> Semantic {
	guess_semantic_from_name(ResourceId::new(name_of(image)).get_base())
}

/// The file's name, or nothing for one that isn't text.
fn name_of(path: &Path) -> &str {
	path.file_name().and_then(|name| name.to_str()).unwrap_or_default()
}

/// Whether `path` ends in one of `extensions`, in any case.
fn is_any(path: &Path, extensions: &[&str]) -> bool {
	let extension = path.extension().and_then(|extension| extension.to_str());
	extension.is_some_and(|extension| extensions.iter().any(|known| extension.eq_ignore_ascii_case(known)))
}

/// Whether `path` is an image a material can draw with.
pub fn is_texture(path: &Path) -> bool {
	is_any(path, &["png", "jpg", "jpeg", "exr"])
}

/// Whether `path` is a USD stage, which is a level.
pub fn is_stage(path: &Path) -> bool {
	is_any(path, &["usd", "usda", "usdc"])
}

/// The one of `matches` to use: the only one, or the largest of several sizes of the same image. `None` when they are
/// different images, such as `Rock_ORM` and `Rock_RMA`.
///
/// Scans come with a diffuse image beside the base color, for renderers without metals. The standard material takes the
/// base color, so that one wins.
fn best(matches: &[PathBuf]) -> Option<&PathBuf> {
	let diffuse = |path: &&PathBuf| name_of(path).to_ascii_lowercase().contains("diffuse");
	let (other, rest): (Vec<_>, Vec<_>) = matches.iter().partition(diffuse);
	let matches = if rest.is_empty() { other } else { rest };
	// The name without its size and extension, and the size, such as 4 for `4K`.
	let parts = |path: &Path| {
		let stem = path.file_stem().and_then(|stem| stem.to_str()).unwrap_or_default();
		let (sizes, name): (Vec<&str>, Vec<&str>) = stem.split(['_', '-', '.', ' ']).partition(|token| resolution(token));
		let size = sizes.first().and_then(|size| size[..size.len() - 1].parse::<u32>().ok());
		(name.join("_").to_lowercase(), size.unwrap_or(0))
	};
	let (name, _) = parts(matches.first()?);
	let same = matches.iter().all(|path| parts(path).0 == name);
	// The first of the largest, so a list in order gives the same answer every time.
	same.then(|| matches.into_iter().rev().max_by_key(|path| parts(path).1))
		.flatten()
}

/// Pairs the texture `parameters` of a material, by name, with the one of `images` whose name says it holds the same map,
/// such as `normal` or `normal_map` with `Rock_Normal_4K.png`. Each pair has the parameter's index.
///
/// Of several sizes of one image, the largest is taken. A parameter is left out when nothing tells what it takes: its
/// name doesn't say, another parameter's says the same, or different images fit.
pub fn fit_textures(parameters: &[&str], images: &[PathBuf]) -> Vec<(usize, PathBuf)> {
	let maps: Vec<_> = parameters
		.iter()
		.map(|name| {
			let map = ["_map", "_texture", "_tex"].iter().find_map(|end| name.strip_suffix(end));
			guess_semantic_from_name(ResourceId::new(map.unwrap_or(name)).get_base())
		})
		.collect();
	let fit = |(index, map): (usize, &Semantic)| {
		if *map == Semantic::Other || maps.iter().filter(|other| *other == map).count() > 1 {
			return None;
		}
		let fitting: Vec<_> = images.iter().filter(|image| semantic(image) == *map).cloned().collect();
		Some((index, best(&fitting)?.clone()))
	};
	maps.iter().enumerate().filter_map(fit).collect()
}

/// Whether `path` is a model, whose materials can be bound to variants.
pub fn is_model(path: &Path) -> bool {
	is_any(path, &["fbx", "glb", "gltf", "obj"])
}

/// Collects ordinary files without following directory symlinks. A model folder contributes its models and their
/// dependencies. A folder without models contributes individual importable files.
fn contents(path: PathBuf) -> std::io::Result<Vec<PathBuf>> {
	if !path.is_dir() {
		return Ok(vec![path]);
	}
	let mut folders = vec![path];
	let mut files = Vec::new();
	while let Some(folder) = folders.pop() {
		for entry in std::fs::read_dir(folder)? {
			let entry = entry?;
			if entry.file_name().to_string_lossy().starts_with('.') {
				continue;
			}
			let kind = entry.file_type()?;
			if kind.is_dir() {
				folders.push(entry.path());
			} else if kind.is_file() {
				files.push(entry.path());
			}
		}
	}
	Ok(files)
}

/// Splits `Rock_LOD02` at the separator, keeping the exact spelling and padding the authored pattern needs.
pub(crate) fn level(stem: &str) -> Option<(&str, &str, &str)> {
	let prefix = stem.trim_end_matches(|c: char| c.is_ascii_digit());
	let digits = &stem[prefix.len()..];
	let index = prefix.len().checked_sub(4)?;
	let (name, marker) = prefix.split_at_checked(index)?;
	(!name.is_empty()
		&& marker.starts_with(['_', '-', '.', ' '])
		&& marker[1..].eq_ignore_ascii_case("lod")
		&& digits.parse::<u32>().is_ok_and(|n| n < u32::MAX))
	.then_some((name, marker, digits))
}

/// Matches the whole model stem followed by a map role, optionally with a resolution such as `4K`.
fn texture(name: &str, base: &str) -> Option<&'static str> {
	let (stem, _) = name.rsplit_once('.')?;
	let (prefix, tail) = stem.split_at_checked(base.len())?;
	if !prefix.eq_ignore_ascii_case(base) || !tail.starts_with(['_', '-', '.', ' ']) {
		return None;
	}
	let mut tokens = tail.split(['_', '-', '.', ' ']).filter(|s| !s.is_empty());
	let first = tokens.next()?;
	let sized = resolution(first);
	let role = if sized { tokens.next()? } else { first };
	if role.eq_ignore_ascii_case("base") && tokens.next().is_none_or(|s| !s.eq_ignore_ascii_case("color")) {
		return None;
	}
	if let Some(last) = tokens.next()
		&& (sized || !resolution(last) || tokens.next().is_some())
	{
		return None;
	}
	match guess_semantic_from_name(ResourceId::new(name).get_base()) {
		Semantic::Albedo => Some("base_color"),
		Semantic::Normal => Some("normal"),
		Semantic::Metallic => Some("metalness"),
		Semantic::Roughness => Some("roughness"),
		Semantic::Orm | Semantic::Rma => Some("packed"),
		Semantic::Opacity => Some("opacity"),
		Semantic::AO => Some("occlusion"),
		Semantic::Emissive => Some("emission"),
		_ => None,
	}
}

/// Finds the finest available FBX and its coarser siblings. Other formats have no authored level reader.
fn siblings(file: PathBuf, files: Option<&[PathBuf]>) -> std::io::Result<ImportPlan> {
	let mut found = ImportPlan::single(file);
	let file = &found.file;
	let stem = file.file_stem().and_then(|s| s.to_str()).unwrap_or_default();
	let ext = file.extension().and_then(|s| s.to_str()).unwrap_or_default();
	let lod = level(stem);
	let base = lod.map_or(stem, |(base, ..)| base);
	// Megascans plant variants share the asset's resolution-tagged maps, but each has its own LOD chain.
	let shared = base.rsplit_once("_Var").filter(|(id, variant)| {
		ext.eq_ignore_ascii_case("fbx")
			&& lod.is_some()
			&& !id.is_empty()
			&& !id.contains('_')
			&& variant.len() == 1
			&& variant.as_bytes()[0].is_ascii_uppercase()
	});
	found.base = base.to_owned();
	found.shared = shared.map(|(id, _)| id.to_owned());
	let mut levels = Vec::new();
	let mut images = Vec::new();
	let folder = file.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."));
	let mut visit = |name: &str, directory: &str| {
		if !directory.is_empty() {
			return images.push(folder.join(directory).join(name));
		}
		if let Some((_, marker, digits)) = lod
			&& ext.eq_ignore_ascii_case("fbx")
			&& let Some((other, extension)) = name.rsplit_once('.')
			&& extension.eq_ignore_ascii_case(ext)
			&& let Some((other_base, other_marker, number)) = level(other)
			&& base == other_base
			&& marker == other_marker
			&& (digits.len() == number.len() || (!digits.starts_with('0') || digits == "0") && !number.starts_with('0'))
		{
			levels.push((number.parse::<u32>().unwrap(), name.to_owned()));
		} else {
			images.push(folder.join(name));
		}
	};
	let maps = |name: &str| name.eq_ignore_ascii_case("textures") || name.eq_ignore_ascii_case("maps");
	if let Some(files) = files {
		// Sorted paths keep each model directory contiguous, even in a collection with many assets.
		let start = files.partition_point(|path| path.as_path() < folder);
		for path in &files[start..] {
			let Ok(relative) = path.strip_prefix(folder) else { break };
			let Some(name) = relative.to_str() else { continue };
			match name.split_once('/') {
				None => visit(name, ""),
				Some((dir, child)) if maps(dir) && !child.contains('/') => visit(child, &name[..=dir.len()]),
				_ => {}
			}
		}
	} else {
		for entry in std::fs::read_dir(folder)? {
			let entry = entry?;
			let Ok(name) = entry.file_name().into_string() else { continue };
			let kind = entry.file_type()?;
			if kind.is_dir() && maps(&name) {
				let directory = format!("{name}/");
				for child in std::fs::read_dir(entry.path())? {
					let child = child?;
					if let Some(file) = child.file_name().to_str()
						&& !file.contains(RESERVED)
						&& child.file_type()?.is_file()
					{
						visit(file, &directory);
					}
				}
			} else if kind.is_file() && !name.contains(RESERVED) {
				visit(&name, "");
			}
		}
	}
	images.retain(|image| is_texture(image));
	images.sort_unstable();
	if levels.len() > 1 {
		levels.sort_unstable();
		if !levels.windows(2).any(|pair| pair[0].0 == pair[1].0) {
			found.file.set_file_name(&levels[0].1);
			found.levels = levels.into_iter().skip(1).map(|(_, name)| (name, true)).collect();
		}
	}
	found.images = images;
	Ok(found)
}

/// The deepest folder that holds all of `files`.
fn common_folder<'a>(files: impl Iterator<Item = &'a Path>) -> Option<PathBuf> {
	files.filter_map(Path::parent).map(Path::to_owned).reduce(|common, folder| {
		common
			.ancestors()
			.find(|common| folder.starts_with(common))
			.map(Path::to_owned)
			.unwrap_or_default()
	})
}

/// Joins the parts of a relative path as an asset ID does on every platform.
fn joined(path: &Path) -> String {
	path.iter().map(|part| part.to_string_lossy()).collect::<Vec<_>>().join("/")
}

impl AssetManager {
	/// Sorts what's in a dropped file, folder, or ZIP archive into the assets it makes. An asset that can't be added
	/// leaves the others available, and [`DropCheck::files`] tells which files none of them use.
	///
	/// Next, show each asset's [`ImportPlan`], and pass those the user wants to [`Self::import_plan`].
	pub async fn check_drop(&self, path: &Path) -> Result<DropCheck, String> {
		let zipped = path.extension().is_some_and(|ext| ext.eq_ignore_ascii_case("zip"));
		let (mut source, mut files) = if zipped {
			offloaded(path, archive::contents).await?
		} else {
			(archive::Source::default(), offloaded(path, contents).await?)
		};
		files.sort();
		let models = files.iter().any(|file| is_model(file));
		let mut results = Vec::new();
		let mut seen = HashSet::new();
		for file in &files {
			// Beside models, an image that no material takes is more likely a leftover than an asset, and a stage another
			// export of the same model.
			let beside = models && !is_model(file) && (is_texture(file) || is_stage(file));
			if beside || seen.contains(file) || (file != path && self.importer(file).is_err()) {
				continue;
			}
			let group = if zipped {
				let mut group = if models {
					siblings(file.clone(), Some(&files)).map_err(|e| e.to_string())?
				} else {
					ImportPlan::single(file.clone())
				};
				group.archive = Some(path.to_owned());
				group
			} else {
				ImportPlan::for_file(file).await?
			};
			if !seen.insert(group.file.clone()) {
				continue;
			}
			seen.extend(group.levels.iter().map(|(name, _)| group.file.with_file_name(name)));
			results.push((group.file.clone(), self.review(group, &mut source).await));
		}
		if results.is_empty() {
			return Err(format!(
				"Nothing was found in '{}'. The folder may contain no supported assets. Choose a folder with models or images.",
				path.display()
			));
		}
		// A model dropped on its own may bring files the user didn't mean to add, so it's also offered without them.
		let alone = match &results[..] {
			[(_, Ok((_, plan)))] if !zipped && is_model(path) && plan.has_related(path) => {
				self.review(ImportPlan::single(path.to_owned()), &mut source).await.ok()
			}
			_ => None,
		};
		let root = common_folder(results.iter().map(|(file, _)| file.as_path())).unwrap_or_default();
		for (file, result) in &mut results {
			if let Ok((_, plan)) = result
				&& let Some(folder) = file.parent().and_then(|folder| folder.strip_prefix(&root).ok())
				&& folder != Path::new("")
			{
				plan.folder = joined(folder) + "/";
			}
		}
		Ok(DropCheck {
			assets: results,
			alone,
			files,
		})
	}
}

impl ImportPlan {
	fn single(file: PathBuf) -> Self {
		Self {
			file,
			archive: None,
			folder: String::new(),
			levels: Vec::new(),
			slots: Vec::new(),
			base: String::new(),
			shared: None,
			images: Vec::new(),
			name: None,
		}
	}

	/// Keeps individual non-model imports independent of the directory contents.
	pub(super) async fn for_file(file: &Path) -> Result<Self, String> {
		if is_model(file) {
			offloaded(file, |path| siblings(path, None)).await
		} else {
			Ok(Self::single(file.to_owned()))
		}
	}

	/// The original file or ZIP to pass to [`AssetManager::check_drop`] for a fresh review.
	pub fn source(&self) -> &Path {
		self.archive.as_deref().unwrap_or(&self.file)
	}

	pub fn file(&self) -> &Path {
		&self.file
	}

	/// Coarser levels in order, with whether each will be copied.
	pub fn levels(&self) -> &[(String, bool)] {
		&self.levels
	}

	/// Whether the plan adds more than the model `dropped` and the files it names.
	fn has_related(&self, dropped: &Path) -> bool {
		self.file != dropped || !self.levels.is_empty() || self.slots.iter().any(|slot| !slot.matches.is_empty())
	}

	/// The name of the file that holds each coarser detail level, from level 1, or `None` for a level that doesn't come
	/// with the model. A level's number is its file's less the model's.
	pub(super) fn level_names(&self) -> Vec<Option<&str>> {
		let number = |name: &str| {
			let stem = name.rsplit_once('.').map_or(name, |(stem, _)| stem);
			level(stem).and_then(|(_, _, digits)| digits.parse::<usize>().ok())
		};
		let mut names = Vec::new();
		let Some(first) = number(name_of(&self.file)) else { return names };
		for (name, _) in self.levels.iter().filter(|(_, included)| *included) {
			// No model has levels past the most a primitive holds.
			if let Some(at) = number(name).map(|number| number - first).filter(|at| *at < MAX_PRIMITIVE_LODS) {
				names.resize(at, None);
				names[at - 1] = Some(name.as_str());
			}
		}
		names
	}

	/// Changes whether the level at `index` comes with the model.
	pub fn toggle_level(&mut self, index: usize) {
		if let Some((_, included)) = self.levels.get_mut(index) {
			*included = !*included;
		}
	}

	/// The name its file gets in the project, such as `chair.glb`, or `chair.mesh.bead` when it brings detail levels.
	pub fn name(&self) -> String {
		let file = self.named(name_of(&self.file));
		if self.level_names().is_empty() {
			file
		} else {
			format!("{}.{MESH_FILE_ASSET_TYPE}", split_name(&file).1)
		}
	}

	/// Gives it another name, without the extension; see [`split_name`]. Its detail levels take the name too.
	pub fn rename(&mut self, name: &str) {
		let file = name_of(&self.file);
		self.name = Some(file_stem(name, split_name(file).1));
	}

	/// The name that `file`, the model or one of its levels, gets.
	pub(super) fn named(&self, file: &str) -> String {
		let (_, name, end) = split_name(file);
		format!("{}{end}", self.name.as_deref().unwrap_or(name))
	}

	pub fn slots(&self) -> &[TextureSlot] {
		&self.slots
	}

	/// The images beside the model that can fill its slots, also those whose names say nothing.
	pub fn images(&self) -> &[PathBuf] {
		&self.images
	}

	/// Puts `image` in the slot at `index`, or leaves it empty for `None`. Any image will do, wherever it lies.
	pub fn choose(&mut self, index: usize, image: Option<PathBuf>) {
		if let Some(slot) = self.slots.get_mut(index) {
			slot.chosen = image;
			slot.asks = false;
		}
	}

	/// Makes the file go right into the folder passed to [`AssetManager::import_plan`], such as the one it was added to
	/// before.
	pub fn flatten(&mut self) {
		self.folder.clear();
	}

	/// The levels and textures the user chose, to [restore](Self::restore) when the same file is added again.
	pub fn selection(&self) -> Selection {
		let levels = self.levels.iter().filter(|(_, included)| *included);
		let textures = self
			.chosen()
			.map(|(slot, image)| (slot.material.clone(), slot.role.to_owned(), image.to_owned()));
		Selection {
			levels: levels.map(|(name, _)| name.clone()).collect(),
			textures: textures.collect(),
		}
	}

	/// Takes an earlier selection. Returns false when the model lacks a level or a material it names.
	pub fn restore(&mut self, selection: &Selection) -> bool {
		for (name, included) in &mut self.levels {
			*included = selection.levels.contains(name);
		}
		for slot in &mut self.slots {
			let of = |(material, role, _): &&(String, String, PathBuf)| *material == slot.material && role == slot.role;
			slot.chosen = selection.textures.iter().find(of).map(|(.., image)| image.clone());
			slot.asks = false;
		}
		self.selection() == *selection
	}

	/// Gives the images beside the model to the materials in `plain`, those the file gives no textures, by their names.
	/// The model itself reads the files it `names`, so none of them is offered.
	pub(super) fn assign(&mut self, plain: &[String], names: &[String]) {
		let mut images = std::mem::take(&mut self.images);
		images.retain(|image| !names.contains(&self.beside(image)));
		self.images = images;
		for material in plain {
			let mut slots: Vec<TextureSlot> = Vec::new();
			let slot = |role, matches| TextureSlot {
				material: material.clone(),
				role,
				matches,
				chosen: None,
				asks: false,
			};
			for image in &self.images {
				let Some(role) = self.role(material, plain.len() == 1, name_of(image)) else {
					continue;
				};
				match slots.iter_mut().find(|slot| slot.role == role) {
					Some(slot) => slot.matches.push(image.clone()),
					None => slots.push(slot(role, vec![image.clone()])),
				}
			}
			for slot in &mut slots {
				slot.chosen = best(&slot.matches).cloned();
				slot.asks = slot.chosen.is_none();
			}
			// What nearly every material has stays open for an image whose name says nothing.
			for role in ["base_color", "normal", "roughness"] {
				let packed = role == "roughness" && slots.iter().any(|slot| slot.role == "packed");
				if !packed && !slots.iter().any(|slot| slot.role == role) {
					slots.push(slot(role, Vec::new()));
				}
			}
			const ORDER: [&str; 8] = [
				"base_color",
				"normal",
				"packed",
				"roughness",
				"metalness",
				"occlusion",
				"opacity",
				"emission",
			];
			slots.sort_by_key(|slot| ORDER.iter().position(|role| *role == slot.role));
			self.slots.extend(slots);
		}
	}

	/// The role that the image called `name` has for `material`, or `None` when its name doesn't fit. An image named
	/// after the whole model fits only the `sole` material without textures.
	fn role(&self, material: &str, sole: bool, name: &str) -> Option<&'static str> {
		let whole = || {
			texture(name, &self.base).or_else(|| {
				let id = self.shared.as_ref()?;
				let (size, _) = name.strip_prefix(id.as_str())?.strip_prefix('_')?.split_once('_')?;
				resolution(size).then(|| texture(name, id))?
			})
		};
		texture(name, material)
			.or_else(|| texture(name, &format!("{}_{material}", self.base)))
			.or_else(|| sole.then(whole)?)
	}

	/// The maps a material goes without because each detail level has its own, such as `Rock_Normal_LOD0.png`: the
	/// material, the map's role, and the first such image.
	///
	/// A material draws every level with the same maps, so none of these is chosen. Show them to the user, who can
	/// [choose](Self::choose) one for all the levels.
	pub fn level_maps(&self) -> Vec<(&str, &'static str, &Path)> {
		let mut materials: Vec<&str> = self.slots.iter().map(TextureSlot::material).collect();
		materials.dedup();
		let mut maps: Vec<(&str, &'static str, &Path)> = Vec::new();
		for &material in &materials {
			// A packed map fills the roles of the maps in it.
			let filled = |role: &str| {
				self.chosen().any(|(slot, _)| {
					slot.material == material
						&& (slot.role == role
							|| slot.role == "packed" && ["roughness", "metalness", "occlusion"].contains(&role))
				})
			};
			for image in &self.images {
				let Some((stem, extension)) = name_of(image).rsplit_once('.') else {
					continue;
				};
				let Some((name, ..)) = level(stem) else { continue };
				if let Some(role) = self.role(material, materials.len() == 1, &format!("{name}.{extension}"))
					&& !filled(role)
					&& !maps.iter().any(|(of, known, _)| *of == material && *known == role)
				{
					maps.push((material, role, image));
				}
			}
		}
		maps
	}

	/// Each filled slot with its image.
	pub(super) fn chosen(&self) -> impl Iterator<Item = (&TextureSlot, &Path)> {
		self.slots.iter().filter_map(|slot| Some((slot, slot.chosen()?)))
	}

	/// The path `file` gets relative to the model: the one it has, or its name alone when it lies outside the model's
	/// folder.
	pub fn beside(&self, file: &Path) -> String {
		let folder = self.file.parent().unwrap_or(Path::new(""));
		match file.strip_prefix(folder) {
			Ok(path) => joined(path),
			Err(_) => file.file_name().unwrap_or_default().to_string_lossy().into_owned(),
		}
	}
}
