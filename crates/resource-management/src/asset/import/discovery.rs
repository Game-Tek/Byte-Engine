//! Group dropped files before copying them. Only explicit model references and unambiguous sibling names join a model.

use super::*;
use crate::processing::processors::image::{Semantic, guess_semantic_from_name, resolution};

/// The `ImportPlan` struct lets a tool review the files discovered by [`AssetManager::check_drop`].
/// Select optional levels and textures before passing the plan to [`AssetManager::import_plan`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ImportPlan {
	pub(super) file: PathBuf,
	pub(super) archive: Option<PathBuf>,
	pub(super) levels: Vec<(String, bool)>,
	pub(super) pattern: Option<String>,
	pub(super) maps: Vec<TextureChoice>,
}

/// The `TextureChoice` struct lets a tool select one candidate for a surface input or omit that input.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TextureChoice {
	role: &'static str,
	candidates: Vec<String>,
	selected: Option<usize>,
}

impl TextureChoice {
	pub fn role(&self) -> &'static str {
		self.role
	}

	pub fn candidates(&self) -> &[String] {
		&self.candidates
	}

	pub fn selected(&self) -> Option<&str> {
		self.selected.map(|i| self.candidates[i].as_str())
	}

	/// Cycles through the matching files, then leaves the input unassigned.
	fn cycle(&mut self) {
		let next = self.selected.map_or(0, |i| i + 1);
		self.selected = (next < self.candidates.len()).then_some(next);
	}
}

/// Returns whether this format supports editable material bindings.
fn model(path: &Path) -> bool {
	path.extension().and_then(|s| s.to_str()).is_some_and(|ext| {
		["fbx", "glb", "gltf", "obj"]
			.iter()
			.any(|known| ext.eq_ignore_ascii_case(known))
	})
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
fn level(stem: &str) -> Option<(&str, &str, &str)> {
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
	let (stem, ext) = name.rsplit_once('.')?;
	if !["png", "jpg", "jpeg", "exr"]
		.iter()
		.any(|known| ext.eq_ignore_ascii_case(known))
	{
		return None;
	}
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
	let mut levels = Vec::new();
	let mut add_map = |name: &str, directory: &str| {
		if let Some(role) = texture(name, base).or_else(|| {
			let (id, _) = shared?;
			let (size, _) = name.strip_prefix(id)?.strip_prefix('_')?.split_once('_')?;
			resolution(size).then(|| texture(name, id))?
		}) {
			let path = format!("{directory}{name}");
			if let Some(map) = found.maps.iter_mut().find(|map| map.role == role) {
				map.candidates.push(path);
				map.selected = None;
			} else {
				found.maps.push(TextureChoice {
					role,
					candidates: vec![path],
					selected: Some(0),
				});
			}
		}
	};
	let folder = file.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."));
	let mut visit = |name: &str, directory: &str| {
		if !directory.is_empty() {
			return add_map(name, directory);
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
			add_map(name, "");
		}
	};
	let maps = |name: &str| name.eq_ignore_ascii_case("textures") || name.eq_ignore_ascii_case("maps");
	if let Some(files) = files {
		for path in files {
			let Ok(relative) = path.strip_prefix(folder) else { continue };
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
	found.maps.sort_unstable_by_key(|map| map.role);
	for map in &mut found.maps {
		map.candidates.sort_unstable();
	}
	if let Some((_, marker, _)) = lod
		&& levels.len() > 1
	{
		levels.sort_unstable();
		if !levels.windows(2).any(|pair| pair[0].0 == pair[1].0) {
			found.pattern = Some(format!("{{name}}{marker}{{level}}"));
			found.file.set_file_name(&levels[0].1);
			found.levels = levels.into_iter().skip(1).map(|(_, name)| (name, true)).collect();
		}
	}
	Ok(found)
}

impl AssetManager {
	/// Checks a dropped file, folder, or ZIP archive. Each result names one primary file to review before [`Self::import_plan`].
	/// A damaged asset leaves the other results available.
	pub async fn check_drop(&self, path: &Path) -> Result<DropCheck, String> {
		let zipped = path.extension().is_some_and(|ext| ext.eq_ignore_ascii_case("zip"));
		let mut files = if zipped {
			offloaded(path, archive::contents).await?
		} else {
			offloaded(path, contents).await?
		};
		files.sort();
		let models = files.iter().any(|file| model(file));
		let mut results = Vec::new();
		let mut seen = HashSet::new();
		for file in &files {
			if (models && !model(file)) || seen.contains(file) || (file != path && self.importer(file).is_err()) {
				continue;
			}
			let mut group = if zipped {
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
			let check = self.check_group(&mut group).await;
			results.push((group.file.clone(), check.map(|check| (check, group))));
		}
		if results.is_empty() {
			return Err(format!(
				"Nothing was found in '{}'. The folder may contain no supported assets. Choose a folder with models or images.",
				path.display()
			));
		}
		Ok(results)
	}
}

impl ImportPlan {
	fn single(file: PathBuf) -> Self {
		Self {
			file,
			archive: None,
			levels: Vec::new(),
			pattern: None,
			maps: Vec::new(),
		}
	}

	/// Keeps individual non-model imports independent of the directory contents.
	pub(super) async fn for_file(file: &Path) -> Result<Self, String> {
		if model(file) {
			offloaded(file, |path| siblings(path, None)).await
		} else {
			Ok(Self::single(file.to_owned()))
		}
	}

	pub fn file(&self) -> &Path {
		&self.file
	}

	/// Coarser levels in order, with whether each will be copied.
	pub fn levels(&self) -> &[(String, bool)] {
		&self.levels
	}

	/// Changes whether the level at `index` comes with the model.
	pub fn toggle_level(&mut self, index: usize) {
		if let Some((_, included)) = self.levels.get_mut(index) {
			*included = !*included;
		}
	}

	pub fn textures(&self) -> &[TextureChoice] {
		&self.maps
	}

	/// Changes the selected file for the surface input at `index`.
	pub fn cycle_texture(&mut self, index: usize) {
		if let Some(map) = self.maps.get_mut(index) {
			map.cycle();
		}
	}

	/// Only the chosen files contribute parameters to the material and its variant.
	pub(super) fn selected_maps(&self) -> impl Iterator<Item = (&'static str, &str)> {
		self.maps.iter().filter_map(|map| Some((map.role, map.selected()?)))
	}

	/// A model without texture slots needs a surface graph for its maps. Keep both sources editable in the project.
	pub(super) fn surface(&self, folder: &str, graph: &str) -> (serde_json::Value, serde_json::Value, Vec<String>) {
		use serde_json::json;
		let mut nodes = Vec::new();
		let mut surface = json!({"node": "surface", "name": "surface"});
		let mut variables = Vec::new();
		let mut images = Vec::new();
		for (slot, (role, file)) in self.selected_maps().enumerate() {
			let parameter = crate::formats::bemx::material_texture_parameter_name(slot);
			let path = format!("{folder}{file}");
			variables.push(json!({"name": parameter, "data_type": "Texture2D", "value": path}));
			images.push(path);
			let texel = format!("{role}_texel");
			nodes.push(json!({"name": texel, "node": "image", "texture": parameter, "type": "vector3"}));
			match role {
				"base_color" | "emission" => surface[role] = json!(texel),
				"normal" => {
					nodes.push(json!({"name": role, "node": "normalmap", "in": texel}));
					surface[role] = json!(role);
				}
				_ => {
					nodes.push(json!({"name": role, "node": "extract", "in": texel, "index": 0}));
					surface[role] = json!(role);
				}
			}
		}
		nodes.push(surface);
		let parent = json!({"domain": "World", "type": "Surface", "graph": graph, "variables": variables});
		(json!({"nodes": nodes}), parent, images)
	}
}
