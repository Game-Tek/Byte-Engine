//! Adding files dropped on the main window, or picked in the system's file dialog: what the palette says over dragged
//! files, the steps the palette slides through, and how what was added gets into the scene.
//!
//! The palette goes from [`Step`] to [`Step`]. It reads the files, then shows one short [overview](Step::Overview) whose
//! first row adds them as they are. Everything else, such as which image a material draws with, is a row or a page
//! further, and is listed only when there's something to choose. The copying is
//! [`DefaultInspector::import_plan_async`]'s, and [`super::preparing`] waits for it, so a drop never blocks the editor.
//!
//! A model then hangs from the pointer, ready to place, or its settings open in a window the palette grows into.
//!
//! Textures dropped on the window of a variant, or on a material's card in a mesh's, go the same way in that
//! window's palette. Instead of placing anything, it ends by offering to [update](Step::Update) the material with those
//! whose names match its parameters.

use std::path::{Path, PathBuf};

use resource_management::asset::import::{
	DropCheck, FileCheck, FileImport, Held, ImportPlan, Selection, TextureSlot, fit_textures, free_stem, is_stage, is_texture,
};
use resource_management::asset::rename::split_name;

use super::shell::Dropping;
use super::views::layers::Loading;
use super::views::palette::{Entry, GROW, Import, Kind, Scope, Step};
use super::*;
use crate::ghi::platform::window::FileEvents;

/// The `Origin` struct remembers where an asset came from and what the user chose for it, to add it the same way again.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub(super) struct Origin {
	source: PathBuf,
	/// The asset's file, which lies in `source` when that's a ZIP archive.
	primary: PathBuf,
	/// `None` in a file from before choices were kept this way; the import then takes its own.
	#[serde(default)]
	selection: Option<Selection>,
}

/// The `PreviewAsset` struct keeps one asset of a drop with the user's choices until it's copied.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct PreviewAsset {
	pub(super) plan: ImportPlan,
	check: FileCheck,
	included: bool,
}

/// The `Added` struct is one asset an import put in the project.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Added {
	id: String,
	/// The files to delete with it, to remove it again.
	created: Vec<String>,
	classes: &'static [&'static str],
}

/// The `Dragged` struct remembers the files dragged over a window until they leave it or are dropped, so what takes them
/// can follow the pointer.
pub(super) struct Dragged {
	/// The resource window, or `None` for the main one.
	window: Option<Handle>,
	/// Those the window takes.
	files: Vec<PathBuf>,
	/// Where the pointer is, once the platform said so.
	at: Option<UiPoint>,
}

/// The `Fit` struct pairs a parameter of the material that textures were dropped on with the texture its name matches,
/// which the user can leave out before the material is updated.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Fit {
	/// Where [`texture_edit`] sets it.
	path: Vec<String>,
	/// What the user knows it by.
	label: String,
	/// The texture's asset ID.
	texture: String,
	included: bool,
}

/// The `Then` enum is what happens with what was added.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum Then {
	/// What can be placed follows the pointer, for a click in the scene to place it.
	#[default]
	Place,
	/// Its window opens, which shows its settings.
	Open,
}

/// The `Answer` enum is what picking a row of an [`Import`] does. Indices are into the import's own lists.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Answer {
	/// Takes this one of [`Import::related`].
	Related(usize),
	/// Adds the files.
	Start(Then),
	/// Asks for the images that only the user can tell.
	Ask,
	/// Lists the folders to add to.
	Folder,
	/// Asks for another name for an asset.
	Name(usize),
	/// Gives it the name the row says.
	Named,
	/// Shows what an asset is made of.
	Asset(usize),
	/// Adds the shown asset, or leaves it out.
	Include,
	/// Lists the images for one of the shown asset's textures.
	Slot(usize),
	/// Draws with this one of the listed [`images`], or with none.
	Use(Option<usize>),
	/// Lists the shown asset's detail levels.
	Levels,
	/// Adds a detail level, or leaves it out.
	Level(usize),
	/// Lists the files no asset uses.
	Unused,
	/// Lists what can't be added.
	Failures,
	/// Says why one of them can't.
	Failed(usize),
	/// Goes back to the page before.
	Back,
	/// Adds what's taken into a folder of its own.
	KeepBoth,
	/// Replaces what's taken.
	Replace,
	/// Leaves out what's taken, or the variant as it is.
	Skip,
	/// Gives the included textures to the variant.
	Update,
	/// Gives the variant this one of the textures, or leaves it out.
	Fit(usize),
}

impl Answer {
	/// The purpose its row's icon is drawn for; see [`crate::editor::views::icons`].
	pub(super) fn icon(self) -> &'static str {
		use super::views::icons::*;
		match self {
			Self::Related(_) => IMPORT_ASSET,
			Self::Start(Then::Place) => PLACE_MESH,
			Self::Start(Then::Open) | Self::Include | Self::Unused | Self::KeepBoth | Self::Update => IMPORT_ASSET,
			Self::Ask | Self::Slot(_) | Self::Use(Some(_)) | Self::Fit(_) => PREVIEW_TEXTURE,
			Self::Folder => PICK_FOLDER,
			Self::Name(_) | Self::Named => RENAME_ASSET,
			Self::Asset(_) | Self::Levels | Self::Level(_) => PREVIEW_MESH,
			Self::Failures | Self::Failed(_) => TOAST_WARNING,
			Self::Back => PAGE_BACK,
			Self::Replace => REPLACE_MODEL,
			Self::Use(None) | Self::Skip => CLEAR_SEARCH,
		}
	}
}

impl PreviewAsset {
	fn new((check, plan): (FileCheck, ImportPlan)) -> Self {
		Self {
			plan,
			check,
			included: true,
		}
	}

	fn is_model(&self) -> bool {
		self.check.holds.iter().any(|held| held.one == "mesh")
	}

	/// Whether the scene can hold it: a model, or a stage, which is a level.
	fn places(&self) -> bool {
		self.is_model() || is_stage(self.plan.file())
	}

	/// Whether more than one of its materials can take images, so a slot has to say whose it is.
	fn several_materials(&self) -> bool {
		self.plan
			.slots()
			.iter()
			.any(|slot| slot.material() != self.plan.slots()[0].material())
	}

	/// How many of its textures only the user can tell.
	fn questions(&self) -> usize {
		if self.included {
			self.plan.slots().iter().filter(|slot| slot.asks()).count()
		} else {
			0
		}
	}

	/// Whether its page has something to choose.
	fn has_choices(&self, files: &[PathBuf]) -> bool {
		!self.plan.levels().is_empty() || (!self.plan.slots().is_empty() && !images(self, 0, files).is_empty())
	}

	/// How many detail levels and textures come with the `dropped` model, such as `5 detail levels, 2 textures`.
	fn related(&self, dropped: &Path) -> String {
		// The finest level takes the place of a coarser one that was dropped.
		let levels = self.plan.levels().len();
		let mut images: Vec<&Path> = (self.plan.slots().iter())
			.filter_map(|slot| slot.chosen().or(slot.matches().first().map(PathBuf::as_path)))
			.filter(|image| *image != dropped)
			.collect();
		images.sort_unstable();
		images.dedup();
		let count = |count: usize, one: &str| match count {
			0 => None,
			1 => Some(format!("1 {one}")),
			_ => Some(format!("{count} {one}s")),
		};
		let parts = [count(levels, "detail level"), count(images.len(), "texture")];
		parts.into_iter().flatten().collect::<Vec<_>>().join(", ")
	}

	/// What it adds, in a few words, such as `3 authored levels · Color · No normal map`.
	fn summary(&self) -> String {
		if !self.included {
			return "Skipped".to_owned();
		}
		match self.questions() {
			0 => {}
			1 => return "1 map to choose".to_owned(),
			count => return format!("{count} maps to choose"),
		}
		let levels = self.plan.levels().iter().filter(|(_, included)| *included).count() + 1;
		let mut roles: Vec<_> = self
			.plan
			.slots()
			.iter()
			.filter(|slot| slot.chosen().is_some())
			.map(role)
			.collect();
		roles.sort_unstable();
		roles.dedup();
		let mut parts = Vec::new();
		if levels > 1 {
			parts.push(format!("{levels} authored levels"));
		}
		if !roles.is_empty() {
			parts.push(roles.join(", "));
		}
		// Each detail level has its own map, and a material draws all of them with one, so the user has to pick it.
		let mut missing: Vec<_> = (self.plan.level_maps().into_iter()).map(|(_, role, _)| role_name(role)).collect();
		missing.sort_unstable();
		missing.dedup();
		if !missing.is_empty() {
			parts.push(format!("No {} map", missing.join(" or ").to_lowercase()));
		}
		if parts.is_empty() {
			return holds(&self.check.holds, self.check.bytes);
		}
		parts.join(" · ")
	}

	/// Whether it takes `file`, or offers it for one of its textures.
	fn knows(&self, file: &Path) -> bool {
		let main = self.plan.file();
		main == file
			|| (self.check.files.iter()).any(|path| main.with_file_name(path) == file)
			|| (self.plan.levels().iter()).any(|(level, _)| main.with_file_name(level) == file)
			|| (self.plan.slots().iter())
				.any(|slot| slot.chosen() == Some(file) || slot.matches().iter().any(|path| path == file))
	}
}

/// Names what `slot` is for, as the user sees it in the picture.
fn role(slot: &TextureSlot) -> &'static str {
	role_name(slot.role())
}

fn role_name(role: &'static str) -> &'static str {
	match role {
		"base_color" => "Color",
		"normal" => "Normal",
		"metalness" => "Metalness",
		"roughness" => "Roughness",
		"occlusion" => "Occlusion",
		"emission" => "Emission",
		"packed" => "Roughness + metalness",
		"opacity" => "Opacity",
		other => other,
	}
}

/// The images the texture `slot` of `asset` can draw with: those whose names fit first, then the others beside it, then
/// those among the dropped `files`.
fn images<'a>(asset: &'a PreviewAsset, slot: usize, files: &'a [PathBuf]) -> Vec<&'a PathBuf> {
	let matches = asset.plan.slots().get(slot).map_or(&[][..], |slot| slot.matches());
	let mut images: Vec<&PathBuf> = Vec::new();
	let dropped = files.iter().filter(|file| is_texture(file));
	for image in matches.iter().chain(asset.plan.images()).chain(dropped) {
		if !images.contains(&image) {
			images.push(image);
		}
	}
	images
}

impl Import {
	/// An import of the files `dropped` on `window`, which are read first.
	pub(super) fn new(window: Option<Handle>, dropped: Vec<PathBuf>) -> Self {
		Self {
			window,
			material: None,
			dropped,
			files: Vec::new(),
			assets: Vec::new(),
			related: None,
			failed: Vec::new(),
			folders: Vec::new(),
			folder: "/".to_owned(),
			then: Then::default(),
			reimport: None,
			added: Vec::new(),
			step: Step::Reading,
		}
	}

	/// The files no asset uses, which aren't added.
	fn unused(&self) -> Vec<&PathBuf> {
		let used = |file: &PathBuf| {
			self.failed.iter().any(|(failed, _)| failed == file) || self.assets.iter().any(|asset| asset.knows(file))
		};
		self.files.iter().filter(|file| !used(file)).collect()
	}

	/// The first texture only the user can tell, as its asset and slot.
	fn question(&self) -> Option<(usize, usize)> {
		let of = |(index, asset): (usize, &PreviewAsset)| {
			let slot = asset.plan.slots().iter().position(|slot| slot.asks())?;
			asset.included.then_some((index, slot))
		};
		self.assets.iter().enumerate().find_map(of)
	}

	/// The step that Escape goes back to, and the row it stands at there.
	fn before(&self) -> Option<(Step, Answer)> {
		Some(match &self.step {
			Step::Overview if self.related.is_some() => (Step::Related, Answer::Related(0)),
			Step::Asset(index) => (Step::Overview, Answer::Asset(*index)),
			Step::Slot { asked: true, .. } => (Step::Overview, Answer::Ask),
			Step::Slot { asset, slot, .. } => (Step::Asset(*asset), Answer::Slot(*slot)),
			Step::Levels(asset) => (Step::Asset(*asset), Answer::Levels),
			Step::Unused => (Step::Overview, Answer::Unused),
			Step::Failed => (Step::Overview, Answer::Failures),
			Step::Folder => (Step::Overview, Answer::Folder),
			Step::Name(index) if self.assets.len() == 1 => (Step::Overview, Answer::Name(*index)),
			Step::Name(index) => (Step::Asset(*index), Answer::Name(*index)),
			_ => return None,
		})
	}

	/// Whether Escape goes back a page rather than closing the palette.
	pub(super) fn goes_back(&self) -> bool {
		self.asks_about_taken() || self.before().is_some()
	}

	/// Whether it waits for the user to say what to do about files that are there already.
	pub(super) fn asks_about_taken(&self) -> bool {
		matches!(self.step, Step::Taken { .. })
	}

	/// `count` of what's being added, as textures when it's nothing else.
	fn counted(&self, count: usize) -> String {
		let textures = self.assets.iter().all(|asset| is_texture(asset.plan.file()));
		let what = if textures { "texture" } else { "asset" };
		format!("{count} {what}{}", if count == 1 { "" } else { "s" })
	}

	/// Names what's being added: the one asset, or how many they are.
	fn what(&self) -> String {
		let mut included = self.assets.iter().filter(|asset| asset.included);
		match (included.next(), included.count()) {
			(Some(asset), 0) => asset.plan.name(),
			(_, more) => self.counted(more + 1),
		}
	}

	/// What the palette's field says before anything is typed.
	pub(super) fn prompt(&self) -> String {
		match &self.step {
			Step::Related => format!("Import the files that belong to {} too?", what(&self.dropped)),
			Step::Overview => match &self.assets[..] {
				[asset] => format!("{} · {}", self.what(), holds(&asset.check.holds, asset.check.bytes)),
				assets => format!("Found {}", self.counted(assets.len())),
			},
			Step::Asset(index) => self.assets[*index].plan.name(),
			Step::Name(index) => format!("Type a name for {}", file_name(self.assets[*index].plan.file())),
			Step::Levels(_) => "Choose which detail levels to import".to_owned(),
			Step::Slot { asset, slot, .. } => {
				let asset = &self.assets[*asset];
				let slot = &asset.plan.slots()[*slot];
				let file = asset.plan.name();
				let name = split_name(&file).1;
				let of = if asset.several_materials() {
					format!("{} in {name}", slot.material())
				} else {
					name.to_owned()
				};
				format!("Which {} map should {of} use?", role(slot).to_lowercase())
			}
			Step::Unused => "No asset uses these files, so they're left out".to_owned(),
			Step::Failed => "Pick a file to see why it can't be imported".to_owned(),
			Step::Taken { taken, .. } => match &taken[..] {
				[id] => format!("{id} already exists"),
				_ => format!("{} files already exist in {}", taken.len(), place(&self.folder)),
			},
			Step::Place(_) => "Choose what to place in the scene".to_owned(),
			Step::Update(_) => "Use the new textures on this material?".to_owned(),
			_ => format!("Choose a folder for {}, or type a new one", self.what()),
		}
	}

	/// What the palette's field holds as a page opens: the name an asset has, where it asks for another.
	pub(super) fn typed(&self) -> String {
		match self.step {
			Step::Name(index) => split_name(&self.assets[index].plan.name()).1.to_owned(),
			_ => String::new(),
		}
	}

	/// The row that gives the asset the typed `name`, while that's asked for. Its label is the file's new name.
	pub(super) fn named(&self, name: &str) -> Option<Entry> {
		let Step::Name(index) = self.step else { return None };
		let plan = &self.assets[index].plan;
		let (old, mut renamed) = (plan.name(), plan.clone());
		renamed.rename(name);
		let new = renamed.name();
		let detail = super::create::name_change(&old, &new).unwrap_or_default();
		Some(row(new, detail, Answer::Named))
	}

	/// What the palette says while it has nothing to ask, or `None` while it asks.
	pub(super) fn loading(&self) -> Option<Loading> {
		match &self.step {
			Step::Reading => Some(Loading {
				title: format!("Reading {}", what(&self.dropped)),
				detail: String::new(),
				busy: true,
			}),
			Step::Adding => Some(Loading {
				title: format!("Adding {}", self.what()),
				detail: format!("Copying to {}", place(&self.folder)),
				busy: true,
			}),
			Step::Baking(ids) => Some(match &ids[..] {
				[id] => Loading::baking(id),
				_ => Loading::baking(&format!("{} files", ids.len())),
			}),
			Step::Opening { id, .. } => Some(Loading::baking(id)),
			_ => None,
		}
	}
}

/// A row that gives `answer` when it's picked, with a `detail` in grey.
fn row(label: impl Into<String>, detail: impl Into<String>, answer: Answer) -> Entry {
	Entry {
		detail: detail.into(),
		..Entry::new(label, Kind::Import(answer))
	}
}

/// The row that asks for another name for `asset`, the one at `index`.
fn name_row(asset: &PreviewAsset, index: usize) -> Entry {
	row(
		"Change name",
		format!("Imports as {}", asset.plan.name()),
		Answer::Name(index),
	)
}

/// The rows of the page `import` is at.
pub(super) fn choices(import: &Import) -> Vec<Entry> {
	let back = || row("Back", "", Answer::Back);
	match &import.step {
		Step::Related => {
			let Some([with, _]) = &import.related else { return Vec::new() };
			vec![
				row("Import with related files", with.related(&import.dropped[0]), Answer::Related(0)),
				row("Import only this file", "", Answer::Related(1)),
			]
		}
		Step::Overview => overview(import),
		Step::Asset(index) => {
			let asset = &import.assets[*index];
			let mut rows = vec![back()];
			if import.assets.len() > 1 {
				let label = if asset.included {
					"Skip this asset"
				} else {
					"Include this asset"
				};
				rows.push(row(label, "", Answer::Include));
				rows.push(name_row(asset, *index));
			}
			for (index, slot) in asset.plan.slots().iter().enumerate() {
				if images(asset, index, &import.files).is_empty() {
					continue;
				}
				let label = if asset.several_materials() {
					format!("{} · {}", slot.material(), role(slot))
				} else {
					role(slot).to_owned()
				};
				let detail = match slot.chosen() {
					Some(image) => file_name(image),
					None if slot.asks() => "Choose one".into(),
					None => "None".into(),
				};
				rows.push(row(label, detail, Answer::Slot(index)));
			}
			let levels = asset.plan.levels();
			if !levels.is_empty() {
				let included = levels.iter().filter(|(_, included)| *included).count();
				let detail = format!("{} of {}", included + 1, levels.len() + 1);
				rows.push(row("Detail levels", detail, Answer::Levels));
			}
			rows
		}
		Step::Slot { asset, slot, asked } => {
			let asset = &import.assets[*asset];
			let of = &asset.plan.slots()[*slot];
			let image = |(index, image): (usize, &PathBuf)| {
				let detail = if of.chosen() == Some(image) {
					"In use"
				} else {
					of.packing(image).unwrap_or_default()
				};
				row(file_name(image), detail, Answer::Use(Some(index)))
			};
			let mut rows: Vec<_> = images(asset, *slot, &import.files)
				.into_iter()
				.enumerate()
				.map(image)
				.collect();
			// Only what fits answers a question. The images that don't can be many, so they come last otherwise.
			if *asked {
				rows.truncate(of.matches().len());
			}
			let none = format!("Import without a {} map", role(of).to_lowercase());
			rows.insert(of.matches().len(), row("None", none, Answer::Use(None)));
			rows
		}
		Step::Levels(asset) => {
			let level = |(index, (name, included)): (usize, &(String, bool))| {
				row(name, if *included { "On" } else { "Off" }, Answer::Level(index))
			};
			let levels = import.assets[*asset].plan.levels().iter().enumerate().map(level);
			[back()].into_iter().chain(levels).collect()
		}
		Step::Unused => {
			let file = |file: &PathBuf| {
				let detail = if is_texture(file) {
					"No material matches its name"
				} else {
					"Not used by any asset"
				};
				row(file_name(file), detail, Answer::Back)
			};
			[back()].into_iter().chain(import.unused().into_iter().map(file)).collect()
		}
		Step::Failed => {
			let file = |(index, (file, _)): (usize, &(PathBuf, String))| row(file_name(file), "", Answer::Failed(index));
			[back()]
				.into_iter()
				.chain(import.failed.iter().enumerate().map(file))
				.collect()
		}
		Step::Folder => (import.folders.iter())
			.map(|folder| Entry::new(folder.clone(), Kind::Folder))
			.collect(),
		// The answers that lose nothing come first, so Enter alone replaces no file.
		Step::Taken { .. } => {
			if import.reimport.is_some() {
				return vec![
					row("Keep the current version", "", Answer::Skip),
					row("Replace with the new version", "Can't be undone", Answer::Replace),
				];
			}
			vec![
				row("Keep both", "Import into a new folder", Answer::KeepBoth),
				row("Skip", "Keep the existing files", Answer::Skip),
				row("Replace", "Overwrite the existing files. Can't be undone", Answer::Replace),
			]
		}
		Step::Place(entries) => entries.clone(),
		Step::Update(fits) => {
			let fit = |(index, fit): (usize, &Fit)| {
				let detail = if fit.included {
					file_name(Path::new(&fit.texture))
				} else {
					"Keep current".into()
				};
				row(&fit.label, detail, Answer::Fit(index))
			};
			let mut rows = vec![row("Keep the current textures", "", Answer::Skip)];
			rows.extend(fits.iter().enumerate().map(fit));
			// First, so Enter alone updates it, while there's something to update.
			match fits.iter().filter(|fit| fit.included).count() {
				0 => {}
				1 => rows.insert(0, row("Use 1 texture", "", Answer::Update)),
				count => rows.insert(0, row(format!("Use {count} textures"), "", Answer::Update)),
			}
			rows
		}
		// What's typed makes its one row; see `Import::named`.
		Step::Name(_) | Step::Reading | Step::Adding | Step::Baking(_) | Step::Opening { .. } => Vec::new(),
	}
}

/// The rows of the first page: what adds the files as they are, where to, and the rest only where there's something to see.
fn overview(import: &Import) -> Vec<Entry> {
	let included: Vec<_> = import.assets.iter().filter(|asset| asset.included).collect();
	let unused = import.unused().len();
	let plural = |count| if count == 1 { "" } else { "s" };
	let mut rows = Vec::new();
	match included.iter().map(|asset| asset.questions()).sum::<usize>() {
		0 => match &included[..] {
			[] => {}
			[asset] if import.assets.len() == 1 && asset.places() => {
				rows.push(row("Import and place in the scene", "", Answer::Start(Then::Place)));
				if asset.is_model() {
					rows.push(row("Import and open settings", "", Answer::Start(Then::Open)));
				}
			}
			[_] if import.assets.len() == 1 => rows.push(row("Import", "", Answer::Start(Then::Open))),
			_ => {
				let label = format!("Import {}", import.counted(included.len()));
				rows.push(row(label, "", Answer::Start(Then::Place)));
			}
		},
		1 => {
			let (asset, slot) = import.question().expect("one texture is asked for");
			let slot = &import.assets[asset].plan.slots()[slot];
			rows.push(row(
				format!("Choose the {} map", role(slot).to_lowercase()),
				format!("{} images match", slot.matches().len()),
				Answer::Ask,
			));
		}
		count => rows.push(row(format!("Choose {count} maps"), "Several images match", Answer::Ask)),
	}
	if !included.is_empty() {
		let to = format!("Imports to {}", place(&import.folder));
		rows.push(row("Change folder", to, Answer::Folder));
	}
	if let [asset] = &import.assets[..] {
		rows.push(name_row(asset, 0));
		if asset.has_choices(&import.files) {
			rows.push(row("See details", asset.summary(), Answer::Asset(0)));
		}
	} else {
		for (index, asset) in import.assets.iter().enumerate() {
			rows.push(row(asset.plan.name(), asset.summary(), Answer::Asset(index)));
		}
	}
	let failed = import.failed.len();
	if failed > 0 {
		let label = format!("See {failed} file{} that can't be imported", plural(failed));
		rows.push(row(label, "", Answer::Failures));
	}
	if unused > 0 {
		rows.push(row(
			format!("See {unused} file{} left out", plural(unused)),
			"Not used by any asset",
			Answer::Unused,
		));
	}
	rows
}

impl EditorState {
	/// Reads the file `id` came from again, to replace the asset with it.
	pub(super) fn reimport(&mut self, engine: &mut Engine<Shell>, id: &str) {
		let Some(origin) = self.persistent.imports.get(id) else { return };
		let dropped = vec![origin.source.clone()];
		self.preparing.check(&self.inspector, None, &dropped);
		let import = Import {
			reimport: Some(id.to_owned()),
			then: Then::Open,
			..Import::new(None, dropped)
		};
		self.ask(engine, import);
	}

	/// Follows files dragged over `window`, the main one or a resource's, which takes only textures for its materials. The
	/// palette opens where they can be dropped until they leave, and a drop starts adding those the project takes.
	///
	/// What a step needs is asked for as the palette starts to slide or resize to it, so the motion covers the wait.
	pub(super) fn follow_files(&mut self, engine: &mut Engine<Shell>, window: Option<Handle>, event: FileEvents) {
		let aimed = engine.ctx_mut().dropping.take();
		// A drop can still arrive as the editor closes.
		if !engine.ctx().layers.open() {
			self.dragged = None;
			return;
		}
		if let FileEvents::Moved { x, y } = event {
			if let Some(dragged) = &mut self.dragged {
				dragged.at = Some(UiPoint::new(x, y));
				engine.ctx_mut().dropping = aimed;
				self.aim_drop(engine);
			}
			return;
		}
		self.dragged = None;
		let entered = matches!(event, FileEvents::Entered(_));
		let mut files = match event {
			FileEvents::Left | FileEvents::Moved { .. } => return,
			FileEvents::Entered(files) | FileEvents::Dropped(files) => files,
		};
		// The drop area shares the palette with the current import. Keep its choices visible during a drag.
		if engine.ctx().layers.import().is_some() || self.preparing.importing(window) {
			if !entered {
				toast_failure(
					engine,
					"Can't add more files. This window has an import in progress. Try again when it finishes.",
				);
			}
			return;
		}

		files.retain(|file| (window.is_none() || can_hold_textures(file)) && self.importable(file));
		if entered {
			self.preparing.list_folders(&self.inspector);
			self.dragged = Some(Dragged { window, files, at: None });
			self.aim_drop(engine);
			return;
		}
		// Only a card that was seen to take the files does.
		let material = aimed.and_then(|aimed| Some(aimed.card?.0));
		let model = engine.ctx().layers.mesh().and_then(|mesh| mesh.model.as_ref());
		let row = material
			.as_deref()
			.zip(model)
			.and_then(|(material, model)| Some((model, model.material_row(material)?)));
		// Other meshes may draw with a variant asset too, so a drop on this one leaves it.
		if let Some((model, row)) = row
			&& let Some(variant) = model.resource(row)
		{
			let name = views::palette::resource_name(variant).into_owned();
			toast_failure(
				engine,
				&format!(
					"Nothing was added. {name} may be in use on other meshes too. Drop the textures on its own window, or pick Embedded variant for this material first."
				),
			);
			return;
		}
		if window.is_some() && material.is_none() && texture_parameters(engine.ctx()).is_empty() {
			toast_failure(
				engine,
				"Nothing was added. The most likely cause is a drop beside the mesh's materials. Drop the textures on a material's card.",
			);
		} else if files.is_empty() && window.is_some() {
			toast_failure(engine, NO_TEXTURES);
		} else if files.is_empty() {
			toast_failure(
				engine,
				"Nothing was added. The most likely cause is a type of file the project doesn't bake. Add a model, image, video, sound, or font.",
			);
		} else {
			// The textures go to parameters, so a material drawn as its original gets its own now. They're read from its parent
			// while the user looks the import over.
			if let Some(edit) = row.and_then(|(model, row)| model.embedding(row)) {
				engine.ctx_mut().queue(shell::ShellAction::EditSetting(edit));
			}
			self.preparing.check(&self.inspector, window, &files);
			let import = Import {
				material,
				..Import::new(window, files)
			};
			self.ask(engine, import);
		}
	}

	/// Whether files are dragged over the resource window `window`.
	pub(super) fn drags_over(&self, window: Handle) -> bool {
		self.dragged.as_ref().is_some_and(|dragged| dragged.window == Some(window))
	}

	/// Shows in the window of `engine`, which the dragged files are over, what a drop does where they are now: over a mesh,
	/// the card of the nearest material takes them.
	pub(super) fn aim_drop(&self, engine: &mut Engine<Shell>) {
		let Some(Dragged { window, files, at }) = &self.dragged else {
			return;
		};
		let refused = |title: &str, detail: String| Dropping {
			title: title.to_owned(),
			detail,
			taken: false,
			card: None,
		};
		let shell = engine.ctx();
		let model = shell.layers.mesh().and_then(|mesh| mesh.model.as_ref());
		let rows = || {
			shell
				.cards
				.iter()
				.filter_map(|(name, id)| Some((model?.material_row(name)?, *id)))
		};
		let now = if self.imports.as_ref().is_some_and(Vec::is_empty) {
			refused("Can't add files here", "This build has no asset folder".to_owned())
		} else if let Some(first) = rows().next().map(|(_, id)| id) {
			let seen = rows().filter_map(|(row, id)| Some((row, engine.geometry(id)?.display, engine.visible_center(id)?)));
			// The pointer is told apart from a card by how far it is from its box, not its middle, as cards differ in height.
			let pointer = at.map(|at| pointer_layout_position(shell, at));
			let nearest = seen.min_by(|(_, a, _), (_, b, _)| distance(*a, pointer).total_cmp(&distance(*b, pointer)));
			let Some((row, card, _)) = nearest else {
				// It's scrolled out of its list, or its drawer is still on its way.
				engine.play(InteractionStep::Reveal(first));
				return;
			};
			let model = model.expect("A material's row is a model's.");
			let mut dropping = match model.resource(row) {
				_ if files.is_empty() => dropping(files, true),
				Some(variant) => refused(
					"Can't drop here",
					format!("Open {} to change its textures", views::palette::resource_name(variant)),
				),
				None => Dropping {
					title: format!("Drop {}", textures(files)),
					detail: format!("Use them on {}", row.label),
					taken: true,
					card: None,
				},
			};
			dropping.card = Some((row.path.last().cloned().unwrap_or_default(), card));
			dropping
		} else if window.is_some() && texture_parameters(shell).is_empty() {
			refused("Can't add files here", "Drop them on the main window".to_owned())
		} else {
			dropping(files, window.is_some())
		};
		if engine.ctx().dropping.as_ref() != Some(&now) {
			engine.ctx_mut().dropping = Some(now);
		}
	}

	/// Asks for files the project takes in the system's file dialog. The answer arrives as a drop on the window in use when
	/// it has a material to give them to, which offers only textures, and on the main one otherwise; see [`Self::follow_files`].
	pub(super) fn pick_files(&mut self, engine: &mut Engine<Shell>) {
		if self.imports.as_ref().is_some_and(Vec::is_empty) {
			toast_failure(
				engine,
				"Nothing can be added. The most likely cause is a build without an asset folder. Run a development build to add files.",
			);
			return;
		}
		// Until the types are known it offers every file, as reading the picked one tells whether it can be added.
		let mut extensions = self.imports.clone().unwrap_or_default();
		let window = self.active_window.filter(|_| !texture_parameters(engine.ctx()).is_empty());
		if window.is_some() {
			extensions.retain(|extension| can_hold_textures(&Path::new("file").with_extension(extension)));
		}
		self.host.send(OverlayCommand::PickFiles { window, extensions });
	}

	/// Until the project reports its file types, let the import check decide what it can read.
	fn importable(&self, file: &Path) -> bool {
		self.imports.as_ref().is_none_or(|imports| {
			let extension = file.extension().and_then(|extension| extension.to_str());
			extension.is_some_and(|extension| imports.iter().any(|known| known.eq_ignore_ascii_case(extension)))
				|| (!imports.is_empty() && file.is_dir())
		})
	}

	/// Shows what the read files hold, or starts adding what's imported again. Does nothing once the user left the palette
	/// that waited for them.
	pub(super) fn finish_check(
		&mut self,
		engine: &mut Engine<Shell>,
		drops: Vec<(PathBuf, Result<DropCheck, String>)>,
		folders: Vec<String>,
	) {
		let Some(import) = engine.ctx().layers.import() else { return };
		if import.step != Step::Reading || !import.dropped.iter().eq(drops.iter().map(|(file, _)| file)) {
			return;
		}
		let mut import = import.clone();
		import.folders = folders;
		if let Some(id) = import.reimport.clone() {
			return match self.restored(&id, drops) {
				Ok(asset) => {
					import.folder = folder(&id).to_owned();
					import.assets = vec![asset];
					self.add(engine, import, vec![0], false);
				}
				Err(error) => {
					self.pop(engine);
					toast_failure(engine, &error);
				}
			};
		}
		// Who drops several files says which ones they want. A single model may have others the user doesn't expect.
		let single = drops.len() == 1;
		for (path, drop) in drops {
			match drop {
				Ok(drop) => {
					if let (true, Some(alone), [(_, Ok(with))]) = (single, drop.alone, &drop.assets[..]) {
						import.related = Some([with.clone(), alone].map(PreviewAsset::new));
					}
					// Several dropped levels, or a folder and a file in it, can hold the same asset.
					for (file, check) in drop.assets {
						let known = import.assets.iter().any(|asset| asset.plan.file() == file)
							|| import.failed.iter().any(|(failed, _)| *failed == file);
						match check {
							_ if known => {}
							Ok(asset) => import.assets.push(PreviewAsset::new(asset)),
							Err(error) => import.failed.push((file, error)),
						}
					}
					import.files.extend(drop.files);
				}
				Err(error) => import.failed.push((path, error)),
			}
		}
		import.files.sort_unstable();
		import.files.dedup();
		// A file that comes with another, such as a model's texture, isn't added on its own too.
		for index in (0..import.assets.len()).rev() {
			let file = import.assets[index].plan.file();
			let brought = (import.assets.iter().enumerate()).any(|(of, asset)| of != index && asset.knows(file));
			if brought {
				import.assets.remove(index);
			}
		}
		// A variant draws with textures only. The rest of what was dropped counts as left out.
		if import.window.is_some() {
			import.assets.retain(|asset| is_texture(asset.plan.file()));
			if import.assets.is_empty() && import.failed.is_empty() {
				self.pop(engine);
				toast_failure(engine, NO_TEXTURES);
				return;
			}
		}
		if import.assets.is_empty() {
			self.pop(engine);
			for (_, error) in &import.failed {
				toast_failure(engine, error);
			}
			return;
		}
		if let Some(id) = edited(engine.ctx()).filter(|_| import.window.is_some()) {
			// Beside what draws with them.
			import.folder = folder(id).to_owned();
		} else if !self.persistent.import_folder.is_empty() {
			import.folder = self.persistent.import_folder.clone();
		}
		import.step = if import.related.is_some() {
			Step::Related
		} else {
			Step::Overview
		};
		self.ask(engine, import);
	}

	/// The asset `id` as its source now holds it, with what the user chose for it before.
	fn restored(&self, id: &str, drops: Vec<(PathBuf, Result<DropCheck, String>)>) -> Result<PreviewAsset, String> {
		let missing = || "Reimport failed. The original file is missing. Import its new location from disk.".to_owned();
		let origin = self.persistent.imports.get(id).ok_or_else(missing)?;
		let (_, drop) = drops.into_iter().next().ok_or_else(missing)?;
		let drop = drop?;
		let asset = match drop.assets.into_iter().find(|(file, _)| *file == origin.primary) {
			Some((_, asset)) => asset?,
			// A coarse detail level that was added on its own.
			None => drop.alone.filter(|(_, plan)| plan.file() == origin.primary).ok_or_else(missing)?,
		};
		let mut asset = PreviewAsset::new(asset);
		if let Some(selection) = &origin.selection
			&& !asset.plan.restore(selection)
		{
			return Err(
				"Reimport failed. A selected level or texture is missing. Restore it or import the source again.".to_owned(),
			);
		}
		// It goes where it is, whatever folder it came in and name its file has.
		asset.plan.flatten();
		asset.plan.rename(split_name(id).1);
		Ok(asset)
	}

	/// Goes on with `import` as the user's answer, the palette's `entry`, says.
	pub(super) fn answer_import(&mut self, engine: &mut Engine<Shell>, mut import: Import, entry: &Entry) {
		let answer = match entry.kind {
			Kind::Import(answer) => answer,
			Kind::Folder => {
				self.persistent.import_folder = entry.label.clone();
				self.save_persistent();
				import.folder = entry.label.clone();
				import.step = Step::Overview;
				return self.ask(engine, import);
			}
			// One of the assets to place.
			_ => return self.choose(engine, entry, false),
		};
		// The row the page opens at, where it isn't the first.
		let mut at = None;
		match (answer, &import.step) {
			(Answer::Related(index), _) => {
				if let Some(related) = &import.related {
					import.assets = vec![related[index].clone()];
				}
				import.step = Step::Overview;
			}
			(Answer::Start(then), _) => {
				import.then = then;
				let included = (0..import.assets.len())
					.filter(|index| import.assets[*index].included)
					.collect();
				return self.add(engine, import, included, false);
			}
			(Answer::Ask, _) => {
				if let Some((asset, slot)) = import.question() {
					import.step = Step::Slot {
						asset,
						slot,
						asked: true,
					};
				}
			}
			(Answer::Folder, _) => import.step = Step::Folder,
			(Answer::Name(index), _) => import.step = Step::Name(index),
			(Answer::Asset(index), _) => import.step = Step::Asset(index),
			(Answer::Unused, _) => import.step = Step::Unused,
			(Answer::Failures, _) => import.step = Step::Failed,
			(Answer::Failed(index), _) => {
				toast_failure(engine, &import.failed[index].1);
				at = Some(answer);
			}
			(Answer::Include, Step::Asset(index)) => {
				let asset = &mut import.assets[*index];
				asset.included = !asset.included;
				at = Some(answer);
			}
			(Answer::Slot(slot), Step::Asset(asset)) => {
				let asset = *asset;
				import.step = Step::Slot {
					asset,
					slot,
					asked: false,
				};
				let chosen = import.assets[asset].plan.slots()[slot].chosen();
				let images = images(&import.assets[asset], slot, &import.files);
				at = chosen.map(|chosen| Answer::Use(images.iter().position(|image| *image == chosen)));
			}
			(Answer::Use(image), Step::Slot { asset, slot, asked }) => {
				let (asset, slot, asked) = (*asset, *slot, *asked);
				let image = image.map(|index| images(&import.assets[asset], slot, &import.files)[index].clone());
				import.assets[asset].plan.choose(slot, image);
				// The next question follows, until none is left.
				(import.step, at) = match import.question() {
					Some((asset, slot)) if asked => (Step::Slot { asset, slot, asked }, None),
					_ if asked => (Step::Overview, None),
					_ => (Step::Asset(asset), Some(Answer::Slot(slot))),
				};
			}
			(Answer::Levels, Step::Asset(index)) => import.step = Step::Levels(*index),
			(Answer::Level(level), Step::Levels(index)) => {
				import.assets[*index].plan.toggle_level(level);
				at = Some(answer);
			}
			(Answer::Named | Answer::Back, _) => {
				if let (Answer::Named, Step::Name(index)) = (answer, &import.step) {
					import.assets[*index].plan.rename(split_name(&entry.label).1);
				}
				if let Some((step, row)) = import.before() {
					(import.step, at) = (step, Some(row));
				}
			}
			(Answer::KeepBoth | Answer::Replace, Step::Taken { waiting, .. }) => {
				let waiting = waiting.clone();
				return self.add(engine, import, waiting, answer == Answer::Replace);
			}
			(Answer::Update, Step::Update(fits)) => return self.update_material(engine, import.window, fits),
			(Answer::Fit(index), _) => {
				if let Step::Update(fits) = &mut import.step {
					fits[index].included = !fits[index].included;
				}
				at = Some(answer);
			}
			// The palette closed as the row was picked.
			(Answer::Skip, Step::Update(_)) => return,
			(Answer::Skip, _) => return self.finish_adding(engine, import),
			_ => {}
		}
		self.ask(engine, import);
		if let Some(at) = at
			&& let Some(palette) = engine.ctx_mut().layers.palette_mut()
		{
			palette.point_at(Kind::Import(at));
		}
	}

	/// Goes back from the page an import is at, as its Back row does, or closes the palette when there's none to go to.
	/// What's been added already is still finished when the user leaves what's taken.
	pub(super) fn back(&mut self, engine: &mut Engine<Shell>) {
		let Some(import) = engine.ctx().layers.import().filter(|import| import.goes_back()).cloned() else {
			return self.pop(engine);
		};
		let answer = if import.asks_about_taken() {
			Answer::Skip
		} else {
			Answer::Back
		};
		self.answer_import(engine, import, &Entry::new("", Kind::Import(answer)));
	}

	/// Starts copying the `assets` of `import`, by their indices. Those that were taken go into folders of their own unless
	/// they `replace` what's there. [`Self::finish_import`] ends the copying.
	fn add(&mut self, engine: &mut Engine<Shell>, mut import: Import, assets: Vec<usize>, replace: bool) {
		let taken = matches!(import.step, Step::Taken { .. }) && !replace;
		let to = |index: usize| {
			let plan = &import.assets[index].plan;
			let folder = if taken {
				let exists = |stem: &str| import.folders.iter().any(|folder| folder.strip_suffix('/') == Some(stem));
				free_stem(&import.folder, split_name(&plan.name()).1, exists) + "/"
			} else {
				import.folder.clone()
			};
			(index, plan.clone(), folder)
		};
		let plans: Vec<_> = assets.into_iter().map(to).collect();
		// The folders this makes are taken the next time.
		import
			.folders
			.extend(plans.iter().map(|(.., folder)| folder.clone()).filter(|_| taken));
		import.step = Step::Adding;
		self.preparing.import(&self.inspector, &import, plans, replace);
		self.ask(engine, import);
	}

	/// Keeps what was added, asks about what's taken, and reports the rest.
	pub(super) fn finish_import(
		&mut self,
		engine: &mut Engine<Shell>,
		mut import: Import,
		replaced: bool,
		results: Vec<(usize, Result<FileImport, String>)>,
	) {
		let (mut waiting, mut taken) = (Vec::new(), Vec::new());
		for (index, result) in results {
			match result {
				Ok(FileImport::Added { id, created, classes }) => {
					let plan = &import.assets[index].plan;
					// The file the state is kept in holds only paths that are text.
					if plan.file().to_str().is_some() {
						let origin = Origin {
							source: plan.source().to_owned(),
							primary: plan.file().to_owned(),
							selection: Some(plan.selection()),
						};
						self.persistent.imports.insert(id.clone(), origin);
					}
					// Deleting a replaced asset's files wouldn't bring the old ones back, so none of them count as created.
					let created = if replaced { Vec::new() } else { created };
					import.added.push(Added { id, created, classes });
				}
				Ok(FileImport::Taken(ids)) => {
					waiting.push(index);
					taken.extend(ids);
				}
				Err(error) => toast_failure(engine, &error),
			}
		}
		if !import.added.is_empty() {
			self.save_persistent();
		}
		// The editor may have closed while the files were read, and asking would open it again.
		if waiting.is_empty() || !engine.ctx().layers.open() {
			return self.finish_adding(engine, import);
		}
		// Assets can share a texture.
		taken.sort_unstable();
		taken.dedup();
		import.step = Step::Taken { waiting, taken };
		self.ask(engine, import);
	}

	/// Opens the one model or image that was added, or bakes what was, which [`Self::finish_baking_imported`] ends.
	fn finish_adding(&mut self, engine: &mut Engine<Shell>, mut import: Import) {
		// The palette waited for this, unless the user left it. Its answer to what's taken closed it already.
		let waited = matches!(import.step, Step::Taken { .. })
			|| (engine.ctx().layers.import()).is_some_and(|import| import.step == Step::Adding);
		if engine.ctx().layers.import().is_some() && waited {
			self.pop(engine);
		}
		let shown = |classes: &[&str]| classes.contains(&"Image") || (import.then == Then::Open && classes.contains(&"Mesh"));
		match &import.added[..] {
			[] => {}
			[Added { id, created, classes }] if shown(classes) && import.window.is_none() => {
				if classes.contains(&"Mesh") {
					self.preparing.open_imported(&self.inspector, id, created.clone());
				} else {
					self.preparing.open_texture(&self.inspector, id, Some(created.clone()));
				}
				if waited {
					// The palette grows, and `open_grown` opens the window in its place.
					let (id, since) = (id.clone(), Instant::now());
					import.step = Step::Opening { id, since };
					self.ask(engine, import);
				} else {
					self.queue_loading(id, false);
				}
			}
			added => {
				let ids: Vec<_> = added.iter().map(|added| added.id.clone()).collect();
				self.preparing.bake_imported(&self.inspector, ids.iter().cloned(), &import);
				if waited {
					import.step = Step::Baking(ids);
					self.ask(engine, import);
				}
			}
		}
	}

	/// Says which assets were imported, and which of them couldn't be baked. What the scene can hold then hangs from the
	/// pointer, or is listed to pick from, or the variant is offered its new textures, unless the user left the palette.
	pub(super) fn finish_baking_imported(
		&mut self,
		engine: &mut Engine<Shell>,
		results: Vec<(String, Result<String, String>)>,
	) {
		let waited = engine
			.ctx()
			.layers
			.import()
			.cloned()
			.filter(|import| matches!(&import.step, Step::Baking(ids) if ids.iter().eq(results.iter().map(|(id, _)| id))));
		if waited.is_some() {
			self.pop(engine);
		}
		let baked: Vec<_> = results
			.iter()
			.filter_map(|(id, result)| Some((id, result.as_ref().ok()?)))
			.collect();
		let mut placeable: Vec<_> = (baked.iter())
			.filter_map(|(id, class)| {
				let kind = match class.as_str() {
					"Mesh" => Kind::Mesh,
					"Level" => Kind::Prefab,
					_ => return None,
				};
				Some(Entry::new(id.as_str(), kind))
			})
			.collect();
		let hint = if waited.is_some() && placeable.len() == 1 {
			" Click in the scene to place it."
		} else {
			""
		};
		let added = match &baked[..] {
			[] => None,
			[(id, _)] => {
				let name = id.rsplit('/').next().unwrap_or(id);
				Some(format!("Imported {name}.{hint}"))
			}
			ids => {
				let textures = ids.iter().all(|(_, class)| *class == "Image");
				let what = if textures { "textures" } else { "assets" };
				Some(format!("Imported {} {what}.{hint}", ids.len()))
			}
		};
		if let Some(added) = added {
			engine.ctx_mut().toasts.post(views::toasts::Tone::Done, &added);
		}
		for (id, result) in &results {
			if let Err(error) = result {
				toast_failure(engine, &format!("'{id}' was added, but it couldn't be baked. {error}"));
			}
		}
		let Some(mut import) = waited else { return };
		if import.window.is_some() {
			let textures: Vec<_> = baked.iter().map(|(id, _)| PathBuf::from(id)).collect();
			let mut parameters = texture_parameters(engine.ctx());
			if import.material.is_some() {
				parameters.retain(|parameter| parameter.material == import.material);
			}
			let fits = fits(&parameters, &textures);
			if !fits.is_empty() {
				import.step = Step::Update(fits);
				self.ask(engine, import);
			} else if !textures.is_empty() {
				let message = "No texture was set. The most likely cause is names that don't match a parameter. Pick them in the parameters' fields.";
				toast_failure(engine, message);
			}
			return;
		}
		match placeable.len() {
			0 => {}
			1 => self.choose(engine, &placeable.remove(0), false),
			_ => {
				import.step = Step::Place(placeable);
				self.ask(engine, import);
			}
		}
	}

	/// Gives the included textures of `fits` to the variant that `engine` shows in `window`, and writes it once, or to the
	/// materials of its mesh, whose settings wait for the user to bake them.
	fn update_material(&mut self, engine: &mut Engine<Shell>, window: Option<Handle>, fits: &[Fit]) {
		let fits = fits.iter().filter(|fit| fit.included);
		let Some(variant) = engine.ctx_mut().layers.variant_mut() else {
			for fit in fits {
				let action = texture_edit(engine.ctx(), fit.path.clone(), fit.texture.clone());
				engine.ctx_mut().queue(action);
			}
			return;
		};
		let sources = fits.map(|fit| variant.set(&fit.label, fit.texture.as_str().into()));
		if let Some(source) = sources.last() {
			let id = variant.id.clone();
			self.save_variant(window, &id, &source);
		}
	}

	/// Opens the palette on the step `import` is at in its window, in place of whatever took its input.
	fn ask(&mut self, engine: &mut Engine<Shell>, import: Import) {
		while matches!(
			engine.ctx().layers.top(),
			Some(Layer::Palette(_) | Layer::Setting(_) | Layer::Typing | Layer::Carry(_))
		) {
			self.pop(engine);
		}
		self.open_palette(engine, import.window, Scope::Import(import));
	}
}

impl EditorRuntime {
	/// Opens the window of an added asset once the palette has grown to its size, right over it. The palette closes when
	/// the window's first picture is on screen.
	pub(super) fn open_grown(&mut self) {
		if let Some(id) = self.growing()
			&& let Some((_, since)) = self.ui.engine.ctx().layers.import().and_then(opening)
			&& since.elapsed() >= GROW
		{
			self.state.queue_loading(&id, true);
			self.open_pending_resources();
		}
	}

	/// The added asset whose window the palette still grows for.
	pub(super) fn growing(&self) -> Option<String> {
		let (id, _) = self.ui.engine.ctx().layers.import().and_then(opening)?;
		let open = self.resources.iter().any(|resource| resource.asset == id);
		(!open).then(|| id.to_owned())
	}
}

/// The added asset that `import` opens a window for, and when the palette began to grow to its size.
pub(super) fn opening(import: &Import) -> Option<(&str, Instant)> {
	match &import.step {
		Step::Opening { id, since } => Some((id, *since)),
		_ => None,
	}
}

/// Closes the palette that grew into the window of `asset`, if it's still open.
pub(super) fn take_over(engine: &mut Engine<Shell>, asset: &str) {
	let grew = engine.ctx().layers.import().and_then(opening).is_some_and(|(id, _)| id == asset);
	if grew {
		engine.ctx_mut().layers.close(|layer| matches!(layer, Layer::Palette(_)));
	}
}

/// What the files to add hold and take, such as `12 meshes, 1 clip, 24.0 MB`.
fn holds(held: &[Held], bytes: u64) -> String {
	let count = |held: &Held| format!("{} {}", held.count, if held.count == 1 { held.one } else { held.many });
	let size = match bytes as f64 / 1e6 {
		megabytes if megabytes < 0.1 => format!("{:.1} KB", megabytes * 1e3),
		megabytes => format!("{megabytes:.1} MB"),
	};
	held.iter().map(count).chain([size]).collect::<Vec<_>>().join(", ")
}

/// Why a drop on a variant's window adds nothing.
const NO_TEXTURES: &str = "Nothing was added. The most likely cause is a drop without textures. Drop PNG, JPEG, or EXR files.";

/// The asset ID of the variant or the mesh that `shell` shows, which draws with the textures picked there.
fn edited(shell: &Shell) -> Option<&str> {
	let variant = shell.layers.variant().map(|variant| variant.id.as_str());
	variant.or_else(|| Some(shell.layers.mesh()?.id.as_str()))
}

/// How far `point` is from `card`, and 0 in it or before the point is known.
fn distance(card: crate::ui::Geometry, point: Option<[f32; 2]>) -> f32 {
	let Some([x, y]) = point else { return 0.0 };
	let past = |at: f32, start: f32, size: f32| (start - at).max(at - start - size).max(0.0);
	past(x, card.x(), card.width()).hypot(past(y, card.y(), card.height()))
}

/// Says how many textures `files` are, or names the one.
fn textures(files: &[PathBuf]) -> String {
	match files {
		[_] => "this texture".to_owned(),
		_ => format!("{} textures", files.len()),
	}
}

/// The `TextureParameter` struct is a texture parameter that `shell` shows, for dropped textures to go to.
struct TextureParameter {
	/// The mesh's material that has it, or `None` for a variant's own.
	material: Option<String>,
	name: String,
	/// Where [`texture_edit`] sets it.
	path: Vec<String>,
}

/// The texture parameters of the variant that `shell` shows, or of the variants its mesh's settings embed.
fn texture_parameters(shell: &Shell) -> Vec<TextureParameter> {
	if let Some(variant) = shell.layers.variant() {
		let textures = variant
			.parameters
			.iter()
			.filter(|parameter| parameter.kind == views::variant::Kind::Texture);
		let own = |parameter: &views::variant::Parameter| TextureParameter {
			material: None,
			name: parameter.name.clone(),
			path: vec![parameter.name.clone()],
		};
		return textures.map(own).collect();
	}
	let model = shell.layers.mesh().and_then(|mesh| mesh.model.as_ref());
	let rows = model.into_iter().flat_map(|model| model.texture_rows());
	rows.map(|row| TextureParameter {
		material: row.path.get(1).cloned(),
		name: row.label.clone(),
		path: row.path.clone(),
	})
	.collect()
}

/// The action that gives the texture parameter at `path` the texture `id`: one of the open variant's, by its name, or one
/// that the open mesh's settings hold.
pub(super) fn texture_edit(shell: &Shell, mut path: Vec<String>, id: String) -> shell::ShellAction {
	match path.pop() {
		Some(name) if shell.layers.variant().is_some() => shell::ShellAction::EditVariant(name, id.into()),
		name => {
			path.extend(name);
			shell::ShellAction::EditSetting((path, Some(id.into())))
		}
	}
}

/// The `parameters` that `textures` fit by their names. Of several materials, each takes only those named after it, since
/// nothing else tells whose a texture is.
fn fits(parameters: &[TextureParameter], textures: &[PathBuf]) -> Vec<Fit> {
	let several = parameters
		.iter()
		.any(|parameter| parameter.material != parameters[0].material);
	parameters
		.chunk_by(|a, b| a.material == b.material)
		.flat_map(|of| {
			let material = of[0].material.as_deref().filter(|_| several);
			let plain = |name: &str| name.to_lowercase().replace([' ', '-', '.'], "_");
			let named =
				|texture: &&PathBuf| material.is_none_or(|material| plain(&file_name(texture)).contains(&plain(material)));
			let textures: Vec<_> = textures.iter().filter(named).cloned().collect();
			let names: Vec<_> = of.iter().map(|parameter| parameter.name.as_str()).collect();
			let fits = fit_textures(&names, &textures).into_iter().map(|(index, texture)| Fit {
				path: of[index].path.clone(),
				label: material.map_or_else(|| names[index].to_owned(), |material| format!("{material} {}", names[index])),
				texture: texture.to_string_lossy().into_owned(),
				included: true,
			});
			fits.collect::<Vec<_>>()
		})
		.collect()
}

/// What the palette says over `files`, those among the dragged ones the window takes: only `textures`, or any asset.
pub(super) fn dropping(files: &[PathBuf], textures: bool) -> Dropping {
	if files.is_empty() {
		return Dropping {
			title: "Can't add this file type".to_owned(),
			detail: if textures {
				"Use PNG, JPEG, or EXR textures"
			} else {
				"Use a model, image, video, sound, or font"
			}
			.to_owned(),
			taken: false,
			card: None,
		};
	}
	Dropping {
		title: format!("Drop to add {}", what(files)),
		detail: "You can review it before it's imported".to_owned(),
		taken: true,
		card: None,
	}
}

/// Names `files`: the one file, or how many they are.
fn what(files: &[PathBuf]) -> String {
	match files {
		[file] => file_name(file).into_owned(),
		_ => format!("{} files", files.len()),
	}
}

fn file_name(path: &Path) -> std::borrow::Cow<'_, str> {
	path.file_name().unwrap_or(path.as_os_str()).to_string_lossy()
}

/// The folder the asset `id` is in, whose ID is `/` for the asset directory's own.
fn folder(id: &str) -> &str {
	id.rfind('/').map_or("/", |end| &id[..=end])
}

/// Whether `file` is a texture, or a folder or an archive, which only its content tells whether it holds some.
fn can_hold_textures(file: &Path) -> bool {
	let archive = file
		.extension()
		.is_some_and(|extension| extension.eq_ignore_ascii_case("zip"));
	is_texture(file) || archive || file.is_dir()
}

/// Names `folder`, whose ID is `/` for the asset directory's own.
fn place(folder: &str) -> &str {
	if folder == "/" { "the asset folder" } else { folder }
}

// Baking the dropped files needs an asset directory, which only a development build reads.
#[cfg(all(test, debug_assertions))]
pub(super) mod tests {
	use std::sync::mpsc::Sender;

	use besl::parser::Node;
	use resource_management::ResourceManager;
	use crate::ghi::platform::window::input::SHORTCUT_NAME;
	use crate::ui::TextEdit;
	use resource_management::asset::FileStorageBackend;
	use resource_management::asset::handler::implementations::{
		FBXAssetHandler, FontAssetHandler, GLTFAssetHandler, ImageAssetHandler, WAVAssetHandler, models::level::LevelAssetHandler,
	};
	use resource_management::formats::bemx;
	use resource_management::resource::storage_backend::MemoryStorageBackend;
	use resource_management::shader::generator::ShaderGenerationSettings;
	use resource_management::shader::program::{AssembledArm, MaterialParameter, ProgramGenerator, ProgramModules};

	use super::*;
	use crate::configuration::Configuration;
	use crate::core::messaging::message_bus::MessageBus;
	use crate::core::metrics::Metrics;
	use crate::editor::tests::{editor_at, interact};
	use crate::editor::views::palette::Entry;

	/// The `Project` struct gives a test an open editor over an asset directory, with a folder of exported files beside it.
	pub(in crate::editor) struct Project {
		directory: PathBuf,
		pub(in crate::editor) runtime: EditorRuntime,
		events: Sender<HostEvent>,
		toggle: Box<dyn Fn(&mut EditorRuntime) -> Vec<OverlayCommand>>,
		// Ends the world's messages when it drops.
		_bus: MessageBus,
	}

	impl Project {
		pub(in crate::editor) fn new(name: &str) -> Self {
			let directory = std::env::temp_dir().join(format!("byte-engine-drop-{name}-{}", std::process::id()));
			let _ = std::fs::remove_dir_all(&directory);
			std::fs::create_dir_all(directory.join("assets/props")).unwrap();
			std::fs::create_dir_all(directory.join("export")).unwrap();
			// A folder is offered once it holds something.
			std::fs::write(directory.join("assets/props/notes.txt"), "").unwrap();

			let bus = MessageBus::default();
			bus.observe().expect("observe bus");
			let world = bus.new_scope(name);
			let inspector = EntityHandle::from(DefaultInspector::new(
				crate::core::standalone::channel(),
				Configuration::new(),
				world.clone(),
				Arc::new(Metrics::new()),
			));
			inspector.register_message(
				TRANSFORMATION_UPDATE_MESSAGE_TYPE,
				world.channel::<crate::simulation::space::TransformationUpdate>(),
			);
			inspector.register_message(
				DELETE_MESSAGE_TYPE,
				world.channel::<crate::core::messaging::message::DeleteMessage>(),
			);
			inspector.register_message(
				crate::inspector::NAME_UPDATE_MESSAGE_TYPE,
				world.channel::<crate::gameplay::NameUpdate>(),
			);
			inspector.set_spawner(Arc::new(crate::gameplay::Spawner::with_engine_kinds()));
			let store = ResourceManager::hosted(MemoryStorageBackend::new());
			store.install_assets(FileStorageBackend::new(directory.join("assets")), |assets| {
				assets.set_program_generator("World", EmptyShader);
				assets.add_asset_handler(GLTFAssetHandler::default());
				assets.add_asset_handler(FBXAssetHandler::default());
				assets.add_asset_handler(ImageAssetHandler);
				assets.add_asset_handler(WAVAssetHandler);
				assets.add_asset_handler(FontAssetHandler);
				assets.add_asset_handler(LevelAssetHandler::default());
			});
			inspector.set_resource_manager(EntityHandle::from(store));

			let (mut runtime, events, toggle) = editor_at(&inspector, &directory.join("state/editor.json"));
			toggle(&mut runtime);
			let mut project = Self {
				directory,
				runtime,
				events,
				toggle: Box::new(toggle),
				_bus: bus,
			};
			// The types of files the project takes are listed as the editor opens.
			project.settle();
			project
		}

		/// Writes the exported file `name` and returns its path.
		pub(in crate::editor) fn export(&self, name: &str, contents: impl AsRef<[u8]>) -> PathBuf {
			let path = self.directory.join("export").join(name);
			std::fs::write(&path, contents).unwrap();
			path
		}

		/// The text of the asset `id`, or `None` when there's no such file.
		pub(in crate::editor) fn asset(&self, id: &str) -> Option<String> {
			std::fs::read_to_string(self.directory.join("assets").join(id)).ok()
		}

		fn files(&mut self, event: FileEvents) {
			self.events.send(HostEvent::Files { window: None, event }).unwrap();
			self.settle();
		}

		/// Drags files over the only open resource window, or drops them on it.
		fn files_on_window(&mut self, event: FileEvents) {
			let window = Some(self.runtime.resources[0].window);
			self.events.send(HostEvent::Files { window, event }).unwrap();
			self.settle();
		}

		/// Picks the row `label` of the palette in the only open resource window.
		fn pick_on_window(&mut self, label: &str) {
			let window = &mut self.runtime.resources[0];
			let palette = window.ui.engine.ctx().layers.palette().expect("no palette is open");
			let rows: Vec<_> = palette.results.iter().map(|entry| entry.label.clone()).collect();
			let entry = palette.results.iter().find(|entry| entry.label == label).cloned();
			let entry = entry.unwrap_or_else(|| panic!("no '{label}' in {rows:?}"));
			self.runtime.state.active_window = Some(window.window);
			self.runtime.state.pick_entry(&mut window.ui.engine, &entry);
			self.settle();
		}

		/// Drops `file` on the window, and adds it to `folder` in the way that opens its window.
		pub(in crate::editor) fn drop_into(&mut self, file: &Path, folder: &str) {
			self.files(FileEvents::Dropped(vec![file.to_owned()]));
			self.import_into(folder);
			let opens = "Import and open settings";
			let row = if self.listed().iter().any(|row| row == opens) {
				opens
			} else {
				"Import"
			};
			self.pick(row);
		}

		/// Picks `folder` for what was dropped.
		fn import_into(&mut self, folder: &str) {
			self.pick("Change folder");
			self.pick(folder);
		}

		/// What the palette's field says before anything is typed.
		fn asked(&self) -> String {
			let palette = self.runtime.ui.engine.ctx().layers.palette().expect("no palette is open");
			palette.scope.prompt().into_owned()
		}

		/// What the row `label` of the open palette says after its name.
		fn detail(&self, label: &str) -> String {
			let palette = self.runtime.ui.engine.ctx().layers.palette().expect("no palette is open");
			let row = palette.results.iter().find(|entry| entry.label == label);
			row.unwrap_or_else(|| panic!("no '{label}' in {:?}", self.listed()))
				.detail
				.clone()
		}

		/// The asset that hangs from the pointer, or is on its way there.
		fn carried(&self) -> Option<&str> {
			self.runtime.state.preparing.carried()
		}

		/// Picks the row `label`, then waits only until the editor asks the engine to hang an asset from the pointer. No
		/// engine runs here to answer.
		fn pick_to_carry(&mut self, label: &str) {
			let palette = self.runtime.ui.engine.ctx().layers.palette().expect("no palette is open");
			let entry = palette.results.iter().find(|entry| entry.label == label).cloned();
			let entry = entry.unwrap_or_else(|| panic!("no '{label}' in {:?}", self.listed()));
			self.runtime.state.pick_entry(&mut self.runtime.ui.engine, &entry);
			let deadline = Instant::now() + Duration::from_secs(60);
			while self.carried().is_none() {
				assert!(
					Instant::now() < deadline,
					"nothing hangs from the pointer: {:?}",
					self.toasts()
				);
				std::thread::sleep(Duration::from_millis(1));
				self.runtime.step();
			}
		}

		/// Presses Escape in the palette.
		fn back(&mut self) {
			self.runtime.state.back(&mut self.runtime.ui.engine);
			self.settle();
		}

		/// Runs the editor until everything it waits for has answered.
		pub(in crate::editor) fn settle(&mut self) {
			let deadline = Instant::now() + Duration::from_secs(60);
			self.runtime.step();
			while self.runtime.state.preparing.has_pending() {
				assert!(Instant::now() < deadline, "the editor still waits for an answer");
				std::thread::sleep(Duration::from_millis(1));
				self.runtime.step();
			}
			// What the last answer queued, such as a window, opens on the next step.
			self.runtime.step();
			// Stand in for the host presenting each resource window so it can take over from the import palette.
			for resource in &self.runtime.resources {
				if resource.ui.in_flight {
					let window = Some(resource.window);
					self.events.send(HostEvent::UiAdopted { window }).unwrap();
				}
			}
			self.runtime.drain_host_events();
		}

		/// Presses `keys` together in the main window, then releases them.
		pub(in crate::editor) fn tap(&mut self, keys: &[crate::editor::interaction::bindings::Key]) {
			let (state, engine) = (&mut self.runtime.state, &mut self.runtime.ui.engine);
			for &key in keys {
				state.press(engine, key, true, false, true);
			}
			for &key in keys.iter().rev() {
				state.press(engine, key, false, false, true);
			}
		}

		/// Plays `interactions` in the main window; see [`interact`].
		pub(in crate::editor) fn interact(&mut self, interactions: &[&str]) {
			interact(&mut self.runtime, &self.events, interactions);
		}

		/// Runs the editor and its game until a toast says `message`, then clears the toasts, except one that offers
		/// something.
		pub(in crate::editor) fn play_until(&mut self, message: &str) {
			let mut alley = crate::core::execution::alley::Alley::with_parallelism(1);
			let deadline = Instant::now() + Duration::from_secs(20);
			while !self.toasts().iter().any(|toast| toast.contains(message)) {
				assert!(Instant::now() < deadline, "no toast says '{message}': {:?}", self.toasts());
				std::thread::sleep(Duration::from_millis(1));
				let inspector = &self.runtime.state.inspector;
				inspector.deliver_queued_messages();
				inspector.spawn_requested_levels(&mut alley);
				// The last frame reached the screen, so the next one is drawn.
				self.events.send(HostEvent::UiAdopted { window: None }).unwrap();
				self.runtime.step();
			}
			let toasts = &mut self.runtime.ui.engine.ctx_mut().toasts;
			if toasts.list().iter().all(|toast| toast.action.is_none()) {
				*toasts = Default::default();
			}
			// What the last step deleted leaves.
			self.runtime.state.inspector.deliver_queued_messages();
			self.runtime.step();
		}

		/// Clicks the button of the newest toast, which offers `label`.
		pub(in crate::editor) fn take_offer(&mut self, label: &str) {
			let shell = self.runtime.ui.engine.ctx_mut();
			let toast = shell.toasts.list().last().expect("no toast shows");
			assert_eq!(
				toast.action.as_ref().map(|action| action.label),
				Some(label),
				"{}",
				toast.title
			);
			let action = shell.toasts.act(toast.id).unwrap();
			shell.queue(action);
		}

		/// What the open palette lists, best first.
		pub(in crate::editor) fn listed(&self) -> Vec<String> {
			let palette = self.runtime.ui.engine.ctx().layers.palette().expect("no palette is open");
			palette.results.iter().map(|entry| entry.label.clone()).collect()
		}

		/// Picks the row `label` of the open palette.
		pub(in crate::editor) fn pick(&mut self, label: &str) {
			let palette = self.runtime.ui.engine.ctx().layers.palette().expect("no palette is open");
			let entry: Entry = (palette.results.iter().find(|entry| entry.label == label))
				.unwrap_or_else(|| panic!("no '{label}' in {:?}: {:?}", self.listed(), self.toasts()))
				.clone();
			// The pick is the main window's, as its input says.
			self.runtime.state.active_window = None;
			self.runtime.state.pick_entry(&mut self.runtime.ui.engine, &entry);
			self.settle();
		}

		/// What the main window's toasts say, oldest first.
		pub(in crate::editor) fn toasts(&self) -> Vec<String> {
			toasts(self.runtime.ui.engine.ctx())
		}

		/// The shell of the only open resource window.
		fn window(&mut self) -> &mut Shell {
			let [resource] = &mut self.runtime.resources[..] else {
				panic!("one window should be open, but these are: {:?}", self.windows());
			};
			resource.ui.engine.ctx_mut()
		}

		/// The model the only open resource window shows.
		fn model(&mut self) -> &mut views::model::Model {
			let mesh = self.window().layers.mesh_mut().expect("the window shows a mesh");
			mesh.model.as_mut().expect("the mesh is a model's")
		}

		/// Asks for `action` in the only open resource window, as one of its controls does.
		fn act(&mut self, action: shell::ShellAction) {
			self.window().queue(action);
			self.settle();
		}

		/// Sets the key at `path` of the open model's settings, or removes it for `None`.
		fn set(&mut self, path: &[&str], value: Option<serde_json::Value>) {
			let path = path.iter().map(|key| (*key).to_owned()).collect();
			self.act(shell::ShellAction::EditSetting((path, value)));
		}

		/// Presses the only open resource window's close button.
		fn close(&mut self) {
			let window = self.runtime.resources[0].window;
			self.events.send(HostEvent::CloseRequested(window)).unwrap();
			self.settle();
		}

		/// The assets whose windows are open.
		pub(in crate::editor) fn windows(&self) -> Vec<&str> {
			self.runtime
				.resources
				.iter()
				.map(|resource| resource.asset.as_str())
				.collect()
		}
	}

	impl Drop for Project {
		fn drop(&mut self) {
			let _ = std::fs::remove_dir_all(&self.directory);
		}
	}

	#[test]
	fn textures_dropped_on_a_variants_window_are_imported_and_then_offered_to_its_parameters() {
		let mut project = Project::new("textures");
		for (id, source) in [
			(
				"props/Paint.bema",
				"{ domain: 'World', graph: 'props/Paint.bemx', variables: [{ name: 'base_color', data_type: 'Texture2D' }, { name: 'normal', data_type: 'Texture2D' }, { name: 'tint', data_type: 'float', value: 1 }] }",
			),
			(
				"props/Oak.bema",
				"{ parent: 'props/Paint.bema', variables: [{ name: 'tint', value: 7 }] }",
			),
		] {
			project.runtime.state.inspector.write_source_asset(id, source).unwrap();
		}
		let variant = Entry::new("props/Oak.bema", Kind::Variant);
		project.runtime.state.choose(&mut project.runtime.ui.engine, &variant, false);
		project.settle();
		let before = project.asset("props/Oak.bema");

		let model = project.export("kit.gltf", &model(&["Chair"]));
		project.files_on_window(FileEvents::Entered(vec![model.clone()]));
		assert!(!project.window().dropping.as_ref().unwrap().taken, "a variant takes no model");

		let files: Vec<_> = ["Oak_Albedo.png", "Oak_Normal_2K.png", "Oak_Height.png"]
			.map(|name| project.export(name, PIXEL))
			.into();
		project.files_on_window(FileEvents::Dropped(files.clone()));
		assert!(
			project.runtime.ui.engine.ctx().layers.palette().is_none(),
			"the main window asks nothing"
		);
		// The main window can start its own import while the variant waits for an answer.
		project.files(FileEvents::Dropped(vec![model]));
		assert!(project.asked().starts_with("kit.gltf"));
		project.back();
		// They go beside the variant, and it changes only once the user says so.
		project.pick_on_window("Import 3 textures");
		assert!(project.directory.join("assets/props/Oak_Height.png").exists());
		assert_eq!(project.asset("props/Oak.bema"), before);
		project.pick_on_window("Keep the current textures");
		assert_eq!(project.asset("props/Oak.bema"), before);
		assert!(project.window().layers.palette().is_none());

		project.files_on_window(FileEvents::Dropped(files));
		project.pick_on_window("Import 3 textures");
		project.pick_on_window("normal");
		project.pick_on_window("Use 1 texture");
		let saved = resource_management::asset::parse_json(&project.asset("props/Oak.bema").unwrap()).unwrap();
		assert_eq!(
			saved["variables"],
			serde_json::json!([
				{ "name": "tint", "value": 7 },
				{ "name": "base_color", "value": "props/Oak_Albedo.png" },
			])
		);

		// Picking them in a dialog from the variant's window answers that window too.
		let window = &mut project.runtime.resources[0];
		let asking = window.window;
		project.runtime.state.active_window = Some(asking);
		let import = Entry::new("Import asset from disk", Kind::ImportAsset);
		project.runtime.state.choose(&mut window.ui.engine, &import, false);
		let asked = (project.toggle)(&mut project.runtime);
		let asked = asked.iter().find_map(|command| match command {
			OverlayCommand::PickFiles {
				window: Some(window),
				extensions,
			} if *window == asking => Some(extensions),
			_ => None,
		});
		let extensions = asked.expect("the dialog answers the variant's window");
		assert!(extensions.contains(&"png") && !extensions.contains(&"gltf"), "{extensions:?}");
	}

	#[test]
	fn textures_dropped_on_a_materials_card_set_up_that_material_alone() {
		let mut project = Project::new("card");
		let source = "{ domain: 'World', graph: 'byte_engine/rendering/standard.bemx', variables: [{ name: 'base_color', data_type: 'Texture2D' }, { name: 'normal', data_type: 'Texture2D' }] }";
		let standard = resource_management::asset::import::STANDARD_SURFACE;
		project.runtime.state.inspector.write_source_asset(standard, source).unwrap();
		let mut chair: serde_json::Value = serde_json::from_str(&model(&["Chair"])).unwrap();
		chair["materials"] = serde_json::json!([{ "name": "Seat" }, { "name": "Legs" }]);
		let triangle = chair["meshes"][0]["primitives"][0].clone();
		chair["meshes"][0]["primitives"] = [0, 1]
			.map(|material| {
				let mut part = triangle.clone();
				part["material"] = material.into();
				part
			})
			.to_vec()
			.into();
		let file = project.export("chair.gltf", chair.to_string());
		project.drop_into(&file, "props/");
		for _ in 0..40 {
			project.settle();
		}
		let files: Vec<_> = ["Albedo.png", "Normal.png"].map(|name| project.export(name, PIXEL)).into();
		project.files_on_window(FileEvents::Entered(files.clone()));
		for _ in 0..40 {
			project.settle();
		}
		// Each card takes the files while the pointer is on it.
		let [seat, legs] = ["Seat", "Legs"].map(|material| {
			let engine = &project.runtime.resources[0].ui.engine;
			let (_, card) = engine
				.ctx()
				.cards
				.iter()
				.find(|(name, _)| name == material)
				.expect("it has a card");
			engine.visible_center(*card).expect("the card shows")
		});
		for (at, material) in [(legs, "Legs"), (seat, "Seat")] {
			project.files_on_window(FileEvents::Moved { x: at.x, y: at.y });
			let dropping = project.window().dropping.clone().unwrap();
			assert!(dropping.taken);
			assert_eq!(dropping.card.unwrap().0, material);
		}
		project.files_on_window(FileEvents::Dropped(files));
		project.pick_on_window("Import 2 textures");
		project.pick_on_window("Use 2 textures");
		let settings = &project.model().source.settings["asset"];
		assert_eq!(settings["Seat"]["variables"]["base_color"], "props/Albedo.png");
		assert_eq!(settings["Seat"]["variables"]["normal"], "props/Normal.png");
		assert!(settings["Legs"].is_null(), "{settings}");

		// Its setup can then become an asset of its own, which it draws with like any other mesh.
		project.act(shell::ShellAction::HoistMaterial("Seat".to_owned()));
		for _ in 0..40 {
			project.settle();
		}
		let settings = &project.model().source.settings["asset"]["Seat"];
		let id = settings["asset"].as_str().expect("it draws with an asset").to_owned();
		let variant = resource_management::asset::parse_json(&project.asset(&id).unwrap()).unwrap();
		assert_eq!(variant["parent"], standard);
		assert!(variant["variables"].to_string().contains("props/Albedo.png"), "{variant}");
	}

	fn toasts(shell: &Shell) -> Vec<String> {
		let toasts = shell.toasts.list().iter();
		toasts.map(|toast| format!("{} {}", toast.title, toast.detail)).collect()
	}

	/// The `EmptyShader` struct bakes every material of a model with the same empty shader.
	struct EmptyShader;

	impl ProgramGenerator for EmptyShader {
		fn identity(&self) -> u64 {
			0
		}

		fn generate<'a>(
			&self,
			_: &'a bemx::Graph,
			_: &'a [MaterialParameter],
			_: &'a [AssembledArm<'a>],
			_: &'a ProgramModules,
			_: &mut dyn FnMut(&str),
		) -> Result<Option<(Node<'a>, ShaderGenerationSettings)>, String> {
			let main = Node::root_with_children(vec![Node::main_function(Vec::new())]);
			Ok(Some((main, ShaderGenerationSettings::compute(utils::Extent::line(1)))))
		}
	}

	/// A glTF in one file whose `nodes` each draw the same triangle.
	pub(in crate::editor) fn model(nodes: &[&str]) -> String {
		// The corners (0, 0, 0), (1, 0, 0), and (0, 1, 0), then the indices 0, 1, and 2.
		const TRIANGLE: &str = "AAAAAAAAAAAAAAAAAACAPwAAAAAAAAAAAAAAAAAAgD8AAAAAAAABAAIA";
		serde_json::json!({
			"asset": { "version": "2.0" },
			"scene": 0,
			"scenes": [{ "nodes": (0..nodes.len()).collect::<Vec<_>>() }],
			"nodes": nodes.iter().map(|name| serde_json::json!({ "name": name, "mesh": 0 })).collect::<Vec<_>>(),
			"buffers": [{ "uri": format!("data:application/octet-stream;base64,{TRIANGLE}"), "byteLength": 42 }],
			"bufferViews": [{ "buffer": 0, "byteLength": 36 }, { "buffer": 0, "byteOffset": 36, "byteLength": 6 }],
			"accessors": [
				{ "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3", "min": [0, 0, 0], "max": [1, 1, 0] },
				{ "bufferView": 1, "componentType": 5123, "count": 3, "type": "SCALAR" },
			],
			"meshes": [{ "primitives": [{ "attributes": { "POSITION": 0 }, "indices": 1 }] }],
		})
		.to_string()
	}

	#[test]
	fn a_dropped_model_hangs_from_the_pointer_after_one_answer() {
		let mut project = Project::new("folder");
		let file = project.export("kit.gltf", &model(&["Chair", "Table"]));
		let notes = project.export("notes.txt", "");
		let zone = |project: &Project| {
			project
				.runtime
				.ui
				.engine
				.ctx()
				.dropping
				.clone()
				.map(|zone| (zone.title, zone.taken))
		};

		project.files(FileEvents::Entered(vec![notes.clone()]));
		assert_eq!(
			zone(&project),
			Some(("Can't add this file type".to_owned(), false))
		);
		project.files(FileEvents::Left);
		assert_eq!(zone(&project), None);
		project.files(FileEvents::Entered(vec![notes.clone(), file.clone()]));
		assert_eq!(zone(&project), Some(("Drop to add kit.gltf".to_owned(), true)));

		project.files(FileEvents::Dropped(vec![notes, file]));
		assert_eq!(zone(&project), None);
		// Nothing about it needs a choice, so there's no more to see.
		assert_eq!(
			project.listed(),
			[
				"Import and place in the scene",
				"Import and open settings",
				"Change folder",
				"Change name"
			]
		);
		assert_eq!(project.asked().split(" · ").next(), Some("kit.gltf"));
		assert_eq!(project.asset("kit.gltf"), None, "nothing is copied before the user says so");
		project.pick_to_carry("Import and place in the scene");
		assert_eq!(project.carried(), Some("kit.gltf"));
		assert!(project.asset("kit.gltf").is_some() && project.windows().is_empty());
		assert_eq!(project.toasts(), ["Imported kit.gltf. Click in the scene to place it."]);
	}

	#[test]
	fn a_failed_asset_listing_warns_once_and_reopening_retries_the_search() {
		let mut project = Project::new("listing-recovery");
		let root = project.directory.join("assets");
		let moved = project.directory.join("moved");
		std::fs::write(root.join("known.gltf"), model(&["Chair"])).unwrap();
		std::fs::rename(&root, &moved).unwrap();

		project
			.runtime
			.state
			.open_palette(&mut project.runtime.ui.engine, None, Scope::All);
		project.settle();
		retype(&mut project, "New level");
		assert!(project.listed().iter().any(|row| row == "New level"));
		let warnings = project.toasts();
		assert_eq!(warnings.len(), 1, "{warnings:?}");
		assert!(warnings[0].contains("assets"), "{warnings:?}");

		project.back();
		std::fs::rename(moved, root).unwrap();
		project
			.runtime
			.state
			.open_palette(&mut project.runtime.ui.engine, None, Scope::Explore);
		retype(&mut project, "known");
		project.settle();
		assert_eq!(project.listed(), ["known.gltf"]);
	}

	#[test]
	fn importing_from_the_palette_asks_for_the_files_the_project_takes() {
		let mut project = Project::new("picker");
		let state = &mut project.runtime.state;
		state.open_palette(&mut project.runtime.ui.engine, None, Scope::All);
		project.settle();
		retype(&mut project, "import assets");
		project.pick("Import asset from disk");
		assert!(project.runtime.ui.engine.ctx().layers.palette().is_none());

		let asked = (project.toggle)(&mut project.runtime);
		let asked = asked.iter().find_map(|command| match command {
			OverlayCommand::PickFiles {
				window: None,
				extensions,
			} => Some(extensions),
			_ => None,
		});
		let extensions = asked.expect("the system's file dialog is asked for");
		assert!(extensions.contains(&"gltf") && extensions.contains(&"png"), "{extensions:?}");
		assert!(!extensions.contains(&"txt"), "{extensions:?}");
	}

	/// Types `name` in the palette's field over what it holds.
	fn retype(project: &mut Project, name: &str) {
		let palette = project
			.runtime
			.ui
			.engine
			.ctx_mut()
			.layers
			.palette_mut()
			.expect("a palette is open");
		for character in palette.search.clone().chars().rev() {
			palette.edit_search(TextEdit::Deleted(character));
		}
		for character in name.chars() {
			palette.edit_search(TextEdit::Inserted(character));
		}
	}

	#[test]
	fn an_asset_gets_another_name_before_and_after_it_is_imported() {
		let mut project = Project::new("renamed");
		let file = project.export("SM_kit_final2.gltf", &model(&["Chair"]));
		project.files(FileEvents::Dropped(vec![file.clone()]));
		assert_eq!(project.detail("Change name"), "Imports as SM_kit_final2.gltf");
		project.pick("Change name");
		assert_eq!(project.asked(), "Type a name for SM_kit_final2.gltf");
		retype(&mut project, "chair");
		assert_eq!(project.listed(), ["chair.gltf"]);
		project.pick("chair.gltf");
		assert_eq!(project.detail("Change name"), "Imports as chair.gltf");
		project.pick("Import and open settings");
		assert_eq!(project.windows(), ["chair.gltf"]);
		assert_eq!(project.asset("SM_kit_final2.gltf"), None);

		// A level that places it follows when it's renamed, and so does the reimport of its source.
		let level = |id: &str| format!("{{ entities: [{{ components: {{ mesh: {{ $resource: \"{id}\" }} }} }}] }}");
		std::fs::write(project.directory.join("assets/room.level"), level("chair.gltf")).unwrap();
		std::fs::write(project.directory.join("assets/Stool.gltf"), "{}").unwrap();
		let state = &mut project.runtime.state;
		state.open_palette(&mut project.runtime.ui.engine, None, Scope::All);
		project.settle();
		retype(&mut project, "rename an asset");
		project.pick("Rename an asset");
		project.pick("chair.gltf");
		retype(&mut project, "stool");
		assert_eq!(project.listed(), ["stool 2.gltf"], "another file has the name");
		retype(&mut project, "bench");
		project.pick("bench.gltf");
		assert!(project.asset("bench.gltf").is_some() && project.asset("chair.gltf").is_none());
		assert_eq!(project.asset("room.level"), Some(level("bench.gltf")));
		assert!(project.windows().is_empty(), "a window would write the old name back");
		assert!(
			project
				.toasts()
				.iter()
				.any(|toast| toast.contains("Renamed chair.gltf to bench.gltf. Updated 1 file that uses it.")),
			"{:?}",
			project.toasts()
		);

		project.export("SM_kit_final2.gltf", &model(&["Chair", "Table"]));
		project.runtime.state.reimport(&mut project.runtime.ui.engine, "bench.gltf");
		project.settle();
		project.pick("Replace with the new version");
		assert!(project.asset("bench.gltf").unwrap().contains("Table"));
		assert_eq!(project.asset("SM_kit_final2.gltf"), None);
	}

	#[test]
	fn a_model_that_cannot_come_whole_is_refused_before_a_folder_is_picked() {
		let mut project = Project::new("refused");
		let file = project.export("kit.gltf", &model(&["Chair"]).replace("data:application/octet-stream;base64,", "kit.bin?"));
		project.files(FileEvents::Dropped(vec![file]));
		assert!(project.runtime.ui.engine.ctx().layers.palette().is_none());
		let toasts = project.toasts();
		assert!(toasts.len() == 1 && toasts[0].contains("kit.bin"), "{toasts:?}");
	}

	#[test]
	fn another_drop_keeps_the_current_import_until_it_finishes() {
		let mut project = Project::new("another-drop");
		let first = project.export("chair.gltf", &model(&["Chair"]));
		let second = project.export("table.gltf", &model(&["Table"]));
		project.files(FileEvents::Dropped(vec![first]));
		project.import_into("props/");
		project.files(FileEvents::Entered(vec![second.clone()]));
		assert!(project.runtime.ui.engine.ctx().dropping.is_none());
		project.files(FileEvents::Dropped(vec![second.clone()]));
		assert!(project.asked().starts_with("chair.gltf"));
		assert!(project.toasts().last().unwrap().contains("import in progress"));

		// Dismiss the palette before the editor receives the copy result, then drop without a preceding drag.
		let engine = &mut project.runtime.ui.engine;
		let entry = engine.ctx().layers.palette().unwrap().results[0].clone();
		project.runtime.state.pick_entry(engine, &entry);
		project.runtime.state.back(engine);
		project.files(FileEvents::Dropped(vec![second.clone()]));
		assert!(project.asset("props/chair.gltf").is_some());
		assert!(project.runtime.ui.engine.ctx().layers.palette().is_none());

		project.files(FileEvents::Dropped(vec![second]));
		assert!(project.asked().starts_with("table.gltf"));
	}

	#[test]
	fn leaving_the_palette_while_it_reads_adds_nothing() {
		let mut project = Project::new("left");
		let file = project.export("kit.gltf", &model(&["Chair"]));
		let event = FileEvents::Dropped(vec![file]);
		project.events.send(HostEvent::Files { window: None, event }).unwrap();
		// A whole step may already find the file read.
		project.runtime.drain_host_events();
		let loading = project.runtime.ui.engine.ctx().layers.loading().expect("the palette says it reads the file");
		assert!(loading.busy && loading.title.contains("kit.gltf"), "{loading:?}");
		project.runtime.state.pop(&mut project.runtime.ui.engine);
		project.settle();
		assert!(project.runtime.ui.engine.ctx().layers.palette().is_none());
		assert!(project.windows().is_empty());
	}

	#[test]
	fn the_window_waits_for_the_model_and_says_why_it_never_came() {
		let mut project = Project::new("waits");
		// The bake takes only primitives with indices.
		let file = project.export("kit.gltf", &model(&["Chair"]).replace(",\"indices\":1", "").replace("\"indices\":1,", ""));
		project.drop_into(&file, "props/");
		assert_eq!(project.windows(), ["props/kit.gltf"]);
		let ended = project.window().layers.loading().expect("the window says how it ended");
		assert!(!ended.busy && ended.title.contains("kit.gltf"), "{ended:?}");
		assert!(project.toasts().is_empty(), "the window already says it");

		// A window opened from the palette waits too, until its mesh is read.
		let file = project.export("good.gltf", &model(&["Chair"]));
		project.drop_into(&file, "/");
		project.runtime.close_resource("props/kit.gltf");
		project.runtime.close_resource("good.gltf");
		project.runtime.state.open_mesh("good.gltf");
		project.runtime.step();
		assert!(project.window().layers.loading().is_some_and(|loading| loading.busy) || project.window().layers.mesh().is_some());
		project.settle();
		assert!(project.window().layers.loading().is_none());
		assert_eq!(project.model().source.nodes.len(), 1);
	}

	#[test]
	fn only_the_middle_button_and_shift_pan_a_mesh() {
		use crate::editor::host::OpenedPreview;
		use crate::editor::views::preview::Framing;
		use crate::math::{Point, Vector};

		let mut project = Project::new("pan");
		let file = project.export("good.gltf", &model(&["Chair"]));
		project.drop_into(&file, "/");
		let half = Vector::new(0.5, 0.5, 0.5);
		let framing = Framing::new(Point::origin(), Vector::new(0.0, 0.0, 0.0), half.length(), half);
		let token = project.runtime.resources[0]
			.opening_preview
			.expect("the window asks for its preview");
		let opened = OpenedPreview {
			slot: 0,
			framing,
			level: None,
		};
		let opened = HostEvent::PreviewOpened {
			token,
			result: Ok(opened),
		};
		project.events.send(opened).unwrap();
		project.settle();

		let actions = project.runtime.state.host.actions.clone();
		project.runtime.state.active_window = Some(project.runtime.resources[0].window);
		// Whether a drag right from the middle of the window moves the mesh.
		let mut drag = |action, shift: bool| {
			let stands = |project: &Project| {
				let preview = project.runtime.resources[0].preview.as_ref().unwrap();
				preview.framing.subject_transform().get_position()
			};
			let before = stands(&project);
			project.runtime.state.held.set(interaction::bindings::Key::Shift, shift);
			for (action, x, phase) in [
				(action, 0.0, ActionPhase::Started),
				(actions.motion, 40.0, ActionPhase::Updated),
				(action, 0.0, ActionPhase::Ended),
			] {
				let value = Value::Vector2(crate::input::Axis2 { x, y: 0.0 });
				let action = ResolvedAction {
					action,
					handle: None,
					value,
					phase,
					window: None,
					press: None,
				};
				let engine = &mut project.runtime.resources[0].ui.engine;
				project.runtime.state.act(engine, action, false);
				project.runtime.step();
			}
			project.settle();
			before != stands(&project)
		};
		assert!(!drag(actions.drag, false));
		assert!(drag(actions.pan, false));
		assert!(drag(actions.drag, true));
	}

	#[test]
	fn a_model_whose_file_is_taken_is_replaced_only_when_picked() {
		let mut project = Project::new("replace");
		let (first, second) = (model(&["Chair"]), model(&["Chair", "Table"]));
		let file = project.export("kit.gltf", &first);
		project.drop_into(&file, "props/");

		project.export("kit.gltf", &second);
		project.drop_into(&file, "props/");
		assert_eq!(
			project.listed(),
			["Keep both", "Skip", "Replace"],
			"Enter alone replaces nothing"
		);
		project.pick("Skip");
		assert_eq!(project.asset("props/kit.gltf"), Some(first.clone()));

		project.drop_into(&file, "props/");
		project.pick("Keep both");
		assert_eq!(project.asset("props/kit.gltf"), Some(first));
		assert_eq!(project.asset("props/kit/kit.gltf"), Some(second.clone()));

		project.drop_into(&file, "props/");
		project.pick("Replace");
		assert_eq!(project.asset("props/kit.gltf"), Some(second));
	}

	#[test]
	fn leaving_what_is_taken_still_finishes_what_was_added() {
		let mut project = Project::new("skip");
		let files = ["a.gltf", "b.gltf"].map(|name| project.export(name, model(&[name])));
		project.drop_into(&files[0], "/");
		project.export("a.gltf", model(&["Other"]));
		project.files(FileEvents::Dropped(files.to_vec()));
		project.pick("Import 2 assets");
		assert_eq!(project.asked(), "a.gltf already exists");
		project.runtime.state.back(&mut project.runtime.ui.engine);
		let deadline = Instant::now() + Duration::from_secs(60);
		while project.carried().is_none() {
			assert!(
				Instant::now() < deadline,
				"b.gltf hangs from the pointer: {:?}",
				project.toasts()
			);
			project.runtime.step();
		}
		assert_eq!(project.carried(), Some("b.gltf"));
	}

	/// A glTF triangle drawn with the material `name`, which has no textures.
	fn painted(name: &str) -> String {
		model(&[name])
			.replace("\"meshes\"", &format!(r#""materials":[{{"name":"{name}"}}],"meshes""#))
			.replace("\"indices\":1", "\"indices\":1,\"material\":0")
	}

	#[test]
	fn what_an_asset_offers_to_choose_is_a_page_further() {
		let mut project = Project::new("review");
		let first = project.export("Rock.gltf", painted("Stone"));
		let other = project.export("Tree.gltf", model(&["Tree"]));
		for name in ["Rock_Normal_2K.png", "Rock_Normal_4K.png", "photo.png", "readme.pdf"] {
			project.export(name, PIXEL);
		}
		project.files(FileEvents::Dropped(vec![first.parent().unwrap().to_owned()]));
		assert_eq!(
			project.listed(),
			[
				"Import 2 assets",
				"Change folder",
				"Rock.gltf",
				"Tree.gltf",
				"See 2 files left out"
			]
		);
		assert_eq!(project.detail("Rock.gltf"), "Normal");
		project.pick("See 2 files left out");
		assert_eq!(project.listed(), ["Back", "photo.png", "readme.pdf"]);
		project.back();

		project.pick("Tree.gltf");
		project.pick("Skip this asset");
		project.pick("Back");
		assert_eq!(project.detail("Tree.gltf"), "Skipped");

		// The larger image is taken, and any other can be.
		project.pick("Rock.gltf");
		assert_eq!(project.detail("Normal"), "Rock_Normal_4K.png");
		project.pick("Color");
		project.pick("photo.png");
		assert_eq!(project.detail("Color"), "photo.png");
		project.pick("Normal");
		assert_eq!(project.listed()[..2], ["Rock_Normal_2K.png", "Rock_Normal_4K.png"]);
		project.pick("Rock_Normal_2K.png");
		// Escape goes back to where the page was opened.
		project.back();
		assert!(project.asset("Rock.gltf").is_none());
		assert!(other.exists());
		project.pick("Import 1 asset");
		// The project lacks the engine's standard material, so the bake fails, and nothing hangs from the pointer.
		let toasts = project.toasts();
		assert!(
			toasts.len() == 1 && toasts[0].contains("'Rock.gltf' was added, but"),
			"{toasts:?}"
		);
		let copied = |name: &str| project.directory.join("assets").join(name).exists();
		assert!(copied("Rock_Normal_2K.png") && copied("photo.png"));
		assert!(!copied("Rock_Normal_4K.png") && !copied("Tree.gltf"));
	}

	#[test]
	fn a_model_dropped_on_its_own_comes_with_what_belongs_to_it_only_when_asked() {
		let level = |number: u32| match number {
			0 => include_bytes!("../../../resource-management/src/asset/test_data/leaf_lod0_ascii.fbx").as_slice(),
			1 => include_bytes!("../../../resource-management/src/asset/test_data/leaf_lod1_ascii.fbx"),
			_ => include_bytes!("../../../resource-management/src/asset/test_data/leaf_lod2_ascii.fbx"),
		};
		let mut project = Project::new("related");
		let files = [0, 1, 2].map(|number| project.export(&format!("Leaf_LOD{number}.fbx"), level(number)));
		for name in ["Leaf_Albedo.png", "Leaf_Normal_LOD0.png", "Leaf_Normal_LOD1.png"] {
			project.export(name, PIXEL);
		}

		project.files(FileEvents::Dropped(vec![files[1].clone()]));
		assert_eq!(project.asked(), "Import the files that belong to Leaf_LOD1.fbx too?");
		assert_eq!(project.listed(), ["Import with related files", "Import only this file"]);
		assert_eq!(project.detail("Import with related files"), "2 detail levels, 1 texture");

		project.pick("Import with related files");
		assert_eq!(project.detail("See details"), "3 authored levels · Color · No normal map");
		assert_eq!(project.detail("Change name"), "Imports as Leaf.mesh.bead");

		// Escape goes back to the question.
		project.back();
		project.pick("Import only this file");
		assert_eq!(project.detail("Change name"), "Imports as Leaf_LOD1.fbx");
		project.import_into("props/");
		project.pick("Import and open settings");
		assert!(project.asset("props/Leaf_LOD1.fbx").is_some());
		for other in ["Leaf.mesh.bead", "Leaf_LOD0.fbx", "Leaf_LOD2.fbx", "Leaf_Albedo.png"] {
			assert!(!project.directory.join("assets/props").join(other).exists(), "{other} was left out");
		}

		// A folder says what belongs together, so nothing is asked.
		project.files(FileEvents::Dropped(vec![files[0].parent().unwrap().to_owned()]));
		assert_eq!(project.listed()[0], "Import and place in the scene");
		assert_eq!(project.detail("Change name"), "Imports as Leaf.mesh.bead");
	}

	#[test]
	fn a_texture_only_the_user_can_tell_is_asked_for_first() {
		let mut project = Project::new("question");
		let file = project.export("Rock.gltf", painted("Stone"));
		project.export("Rock_ORM.png", PIXEL);
		project.export("Rock_RMA.png", PIXEL);
		project.files(FileEvents::Dropped(vec![file]));
		project.pick("Import with related files");
		assert_eq!(
			project.listed(),
			[
				"Choose the roughness + metalness map",
				"Change folder",
				"Change name",
				"See details"
			]
		);
		project.pick("Choose the roughness + metalness map");
		assert_eq!(project.asked(), "Which roughness + metalness map should Rock use?");
		assert_eq!(project.listed(), ["Rock_ORM.png", "Rock_RMA.png", "None"]);
		project.back();
		project.pick("Choose the roughness + metalness map");
		project.pick("Rock_RMA.png");
		assert_eq!(project.listed()[0], "Import and place in the scene");
	}

	#[test]
	fn only_a_model_that_cannot_be_read_says_so_among_others() {
		let mut project = Project::new("failed");
		let good = project.export("good.gltf", model(&["Good"]));
		let bad = project.export("bad.gltf", "{");
		project.files(FileEvents::Dropped(vec![good, bad]));
		assert!(project.toasts().is_empty());
		assert_eq!(
			project.listed()[2..],
			["Change folder", "Change name", "See 1 file that can't be imported"]
		);
		project.pick("See 1 file that can't be imported");
		project.pick("bad.gltf");
		assert!(project.toasts()[0].contains("bad.gltf"), "{:?}", project.toasts());
		project.back();
		project.pick_to_carry("Import and place in the scene");
		assert_eq!(project.carried(), Some("good.gltf"));
	}

	#[test]
	fn the_folder_picked_last_is_offered_next() {
		let mut project = Project::new("last_folder");
		let file = project.export("a.gltf", model(&["A"]));
		project.drop_into(&file, "props/");
		let file = project.export("b.gltf", model(&["B"]));
		project.files(FileEvents::Dropped(vec![file]));
		assert_eq!(project.detail("Change folder"), "Imports to props/");
	}

	#[test]
	fn a_folder_and_one_of_its_models_add_each_asset_once() {
		let mut project = Project::new("folder_and_model");
		let first = project.export("a.gltf", model(&["A"]));
		project.export("b.gltf", model(&["B"]));
		project.export("preview.png", PIXEL);
		project.files(FileEvents::Dropped(vec![first.parent().unwrap().to_owned(), first]));
		project.pick("Import 2 assets");
		assert!(project.asset("a.gltf").is_some() && project.asset("b.gltf").is_some());
		assert_eq!(project.toasts(), ["Imported 2 assets. "]);
	}

	#[test]
	fn the_user_picks_which_of_several_added_models_to_place() {
		let mut project = Project::new("several");
		let files = ["a.gltf", "b.gltf"].map(|name| project.export(name, &model(&[name])));
		project.files(FileEvents::Dropped(files.to_vec()));
		project.pick("Import 2 assets");
		assert!(project.windows().is_empty());
		assert_eq!(project.listed(), ["a.gltf", "b.gltf"]);
		project.pick_to_carry("b.gltf");
		assert_eq!(project.carried(), Some("b.gltf"));
	}

	/// A PNG of one pixel.
	const PIXEL: &[u8] = b"\x89\x50\x4e\x47\x0d\x0a\x1a\x0a\x00\x00\x00\x0d\x49\x48\x44\x52\x00\x00\x00\x01\x00\x00\x00\x01\x08\
		\x06\x00\x00\x00\x1f\x15\xc4\x89\x00\x00\x00\x0d\x49\x44\x41\x54\x78\xda\x63\x64\xf8\xcf\x50\x0f\x00\
		\x03\x86\x01\x80\x5a\x34\x7d\x6b\x00\x00\x00\x00\x49\x45\x4e\x44\xae\x42\x60\x82";

	/// A WAV of one silent 16-bit sample.
	fn silence() -> Vec<u8> {
		let mut wav = Vec::new();
		wav.extend(b"RIFF\x26\0\0\0WAVEfmt \x10\0\0\0\x01\0\x01\0");
		wav.extend(48_000u32.to_le_bytes());
		wav.extend(96_000u32.to_le_bytes());
		wav.extend(b"\x02\0\x10\0data\x02\0\0\0\0\0");
		wav
	}

	#[test]
	fn a_dropped_image_opens_with_its_settings_and_can_be_removed() {
		let mut project = Project::new("image");
		let file = project.export("Wood.PNG", PIXEL);
		project.drop_into(&file, "props/");
		assert_eq!(project.windows(), ["props/Wood.png"], "{:?}", project.toasts());
		let texture = project.window().layers.texture().expect("the window shows the image");
		assert_eq!(texture.preview.source, [1, 1]);

		project.set(&["image", "mips"], Some(false.into()));
		project.act(shell::ShellAction::BakeSettings);
		assert!(project.asset("props/Wood.png.bead").is_some());
		project.act(shell::ShellAction::RemoveImport);
		assert!(!project.directory.join("assets/props/Wood.png").exists());
		assert_eq!(project.asset("props/Wood.png.bead"), None);
		assert!(project.windows().is_empty(), "the window closes with its image");
	}

	#[test]
	fn an_image_that_cannot_be_read_says_so_in_its_window() {
		let mut project = Project::new("damaged");
		let file = project.export("wood.png", "not a picture");
		project.drop_into(&file, "/");
		let ended = project.window().layers.loading().expect("the window says how it ended");
		assert!(!ended.busy && ended.title.contains("wood.png"), "{ended:?}");
	}

	#[test]
	fn a_file_without_a_window_bakes_while_the_palette_says_so() {
		let mut project = Project::new("sound");
		let file = project.export("step.wav", silence());
		project.files(FileEvents::Dropped(vec![file]));
		project.import_into("props/");
		let palette = project
			.runtime
			.ui
			.engine
			.ctx()
			.layers
			.palette()
			.expect("the palette asks what to do");
		let entry = palette.results.iter().find(|entry| entry.label == "Import").unwrap().clone();
		project.runtime.state.pick_entry(&mut project.runtime.ui.engine, &entry);
		let deadline = Instant::now() + Duration::from_secs(60);
		while project.runtime.state.preparing.has_pending() {
			assert!(Instant::now() < deadline, "the editor still waits for an answer");
			let loading = project.runtime.ui.engine.ctx().layers.loading();
			assert!(loading.is_some_and(|loading| loading.busy && loading.title.contains("step.wav")));
			project.runtime.step();
		}
		assert_eq!(project.toasts(), ["Imported step.wav. "]);
		assert!(project.runtime.ui.engine.ctx().layers.palette().is_none());
		assert!(project.windows().is_empty());
	}

	#[test]
	fn files_that_come_with_a_model_are_not_added_twice() {
		let mut project = Project::new("together");
		let kit = model(&["Chair"]).replace(
			"\"meshes\"",
			r#""images":[{"uri":"kit_Albedo.png"}],"materials":[{"name":"Oak"}],"meshes""#,
		);
		let files = [project.export("kit_Albedo.png", PIXEL), project.export("kit.gltf", kit)];
		project.files(FileEvents::Dropped(files.to_vec()));
		assert_eq!(project.listed().len(), 4, "the image is the model's: {:?}", project.listed());
		project.import_into("props/");
		project.pick("Import and open settings");
		assert_eq!(project.windows(), ["props/kit.gltf"], "one asset was dropped: {:?}", project.toasts());
		assert!(project.directory.join("assets/props/kit_Albedo.png").exists());
	}

	#[test]
	fn ticked_nodes_become_assets_of_their_own() {
		let mut project = Project::new("parts");
		let file = project.export("kit.gltf", &model(&["Chair", "Table", "Lamp"]));
		project.drop_into(&file, "props/");

		for node in ["Chair", "Table", "Lamp", "Lamp"] {
			project.model().pick(node);
		}
		project.act(shell::ShellAction::CreateParts);
		let chair = project.asset("props/Chair.mesh.bead").expect("the chair is an asset");
		let chair: serde_json::Value = serde_json::from_str(&chair).unwrap();
		assert_eq!(chair, serde_json::json!({ "source": "kit.gltf", "node": "Chair" }));
		assert!(project.asset("props/Table.mesh.bead").is_some());
		assert_eq!(project.asset("props/Lamp.mesh.bead"), None, "ticking twice clears the tick");
		assert_eq!(
			toasts(project.window()),
			[format!(
				"Created Chair, Table. Press {SHORTCUT_NAME}+A in the game's window to place them."
			)],
			"the window they were made in says so"
		);
		let model = project.model();
		assert!(model.picked.is_empty() && model.part("Chair").is_some());
		let nodes = model.source.nodes.clone();
		assert_eq!(nodes.iter().map(|node| model.can_pick(node)).collect::<Vec<_>>(), [false, false, true]);

		// A part opens in a window of its own, with the settings a part has.
		project.runtime.close_resource("props/kit.gltf");
		project.runtime.state.open_mesh("props/Chair.mesh.bead");
		project.settle();
		assert_eq!(project.windows(), ["props/Chair.mesh.bead"]);
		assert!(project.model().groups.iter().all(|group| group.title != "Images"));
	}

	#[test]
	fn a_setting_is_saved_beside_the_model_and_the_window_follows() {
		let mut project = Project::new("settings");
		let file = project.export("kit.gltf", &model(&["Chair"]));
		project.drop_into(&file, "props/");
		assert_eq!(project.asset("props/kit.gltf.bead"), None);

		project.set(&["lods", "max_levels"], Some(3.into()));
		assert_eq!(project.asset("props/kit.gltf.bead"), None, "a change waits for the bake");
		assert_eq!(project.model().source.settings["lods"]["max_levels"], 3, "and shows already");
		project.act(shell::ShellAction::BakeSettings);
		let saved = |project: &Project| -> serde_json::Value {
			serde_json::from_str(&project.asset("props/kit.gltf.bead").expect("the settings are saved")).unwrap()
		};
		assert_eq!(saved(&project), serde_json::json!({ "lods": { "max_levels": 3 } }));
		let max_levels = |project: &mut Project| project.model().source.settings["lods"]["max_levels"].clone();
		assert_eq!(max_levels(&mut project), 3);
		assert!(!project.model().changes.baking);

		// A value the bake would refuse isn't kept, and the window says why.
		project.set(&["lods", "max_levels"], Some(99.into()));
		assert!(project.model().changes.waiting().is_empty());
		assert_eq!(saved(&project), serde_json::json!({ "lods": { "max_levels": 3 } }));
		assert_eq!(max_levels(&mut project), 3);
		let toasts = toasts(project.window());
		assert!(toasts[0].contains("`lods.max_levels`"), "{toasts:?}");

		project.set(&["lods", "max_levels"], None);
		assert_eq!(max_levels(&mut project), 8, "the default is back");
		project.act(shell::ShellAction::UndoSettings);
		assert_eq!(max_levels(&mut project), 3);
		project.set(&["lods", "max_levels"], None);
		project.act(shell::ShellAction::BakeSettings);
		assert_eq!(saved(&project), serde_json::json!({}));
	}

	#[test]
	fn a_window_with_changes_asks_before_it_closes() {
		let mut project = Project::new("closing");
		let file = project.export("kit.gltf", &model(&["Chair"]));
		project.drop_into(&file, "props/");
		project.set(&["lods", "max_levels"], Some(3.into()));

		project.close();
		assert_eq!(project.windows(), ["props/kit.gltf"]);
		assert!(project.window().layers.asks_to_close());
		project.act(shell::ShellAction::KeepOpen);
		assert!(!project.window().layers.asks_to_close());
		assert_eq!(project.model().changes.waiting().len(), 1, "the changes are still there");

		// Closing the editor would close the window with it.
		project.runtime.state.toggle(&mut project.runtime.ui.engine);
		project.settle();
		assert!(project.runtime.state.host.is_open() && project.window().layers.asks_to_close());

		project.act(shell::ShellAction::SaveAndClose);
		assert!(project.windows().is_empty(), "it closes once the changes are saved");
		let saved: serde_json::Value = serde_json::from_str(&project.asset("props/kit.gltf.bead").unwrap()).unwrap();
		assert_eq!(saved, serde_json::json!({ "lods": { "max_levels": 3 } }));
	}

	#[test]
	fn a_window_closes_at_once_without_changes_or_when_they_are_discarded() {
		let mut project = Project::new("discarding");
		let file = project.export("kit.gltf", &model(&["Chair"]));
		project.drop_into(&file, "props/");
		project.set(&["lods", "max_levels"], Some(3.into()));
		project.close();
		project.act(shell::ShellAction::DiscardChanges);
		assert!(project.windows().is_empty());
		assert_eq!(project.asset("props/kit.gltf.bead"), None);

		project.runtime.state.open_mesh("props/kit.gltf");
		project.settle();
		project.close();
		assert!(project.windows().is_empty());
	}

	#[test]
	fn changes_made_at_once_are_all_saved() {
		let mut project = Project::new("at-once");
		let file = project.export("kit.gltf", &model(&["Chair"]));
		project.drop_into(&file, "/");
		let edits = [("max_levels", 2.into()), ("lock_borders", true.into()), ("max_levels", 4.into())];
		for (key, value) in edits {
			let path = vec!["lods".to_owned(), key.to_owned()];
			project
				.window()
				.queue(shell::ShellAction::EditSetting((path, Some(value))));
			project.runtime.step();
		}
		project.act(shell::ShellAction::BakeSettings);
		let saved: serde_json::Value = serde_json::from_str(&project.asset("kit.gltf.bead").unwrap()).unwrap();
		assert_eq!(saved, serde_json::json!({ "lods": { "max_levels": 4, "lock_borders": true } }));
	}

	#[test]
	fn removing_an_import_deletes_only_what_it_created() {
		let mut project = Project::new("remove");
		let file = project.export("kit.gltf", &model(&["Chair"]));
		project.drop_into(&file, "props/");
		project.set(&["lods", "enabled"], Some(false.into()));
		project.act(shell::ShellAction::BakeSettings);
		project.model().pick("Chair");
		project.act(shell::ShellAction::CreateParts);
		assert!(project.asset("props/Chair.mesh.bead").is_some());

		project.act(shell::ShellAction::RemoveImport);
		for id in ["props/kit.gltf", "props/kit.gltf.bead", "props/Chair.mesh.bead"] {
			assert_eq!(project.asset(id), None, "{id} is gone");
		}
		assert!(project.asset("props/notes.txt").is_some());
		assert!(project.windows().is_empty(), "the window closes with its model");
	}

	#[test]
	fn a_replaced_model_shows_again_and_cannot_be_removed() {
		let mut project = Project::new("replaced");
		let file = project.export("kit.gltf", &model(&["Chair"]));
		project.drop_into(&file, "props/");
		project.export("kit.gltf", &model(&["Chair", "Table"]));
		project
			.runtime
			.state
			.open_palette(&mut project.runtime.ui.engine, None, Scope::All);
		project.settle();
		for character in "Reimport props/kit.gltf".chars() {
			project
				.runtime
				.ui
				.engine
				.ctx_mut()
				.layers
				.palette_mut()
				.unwrap()
				.edit_search(TextEdit::Inserted(character));
		}
		project.pick("Reimport props/kit.gltf");
		project.pick("Replace with the new version");

		assert_eq!(project.model().source.nodes.len(), 2, "the window shows the new model");
		project.model().pick("Table");
		project.act(shell::ShellAction::CreateParts);
		project.act(shell::ShellAction::RemoveImport);
		assert!(project.asset("props/kit.gltf").is_some());
		assert!(project.asset("props/Table.mesh.bead").is_some());
	}

	#[test]
	fn a_closed_editor_takes_no_files() {
		let mut project = Project::new("closed");
		let file = project.export("kit.gltf", &model(&["Chair"]));
		project.runtime.state.toggle(&mut project.runtime.ui.engine);
		project.files(FileEvents::Entered(vec![file.clone()]));
		assert_eq!(project.runtime.ui.engine.ctx().dropping, None);
		project.files(FileEvents::Dropped(vec![file]));
		assert!(!project.runtime.ui.engine.ctx().layers.open());
	}
}
