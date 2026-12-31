//! Adding files dropped on the main window, or picked in the system's file dialog: what the palette says over dragged
//! files, the steps the palette slides through, and what opens once the files are in the project.
//!
//! The palette goes from [`Step`] to [`Step`]: it reads the files, previews the selection, asks for a folder, and copies them. For a model or an
//! image it grows to the size of the window that shows it, which opens right over it and takes its place. Anything else
//! bakes while the palette says so. The copying is [`DefaultInspector::import_plan_async`]'s, and [`super::preparing`]
//! waits for it, so a drop never blocks the editor.

use std::path::{Path, PathBuf};

use resource_management::asset::import::{DropCheck, FileCheck, FileImport, Held, ImportPlan};

use super::shell::Dropping;
use super::views::layers::Loading;
use super::views::palette::{Entry, GROW, Import, Kind, Scope, Step};
use super::*;
use crate::ghi::platform::window::FileEvents;

/// The `Origin` struct remembers the selection for one local import, including its primary ZIP member.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub(super) struct Origin {
	source: PathBuf,
	primary: PathBuf,
	selected: Vec<String>,
}

/// The `PreviewAsset` struct keeps one primary file's checked dependencies and the user's choices until copying.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct PreviewAsset {
	pub(super) plan: ImportPlan,
	check: FileCheck,
	included: bool,
}

impl PreviewAsset {
	/// Count discovered files, including alternatives, even when the user excludes one.
	fn summary(&self) -> String {
		if !self.included {
			return "Excluded".to_owned();
		}
		if !self.is_model() {
			return holds(&self.check.holds, self.check.bytes);
		}
		let levels = self.plan.levels().len() + 1;
		let embedded = self
			.check
			.holds
			.iter()
			.filter(|item| item.one == "embedded texture")
			.map(|item| item.count)
			.sum::<usize>();
		let referenced = self
			.required()
			.filter(|file| {
				file.rsplit_once('.').is_some_and(|(_, ext)| {
					["png", "jpg", "jpeg", "exr"]
						.iter()
						.any(|known| ext.eq_ignore_ascii_case(known))
				})
			})
			.count();
		let textures = embedded + referenced + self.plan.textures().iter().map(|map| map.candidates().len()).sum::<usize>();
		let plural = |count| if count == 1 { "" } else { "s" };
		format!("{levels} LOD{} · {textures} texture{}", plural(levels), plural(textures))
	}

	fn is_model(&self) -> bool {
		self.check.holds.iter().any(|item| item.one == "mesh")
			|| !self.plan.levels().is_empty()
			|| !self.plan.textures().is_empty()
	}

	/// Files named by the source are always copied, independent of optional selections.
	fn required(&self) -> impl Iterator<Item = &String> {
		self.check.files.iter().filter(|file| {
			!self.plan.levels().iter().any(|(level, _)| level == *file)
				&& !self.plan.textures().iter().any(|map| map.candidates().contains(file))
		})
	}
}

/// The action a preview row offers. Indices refer to the current asset's ordered levels or texture roles.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Review {
	Continue,
	Include,
	Expand(usize),
	Collapse,
	Page(usize),
	Level(usize),
	Texture(usize),
	Required,
}

/// Shows a compact list first. Only the expanded asset lists individual files and selection controls.
fn preview(import: &Import, expanded: Option<usize>, page: usize) -> Vec<Entry> {
	let row = |label: &str, detail: String, action| Entry {
		detail,
		..Entry::new(label, Kind::Review(action))
	};
	let mut rows = Vec::new();
	let selected = import.assets.iter().filter(|a| a.included).count();
	if selected > 0 {
		rows.push(row("Choose folder", format!("{selected} selected"), Review::Continue));
	}
	let mut list = |items: Vec<Entry>, noun: &str| {
		// Reserve a row for paging only when the palette would cut the list short.
		let room = views::palette::MAX_ROWS - rows.len();
		let per_page = room - usize::from(items.len() > room);
		let pages = items.len().div_ceil(per_page);
		rows.extend(items.into_iter().skip(page * per_page).take(per_page));
		if pages > 1 {
			rows.push(row(
				noun,
				format!("Page {} of {pages}", page + 1),
				Review::Page((page + 1) % pages),
			));
		}
	};
	let Some(index) = expanded else {
		let assets = import
			.assets
			.iter()
			.enumerate()
			.map(|(index, asset)| row(&file_name(asset.plan.file()), asset.summary(), Review::Expand(index)))
			.collect();
		list(assets, "More assets");
		return rows;
	};
	let current = &import.assets[index];
	let plan = &current.plan;
	let mut files = vec![row(&file_name(plan.file()), "Collapse".to_owned(), Review::Collapse)];
	if import.assets.len() > 1 {
		files.push(row(
			if current.included { "Exclude asset" } else { "Include asset" },
			String::new(),
			Review::Include,
		));
	}
	let levels = plan.levels().iter().enumerate().map(|(index, (name, included))| {
		row(
			name,
			if *included { "LOD included" } else { "LOD excluded" }.to_owned(),
			Review::Level(index),
		)
	});
	let maps = plan.textures().iter().enumerate().map(|(index, map)| {
		let label = match map.role() {
			"base_color" => "Base color",
			"normal" => "Normal",
			"metalness" => "Metallic",
			"roughness" => "Roughness",
			"occlusion" => "Ambient occlusion",
			"emission" => "Emissive",
			"packed" => "Packed ORM / RMA",
			"opacity" => "Opacity",
			other => other,
		};
		let detail = match map.selected() {
			Some(file) => file.to_owned(),
			None if map.candidates().len() > 1 => format!("Choose from {} files", map.candidates().len()),
			None => "Excluded".to_owned(),
		};
		row(label, detail, Review::Texture(index))
	});
	let materials = current
		.check
		.materials
		.iter()
		.map(|name| row(name, "Material".to_owned(), Review::Required));
	let required = current
		.required()
		.map(|file| row(file, "Required".to_owned(), Review::Required));
	files.extend(levels.chain(maps).chain(materials).chain(required));
	list(files, "More files");
	rows
}

impl EditorState {
	/// Check the original file again before offering to replace any project files.
	pub(super) fn reimport(&mut self, engine: &mut Engine<Shell>, id: &str) {
		let Some(origin) = self.persistent.imports.get(id) else { return };
		let files = vec![origin.source.clone()];
		self.preparing.check(&self.inspector, &files);
		self.ask(
			engine,
			Import {
				files,
				step: Step::Reimport(id.to_owned()),
				assets: Vec::new(),
				holds: String::new(),
				folders: Vec::new(),
			},
		);
	}

	/// Follows files dragged over the main window: the palette opens over all of it until they leave or are dropped, and
	/// a drop starts adding those the project takes.
	///
	/// What a step needs is asked for as the palette starts to slide or resize to it, so the motion covers the wait.
	pub(super) fn follow_files(&mut self, engine: &mut Engine<Shell>, event: FileEvents) {
		let open = engine.ctx().layers.open();
		engine.ctx_mut().dropping = match &event {
			FileEvents::Entered(files) if open => {
				self.preparing.list_folders(&self.inspector);
				Some(if self.imports.as_ref().is_some_and(Vec::is_empty) {
					Dropping {
						title: "Can't add files here".to_owned(),
						detail: "This build has no asset folder".to_owned(),
						taken: false,
					}
				} else {
					dropping(&self.importable(files))
				})
			}
			_ => None,
		};
		let FileEvents::Dropped(files) = event else {
			return;
		};
		// The window takes no files while the editor is closed, but one dropped as it closes may still arrive.
		if !open {
			return;
		}
		let files = self.importable(&files);
		if files.is_empty() {
			toast_failure(
				engine,
				"Nothing was added. The most likely cause is a type of file the project doesn't bake. Add a model, image, video, sound, or font.",
			);
		} else {
			self.preparing.check(&self.inspector, &files);
			self.ask(
				engine,
				Import {
					files,
					assets: Vec::new(),
					holds: String::new(),
					folders: Vec::new(),
					step: Step::Reading,
				},
			);
		}
	}

	/// Asks for a file the project takes in the system's file dialog. Its answer arrives as a drop; see
	/// [`Self::follow_files`].
	pub(super) fn pick_file(&mut self, engine: &mut Engine<Shell>) {
		if self.imports.as_ref().is_some_and(Vec::is_empty) {
			toast_failure(
				engine,
				"Nothing can be added. The most likely cause is a build without an asset folder. Run a development build to add files.",
			);
			return;
		}
		// Until the types are known it offers every file, as reading the picked one tells whether it can be added.
		let extensions = self.imports.clone().unwrap_or_default();
		self.host.send(OverlayCommand::PickFile { extensions });
	}

	/// The files among `files` the project takes. While that isn't known yet all of them are, since checking them tells.
	fn importable(&self, files: &[PathBuf]) -> Vec<PathBuf> {
		let takes = |file: &&PathBuf| {
			self.imports.as_ref().is_none_or(|imports| {
				let extension = file.extension().and_then(|extension| extension.to_str());
				extension.is_some_and(|extension| imports.iter().any(|known| known.eq_ignore_ascii_case(extension)))
					|| (!imports.is_empty() && file.is_dir())
			})
		};
		files.iter().filter(takes).cloned().collect()
	}

	/// Asks for a folder for the files that can be added, and says why the others can't. Does nothing once the user left
	/// the palette that waited for them.
	pub(super) fn finish_check(
		&mut self,
		engine: &mut Engine<Shell>,
		drops: Vec<(PathBuf, Result<DropCheck, String>)>,
		folders: Vec<String>,
	) {
		let Some(import) = engine.ctx().layers.import() else { return };
		if !import.files.iter().eq(drops.iter().map(|(file, _)| file)) {
			return;
		}
		// A reimport has one source and one destination, even when the ZIP contains many models.
		if let Step::Reimport(id) = &import.step {
			let Some(origin) = self.persistent.imports.get(id) else {
				self.pop(engine);
				return;
			};
			let result = drops.into_iter().next().expect("one reimport source").1.and_then(|files| {
				files.into_iter()
					.find(|(path, _)| *path == origin.primary)
					.ok_or_else(|| "Reimport failed. The original file is missing. Import its new location from disk.".to_owned())?
					.1
			});
			let (check, mut plan) = match result {
				Ok(pair) => pair,
				Err(error) => {
					self.pop(engine);
					return toast_failure(engine, &error);
				}
			};
			if !plan.restore_selection(&origin.selected) {
				self.pop(engine);
				return toast_failure(
					engine,
					"Reimport failed. A selected level or texture is missing. Restore it or import the source again.",
				);
			}
			let folder = id.rfind('/').map_or("/", |i| &id[..=i]);
			let import = Import {
				files: vec![plan.file().to_owned()],
				assets: vec![PreviewAsset {
					plan,
					check,
					included: true,
				}],
				step: Step::Adding(folder.to_owned()),
				folders,
				holds: String::new(),
			};
			self.preparing.import(&self.inspector, &import, folder, false);
			return self.ask(engine, import);
		}
		if import.step != Step::Reading {
			return;
		}
		// Several dropped levels, or a folder and a file in it, can identify the same model.
		let mut results = Vec::new();
		for (_, drop) in drops {
			match drop {
				Ok(files) => {
					for (path, check) in files {
						if !results.iter().any(|(seen, _)| *seen == path) {
							results.push((path, check));
						}
					}
				}
				Err(error) => toast_failure(engine, &error),
			}
		}
		// A file that comes with another, such as a model's texture, isn't added on its own too.
		for index in (0..results.len()).rev() {
			let brought = results.iter().enumerate().any(|(of, (file, check))| {
				let brings = |(check, plan): &(FileCheck, ImportPlan)| {
					check
						.files
						.iter()
						.chain(plan.textures().iter().flat_map(|map| map.candidates()))
						.any(|path| file.with_file_name(path) == results[index].0)
				};
				of != index && check.as_ref().is_ok_and(brings)
			});
			if brought {
				drop(results.remove(index));
			}
		}
		let mut files = Vec::new();
		let mut assets = Vec::new();
		for (file, result) in results {
			match result {
				Ok((check, plan)) => {
					assets.push(PreviewAsset {
						plan,
						check,
						included: true,
					});
					files.push(file);
				}
				Err(error) => toast_failure(engine, &error),
			}
		}
		let Some(first) = assets.first() else {
			self.pop(engine);
			return;
		};
		let (step, holds) = if assets.len() > 1 || first.is_model() {
			(Step::Preview { expanded: None, page: 0 }, String::new())
		} else {
			(Step::Folder, first.summary())
		};
		self.ask(
			engine,
			Import {
				step,
				holds,
				files,
				assets,
				folders,
			},
		);
	}

	/// Goes on with `import` as the user's answer, the palette's `entry`, says.
	pub(super) fn answer_import(&mut self, engine: &mut Engine<Shell>, mut import: Import, entry: &Entry) {
		if let Step::Preview { expanded, .. } = import.step {
			let Kind::Review(action) = entry.kind else { return };
			match (action, expanded.and_then(|index| import.assets.get_mut(index))) {
				(Review::Continue, _) => {
					import.files = import.assets.iter().filter(|a| a.included).map(|a| a.plan.file().to_owned()).collect();
					import.step = Step::Folder;
				}
				(Review::Expand(index), _) => import.step = Step::Preview { expanded: Some(index), page: 0 },
				(Review::Collapse, _) => import.step = Step::Preview { expanded: None, page: 0 },
				(Review::Page(page), _) => import.step = Step::Preview { expanded, page },
				(Review::Include, Some(asset)) => asset.included = !asset.included,
				(Review::Level(i), Some(asset)) => asset.plan.toggle_level(i),
				(Review::Texture(i), Some(asset)) => asset.plan.cycle_texture(i),
				_ => {}
			}
			return self.ask(engine, import);
		}
		let (folder, replace) = match &import.step {
			Step::Folder => (entry.label.clone(), false),
			Step::Taken { folder, .. } if entry.kind == Kind::Replace => (folder.clone(), true),
			_ => {
				return self.ask(
					engine,
					Import {
						step: Step::Folder,
						..import
					},
				);
			}
		};
		let import = Import {
			step: Step::Adding(folder.clone()),
			..import
		};
		// `finish_import` ends the copying.
		self.preparing.import(&self.inspector, &import, &folder, replace);
		self.ask(engine, import);
	}

	/// Opens the one model or image that was added, or bakes what was. Asks about those whose files are taken, and reports the rest.
	pub(super) fn finish_import(
		&mut self,
		engine: &mut Engine<Shell>,
		import: Import,
		replaced: bool,
		results: Vec<(PathBuf, Result<FileImport, String>)>,
	) {
		let Step::Adding(folder) = import.step.clone() else {
			return;
		};
		// The palette waited for this, unless the user left it.
		let waited = (engine.ctx().layers.import())
			.is_some_and(|import| matches!(import.step, Step::Adding(_)));
		if waited {
			self.pop(engine);
		}
		let alone = results.len() == 1;
		let mut added = Vec::new();
		let (mut waiting, mut taken) = (Vec::new(), Vec::new());
		for (file, result) in results {
			match result {
				// Deleting a replaced asset's files wouldn't bring the old ones back, so none of them count as created.
				Ok(FileImport::Added { id, created, classes }) => {
					if let Some(asset) = import.assets.iter().find(|asset| asset.plan.file() == file)
						&& file.to_str().is_some()
					{
						let plan = &asset.plan;
						let levels = plan
							.levels()
							.iter()
							.filter(|(_, enabled)| *enabled)
							.map(|(name, _)| name.clone());
						let maps = plan.textures().iter().filter_map(|map| map.selected().map(str::to_owned));
						self.persistent.imports.insert(
							id.clone(),
							Origin {
								source: plan.source().to_owned(),
								primary: file,
								selected: levels.chain(maps).collect(),
							},
						);
					}
					added.push((id, if replaced { Vec::new() } else { created }, classes));
				}
				Ok(FileImport::Taken(ids)) => {
					waiting.push(file);
					taken.extend(ids);
				}
				Err(error) => toast_failure(engine, &error),
			}
		}
		if !added.is_empty() {
			self.save_persistent();
		}
		let shown = |classes: &[&str]| classes.contains(&"Mesh") || classes.contains(&"Image");
		if alone && let Some((id, created, classes)) = added.pop_if(|(.., classes)| shown(classes)) {
			if classes.contains(&"Mesh") {
				self.preparing.open_imported(&self.inspector, &id, created);
			} else {
				self.preparing.open_texture(&self.inspector, &id, Some(created));
			}
			if waited {
				// The palette grows, and `open_grown` opens the window in its place.
				let since = Instant::now();
				self.ask(
					engine,
					Import {
						files: Vec::new(),
						step: Step::Opening { id, since },
						..import
					},
				);
			} else {
				self.queue_loading(&id, false);
			}
			return;
		}
		if !added.is_empty() {
			let ids: Vec<_> = added.into_iter().map(|(id, ..)| id).collect();
			self.preparing.bake_imported(&self.inspector, ids.iter().cloned(), &folder);
			// `finish_baking_imported` closes the palette, unless it has something to ask first.
			if waited && waiting.is_empty() {
				self.ask(
					engine,
					Import {
						files: Vec::new(),
						step: Step::Baking(ids),
						..import.clone()
					},
				);
			}
		}
		// The editor may have closed while the files were read, and asking would open it again.
		if !waiting.is_empty() && engine.ctx().layers.open() {
			self.ask(
				engine,
				Import {
					files: waiting,
					step: Step::Taken { folder, taken },
					..import
				},
			);
		}
	}

	/// Says which assets `folder` gained, and which of them couldn't be baked.
	pub(super) fn finish_baking_imported(
		&mut self,
		engine: &mut Engine<Shell>,
		folder: &str,
		results: Vec<(String, Result<String, String>)>,
	) {
		let waited = engine.ctx().layers.import().is_some_and(|import| {
			matches!(&import.step, Step::Baking(ids) if ids.iter().eq(results.iter().map(|(id, _)| id)))
		});
		if waited {
			self.pop(engine);
		}
		let baked: Vec<_> = results.iter().filter(|(_, result)| result.is_ok()).map(|(id, _)| Path::new(id)).collect();
		let added = match &baked[..] {
			[] => None,
			[id] => Some(format!("Added {} to {}.", file_name(id), place(folder))),
			ids => {
				let names: Vec<_> = ids.iter().map(|id| file_name(id)).collect();
				Some(format!("Added {} files to {}: {}.", ids.len(), place(folder), names.join(", ")))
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
	}

	/// Opens the palette on the step `import` is at in the main window, in place of whatever took its input.
	fn ask(&mut self, engine: &mut Engine<Shell>, import: Import) {
		while matches!(
			engine.ctx().layers.top(),
			Some(Layer::Palette(_) | Layer::Setting(_) | Layer::Typing | Layer::Carry(_))
		) {
			self.pop(engine);
		}
		self.open_palette(engine, None, Scope::Import(import));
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

/// What the user can answer at the step `import` is at.
pub(super) fn choices(import: &Import) -> Vec<Entry> {
	match &import.step {
		Step::Preview { expanded, page } => preview(import, *expanded, *page),
		Step::Folder => (import.folders.iter())
			.map(|folder| Entry::new(folder.clone(), Kind::Folder))
			.collect(),
		// The answer that loses nothing comes first, so Enter alone replaces no file.
		Step::Taken { .. } => vec![
			Entry::new("Pick another folder", Kind::OtherFolder),
			Entry {
				detail: "Can't be undone".to_owned(),
				..Entry::new("Replace", Kind::Replace)
			},
		],
		_ => Vec::new(),
	}
}

/// What the palette says while it reads the dropped `files`.
pub(super) fn reading(files: &[PathBuf]) -> Loading {
	Loading {
		title: format!("Reading {}", what(files)),
		detail: String::new(),
		busy: true,
	}
}

/// What the palette says while it copies `files` into `folder`.
pub(super) fn adding(files: &[PathBuf], folder: &str) -> Loading {
	Loading {
		title: format!("Adding {}", what(files)),
		detail: format!("Copying to {}", place(folder)),
		busy: true,
	}
}

/// What the palette says while the added assets `ids` bake.
pub(super) fn baking(ids: &[String]) -> Loading {
	match ids {
		[id] => Loading::baking(id),
		_ => Loading::baking(&format!("{} files", ids.len())),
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

/// What the palette's field says before anything is typed, while it asks where `files` go.
pub(super) fn folder_prompt(files: &[PathBuf]) -> String {
	let them = if files.len() == 1 { "goes" } else { "go" };
	format!("Find the folder {} {them} in, or type a new one", what(files))
}

/// What the palette's field says before anything is typed, while it asks about the assets `taken` in `folder`.
pub(super) fn taken_prompt(taken: &[String], folder: &str) -> String {
	match taken {
		[id] => format!("{id} already exists"),
		_ => format!("{} files already exist in {}", taken.len(), place(folder)),
	}
}

/// What the palette says over `files`, those among the dragged ones the project takes.
pub(super) fn dropping(files: &[PathBuf]) -> Dropping {
	if files.is_empty() {
		return Dropping {
			title: "Can't add this file type".to_owned(),
			detail: "Use a model, image, video, sound, or font".to_owned(),
			taken: false,
		};
	}
	Dropping {
		title: format!("Drop to add {}", what(files)),
		detail: "Then choose a folder".to_owned(),
		taken: true,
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
		FontAssetHandler, GLTFAssetHandler, ImageAssetHandler, WAVAssetHandler,
	};
	use resource_management::formats::bemx;
	use resource_management::resource::storage_backend::MemoryStorageBackend;
	use resource_management::shader::generator::ShaderGenerationSettings;
	use resource_management::shader::program::{AssembledArm, MaterialParameter, ProgramGenerator, ProgramModules};

	use super::*;
	use crate::configuration::Configuration;
	use crate::core::messaging::message_bus::MessageBus;
	use crate::core::metrics::Metrics;
	use crate::editor::tests::editor_at;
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
			let inspector = EntityHandle::from(DefaultInspector::new(
				crate::core::standalone::channel(),
				Configuration::new(),
				bus.new_scope(name),
				Arc::new(Metrics::new()),
			));
			let store = ResourceManager::hosted(MemoryStorageBackend::new());
			store.install_assets(FileStorageBackend::new(directory.join("assets")), |assets| {
				assets.set_program_generator("World", EmptyShader);
				assets.add_asset_handler(GLTFAssetHandler::default());
				assets.add_asset_handler(ImageAssetHandler);
				assets.add_asset_handler(WAVAssetHandler);
				assets.add_asset_handler(FontAssetHandler);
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
			self.events.send(HostEvent::Files(event)).unwrap();
			self.settle();
		}

		/// Drops `file` on the window and picks `folder` for it.
		pub(in crate::editor) fn drop_into(&mut self, file: &Path, folder: &str) {
			self.files(FileEvents::Dropped(vec![file.to_owned()]));
			if self
				.runtime
				.ui
				.engine
				.ctx()
				.layers
				.import()
				.is_some_and(|i| matches!(i.step, Step::Preview { .. }))
			{
				self.pick("Choose folder");
			}
			self.pick(folder);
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
				.unwrap_or_else(|| panic!("the palette doesn't list '{label}'"))
				.clone();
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
			// The window's last frame reached the screen, so it draws the next one.
			self.events.send(HostEvent::UiAdopted { window: Some(window) }).unwrap();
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
	fn a_dropped_model_asks_for_a_folder_then_opens() {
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
		assert_eq!(project.listed(), ["Choose folder", "kit.gltf"]);
		project.pick("Choose folder");
		assert_eq!(project.listed(), ["/", "props/"]);
		assert_eq!(
			project.asset("props/kit.gltf"),
			None,
			"nothing is copied before a folder is picked"
		);
		project.pick("props/");
		assert!(project.asset("props/kit.gltf").is_some());
		assert_eq!(project.asset("props/notes.txt").as_deref(), Some(""));
		assert_eq!(project.windows(), ["props/kit.gltf"], "{:?}", project.toasts());
	}

	#[test]
	fn importing_from_the_palette_asks_for_one_of_the_files_the_project_takes() {
		let mut project = Project::new("picker");
		let state = &mut project.runtime.state;
		state.open_palette(&mut project.runtime.ui.engine, None, Scope::All);
		project.settle();
		let palette = project.runtime.ui.engine.ctx_mut().layers.palette_mut().expect("the palette is open");
		for character in "import assets".chars() {
			palette.edit_search(TextEdit::Inserted(character));
		}
		project.pick("Import asset from disk");
		assert!(project.runtime.ui.engine.ctx().layers.palette().is_none());

		let asked = (project.toggle)(&mut project.runtime);
		let asked = asked.iter().find_map(|command| match command {
			OverlayCommand::PickFile { extensions } => Some(extensions),
			_ => None,
		});
		let extensions = asked.expect("the system's file dialog is asked for");
		assert!(extensions.contains(&"gltf") && extensions.contains(&"png"), "{extensions:?}");
		assert!(!extensions.contains(&"txt"), "{extensions:?}");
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
	fn leaving_the_palette_while_it_reads_adds_nothing() {
		let mut project = Project::new("left");
		let file = project.export("kit.gltf", &model(&["Chair"]));
		project.events.send(HostEvent::Files(FileEvents::Dropped(vec![file]))).unwrap();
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
	fn a_model_whose_file_is_taken_is_replaced_only_when_picked() {
		let mut project = Project::new("replace");
		let (first, second) = (model(&["Chair"]), model(&["Chair", "Table"]));
		let file = project.export("kit.gltf", &first);
		project.drop_into(&file, "props/");

		project.export("kit.gltf", &second);
		project.drop_into(&file, "props/");
		assert_eq!(
			project.listed(),
			["Pick another folder", "Replace"],
			"Enter alone replaces nothing"
		);
		assert_eq!(project.asset("props/kit.gltf"), Some(first));

		project.pick("Pick another folder");
		project.pick("/");
		assert_eq!(project.asset("kit.gltf"), Some(second.clone()));

		project.drop_into(&file, "props/");
		project.pick("Replace");
		assert_eq!(project.asset("props/kit.gltf"), Some(second));
	}

	#[test]
	fn review_starts_compact_and_imports_only_the_selected_files() {
		let mut project = Project::new("review");
		let first = project.export("Rock.gltf", model(&["Rock"]));
		let other = project.export("Tree.gltf", model(&["Tree"]));
		project.export("Rock_Normal_2K.png", PIXEL);
		project.export("Rock_Normal_4K.png", PIXEL);
		project.files(FileEvents::Dropped(vec![first, other]));
		assert_eq!(project.listed(), ["Choose folder", "Rock.gltf", "Tree.gltf"]);
		let palette = project.runtime.ui.engine.ctx().layers.palette().unwrap();
		assert_eq!(palette.results[1].detail, "1 LOD · 2 textures");
		project.pick("Tree.gltf");
		project.pick("Exclude asset");
		project.pick("Tree.gltf");
		project.pick("Rock.gltf");
		assert!(project.listed().iter().any(|row| row == "Normal"));
		project.pick("Normal");
		project.pick("Normal");
		project.pick("Rock.gltf");
		assert_eq!(project.listed(), ["Choose folder", "Rock.gltf", "Tree.gltf"]);
		project.pick("Choose folder");
		assert!(project.asset("Rock.gltf").is_none());
		project.pick("/");
		assert_eq!(project.windows(), ["Rock.gltf"]);
		assert!(project.directory.join("assets/Rock_Normal_4K.png").exists());
		assert!(!project.directory.join("assets/Rock_Normal_2K.png").exists());
		assert!(project.asset("Tree.gltf").is_none());
	}

	#[test]
	fn a_folder_and_one_of_its_models_add_each_asset_once() {
		let mut project = Project::new("folder_and_model");
		let first = project.export("a.gltf", model(&["A"]));
		project.export("b.gltf", model(&["B"]));
		project.export("preview.png", PIXEL);
		project.files(FileEvents::Dropped(vec![first.parent().unwrap().to_owned(), first]));
		project.pick("Choose folder");
		project.pick("/");
		assert!(project.asset("a.gltf").is_some() && project.asset("b.gltf").is_some());
		assert_eq!(project.toasts(), ["Added 2 files to the asset folder: a.gltf, b.gltf. "]);
	}

	#[test]
	fn several_dropped_models_are_all_added_without_opening_a_window_each() {
		let mut project = Project::new("several");
		let files = ["a.gltf", "b.gltf"].map(|name| project.export(name, &model(&[name])));
		project.files(FileEvents::Dropped(files.to_vec()));
		project.pick("Choose folder");
		project.pick("/");
		assert!(project.asset("a.gltf").is_some() && project.asset("b.gltf").is_some());
		assert!(project.windows().is_empty());
		assert_eq!(project.toasts(), ["Added 2 files to the asset folder: a.gltf, b.gltf. "]);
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
		let palette = project.runtime.ui.engine.ctx().layers.palette().expect("the palette asks for a folder");
		let entry = palette.results.iter().find(|entry| entry.label == "props/").unwrap().clone();
		project.runtime.state.pick_entry(&mut project.runtime.ui.engine, &entry);
		let deadline = Instant::now() + Duration::from_secs(60);
		while project.runtime.state.preparing.has_pending() {
			assert!(Instant::now() < deadline, "the editor still waits for an answer");
			let loading = project.runtime.ui.engine.ctx().layers.loading();
			assert!(loading.is_some_and(|loading| loading.busy && loading.title.contains("step.wav")));
			project.runtime.step();
		}
		assert_eq!(project.toasts(), ["Added step.wav to props/. "]);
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
		assert_eq!(project.listed(), ["Choose folder", "kit.gltf"]);
		project.pick("kit.gltf");
		assert_eq!(project.listed(), ["Choose folder", "kit.gltf", "Oak", "kit_Albedo.png"]);
		let palette = project.runtime.ui.engine.ctx().layers.palette().unwrap();
		assert_eq!(palette.results[3].detail, "Required");
		project.pick("Choose folder");
		project.pick("props/");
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
		project.pick("Replace");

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
