//! Adding models dropped on the main window: what the drop zone says, the folder and replace questions, and what opens
//! once the files are in the project.
//!
//! The copying is [`DefaultInspector::import_model_async`]'s, and [`super::preparing`] waits for it, so a drop never
//! blocks the editor.

use std::path::{Path, PathBuf};

use resource_management::asset::import::{IMPORTED_EXTENSIONS, ModelImport};

use super::shell::Dropping;
use super::views::palette::Scope;
use super::*;
use crate::ghi::platform::window::FileEvents;

impl EditorState {
	/// Follows files dragged over the main window: the zone shows until they leave or are dropped, and a drop asks which
	/// folder the models among them go in.
	pub(super) fn follow_files(&mut self, engine: &mut Engine<Shell>, event: FileEvents) {
		let open = engine.ctx().layers.open();
		engine.ctx_mut().dropping = match &event {
			FileEvents::Entered(files) if open => Some(dropping(&models(files))),
			_ => None,
		};
		let FileEvents::Dropped(files) = event else {
			return;
		};
		// The window takes no files while the editor is closed, but one dropped as it closes may still arrive.
		if !open {
			return;
		}
		let models = models(&files);
		if models.is_empty() {
			toast_failure(
				engine,
				"Nothing was added. The most likely cause is a file that isn't a glTF model. Export the model as `.glb` or `.gltf`, then drop it again.",
			);
		} else {
			self.ask(engine, Scope::Import(models));
		}
	}

	/// Starts copying `files` into `folder`; [`Self::finish_import`] ends it.
	pub(super) fn import(&mut self, files: &[PathBuf], folder: &str, replace: bool) {
		self.preparing.import(&self.inspector, files, folder, replace);
	}

	/// Opens the one model that was added, or bakes several. Asks about those whose files are taken, and reports the rest.
	pub(super) fn finish_import(
		&mut self,
		engine: &mut Engine<Shell>,
		folder: &str,
		replaced: bool,
		results: Vec<(PathBuf, Result<ModelImport, String>)>,
	) {
		let alone = results.len() == 1;
		let mut added = Vec::new();
		let (mut waiting, mut taken) = (Vec::new(), Vec::new());
		for (file, result) in results {
			match result {
				// Deleting a replaced model's files wouldn't bring the old ones back, so none of them count as created.
				Ok(ModelImport::Added { id, created }) => added.push((id, if replaced { Vec::new() } else { created })),
				Ok(ModelImport::Taken(ids)) => {
					waiting.push(file);
					taken.extend(ids);
				}
				Err(error) => toast_failure(engine, &error),
			}
		}
		if alone && let Some((id, created)) = added.pop() {
			self.preparing.open_imported(&self.inspector, &id, created);
		} else if !added.is_empty() {
			let ids = added.into_iter().map(|(id, _)| id);
			self.preparing.bake_imported(&self.inspector, ids, folder);
		}
		// The editor may have closed while the files were read, and asking would open it again.
		if !waiting.is_empty() && engine.ctx().layers.open() {
			self.ask(
				engine,
				Scope::Replace {
					files: waiting,
					folder: folder.to_owned(),
					taken,
				},
			);
		}
	}

	/// Says which models `folder` gained, and which of them couldn't be baked.
	pub(super) fn finish_baking_imported(
		&mut self,
		engine: &mut Engine<Shell>,
		folder: &str,
		results: Vec<(String, Result<String, String>)>,
	) {
		let names: Vec<_> = results.iter().map(|(id, _)| file_name(Path::new(id))).collect();
		let count = names.len();
		engine.ctx_mut().toasts.post(
			log::Level::Info,
			&format!(
				"Added {count} {} to {}: {}.",
				if count == 1 { "model" } else { "models" },
				place(folder),
				names.join(", ")
			),
		);
		for (id, result) in &results {
			if let Err(error) = result {
				toast_failure(engine, &format!("'{id}' was added, but it couldn't be baked. {error}"));
			}
		}
	}

	/// Opens the palette on `scope` in the main window, in place of whatever took its input.
	fn ask(&mut self, engine: &mut Engine<Shell>, scope: Scope) {
		while matches!(
			engine.ctx().layers.top(),
			Some(Layer::Palette(_) | Layer::Setting(_) | Layer::Typing | Layer::Carry(_))
		) {
			self.pop(engine);
		}
		self.open_palette(engine, None, scope);
	}
}

/// What the palette's field says before anything is typed, while it asks where `files` go.
pub(super) fn folder_prompt(files: &[PathBuf]) -> String {
	let them = if files.len() == 1 { "goes" } else { "go" };
	format!("Find the folder {} {them} in, or type a new one", what(files))
}

/// What the palette's field says before anything is typed, while it asks about the assets `taken` in `folder`.
pub(super) fn taken_prompt(taken: &[String], folder: &str) -> String {
	match taken {
		[id] => format!("{id} already exists, with other contents"),
		_ => format!(
			"{} files already exist in {}, with other contents",
			taken.len(),
			place(folder)
		),
	}
}

/// The files among `files` an import takes.
fn models(files: &[PathBuf]) -> Vec<PathBuf> {
	let takes = |file: &&PathBuf| {
		file.extension()
			.and_then(|extension| extension.to_str())
			.is_some_and(|extension| IMPORTED_EXTENSIONS.iter().any(|known| known.eq_ignore_ascii_case(extension)))
	};
	files.iter().filter(takes).cloned().collect()
}

/// What the drop zone says over `models`, those among the dragged files.
fn dropping(models: &[PathBuf]) -> Dropping {
	Dropping {
		text: if models.is_empty() {
			"Only .glb and .gltf files can be added".to_owned()
		} else {
			format!("Drop to add {}", what(models))
		},
		taken: !models.is_empty(),
	}
}

/// Names `files`: the one file, or how many models they are.
fn what(files: &[PathBuf]) -> String {
	match files {
		[file] => file_name(file).into_owned(),
		_ => format!("{} models", files.len()),
	}
}

fn file_name(path: &Path) -> std::borrow::Cow<'_, str> {
	path.file_name().unwrap_or(path.as_os_str()).to_string_lossy()
}

/// Names `folder`, whose ID is `/` for the asset directory's own.
fn place(folder: &str) -> &str {
	if folder == "/" { "the asset folder" } else { folder }
}

// Baking the dropped models needs an asset directory, which only a development build reads.
#[cfg(all(test, debug_assertions))]
pub(super) mod tests {
	use std::sync::mpsc::Sender;

	use besl::parser::Node;
	use resource_management::ResourceManager;
	use resource_management::asset::FileStorageBackend;
	use resource_management::asset::handler::implementations::models::gltf::GLTFAssetHandler;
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
			});
			inspector.set_resource_manager(EntityHandle::from(store));

			let (mut runtime, events, toggle) = editor_at(&inspector, &directory.join("state/editor.json"));
			toggle(&mut runtime);
			Self {
				directory,
				runtime,
				events,
				_bus: bus,
			}
		}

		/// Writes the exported file `name` and returns its path.
		pub(in crate::editor) fn export(&self, name: &str, contents: &str) -> PathBuf {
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
		fn listed(&self) -> Vec<String> {
			let palette = self.runtime.ui.engine.ctx().layers.palette().expect("no palette is open");
			palette.results.iter().map(|entry| entry.label.clone()).collect()
		}

		/// Picks the row `label` of the open palette.
		fn pick(&mut self, label: &str) {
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
				.map(|zone| (zone.text, zone.taken))
		};

		project.files(FileEvents::Entered(vec![notes.clone()]));
		assert_eq!(
			zone(&project),
			Some(("Only .glb and .gltf files can be added".to_owned(), false))
		);
		project.files(FileEvents::Left);
		assert_eq!(zone(&project), None);
		project.files(FileEvents::Entered(vec![notes.clone(), file.clone()]));
		assert_eq!(zone(&project), Some(("Drop to add kit.gltf".to_owned(), true)));

		project.files(FileEvents::Dropped(vec![notes, file]));
		assert_eq!(zone(&project), None);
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
	fn several_dropped_models_are_all_added_without_opening_a_window_each() {
		let mut project = Project::new("several");
		let files = ["a.gltf", "b.gltf"].map(|name| project.export(name, &model(&[name])));
		project.files(FileEvents::Dropped(files.to_vec()));
		project.pick("/");
		assert!(project.asset("a.gltf").is_some() && project.asset("b.gltf").is_some());
		assert!(project.windows().is_empty());
		assert_eq!(project.toasts(), ["Added 2 models to the asset folder: a.gltf, b.gltf. "]);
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
		let saved = |project: &Project| -> serde_json::Value {
			serde_json::from_str(&project.asset("props/kit.gltf.bead").expect("the settings are saved")).unwrap()
		};
		assert_eq!(saved(&project), serde_json::json!({ "lods": { "max_levels": 3 } }));
		let max_levels = |project: &mut Project| project.model().source.settings["lods"]["max_levels"].clone();
		assert_eq!(max_levels(&mut project), 3);
		assert!(!project.model().baking);

		// A value the bake would refuse isn't saved, and the window says why.
		project.set(&["lods", "max_levels"], Some(99.into()));
		assert_eq!(saved(&project), serde_json::json!({ "lods": { "max_levels": 3 } }));
		assert_eq!(max_levels(&mut project), 3);
		let toasts = toasts(project.window());
		assert!(toasts[0].contains("`lods.max_levels`"), "{toasts:?}");

		project.set(&["lods", "max_levels"], None);
		assert_eq!(saved(&project), serde_json::json!({}));
		assert_eq!(max_levels(&mut project), 8, "the default is back");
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
		project.settle();
		let saved: serde_json::Value = serde_json::from_str(&project.asset("kit.gltf.bead").unwrap()).unwrap();
		assert_eq!(saved, serde_json::json!({ "lods": { "max_levels": 4, "lock_borders": true } }));
	}

	#[test]
	fn removing_an_import_deletes_only_what_it_created() {
		let mut project = Project::new("remove");
		let file = project.export("kit.gltf", &model(&["Chair"]));
		project.drop_into(&file, "props/");
		project.set(&["lods", "enabled"], Some(false.into()));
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
		project.drop_into(&file, "props/");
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
