//! Choosing what the palette offers: picking and remembering entries, settings, and opening the variants, meshes, and
//! textures they name — all driven non-blockingly through [`DefaultInspector`].

use resource_management::asset::{ModelSource, ResolvedImageSettings};
use resource_management::asset::import::ModelPart;
use resource_management::asset::rename::split_name;
use resource_management::processing::processors::Preview;
use resource_management::resources::geometry::mesh::Mesh;

use super::views::layers::Loading;
use super::*;

impl EditorState {
	/// Answers Enter, or a click, on the palette's `entry`: opens a setting's value over the palette to type a new one,
	/// asks over it whether to inspect or place a mesh found among everything, or closes the palette and
	/// [`Self::choose`]s the entry.
	pub(super) fn pick_entry(&mut self, engine: &mut Engine<Shell>, entry: &views::palette::Entry) {
		if entry.kind == views::palette::Kind::Place {
			return self.place_entry(engine, entry, false);
		}
		self.remember(entry);
		let layers = &mut engine.ctx_mut().layers;
		if let Some(setting) = views::palette::Setting::new(entry) {
			layers.push(Layer::Setting(setting));
			return;
		}
		let palette = layers.palette().map(|palette| palette.scope.clone());
		// A resource's window has no scene to place the mesh in, so there is nothing to ask.
		if entry.kind == views::palette::Kind::MeshPreview
			&& palette == Some(views::palette::Scope::All)
			&& self.active_window.is_none()
		{
			let (id, baked) = (entry.label.clone(), entry.baked);
			let choices = vec![
				views::palette::Entry::new("Inspect", views::palette::Kind::Inspect),
				views::palette::Entry::new("Place in the scene", views::palette::Kind::Place),
			];
			let asked = views::palette::State::new(views::palette::Scope::Mesh { id, baked }, choices, &[]);
			layers.push(Layer::Palette(asked));
			return;
		}
		// The palette gives way to what it opens.
		layers.close_palettes();
		match palette {
			Some(views::palette::Scope::Mesh { id, .. }) => self.open_mesh(&id),
			// The textures palette answers the parameter that opened it.
			Some(views::palette::Scope::Textures(path)) => {
				let action = import::texture_edit(engine.ctx(), path, entry.label.clone());
				engine.ctx_mut().queue(action);
			}
			Some(views::palette::Scope::Parent(_)) if engine.ctx().layers.variant().is_some() => {
				self.preparing.read_parent(&self.inspector, self.active_window, &entry.label);
			}
			Some(views::palette::Scope::Parent(path)) => {
				let edit = (path, Some(entry.label.as_str().into()));
				engine.ctx_mut().queue(shell::ShellAction::EditSetting(edit));
			}
			// The decal material palette swaps the material on all unlocked selected decal entities.
			Some(views::palette::Scope::DecalMaterial) => {
				let material = entry.label.clone();
				let edits: Vec<_> = engine
					.ctx()
					.unlocked_selected_entities()
					.filter(|entity| entity.decal.is_some())
					.map(|entity| (entity.handle, views::fields::Change::Decal(material.clone())))
					.collect();
				if !edits.is_empty() {
					engine.ctx_mut().queue(shell::ShellAction::EditEntities(edits));
				}
			}
			Some(views::palette::Scope::EntityMesh) => {
				let edits = engine
					.ctx()
					.unlocked_selected_entities()
					.filter(|entity| entity.mesh().is_some())
					.map(|entity| (entity.handle, views::fields::Change::Mesh(entry.label.clone())))
					.collect();
				engine.ctx_mut().queue(shell::ShellAction::EditEntities(edits));
			}
			Some(views::palette::Scope::Folders(what)) => {
				let folder = entry.label.clone();
				self.open_palette(engine, self.active_window, views::palette::Scope::Name { what, folder });
			}
			// Creating a new asset runs on the dedicated editor thread via the inspector's async asset worker.
			Some(views::palette::Scope::Name { what, folder }) => {
				match create::create(&self.inspector, &what, &folder, entry.name()) {
					Ok((id, next)) => {
						let created = format!("Created {id}.");
						let toasts = &mut engine.ctx_mut().toasts;
						if what == views::palette::Create::Level {
							let does = shell::ShellAction::OpenLevel { id, save: false };
							toasts.offer(
								views::toasts::Tone::Done,
								&created,
								views::toasts::Action { label: "Open", does },
							);
						} else {
							toasts.post(views::toasts::Tone::Done, &created);
						}
						if let Some(next) = next {
							self.choose(engine, &next, false);
						}
					}
					Err(error) => log::warn!("The editor couldn't create the asset. {error}"),
				}
			}
			Some(views::palette::Scope::Rename) => {
				let id = entry.label.clone();
				self.open_palette(engine, self.active_window, views::palette::Scope::NewName(id));
			}
			Some(views::palette::Scope::NewName(id)) => {
				if entry.label != id {
					self.preparing.rename(id, split_name(&entry.label).1.to_owned());
				}
			}
			Some(views::palette::Scope::Import(import)) => self.answer_import(engine, import, entry),
			_ => self.choose(engine, entry, false),
		}
	}

	/// Closes the palette and carries what its `entry` stands for into the scene, `held` when dragged out of it. Leaves
	/// the palette open when the entry can't be placed, as nothing can from a resource's window, which has no scene.
	pub(super) fn place_entry(&mut self, engine: &mut Engine<Shell>, entry: &views::palette::Entry, held: bool) {
		if self.active_window.is_some() {
			return;
		}
		let layers = &mut engine.ctx_mut().layers;
		let Some(placed) = layers.palette().and_then(|palette| palette.placed(entry)) else {
			return;
		};
		layers.close_palettes();
		self.remember(entry);
		self.choose(engine, &placed, held);
	}

	/// Opens the palette on `scope` immediately with local entries, and populates asset-backed entries asynchronously
	/// via [`DefaultInspector`] so the editor thread never blocks on directory walks or `.bema` parsing.
	pub(super) fn open_palette(
		&mut self,
		engine: &mut Engine<Shell>,
		window: Option<Handle>,
		scope: views::palette::Scope,
	) {
		let layers = &engine.ctx().layers;
		let graph = layers.graph().map(|graph| graph.id.clone());
		let include_main_screen =
			scope == views::palette::Scope::All && matches!(layers.top(), Some(Layer::Scene));

		let immediate = match &scope {
			views::palette::Scope::Waypoints => (self.waypoints(engine).into_iter().enumerate())
				.map(|(index, (name, _))| views::palette::Entry::new(name, views::palette::Kind::Waypoint(index)))
				.collect(),
			views::palette::Scope::Entities => (engine.ctx().scene.iter())
				.map(|entity| views::palette::Entry {
					detail: entity.kind.clone(),
					..views::palette::Entry::new(&entity.name, views::palette::Kind::Entity(entity.handle, entity.icon()))
				})
				.collect(),
			views::palette::Scope::Import(import) => import::choices(import),
			views::palette::Scope::Configure => self
				.inspector
				.configuration_parameters()
				.into_iter()
				.map(views::palette::Entry::setting)
				.collect(),
			_ => {
				let load = start_palette_load(&self.inspector, window, scope.clone(), graph, include_main_screen);
				self.preparing.load_palette(load);
				immediate_palette_entries(
					&self.inspector,
					&scope,
					include_main_screen,
					self.helpers_visible,
					self.helpers,
					engine.ctx().snap,
					window.is_none().then(|| engine.ctx().selection().is_some()),
				)
			}
		};

		// A thumbnail read before may be stale, since its source can change while the editor runs.
		self.thumbnails.refresh();
		engine
			.ctx_mut()
			.layers
			.push(Layer::Palette(views::palette::State::new(scope, immediate, &self.persistent.recent)));
	}

	/// Puts `entry` first among what the palette was used for, in this run and the next, unless it only answers a question
	/// about something else.
	pub(super) fn remember(&mut self, entry: &views::palette::Entry) {
		// What an import asks is about its own files, what a mesh asks is about that mesh, and a name is used once, so none
		// is a guide to the next answer.
		if matches!(
			entry.kind,
			views::palette::Kind::Import(_)
				| views::palette::Kind::Create(_)
				| views::palette::Kind::NewName
				| views::palette::Kind::Inspect
				| views::palette::Kind::Place
		) {
			return;
		}
		const KEPT: usize = 32;
		let used = views::palette::Recent::new(entry);
		let recent = &mut self.persistent.recent;
		if recent.first() == Some(&used) {
			return;
		}
		recent.retain(|other| !other.names(entry));
		recent.insert(0, used);
		recent.truncate(KEPT);
		self.save_persistent();
	}

	/// Sets the setting being typed to the picked or typed value, and closes it with the palette that found it.
	pub(super) fn set_setting(&mut self, engine: &mut Engine<Shell>) {
		let layers = &mut engine.ctx_mut().layers;
		let Some(setting) = layers.setting_mut() else {
			return;
		};
		let (name, value) = setting.take_choice();
		layers.close_palettes();
		let event = self.inspector.update_configuration(&name, value);
		self.settings.push((event.id(), name));
	}

	/// Toasts each setting the palette changed that its system refused, with the system's reason, and forgets those
	/// it answered.
	pub(super) fn report_settings(&mut self) {
		let mut changed = false;
		self.settings.retain(|(id, name)| {
			match self.inspector.configuration_event(*id).map(|event| event.state().clone()) {
				Some(ConfigurationUpdateState::Pending) => true,
				Some(ConfigurationUpdateState::NotSet { reason }) => {
					let lead = format!("`{name}` was not set. ");
					let cause = reason.strip_prefix(lead.as_str()).unwrap_or(&reason);
					log::warn!("{lead}{cause}");
					false
				}
				Some(ConfigurationUpdateState::Set { value }) => {
					self.persistent.configuration.insert(name.clone(), value);
					changed = true;
					false
				}
				None => false,
			}
		});
		if changed {
			self.save_persistent();
		}
	}

	/// Acts on the palette's `entry`: adds a node of its kind to the open graph, opens a material graph on the canvas
	/// or a texture in the preview panel, or carries what it places, `held` when dragged out of the palette.
	pub(super) fn choose(&mut self, engine: &mut Engine<Shell>, entry: &views::palette::Entry, held: bool) {
		let id = entry.label.as_str();
		if entry.kind.shows_scene() {
			engine.ctx_mut().layers.close(|layer| matches!(layer, Layer::Home));
		}
		match entry.kind {
			views::palette::Kind::Node => {
				if let Some(graph) = engine.ctx_mut().layers.graph_mut()
					&& let Some(kind) = resource_management::formats::bemx::kinds::kind(id)
				{
					graph.add(kind);
				}
			}
			views::palette::Kind::Graph => self.preparing.open_graph(&self.inspector, id),
			views::palette::Kind::Texture => self.open_texture(id),
			views::palette::Kind::Variant => self.preparing.open_variant(&self.inspector, id),
			views::palette::Kind::MeshPreview => self.open_mesh(id),
			views::palette::Kind::Reimport => self.reimport(engine, id.strip_prefix("Reimport ").unwrap_or(id)),
			views::palette::Kind::ImportAsset => self.pick_files(engine),
			views::palette::Kind::NewLevel
			| views::palette::Kind::NewMaterial
			| views::palette::Kind::NewVariant
			| views::palette::Kind::Material => {
				let scope = match entry.kind {
					views::palette::Kind::NewLevel => views::palette::Scope::Folders(views::palette::Create::Level),
					views::palette::Kind::NewMaterial => views::palette::Scope::Folders(views::palette::Create::Material),
					views::palette::Kind::NewVariant => views::palette::Scope::Materials,
					_ => views::palette::Scope::Folders(views::palette::Create::Variant(id.to_owned())),
				};
				self.open_palette(engine, self.active_window, scope);
			}
			views::palette::Kind::OpenLevel => {
				self.open_palette(engine, self.active_window, views::palette::Scope::Levels);
			}
			views::palette::Kind::Level => self.open_level(engine, id),
			views::palette::Kind::MainScreen => engine.ctx_mut().layers.push(Layer::Home),
			views::palette::Kind::BrowseGym => {
				self.open_palette(engine, self.active_window, views::palette::Scope::Gyms);
			}
			views::palette::Kind::Gym => self.open_gym(engine, id),
			views::palette::Kind::Waypoint(index) => self.go_to(engine, index),
			views::palette::Kind::SaveWaypoint { personal } => self.save_view(engine, false, personal),
			views::palette::Kind::SaveCamera => self.save_view(engine, true, false),
			views::palette::Kind::Entity(entity, _) => self.look_at(engine, entity),
			views::palette::Kind::Focus => self.focus(engine),
			views::palette::Kind::FindEntity => {
				self.open_palette(engine, self.active_window, views::palette::Scope::Entities);
			}
			views::palette::Kind::Rename => {
				self.open_palette(engine, self.active_window, views::palette::Scope::Rename);
			}
			views::palette::Kind::Helper(toggle) => self.toggle_helper(toggle),
			views::palette::Kind::TogglePause => self.toggle_pause(engine),
			views::palette::Kind::StepFrame => self.step_frame(engine),
			views::palette::Kind::ToggleSnap => self.toggle_snap(engine),
			views::palette::Kind::ToggleSnapGrid => {
				engine.ctx_mut().snap.grid = engine.ctx().snap.grid.toggled();
			}
			views::palette::Kind::Folder
			| views::palette::Kind::Create(_)
			| views::palette::Kind::NewName
			| views::palette::Kind::Import(_)
			| views::palette::Kind::Inspect
			| views::palette::Kind::Place => {}
			_ => self.spawn_carry(engine, entry, held),
		}
	}

	/// Opens a window for the mesh `id` and reads the mesh, which bakes it first when it's missing or stale. The window
	/// says so until [`EditorRuntime::show_mesh`] fills it.
	pub(super) fn open_mesh(&mut self, id: &str) {
		self.queue_loading(id, false);
		self.preparing.open_mesh(&self.inspector, id);
	}
}

impl EditorState {
	/// Opens a window for the texture `id` and reads its picture and settings. The window says so until
	/// [`EditorRuntime::show_texture`] fills it.
	fn open_texture(&mut self, id: &str) {
		self.queue_loading(id, false);
		self.preparing.open_texture(&self.inspector, id, None);
	}
}

impl EditorRuntime {
	/// Shows the read texture `id` in the window that waits for it, or says there why it can't. `created` lists the files a
	/// drop created for it, and is `None` when no drop opened it.
	pub(super) fn show_texture(
		&mut self,
		id: &str,
		created: Option<Vec<String>>,
		preview: Result<Preview, String>,
		settings: Option<ResolvedImageSettings>,
	) {
		let added = created.is_some();
		let failed = preview.is_err();
		let layer = match preview {
			Ok(preview) => Layer::Texture(views::layers::Texture {
				id: id.to_owned(),
				preview,
				settings,
				saved: settings,
				changes: Default::default(),
				created: created.unwrap_or_default(),
			}),
			Err(error) => {
				log::warn!("'{id}' couldn't be shown. {error}");
				let name = id.rsplit('/').next().unwrap_or(id);
				Layer::Loading(Loading {
					title: if added {
						format!("{name} was added, but it can't be shown")
					} else {
						format!("{name} couldn't be shown")
					},
					detail: error,
					busy: false,
				})
			}
		};
		// The window may have been asked for in this same step.
		self.open_pending_resources();
		let resource = self.resources.iter_mut().find(|resource| resource.asset == id);
		let shown = resource.is_some_and(|resource| resource.ui.engine.ctx_mut().layers.finish_loading(layer));
		if added && !failed && !shown {
			let toasts = &mut self.ui.engine.ctx_mut().toasts;
			toasts.post(views::toasts::Tone::Done, &format!("Added '{id}'."));
		}
	}

	/// Shows the read mesh `id` in the window that waits for it, on the stage, framed by the box that holds it, or says
	/// there why it can't. Without that window, which the user may have closed, the main one gets a message.
	///
	/// `model` describes what the mesh is made of, for a glTF, an FBX, or a mesh part, with the assets already made of its
	/// nodes, and `imported` lists the files a drop created for it.
	pub(super) fn show_mesh(
		&mut self,
		id: &str,
		imported: Option<Vec<String>>,
		model: Option<(ModelSource, Vec<ModelPart>)>,
		read: Result<Mesh, String>,
	) {
		let name = id.rsplit('/').next().unwrap_or(id);
		let ended = |title: String, detail: String| Loading {
			title,
			detail,
			busy: false,
		};
		let empty = model
			.as_ref()
			.filter(|(model, _)| imported.is_some() && model.nodes.iter().all(|node| node.triangles == 0));
		let mesh = if let Some((model, _)) = empty {
			let holds = match model.clips.len() {
				0 => "The file has no meshes or animations.".to_owned(),
				1 => "It has 1 animation clip and no meshes.".to_owned(),
				clips => format!("It has {clips} animation clips and no meshes."),
			};
			Err(ended(format!("{name} was added"), holds))
		} else {
			read.and_then(|resource| {
				let bounds = resource.bounding_box().ok_or_else(|| {
					"It has no primitives. The most likely cause is a model without geometry. Bake it again from a model that has some.".to_owned()
				})?;
				Ok((resource, bounds))
			})
			.map_err(|error| {
				let title = match imported {
					Some(_) => format!("{name} was added, but it couldn't be baked"),
					None => format!("{name} couldn't be shown"),
				};
				log::warn!("'{id}' couldn't be shown. {error}");
				ended(title, error)
			})
		};

		// The window may have been asked for in this same step.
		self.open_pending_resources();
		let resource = self.resources.iter_mut().find(|resource| resource.asset == id);
		match mesh {
			Ok((resource_mesh, bounds)) => {
				let added = imported.is_some();
				let mesh = Layer::Mesh(views::layers::Mesh {
					id: id.to_owned(),
					bounds,
					resource: resource_mesh,
					model: model.map(|(source, parts)| views::model::Model::new(source, parts, imported.unwrap_or_default())),
					primitive: None,
					revision: 0,
				});
				match resource {
					Some(resource) => {
						if resource.ui.engine.ctx_mut().layers.finish_loading(mesh) {
							let subject = PreviewSubject::Mesh(id.to_owned(), bounds);
							resource.opening_preview = Some(self.state.open_preview(resource.ui.engine.ctx(), subject));
						}
					}
					None if added => {
						let toasts = &mut self.ui.engine.ctx_mut().toasts;
						toasts.post(views::toasts::Tone::Done, &format!("Added '{id}'. It's ready to place."));
					}
					None => {}
				}
			}
			Err(end) => {
				let message = format!("{}. {}", end.title, end.detail);
				let shown = resource.is_some_and(|resource| resource.ui.engine.ctx_mut().layers.finish_loading(Layer::Loading(end)));
				if !shown {
					let level = if empty.is_some() { log::Level::Info } else { log::Level::Warn };
					self.ui.engine.ctx_mut().toasts.post(level, &message);
				}
			}
		}
	}
}

// Creating an asset needs an asset directory, which only a development build writes.
#[cfg(all(test, debug_assertions))]
mod tests {
	use super::views::palette::{Create, Scope};
	use crate::editor::import::tests::Project;

	/// Opens the New command for `what`, picks `props/`, types `name`, and returns what the palette then offers.
	fn name(project: &mut Project, what: Create, name: &str) -> Vec<String> {
		let engine = &mut project.runtime.ui.engine;
		project.runtime.state.open_palette(engine, None, Scope::Folders(what));
		project.settle();
		project.pick("props/");
		let palette = project.runtime.ui.engine.ctx_mut().layers.palette_mut().unwrap();
		for character in name.chars() {
			palette.edit_search(crate::ui::TextEdit::Inserted(character));
		}
		project.listed()
	}

	#[test]
	fn a_new_asset_asks_for_its_name_and_never_replaces_another() {
		let mut project = Project::new("name");
		assert_eq!(name(&mut project, Create::Level, "Cave"), ["props/Cave.level"]);
		project.pick("props/Cave.level");
		assert!(project.asset("props/Cave.level").is_some());
		assert!(project.toasts().iter().any(|toast| toast.contains("Cave.level")));

		assert_eq!(name(&mut project, Create::Level, "cave"), ["props/cave 2.level"]);
		project.pick("props/cave 2.level");
		assert!(project.asset("props/cave 2.level").is_some());

		name(&mut project, Create::Material, "Wood");
		project.pick("props/Wood.bema");
		assert!(project.asset("props/Wood.bema").unwrap().contains("props/Wood.bemx"));
		assert_eq!(project.windows(), ["props/Wood.bemx"], "the graph opens");

		name(&mut project, Create::Variant("props/Wood.bema".to_owned()), "Oak");
		project.pick("props/Oak.bema");
		assert!(project.asset("props/Oak.bema").unwrap().contains("props/Wood.bema"));
	}

	#[test]
	fn a_variant_gets_another_parent_and_opens_its_graph() {
		use crate::editor::shell::ShellAction;
		use crate::editor::views::palette::{Entry, Kind};

		let mut project = Project::new("parent");
		for (material, tint) in [("Paint", 1), ("Metal", 2)] {
			let source = format!(
				"{{ domain: 'World', graph: 'props/{material}.bemx', variables: [{{ name: 'tint', data_type: 'float', value: {tint} }}, {{ name: '{material}', data_type: 'float', value: 0 }}] }}"
			);
			let inspector = &project.runtime.state.inspector;
			inspector
				.write_source_asset(&format!("props/{material}.bema"), source)
				.unwrap();
			inspector
				.write_source_asset(
					&format!("props/{material}.bemx"),
					"{ nodes: [{ name: 'surface', node: 'surface' }] }",
				)
				.unwrap();
		}
		let source = "{ parent: 'props/Paint.bema', variables: [{ name: 'tint', value: 7 }] }";
		project
			.runtime
			.state
			.inspector
			.write_source_asset("props/Oak.bema", source)
			.unwrap();
		let variant = Entry::new("props/Oak.bema", Kind::Variant);
		let engine = &mut project.runtime.ui.engine;
		project.runtime.state.choose(engine, &variant, false);
		project.settle();
		assert_eq!(project.windows(), ["props/Oak.bema"]);

		// Picks the other material in the palette that the parent's field opens.
		let window = &mut project.runtime.resources[0];
		project.runtime.state.active_window = Some(window.window);
		let engine = &mut window.ui.engine;
		let metal = Entry::new("props/Metal.bema", Kind::Material);
		let palette = crate::editor::views::palette::State::new(Scope::Parent(Vec::new()), vec![metal.clone()], &[]);
		let layers = &mut engine.ctx_mut().layers;
		layers.push(crate::editor::views::layers::Layer::Palette(palette));
		project.runtime.state.pick_entry(engine, &metal);
		project.settle();
		let saved = project.asset("props/Oak.bema").unwrap();
		let saved = resource_management::asset::parse_json(&saved).unwrap();
		assert_eq!(
			saved,
			serde_json::json!({
				"parent": "props/Metal.bema",
				"variables": [{ "name": "tint", "value": 7 }, { "name": "Metal", "value": 0 }],
			})
		);

		let window = &mut project.runtime.resources[0].ui.engine;
		let parent = window.ctx().layers.variant().unwrap().parent.clone();
		window.ctx_mut().queue(ShellAction::Open(Entry::new(parent, Kind::Variant)));
		project.settle();
		assert_eq!(project.windows(), ["props/Oak.bema", "props/Metal.bemx"]);
	}

	#[test]
	fn a_new_level_opens_from_its_toast_in_place_of_the_scenes_and_changes_are_saved_first() {
		use crate::editor::interaction::history::{Action, Delta, Operation};
		use crate::editor::views::palette::{Entry, Kind};
		use crate::gameplay::level::level_entity_handle_from_root;
		use crate::math::Point;
		use crate::simulation::space::Transform;

		let mut project = Project::new("open-level");
		let inspector = project.runtime.state.inspector.clone();
		let old = "{ entities: [{ components: { name: 'Desk', transform: { position: [1, 0, 0] } } }] }";
		inspector.write_source_asset("props/Old.level", old).unwrap();
		let open = |project: &mut Project, id: &str| {
			let engine = &mut project.runtime.ui.engine;
			project
				.runtime
				.state
				.choose(engine, &Entry::new("Open level", Kind::OpenLevel), false);
			project.settle();
			let entry = Entry::new(id, Kind::Level);
			project.runtime.state.pick_entry(&mut project.runtime.ui.engine, &entry);
		};
		let levels = || -> Vec<String> { inspector.level_origins().into_iter().map(|(_, origin)| origin.id).collect() };

		open(&mut project, "props/Old.level");
		project.play_until("Opened props/Old.level.");
		assert_eq!(levels(), ["props/Old.level"]);

		name(&mut project, Create::Level, "Cave");
		project.pick("props/Cave.level");
		project
			.runtime
			.ui
			.engine
			.ctx_mut()
			.layers
			.push(crate::editor::views::layers::Layer::Home);
		project.take_offer("Open");
		project.play_until("Opened props/Cave.level.");
		assert!(!project.runtime.ui.engine.ctx().layers.home(), "the level's scene shows");
		assert_eq!(levels(), ["props/Cave.level"]);

		// Going back works the same way, and then a change stands in the way until it's saved.
		name(&mut project, Create::Level, "Attic");
		project.pick("props/Attic.level");
		open(&mut project, "props/Old.level");
		project.play_until("Opened props/Old.level.");
		let desk = level_entity_handle_from_root(inspector.level_origins()[0].0, 0);
		let there = Transform::from_position(Point::new(4.0, 0.0, 0.0));
		let action = Action::Transform(Delta::between(&Transform::identity(), &there));
		let engine = &mut project.runtime.ui.engine;
		project.runtime.state.edit(engine, Operation { entity: desk, action });
		open(&mut project, "props/Attic.level");
		project.play_until("Save your changes before you open props/Attic.level.");
		assert_eq!(levels(), ["props/Old.level"]);
		assert_eq!(project.asset("props/Old.level").as_deref(), Some(old));

		project.take_offer("Save and open");
		project.play_until("Opened props/Attic.level.");
		assert_eq!(levels(), ["props/Attic.level"]);
		assert_ne!(project.asset("props/Old.level").as_deref(), Some(old), "the change was saved");
	}

	#[test]
	fn a_cameras_name_is_saved_even_while_its_still_being_typed() {
		use crate::editor::interaction::bindings::Key;
		use crate::gameplay::level::level_entity_handle_from_root;

		let mut project = Project::new("name-camera");
		let inspector = project.runtime.state.inspector.clone();
		let source = "{ entities: [{ components: { camera: {}, transform: {} } }] }";
		inspector.write_source_asset("props/Shots.level", source).unwrap();
		let open = |project: &mut Project| {
			project
				.runtime
				.state
				.open_level(&mut project.runtime.ui.engine, "props/Shots.level");
			project.play_until("Opened props/Shots.level.");
			level_entity_handle_from_root(inspector.level_origins().last().unwrap().0, 0)
		};
		for (name, finish) in [("Front", true), ("Close", false)] {
			let camera = open(&mut project);
			project.runtime.ui.engine.ctx_mut().select_one(camera);
			project.interact(&[
				r#"{ "Click": { "element": ["entity", "content", "head", "title", "name", "well"] } }"#,
				&format!(r#"{{ "Type": {{ "text": "{name}" }} }}"#),
			]);
			if finish {
				project.interact(&[r#"{ "Press": { "key": "Enter" } }"#]);
			}
			project.tap(&[Key::Cmd, Key::S]);
			project.play_until("Saved props/Shots.level.");
			let saved = project.asset("props/Shots.level").unwrap();
			assert!(saved.contains(&format!("\"name\": \"{name}\"")), "{saved}");

			let camera = open(&mut project);
			let named = inspector.entities(None, Some(name));
			assert!(named.iter().any(|entity| entity.handle() == camera), "{name} comes back");
		}
	}

	#[test]
	fn a_level_that_cant_be_opened_leaves_the_scene_as_it_is() {
		let mut project = Project::new("open-broken-level");
		let inspector = project.runtime.state.inspector.clone();
		inspector.write_source_asset("props/Good.level", "{ entities: [] }").unwrap();
		inspector.write_source_asset("props/Broken.level", "{ entities: [").unwrap();
		project
			.runtime
			.state
			.open_level(&mut project.runtime.ui.engine, "props/Good.level");
		project.play_until("Opened props/Good.level.");
		project
			.runtime
			.state
			.open_level(&mut project.runtime.ui.engine, "props/Broken.level");
		project.play_until("couldn't open 'props/Broken.level'");
		let origins = inspector.level_origins();
		assert_eq!(origins.len(), 1);
		assert_eq!(origins[0].1.id, "props/Good.level");
	}
}
