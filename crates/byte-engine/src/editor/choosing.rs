//! Choosing what the palette offers: picking and remembering entries, settings, and opening the variants, meshes, and
//! textures they name.

use resource_management::resources::geometry::mesh::Mesh;

use super::*;

impl Editor {
	/// Answers Enter, or a click, on the palette's `entry`: opens a setting's value over the palette to type a new one,
	/// or closes the palette and [`Self::choose`]s the entry.
	pub(super) fn pick_entry(&mut self, app: &mut GraphicsApplication, entry: &views::palette::Entry) {
		self.remember(entry);
		let layers = &mut self.engine.ctx_mut().layers;
		if let Some(setting) = views::palette::Setting::new(entry) {
			layers.push(Layer::Setting(setting));
			return;
		}
		// The palette gives way to what it opens.
		let palette = match layers.pop() {
			Some(Layer::Palette(palette)) => Some(palette.scope),
			_ => None,
		};
		// The textures palette answers the parameter that opened it.
		if let Some(views::palette::Scope::Textures(parameter)) = palette {
			self.engine.ctx_mut().variant_edit = Some((parameter, serde_json::Value::String(entry.label.clone())));
			return;
		}
		if let Some(views::palette::Scope::Folders(what)) = &palette {
			// A new material opens its graph on the canvas, to build its surface, and a new variant opens to change its
			// parameters.
			if let Some(next) = create::create(app, &entry.label, what) {
				self.choose(app, &next, false);
			}
			return;
		}
		self.choose(app, entry, false);
	}

	/// Opens the palette on `scope` over what's open, which offers new variants of the open graph's materials.
	pub(super) fn open_palette(&mut self, app: &GraphicsApplication, scope: views::palette::Scope) {
		// The editor lists the waypoints itself, from the scene or the gym; the inspector lists everything else.
		let entries = match scope {
			views::palette::Scope::Waypoints => (self.waypoints().into_iter().enumerate())
				.map(|(index, (name, _))| views::palette::Entry::new(name, views::palette::Kind::Waypoint(index)))
				.collect(),
			// An entity without a name goes by its type, as its row in the scene list does.
			views::palette::Scope::Entities => (self.engine.ctx().scene.iter())
				.map(|entity| views::palette::Entry {
					detail: entity.kind.clone(),
					..views::palette::Entry::new(
						if entity.name.is_empty() { &entity.kind } else { &entity.name },
						views::palette::Kind::Entity(entity.handle),
					)
				})
				.collect(),
			_ => {
				let layers = &self.engine.ctx().layers;
				let mut entries = palette_entries(app, &scope, layers.graph().map(|graph| graph.id.as_str()));
				// Only the window that shows the scene has a main screen to go back to.
				if scope == views::palette::Scope::All && matches!(layers.top(), Some(Layer::Scene)) {
					entries.push(views::palette::Entry::new("Main screen", views::palette::Kind::MainScreen));
				}
				entries
			}
		};
		// A thumbnail read before may be stale, since its source can change while the editor runs.
		self.thumbnails.refresh();
		self.engine
			.ctx_mut()
			.layers
			.push(Layer::Palette(views::palette::State::new(scope, entries, &self.recent)));
	}

	/// Puts `entry` first among what the palette was used for.
	pub(super) fn remember(&mut self, entry: &views::palette::Entry) {
		// Every scope shares the list, so it keeps enough that one scope's use doesn't push out another's.
		const KEPT: usize = 32;
		self.recent
			.retain(|(label, kind)| !(*label == entry.label && *kind == entry.kind));
		self.recent.insert(0, (entry.label.clone(), entry.kind));
		self.recent.truncate(KEPT);
	}

	/// Sets the setting being typed to the picked or typed value, and closes it with the palette that found it.
	pub(super) fn set_setting(&mut self, app: &GraphicsApplication) {
		let layers = &mut self.engine.ctx_mut().layers;
		let Some(setting) = layers.setting_mut() else {
			return;
		};
		let (name, value) = setting.take_choice();
		layers.close(|layer| matches!(layer, Layer::Palette(_)));
		let event = app.inspector().update_configuration(&name, value);
		self.settings.push((event.id(), name));
	}

	/// Toasts each setting the palette changed that its system refused, with the system's reason, and forgets those
	/// it answered.
	pub(super) fn report_settings(&mut self, app: &GraphicsApplication) {
		self.settings.retain(
			|(id, name)| match app.inspector().configuration_event(*id).map(|event| event.state().clone()) {
				Some(ConfigurationUpdateState::Pending) => true,
				Some(ConfigurationUpdateState::NotSet { reason }) => {
					// The toast names the setting, as some systems' reasons don't; a reason that does opens with the same
					// sentence, which would show twice.
					let lead = format!("`{name}` was not set. ");
					let cause = reason.strip_prefix(lead.as_str()).unwrap_or(&reason);
					log::warn!("{lead}{cause}");
					false
				}
				Some(ConfigurationUpdateState::Set { .. }) | None => false,
			},
		);
	}

	/// Acts on the palette's `entry`: adds a node of its kind to the open graph, opens a material graph on the canvas
	/// or a texture in the preview panel, or carries what it places, `held` when dragged out of the palette.
	pub(super) fn choose(&mut self, app: &mut GraphicsApplication, entry: &views::palette::Entry, held: bool) {
		let id = entry.label.as_str();
		if entry.kind.shows_scene() {
			self.engine.ctx_mut().layers.close(|layer| matches!(layer, Layer::Home));
		}
		match entry.kind {
			views::palette::Kind::Node => {
				if let Some(graph) = self.engine.ctx_mut().layers.graph_mut()
					&& let Some(kind) = resource_management::formats::bemx::kinds::kind(id)
				{
					graph.add(kind);
				}
				return;
			}
			views::palette::Kind::Graph => {}
			views::palette::Kind::Texture => {
				self.open_texture(app, id);
				return;
			}
			views::palette::Kind::Variant => {
				self.open_variant(app, id);
				return;
			}
			views::palette::Kind::MeshPreview => {
				self.open_mesh(app, id);
				return;
			}
			// A command's palette gives way to one on what it asks for next: the folder what it creates goes in, or
			// the material a variant specializes.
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
				return self.open_palette(app, scope);
			}
			views::palette::Kind::MainScreen => return self.engine.ctx_mut().layers.push(Layer::Home),
			views::palette::Kind::BrowseGym => return self.open_palette(app, views::palette::Scope::Gyms),
			views::palette::Kind::Gym => return self.open_gym(app, id),
			views::palette::Kind::Waypoint(index) => return self.go_to(app, index),
			views::palette::Kind::SaveWaypoint => return self.save_waypoint(app),
			views::palette::Kind::Entity(entity) => return self.look_at(app, entity),
			// Only the folders palette lists folders, which picking an entry answers.
			views::palette::Kind::Folder => return,
			_ => {
				self.spawn_carry(app, entry, held);
				return;
			}
		}
		let opened = app.inspector().read_source_asset(id).and_then(|bytes| {
			let text = String::from_utf8(bytes).map_err(|_| {
				format!(
					"'{id}' isn't text. The most likely cause is a binary file named as a graph. Open a `.bemx` file saved as UTF-8 text."
				)
			})?;
			views::graph::Graph::open(id, &text)
		});
		match opened {
			Ok(graph) => self.open_resource(app, id, Layer::Graph(graph), None),
			Err(error) => log::warn!("The editor couldn't open the material graph. {error}"),
		}
	}

	/// Writes the setting the texture's properties panel changed to the texture's sidecar, and reads back what the
	/// texture now bakes with, for the panel to show.
	pub(super) fn edit_texture(&mut self, app: &GraphicsApplication) {
		if self.engine.ctx().texture_edit.is_none() {
			return;
		}
		let shell = self.engine.ctx_mut();
		let Some(setting) = shell.texture_edit.take() else {
			return;
		};
		let Some(texture) = shell.layers.texture_mut() else {
			return;
		};
		let inspector = app.inspector();
		match inspector
			.set_image_setting(&texture.id, setting)
			.and_then(|()| inspector.image_settings(&texture.id))
		{
			Ok(settings) => texture.settings = Some(settings),
			Err(error) => log::warn!("The editor couldn't change the settings of '{}'. {error}", texture.id),
		}
	}

	/// Opens the material variant `id` in a window of its own, with its parent's parameters and the values it gives
	/// them.
	pub(super) fn open_variant(&mut self, app: &mut GraphicsApplication, id: &str) {
		let opened = create::read_material(app, id)
			.and_then(|source| views::variant::Variant::open(id, source, |parent| create::read_material(app, parent)));
		match opened {
			Ok(variant) => self.open_resource(app, id, Layer::Variant(variant), Some(views::preview::Subject::Material(id))),
			Err(error) => log::warn!("The editor couldn't open the variant. {error}"),
		}
	}

	/// Writes the parameter the variant window changed to the variant's file, which the game then bakes again.
	pub(super) fn edit_variant(&mut self, app: &GraphicsApplication) {
		if self.engine.ctx().variant_edit.is_none() {
			return;
		}
		let shell = self.engine.ctx_mut();
		let Some((name, value)) = shell.variant_edit.take() else {
			return;
		};
		let Some(variant) = shell.layers.variant_mut() else {
			return;
		};
		let source = variant.set(&name, value);
		if let Err(error) = app.inspector().write_source_asset(&variant.id, &source) {
			log::warn!("The editor couldn't save '{}'. {error}", variant.id);
		}
	}

	/// Opens the mesh `id` in a window of its own once it's read, which bakes it first when it's missing or stale.
	pub(super) fn open_mesh(&mut self, app: &GraphicsApplication, id: &str) {
		if !self.resources.iter().any(|resource| resource.asset == id) {
			self.preparing.open_mesh(app.inspector(), id);
		}
	}

	/// Shows the read mesh `id` in a window of its own, on the stage, framed by the box that holds it.
	pub(super) fn show_mesh(&mut self, app: &mut GraphicsApplication, id: &str, read: Result<Mesh, String>) {
		let mesh = read.and_then(|resource| {
			let bounds = resource.bounding_box().ok_or_else(|| {
				"It has no primitives. The most likely cause is a model without geometry. Bake it again from a model that has some.".to_owned()
			})?;
			Ok(views::layers::Mesh { id: id.to_owned(), bounds, resource })
		});
		match mesh {
			Ok(mesh) => {
				let bounds = mesh.bounds;
				self.open_resource(app, id, Layer::Mesh(mesh), Some(views::preview::Subject::Mesh(id, bounds)));
			}
			Err(error) => self.toast_failure(&format!("The editor couldn't preview '{id}'. {error}")),
		}
	}

	/// Opens the texture source image `id` in the preview panel, in place of any texture it showed.
	///
	/// The image decodes on this thread, which holds the frame for as long as a large image takes to decode; it's
	/// what a click asked for, once.
	pub(super) fn open_texture(&mut self, app: &mut GraphicsApplication, id: &str) {
		// The panel never shows a texture larger than this, so a larger one is scaled down before it's uploaded.
		const LONGEST: u32 = 1024;
		let preview = app
			.inspector()
			.read_source_asset(id)
			.and_then(|bytes| resource_management::processing::processors::preview_rgba8(&bytes, LONGEST));
		match preview {
			Ok(preview) => {
				// The panel shows the picture even when the settings can't be read, as from a malformed sidecar.
				let settings = app
					.inspector()
					.image_settings(id)
					.inspect_err(|error| log::warn!("The editor couldn't show the settings of '{id}'. {error}"))
					.ok();
				let texture = views::layers::Texture {
					id: id.to_owned(),
					preview,
					settings,
				};
				self.open_resource(app, id, Layer::Texture(texture), None);
			}
			Err(error) => log::warn!("The editor couldn't preview '{id}'. {error}"),
		}
	}
}
