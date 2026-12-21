//! Prepares the assets the palette's picks need, off the frame.
//!
//! Reading an asset can bake it, and baking can take as long as its source does, so each pick reads its asset on a
//! thread of its own while the editor keeps drawing. The editor starts a pick with [`Preparing`], and each frame
//! [`Editor::adopt_prepared`] does what the picks that finished wait for.

use std::thread::JoinHandle;

use resource_management::resources::geometry::mesh::Mesh;

use super::*;
use crate::core::EntityHandle;
use crate::gameplay::level::Loaded;
use crate::inspector::DefaultInspector;

/// What a thread reads for a pick, or why it couldn't.
type Reading<T> = JoinHandle<Result<T, String>>;

/// The `Pick` enum is what the editor does with a picked asset once it's read.
enum Pick {
	/// Opens the mesh in a window of its own.
	OpenMesh(Reading<Mesh>),
	/// Keeps the level at `root`, whose one entity draws the asset, or removes it when the asset turns out not to be a
	/// mesh. The thread reads the asset's class.
	PlaceMesh { reading: Reading<String>, root: Handle },
	/// Spawns the prefab at `at`, once it's placed; until then the pointer carries it.
	PlacePrefab { reading: Reading<Loaded>, at: Option<Point> },
}

impl Pick {
	fn finished(&self) -> bool {
		match self {
			Self::OpenMesh(reading) => reading.is_finished(),
			Self::PlaceMesh { reading, .. } => reading.is_finished(),
			Self::PlacePrefab { reading, .. } => reading.is_finished(),
		}
	}
}

/// The `Preparing` struct lets the editor act on a picked asset without holding the frame until it's read or baked: it
/// owns the picks still being read, and the threads that read them.
#[derive(Default)]
pub(super) struct Preparing {
	/// Each pick with its asset's ID, oldest first.
	picks: Vec<(String, Pick)>,
}

impl Preparing {
	/// Starts reading the mesh `id` to open it, unless it's already on its way.
	pub(super) fn open_mesh(&mut self, inspector: &EntityHandle<DefaultInspector>, id: &str) {
		if self.picks.iter().any(|(of, pick)| of == id && matches!(pick, Pick::OpenMesh(_))) {
			return;
		}
		if let Some(reading) = read(inspector, id, |inspector, id| inspector.mesh(id)) {
			self.picks.push((id.to_owned(), Pick::OpenMesh(reading)));
		}
	}

	/// Starts baking the asset `id`, which the level at `root` already draws, to learn whether it's a mesh.
	pub(super) fn place_mesh(&mut self, inspector: &EntityHandle<DefaultInspector>, id: &str, root: Handle) {
		if let Some(reading) = read(inspector, id, |inspector, id| inspector.class(id)) {
			self.picks.push((id.to_owned(), Pick::PlaceMesh { reading, root }));
		}
	}

	/// Starts loading the prefab `id`, which the pointer carries. Next, say where it goes with [`Self::put_prefab`].
	pub(super) fn place_prefab(&mut self, inspector: &EntityHandle<DefaultInspector>, id: &str) {
		if let Some(reading) = read(inspector, id, |inspector, id| inspector.load_level(id)) {
			self.picks.push((id.to_owned(), Pick::PlacePrefab { reading, at: None }));
		}
	}

	/// Places the carried prefab `id` at `position`, where it spawns once it's loaded.
	pub(super) fn put_prefab(&mut self, id: &str, position: Point) {
		// The newest is the one being carried; an older one still loading was dropped before it was placed.
		let carried = self.picks.iter_mut().rev().find_map(|(of, pick)| match pick {
			Pick::PlacePrefab { at: at @ None, .. } if of == id => Some(at),
			_ => None,
		});
		if let Some(at) = carried {
			*at = Some(position);
		}
	}

	/// Returns the asset the user waits for: the one picked last that still reads.
	fn awaited(&self) -> Option<&str> {
		let (id, _) = self.picks.iter().rev().find(|(_, pick)| !pick.finished())?;
		Some(id)
	}
}

impl Drop for Preparing {
	/// Waits for the threads still reading, which use the application's resource store.
	fn drop(&mut self) {
		for (_, pick) in self.picks.drain(..) {
			// The editor is gone, so what they read, and why they couldn't, no longer matters.
			match pick {
				Pick::OpenMesh(reading) => drop(reading.join()),
				Pick::PlaceMesh { reading, .. } => drop(reading.join()),
				Pick::PlacePrefab { reading, .. } => drop(reading.join()),
			}
		}
	}
}

/// Starts a thread that reads the asset `id` with `read`, or logs why it couldn't start.
fn read<T: Send + 'static>(
	inspector: &EntityHandle<DefaultInspector>,
	id: &str,
	read: impl FnOnce(&DefaultInspector, &str) -> Result<T, String> + Send + 'static,
) -> Option<Reading<T>> {
	let (inspector, asset) = (inspector.clone(), id.to_owned());
	std::thread::Builder::new()
		.name("Editor pick".to_owned())
		.spawn(move || read(&inspector, &asset))
		.inspect_err(|error| {
			log::warn!(
				"The editor couldn't start reading '{id}': {error}. The most likely cause is a system out of threads. Close other applications and pick it again."
			)
		})
		.ok()
}

/// Returns what a finished thread read, or why it couldn't.
fn result<T>(reading: Reading<T>) -> Result<T, String> {
	reading.join().unwrap_or_else(|_| {
		Err("Reading it failed. The most likely cause is a bug that the log reports as a panic. Pick it again, or report the bug.".to_owned())
	})
}

impl Editor {
	/// Does what each pick whose asset was read since the last frame waits for, and shows which one is still awaited.
	pub(super) fn adopt_prepared(&mut self, app: &mut GraphicsApplication) {
		let mut index = 0;
		while let Some((id, pick)) = self.preparing.picks.get(index) {
			let carried = matches!(pick, Pick::PlacePrefab { at: None, .. })
				&& matches!(
					self.engine.ctx().layers.top(),
					Some(Layer::Carry(interaction::carry::Carry { load: interaction::carry::Load::Prefab(of), .. })) if of == id
				);
			// A prefab still carried stays until it's placed, or until the carry is dropped.
			if !pick.finished() || carried {
				index += 1;
				continue;
			}
			let (id, pick) = self.preparing.picks.remove(index);
			match pick {
				Pick::OpenMesh(reading) => self.show_mesh(app, &id, result(reading)),
				Pick::PlaceMesh { reading, root } => {
					let cause = match result(reading) {
						Ok(class) if class == "Mesh" => continue,
						Ok(class) => format!(
							"It holds no mesh, but a resource of class `{class}`. The most likely cause is a model file exported with only an animation. Export it with its mesh, or set `default_resource = mesh` in its sidecar when it has one."
						),
						Err(error) => error,
					};
					self.toast_failure(&format!("The editor couldn't place '{id}'. {cause}"));
					self.remove_placed(app, root);
				}
				Pick::PlacePrefab { reading, at: Some(at) } => {
					let inspector = app.inspector().clone();
					let spawned = result(reading)
						.and_then(|loaded| inspector.spawn_loaded(&loaded, Transform::from_position(at), app.alley_mut()));
					match spawned {
						Ok(root) => {
							let transform = saving::transform_payload(&Transform::from_position(at));
							let source =
								serde_json::json!({ "prefab": { "resource": id }, "components": { "transform": transform } });
							self.adopt_placed(root, root, source);
							self.engine.ctx_mut().selected = Some(level_entity_handle_from_root(root, 0));
						}
						Err(error) => self.toast_failure(&format!("The editor couldn't place prefab '{id}'. {error}")),
					}
				}
				// The carry was dropped before the prefab was placed.
				Pick::PlacePrefab { at: None, .. } => {}
			}
		}

		let awaited = self.preparing.awaited().map(views::palette::entity_name);
		// The shell is written only on a change, so what follows it stays asleep.
		if awaited != self.engine.ctx().preparing.as_deref() {
			let awaited = awaited.map(str::to_owned);
			self.engine.ctx_mut().preparing = awaited;
		}
	}

	/// Says in a toast why a pick failed. The user waits for it, so it shows whatever `log.level` lets through, which a
	/// logged warning wouldn't by default.
	pub(super) fn toast_failure(&mut self, message: &str) {
		// A toast shows one line, and a bake's error gives its cause and fix on lines of their own.
		let message: Vec<_> = message.split_whitespace().collect();
		self.engine.ctx_mut().toasts.post(log::Level::Warn, &message.join(" "));
	}

	/// Removes the level at `root`, which a pick spawned, and lets go of it when the pointer still carries it.
	fn remove_placed(&mut self, app: &GraphicsApplication, root: Handle) {
		self.saving.forget(root);
		self.history.forget(level_entity_handle_from_root(root, 0));
		let shell = self.engine.ctx_mut();
		shell.layers.close(|layer| {
			matches!(
				layer,
				Layer::Carry(interaction::carry::Carry { load: interaction::carry::Load::Spawned { root: of, .. }, .. }) if *of == root
			)
		});
		if shell.selected == Some(level_entity_handle_from_root(root, 0)) {
			shell.selected = None;
		}
		if let Err(error) = app.inspector().post_message(DELETE_MESSAGE_TYPE, root, "null") {
			log::warn!("The editor couldn't remove the mesh. {error} Check that the game registers inspector messages.");
		}
	}
}
