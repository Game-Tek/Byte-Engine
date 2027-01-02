//! The editor's modes as a stack of layers, from the scene at the bottom to whatever was opened last on top.
//!
//! The top layer takes the keyboard and the pointer, and Escape pops it: a setting's value back to the palette that
//! found it, the palette back to what it opened over, and the scene, the last layer, closes the editor. A layer reads
//! the layers under it to decide how it behaves, as the palette offers node kinds when it opens over a material graph.
//!
//! This module holds the stack and what each layer is. The editor pushes and pops layers as it answers input, and the
//! shell draws each one from the stack.

use resource_management::asset::{ResolvedImageSettings, settings::SettingChange};

use crate::editor::gym::Gym;
use crate::editor::interaction::carry::Carry;
use crate::editor::views::changes::Changes;
use crate::editor::views::graph::Graph;
use crate::editor::views::model::Model;
use crate::editor::views::palette;
use crate::editor::views::variant::Variant;

/// The `Layer` enum is one mode the editor stacks over the game: what it shows, and what takes input while it's on
/// top.
pub(crate) enum Layer {
	/// The panels, the gizmo, and the selection: the bottom layer, which the editor opens on.
	Scene,
	/// The main screen over the scene, which starts the editor with a menu over the game drawn as text.
	Home,
	/// A material graph on its canvas, at the bottom of the layers of its own window.
	Graph(Graph),
	/// The command palette, searching what its scope finds.
	Palette(palette::State),
	/// A runtime setting's value being typed, over the palette that found the setting.
	Setting(palette::Setting),
	/// A texture shown in a preview panel, at the bottom of the layers of its own window.
	Texture(Texture),
	/// A material variant's parameters, at the bottom of the layers of its own window.
	Variant(Variant),
	/// A stored mesh on the preview stage, at the bottom of the layers of its own window.
	Mesh(Mesh),
	/// What a window that opened before its asset was ready says until it is, at the bottom of its layers.
	Loading(Loading),
	/// A mesh, prefab, or light following the pointer until a click places it.
	Carry(Carry),
	/// A level browsed in a large panel over the scene, to pick an asset to place from.
	Gym(Gym),
	/// The question what becomes of the changes a window would lose, asked over its view as the user closes it.
	Unsaved,
	/// Text being typed into a field, a property or the scene search, which answers Enter and Escape itself and keeps the
	/// keys from flying the camera.
	Typing,
}

/// The `Texture` struct is a texture the editor shows in its preview panel, decoded from its source image.
pub(crate) struct Texture {
	/// The source image's asset ID, such as `textures/brick.png`.
	pub(crate) id: String,
	/// The picture the panel shows, scaled down to fit it.
	pub(crate) preview: resource_management::processing::processors::Preview,
	/// What the texture bakes with, which its properties panel shows and changes; `None` when it couldn't be read.
	pub(crate) settings: Option<ResolvedImageSettings>,
	/// The settings as the texture's files have them, without the [`Self::changes`].
	pub(crate) saved: Option<ResolvedImageSettings>,
	pub(crate) changes: Changes,
	/// The files the drop that opened the window created, as [`Model::created`].
	pub(crate) created: Vec<String>,
}

/// The `Mesh` struct is a stored mesh the editor shows on its preview stage, with the box that frames it and the
/// description its drawers list.
pub(crate) struct Mesh {
	/// The mesh's resource ID, such as `models/chair.glb`.
	pub(crate) id: String,
	/// The box that holds the mesh, in the coordinates it was authored in.
	pub(crate) bounds: crate::math::AABB<resource_management::resources::ModelSpace>,
	/// The stored mesh without its geometry: its primitives, materials, and vertex components.
	pub(crate) resource: resource_management::resources::geometry::mesh::Mesh,
	/// What the mesh is made of and bakes with, for a glTF, an FBX, or a mesh part.
	pub(crate) model: Option<Model>,
	/// The primitive picked in its list, whose row shows its counts, by its place among the mesh's.
	pub(crate) primitive: Option<usize>,
	/// Advanced by every [`Layers::mesh_mut`], so the drawers read the mesh again only when it may have changed.
	pub(crate) revision: u64,
}

/// The `Loading` struct is what the editor says in the place an asset is about to show in: that it's on its way, or how
/// that ended when there's nothing to show.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Loading {
	pub(crate) title: String,
	pub(crate) detail: String,
	/// Whether the asset is still on its way.
	pub(crate) busy: bool,
}

impl Loading {
	/// The wait for the asset `id`, which bakes when it's missing or stale.
	pub(crate) fn baking(id: &str) -> Self {
		Self {
			title: format!("Preparing {}", id.rsplit('/').next().unwrap_or(id)),
			detail: "The first time can take a while".to_owned(),
			busy: true,
		}
	}
}

impl Texture {
	/// Adds a change to a setting and shows it. One that leaves the settings as they're saved leaves none to bake.
	pub(crate) fn edit(&mut self, (path, value): SettingChange) {
		if let (Some(resolved), Some(key), Some(value)) = (&mut self.settings, path.last(), &value) {
			let settings = &mut resolved.settings;
			let on = value.as_bool().unwrap_or(false);
			match key.as_str() {
				"mips" => settings.mips = on,
				"compression" => settings.compression = on,
				"cpu_readable" => settings.cpu_readable = on,
				"coverage" => settings.coverage = value.as_f64().map(|cutoff| cutoff as f32),
				_ => {}
			}
		}
		self.changes.add((path, value));
		// The panel only offers values the bake takes.
		self.changes.accept();
		if !self.changes.writing() && self.settings == self.saved {
			self.changes.clear();
		}
	}

	/// Goes back to the settings the texture's files have.
	pub(crate) fn undo(&mut self) {
		self.changes.clear();
		self.settings = self.saved;
	}

	/// Takes the changes that were being written as saved, now that the settings were read with them, and shows those
	/// when no other changes were made since.
	pub(crate) fn finish_writing(&mut self, saved: ResolvedImageSettings) {
		// The first change of a texture without settings of its own created its sidecar.
		if self.saved.is_some_and(|settings| !settings.sidecar) && !self.created.is_empty() {
			self.created.push(format!("{}.bead", self.id));
		}
		self.saved = Some(saved);
		self.changes.written();
		if self.changes.waiting().is_empty() {
			self.settings = self.saved;
		}
	}
}

/// The `Layers` struct is the editor's stack of layers; empty while the editor is closed.
#[derive(Default)]
pub(crate) struct Layers {
	stack: Vec<Layer>,
	/// Advanced on every push and pop, so the shell's views know to show what changed.
	pub(crate) revision: u64,
}

impl Layers {
	/// Whether the editor is open, which it is while any layer is.
	pub(crate) fn open(&self) -> bool {
		!self.stack.is_empty()
	}

	/// Whether the main screen is open, even under a palette opened from it.
	pub(crate) fn home(&self) -> bool {
		self.stack.iter().any(|layer| matches!(layer, Layer::Home))
	}

	/// Whether the scene's own tools show: the editor is open on the scene, and not on its main screen.
	pub(crate) fn editing(&self) -> bool {
		self.open() && !self.home()
	}

	/// The layer that takes input.
	pub(crate) fn top(&self) -> Option<&Layer> {
		self.stack.last()
	}

	pub(crate) fn top_mut(&mut self) -> Option<&mut Layer> {
		self.stack.last_mut()
	}

	/// Marks the layers changed after an edit inside one of them, so the shell redraws them.
	pub(crate) fn touch(&mut self) {
		self.revision += 1;
	}

	pub(crate) fn push(&mut self, layer: Layer) {
		self.stack.push(layer);
		self.revision += 1;
	}

	/// Removes the top layer and returns it, so the caller can undo what it left in the game.
	pub(crate) fn pop(&mut self) -> Option<Layer> {
		self.revision += 1;
		self.stack.pop()
	}

	/// Removes the topmost layer that `is` matches and every layer over it, as closing a graph's canvas closes the
	/// palette open over it.
	pub(crate) fn close(&mut self, is: impl Fn(&Layer) -> bool) {
		if let Some(index) = self.stack.iter().rposition(is) {
			self.stack.truncate(index);
			self.revision += 1;
		}
	}

	/// Takes out the layer of a field that stopped taking text, whatever opened over it since.
	pub(crate) fn stop_typing(&mut self) {
		self.stack.retain(|layer| !matches!(layer, Layer::Typing));
		self.revision += 1;
	}

	/// The changes that wait in the window of a texture or a model, and the asset's ID.
	pub(crate) fn changes(&self) -> Option<(&str, &Changes)> {
		match (self.texture(), self.mesh()) {
			(Some(texture), _) => Some((&texture.id, &texture.changes)),
			(None, Some(mesh)) => Some((&mesh.id, &mesh.model.as_ref()?.changes)),
			(None, None) => None,
		}
	}

	pub(crate) fn changes_mut(&mut self) -> Option<&mut Changes> {
		if self.texture().is_some() {
			return self.texture_mut().map(|texture| &mut texture.changes);
		}
		self.mesh_mut()?.model.as_mut().map(|model| &mut model.changes)
	}

	/// Whether closing the window would lose changes: settings that weren't baked, or a graph that wasn't saved.
	pub(crate) fn unsaved(&self) -> bool {
		self.graph().is_some_and(|graph| graph.unsaved)
			|| self.changes().is_some_and(|(_, changes)| !changes.waiting().is_empty())
	}

	/// Whether the window asks what becomes of its changes.
	pub(crate) fn asks_to_close(&self) -> bool {
		self.stack.iter().any(|layer| matches!(layer, Layer::Unsaved))
	}

	/// Asks what becomes of the window's changes before it closes.
	pub(crate) fn ask_to_close(&mut self) {
		if !self.asks_to_close() {
			self.push(Layer::Unsaved);
		}
	}

	/// Goes back to the window's view, which keeps its changes.
	pub(crate) fn keep_open(&mut self) {
		self.close(|layer| matches!(layer, Layer::Unsaved));
	}

	/// Closes the palette with what it asks over it, such as a setting's value.
	pub(crate) fn close_palettes(&mut self) {
		while matches!(self.stack.last(), Some(Layer::Palette(_) | Layer::Setting(_))) {
			self.pop();
		}
	}

	/// Whether the open palette, or the setting typed over it, lists `entry`.
	pub(crate) fn lists(&self, entry: &palette::Entry) -> bool {
		let rows = match self.setting() {
			Some(setting) => Some(&setting.rows),
			None => self.palette().map(|palette| &palette.results),
		};
		rows.is_some_and(|rows| rows.contains(entry))
	}

	/// The topmost palette, which shows while it's open, even under a setting being typed.
	pub(crate) fn palette(&self) -> Option<&palette::State> {
		self.stack.iter().rev().find_map(|layer| match layer {
			Layer::Palette(palette) => Some(palette),
			_ => None,
		})
	}

	pub(crate) fn palette_mut(&mut self) -> Option<&mut palette::State> {
		self.stack.iter_mut().rev().find_map(|layer| match layer {
			Layer::Palette(palette) => Some(palette),
			_ => None,
		})
	}

	/// The setting being typed, while it's the top layer.
	pub(crate) fn setting(&self) -> Option<&palette::Setting> {
		match self.stack.last()? {
			Layer::Setting(setting) => Some(setting),
			_ => None,
		}
	}

	pub(crate) fn setting_mut(&mut self) -> Option<&mut palette::Setting> {
		match self.stack.last_mut()? {
			Layer::Setting(setting) => Some(setting),
			_ => None,
		}
	}

	/// The topmost material graph, which its canvas shows while palettes open over it.
	pub(crate) fn graph(&self) -> Option<&Graph> {
		self.stack.iter().rev().find_map(|layer| match layer {
			Layer::Graph(graph) => Some(graph),
			_ => None,
		})
	}

	pub(crate) fn graph_mut(&mut self) -> Option<&mut Graph> {
		self.stack.iter_mut().rev().find_map(|layer| match layer {
			Layer::Graph(graph) => Some(graph),
			_ => None,
		})
	}

	/// The topmost texture being previewed, which its panel shows while palettes open over it.
	pub(crate) fn texture(&self) -> Option<&Texture> {
		self.stack.iter().rev().find_map(|layer| match layer {
			Layer::Texture(texture) => Some(texture),
			_ => None,
		})
	}

	pub(crate) fn texture_mut(&mut self) -> Option<&mut Texture> {
		self.stack.iter_mut().rev().find_map(|layer| match layer {
			Layer::Texture(texture) => Some(texture),
			_ => None,
		})
	}

	/// The variant whose parameters show, which its window shows while palettes open over it.
	pub(crate) fn variant(&self) -> Option<&Variant> {
		self.stack.iter().rev().find_map(|layer| match layer {
			Layer::Variant(variant) => Some(variant),
			_ => None,
		})
	}

	pub(crate) fn variant_mut(&mut self) -> Option<&mut Variant> {
		self.stack.iter_mut().rev().find_map(|layer| match layer {
			Layer::Variant(variant) => Some(variant),
			_ => None,
		})
	}

	/// The gym being browsed, which stays open under the palette that finds its waypoints.
	pub(crate) fn gym(&self) -> Option<&Gym> {
		self.stack.iter().rev().find_map(|layer| match layer {
			Layer::Gym(gym) => Some(gym),
			_ => None,
		})
	}

	pub(crate) fn gym_mut(&mut self) -> Option<&mut Gym> {
		self.stack.iter_mut().rev().find_map(|layer| match layer {
			Layer::Gym(gym) => Some(gym),
			_ => None,
		})
	}

	/// The mesh being previewed, which its window shows while palettes open over it.
	pub(crate) fn mesh(&self) -> Option<&Mesh> {
		self.stack.iter().rev().find_map(|layer| match layer {
			Layer::Mesh(mesh) => Some(mesh),
			_ => None,
		})
	}

	/// Lends the mesh being previewed to change it, which its drawers then show.
	pub(crate) fn mesh_mut(&mut self) -> Option<&mut Mesh> {
		self.stack.iter_mut().rev().find_map(|layer| match layer {
			Layer::Mesh(mesh) => {
				mesh.revision += 1;
				Some(mesh)
			}
			_ => None,
		})
	}

	/// What the window or the palette says while it waits for an asset.
	pub(crate) fn loading(&self) -> Option<Loading> {
		self.stack.iter().rev().find_map(|layer| match layer {
			Layer::Loading(loading) => Some(loading.clone()),
			Layer::Palette(palette) => match &palette.scope {
				palette::Scope::Import(import) => import.loading(),
				_ => None,
			},
			_ => None,
		})
	}

	/// Puts `layer` in the place of the [`Layer::Loading`] at the bottom, and returns whether there was one.
	pub(crate) fn finish_loading(&mut self, layer: Layer) -> bool {
		let Some(loading) = self.stack.iter_mut().find(|layer| matches!(layer, Layer::Loading(_))) else {
			return false;
		};
		*loading = layer;
		self.revision += 1;
		true
	}

	/// The asset the window shows and the files to remove with it, when a drop added it. Without any while the window
	/// still makes more.
	pub(crate) fn created(&self) -> Option<(&str, &[String])> {
		let (id, created) = match (self.texture(), self.mesh()) {
			(Some(texture), _) => (&texture.id, &texture.created),
			(None, Some(mesh)) => (&mesh.id, &mesh.model.as_ref().filter(|model| !model.creating)?.created),
			(None, None) => return None,
		};
		(!created.is_empty()).then_some((id, created))
	}

	/// The import the palette shows the steps of.
	pub(crate) fn import(&self) -> Option<&palette::Import> {
		match &self.palette()?.scope {
			palette::Scope::Import(import) => Some(import),
			_ => None,
		}
	}

	/// The carried load, while it's the top layer.
	pub(crate) fn carry_mut(&mut self) -> Option<&mut Carry> {
		match self.stack.last_mut()? {
			Layer::Carry(carry) => Some(carry),
			_ => None,
		}
	}

	/// The scope a palette asked for with `asked` opens on, by what it opens over: the node kinds over a material
	/// graph, and what was asked for otherwise.
	pub(crate) fn palette_scope(&self, asked: palette::Scope) -> palette::Scope {
		// A palette opens over the layers under any palette already open, which it replaces.
		let under = self
			.stack
			.iter()
			.rev()
			.find(|layer| !matches!(layer, Layer::Palette(_) | Layer::Setting(_)));
		match under {
			Some(Layer::Graph(_)) => palette::Scope::Nodes,
			_ => asked,
		}
	}
}

#[cfg(test)]
mod tests {
	use super::*;

	/// A material graph with one surface node, for a canvas under other layers.
	fn graph() -> Graph {
		Graph::open("a.bemx", r#"{ nodes: [{ name: "surface", node: "surface" }] }"#).unwrap()
	}

	#[test]
	fn escape_pops_back_down_to_a_closed_editor() {
		let mut layers = Layers::default();
		layers.push(Layer::Scene);
		layers.push(Layer::Palette(palette::State::default()));
		assert!(matches!(layers.top(), Some(Layer::Palette(_))));

		layers.pop();
		assert!(matches!(layers.top(), Some(Layer::Scene)));
		layers.pop();
		assert!(!layers.open());
	}

	#[test]
	fn a_palette_offers_node_kinds_over_a_graph_and_what_was_asked_over_the_scene() {
		let mut layers = Layers::default();
		layers.push(Layer::Scene);
		assert_eq!(layers.palette_scope(palette::Scope::Place), palette::Scope::Place);

		layers.push(Layer::Graph(graph()));
		layers.push(Layer::Palette(palette::State::default()));
		assert_eq!(layers.palette_scope(palette::Scope::Place), palette::Scope::Nodes);
	}

	#[test]
	fn closing_a_layer_closes_the_layers_over_it() {
		let mut layers = Layers::default();
		layers.push(Layer::Scene);
		layers.push(Layer::Graph(graph()));
		layers.push(Layer::Palette(palette::State::default()));
		layers.close(|layer| matches!(layer, Layer::Graph(_)));
		assert!(matches!(layers.top(), Some(Layer::Scene)));
	}
}
