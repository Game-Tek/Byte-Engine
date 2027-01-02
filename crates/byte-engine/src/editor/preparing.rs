//! Tracks non-blocking inspector requests (asset reads, bakes, level/prefab spawns, palette listings, texture
//! decodes, and saves) for the dedicated editor thread.
//!
//! Nothing here spawns OS threads or blocks: every operation submits an [`AsyncRequest`] on [`DefaultInspector`]'s
//! persistent prioritized asset worker or a [`LevelResponse`] on its tick-drained level queue, and [`EditorRuntime::adopt_prepared`]
//! polls completions with `try_recv()` each iteration.

use std::sync::mpsc::TryRecvError;

use resource_management::asset::handler::implementations::models::gltf::MESH_FILE_ASSET_TYPE;
use resource_management::asset::import::{DropCheck, FileImport, ImportPlan, ModelPart};
use resource_management::asset::rename::Renamed;
use resource_management::asset::settings::SettingChange;
use resource_management::asset::{Asset, ModelSource, ResolvedImageSettings};
use resource_management::processing::processors::Preview;
use resource_management::resources::geometry::mesh::Mesh;

use super::host::{OverlayCommand, PreviewSubject};
use super::interaction::history::rename_in;
use super::*;
use crate::gameplay::level::Loaded;
use crate::ghi::platform::window::input::SHORTCUT_NAME;
use crate::inspector::{AsyncRequest, DefaultInspector, LevelResponse, MaterialHeader};

/// The `PaletteLoad` struct keeps the entries a window can show when only some listings succeed.
#[derive(Default)]
pub(super) struct PaletteLoad {
	pub(super) window: Option<Handle>,
	pub(super) scope: views::palette::Scope,
	pub(super) graph: Option<String>,
	pub(super) include_main_screen: bool,
	pub(super) assets: Option<AsyncRequest<Vec<Asset>>>,
	pub(super) assets_done: Vec<Asset>,
	pub(super) headers: Option<AsyncRequest<Vec<MaterialHeader>>>,
	pub(super) headers_done: Vec<MaterialHeader>,
	pub(super) graphs: Option<AsyncRequest<Vec<String>>>,
	pub(super) graphs_done: Vec<String>,
	/// The IDs of the sources of one type, such as every level.
	pub(super) sources: Option<AsyncRequest<Vec<String>>>,
	pub(super) sources_done: Vec<String>,
	pub(super) folders: Option<AsyncRequest<Vec<String>>>,
	pub(super) folders_done: Vec<String>,
	pub(super) failure: Option<String>,
}

impl PaletteLoad {
	/// Collects each answer once and finishes when all requested lists have arrived.
	fn poll(&mut self) -> bool {
		poll_listing(&mut self.assets, &mut self.assets_done, &mut self.failure);
		poll_listing(&mut self.headers, &mut self.headers_done, &mut self.failure);
		poll_listing(&mut self.graphs, &mut self.graphs_done, &mut self.failure);
		poll_listing(&mut self.sources, &mut self.sources_done, &mut self.failure);
		poll_listing(&mut self.folders, &mut self.folders_done, &mut self.failure);
		self.assets.is_none()
			&& self.headers.is_none()
			&& self.graphs.is_none()
			&& self.sources.is_none()
			&& self.folders.is_none()
	}
}

/// One unreadable path can fail several requests. Report it once and keep every successful list.
fn poll_listing<T>(request: &mut Option<AsyncRequest<Vec<T>>>, items: &mut Vec<T>, failure: &mut Option<String>) {
	let mut answer = None;
	poll_opt(request, &mut answer);
	match answer {
		Some(Ok(list)) => *items = list,
		Some(Err(error)) => {
			failure.get_or_insert(error);
		}
		None => {}
	}
}

fn poll_opt<T>(req: &mut Option<AsyncRequest<T>>, done: &mut Option<Result<T, String>>) {
	let Some(pending) = req.as_ref() else {
		return;
	};
	match pending.try_recv() {
		Ok(result) => {
			*done = Some(result);
			*req = None;
		}
		Err(TryRecvError::Empty) => {}
		Err(TryRecvError::Disconnected) => {
			*done = Some(Err("The inspector asset worker closed before answering.".to_owned()));
			*req = None;
		}
	}
}

/// One of the requests a [`Job`] makes for several things: what it's for, the request, and its result once it answered.
type Awaited<K, T> = (K, Option<AsyncRequest<T>>, Option<Result<T, String>>);

/// Polls `requests`, and returns whether all of them answered.
fn poll_all<K, T>(requests: &mut [Awaited<K, T>]) -> bool {
	for (_, request, done) in requests.iter_mut() {
		poll_opt(request, done);
	}
	requests.iter().all(|(_, request, _)| request.is_none())
}

/// Returns the results of `requests` that [`poll_all`] found answered.
fn answers<K, T>(requests: Vec<Awaited<K, T>>) -> Vec<(K, Result<T, String>)> {
	requests.into_iter().filter_map(|(key, _, done)| Some((key, done?))).collect()
}

/// One in-flight background editor operation driven through [`DefaultInspector`].
enum Job {
	/// Reads what the model is made of, when `id` is one, then the mesh, which bakes it, to open its window.
	OpenMesh {
		id: String,
		/// The files a drop created for the model; `None` when no drop opened it.
		imported: Option<Vec<String>>,
		model: Option<AsyncRequest<ModelSource>>,
		model_done: Option<Result<ModelSource, String>>,
		/// The assets already made of the model's nodes.
		parts: Option<AsyncRequest<Vec<ModelPart>>>,
		parts_done: Option<Result<Vec<ModelPart>, String>>,
		mesh: Option<AsyncRequest<Mesh>>,
		mesh_done: Option<Result<Mesh, String>>,
	},
	/// Lists the extensions of the files the project takes.
	ListImports {
		imports: Option<AsyncRequest<Vec<&'static str>>>,
		imports_done: Option<Result<Vec<&'static str>, String>>,
	},
	/// Reads and checks dropped files, and lists the folders they can go in, before the user picks one.
	Check {
		/// The window they were dropped on; see [`views::palette::Import::window`].
		window: Option<Handle>,
		files: Vec<Awaited<PathBuf, DropCheck>>,
		folders: Option<AsyncRequest<Vec<String>>>,
		folders_done: Option<Result<Vec<String>, String>>,
	},
	/// Copies assets of a drop into the project, in order, each by its index in the import.
	Import {
		import: views::palette::Import,
		replace: bool,
		files: Vec<Awaited<usize, FileImport>>,
	},
	/// Bakes the assets a drop added that no window shows.
	BakeImported {
		window: Option<Handle>,
		assets: Vec<Awaited<String, String>>,
	},
	/// Verifies whether an unbaked placed asset actually holds a `Mesh` resource.
	PlaceMesh {
		id: String,
		req: AsyncRequest<String>,
		root: Handle,
	},
	/// Loads a carried prefab off-thread until placed.
	PlacePrefab {
		id: String,
		req: AsyncRequest<Loaded>,
		loaded: Option<Result<Loaded, String>>,
		at: Option<Point>,
	},
	/// Loads the level that takes the place of the scene's, which bakes it first.
	OpenLevel {
		id: String,
		level: Option<AsyncRequest<Loaded>>,
		level_done: Option<Result<Loaded, String>>,
	},
	/// Waits for the level that takes the place of the scene's to spawn.
	SpawnLevel { id: String, response: LevelResponse },
	/// Waits for a tick-queued prefab spawn to complete.
	SpawnPrefab { id: String, at: Point, response: LevelResponse },
	/// Waits for a tick-queued carried mesh, decal, or light spawn to complete.
	SpawnCarried {
		name: String,
		style: interaction::carry::Style,
		source: serde_json::Value,
		position: Point,
		normal: Vector,
		held: bool,
		asset_id: Option<String>,
		baked: bool,
		response: LevelResponse,
	},
	/// Waits for a tick-queued waypoint/camera spawn to complete.
	SpawnView {
		name: String,
		source: serde_json::Value,
		personal: bool,
		response: LevelResponse,
	},
	/// Waits for a tick-queued duplicate/paste/Alt+Drag clone spawn to complete.
	SpawnClone {
		sources: Vec<serde_json::Value>,
		personal: bool,
		select: bool,
		first_in_batch: bool,
		response: LevelResponse,
	},
	/// Waits for the personal entities of a level to spawn.
	ShowPersonal {
		showing: saving::Showing,
		response: LevelResponse,
	},
	/// Waits for an undo-restore spawn to complete.
	RestoreEntity { old_handle: Handle, response: LevelResponse },
	/// Reads a mesh's local AABB for drawing a visual selection box in the viewport.
	SelectionBounds { mesh_id: String, req: AsyncRequest<Mesh> },
	/// Reads a `.bemx` graph file to open its window.
	OpenGraph { id: String, req: AsyncRequest<Vec<u8>> },
	/// Reads a `.bema` variant file, then its parent `.bema` file, to open its window.
	OpenVariant { id: String, req: AsyncRequest<Vec<u8>> },
	OpenVariantParent {
		id: String,
		variant: serde_json::Value,
		req: AsyncRequest<Vec<u8>>,
	},
	/// Reads the `.bema` file of the root material picked for the variant in `window` to specialize.
	ReadParent {
		window: Option<Handle>,
		id: String,
		req: AsyncRequest<Vec<u8>>,
	},
	/// Reads a texture image and its resolved settings to open its window.
	OpenTexture {
		id: String,
		/// The files a drop created for the texture; `None` when no drop opened it.
		imported: Option<Vec<String>>,
		preview: Option<AsyncRequest<Preview>>,
		preview_done: Option<Result<Preview, String>>,
		settings: Option<AsyncRequest<ResolvedImageSettings>>,
		settings_done: Option<Result<ResolvedImageSettings, String>>,
	},
	/// Reads a `.level` file to open as a gym on the preview stage.
	OpenGym {
		id: String,
		extent: [u32; 2],
		req: AsyncRequest<Vec<u8>>,
	},
	/// Writes a source asset asynchronously (graph save, variant edit) and reports failures.
	WriteSource {
		context: String,
		window: Option<Handle>,
		is_graph: bool,
		req: AsyncRequest<()>,
	},
	/// Reads a model as it would be with the changes that wait in its window, which finds one the bake can't take.
	CheckModel {
		window: Option<Handle>,
		model: Option<AsyncRequest<ModelSource>>,
		model_done: Option<Result<ModelSource, String>>,
	},
	/// Writes the changes that waited in an asset's window, then reads its settings again, as a texture's or a model's.
	WriteSettings {
		window: Option<Handle>,
		id: String,
		write: Option<AsyncRequest<()>>,
		write_done: Option<Result<(), String>>,
		texture: Option<AsyncRequest<ResolvedImageSettings>>,
		texture_done: Option<Result<ResolvedImageSettings, String>>,
		model: Option<AsyncRequest<ModelSource>>,
		model_done: Option<Result<ModelSource, String>>,
	},
	/// Bakes a texture again after its settings changed.
	BakeTexture {
		window: Option<Handle>,
		id: String,
		class: Option<AsyncRequest<String>>,
		class_done: Option<Result<String, String>>,
	},
	/// Bakes a model again after its settings changed, for its window's counts.
	BakeModel {
		window: Option<Handle>,
		id: String,
		mesh: Option<AsyncRequest<Mesh>>,
		mesh_done: Option<Result<Mesh, String>>,
	},
	/// Makes assets of a model's nodes.
	CreateParts {
		window: Option<Handle>,
		parts: Option<AsyncRequest<Vec<ModelPart>>>,
		parts_done: Option<Result<Vec<ModelPart>, String>>,
	},
	/// Lists the game's material variants, for a model's window to offer for its materials.
	/// Makes an asset of the variant a model's settings hold for its `material`.
	Hoist {
		window: Option<Handle>,
		material: String,
		hoisted: Option<AsyncRequest<String>>,
		hoisted_done: Option<Result<String, String>>,
	},
	ListVariants {
		window: Option<Handle>,
		assets: Option<AsyncRequest<Vec<Asset>>>,
		assets_done: Option<Result<Vec<Asset>, String>>,
		headers: Option<AsyncRequest<Vec<MaterialHeader>>>,
		headers_done: Option<Result<Vec<MaterialHeader>, String>>,
	},
	/// Deletes the files an import created, then closes its window.
	RemoveImport {
		window: Option<Handle>,
		id: String,
		removed: Option<AsyncRequest<()>>,
		removed_done: Option<Result<(), String>>,
	},
	/// Gives an asset another name.
	Rename {
		id: String,
		name: String,
		/// `None` until no save is under way, since both change level files.
		renamed: Option<AsyncRequest<Renamed>>,
		renamed_done: Option<Result<Renamed, String>>,
	},
	/// Loads palette entries asynchronously so opening the palette never blocks.
	Palette(PaletteLoad),
}

impl Job {
	/// The asset the user waits for with nothing else on screen to say so: the window of a mesh or a texture does.
	fn awaited_id(&self) -> Option<&str> {
		match self {
			Self::PlaceMesh { id, .. }
			| Self::PlacePrefab { id, .. }
			| Self::SpawnPrefab { id, .. }
			| Self::OpenGraph { id, .. }
			| Self::OpenVariant { id, .. }
			| Self::OpenVariantParent { id, .. }
			| Self::OpenLevel { id, .. }
			| Self::OpenGym { id, .. } => Some(id.as_str()),
			Self::BakeImported { assets, .. } => {
				let (id, ..) = assets.iter().find(|(_, request, _)| request.is_some())?;
				Some(id.as_str())
			}
			_ => None,
		}
	}
}

/// The `Preparing` struct owns all in-flight non-blocking inspector requests for the editor thread.
#[derive(Default)]
pub(super) struct Preparing {
	jobs: Vec<Job>,
	/// The folders that the files dragged over the window can go in, listed before they're dropped.
	folders: Option<AsyncRequest<Vec<String>>>,
}

impl Preparing {
	/// Returns whether any async job is still in flight.
	pub(super) fn has_pending(&self) -> bool {
		!self.jobs.is_empty()
	}

	/// Copying and baking continue even when the user dismisses the import palette.
	pub(super) fn importing(&self, window: Option<Handle>) -> bool {
		self.jobs.iter().any(|job| match job {
			Job::Import { import, .. } => import.window == window,
			Job::BakeImported { window: target, .. } => *target == window,
			_ => false,
		})
	}

	/// Whether a mesh or light that was picked to place is still spawning.
	#[cfg(test)]
	pub(super) fn carries(&self) -> bool {
		self.jobs.iter().any(|job| matches!(job, Job::SpawnCarried { .. }))
	}

	/// Starts reading mesh `id` to open it in a resource window, deduplicating in-flight requests.
	pub(super) fn open_mesh(&mut self, inspector: &DefaultInspector, id: &str) {
		if self
			.jobs
			.iter()
			.any(|job| matches!(job, Job::OpenMesh { id: of, .. } if of == id))
		{
			return;
		}
		self.read_mesh(inspector, id, None);
	}

	/// Opens the model `id`, which a drop added by creating the files `created`, as [`Self::open_mesh`] does.
	pub(super) fn open_imported(&mut self, inspector: &DefaultInspector, id: &str, created: Vec<String>) {
		// What a replaced model still had to answer isn't about the new one.
		self.jobs.retain(|job| !matches!(job, Job::OpenMesh { id: of, .. } if of == id));
		self.read_mesh(inspector, id, Some(created));
	}

	fn read_mesh(&mut self, inspector: &DefaultInspector, id: &str, imported: Option<Vec<String>>) {
		let url = resource_management::ResourceId::new(id);
		// A fragment, such as an impostor's, is baked from a model but isn't one.
		let is_model = url.get_fragment().is_none()
			&& matches!(url.get_asset_type(), "glb" | "gltf" | "fbx" | "obj" | MESH_FILE_ASSET_TYPE);
		self.jobs.push(Job::OpenMesh {
			id: id.to_owned(),
			imported,
			model: is_model.then(|| inspector.model_async(id, Vec::new())),
			model_done: None,
			parts: is_model.then(|| inspector.model_parts_async(id)),
			parts_done: None,
			mesh: Some(inspector.mesh_async(id)),
			mesh_done: None,
		});
	}

	/// Starts listing the extensions of the files the project takes.
	pub(super) fn list_imports(&mut self, inspector: &DefaultInspector) {
		self.jobs.push(Job::ListImports {
			imports: Some(inspector.imported_extensions_async()),
			imports_done: None,
		});
	}

	/// Starts listing the folders dragged files can go in, which [`Self::check`] then waits for.
	pub(super) fn list_folders(&mut self, inspector: &DefaultInspector) {
		self.folders = Some(inspector.source_folders_async());
	}

	/// Starts reading the dropped `files` to check them, and listing the folders they can go in unless that began already.
	pub(super) fn check(&mut self, inspector: &DefaultInspector, window: Option<Handle>, files: &[PathBuf]) {
		self.jobs.push(Job::Check {
			window,
			files: files
				.iter()
				.map(|file| (file.clone(), Some(inspector.check_drop_async(file)), None))
				.collect(),
			folders: Some(self.folders.take().unwrap_or_else(|| inspector.source_folders_async())),
			folders_done: None,
		});
	}

	/// Starts copying assets of `import`: for each its index there, its plan, and the folder it goes in.
	pub(super) fn import(
		&mut self,
		inspector: &DefaultInspector,
		import: &views::palette::Import,
		plans: Vec<(usize, ImportPlan, String)>,
		replace: bool,
	) {
		let request = |(index, plan, folder): (usize, ImportPlan, String)| {
			(index, Some(inspector.import_plan_async(plan, &folder, replace)), None)
		};
		self.jobs.push(Job::Import {
			import: import.clone(),
			replace,
			files: plans.into_iter().map(request).collect(),
		});
	}

	/// The name of the entity on its way to hang from the pointer.
	#[cfg(all(test, debug_assertions))]
	pub(super) fn carried(&self) -> Option<&str> {
		self.jobs.iter().find_map(|job| match job {
			Job::SpawnCarried { asset_id, .. } => asset_id.as_deref(),
			_ => None,
		})
	}

	/// Starts baking the assets `ids`, which `import` added.
	pub(super) fn bake_imported(
		&mut self,
		inspector: &DefaultInspector,
		ids: impl Iterator<Item = String>,
		import: &views::palette::Import,
	) {
		self.jobs.push(Job::BakeImported {
			window: import.window,
			assets: ids.map(|id| (id.clone(), Some(inspector.class_async(&id)), None)).collect(),
		});
	}

	/// Starts baking unbaked asset `id` to verify its resource class is `Mesh`.
	pub(super) fn place_mesh(&mut self, inspector: &DefaultInspector, id: &str, root: Handle) {
		self.jobs.push(Job::PlaceMesh {
			id: id.to_owned(),
			req: inspector.class_async(id),
			root,
		});
	}

	/// Queues loading the level `id`, to open in place of the scene's.
	pub(super) fn open_level(&mut self, inspector: &DefaultInspector, id: &str) {
		self.jobs.push(Job::OpenLevel {
			id: id.to_owned(),
			level: Some(inspector.load_level_async(id)),
			level_done: None,
		});
	}

	/// Starts loading prefab `id` on the interactive lane while the pointer carries it.
	pub(super) fn place_prefab(&mut self, inspector: &DefaultInspector, id: &str) {
		self.jobs.push(Job::PlacePrefab {
			id: id.to_owned(),
			req: inspector.load_level_async(id),
			loaded: None,
			at: None,
		});
	}

	/// Records where a carried prefab `id` was placed so it spawns once loaded.
	pub(super) fn put_prefab(&mut self, id: &str, position: Point) {
		let carried = self.jobs.iter_mut().rev().find_map(|job| match job {
			Job::PlacePrefab {
				id: of,
				at: at @ None,
				..
			} if of == id => Some(at),
			_ => None,
		});
		if let Some(at) = carried {
			*at = Some(position);
		}
	}

	/// Tracks a non-blocking carried mesh, decal, or light spawn request.
	#[expect(clippy::too_many_arguments)]
	pub(super) fn spawn_carried(
		&mut self,
		name: String,
		style: interaction::carry::Style,
		source: serde_json::Value,
		position: Point,
		normal: Vector,
		held: bool,
		asset_id: Option<String>,
		baked: bool,
		response: LevelResponse,
	) {
		self.jobs.push(Job::SpawnCarried {
			name,
			style,
			source,
			position,
			normal,
			held,
			asset_id,
			baked,
			response,
		});
	}

	/// Tracks a non-blocking waypoint/camera spawn request.
	pub(super) fn spawn_view(&mut self, name: String, source: serde_json::Value, personal: bool, response: LevelResponse) {
		self.jobs.push(Job::SpawnView {
			name,
			source,
			personal,
			response,
		});
	}

	/// Tracks a non-blocking duplicate/paste/Alt+Drag clone spawn request.
	pub(super) fn spawn_clone(
		&mut self,
		sources: Vec<serde_json::Value>,
		personal: bool,
		select: bool,
		first_in_batch: bool,
		response: LevelResponse,
	) {
		self.jobs.push(Job::SpawnClone {
			sources,
			personal,
			select,
			first_in_batch,
			response,
		});
	}

	/// Tracks the spawn of a level's personal entities.
	pub(super) fn show_personal(&mut self, showing: saving::Showing, response: LevelResponse) {
		self.jobs.push(Job::ShowPersonal { showing, response });
	}

	/// Tracks a non-blocking undo-restore level spawn request.
	pub(super) fn restore_entity(&mut self, old_handle: Handle, response: LevelResponse) {
		self.jobs.push(Job::RestoreEntity { old_handle, response });
	}

	/// Reads a stored mesh's local bounding box asynchronously for viewport selection highlighting (deduplicated).
	pub(super) fn load_selection_bounds(&mut self, inspector: &DefaultInspector, mesh_id: &str) {
		if self
			.jobs
			.iter()
			.any(|job| matches!(job, Job::SelectionBounds { mesh_id: existing, .. } if existing == mesh_id))
		{
			return;
		}
		self.jobs.push(Job::SelectionBounds {
			mesh_id: mesh_id.to_owned(),
			req: inspector.mesh_async(mesh_id),
		});
	}

	/// Reads a `.bemx` graph source asynchronously to open it.
	pub(super) fn open_graph(&mut self, inspector: &DefaultInspector, id: &str) {
		self.jobs.push(Job::OpenGraph {
			id: id.to_owned(),
			req: inspector.read_source_asset_async(id),
		});
	}

	/// Reads a `.bema` source asynchronously to open it: a variant in its window, or a root material's graph.
	pub(super) fn open_variant(&mut self, inspector: &DefaultInspector, id: &str) {
		self.jobs.push(Job::OpenVariant {
			id: id.to_owned(),
			req: inspector.read_source_asset_async(id),
		});
	}

	/// Reads the root material `id`, for the variant open in `window` to specialize.
	pub(super) fn read_parent(&mut self, inspector: &DefaultInspector, window: Option<Handle>, id: &str) {
		self.jobs.push(Job::ReadParent {
			window,
			id: id.to_owned(),
			req: inspector.read_source_asset_async(id),
		});
	}

	/// Reads a texture source and its resolved image settings asynchronously to open it.
	///
	/// `imported` lists the files a drop created for it, and is `None` when no drop opens it.
	pub(super) fn open_texture(&mut self, inspector: &DefaultInspector, id: &str, imported: Option<Vec<String>>) {
		const LONGEST: u32 = 1024;
		// What a replaced texture still had to answer isn't about the new one.
		self.jobs.retain(|job| !matches!(job, Job::OpenTexture { id: of, .. } if of == id));
		self.jobs.push(Job::OpenTexture {
			id: id.to_owned(),
			imported,
			preview: Some(inspector.image_preview_async(id, LONGEST)),
			preview_done: None,
			settings: Some(inspector.image_settings_async(id)),
			settings_done: None,
		});
	}

	/// Reads a `.level` file asynchronously to open as a gym.
	pub(super) fn open_gym(&mut self, inspector: &DefaultInspector, id: &str, extent: [u32; 2]) {
		self.jobs.push(Job::OpenGym {
			id: id.to_owned(),
			extent,
			req: inspector.read_source_asset_async(id),
		});
	}

	/// Queues an async source-asset write (e.g., saving a graph or editing a variant).
	pub(super) fn write_source(
		&mut self,
		inspector: &DefaultInspector,
		id: &str,
		text: &str,
		context: String,
		window: Option<Handle>,
		is_graph: bool,
	) {
		self.jobs.push(Job::WriteSource {
			context,
			window,
			is_graph,
			req: inspector.write_source_asset_async(id, text),
		});
	}

	/// Queues reading the model `id` as it would be with the `changes` that wait in `window`, in place of an earlier read,
	/// so quick changes don't flicker back. Without any, there's nothing to read.
	pub(super) fn check_model(
		&mut self,
		inspector: &DefaultInspector,
		window: Option<Handle>,
		id: &str,
		changes: &[SettingChange],
	) {
		self.jobs
			.retain(|job| !matches!(job, Job::CheckModel { window: of, .. } if *of == window));
		if !changes.is_empty() {
			self.jobs.push(Job::CheckModel {
				window,
				model: Some(inspector.model_async(id, changes.to_vec())),
				model_done: None,
			});
		}
	}

	/// Queues writing `changes` to the settings of the asset `id`, which `window` shows, and reading them again, before
	/// the asset bakes with them.
	pub(super) fn write_settings(
		&mut self,
		inspector: &DefaultInspector,
		window: Option<Handle>,
		id: &str,
		texture: bool,
		changes: Vec<SettingChange>,
	) {
		// Requests run in order, so the read finds what was written.
		self.jobs.push(Job::WriteSettings {
			window,
			id: id.to_owned(),
			write: Some(inspector.set_settings_async(id, changes)),
			write_done: None,
			texture: texture.then(|| inspector.image_settings_async(id)),
			texture_done: None,
			model: (!texture).then(|| inspector.model_async(id, Vec::new())),
			model_done: None,
		});
	}

	/// Queues making an asset of each of the `nodes` of the model `id`, which `window` shows.
	pub(super) fn create_parts(&mut self, inspector: &DefaultInspector, window: Option<Handle>, id: &str, nodes: Vec<String>) {
		self.jobs.push(Job::CreateParts {
			window,
			parts: Some(inspector.create_model_parts_async(id, nodes)),
			parts_done: None,
		});
	}

	/// Queues listing the game's material variants for `window`.
	pub(super) fn list_variants(&mut self, inspector: &DefaultInspector, window: Option<Handle>) {
		self.jobs.push(Job::ListVariants {
			window,
			assets: Some(inspector.assets_async(&["Variant"])),
			assets_done: None,
			headers: Some(inspector.material_headers_async()),
			headers_done: None,
		});
	}

	/// Queues making an asset of the variant that the settings of the model `id`, with the `changes` that wait in `window`,
	/// hold for its `material`. A second click while that's under way makes no second one.
	pub(super) fn hoist(
		&mut self,
		inspector: &DefaultInspector,
		window: Option<Handle>,
		id: &str,
		changes: Vec<SettingChange>,
		material: String,
	) {
		if !self
			.jobs
			.iter()
			.any(|job| matches!(job, Job::Hoist { window: of, .. } if *of == window))
		{
			self.jobs.push(Job::Hoist {
				window,
				hoisted: Some(inspector.hoist_material_async(id, changes, &material)),
				hoisted_done: None,
				material,
			});
		}
	}

	/// Queues deleting the files `created` for the asset `id`, the newest first, so nothing is left that names a file
	/// that's gone. What `window` still waited for is given up.
	pub(super) fn remove_import(
		&mut self,
		inspector: &DefaultInspector,
		window: Option<Handle>,
		id: &str,
		created: &[String],
	) {
		self.jobs.retain(|job| {
			!matches!(job, Job::CheckModel { window: of, .. } | Job::WriteSettings { window: of, .. } | Job::BakeTexture { window: of, .. } | Job::BakeModel { window: of, .. } | Job::RemoveImport { window: of, .. } if *of == window)
		});
		self.jobs.push(Job::RemoveImport {
			window,
			id: id.to_owned(),
			removed: Some(inspector.remove_source_assets_async(created.iter().rev().cloned().collect())),
			removed_done: None,
		});
	}

	/// Queues giving the asset `id` another `name`. [`EditorRuntime::adopt_prepared`] starts it.
	pub(super) fn rename(&mut self, id: String, name: String) {
		self.jobs.push(Job::Rename {
			id,
			name,
			renamed: None,
			renamed_done: None,
		});
	}

	/// Whether an asset is being renamed, which changes level files.
	pub(super) fn renames(&self) -> bool {
		self.jobs.iter().any(|job| matches!(job, Job::Rename { .. }))
	}

	/// Queues an async palette load, replacing any previous in-flight load for the same window.
	pub(super) fn load_palette(&mut self, load: PaletteLoad) {
		let window = load.window;
		self.jobs
			.retain(|job| !matches!(job, Job::Palette(existing) if existing.window == window));
		self.jobs.push(Job::Palette(load));
	}

	/// Returns the asset the user waits for: the one picked last that still reads.
	fn awaited(&self) -> Option<&str> {
		self.jobs.iter().rev().find_map(Job::awaited_id)
	}
}

/// Says in `engine` that the level `id` wasn't opened, and why.
fn say_not_opened(engine: &mut Engine<Shell>, id: &str, error: &str) {
	toast_failure(engine, &format!("The editor couldn't open '{id}'. {error}"));
}

impl EditorRuntime {
	/// Polls all in-flight non-blocking inspector requests without blocking and applies any completed results.
	pub(super) fn adopt_prepared(&mut self) {
		self.start_renames();
		let mut index = 0;
		while index < self.state.preparing.jobs.len() {
			// The window an added asset shows in opens once the palette has grown to its size, which may have begun with the
			// job before this one.
			let growing = self.growing();
			let done = match &mut self.state.preparing.jobs[index] {
				Job::PlaceMesh { .. }
				| Job::SelectionBounds { .. }
				| Job::OpenGraph { .. }
				| Job::OpenVariant { .. }
				| Job::OpenVariantParent { .. }
				| Job::ReadParent { .. }
				| Job::OpenGym { .. } => false,
				Job::PlacePrefab {
					id,
					req,
					loaded,
					at,
				} => {
					if loaded.is_none() {
						match req.try_recv() {
							Ok(result) => *loaded = Some(result),
							Err(TryRecvError::Empty) => {}
							Err(TryRecvError::Disconnected) => {
								*loaded = Some(Err("The inspector asset worker closed before answering.".to_owned()))
							}
						}
					}
					let carried = at.is_none()
						&& matches!(
							self.ui.engine.ctx().layers.top(),
							Some(Layer::Carry(interaction::carry::Carry { load: interaction::carry::Load::Prefab(of), .. })) if of == id
						);
					loaded.is_some() && !carried
				}
				Job::OpenLevel { level, level_done, .. } => {
					poll_opt(level, level_done);
					level.is_none()
				}
				Job::SpawnLevel { response, .. }
				| Job::SpawnPrefab { response, .. }
				| Job::SpawnCarried { response, .. }
				| Job::SpawnView { response, .. }
				| Job::SpawnClone { response, .. }
				| Job::ShowPersonal { response, .. }
				| Job::RestoreEntity { response, .. } => match response.try_recv() {
					Ok(res) => {
						let job = self.state.preparing.jobs.remove(index);
						self.finish_level_job(job, Ok(res));
						continue;
					}
					Err(TryRecvError::Empty) => false,
					Err(TryRecvError::Disconnected) => {
						let job = self.state.preparing.jobs.remove(index);
						self.finish_level_job(job, Err("The engine closed before spawning the level.".to_owned()));
						continue;
					}
				},
				Job::OpenTexture {
					id,
					preview,
					preview_done,
					settings,
					settings_done,
					..
				} => {
					poll_opt(preview, preview_done);
					poll_opt(settings, settings_done);
					preview.is_none() && settings.is_none() && growing.as_ref() != Some(id)
				}
				Job::ListImports { imports, imports_done } => {
					poll_opt(imports, imports_done);
					imports.is_none()
				}
				Job::WriteSource { req, .. } => match req.try_recv() {
					Ok(res) => {
						let Job::WriteSource {
							context,
							window,
							is_graph,
							..
						} = self.state.preparing.jobs.remove(index)
						else {
							unreachable!()
						};
						self.finish_write_source(context, window, is_graph, res);
						continue;
					}
					Err(TryRecvError::Empty) => false,
					Err(TryRecvError::Disconnected) => {
						let Job::WriteSource {
							context,
							window,
							is_graph,
							..
						} = self.state.preparing.jobs.remove(index)
						else {
							unreachable!()
						};
						self.finish_write_source(
							context,
							window,
							is_graph,
							Err("The inspector asset worker closed before writing.".to_owned()),
						);
						continue;
					}
				},
				Job::WriteSettings {
					write,
					write_done,
					texture,
					texture_done,
					model,
					model_done,
					..
				} => {
					poll_opt(write, write_done);
					poll_opt(texture, texture_done);
					poll_opt(model, model_done);
					write.is_none() && texture.is_none() && model.is_none()
				}
				Job::BakeTexture { class, class_done, .. } => {
					poll_opt(class, class_done);
					class.is_none()
				}
				Job::OpenMesh {
					id,
					model,
					model_done,
					parts,
					parts_done,
					mesh,
					mesh_done,
					..
				} => {
					poll_opt(model, model_done);
					poll_opt(parts, parts_done);
					poll_opt(mesh, mesh_done);
					model.is_none() && parts.is_none() && mesh.is_none() && growing.as_ref() != Some(id)
				}
				Job::CheckModel { model, model_done, .. } => {
					poll_opt(model, model_done);
					model.is_none()
				}
				Job::BakeModel { mesh, mesh_done, .. } => {
					poll_opt(mesh, mesh_done);
					mesh.is_none()
				}
				Job::CreateParts { parts, parts_done, .. } => {
					poll_opt(parts, parts_done);
					parts.is_none()
				}
				Job::ListVariants {
					assets,
					assets_done,
					headers,
					headers_done,
					..
				} => {
					poll_opt(assets, assets_done);
					poll_opt(headers, headers_done);
					assets.is_none() && headers.is_none()
				}
				Job::Hoist {
					hoisted, hoisted_done, ..
				} => {
					poll_opt(hoisted, hoisted_done);
					hoisted.is_none()
				}
				Job::RemoveImport { removed, removed_done, .. } => {
					poll_opt(removed, removed_done);
					removed.is_none()
				}
				Job::Rename {
					renamed, renamed_done, ..
				} => {
					poll_opt(renamed, renamed_done);
					renamed_done.is_some()
				}
				Job::Check {
					files,
					folders,
					folders_done,
					..
				} => {
					poll_opt(folders, folders_done);
					poll_all(files) && folders.is_none()
				}
				Job::Import { files, .. } => poll_all(files),
				Job::BakeImported { assets, .. } => poll_all(assets),
				Job::Palette(load) => load.poll(),
			};

			// Poll single-shot request variants directly so we consume their Result once ready.
			let ready_single = match &self.state.preparing.jobs[index] {
				Job::PlaceMesh { req, .. } => match req.try_recv() {
					Ok(res) => {
						let Job::PlaceMesh { id, root, .. } = self.state.preparing.jobs.remove(index) else {
							unreachable!()
						};
						let cause = match res {
							Ok(class) if class == "Mesh" => continue,
							Ok(class) => format!(
								"It holds no mesh, but a resource of class `{class}`. The most likely cause is a model file exported with only an animation. Export it with its mesh, or set `default_resource = mesh` in its sidecar when it has one."
							),
							Err(error) => error,
						};
						toast_failure(&mut self.ui.engine, &format!("The editor couldn't place '{id}'. {cause}"));
						self.remove_placed(root);
						true
					}
					Err(TryRecvError::Disconnected) => {
						self.state.preparing.jobs.remove(index);
						true
					}
					Err(TryRecvError::Empty) => false,
				},
				Job::SelectionBounds { req, .. } => match req.try_recv() {
					Ok(res) => {
						let Job::SelectionBounds { mesh_id, .. } = self.state.preparing.jobs.remove(index) else {
							unreachable!()
						};
						let bounds = res.ok().and_then(|mesh| mesh.bounding_box()).map(|bounds| {
							let (center, half) = (bounds.center(), bounds.half_extents());
							crate::inspector::SelectionBounds {
								center: [center.x(), center.y(), center.z()],
								half_extents: [half.x(), half.y(), half.z()],
							}
						});
						self.state.mesh_bounds.insert(mesh_id, bounds);
						if std::mem::take(&mut self.state.framing) {
							self.state.focus(&mut self.ui.engine);
						}
						true
					}
					Err(TryRecvError::Disconnected) => {
						self.state.preparing.jobs.remove(index);
						true
					}
					Err(TryRecvError::Empty) => false,
				},
				Job::OpenGraph { req, .. } => match req.try_recv() {
					Ok(res) => {
						let Job::OpenGraph { id, .. } = self.state.preparing.jobs.remove(index) else {
							unreachable!()
						};
						let opened = res.and_then(|bytes| {
							let text = String::from_utf8(bytes).map_err(|_| {
								format!(
									"'{id}' isn't text. The most likely cause is a binary file named as a graph. Open a `.bemx` file saved as UTF-8 text."
								)
							})?;
							views::graph::Graph::open(&id, &text)
						});
						match opened {
							Ok(graph) => self.state.queue_resource(&id, Layer::Graph(graph), None),
							Err(error) => log::warn!("The editor couldn't open the material graph. {error}"),
						}
						true
					}
					Err(TryRecvError::Disconnected) => {
						self.state.preparing.jobs.remove(index);
						true
					}
					Err(TryRecvError::Empty) => false,
				},
				Job::OpenVariant { req, .. } => match req.try_recv() {
					Ok(res) => {
						let Job::OpenVariant { id, .. } = self.state.preparing.jobs.remove(index) else {
							unreachable!()
						};
						let parsed = res.and_then(|bytes| create::parse_material(&id, &bytes));
						match parsed {
							Ok(variant) => {
								let text = |key: &str| variant.get(key).and_then(serde_json::Value::as_str).map(str::to_owned);
								let Some(parent_id) = text("parent") else {
									// A root material is edited in its graph.
									if let Some(graph) = text("graph") {
										self.state.preparing.open_graph(&self.state.inspector, &graph);
										continue;
									}
									log::warn!(
										"The editor couldn't open the material. '{id}' has neither a `parent` nor a `graph`. The most likely cause is a root material whose shader is written by hand. Open its file in a text editor instead."
									);
									continue;
								};
								// A container graph has no separate source file. Its variant declares the texture slots.
								if parent_id.contains("#materials/") && parent_id.ends_with(".material") {
									self.finish_variant(id, variant, Ok(None));
								} else {
									let req = self.state.inspector.read_source_asset_async(&parent_id);
									self.state.preparing.jobs.push(Job::OpenVariantParent { id, variant, req });
								}
							}
							Err(error) => log::warn!("The editor couldn't open the variant. {error}"),
						}
						true
					}
					Err(TryRecvError::Disconnected) => {
						self.state.preparing.jobs.remove(index);
						true
					}
					Err(TryRecvError::Empty) => false,
				},
				Job::OpenVariantParent { req, .. } => match req.try_recv() {
					Ok(res) => {
						let Job::OpenVariantParent { id, variant, .. } = self.state.preparing.jobs.remove(index) else {
							unreachable!()
						};
						let parent = res.and_then(|bytes| create::parse_material(variant["parent"].as_str().unwrap(), &bytes));
						self.finish_variant(id, variant, parent.map(Some));
						true
					}
					Err(TryRecvError::Disconnected) => {
						self.state.preparing.jobs.remove(index);
						true
					}
					Err(TryRecvError::Empty) => false,
				},
				Job::ReadParent { req, .. } => match req.try_recv() {
					Ok(res) => {
						let Job::ReadParent { window, id, .. } = self.state.preparing.jobs.remove(index) else {
							unreachable!()
						};
						self.change_parent(window, &id, res.and_then(|bytes| create::parse_material(&id, &bytes)));
						true
					}
					Err(TryRecvError::Disconnected) => {
						self.state.preparing.jobs.remove(index);
						true
					}
					Err(TryRecvError::Empty) => false,
				},
				Job::OpenGym { req, .. } => match req.try_recv() {
					Ok(res) => {
						let Job::OpenGym { id, extent, .. } = self.state.preparing.jobs.remove(index) else {
							unreachable!()
						};
						let parsed = res.and_then(|bytes| {
							let text = String::from_utf8(bytes).map_err(|_| {
								format!(
									"'{id}' isn't text. The most likely cause is a binary file named as a level. Open a `.level` file saved as UTF-8 text."
								)
							})?;
							let source = resource_management::asset::parse_json(&text).map_err(|error| {
								format!(
									"'{id}' isn't JSON5: {error}. The most likely cause is a syntax error in the file. Fix the file's JSON5."
								)
							})?;
							Ok((text, source))
						});
						match parsed {
							Ok((text, source)) => {
								let token = self.state.next_preview_token();
								self.state.pending_gym_opens.push((token, id, source));
								self.state.host.send(OverlayCommand::OpenPreview {
									token,
									subject: PreviewSubject::Level(text),
									extent,
								});
							}
							Err(error) => log::warn!("The editor couldn't open the gym. {error}"),
						}
						true
					}
					Err(TryRecvError::Disconnected) => {
						self.state.preparing.jobs.remove(index);
						true
					}
					Err(TryRecvError::Empty) => false,
				},
				_ => false,
			};
			if ready_single {
				continue;
			}
			if !done {
				index += 1;
				continue;
			}

			let job = self.state.preparing.jobs.remove(index);
			match job {
				Job::PlacePrefab {
					id,
					loaded: Some(loaded),
					at: Some(at),
					..
				} => match loaded {
					Ok(loaded) => match self.state.inspector.request_spawn_loaded(loaded, Transform::from_position(at)) {
						Ok(response) => {
							self.state.preparing.jobs.push(Job::SpawnPrefab { id, at, response });
						}
						Err(_) => toast_failure(
							&mut self.ui.engine,
							&format!("The editor couldn't place prefab '{id}'. The engine spawn queue is full."),
						),
					},
					Err(error) => toast_failure(
						&mut self.ui.engine,
						&format!("The editor couldn't place prefab '{id}'. {error}"),
					),
				},
				Job::PlacePrefab { .. } => {}
				Job::OpenLevel {
					id,
					level_done: Some(level),
					..
				} => {
					let spawning = level.and_then(|level| {
						let response = self.state.inspector.request_spawn_loaded(level, Transform::identity());
						response.map_err(|_| "The engine spawn queue is full. Try again.".to_owned())
					});
					match spawning {
						Ok(response) => self.state.preparing.jobs.push(Job::SpawnLevel { id, response }),
						Err(error) => say_not_opened(&mut self.ui.engine, &id, &error),
					}
				}
				Job::OpenMesh {
					id,
					imported,
					model_done,
					parts_done,
					mesh_done: Some(mesh),
					..
				} => {
					// A model that can't be read can't be baked either, and the mesh's error says why.
					let model = model_done.and_then(Result::ok);
					let parts = parts_done.and_then(Result::ok).unwrap_or_default();
					self.show_mesh(&id, imported, model.map(|model| (model, parts)), mesh);
				}
				Job::CheckModel {
					window,
					model_done: Some(read),
					..
				} => {
					let Some(engine) = self.engine_for_window(window) else {
						continue;
					};
					let Some(mesh) = engine.ctx_mut().layers.mesh_mut() else {
						continue;
					};
					let Some(model) = mesh.model.as_mut() else {
						continue;
					};
					match read {
						Ok(source) => {
							model.changes.accept();
							model.describe(source);
						}
						// The write finds the same problem, and says so.
						Err(_) if model.changes.writing() => {}
						Err(error) => {
							toast_failure(engine, &error);
							self.refuse_changes(window);
						}
					}
				}
				Job::WriteSettings {
					window,
					id,
					write_done: Some(written),
					texture_done,
					model_done,
					..
				} => {
					let Some(engine) = self.engine_for_window(window) else {
						if let Err(error) = written {
							toast_failure(&mut self.ui.engine, &error);
						}
						continue;
					};
					let layers = &mut engine.ctx_mut().layers;
					let read = written.and_then(|()| {
						if let (Some(read), Some(texture)) = (texture_done, layers.texture_mut()) {
							texture.finish_writing(read?);
						}
						if let (Some(read), Some(model)) = (model_done, layers.mesh_mut().and_then(|mesh| mesh.model.as_mut()))
						{
							model.finish_writing(&id, read?);
						}
						Ok(())
					});
					if let Err(error) = read {
						layers.keep_open();
						toast_failure(engine, &error);
						self.refuse_changes(window);
						continue;
					}
					let is_texture = layers.texture().is_some();
					let inspector = &self.state.inspector;
					if is_texture {
						self.state.preparing.jobs.push(Job::BakeTexture {
							window,
							class: Some(inspector.class_async(&id)),
							class_done: None,
							id,
						});
					} else {
						// A bake that still runs has the settings of before.
						(self.state.preparing.jobs)
							.retain(|job| !matches!(job, Job::BakeModel { window: of, .. } if *of == window));
						self.state.preparing.jobs.push(Job::BakeModel {
							window,
							mesh: Some(inspector.mesh_async(&id)),
							mesh_done: None,
							id,
						});
						self.check_changes(window);
					}
				}
				Job::BakeTexture {
					window,
					id,
					class_done: Some(baked),
					..
				} => {
					let mut engine = self.engine_for_window(window);
					if let Some(texture) = engine.as_mut().and_then(|engine| engine.ctx_mut().layers.texture_mut()) {
						texture.changes.baking = false;
					}
					if let Err(error) = baked {
						self.say_bake_failed(window, &id, &error);
					}
				}
				Job::BakeModel {
					window,
					id,
					mesh_done: Some(baked),
					..
				} => {
					let mut engine = self.engine_for_window(window);
					let mut mesh = engine.as_mut().and_then(|engine| engine.ctx_mut().layers.mesh_mut());
					if let Some(model) = mesh.as_mut().and_then(|mesh| mesh.model.as_mut()) {
						model.changes.baking = false;
					}
					match (baked, mesh) {
						(Ok(baked), Some(mesh)) => mesh.resource = baked,
						(Ok(_), None) => {}
						(Err(error), _) => self.say_bake_failed(window, &id, &error),
					}
				}
				Job::CreateParts {
					window,
					parts_done: Some(parts),
					..
				} => {
					let Some(engine) = self.engine_for_window(window) else {
						continue;
					};
					let made = parts.as_deref().unwrap_or_default();
					if let Some(model) = engine.ctx_mut().layers.mesh_mut().and_then(|mesh| mesh.model.as_mut()) {
						model.finish_creating(made);
					}
					match &parts {
						Ok(parts) => {
							let names: Vec<_> = parts.iter().map(|part| views::palette::entity_name(&part.id)).collect();
							let (made, them) = match names.as_slice() {
								[one] => (one.to_string(), "it"),
								[_, _] | [_, _, _] => (names.join(", "), "them"),
								_ => (format!("{} assets", names.len()), "them"),
							};
							let message = format!(
								"Created {made}. Press {SHORTCUT_NAME}+A in the game's window to place {them}."
							);
							engine.ctx_mut().toasts.post(views::toasts::Tone::Done, &message);
						}
						Err(error) => toast_failure(engine, error),
					}
				}
				Job::ListVariants {
					window,
					assets_done: Some(assets),
					headers_done: Some(headers),
					..
				} => {
					let Some(engine) = self.engine_for_window(window) else {
						continue;
					};
					let listed = assets.and_then(|assets| {
						let headers = headers?;
						Ok(super::create::variants(&assets, &headers).map(|asset| asset.id.clone()).collect())
					});
					if let Err(error) = &listed {
						toast_failure(engine, &format!("The editor couldn't list the material variants. {error}"));
					}
					// An empty list still offers the generated material.
					if let Some(model) = engine.ctx_mut().layers.mesh_mut().and_then(|mesh| mesh.model.as_mut()) {
						model.variants = Some(listed.unwrap_or_default());
					}
				}
				Job::Hoist {
					window,
					material,
					hoisted_done: Some(hoisted),
					..
				} => {
					let Some(engine) = self.engine_for_window(window) else {
						continue;
					};
					let shell = engine.ctx_mut();
					let model = shell.layers.mesh_mut().and_then(|mesh| mesh.model.as_mut());
					match (hoisted, model) {
						(Ok(id), Some(model)) => {
							// Removing the import takes the variant along, since it takes its textures.
							if !model.created.is_empty() {
								model.created.push(id.clone());
							}
							let message = format!("Other meshes can use {} now.", views::palette::resource_name(&id));
							let binding = serde_json::json!({ "asset": id });
							let edit = (vec!["asset".to_owned(), material], Some(binding));
							shell.queue(shell::ShellAction::EditSetting(edit));
							shell.toasts.post(views::toasts::Tone::Done, &message);
						}
						(Err(error), _) => toast_failure(engine, &error),
						_ => {}
					}
				}
				Job::RemoveImport {
					window,
					id,
					removed_done: Some(removed),
					..
				} => match removed {
					Ok(()) => {
						self.close_resource(&id);
						self.state.persistent.imports.remove(&id);
						self.state.save_persistent();
						let message = format!("Removed '{id}' and the files created with it.");
						self.ui.engine.ctx_mut().toasts.post(views::toasts::Tone::Done, &message);
					}
					Err(error) => {
						if let Some(engine) = self.engine_for_window(window) {
							toast_failure(engine, &error);
						}
					}
				},
				Job::Rename {
					id,
					renamed_done: Some(renamed),
					..
				} => match renamed {
					Ok(renamed) => self.finish_rename(&id, &renamed),
					Err(error) => toast_failure(&mut self.ui.engine, &error),
				},
				Job::Check {
					window,
					files,
					folders_done,
					..
				} => {
					let folders = folders_done.unwrap_or_else(|| Ok(Vec::new())).unwrap_or_else(|error| {
						log::warn!("The palette couldn't list the game's folders. {error}");
						Vec::new()
					});
					// A window that closed since leaves nobody to ask.
					if let Some(engine) = engine_of(&mut self.ui, &mut self.resources, window) {
						self.state.finish_check(engine, answers(files), folders);
					}
				}
				Job::Import {
					import,
					replace,
					files,
				} => {
					let files = answers(files);
					// A window open on a file that was replaced shows the old one.
					for (_, result) in &files {
						if let Ok(FileImport::Added { id, .. }) = result {
							self.close_resource(id);
						}
					}
					// What was added for a window that closed since stays, and the main one says so.
					let window = import
						.window
						.filter(|window| self.resources.iter().any(|r| r.window == *window));
					let import = views::palette::Import { window, ..import };
					if let Some(engine) = engine_of(&mut self.ui, &mut self.resources, window) {
						self.state.finish_import(engine, import, replace, files);
					}
				}
				Job::BakeImported { window, assets } => {
					if let Some(engine) = engine_of(&mut self.ui, &mut self.resources, window) {
						self.state.finish_baking_imported(engine, answers(assets));
					}
				}
				Job::ListImports {
					imports_done: Some(imports),
					..
				} => {
					self.state.imports = Some(imports.unwrap_or_else(|error| {
						log::info!("Files can't be dropped on the editor. {error}");
						Vec::new()
					}));
				}
				Job::OpenTexture {
					id,
					imported,
					preview_done: Some(preview),
					settings_done,
					..
				} => {
					let settings = settings_done.and_then(|settings| {
						settings
							.inspect_err(|error| log::warn!("The editor couldn't show the settings of '{id}'. {error}"))
							.ok()
					});
					self.show_texture(&id, imported, preview, settings);
				}
				Job::Palette(load) => {
					let mut entries = build_loaded_palette(
						&self.state.inspector,
						&load,
						self.state.helpers_visible,
						self.state.helpers,
						self.ui.engine.ctx().snap,
						load.window.is_none().then(|| self.ui.engine.ctx().selection().is_some()),
					);
					if load.scope == views::palette::Scope::All && load.window.is_none() {
						entries.extend(self.state.persistent.imports.keys().map(|id| {
							views::palette::Entry::new(format!("Reimport {id}"), views::palette::Kind::Reimport)
						}));
					}
					let engine = match load.window {
						None => Some(&mut self.ui.engine),
						Some(handle) => self
							.resources
							.iter_mut()
							.find(|resource| resource.window == handle)
							.map(|resource| &mut resource.ui.engine),
					};
					if let Some(engine) = engine
						&& let Some(palette) = engine.ctx_mut().layers.palette_mut()
						&& palette.scope == load.scope
					{
						palette.replace_entries(entries, &self.state.persistent.recent);
						if let Some(error) = load.failure {
							let message = format!("The palette couldn't list all assets. {error} Check the asset folder and reopen the palette.");
							log::warn!("{message}");
							toast_failure(engine, &message);
						}
					}
				}
				_ => {}
			}
		}

		// The palette says what an import waits for while it's open.
		let palette = self.ui.engine.ctx().layers.import().is_some();
		let awaited = self.state.preparing.awaited().filter(|_| !palette).map(views::palette::entity_name);
		if awaited != self.ui.engine.ctx().preparing.as_deref() {
			let awaited = awaited.map(str::to_owned);
			self.ui.engine.ctx_mut().preparing = awaited;
		}
	}

	/// Starts the renames that were asked for. A graph with unsaved changes would write the old name back, so none starts
	/// while there's one.
	fn start_renames(&mut self) {
		let unsaved = self
			.resources
			.iter()
			.any(|resource| resource.ui.engine.ctx().layers.unsaved());
		let saving = self.state.saving.is_saving();
		for job in &mut self.state.preparing.jobs {
			let Job::Rename {
				id,
				name,
				renamed: renamed @ None,
				renamed_done,
			} = job
			else {
				continue;
			};
			if unsaved {
				*renamed_done = Some(Err(format!(
					"'{id}' wasn't renamed. The most likely cause is an open graph with unsaved changes, which may use the asset. Save or close the graph, then try again."
				)));
			} else if !saving {
				*renamed = Some(self.state.inspector.rename_source_asset_async(id, name));
			}
		}
	}

	/// Makes everything the editor keeps follow the asset that was called `id`, and says what changed.
	fn finish_rename(&mut self, id: &str, renamed: &Renamed) {
		let Renamed { id: new, moved, updated } = renamed;
		// A window open on one of the files would write the old name back.
		for file in moved.iter().map(|(from, _)| from).chain(updated) {
			self.close_resource(file);
		}
		let state = &mut self.state;
		for (from, to) in moved {
			if let Some(origin) = state.persistent.imports.remove(from) {
				state.persistent.imports.insert(to.clone(), origin);
			}
		}
		state.persistent.recent.iter_mut().for_each(|recent| recent.rename(moved));
		state.save_persistent();
		state.history.rename_assets(moved);
		for source in state.clipboard.iter_mut().flat_map(|copied| &mut copied.sources) {
			rename_in(source, moved);
		}
		if let Err(error) = state.saving.rename_assets(moved) {
			toast_failure(&mut self.ui.engine, &error);
		}
		let users = match updated.len() {
			0 => String::new(),
			1 => " Updated 1 file that uses it.".to_owned(),
			count => format!(" Updated {count} files that use it."),
		};
		let [old, new] = [id, new].map(|id| id.rsplit('/').next().unwrap_or(id));
		let message = format!("Renamed {old} to {new}.{users}");
		self.ui.engine.ctx_mut().toasts.post(views::toasts::Tone::Done, &message);
	}

	/// Opens a variant once its parameter declarations are available.
	fn finish_variant(&mut self, id: String, variant: serde_json::Value, parent: Result<Option<serde_json::Value>, String>) {
		match parent.and_then(|parent| views::variant::Variant::open(&id, variant, parent.as_ref())) {
			Ok(variant) => self
				.state
				.queue_resource(&id, Layer::Variant(variant), Some(PreviewSubject::Material(id.clone()))),
			Err(error) => log::warn!("The editor couldn't open the variant. {error}"),
		}
	}

	/// Makes the variant open in `window` specialize the root material `id`, parsed as `parent`, and saves it.
	fn change_parent(&mut self, window: Option<Handle>, id: &str, parent: Result<serde_json::Value, String>) {
		// The window may have closed since.
		let Some(engine) = self.engine_for_window(window) else {
			return;
		};
		let Some(variant) = engine.ctx_mut().layers.variant_mut() else {
			return;
		};
		match parent.and_then(|parent| variant.specialize(id, &parent)) {
			Ok(source) => {
				let id = variant.id.clone();
				self.state.save_variant(window, &id, &source);
			}
			Err(error) => toast_failure(engine, &format!("The variant's parent didn't change. {error}")),
		}
	}

	fn finish_level_job(&mut self, job: Job, result: Result<Result<Handle, String>, String>) {
		let flattened = result.and_then(|inner| inner);
		match job {
			Job::SpawnLevel { id, .. } => match flattened {
				Ok(root) => {
					self.state.leave_levels(root);
					let shell = self.ui.engine.ctx_mut();
					// The main screen gives way to the level's scene.
					shell.layers.close(|layer| matches!(layer, Layer::Home));
					shell.toasts.post(views::toasts::Tone::Done, &format!("Opened {id}."));
				}
				Err(error) => say_not_opened(&mut self.ui.engine, &id, &error),
			},
			Job::SpawnPrefab { id, at, .. } => match flattened {
				Ok(root) => {
					let transform = saving::transform_payload(&Transform::from_position(at));
					let source =
						serde_json::json!({ "prefab": { "resource": id }, "components": { "transform": transform } });
					self.state.adopt_placed(root, root, source, false);
					self.ui.engine.ctx_mut().select_one(level_entity_handle_from_root(root, 0));
				}
				Err(error) => toast_failure(
					&mut self.ui.engine,
					&format!("The editor couldn't place prefab '{id}'. {error}"),
				),
			},
			Job::SpawnCarried {
				name,
				style,
				source,
				position,
				normal,
				held,
				asset_id,
				baked,
				..
			} => match flattened {
				Ok(root) => {
					let carry = interaction::carry::Carry::spawned(root, source, position, normal, style, held);
					self.ui.engine.ctx_mut().layers.push(Layer::Carry(carry));
					if !baked
						&& let Some(asset_id) = asset_id
					{
						self.state.preparing.place_mesh(&self.state.inspector, &asset_id, root);
					}
				}
				Err(error) => log::warn!("The editor couldn't place '{name}'. {error}"),
			},
			Job::SpawnView {
				name, source, personal, ..
			} => match flattened {
				Ok(root) => {
					self.state
						.adopt_placed(root, level_entity_handle_from_root(root, 0), source, personal);
					let whose = if personal { " Only you see it." } else { "" };
					self.ui.engine.ctx_mut().toasts.post(
						views::toasts::Tone::Done,
						&format!("Marked the view as {name}.{whose} Save the level to keep it."),
					);
				}
				Err(error) => log::warn!("The editor couldn't mark the view. {error}"),
			},
			Job::SpawnClone {
				sources,
				personal,
				select,
				first_in_batch,
				..
			} => match flattened {
				Ok(root) => {
					let entity = level_entity_handle_from_root(root, 0);
					self.state.saving.place(root, entity, sources, personal);
					let op = Operation {
						entity,
						action: Action::Spawn,
					};
					if first_in_batch {
						self.state.history.record(op);
					} else {
						self.state.history.record_grouped(op);
					}
					if select {
						if first_in_batch {
							self.ui.engine.ctx_mut().select_one(entity);
						} else {
							self.ui.engine.ctx_mut().select_many([entity], true);
						}
					}
					self.state.refresh_scene(&mut self.ui.engine);
				}
				Err(error) => toast_failure(
					&mut self.ui.engine,
					&format!("The editor couldn't duplicate the entity. {error}"),
				),
			},
			Job::ShowPersonal { showing, .. } => match flattened {
				Ok(root) => {
					let (moves, gone) = self.state.saving.shown(showing.token, &showing.entities, root);
					self.state.history.readdress(&moves);
					interaction::history::readdress(&mut self.state.applying, &moves);
					for entity in gone {
						self.state.delete(entity);
					}
				}
				Err(error) => toast_failure(
					&mut self.ui.engine,
					&format!(
						"Your personal entities of {} couldn't be shown. {error} See {}",
						showing.id,
						crate::online_docs_url("reference/editor/personal-entities#invalid-files")
					),
				),
			},
			Job::RestoreEntity { old_handle, .. } => match flattened {
				Ok(root) => {
					let moves = self.state.saving.restored(old_handle, root);
					// An application without a scene graph still shows what was below the entity, which spawned again too.
					for (below, _) in moves.iter().skip(1) {
						self.state.delete(*below);
					}
					self.state.history.readdress(&moves);
					interaction::history::readdress(&mut self.state.applying, &moves);
					let restored = level_entity_handle_from_root(root, 0);
					let more_spawns = self.state.applying.iter().any(|op| matches!(op.action, Action::Spawn));
					let additive = more_spawns || !self.ui.engine.ctx().selected.is_empty();
					self.ui.engine.ctx_mut().select_many([restored], additive);
					self.state.refresh_scene(&mut self.ui.engine);
					// Continue any remaining operations queued behind this restore in step_history.
					while !self.state.applying.is_empty() {
						let op = self.state.applying.remove(0);
						let async_restore = matches!(op.action, Action::Spawn);
						self.state.apply(&mut self.ui.engine, op);
						if async_restore {
							break;
						}
					}
				}
				Err(error) => toast_failure(
					&mut self.ui.engine,
					&format!("The editor couldn't bring the entity back. {error}"),
				),
			},
			_ => {}
		}
	}

	fn finish_write_source(
		&mut self,
		context: String,
		window: Option<Handle>,
		is_graph: bool,
		result: Result<(), String>,
	) {
		match result {
			Ok(()) => {
				if is_graph
					&& let Some(engine) = self.engine_for_window(window)
					&& let Some(graph) = engine.ctx_mut().layers.graph_mut()
				{
					graph.saved();
				}
			}
			Err(error) => {
				log::warn!("{context} {error}");
				if is_graph
					&& let Some(engine) = self.engine_for_window(window)
					&& let Some(graph) = engine.ctx_mut().layers.graph_mut()
				{
					graph.fail(error);
					engine.ctx_mut().layers.keep_open();
				}
			}
		}
	}

	/// Says that the asset `id` didn't bake with its new settings: in `window`, which shows it, or in the main one once
	/// that closed.
	fn say_bake_failed(&mut self, window: Option<Handle>, id: &str, error: &str) {
		let message = format!("'{id}' couldn't be baked with its new settings. {error}");
		let shown = window.filter(|window| self.resources.iter().any(|resource| resource.window == *window));
		if let Some(engine) = self.engine_for_window(shown) {
			toast_failure(engine, &message);
		}
	}

	/// Drops the changes in `window` that its asset can't bake with, and shows what's left.
	fn refuse_changes(&mut self, window: Option<Handle>) {
		let Some(engine) = self.engine_for_window(window) else {
			return;
		};
		let layers = &mut engine.ctx_mut().layers;
		if let Some(changes) = layers.changes_mut() {
			changes.refuse();
		}
		if let Some(model) = layers.mesh_mut().and_then(|mesh| mesh.model.as_mut())
			&& model.changes.waiting().is_empty()
		{
			model.undo();
		}
		self.check_changes(window);
	}

	/// Reads the model in `window` with the changes that wait there.
	fn check_changes(&mut self, window: Option<Handle>) {
		// Not through `engine_for_window`, which would borrow the requests too.
		let resource = self.resources.iter().find(|resource| Some(resource.window) == window);
		if let Some(layers) = resource.map(|resource| &resource.ui.engine.ctx().layers)
			&& layers.mesh().is_some()
			&& let Some((id, changes)) = layers.changes()
		{
			self.state
				.preparing
				.check_model(&self.state.inspector, window, id, changes.waiting());
		}
	}

	/// Removes the level at `root`, which a pick spawned, and lets go of it when the pointer still carries it.
	fn remove_placed(&mut self, root: Handle) {
		self.state.saving.forget(root);
		self.state.history.forget(level_entity_handle_from_root(root, 0));
		let shell = self.ui.engine.ctx_mut();
		shell.layers.close(|layer| {
			matches!(
				layer,
				Layer::Carry(interaction::carry::Carry { load: interaction::carry::Load::Spawned { root: of, .. }, .. }) if *of == root
			)
		});
		let handle = level_entity_handle_from_root(root, 0);
		shell.selected.retain(|selected| *selected != handle);
		self.state.delete(root);
	}
}
