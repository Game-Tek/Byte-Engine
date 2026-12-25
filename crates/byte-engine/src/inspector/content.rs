//! What the inspector adds to and lists from a running application's content: levels spawned from their source, the
//! IDs of stored resources, and, in development builds, the source assets themselves.
//!
//! These need parts the application creates after the inspector, so the application hands them over once they exist:
//! its spawner with [`DefaultInspector::set_spawner`], its resource manager with
//! [`DefaultInspector::set_resource_manager`]. The rules are specified under
//! [Spawning levels](/docs/reference/inspector#spawning-levels), [Resources](/docs/reference/inspector#resources),
//! [Assets](/docs/reference/inspector#assets), and [Source assets](/docs/reference/inspector#source-assets).

#![expect(
	clippy::disallowed_types,
	reason = "Not given one owner yet; see \"Give the remaining shared state one owner\" in todo.md"
)]

use std::{
	sync::{
		Arc,
		atomic::{AtomicBool, Ordering},
		mpsc::{Receiver, RecvError, RecvTimeoutError, SyncSender, TrySendError, sync_channel},
	},
	time::Duration,
};

use resource_management::{
	ResourceManager,
	asset::{Asset, ImageSetting, ResolvedImageSettings, handler::implementations::models::level::bake_level},
	resource::storage_backend::Query,
	resources::geometry::mesh::Mesh,
};

use super::DefaultInspector;
use crate::{
	core::{EntityHandle, execution::alley::Alley, handle::Handle, messaging::message_bus::MessageScope},
	gameplay::{
		Spawner,
		level::{Loaded, Placement, needs_store},
	},
	simulation::space::Transform,
};

/// The `Spawned` struct is a level [`DefaultInspector::spawn_level_in`] spawned, kept so a tool can trace the
/// entities a query finds back to the level's source.
pub struct Spawned {
	/// The level's root; deleting it removes everything the spawn added.
	pub root: Handle,
	/// The level and the prefabs it placed, which [`Loaded::placer`] reads.
	pub loaded: Loaded,
	/// The position in the source's `entities` of each entity, by spawn index.
	pub order: Vec<usize>,
}

/// How many levels transports can queue before [`DefaultInspector::request_level`] rejects new requests with
/// [`LevelSubmitError::QueueFull`].
const LEVEL_QUEUE_CAPACITY: usize = 16;

/// The `LevelSubmitError` enum reports why a level spawn request was not queued.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LevelSubmitError {
	/// The level spawn queue already holds the maximum number of pending requests.
	QueueFull,
}

/// The `LevelResponse` struct receives the result of one queued level spawn and signals abandonment when dropped.
pub struct LevelResponse {
	receiver: Receiver<Result<Handle, String>>,
	abandoned: Arc<AtomicBool>,
}

impl LevelResponse {
	/// Waits for the level spawn result up to `timeout`.
	pub fn recv_timeout(&self, timeout: Duration) -> Result<Result<Handle, String>, RecvTimeoutError> {
		self.receiver.recv_timeout(timeout)
	}

	/// Waits until the level spawn completes.
	pub fn recv(&self) -> Result<Result<Handle, String>, RecvError> {
		self.receiver.recv()
	}
}

impl Drop for LevelResponse {
	fn drop(&mut self) {
		self.abandoned.store(true, Ordering::Release);
	}
}

/// The `LevelRequest` struct is a level a transport asked to spawn, and where its result goes.
struct LevelRequest {
	source: String,
	respond: SyncSender<Result<Handle, String>>,
	abandoned: Arc<AtomicBool>,
}

/// The `LevelRequests` struct carries the levels transports on other threads ask to spawn to the application's thread,
/// where [`DefaultInspector::spawn_requested_levels`] spawns them between the tick's systems.
pub(super) struct LevelRequests {
	requests: SyncSender<LevelRequest>,
	received: utils::sync::Mutex<Receiver<LevelRequest>>,
}

impl LevelRequests {
	pub(super) fn new() -> Self {
		let (requests, received) = sync_channel(LEVEL_QUEUE_CAPACITY);
		Self {
			requests,
			received: utils::sync::Mutex::new(received),
		}
	}
}

impl DefaultInspector {
	/// Gives the inspector the spawner levels spawn with, replacing any earlier one.
	///
	/// Give it the same spawner the application spawns its own levels with, so a spawned level knows the
	/// application's kinds. Next, spawn with [`Self::spawn_level`] or [`Self::spawn_loaded`].
	pub fn set_spawner(&self, spawner: Arc<Spawner>) {
		*self.spawner.lock() = Some(spawner);
	}

	/// Spawns the level whose source is `source`, the JSON a `.level` file holds, and returns the level's root.
	///
	/// The level's entities take the handles after the root, one each, parents first and otherwise in the source's
	/// order; [`level_entity_handle_from_root`](crate::gameplay::level::level_entity_handle_from_root) finds the
	/// `n`-th from the root, and the entities of the prefabs its instances place follow. Delete the root to remove
	/// them all. Prefabs load from the resource manager. The components decode on `alley` and publish on the calling
	/// thread, so call it from the application's thread with
	/// [`GraphicsApplication::alley_mut`](crate::application::graphics::GraphicsApplication::alley_mut). A transport on
	/// another thread asks with [`Self::request_level`] instead.
	pub fn spawn_level(&self, source: &str, alley: &mut Alley) -> Result<Handle, String> {
		self.spawn_level_in(&self.world, source, Placement::default(), alley)
			.map(|spawned| spawned.root)
	}

	/// Queues the level whose source is `source` for the application to spawn, as [`Self::spawn_level`] spawns it, and
	/// returns where its root or error arrives.
	///
	/// Use it from a transport's own thread, such as the HTTP inspector's: a spawn runs on the application's thread,
	/// between ticks' systems, so nothing in the tick sees a level half spawned. The application spawns queued levels
	/// at the start of its next tick through [`Self::spawn_requested_levels`], so wake its loop after queueing. When the
	/// queue is full, this returns [`LevelSubmitError::QueueFull`] immediately instead of blocking the transport thread.
	pub fn request_level(&self, source: String) -> Result<LevelResponse, LevelSubmitError> {
		let (respond, receiver) = sync_channel(1);
		let abandoned = Arc::new(AtomicBool::new(false));
		match self.level_requests.requests.try_send(LevelRequest {
			source,
			respond,
			abandoned: Arc::clone(&abandoned),
		}) {
			Ok(()) => Ok(LevelResponse { receiver, abandoned }),
			Err(TrySendError::Full(_)) => Err(LevelSubmitError::QueueFull),
			Err(TrySendError::Disconnected(_)) => {
				unreachable!("LevelRequests owns its request receiver for its entire lifetime")
			}
		}
	}

	/// Spawns every level transports queued with [`Self::request_level`], decoding on `alley`, and sends each its root
	/// or error.
	///
	/// Requests whose caller already dropped its [`LevelResponse`] (for example after an HTTP timeout) are skipped
	/// before loading prefabs or spawning entities. The application calls it once a tick, before its tick code, with its
	/// own alley.
	pub fn spawn_requested_levels(&self, alley: &mut Alley) {
		// Collected first, so the queue isn't locked while a level spawns.
		let requests = self.level_requests.received.lock().try_iter().collect::<Vec<_>>();
		for request in requests {
			if request.abandoned.load(Ordering::Acquire) {
				continue;
			}
			let _ = request.respond.try_send(self.spawn_level(&request.source, alley));
		}
	}

	/// Spawns the level whose source is `source` into `scope`, at `placement`, as [`Self::spawn_level`] spawns into
	/// the world, and returns what a tool needs to trace a spawned entity back to the source.
	///
	/// Use it to show a level apart from the game's world, such as on an editor's preview stage, where no game system
	/// follows its components. Next, find what placed an entity with [`Loaded::placer`] and [`Spawned::order`].
	pub fn spawn_level_in(
		&self,
		scope: &MessageScope,
		source: &str,
		placement: Placement,
		alley: &mut Alley,
	) -> Result<Spawned, String> {
		const FAILURE: &str = "The level could not be spawned.";
		let spawner = self.spawner(FAILURE)?;
		let (level, payload, order) = bake_level(source.as_bytes()).map_err(|cause| format!("{FAILURE} {cause}"))?;
		let needs_store = needs_store(&level);
		let mut loaded = Loaded::level("the inspector's level", level, payload);
		if needs_store {
			loaded = self.on_store(FAILURE, |store| loaded.complete(store))?;
		}
		let root = spawner.spawn(scope, &loaded, placement, alley)?;
		Ok(Spawned { root, loaded, order })
	}

	/// Loads the level or prefab `id` with every prefab it reaches, to spawn with [`Self::spawn_loaded`].
	///
	/// It reads the store on the calling thread and waits for it, and a development build bakes what's missing or
	/// stale first, which can take seconds. Call it off the frame, such as from a thread of an editor's own.
	pub fn load_level(&self, id: &str) -> Result<Loaded, String> {
		self.on_store(&format!("'{id}' could not be loaded."), |store| Loaded::load(store, id))
	}

	/// Spawns the `loaded` level or prefab at `transform` and returns the spawn's root.
	///
	/// A prefab takes its parameters' defaults. Use it to drop a prefab from [`Self::load_level`] into a running
	/// application, such as one picked among an editor's [`Self::assets`]. Delete the root to remove it. The
	/// components decode on `alley`, as [`Self::spawn_level`]'s do, so call it from the application's thread.
	pub fn spawn_loaded(&self, loaded: &Loaded, transform: Transform, alley: &mut Alley) -> Result<Handle, String> {
		let spawner = self.spawner("The level could not be spawned.")?;
		spawner.spawn(&self.world, loaded, Placement::at(transform), alley)
	}

	/// Returns the spawner the application gave, or the error that says to give one.
	fn spawner(&self, failure: &str) -> Result<Arc<Spawner>, String> {
		self.spawner.lock().clone().ok_or_else(|| {
			format!("{failure} The most likely cause is that the application gave the inspector no spawner. Call `DefaultInspector::set_spawner` with the application's spawner at setup.")
		})
	}

	/// Gives the inspector the resource manager [`Self::resources`] lists resources from. Only the first call takes
	/// effect, since an application has one resource manager.
	pub fn set_resource_manager(&self, resources: EntityHandle<ResourceManager>) {
		let _ = self.resource_manager.set(resources);
	}

	/// Returns every asset that is, or can bake to, a resource of one of `classes`, such as `Mesh`, once each, in ID
	/// order, and says which are baked. It bakes nothing.
	///
	/// Use it to let a person browse what they can use, such as in an editor's palette. An application that bakes
	/// nothing, such as a release build, lists what its store holds. It walks the asset directory on the calling
	/// thread, once for all the classes, so ask for them together, and only when a list is wanted. Next, use the
	/// picked one, such as with [`Self::mesh`] or [`Self::load_level`], which bakes it when it's missing or stale. The
	/// rules are specified under [Assets](/docs/reference/inspector#assets).
	pub fn assets(&self, classes: &[&str]) -> Result<Vec<Asset>, String> {
		self.on_store("Assets could not be listed.", |store| async move {
			#[cfg(debug_assertions)]
			{
				let classes: Vec<String> = classes.iter().map(|class| (*class).to_owned()).collect();
				let listed = store
					.on_assets(async move |workers| {
						let classes: Vec<&str> = classes.iter().map(String::as_str).collect();
						workers.manager().assets(&classes).await
					})
					.await;
				if let Some(assets) = listed {
					return assets;
				}
			}
			let mut assets = Vec::new();
			for class in classes {
				let stored = query_all(store, class).await?;
				assets.extend(stored.into_iter().map(|id| Asset {
					id,
					classes: vec![(*class).to_owned()],
					baked: true,
				}));
			}
			assets.sort_unstable_by(|a, b| a.id.cmp(&b.id));
			Ok(assets)
		})
	}

	/// Returns the class of the resource `id`, such as `Mesh`, which a development build bakes first when it's missing or
	/// stale.
	///
	/// Use it to bake an asset from [`Self::assets`] and learn which of its classes it is. Baking can take seconds, so
	/// call it off the frame.
	pub fn class(&self, id: &str) -> Result<String, String> {
		self.on_store(&format!("'{id}' could not be read."), |store| async {
			store.class(id).await.map_err(|error| format!("'{id}' could not be read. {error}"))
		})
	}

	/// Returns the ID of every stored resource of `class`, such as `Mesh`, in ID order. A development build's store holds
	/// only what was baked; list with [`Self::assets`] what can still bake too.
	///
	/// It reads the resource store on a thread of its own and waits for it, so call it when a list is wanted, such as
	/// when an editor opens its asset palette, not every frame.
	pub fn resources(&self, class: &str) -> Result<Vec<String>, String> {
		self.on_store("Resources could not be listed.", |store| query_all(store, class))
	}

	/// Returns the stored mesh `id` without its geometry: its primitives, with their counts, bounds, and materials,
	/// such as to describe the mesh in an editor or frame it with [`Mesh::bounding_box`].
	///
	/// It reads the store on a thread of its own and waits for it, like [`Self::resources`], and a development build
	/// bakes the mesh first when it's missing or stale. See [Resources](/docs/reference/inspector#resources).
	pub fn mesh(&self, id: &str) -> Result<Mesh, String> {
		let failure = format!("The mesh '{id}' could not be read.");
		self.on_store(&failure, |store| async {
			let mesh = store
				.request::<Mesh>(id)
				.await
				.map_err(|error| format!("{failure} {error}"))?;
			Ok(mesh.into_resource())
		})
	}

	/// Returns the pixels of the [thumbnail](/docs/reference/assets#thumbnails) of the stored image, material, variant,
	/// or mesh `id`, decoded from the BC7 it's stored in: 128 by 128 RGBA8, sRGB encoded, rows from the top. A
	/// development build bakes the thumbnail first when it's missing or stale; a release build bakes none, so it finds
	/// only what a debug bake stored.
	///
	/// It reads the store on a thread of its own and waits for it, like [`Self::resources`], and drawing a thumbnail
	/// can take as long as baking its source, so call it off the frame, such as from an editor's loader thread.
	pub fn thumbnail(&self, id: &str) -> Result<Vec<u8>, String> {
		use resource_management::resources::thumbnail::{Thumbnail, decode_thumbnail, thumbnail_id};
		let failure = format!("The thumbnail of '{id}' could not be read.");
		self.on_store(&failure, |store| async {
			let mut thumbnail = store
				.request::<Thumbnail>(&thumbnail_id(id))
				.await
				.map_err(|error| format!("{failure} {error:?}"))?;
			let payload = thumbnail
				.load(resource_management::resource::ReadTargetsMut::backing_storage())
				.await
				.map_err(|_| {
					format!("{failure} The most likely cause is an unreadable resource store. Check the resources directory.")
				})?;
			let stored = payload.buffer().ok_or_else(|| {
				format!("{failure} The most likely cause is a store that doesn't keep payloads in memory. Bake it again.")
			})?;
			decode_thumbnail(stored).map_err(|cause| format!("{failure} {cause}"))
		})
	}

	/// Returns the ID of every source asset whose name ends in `.{extension}`, such as `bemx`, in ID order, in a
	/// development build.
	///
	/// It reads the asset directory on a thread of its own and waits for it, like [`Self::resources`]. Next, read one
	/// with [`Self::read_source_asset`]. The rules are specified under
	/// [Source assets](/docs/reference/inspector#source-assets).
	pub fn source_assets(&self, extension: &str) -> Result<Vec<String>, String> {
		let suffix = format!(".{extension}");
		let mut ids = self.on_assets("Source assets could not be listed.", async |assets| assets.sources().await)?;
		ids.retain(|id| id.ends_with(&suffix));
		Ok(ids)
	}

	/// Returns every folder under the asset directory that holds a source asset, in a development build: `/` for the
	/// asset directory itself, then each folder's ID with a trailing `/`, such as `levels/`, in ID order.
	///
	/// Use it to let a person pick where a new source asset goes, then write it with [`Self::write_source_asset`].
	pub fn source_folders(&self) -> Result<Vec<String>, String> {
		let ids = self.on_assets("Source folders could not be listed.", async |assets| assets.sources().await)?;
		Ok(folders_of(&ids))
	}

	/// Returns the bytes of the source asset `id`, unchanged, in a development build: a `.bemx` graph's text or a PNG
	/// image's encoded pixels alike. Next, write a changed text back with [`Self::write_source_asset`].
	pub fn read_source_asset(&self, id: &str) -> Result<Vec<u8>, String> {
		let id = id.to_owned();
		self.on_assets("The source asset could not be read.", async move |assets| {
			assets.read_source(&id).await
		})
	}

	/// Replaces the text of the source asset `id`, creating it when missing, in a development build.
	///
	/// The application then bakes again what read it, as after any source change. Only in-process tools write: the
	/// HTTP inspector has no authentication, so it never calls this.
	pub fn write_source_asset(&self, id: &str, text: &str) -> Result<(), String> {
		let (id, text) = (id.to_owned(), text.to_owned());
		self.on_assets("The source asset could not be written.", async move |assets| {
			assets.write_source(&id, text.as_bytes()).await
		})
	}

	/// Returns what the standalone image source `id` bakes with: its semantic, the settings in effect, and whether it
	/// has a sidecar of its own, in a development build. Next, change one with [`Self::set_image_setting`]. The rules
	/// are specified under [Source assets](/docs/reference/inspector#source-assets).
	pub fn image_settings(&self, id: &str) -> Result<ResolvedImageSettings, String> {
		let id = id.to_owned();
		self.on_assets("The image settings could not be read.", async move |assets| {
			assets.image_settings(&id).await
		})
	}

	/// Sets `setting` in the sidecar of the standalone image source `id`, creating the sidecar when it's missing, in a
	/// development build. The application then bakes the image again, as after any source change.
	pub fn set_image_setting(&self, id: &str, setting: ImageSetting) -> Result<(), String> {
		let id = id.to_owned();
		self.on_assets("The image setting could not be changed.", async move |assets| {
			assets.set_image_setting(&id, setting).await
		})
	}

	/// Runs `operation` on the application's asset manager.
	fn on_assets<T: Send + 'static>(
		&self,
		failure: &str,
		operation: impl AsyncFnOnce(&resource_management::asset::manager::AssetManager) -> Result<T, String> + Send + 'static,
	) -> Result<T, String> {
		self.on_store(failure, |store| with_assets(store, operation))
	}

	/// Runs `operation` on the application's resource manager, on the calling thread under a runtime of its own, and
	/// waits for it.
	///
	/// The store reads files asynchronously, so the operation needs a runtime. A caller that already drives one, such
	/// as a task on another runtime, holds up that runtime's other tasks until this returns. `failure` begins the errors
	/// that keep it from running at all.
	fn on_store<'s, T, F>(&'s self, failure: &str, operation: impl FnOnce(&'s ResourceManager) -> F) -> Result<T, String>
	where
		F: Future<Output = Result<T, String>>,
	{
		let store = self.resource_manager.get().ok_or_else(|| {
			format!(
				"{failure} The most likely cause is that the application has no resource manager. Use the inspector of a graphics application."
			)
		})?;
		let runtime = compio::runtime::Runtime::new().map_err(|error| {
			format!(
				"{failure} The most likely cause is that the process ran out of file handles, since each runtime opens one for its event queue: {error}. Close other applications, or raise the open file limit, such as with `ulimit -n 10240`."
			)
		})?;
		runtime.block_on(operation(store))
	}
}

/// Runs `operation` with the asset manager that reaches `store`'s source assets, on the thread that keeps it, or
/// returns the error a build without one gives.
async fn with_assets<T: Send + 'static>(
	store: &ResourceManager,
	operation: impl AsyncFnOnce(&resource_management::asset::manager::AssetManager) -> Result<T, String> + Send + 'static,
) -> Result<T, String> {
	#[cfg(debug_assertions)]
	{
		store
			.on_assets(async move |workers| operation(workers.manager()).await)
			.await
			.unwrap_or_else(|| {
				Err("The application bakes nothing on demand. The most likely cause is that it runs without an asset directory. Set `assets.path` to the source asset directory.".to_string())
			})
	}
	#[cfg(not(debug_assertions))]
	{
		let _ = (store, operation);
		Err("Source assets are unavailable. The most likely cause is a release build, which doesn't read source assets. Use a development build.".to_string())
	}
}

/// Reads every page of the IDs of `class`'s resources, sorted.
async fn query_all(resources: &ResourceManager, class: &str) -> Result<Vec<String>, String> {
	let mut ids = Vec::new();
	let mut query = Query::new(class);
	loop {
		let page = resources.query_ids(query.clone()).await.map_err(|error| {
			format!(
				"Resources could not be listed. The most likely cause is an unreadable resource store: {error:?}. Check the resources directory."
			)
		})?;
		ids.extend(page.items);
		match page.cursor {
			Some(cursor) => query.cursor = Some(cursor),
			None => break,
		}
	}
	ids.sort_unstable();
	Ok(ids)
}

/// The folders that hold the files `ids` name, at any depth: `/` for the top folder, then each folder's path with a
/// trailing `/`, in order, each once.
fn folders_of(ids: &[String]) -> Vec<String> {
	let mut folders = vec!["/".to_owned()];
	for id in ids {
		// Every `/` in an ID ends a folder that holds it: `a/b/c.png` is in `a/` and `a/b/`.
		for (end, _) in id.match_indices('/') {
			folders.push(id[..=end].to_owned());
		}
	}
	folders[1..].sort_unstable();
	folders.dedup();
	folders
}

#[cfg(test)]
mod tests {
	use super::*;
	use crate::configuration::Configuration;
	use crate::core::messaging::message_bus::MessageBus;
	use crate::core::metrics::Metrics;

	/// An inspector over a fresh world, and the world.
	fn inspector() -> (DefaultInspector, crate::core::messaging::message_bus::MessageScope) {
		let message_bus = MessageBus::default();
		message_bus.observe().expect("attach test message observer");
		let world = message_bus.new_scope("content-test-world");
		let inspector = DefaultInspector::new(
			crate::core::standalone::channel(),
			Configuration::new(),
			world.clone(),
			Arc::new(Metrics::new()),
		);
		(inspector, world)
	}

	const LEVEL: &str = r#"{ "entities": [
		{ "id": "crate", "components": { "name": "crate", "transform": { "position": [1, 2, 3] } } },
		{ "parent": "crate", "components": { "name": "lid", "transform": {} } },
	] }"#;

	#[test]
	fn a_spawned_level_places_its_entities_after_its_root() {
		let (inspector, _world) = inspector();
		inspector.set_spawner(Arc::new(Spawner::with_engine_kinds()));

		let root = inspector
			.spawn_level(LEVEL, &mut Alley::with_parallelism(2))
			.expect("spawn the level");

		let entities = inspector.entities(None, None);
		let named = |name: &str| {
			entities
				.iter()
				.find(|entity| entity.name() == name)
				.map(|entity| entity.handle())
		};
		assert_eq!(named("crate"), Some(Handle::from_id(root.id() + 1)));
		assert_eq!(named("lid"), Some(Handle::from_id(root.id() + 2)));
	}

	#[test]
	fn a_level_spawns_nothing_without_a_spawner_or_when_it_does_not_bake() {
		let (inspector, _world) = inspector();
		let mut alley = Alley::with_parallelism(2);
		assert!(inspector.spawn_level(LEVEL, &mut alley).unwrap_err().contains("set_spawner"));

		inspector.set_spawner(Arc::new(Spawner::with_engine_kinds()));
		assert!(
			inspector
				.spawn_level(r#"{ "entities": [{ "parent": "missing" }] }"#, &mut alley)
				.is_err()
		);
		assert!(inspector.entities(None, None).is_empty());
	}

	// Installing an asset manager over a store is a development-build feature.
	#[cfg(debug_assertions)]
	#[test]
	fn source_assets_are_listed_by_extension_read_as_bytes_and_written() {
		let (inspector, _world) = inspector();
		let directory = std::env::temp_dir().join(format!(
			"inspector-source-assets-{}-{}",
			std::process::id(),
			// Nanoseconds, because `SystemTime`'s debug text holds characters Windows rejects in file names.
			std::time::SystemTime::now()
				.duration_since(std::time::UNIX_EPOCH)
				.unwrap()
				.as_nanos()
		));
		std::fs::create_dir_all(directory.join("materials")).unwrap();
		std::fs::write(directory.join("materials/floor.bemx"), "{ nodes: [] }").unwrap();
		std::fs::write(directory.join("materials/floor.png"), [0u8, 159, 146, 150]).unwrap();
		let store = ResourceManager::hosted(resource_management::resource::storage_backend::MemoryStorageBackend::new());
		store.install_assets(
			resource_management::asset::storage_backend::FileStorageBackend::new(directory.clone()),
			|_| {},
		);
		inspector.set_resource_manager(EntityHandle::from(store));

		assert_eq!(inspector.source_assets("bemx").unwrap(), ["materials/floor.bemx"]);
		assert_eq!(inspector.read_source_asset("materials/floor.bemx").unwrap(), b"{ nodes: [] }");
		assert_eq!(
			inspector.read_source_asset("materials/floor.png").unwrap(),
			[0u8, 159, 146, 150]
		);

		inspector.write_source_asset("materials/wall.bemx", "{ nodes: [1] }").unwrap();
		assert_eq!(
			inspector.source_assets("bemx").unwrap(),
			["materials/floor.bemx", "materials/wall.bemx"]
		);
		assert_eq!(inspector.read_source_asset("materials/wall.bemx").unwrap(), b"{ nodes: [1] }");
		assert!(inspector.write_source_asset("../outside.bemx", "{}").is_err());

		std::fs::remove_dir_all(directory).unwrap();
	}

	#[test]
	fn folders_list_the_top_folder_then_every_folder_that_holds_a_file_once() {
		let ids = ["b/c/d.png", "a.bemx", "b/e.level", "b/c/f.png"].map(String::from);
		assert_eq!(folders_of(&ids), ["/", "b/", "b/c/"]);
	}

	// Installing an asset manager over a store is a development-build feature.
	#[cfg(debug_assertions)]
	#[test]
	fn assets_lists_files_that_never_baked_and_nothing_unbaked_without_an_asset_directory() {
		let hosted = || ResourceManager::hosted(resource_management::resource::storage_backend::MemoryStorageBackend::new());
		let (without_sources, _world) = inspector();
		without_sources.set_resource_manager(EntityHandle::from(hosted()));
		assert_eq!(without_sources.assets(&["Prefab"]).unwrap(), []);

		let directory = std::env::temp_dir().join(format!("inspector-assets-{}", std::process::id()));
		std::fs::create_dir_all(&directory).unwrap();
		std::fs::write(directory.join("crate.prefab"), "{ entities: [] }").unwrap();
		let store = hosted();
		store.install_assets(
			resource_management::asset::storage_backend::FileStorageBackend::new(directory.clone()),
			|assets| {
				assets.add_asset_handler(resource_management::asset::handler::implementations::models::prefab::PrefabAssetHandler {});
			},
		);
		let (inspector, _world) = inspector();
		inspector.set_resource_manager(EntityHandle::from(store));
		let prefab = |baked| {
			vec![Asset {
				id: "crate.prefab".to_owned(),
				classes: vec!["Prefab".to_owned()],
				baked,
			}]
		};

		assert_eq!(inspector.assets(&["Prefab"]).unwrap(), prefab(false));
		assert_eq!(inspector.class("crate.prefab").unwrap(), "Prefab");
		assert_eq!(inspector.assets(&["Prefab"]).unwrap(), prefab(true));
		std::fs::remove_dir_all(directory).unwrap();
	}

	#[test]
	fn resources_are_not_listed_without_a_resource_manager() {
		let (inspector, _world) = inspector();
		assert!(inspector.resources("Mesh").is_err());
		assert!(inspector.source_assets("bemx").is_err());
		assert!(inspector.write_source_asset("materials/floor.bemx", "{}").is_err());
	}

	#[test]
	fn request_level_returns_queue_full_instead_of_blocking_and_skips_abandoned_requests() {
		let (inspector, _world) = inspector();
		inspector.set_spawner(Arc::new(Spawner::with_engine_kinds()));

		let mut responses = Vec::new();
		for _ in 0..LEVEL_QUEUE_CAPACITY {
			responses.push(inspector.request_level(LEVEL.to_owned()).expect("queue fits capacity"));
		}
		assert!(matches!(
			inspector.request_level(LEVEL.to_owned()),
			Err(LevelSubmitError::QueueFull)
		));

		// Drop every response before the application ticks so all queued levels are abandoned.
		drop(responses);
		inspector.spawn_requested_levels(&mut Alley::with_parallelism(2));
		assert!(
			inspector.entities(None, None).is_empty(),
			"abandoned level requests must be skipped without spawning"
		);

		// A fresh request whose caller stays connected spawns normally.
		let live = inspector.request_level(LEVEL.to_owned()).expect("queue drained");
		inspector.spawn_requested_levels(&mut Alley::with_parallelism(2));
		assert!(live.recv().expect("response sent").is_ok());
		assert!(!inspector.entities(None, None).is_empty());
	}
}
