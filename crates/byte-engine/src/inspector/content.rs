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
	collections::VecDeque,
	sync::{
		Arc, Condvar, Mutex as StdMutex,
		atomic::{AtomicBool, Ordering},
		mpsc::{Receiver, RecvError, RecvTimeoutError, SyncSender, TryRecvError, TrySendError, sync_channel},
	},
	thread::JoinHandle,
	time::Duration,
};

use resource_management::{
	ResourceManager,
	asset::{
		Asset, ModelSource, ResolvedImageSettings,
		handler::implementations::models::level::bake_level,
		import::{DropCheck, FileImport, ImportPlan, ModelPart},
		rename::Renamed,
		settings::SettingChange,
	},
	processing::processors::Preview,
	resource::storage_backend::Query,
	resources::geometry::mesh::Mesh,
};

use super::{DefaultInspector, EventSignal};
use crate::{
	core::{EntityHandle, execution::alley::Alley, handle::Handle, messaging::message_bus::MessageScope},
	gameplay::{
		Spawner,
		level::{Loaded, Placement, needs_store},
	},
	simulation::space::Transform,
};

/// Priority lane for [`AssetWorker`] jobs; interactive work always preempts background work (such as thumbnails).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum AssetPriority {
	/// User-initiated reads, writes, listings, mesh opens, and saves.
	Interactive,
	/// Speculative background work such as palette thumbnails.
	Background,
}

/// The `AsyncRequest` struct receives the result of one background [`DefaultInspector`] asset/store operation and
/// cancels it if dropped before execution begins.
pub struct AsyncRequest<T> {
	receiver: Receiver<Result<T, String>>,
	abandoned: Arc<AtomicBool>,
}

impl<T> AsyncRequest<T> {
	/// Returns an already-failed request without touching the worker.
	fn failed(error: String) -> Self {
		let (tx, receiver) = sync_channel(1);
		let _ = tx.try_send(Err(error));
		Self {
			receiver,
			abandoned: Arc::new(AtomicBool::new(false)),
		}
	}

	/// Polls for completion without blocking.
	pub fn try_recv(&self) -> Result<Result<T, String>, TryRecvError> {
		self.receiver.try_recv()
	}

	/// Waits until the operation completes.
	pub fn recv(&self) -> Result<T, String> {
		self.receiver.recv().unwrap_or_else(|_| {
			Err("The inspector asset worker stopped before answering. The most likely cause is application shutdown.".to_string())
		})
	}

	/// Waits up to `timeout` for completion.
	pub fn recv_timeout(&self, timeout: Duration) -> Result<Result<T, String>, RecvTimeoutError> {
		self.receiver.recv_timeout(timeout)
	}
}

impl<T> Drop for AsyncRequest<T> {
	fn drop(&mut self) {
		self.abandoned.store(true, Ordering::Release);
	}
}

/// Extracts `(domain, parent, graph)` from raw `.bema` JSON5 bytes; `graph` is `None` for variants.
fn parse_bema_header(bytes: &[u8]) -> Option<(Option<String>, Option<String>, Option<String>)> {
	let text = std::str::from_utf8(bytes).ok()?;
	let value = resource_management::asset::parse_json(text).ok()?;
	let domain = value.get("domain").and_then(serde_json::Value::as_str).map(str::to_owned);
	let parent = value.get("parent").and_then(serde_json::Value::as_str).map(str::to_owned);
	let graph = if parent.is_some() {
		None
	} else {
		value.get("graph").and_then(serde_json::Value::as_str).map(str::to_owned)
	};
	Some((domain, parent, graph))
}

/// Summary of one `.bema` material source file's header (root graph, variant flag, and decal domain).
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize)]
pub struct MaterialHeader {
	/// Asset ID of the `.bema` file.
	pub id: String,
	/// Graph ID referenced by a root material, or `None` for a variant.
	pub graph: Option<String>,
	/// Whether the `.bema` file declares a `parent` (making it a material variant).
	pub is_variant: bool,
	/// Whether this material or variant resolves to the `Decal` material domain.
	pub is_decal: bool,
}

/// One queued job executed on [`AssetWorker`]'s persistent `compio` runtime.
struct AssetJob {
	abandoned: Arc<AtomicBool>,
	run: Box<dyn FnOnce(&ResourceManager, &compio::runtime::Runtime) + Send>,
}

/// Shared two-lane priority queue backing [`AssetWorker`].
#[derive(Default)]
struct AssetQueue {
	interactive: VecDeque<AssetJob>,
	background: VecDeque<AssetJob>,
	closed: bool,
}

/// Persistent single-runtime worker executing all [`DefaultInspector`] store and source-asset requests off-thread
/// without allocating a new `compio::Runtime` per call.
pub(super) struct AssetWorker {
	queue: Arc<(StdMutex<AssetQueue>, Condvar)>,
	signal: Arc<EventSignal>,
	thread: Option<JoinHandle<()>>,
}

impl AssetWorker {
	fn start(resources: EntityHandle<ResourceManager>, signal: Arc<EventSignal>) -> Result<Self, String> {
		let queue = Arc::new((StdMutex::new(AssetQueue::default()), Condvar::new()));
		let worker_queue = Arc::clone(&queue);
		let worker_signal = Arc::clone(&signal);
		let thread = std::thread::Builder::new()
			.name("Inspector assets".to_owned())
			.spawn(move || {
				let runtime = match compio::runtime::Runtime::new() {
					Ok(runtime) => runtime,
					Err(error) => {
						log::error!(
							"Inspector asset worker could not create its async runtime: {error}. Close other applications or raise the open file limit."
						);
						return;
					}
				};
				loop {
					let job = {
						let (lock, condvar) = &*worker_queue;
						let mut state = lock.lock().unwrap_or_else(|p| p.into_inner());
						loop {
							if let Some(job) = state.interactive.pop_front().or_else(|| state.background.pop_front()) {
								break Some(job);
							}
							if state.closed {
								break None;
							}
							state = condvar.wait(state).unwrap_or_else(|p| p.into_inner());
						}
					};
					let Some(job) = job else {
						break;
					};
					if job.abandoned.load(Ordering::Acquire) {
						continue;
					}
					(job.run)(&resources, &runtime);
					worker_signal.notify();
				}
			})
			.map_err(|error| {
				format!(
					"Inspector asset worker could not start: {error}. The most likely cause is a system out of threads. Close other applications."
				)
			})?;
		Ok(Self {
			queue,
			signal,
			thread: Some(thread),
		})
	}

	fn submit<T, F>(&self, priority: AssetPriority, operation: F) -> AsyncRequest<T>
	where
		T: Send + 'static,
		F: FnOnce(&ResourceManager, &compio::runtime::Runtime) -> Result<T, String> + Send + 'static,
	{
		let (respond, receiver) = sync_channel(1);
		let abandoned = Arc::new(AtomicBool::new(false));
		let job = AssetJob {
			abandoned: Arc::clone(&abandoned),
			run: Box::new(move |resources, runtime| {
				let result = operation(resources, runtime);
				let _ = respond.try_send(result);
			}),
		};
		let (lock, condvar) = &*self.queue;
		let mut state = lock.lock().unwrap_or_else(|p| p.into_inner());
		if state.closed {
			return AsyncRequest::failed(
				"The inspector asset worker is closing. The most likely cause is application shutdown.".to_string(),
			);
		}
		match priority {
			AssetPriority::Interactive => state.interactive.push_back(job),
			AssetPriority::Background => state.background.push_back(job),
		}
		condvar.notify_one();
		let _ = &self.signal;
		AsyncRequest { receiver, abandoned }
	}
}

impl Drop for AssetWorker {
	fn drop(&mut self) {
		let (lock, condvar) = &*self.queue;
		{
			let mut state = lock.lock().unwrap_or_else(|p| p.into_inner());
			state.closed = true;
			state.interactive.clear();
			state.background.clear();
		}
		condvar.notify_all();
		if let Some(thread) = self.thread.take() {
			let _ = thread.join();
		}
	}
}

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
	/// Checks for the level spawn result without blocking.
	pub fn try_recv(&self) -> Result<Result<Handle, String>, TryRecvError> {
		self.receiver.try_recv()
	}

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

/// Payload carried by a queued [`LevelRequest`].
enum LevelRequestKind {
	Source(String),
	Loaded { loaded: Loaded, transform: Transform },
}

/// The `LevelRequest` struct is a level a transport asked to spawn, and where its result goes.
struct LevelRequest {
	kind: LevelRequestKind,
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
		self.enqueue_level_request(LevelRequestKind::Source(source))
	}

	/// Queues an already-loaded level or prefab to spawn at `transform` on the application's next tick.
	pub fn request_spawn_loaded(&self, loaded: Loaded, transform: Transform) -> Result<LevelResponse, LevelSubmitError> {
		self.enqueue_level_request(LevelRequestKind::Loaded { loaded, transform })
	}

	fn enqueue_level_request(&self, kind: LevelRequestKind) -> Result<LevelResponse, LevelSubmitError> {
		let (respond, receiver) = sync_channel(1);
		let abandoned = Arc::new(AtomicBool::new(false));
		match self.level_requests.requests.try_send(LevelRequest {
			kind,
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

	/// Spawns every level transports queued with [`Self::request_level`] or [`Self::request_spawn_loaded`], decoding on
	/// `alley`, and sends each its root or error.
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
			let result = match request.kind {
				LevelRequestKind::Source(source) => self.spawn_level(&source, alley),
				LevelRequestKind::Loaded { loaded, transform } => self.spawn_loaded(&loaded, transform, alley),
			};
			let _ = request.respond.try_send(result);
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
		if self.resource_manager.set(resources.clone()).is_ok()
			&& let Ok(worker) = AssetWorker::start(resources, Arc::clone(&self.event_signal))
		{
			let _ = self.asset_worker.set(worker);
		}
	}

	/// Non-blocking version of [`Self::load_level`] executed on the interactive asset lane.
	pub fn load_level_async(&self, id: &str) -> AsyncRequest<Loaded> {
		let id = id.to_owned();
		let failure = format!("'{id}' could not be loaded.");
		self.submit_store(AssetPriority::Interactive, &failure, move |store, runtime| {
			runtime.block_on(Loaded::load(store, &id))
		})
	}

	/// Non-blocking version of [`Self::assets`] executed on the interactive asset lane.
	pub fn assets_async(&self, classes: &[&str]) -> AsyncRequest<Vec<Asset>> {
		let classes: Vec<String> = classes.iter().map(|class| (*class).to_owned()).collect();
		self.submit_store(
			AssetPriority::Interactive,
			"Assets could not be listed.",
			move |store, runtime| {
				runtime.block_on(async move {
					#[cfg(debug_assertions)]
					{
						let debug_classes = classes.clone();
						let listed = store
							.on_assets(async move |workers| {
								let refs: Vec<&str> = debug_classes.iter().map(String::as_str).collect();
								workers.manager().assets(&refs).await
							})
							.await?;
						if let Some(assets) = listed {
							return assets;
						}
					}
					let mut assets = Vec::new();
					for class in &classes {
						let stored = query_all(store, class).await?;
						assets.extend(stored.into_iter().map(|id| Asset {
							id,
							classes: vec![class.clone()],
							baked: true,
						}));
					}
					assets.sort_unstable_by(|a, b| a.id.cmp(&b.id));
					Ok(assets)
				})
			},
		)
	}

	/// Returns every asset that is, or can bake to, a resource of one of `classes`, such as `Mesh`, once each, in ID
	/// order, and says which are baked. It bakes nothing.
	pub fn assets(&self, classes: &[&str]) -> Result<Vec<Asset>, String> {
		self.assets_async(classes).recv()
	}

	/// Non-blocking version of [`Self::class`] executed on the interactive asset lane.
	pub fn class_async(&self, id: &str) -> AsyncRequest<String> {
		let id = id.to_owned();
		let failure = format!("'{id}' could not be read.");
		self.submit_store(AssetPriority::Interactive, &failure, move |store, runtime| {
			runtime.block_on(async {
				store
					.class(&id)
					.await
					.map_err(|error| format!("'{id}' could not be read. {error}"))
			})
		})
	}

	/// Returns the class of the resource `id`, such as `Mesh`, which a development build bakes first when it's missing or
	/// stale.
	pub fn class(&self, id: &str) -> Result<String, String> {
		self.class_async(id).recv()
	}

	/// Returns the ID of every stored resource of `class`, such as `Mesh`, in ID order.
	pub fn resources(&self, class: &str) -> Result<Vec<String>, String> {
		let class = class.to_owned();
		self.submit_store(
			AssetPriority::Interactive,
			"Resources could not be listed.",
			move |store, runtime| runtime.block_on(query_all(store, &class)),
		)
		.recv()
	}

	/// Non-blocking version of [`Self::mesh`] executed on the interactive asset lane.
	pub fn mesh_async(&self, id: &str) -> AsyncRequest<Mesh> {
		let id = id.to_owned();
		let failure = format!("The mesh '{id}' could not be read.");
		let inner_failure = failure.clone();
		self.submit_store(AssetPriority::Interactive, &failure, move |store, runtime| {
			runtime.block_on(async {
				let mesh = store
					.request::<Mesh>(&id)
					.await
					.map_err(|error| format!("{inner_failure} {error}"))?;
				Ok(mesh.into_resource())
			})
		})
	}

	/// Returns the stored mesh `id` without its geometry.
	pub fn mesh(&self, id: &str) -> Result<Mesh, String> {
		self.mesh_async(id).recv()
	}

	/// Non-blocking version of [`Self::thumbnail`] executed on the background asset lane so thumbnails never block
	/// interactive requests.
	pub fn thumbnail_async(&self, id: &str) -> AsyncRequest<Vec<u8>> {
		use resource_management::resources::thumbnail::{Thumbnail, decode_thumbnail, thumbnail_id};
		let id = id.to_owned();
		let failure = format!("The thumbnail of '{id}' could not be read.");
		let inner_failure = failure.clone();
		self.submit_store(AssetPriority::Background, &failure, move |store, runtime| {
			runtime.block_on(async {
				let mut thumbnail = store
					.request::<Thumbnail>(&thumbnail_id(&id))
					.await
					.map_err(|error| format!("{inner_failure} {error:?}"))?;
				let payload = thumbnail
					.load(resource_management::resource::ReadTargetsMut::backing_storage())
					.await
					.map_err(|_| {
						format!("{inner_failure} The most likely cause is an unreadable resource store. Check the resources directory.")
					})?;
				let stored = payload.buffer().ok_or_else(|| {
					format!("{inner_failure} The most likely cause is a store that doesn't keep payloads in memory. Bake it again.")
				})?;
				decode_thumbnail(stored).map_err(|cause| format!("{inner_failure} {cause}"))
			})
		})
	}

	/// Returns the pixels of the [thumbnail](/docs/reference/assets#thumbnails) of `id`.
	pub fn thumbnail(&self, id: &str) -> Result<Vec<u8>, String> {
		self.thumbnail_async(id).recv()
	}

	/// Non-blocking version of [`Self::source_assets`] executed on the interactive asset lane.
	pub fn source_assets_async(&self, extension: &str) -> AsyncRequest<Vec<String>> {
		let suffix = format!(".{extension}");
		self.submit_assets(
			AssetPriority::Interactive,
			"Source assets could not be listed.",
			async move |assets| {
				let mut ids = assets.sources().await?;
				ids.retain(|id| id.ends_with(&suffix));
				Ok(ids)
			},
		)
	}

	/// Returns the ID of every source asset whose name ends in `.{extension}`, such as `bemx`, in ID order.
	pub fn source_assets(&self, extension: &str) -> Result<Vec<String>, String> {
		self.source_assets_async(extension).recv()
	}

	/// Non-blocking version of [`Self::source_folders`] executed on the interactive asset lane.
	pub fn source_folders_async(&self) -> AsyncRequest<Vec<String>> {
		self.submit_assets(
			AssetPriority::Interactive,
			"Source folders could not be listed.",
			async move |assets| Ok(folders_of(&assets.sources().await?)),
		)
	}

	/// Returns every folder under the asset directory that holds a source asset.
	pub fn source_folders(&self) -> Result<Vec<String>, String> {
		self.source_folders_async().recv()
	}

	/// Non-blocking version of [`Self::read_source_asset`] executed on the interactive asset lane.
	pub fn read_source_asset_async(&self, id: &str) -> AsyncRequest<Vec<u8>> {
		let id = id.to_owned();
		self.submit_assets(
			AssetPriority::Interactive,
			"The source asset could not be read.",
			async move |assets| assets.read_source(&id).await,
		)
	}

	/// Returns the bytes of the source asset `id`, unchanged.
	pub fn read_source_asset(&self, id: &str) -> Result<Vec<u8>, String> {
		self.read_source_asset_async(id).recv()
	}

	/// Non-blocking version of [`Self::write_source_asset`] executed on the interactive asset lane.
	pub fn write_source_asset_async(&self, id: &str, contents: impl Into<Vec<u8>>) -> AsyncRequest<()> {
		let (id, contents) = (id.to_owned(), contents.into());
		self.submit_assets(
			AssetPriority::Interactive,
			"The source asset could not be written.",
			async move |assets| assets.write_source(&id, &contents).await,
		)
	}

	/// Replaces the text or bytes of the source asset `id`, creating it when missing, in a development build.
	pub fn write_source_asset(&self, id: &str, contents: impl Into<Vec<u8>>) -> Result<(), String> {
		self.write_source_asset_async(id, contents).recv()
	}

	/// Non-blocking version of [`Self::remove_source_assets`] executed on the interactive asset lane.
	pub fn remove_source_assets_async(&self, ids: Vec<String>) -> AsyncRequest<()> {
		self.submit_assets(
			AssetPriority::Interactive,
			"The source assets could not be deleted.",
			async move |assets| {
				for id in &ids {
					assets.remove_source(id).await?;
				}
				Ok(())
			},
		)
	}

	/// Deletes the source assets `ids` for good, in order, in a development build. A missing one counts as deleted.
	pub fn remove_source_assets(&self, ids: Vec<String>) -> Result<(), String> {
		self.remove_source_assets_async(ids).recv()
	}

	/// Gives the source asset `id` another `name`, and changes its ID in the sources that refer to it, in a development
	/// build; see [`AssetManager::rename_source`](resource_management::asset::manager::AssetManager::rename_source).
	pub fn rename_source_asset_async(&self, id: &str, name: &str) -> AsyncRequest<Renamed> {
		let (id, name) = (id.to_owned(), name.to_owned());
		self.submit_assets(
			AssetPriority::Interactive,
			"The source asset could not be renamed.",
			async move |assets| assets.rename_source(&id, &name).await,
		)
	}

	/// Non-blocking version of [`Self::model`] executed on the interactive asset lane, which describes the model as it would
	/// be with `changes` made.
	pub fn model_async(&self, id: &str, changes: Vec<SettingChange>) -> AsyncRequest<ModelSource> {
		let id = id.to_owned();
		self.submit_assets(
			AssetPriority::Interactive,
			"The model could not be read.",
			async move |assets| assets.model(&id, &changes).await,
		)
	}

	/// Returns what the glTF, FBX, or mesh part `id` holds and the settings it bakes with, without baking it.
	///
	/// Change its settings with [`Self::set_settings_async`].
	pub fn model(&self, id: &str) -> Result<ModelSource, String> {
		self.model_async(id, Vec::new()).recv()
	}

	/// Lists the extensions of the files [`Self::import_file_async`] takes on the interactive asset lane, in lowercase; see
	/// [`imported_extensions`](resource_management::asset::manager::AssetManager::imported_extensions).
	pub fn imported_extensions_async(&self) -> AsyncRequest<Vec<&'static str>> {
		self.submit_assets(
			AssetPriority::Interactive,
			"The types of files the project takes could not be listed.",
			async move |assets| Ok(assets.imported_extensions()),
		)
	}

	/// Checks a dropped file or folder on the interactive asset lane. See
	/// [`check_drop`](resource_management::asset::manager::AssetManager::check_drop). Next, add it with
	/// [`Self::import_file_async`].
	pub fn check_drop_async(&self, file: &std::path::Path) -> AsyncRequest<DropCheck> {
		let file = file.to_owned();
		self.submit_assets(
			AssetPriority::Interactive,
			"The file could not be read.",
			async move |assets| assets.check_drop(&file).await,
		)
	}

	/// Copies a reviewed selection on the interactive asset lane, keeping the choices from [`Self::check_drop_async`].
	pub fn import_plan_async(&self, plan: ImportPlan, folder: &str, replace: bool) -> AsyncRequest<FileImport> {
		let folder = folder.to_owned();
		self.submit_assets(
			AssetPriority::Interactive,
			"The selected files could not be added.",
			async move |assets| assets.import_plan(plan, &folder, replace).await,
		)
	}

	/// Non-blocking version of [`Self::import_file`] executed on the interactive asset lane.
	pub fn import_file_async(&self, file: &std::path::Path, folder: &str, replace: bool) -> AsyncRequest<FileImport> {
		let (file, folder) = (file.to_owned(), folder.to_owned());
		self.submit_assets(
			AssetPriority::Interactive,
			"The file could not be added.",
			async move |assets| assets.import_file(&file, &folder, replace).await,
		)
	}

	/// Copies the file at `file`, from outside the project, and the files it names into `folder` in a development build.
	///
	/// Files that exist with other contents are replaced only with `replace`; see [`FileImport::Taken`]. Next, bake it with
	/// [`Self::class`], or read its settings with [`Self::model`] or [`Self::image_settings`].
	pub fn import_file(&self, file: &std::path::Path, folder: &str, replace: bool) -> Result<FileImport, String> {
		self.import_file_async(file, folder, replace).recv()
	}

	/// Non-blocking version of [`Self::model_parts`] executed on the interactive asset lane.
	pub fn model_parts_async(&self, id: &str) -> AsyncRequest<Vec<ModelPart>> {
		let id = id.to_owned();
		self.submit_assets(
			AssetPriority::Interactive,
			"The model's parts could not be listed.",
			async move |assets| assets.model_parts(&id).await,
		)
	}

	/// Returns the [mesh parts](/docs/reference/assets/mesh-parts) made of nodes of the model `id`, in ID order.
	pub fn model_parts(&self, id: &str) -> Result<Vec<ModelPart>, String> {
		self.model_parts_async(id).recv()
	}

	/// Non-blocking version of [`Self::create_model_parts`] executed on the interactive asset lane.
	pub fn create_model_parts_async(&self, id: &str, nodes: Vec<String>) -> AsyncRequest<Vec<ModelPart>> {
		let id = id.to_owned();
		self.submit_assets(
			AssetPriority::Interactive,
			"The model's parts could not be created.",
			async move |assets| assets.create_model_parts(&id, &nodes).await,
		)
	}

	/// Makes a [mesh part](/docs/reference/assets/mesh-parts) of each of the `nodes`, by name, of the model `id`, and
	/// returns those it created. Next, bake one with [`Self::mesh`].
	pub fn create_model_parts(&self, id: &str, nodes: Vec<String>) -> Result<Vec<ModelPart>, String> {
		self.create_model_parts_async(id, nodes).recv()
	}

	/// Non-blocking version of [`Self::image_settings`] executed on the interactive asset lane.
	pub fn image_settings_async(&self, id: &str) -> AsyncRequest<ResolvedImageSettings> {
		let id = id.to_owned();
		self.submit_assets(
			AssetPriority::Interactive,
			"The image settings could not be read.",
			async move |assets| assets.image_settings(&id).await,
		)
	}

	/// Decodes the source image `id` into a picture whose longer side is at most `longest` pixels, off the calling thread.
	pub fn image_preview_async(&self, id: &str, longest: u32) -> AsyncRequest<Preview> {
		let id = id.to_owned();
		self.submit_assets(
			AssetPriority::Interactive,
			"The image could not be shown.",
			async move |assets| assets.preview(&id, longest).await,
		)
	}

	/// Returns what the standalone image source `id` bakes with.
	pub fn image_settings(&self, id: &str) -> Result<ResolvedImageSettings, String> {
		self.image_settings_async(id).recv()
	}

	/// Makes `changes` to the settings of the image, model, or mesh part `id`, in one write on the interactive asset lane;
	/// see [`set_settings`](resource_management::asset::manager::AssetManager::set_settings).
	///
	/// Read the settings back with [`Self::image_settings_async`] or [`Self::model_async`].
	pub fn set_settings_async(&self, id: &str, changes: Vec<SettingChange>) -> AsyncRequest<()> {
		let id = id.to_owned();
		self.submit_assets(
			AssetPriority::Interactive,
			"The settings could not be changed.",
			async move |assets| assets.set_settings(&id, &changes).await,
		)
	}

	/// Makes a `.bema` variant of the one that the settings of the model or mesh file `id`, with `changes` made, hold for its
	/// `material`, on the interactive asset lane, and returns its asset ID; see
	/// [`hoist_material`](resource_management::asset::manager::AssetManager::hoist_material).
	///
	/// Next, bind the material to it with [`Self::set_settings_async`].
	pub fn hoist_material_async(&self, id: &str, changes: Vec<SettingChange>, material: &str) -> AsyncRequest<String> {
		let (id, material) = (id.to_owned(), material.to_owned());
		self.submit_assets(
			AssetPriority::Interactive,
			"The material could not be saved as an asset.",
			async move |assets| assets.hoist_material(&id, &changes, &material).await,
		)
	}

	/// Lists `.bema` material headers (root graph, variant status, and decal domain) off-thread so palettes never parse source files on a UI thread.
	pub fn material_headers_async(&self) -> AsyncRequest<Vec<MaterialHeader>> {
		self.submit_assets(
			AssetPriority::Interactive,
			"Material headers could not be listed.",
			async move |assets| {
				let ids = assets.sources().await?;
				let mut raw = Vec::new();
				let mut links = std::collections::HashMap::<String, (Option<String>, Option<String>)>::new();
				for id in ids.into_iter().filter(|id| id.ends_with(".bema")) {
					let Ok(bytes) = assets.read_source(&id).await else {
						continue;
					};
					let Some((domain, parent, graph)) = parse_bema_header(&bytes) else {
						continue;
					};
					let is_variant = parent.is_some();
					links.insert(id.clone(), (domain, parent));
					raw.push((id, graph, is_variant));
				}
				let mut headers = Vec::with_capacity(raw.len());
				for (id, graph, is_variant) in raw {
					// Walk the variant parent chain (including mounted engine materials such as `byte_engine/rendering/decal.bema`).
					let mut current = id.clone();
					let mut is_decal = false;
					for _ in 0..8 {
						if !links.contains_key(&current) {
							let resolved = assets
								.read_source(&current)
								.await
								.ok()
								.and_then(|bytes| parse_bema_header(&bytes))
								.map_or((None, None), |(domain, parent, _)| (domain, parent));
							links.insert(current.clone(), resolved);
						}
						let (domain, parent) = &links[&current];
						if let Some(domain) = domain {
							is_decal = domain == "Decal";
							break;
						}
						let Some(parent) = parent else {
							break;
						};
						current = parent.clone();
					}
					headers.push(MaterialHeader {
						id,
						graph,
						is_variant,
						is_decal,
					});
				}
				Ok(headers)
			},
		)
	}

	/// Submits an async operation against the asset manager onto [`Self::asset_worker`].
	fn submit_assets<T: Send + 'static>(
		&self,
		priority: AssetPriority,
		failure: &str,
		operation: impl AsyncFnOnce(&resource_management::asset::manager::AssetManager) -> Result<T, String> + Send + 'static,
	) -> AsyncRequest<T> {
		self.submit_store(priority, failure, move |store, runtime| {
			runtime.block_on(with_assets(store, operation))
		})
	}

	/// Submits an operation against the resource manager onto [`Self::asset_worker`].
	fn submit_store<T, F>(&self, priority: AssetPriority, failure: &str, operation: F) -> AsyncRequest<T>
	where
		T: Send + 'static,
		F: FnOnce(&ResourceManager, &compio::runtime::Runtime) -> Result<T, String> + Send + 'static,
	{
		let Some(worker) = self.asset_worker.get() else {
			return AsyncRequest::failed(format!(
				"{failure} The most likely cause is that the application has no resource manager. Use the inspector of a graphics application."
			));
		};
		worker.submit(priority, operation)
	}

	/// Runs `operation` on the application's resource manager using the persistent asset worker when available, or an
	/// ephemeral runtime when `spawn_level_in` borrows local state.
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
			.await?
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

		inspector
			.remove_source_assets(vec!["materials/wall.bemx".to_owned(), "materials/gone.bemx".to_owned()])
			.unwrap();
		assert_eq!(inspector.source_assets("bemx").unwrap(), ["materials/floor.bemx"]);
		assert!(inspector.remove_source_assets(vec!["../outside.bemx".to_owned()]).is_err());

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

	#[cfg(all(debug_assertions, panic = "unwind"))]
	#[test]
	fn a_panicking_import_reports_its_cause_and_leaves_the_next_listing_available() {
		use resource_management::ResourceId;
		use resource_management::asset::handler::{AssetHandler, BakeContext, LoadErrors};
		use resource_management::asset::import::Outline;

		struct BrokenImporter;

		impl AssetHandler for BrokenImporter {
			fn can_handle(&self, extension: &str) -> bool {
				extension == "broken"
			}

			fn imports(&self) -> &'static [&'static str] {
				&["broken"]
			}

			fn outline(&self, _: ResourceId<'_>, _: &[u8]) -> Result<Outline, String> {
				panic!("invalid model section");
			}

			async fn bake<'a>(&'a self, _: BakeContext<'a>, _: ResourceId<'a>) -> Result<(), LoadErrors> {
				unreachable!("reviewing the import failed before baking")
			}
		}

		let (inspector, _world) = inspector();
		let store = ResourceManager::hosted(resource_management::resource::storage_backend::MemoryStorageBackend::new());
		let directory = std::env::temp_dir().join(format!("inspector-recovery-{}", std::process::id()));
		let assets = directory.join("assets");
		let file = directory.join("model.broken");
		std::fs::create_dir_all(&assets).unwrap();
		std::fs::write(&file, "model").unwrap();
		std::fs::write(assets.join("known.bemx"), "{}").unwrap();
		store.install_assets(resource_management::asset::FileStorageBackend::new(assets), |manager| {
			manager.add_asset_handler(BrokenImporter);
		});
		inspector.set_resource_manager(EntityHandle::from(store));

		let failed = inspector.import_file_async(&file, "/", false);
		let timeout = Duration::from_secs(5);
		let error = failed.recv_timeout(timeout).unwrap().unwrap_err();
		assert!(error.contains("invalid model section"), "{error}");
		assert_eq!(
			inspector.source_assets_async("bemx").recv_timeout(timeout).unwrap().unwrap(),
			["known.bemx"]
		);
		std::fs::remove_dir_all(directory).unwrap();
	}

	#[test]
	fn async_asset_requests_complete_and_drop_cancellation_cleans_up() {
		let directory = std::env::temp_dir().join(format!("inspector-async-assets-{}", std::process::id()));
		let _ = std::fs::remove_dir_all(&directory);
		std::fs::create_dir_all(directory.join("materials")).unwrap();
		std::fs::write(directory.join("materials/a.bema"), "{ graph: \"pbr.bemg\" }").unwrap();
		std::fs::write(directory.join("materials/b.bema"), "{ parent: \"materials/a.bema\" }").unwrap();

		let (inspector, _world) = inspector();
		let store = ResourceManager::hosted(resource_management::resource::storage_backend::MemoryStorageBackend::new());
		#[cfg(debug_assertions)]
		store.install_assets(
			resource_management::asset::storage_backend::FileStorageBackend::new(directory.clone()),
			|_| {},
		);
		inspector.set_resource_manager(EntityHandle::from(store));

		// Dropping an in-flight async request must not hang or panic the worker.
		let cancelled = inspector.source_folders_async();
		drop(cancelled);

		#[cfg(debug_assertions)]
		{
			let folders = inspector
				.source_folders_async()
				.recv_timeout(std::time::Duration::from_secs(5))
				.expect("folders response")
				.expect("folders ok");
			assert_eq!(folders, ["/", "materials/"]);

			let headers = inspector
				.material_headers_async()
				.recv_timeout(std::time::Duration::from_secs(5))
				.expect("headers response")
				.expect("headers ok");
			assert_eq!(headers.len(), 2);
			assert!(headers.iter().any(|h| h.id == "materials/a.bema" && h.graph.as_deref() == Some("pbr.bemg") && !h.is_variant));
			assert!(headers.iter().any(|h| h.id == "materials/b.bema" && h.graph.is_none() && h.is_variant));
		}

		std::fs::remove_dir_all(directory).unwrap();
	}
}
