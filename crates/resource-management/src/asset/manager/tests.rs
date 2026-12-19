use std::{
	future::Future,
	sync::atomic::{AtomicUsize, Ordering},
	time::Duration,
};

use super::*;
#[cfg(debug_assertions)]
use crate::asset::ResourceTraceLevel;
use crate::{
	Model, ProcessedAsset,
	asset::{handler::LoadErrors, storage_backend::tests::TestStorageBackend},
	r#async::{self, BoxedFuture},
	resource::{ReadStorageBackend, storage_backend::MemoryStorageBackend},
};

#[derive(serde::Serialize, serde::Deserialize, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
struct TestResource {}

impl Model for TestResource {
	fn get_class() -> &'static str {
		"TestResource"
	}
}

struct TestAssetHandler;
struct CompoundBeadAssetHandler;

/// Builds a manager with [`TestAssetHandler`] over `storage` and an empty in-memory store.
fn test_asset_manager(storage: TestStorageBackend) -> AssetManager {
	let mut asset_manager = AssetManager::new(storage, MemoryStorageBackend::new());
	asset_manager.add_asset_handler(TestAssetHandler);
	asset_manager
}

struct VersionedAssetHandler {
	/// How many times the handler baked.
	invocations: AtomicUsize,
}

impl AssetHandler for VersionedAssetHandler {
	fn can_handle(&self, id: &str) -> bool {
		id == "test"
	}

	async fn bake<'a>(&'a self, context: BakeContext<'a>, id: ResourceId<'a>) -> Result<(), LoadErrors> {
		self.invocations.fetch_add(1, Ordering::SeqCst);

		let source = context.resolve(id).await?;
		context.load_sidecar(id).await?;

		match id.get_base().as_ref() {
			"external.test" => {
				context.resolve(ResourceId::new("external.bin")).await?;
			}
			"parent.test" => {
				context.bake_dependency::<TestResource>("child.test").await?;
			}
			_ => {}
		}

		context
			.store(ProcessedAsset::new(id, TestResource {}), &source)
			.await
			.map(drop)
	}
}

/// Builds a manager with [`VersionedAssetHandler`] over `storage` and an empty in-memory store.
fn versioned_asset_manager(storage: TestStorageBackend) -> AssetManager {
	versioned_over(AssetManager::new(storage, MemoryStorageBackend::new()))
}

/// Builds a manager with [`VersionedAssetHandler`] over the stores `earlier` baked into, as a later run would.
fn versioned_after(earlier: AssetManager) -> AssetManager {
	let (sources, resources) = earlier.into_storage();
	versioned_over(AssetManager::from_boxed(sources, resources))
}

fn versioned_over(mut manager: AssetManager) -> AssetManager {
	manager.add_asset_handler(VersionedAssetHandler {
		invocations: AtomicUsize::new(0),
	});
	manager
}

/// Returns how many times `manager`'s [`VersionedAssetHandler`] baked.
fn versioned_bakes(manager: &AssetManager) -> usize {
	manager
		.handler_as::<VersionedAssetHandler>()
		.invocations
		.load(Ordering::SeqCst)
}

struct CoordinatingAssetHandler {
	invocations: AtomicUsize,
	started: Vec<Mutex<Option<announcement::Announcer<()>>>>,
	release: announcement::Listener<()>,
	fail: bool,
	block_first_only: bool,
}

struct BatchedDependencyAssetHandler;

struct DelayedDependencyAssetHandler {
	started: Mutex<Option<announcement::Announcer<()>>>,
	release: announcement::Listener<()>,
}

impl AssetHandler for DelayedDependencyAssetHandler {
	fn can_handle(&self, id: &str) -> bool {
		id == "parent" || id == "test"
	}

	async fn bake<'a>(&'a self, context: BakeContext<'a>, id: ResourceId<'a>) -> Result<(), LoadErrors> {
		if id.get_extension() == "parent" {
			self.started
				.lock()
				.take()
				.expect("the parent should announce one invocation")
				.announce(())
				.expect("the parent-start announcement should remain open");

			self.release
				.listen()
				.await
				.expect("the dependency release announcement should remain open");

			context.bake_dependency::<TestResource>("child.test").await?;
		}

		context.store(ProcessedAsset::new(id, TestResource {}), &[]).await.map(drop)
	}
}

impl AssetHandler for BatchedDependencyAssetHandler {
	fn can_handle(&self, id: &str) -> bool {
		id == "batch"
	}

	async fn bake<'a>(&'a self, context: BakeContext<'a>, id: ResourceId<'a>) -> Result<(), LoadErrors> {
		let dependencies = vec!["first.test".to_string(), "second.test".to_string()];

		context.bake_dependencies::<TestResource>(&dependencies, 2).await?;

		context.store(ProcessedAsset::new(id, TestResource {}), &[]).await.map(drop)
	}
}

impl AssetHandler for CoordinatingAssetHandler {
	fn can_handle(&self, id: &str) -> bool {
		id == "test"
	}

	async fn bake<'a>(&'a self, context: BakeContext<'a>, id: ResourceId<'a>) -> Result<(), LoadErrors> {
		let invocation = self.invocations.fetch_add(1, Ordering::SeqCst);

		self.started[invocation]
			.lock()
			.take()
			.expect("each test invocation should announce once")
			.announce(())
			.expect("test invocation announcement should be open");

		if !self.block_first_only || invocation == 0 {
			self.release
				.listen()
				.await
				.expect("test release announcement should remain open");
		}

		if self.fail {
			Err(LoadErrors::FailedToProcess)
		} else {
			context.store(ProcessedAsset::new(id, TestResource {}), &[]).await.map(drop)
		}
	}
}

/// Builds a manager whose handler blocks each bake until `release` is announced, with a listener per invocation that
/// hears when it started.
fn coordinating_asset_manager(
	fail: bool,
	block_first_only: bool,
) -> (AssetManager, Vec<announcement::Listener<()>>, announcement::Announcer<()>) {
	let (started, started_listeners): (Vec<_>, Vec<_>) = (0..8)
		.map(|_| {
			let (announcer, announcement) = announcement::Announcement::new();

			(Mutex::new(Some(announcer)), announcement.listener())
		})
		.unzip();

	let (release, release_announcement) = announcement::Announcement::new();

	let mut manager = AssetManager::new(TestStorageBackend::new(), MemoryStorageBackend::new());

	manager.add_asset_handler(CoordinatingAssetHandler {
		invocations: AtomicUsize::new(0),
		started,
		release: release_announcement.listener(),
		fail,
		block_first_only,
	});

	(manager, started_listeners, release)
}

/// Returns how many times `manager`'s [`CoordinatingAssetHandler`] baked.
fn coordinated_bakes(manager: &AssetManager) -> usize {
	manager
		.handler_as::<CoordinatingAssetHandler>()
		.invocations
		.load(Ordering::SeqCst)
}

impl AssetHandler for TestAssetHandler {
	fn can_handle(&self, id: &str) -> bool {
		id == "test"
	}

	async fn bake<'a>(&'a self, context: BakeContext<'a>, id: ResourceId<'a>) -> Result<(), LoadErrors> {
		match id.get_base().as_ref() {
			"example.test" => context.store(ProcessedAsset::new(id, TestResource {}), &[]).await.map(drop),
			"messages.test" => {
				context.info("Imported test metadata.");

				context.warn(format_args!("Discarded {} optional test value.", 1));

				context.store(ProcessedAsset::new(id, TestResource {}), &[]).await.map(drop)
			}
			"failed.test" => {
				context.error("Test resource is malformed. The most likely cause is the intentionally invalid fixture data.");

				Err(LoadErrors::FailedToProcess)
			}
			"mismatched.test" => context
				.store(ProcessedAsset::new(ResourceId::new("other.test"), TestResource {}), &[])
				.await
				.map(drop),
			_ => Err(LoadErrors::AssetCouldNotBeLoaded),
		}
	}
}

impl AssetHandler for CompoundBeadAssetHandler {
	fn can_handle(&self, asset_type: &str) -> bool {
		asset_type.eq_ignore_ascii_case("environment.bead")
	}

	async fn bake<'a>(&'a self, context: BakeContext<'a>, id: ResourceId<'a>) -> Result<(), LoadErrors> {
		let source = context.resolve(id).await?;
		context
			.store(ProcessedAsset::new(id, TestResource {}), &source)
			.await
			.map(drop)
	}
}

/// Releases the blocked test handler once `started` reports that the awaited invocation began.
async fn release_once_started(started: &announcement::Listener<()>, release: announcement::Announcer<()>) {
	started.listen().await.expect("the awaited invocation should start");

	release.announce(()).expect("release should be announced once");
}

#[r#async::test]
async fn discovery_filters_backend_sources_through_registered_handlers_and_sorts_ids() {
	let storage_backend = TestStorageBackend::new();
	storage_backend.add_file("z-last.test", b"");
	storage_backend.add_file("nested/a-first.test", b"");
	storage_backend.add_file("nested/a-first.test.bead", b"{}");
	storage_backend.add_file("ignored.unknown", b"");

	let asset_manager = test_asset_manager(storage_backend);

	assert_eq!(
		asset_manager.discover().await.unwrap(),
		["nested/a-first.test", "z-last.test"]
	);
}

/// An excluded asset never bakes, fails what needs it, and stops reusing what an earlier run stored for it.
#[r#async::test]
async fn excluded_assets_never_bake_nor_serve_what_needs_them() {
	let asset_storage = TestStorageBackend::new();
	asset_storage.add_file("parent.test", b"parent");
	asset_storage.add_file("child.test", b"child");
	asset_storage.add_file("wip/draft.test", b"draft");

	let asset_manager = versioned_asset_manager(asset_storage);
	asset_manager
		.bake("child.test")
		.await
		.expect("the asset should bake before it is excluded");

	let mut asset_manager = versioned_after(asset_manager);
	asset_manager.set_excluded_assets(vec![Glob::new("WIP/*"), Glob::new("child.*")]);

	assert!(asset_manager.is_excluded("wip/draft.test") && !asset_manager.is_excluded("parent.test"));
	assert!(matches!(
		asset_manager.bake("wip/draft.test").await,
		Err(LoadMessages::Excluded { asset }) if asset == "wip/draft.test"
	));
	assert!(matches!(
		asset_manager.bake_if_stale("child.test").await,
		Err(LoadMessages::Excluded { .. })
	));
	assert!(matches!(
		asset_manager.bake("parent.test").await,
		Err(LoadMessages::FailedToBake {
			error: LoadErrors::DependencyExcluded,
			..
		})
	));
	assert_eq!(versioned_bakes(&asset_manager), 1, "only the parent starts a bake");
	for id in ["wip/draft.test", "parent.test"] {
		assert!(
			asset_manager.memory_storage().read(ResourceId::new(id)).await.is_none(),
			"{id}"
		);
	}
}

#[r#async::test]
async fn compound_bead_sources_are_discoverable_and_dispatch_without_claiming_sidecars() {
	let storage_backend = TestStorageBackend::new();
	storage_backend.add_file("studio.environment.bead", b"environment");
	storage_backend.add_file("studio.environment.bead.bead", b"{ invalid: true }");
	storage_backend.add_file("studio.exr.bead", b"{ image: true }");

	let mut asset_manager = AssetManager::new(storage_backend, MemoryStorageBackend::new());
	asset_manager.add_asset_handler(CompoundBeadAssetHandler);

	assert!(asset_manager.supports("studio.environment.bead"));
	assert!(!asset_manager.supports("studio.exr.bead"));
	assert_eq!(asset_manager.discover().await.unwrap(), ["studio.environment.bead"]);

	asset_manager
		.bake("studio.environment.bead")
		.await
		.expect("the compound BEAD handler must receive the requested declaration");

	let data = asset_manager
		.memory_storage()
		.get_resource_data_by_name(ResourceId::new("studio.environment.bead"))
		.expect("the compound BEAD resource must be stored");

	assert_eq!(data.as_ref(), b"environment");
}

/// Subscribes to the resources `manager` publishes after a source change.
#[cfg(debug_assertions)]
fn published_updates(manager: &AssetManager) -> flume::Receiver<crate::resource::ResourceUpdate> {
	let (sender, receiver) = flume::unbounded();
	manager.subscribe(sender);
	receiver
}

/// Checks each of `roots` in turn, after a watcher batch discarded the earlier checks once.
#[cfg(debug_assertions)]
fn reload_in_turn(manager: &AssetManager, roots: &[&str]) {
	manager.epoch.fetch_add(1, Ordering::AcqRel);
	manager.with_workers(async |workers| {
		for root in roots {
			workers.clone().reload_resource(root.to_string()).await;
		}
	});
}

#[cfg(debug_assertions)]
#[r#async::test]
async fn every_tracked_root_a_shared_rebake_stores_again_is_published() {
	// Tests that a root whose record another root's check already stored again is still published, as a
	// material's shader is when its variant's check rebuilds the material first.
	let asset_storage = TestStorageBackend::new();
	asset_storage.add_file("parent.test", b"parent");
	asset_storage.add_file("child.test", b"child");

	let manager = versioned_asset_manager(asset_storage);
	let updates = published_updates(&manager);

	for id in ["parent.test", "child.test"] {
		let resource = manager.bake_if_not_exists_serialized(id).await.unwrap();

		manager.track_resource(resource.id(), resource.baked_at());
	}

	manager.test_sources().add_file("child.test", b"changed child");

	// The parent's check rebuilds the child first, so the child's own check finds it current.
	reload_in_turn(&manager, &["parent.test", "child.test"]);

	let published = updates.try_iter().map(|update| update.id().to_owned()).collect::<Vec<_>>();

	assert_eq!(published, ["parent.test", "child.test"]);
}

#[cfg(debug_assertions)]
#[r#async::test]
async fn unchanged_watcher_events_do_not_publish_resource_updates() {
	let asset_storage = TestStorageBackend::new();
	asset_storage.add_file("stable.test", b"stable");

	let manager = versioned_asset_manager(asset_storage);
	let updates = published_updates(&manager);

	let resource = manager.bake_if_not_exists_serialized("stable.test").await.unwrap();
	manager.track_resource(resource.id(), resource.baked_at());

	manager.with_workers(async |workers| workers.reload_changed());

	assert_eq!(updates.try_recv().ok(), None);
}

#[r#async::test]
async fn lazy_baking_reuses_fresh_assets_and_rebakes_changed_sources_and_sidecars() {
	let asset_storage = TestStorageBackend::new();

	asset_storage.add_file("versioned.test", b"first source");

	let asset_manager = versioned_asset_manager(asset_storage);
	let asset_storage = asset_manager.test_sources();
	let invocations = || versioned_bakes(&asset_manager);

	let bake = async |expectation: &str| {
		asset_manager
			.bake_if_not_exists::<TestResource>("versioned.test")
			.await
			.expect(expectation);
	};

	let stored_hash = async || {
		let (resource, _) = asset_manager
			.memory_storage()
			.read(ResourceId::new("versioned.test"))
			.await
			.expect("the resource should be stored");
		resource.hash()
	};

	bake("initial source should bake").await;

	let first_hash = stored_hash().await;

	bake("unchanged source should be reused").await;

	assert_eq!(invocations(), 1);

	asset_storage.add_file("versioned.test", b"changed source bytes");

	bake("changed source should rebake").await;

	let changed_hash = stored_hash().await;

	assert_ne!(first_hash, changed_hash);
	assert_eq!(invocations(), 2);

	asset_storage.add_file("versioned.test.bead", br#"{ purpose: "first" }"#);

	bake("new sidecar should rebake").await;

	asset_storage.add_file("versioned.test.bead", br#"{ purpose: "changed" }"#);

	bake("changed sidecar should rebake").await;

	assert_eq!(stored_hash().await, changed_hash);
	assert_eq!(invocations(), 4);

	asset_storage.remove_file("versioned.test.bead");
	bake("removing the requested sidecar should rebake").await;
	assert_eq!(invocations(), 5);
	bake("an unchanged absent sidecar should stay fresh").await;
	assert_eq!(invocations(), 5);

	asset_storage.add_file(".bead", br#"{ purpose: "directory" }"#);
	bake("a new directory default should rebake").await;
	assert_eq!(invocations(), 6);
	asset_storage.add_file(".bead", br#"{ purpose: "changed directory" }"#);
	bake("a changed directory default should rebake").await;
	assert_eq!(invocations(), 7);
	bake("an unchanged directory default should stay fresh").await;
	assert_eq!(invocations(), 7);
}

#[r#async::test]
async fn lazy_baking_tracks_directly_resolved_source_dependencies() {
	let asset_storage = TestStorageBackend::new();

	asset_storage.add_file("external.test", b"root");

	asset_storage.add_file("external.bin", b"first dependency");

	let asset_manager = versioned_asset_manager(asset_storage);
	let asset_storage = asset_manager.test_sources();

	let bake = async |expectation: &str| {
		asset_manager
			.bake_if_not_exists::<TestResource>("external.test")
			.await
			.expect(expectation);
	};

	bake("asset with external source should bake").await;

	bake("unchanged external source should be reused").await;

	assert_eq!(versioned_bakes(&asset_manager), 1);

	asset_storage.add_file("external.bin.bead", b"invalid unrequested settings");
	bake("unrequested dependency settings must leave the resource fresh").await;
	assert_eq!(versioned_bakes(&asset_manager), 1);

	asset_storage.add_file("external.bin", b"changed dependency");

	bake("changed external source should rebake its owner").await;

	assert_eq!(versioned_bakes(&asset_manager), 2);
}

#[r#async::test]
async fn lazy_baking_propagates_transitive_asset_versions_to_parent_resources() {
	let asset_storage = TestStorageBackend::new();

	asset_storage.add_file("parent.test", b"parent");

	asset_storage.add_file("child.test", b"first child");

	let asset_manager = versioned_asset_manager(asset_storage);

	let bake = async |expectation: &str| {
		asset_manager
			.bake_if_not_exists::<TestResource>("parent.test")
			.await
			.expect(expectation);
	};

	bake("parent and child should bake").await;

	bake("unchanged dependency graph should be reused").await;

	assert_eq!(versioned_bakes(&asset_manager), 2);

	asset_manager.test_sources().add_file("child.test", b"changed child");

	bake("changed child should rebake the child and parent").await;

	assert_eq!(versioned_bakes(&asset_manager), 4);
}

#[r#async::test]
async fn a_forced_rebuild_rebakes_current_dependencies_once() {
	let asset_storage = TestStorageBackend::new();

	asset_storage.add_file("parent.test", b"parent");

	asset_storage.add_file("child.test", b"child");

	let first_run = versioned_asset_manager(asset_storage);

	first_run
		.bake_if_stale("parent.test")
		.await
		.expect("parent and child should bake");

	assert_eq!(versioned_bakes(&first_run), 2);

	let forced_run = versioned_after(first_run);

	forced_run.rebuild("parent.test").await.expect("parent should rebuild");
	forced_run
		.rebuild("child.test")
		.await
		.expect("child should already be rebuilt");

	assert_eq!(
		versioned_bakes(&forced_run),
		2,
		"the parent and its child should each rebuild exactly once"
	);
}

#[r#async::test]
async fn stale_resource_is_not_reused_after_its_source_is_removed() {
	let asset_storage = TestStorageBackend::new();

	asset_storage.add_file("removed.test", b"source");

	let asset_manager = versioned_asset_manager(asset_storage);

	asset_manager
		.bake_if_not_exists::<TestResource>("removed.test")
		.await
		.expect("initial source should bake");

	asset_manager.test_sources().remove_file("removed.test");

	let result = asset_manager.bake_if_not_exists::<TestResource>("removed.test").await;

	assert!(result.is_err());
	assert_eq!(versioned_bakes(&asset_manager), 2);
}

#[r#async::test]
async fn stale_sources_names_only_the_changed_and_removed_sources() {
	let asset_storage = TestStorageBackend::new();

	asset_storage.add_file("external.test", b"source");
	asset_storage.add_file("external.bin", b"payload");
	asset_storage.add_file("removed.test", b"source");

	let asset_manager = versioned_asset_manager(asset_storage);

	for id in ["external.test", "removed.test"] {
		asset_manager
			.bake_if_not_exists::<TestResource>(id)
			.await
			.expect("fixture source should bake");
	}

	let (asset_storage, resource_storage) = (asset_manager.test_sources(), asset_manager.memory_storage());
	let external = resource_storage
		.read_provenance(ResourceId::new("external.test"))
		.unwrap()
		.unwrap();
	let removed = resource_storage
		.read_provenance(ResourceId::new("removed.test"))
		.unwrap()
		.unwrap();

	assert!(stale_sources(&external, asset_storage).await.is_empty());

	asset_storage.add_file("external.bin", b"edited payload");
	asset_storage.remove_file("removed.test");

	assert_eq!(stale_sources(&external, asset_storage).await, ["external.bin"]);
	assert_eq!(stale_sources(&removed, asset_storage).await, ["removed.test"]);
}

/// The `ScriptedAssetHandler` struct bakes `.script` sources whose lines say what the bake does, so a test builds
/// any bake graph from source files: `dep <id>` bakes a dependency, `try <id>` bakes one and carries on when it
/// fails, `link <id>` links a resource, `setting <name>` stores a setting's fingerprint, `query` gathers every stored
/// `TestVariant`, `list <pattern>` lists sources, `load <id>` reads a stored resource through the bake's resource
/// manager, `out <fragment>` stores another resource, `variant` stores the requested resource as a `TestVariant`,
/// `payload <text>` sets the stored bytes, `wait <milliseconds>` sleeps, and `fail` fails the bake. A line that
/// starts with `at <fragment>` only runs for the ID with that fragment, or with `at -` for the ID without one.
/// Other lines do nothing.
#[derive(Default)]
struct ScriptedAssetHandler {
	/// How many times each ID was baked.
	invocations: Mutex<HashMap<String, usize>>,
}

#[derive(serde::Serialize, serde::Deserialize, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
struct TestVariant {}

impl Model for TestVariant {
	fn get_class() -> &'static str {
		"TestVariant"
	}
}

impl AssetHandler for ScriptedAssetHandler {
	fn can_handle(&self, id: &str) -> bool {
		id == "script"
	}

	/// The file's own bake stores each fragment named `held…`.
	fn producer(&self, id: ResourceId<'_>) -> Option<String> {
		let fragment = id.get_fragment()?;
		fragment
			.as_ref()
			.starts_with("held")
			.then(|| id.get_base().as_ref().to_string())
	}

	async fn bake<'a>(&'a self, context: BakeContext<'a>, id: ResourceId<'a>) -> Result<(), LoadErrors> {
		*self.invocations.lock().entry(id.to_string()).or_default() += 1;

		let base = id.get_base();
		let source = context.resolve(ResourceId::new(base.as_ref())).await?;
		let script = String::from_utf8(source.to_vec()).map_err(|_| LoadErrors::FailedToProcess)?;
		let mut payload = String::new();
		let mut variant = false;

		let fragment = id.get_fragment();
		let fragment = fragment.as_ref().map_or("-", |fragment| fragment.as_ref());

		for line in script.lines() {
			let line = match line.strip_prefix("at ").and_then(|rest| rest.split_once(' ')) {
				Some((at, _)) if at != fragment => continue,
				Some((_, rest)) => rest,
				None => line,
			};
			let (command, argument) = line.split_once(' ').unwrap_or((line, ""));
			match command {
				"dep" => {
					context.bake_dependency::<TestResource>(argument).await?;
				}
				"try" => {
					let _ = context.bake_dependency::<TestResource>(argument).await;
				}
				"link" => {
					context.link(argument);
				}
				"setting" => {
					// The setting shapes the stored bytes, as a shader transform shapes the program it compiles.
					payload.push_str(&context.setting(argument).to_string());
				}
				"query" => {
					let ids = context
						.query_resources(crate::resource::storage_backend::Query::new("TestVariant"))
						.await?;
					context.bake_dependencies::<TestVariant>(&ids, 4).await?;
					payload.push_str(&ids.join(","));
				}
				"list" => {
					payload.push_str(&context.source_ids(argument).await?.join(","));
				}
				"load" => {
					// The request fails to solve a test resource as audio, after it read the resource.
					let _ = context.request::<crate::resources::audio::Audio>(argument).await;
				}
				"out" => {
					let output = format!("{}#{argument}", base.as_ref());
					context
						.store(
							ProcessedAsset::new(ResourceId::new(&output), TestResource {}),
							argument.as_bytes(),
						)
						.await?;
				}
				"variant" => variant = true,
				"payload" => payload.push_str(argument),
				"fail" => return Err(LoadErrors::FailedToProcess),
				"wait" => compio::time::sleep(Duration::from_millis(argument.parse().unwrap())).await,
				_ => {}
			}
		}

		let asset = if variant {
			ProcessedAsset::new(id, TestVariant {})
		} else {
			ProcessedAsset::new(id, TestResource {})
		};
		context.store(asset, payload.as_bytes()).await.map(drop)
	}
}

/// The `Scripted` struct is a manager with a [`ScriptedAssetHandler`], whose stores and bake counts a test reads
/// back.
struct Scripted {
	manager: AssetManager,
}

impl Scripted {
	/// Builds a manager over `storage`, which an earlier manager may have baked into, after `configure`.
	fn over(
		(sources, resources): (Box<dyn DynStorageBackend>, Box<dyn DynResourceStorageBackend>),
		configure: impl FnOnce(&mut AssetManager),
	) -> Self {
		let mut manager = AssetManager::from_boxed(sources, resources);
		manager.add_asset_handler(ScriptedAssetHandler::default());
		configure(&mut manager);
		Scripted { manager }
	}

	/// Builds a manager over empty stores, after `configure`.
	fn configured(configure: impl FnOnce(&mut AssetManager)) -> Self {
		Self::over(
			(Box::new(TestStorageBackend::new()), Box::new(MemoryStorageBackend::new())),
			configure,
		)
	}

	fn new() -> Self {
		Self::configured(|_| {})
	}

	/// Returns a new manager over this one's stores, after `configure`, as the next run of a tool would be.
	fn next(self, configure: impl FnOnce(&mut AssetManager)) -> Self {
		Self::over(self.manager.into_storage(), configure)
	}

	fn sources(&self) -> &TestStorageBackend {
		self.manager.test_sources()
	}

	fn resources(&self) -> &MemoryStorageBackend {
		self.manager.memory_storage()
	}

	/// Returns how many times `id` was baked.
	fn bakes(&self, id: &str) -> usize {
		self.manager
			.handler_as::<ScriptedAssetHandler>()
			.invocations
			.lock()
			.get(id)
			.copied()
			.unwrap_or(0)
	}

	async fn stored(&self, id: &str) -> bool {
		self.resources().read(ResourceId::new(id)).await.is_some()
	}
}

/// A query can find a resource that another bake stored while that bake still runs, before its record says who stores
/// it. A request for the resource waits for that bake instead of baking the resource by its own ID.
#[r#async::test]
async fn a_resource_a_running_bake_stored_waits_for_that_bake() {
	let scripted = Scripted::new();
	// Baking the part by its own ID fails, so only the container's bake can store it.
	scripted
		.sources()
		.add_file("container.script", b"at - out part\nat - wait 500\nat part fail");

	let part = scripted.manager.with_workers(async |workers| {
		let container = workers.bake_if_stale("container.script");
		let part = async {
			// Ask once the container stored the part and still runs.
			while !scripted.stored("container.script#part").await {
				compio::time::sleep(Duration::from_millis(5)).await;
			}
			workers.bake_if_stale("container.script#part").await
		};
		let (container, part) = std::future::join!(container, part).await;
		container.unwrap();
		part
	});

	assert!(part.is_ok(), "{part:?}");
	assert_eq!(scripted.bakes("container.script#part"), 0, "the part is the container's to store");
}

#[r#async::test]
async fn a_new_resource_bakes_through_the_producer_its_handler_names() {
	let scripted = Scripted::new();
	scripted.sources().add_file("container.script", b"at - out held");

	scripted.manager.bake_if_stale("container.script#held").await.unwrap();
	assert_eq!(scripted.bakes("container.script"), 1);
	assert_eq!(scripted.bakes("container.script#held"), 0, "the container stored it");

	// The container stores no such resource, so its own ID bakes it.
	scripted.manager.bake_if_stale("container.script#held-other").await.unwrap();
	assert_eq!(scripted.bakes("container.script"), 1);
	assert_eq!(scripted.bakes("container.script#held-other"), 1);
}

#[r#async::test]
async fn a_linked_resource_bakes_without_the_linker_waiting_for_it() {
	let scripted = Scripted::new();
	scripted.sources().add_file("parent.script", b"link child.script");
	// Long enough that the parent returns first even on a busy machine.
	scripted.sources().add_file("child.script", b"wait 1500");

	let child_stored_when_parent_returned = scripted
		.manager
		.with_workers(async |workers| {
			workers.bake_if_stale("parent.script").await.unwrap();
			scripted.stored("child.script").await
		});

	assert!(!child_stored_when_parent_returned, "the parent should not wait for what it links");
	assert!(scripted.stored("child.script").await, "the workers finish the linked bake before they stop");
}

#[r#async::test]
async fn a_linked_resource_is_not_an_input_of_the_linker() {
	let scripted = Scripted::new();
	scripted.sources().add_file("parent.script", b"link child.script");
	scripted.sources().add_file("child.script", b"payload first");

	scripted.manager.bake_if_stale("parent.script").await.unwrap();
	scripted.sources().add_file("child.script", b"payload second");
	scripted.manager.bake_if_stale("parent.script").await.unwrap();

	assert_eq!(scripted.bakes("parent.script"), 1, "a changed link leaves the linker current");
	scripted.manager.bake_if_stale("child.script").await.unwrap();
	assert_eq!(scripted.bakes("child.script"), 2, "a request for the linked resource bakes it again");
}

#[r#async::test]
async fn a_linked_resource_that_fails_leaves_the_linker_baked() {
	let scripted = Scripted::new();
	scripted.sources().add_file("parent.script", b"link child.script");
	scripted.sources().add_file("child.script", b"fail");

	scripted.manager.bake_if_stale("parent.script").await.unwrap();

	assert!(scripted.stored("parent.script").await);
	assert!(!scripted.stored("child.script").await);
}

#[r#async::test]
async fn a_resource_two_bakes_link_bakes_once() {
	let scripted = Scripted::new();
	scripted.sources().add_file("first.script", b"link child.script");
	scripted.sources().add_file("second.script", b"link child.script");
	scripted.sources().add_file("child.script", b"wait 50");

	scripted.manager.with_workers(async |workers| {
		let (first, second) = std::future::join!(
			workers.bake_if_stale("first.script"),
			workers.bake_if_stale("second.script")
		)
		.await;
		first.unwrap();
		second.unwrap();
	});

	assert_eq!(scripted.bakes("child.script"), 1);
}

#[r#async::test]
async fn a_forced_rebuild_does_not_force_what_it_links() {
	let first = Scripted::new();
	first.sources().add_file("parent.script", b"link child.script");
	first.sources().add_file("child.script", b"payload child");
	first.manager.bake_if_stale("parent.script").await.unwrap();

	let forced = first.next(|_| {});
	forced.manager.rebuild("parent.script").await.unwrap();

	assert_eq!(forced.bakes("parent.script"), 1);
	assert_eq!(forced.bakes("child.script"), 0, "a current linked resource isn't baked again");
}

#[r#async::test]
async fn a_dependency_baked_again_to_the_same_result_leaves_its_parent_current() {
	let scripted = Scripted::new();
	scripted.sources().add_file("parent.script", b"dep child.script");
	scripted.sources().add_file("child.script", b"payload same\nfirst");

	scripted.manager.bake_if_stale("parent.script").await.unwrap();

	scripted.sources().add_file("child.script", b"payload same\nsecond");
	scripted.manager.bake_if_stale("parent.script").await.unwrap();

	assert_eq!(scripted.bakes("child.script"), 2, "the edited child should bake again");
	assert_eq!(scripted.bakes("parent.script"), 1, "the child's result didn't change");

	scripted.sources().add_file("child.script", b"payload other");
	scripted.manager.bake_if_stale("parent.script").await.unwrap();

	assert_eq!(scripted.bakes("parent.script"), 2, "the child's result changed");
}

#[r#async::test]
async fn a_changed_setting_rebakes_only_the_resources_that_read_it() {
	let mut scripted = Some(Scripted::new());
	scripted
		.as_ref()
		.unwrap()
		.sources()
		.add_file("reader.script", b"setting quality");
	scripted
		.as_ref()
		.unwrap()
		.sources()
		.add_file("other.script", b"payload other");

	// Each run is a new manager over the stores the last run baked into.
	let mut run = async |quality: u64| {
		let next = scripted.take().unwrap().next(|manager| {
			manager.declare_setting("quality", quality);
		});
		next.manager.bake_if_stale("reader.script").await.unwrap();
		next.manager.bake_if_stale("other.script").await.unwrap();
		let bakes = (next.bakes("reader.script"), next.bakes("other.script"));
		scripted = Some(next);
		bakes
	};

	assert_eq!(run(1).await, (1, 1));
	assert_eq!(run(1).await, (0, 0), "the same setting should leave both current");
	assert_eq!(run(2).await, (1, 0), "only the reader should bake again");
}

/// A dependency whose setting changed may already be re-baking in the background, as a hot-reload check does, when a
/// root request checks what is baked from it. The request waits for that re-bake and finds its parent stale, instead of
/// reading the dependency the store still holds and finding the parent current.
#[cfg(debug_assertions)]
#[r#async::test]
async fn a_root_request_waits_for_a_background_rebake_of_a_dependency_whose_setting_changed() {
	let first = Scripted::configured(|manager| manager.declare_setting("transform", 1));
	first.sources().add_file("pipeline.script", b"dep shader.script");
	// Slow enough that the background re-bake still runs when the root request checks the pipeline.
	first.sources().add_file("shader.script", b"setting transform\nwait 300");
	first.manager.bake_if_stale("pipeline.script").await.unwrap();

	let next = first.next(|manager| manager.declare_setting("transform", 2));
	next.manager.with_workers(async |workers| {
		workers.refresh("shader.script");
		workers.bake_if_stale("pipeline.script").await.unwrap();
	});

	assert_eq!(next.bakes("shader.script"), 1, "the changed setting re-bakes the shader once");
	assert_eq!(next.bakes("pipeline.script"), 1, "the pipeline is baked from the re-baked shader");
}

#[r#async::test]
async fn a_setting_nobody_declares_anymore_rebakes_its_readers() {
	let declared = Scripted::configured(|manager| {
		manager.declare_setting("quality", 1);
	});
	declared.sources().add_file("reader.script", b"setting quality");
	declared.manager.bake_if_stale("reader.script").await.unwrap();

	let undeclared = declared.next(|_| {});
	undeclared.manager.bake_if_stale("reader.script").await.unwrap();

	assert_eq!(undeclared.bakes("reader.script"), 1);
}

#[r#async::test]
async fn a_resource_another_bake_stores_is_made_current_by_that_bake() {
	let scripted = Scripted::new();
	scripted.sources().add_file("container.script", b"out first");

	scripted.manager.bake_if_stale("container.script").await.unwrap();
	scripted.manager.bake_if_stale("container.script#first").await.unwrap();

	assert_eq!(scripted.bakes("container.script"), 1);
	assert_eq!(
		scripted.bakes("container.script#first"),
		0,
		"the fragment is never baked on its own"
	);

	scripted.sources().add_file("container.script", b"out first\nedited");
	scripted.manager.bake_if_stale("container.script#first").await.unwrap();

	assert_eq!(scripted.bakes("container.script"), 2, "the stale container should bake again");
	assert_eq!(scripted.bakes("container.script#first"), 0);
}

#[r#async::test]
async fn a_resource_its_bake_no_longer_stores_is_removed() {
	let scripted = Scripted::new();
	scripted.sources().add_file("container.script", b"out first\nout second");

	scripted.manager.bake_if_stale("container.script").await.unwrap();
	assert!(scripted.stored("container.script#second").await);

	scripted.sources().add_file("container.script", b"out first");
	scripted.manager.bake_if_stale("container.script").await.unwrap();

	assert!(scripted.stored("container.script#first").await);
	assert!(!scripted.stored("container.script#second").await);
}

#[r#async::test]
async fn a_resource_a_failed_bake_stored_is_removed_once_its_bake_no_longer_stores_it() {
	let scripted = Scripted::new();
	scripted.sources().add_file("container.script", b"out part\nfail");

	assert!(scripted.manager.bake_if_stale("container.script").await.is_err());
	assert!(scripted.stored("container.script#part").await);

	scripted.sources().add_file("container.script", b"");
	scripted.manager.bake_if_stale("container.script").await.unwrap();

	assert!(!scripted.stored("container.script#part").await);
}

#[r#async::test]
async fn a_resource_two_bakes_store_stays_until_neither_stores_it() {
	let scripted = Scripted::new();
	scripted.sources().add_file("shared.script", b"out skeleton");
	// Both IDs name the same source, as a model and one of its clips do, and both store its skeleton.
	scripted.manager.bake_if_stale("shared.script").await.unwrap();
	scripted.manager.bake_if_stale("shared.script#clip").await.unwrap();

	scripted.sources().add_file("shared.script", b"edited");
	scripted.manager.bake_if_stale("shared.script").await.unwrap();
	assert!(
		scripted.stored("shared.script#skeleton").await,
		"the clip's bake still stores it"
	);

	scripted.manager.bake_if_stale("shared.script#clip").await.unwrap();
	assert!(!scripted.stored("shared.script#skeleton").await);
}

#[r#async::test]
async fn a_bake_checks_a_dependency_that_reads_what_the_bake_itself_stores() {
	let scripted = Scripted::new();
	scripted.sources().add_file("container.script", b"at - out shared");
	scripted.manager.bake_if_stale("container.script").await.unwrap();

	// The container now bakes a part of itself, and the part reads a resource only the container stores.
	scripted.sources().add_file(
		"container.script",
		b"at - out shared\nat - dep container.script#part\nat part dep container.script#shared",
	);
	scripted.manager.bake_if_stale("container.script").await.unwrap();
	assert_eq!(scripted.bakes("container.script"), 2);
	assert_eq!(scripted.bakes("container.script#part"), 1);

	// Checking the container checks the part, which must not wait for the container to check what it stored.
	scripted.manager.bake_if_stale("container.script").await.unwrap();
	assert_eq!(scripted.bakes("container.script"), 2, "nothing changed");
	assert_eq!(scripted.bakes("container.script#shared"), 0, "only the container stores it");
}

#[r#async::test]
async fn assets_baked_from_each_other_fail_instead_of_waiting_forever() {
	let scripted = Scripted::new();
	scripted.sources().add_file("first.script", b"dep second.script");
	scripted.sources().add_file("second.script", b"dep first.script");

	assert_eq!(
		scripted.manager.bake_if_stale("first.script").await,
		Err(LoadMessages::FailedToBake {
			asset: "first.script".to_string(),
			error: LoadErrors::DependencyCycle,
		})
	);
}

#[r#async::test]
async fn a_resource_read_through_the_bakes_resource_manager_is_an_input() {
	let scripted = Scripted::new();
	scripted.sources().add_file("reader.script", b"load read.script");
	scripted.sources().add_file("read.script", b"payload first");

	scripted.manager.bake_if_stale("read.script").await.unwrap();
	scripted.manager.bake_if_stale("reader.script").await.unwrap();
	scripted.manager.bake_if_stale("reader.script").await.unwrap();
	assert_eq!(scripted.bakes("reader.script"), 1);

	scripted.sources().add_file("read.script", b"payload second");
	scripted.manager.bake_if_stale("reader.script").await.unwrap();

	assert_eq!(
		scripted.bakes("read.script"),
		2,
		"checking the reader makes what it read current"
	);
	assert_eq!(scripted.bakes("reader.script"), 2);
}

#[r#async::test]
async fn a_failed_bake_leaves_the_asset_stale_even_once_its_sources_are_restored() {
	let scripted = Scripted::new();
	scripted.sources().add_file("asset.script", b"out first");
	scripted.manager.bake_if_stale("asset.script").await.unwrap();

	scripted.sources().add_file("asset.script", b"out other\nfail");
	assert!(scripted.manager.bake_if_stale("asset.script").await.is_err());

	// The failed bake stored `other`, so the store no longer holds what the first bake recorded.
	scripted.sources().add_file("asset.script", b"out first");
	scripted.manager.bake_if_stale("asset.script").await.unwrap();

	assert_eq!(scripted.bakes("asset.script"), 3);
}

#[r#async::test]
async fn a_dependency_that_failed_rebakes_its_parent_once_it_works() {
	let scripted = Scripted::new();
	scripted.sources().add_file("parent.script", b"try child.script");
	scripted.sources().add_file("child.script", b"fail");

	scripted.manager.bake_if_stale("parent.script").await.unwrap();
	scripted.manager.bake_if_stale("parent.script").await.unwrap();
	assert_eq!(
		scripted.bakes("parent.script"),
		1,
		"a dependency that still fails changes nothing"
	);

	scripted.sources().add_file("child.script", b"payload fixed");
	scripted.manager.bake_if_stale("parent.script").await.unwrap();

	assert_eq!(scripted.bakes("parent.script"), 2);
}

#[r#async::test]
async fn a_forced_rebuild_bakes_the_root_and_what_it_is_baked_from_and_nothing_else() {
	let first = Scripted::new();
	first.sources().add_file("root.script", b"dep shared.script");
	first.sources().add_file("shared.script", b"payload shared");
	first.sources().add_file("unrelated.script", b"payload unrelated");

	for id in ["root.script", "unrelated.script"] {
		first.manager.bake_if_stale(id).await.unwrap();
	}

	let forced = first.next(|_| {});
	forced.manager.rebuild("root.script").await.unwrap();
	forced.manager.bake_if_stale("unrelated.script").await.unwrap();

	assert_eq!(forced.bakes("root.script"), 1);
	assert_eq!(forced.bakes("shared.script"), 1);
	assert_eq!(forced.bakes("unrelated.script"), 0);
}

#[r#async::test]
async fn a_query_bake_goes_stale_when_a_match_appears_changes_or_disappears() {
	let scripted = Scripted::new();
	scripted.sources().add_file("gather.script", b"query");
	scripted.sources().add_file("a.script", b"variant\npayload a");

	scripted.manager.bake_if_stale("a.script").await.unwrap();
	scripted.manager.bake_if_stale("gather.script").await.unwrap();
	scripted.manager.bake_if_stale("gather.script").await.unwrap();
	assert_eq!(scripted.bakes("gather.script"), 1, "an unchanged match set is current");

	scripted.sources().add_file("b.script", b"variant\npayload b");
	scripted.manager.bake_if_stale("b.script").await.unwrap();
	scripted.manager.bake_if_stale("gather.script").await.unwrap();
	assert_eq!(scripted.bakes("gather.script"), 2, "a new match");

	// The gathering bake makes its matches current, so the edit reaches it without a request for the match.
	scripted.sources().add_file("a.script", b"variant\npayload edited");
	scripted.manager.bake_if_stale("gather.script").await.unwrap();
	assert_eq!(scripted.bakes("a.script"), 2);
	assert_eq!(scripted.bakes("gather.script"), 3, "a changed match");

	crate::resource::WriteStorageBackend::delete(scripted.resources(), ResourceId::new("b.script"), &mut |_| true)
		.await
		.unwrap();
	scripted.manager.bake_if_stale("gather.script").await.unwrap();
	assert_eq!(scripted.bakes("gather.script"), 4, "a removed match");
}

/// A match stored while a gathering bake runs, after its query, is one the bake missed, so the next request
/// gathers again even while sources hold still.
#[r#async::test]
async fn a_query_bake_goes_stale_when_a_match_appears_while_it_runs() {
	let scripted = Scripted::over(
		(Box::new(TestStorageBackend::new()), Box::new(MemoryStorageBackend::new())),
		AssetManager::verify_once,
	);
	scripted.sources().add_file("gather.script", b"query\ntry late.script");
	scripted.sources().add_file("late.script", b"variant\npayload late");

	scripted.manager.bake_if_stale("gather.script").await.unwrap();
	scripted.manager.bake_if_stale("gather.script").await.unwrap();

	assert_eq!(
		scripted.bakes("gather.script"),
		2,
		"the first bake's query ran before the match was stored"
	);
}

#[r#async::test]
async fn a_listing_bake_goes_stale_when_a_matching_source_appears() {
	let scripted = Scripted::new();
	scripted.sources().add_file("database.script", b"list clips/*");
	scripted.sources().add_file("clips/walk.script", b"");

	scripted.manager.bake_if_stale("database.script").await.unwrap();

	scripted.sources().add_file("other/run.script", b"");
	scripted.manager.bake_if_stale("database.script").await.unwrap();
	assert_eq!(
		scripted.bakes("database.script"),
		1,
		"a source the pattern doesn't match changes nothing"
	);

	scripted.sources().add_file("clips/run.script", b"");
	scripted.manager.bake_if_stale("database.script").await.unwrap();
	assert_eq!(scripted.bakes("database.script"), 2);
}

#[r#async::test]
async fn a_file_whose_modification_time_changed_but_not_its_content_stays_current() {
	let directory = std::env::temp_dir().join(format!("byte-engine-freshness-{}", std::process::id()));
	let _ = std::fs::remove_dir_all(&directory);
	std::fs::create_dir_all(&directory).unwrap();
	let source = directory.join("asset.script");
	std::fs::write(&source, b"payload first").unwrap();

	let scripted = Scripted::over(
		(
			Box::new(crate::asset::FileStorageBackend::new(directory.clone())),
			Box::new(MemoryStorageBackend::new()),
		),
		|_| {},
	);
	let manager = &scripted.manager;
	let bakes = || scripted.bakes("asset.script");
	let touch = |seconds: u64| {
		let modified = std::time::UNIX_EPOCH + Duration::from_secs(seconds);
		std::fs::File::options()
			.write(true)
			.open(&source)
			.unwrap()
			.set_modified(modified)
			.unwrap();
	};

	touch(1_000_000);
	manager.bake_if_stale("asset.script").await.unwrap();

	touch(2_000_000);
	manager.bake_if_stale("asset.script").await.unwrap();
	assert_eq!(bakes(), 1, "the same content with a new modification time is unchanged");

	// The same size, so only the content tells the edit apart.
	std::fs::write(&source, b"payload other").unwrap();
	touch(3_000_000);
	manager.bake_if_stale("asset.script").await.unwrap();
	assert_eq!(bakes(), 2);

	let _ = std::fs::remove_dir_all(&directory);
}

#[r#async::test]
async fn concurrent_bakes_for_one_asset_and_store_share_one_invocation() {
	let (asset_manager, started, release) = coordinating_asset_manager(false, false);

	let (_, first, second, third) = asset_manager.with_workers(async |workers| {
		std::future::join!(
			release_once_started(&started[0], release),
			workers.bake("coalesced.test"),
			workers.bake("coalesced.test"),
			workers.bake("coalesced.test"),
		)
		.await
	});

	assert_eq!((first, second, third), (Ok(()), Ok(()), Ok(())));
	assert_eq!(coordinated_bakes(&asset_manager), 1);
}

#[r#async::test]
async fn concurrent_failures_are_shared_but_later_bakes_retry() {
	let (asset_manager, started, release) = coordinating_asset_manager(true, false);

	let (_, first, follower) = asset_manager.with_workers(async |workers| {
		std::future::join!(
			release_once_started(&started[0], release),
			workers.bake("failed.test"),
			workers.bake("failed.test"),
		)
		.await
	});

	assert_eq!(first, follower);
	assert_eq!(coordinated_bakes(&asset_manager), 1);

	let retry = asset_manager.bake("failed.test").await;

	assert_eq!(retry, first);
	assert_eq!(coordinated_bakes(&asset_manager), 2);
}

#[r#async::test]
async fn completed_explicit_bake_is_not_memoized() {
	let (asset_manager, started, release) = coordinating_asset_manager(false, true);

	let (_, first) = asset_manager.with_workers(async |workers| {
		std::future::join!(release_once_started(&started[0], release), workers.bake("repeat.test")).await
	});

	assert_eq!(first, Ok(()));
	assert_eq!(asset_manager.bake("repeat.test").await, Ok(()));
	assert_eq!(coordinated_bakes(&asset_manager), 2);
}

#[r#async::test]
async fn different_assets_run_independently() {
	let (asset_manager, started, release) = coordinating_asset_manager(false, false);

	let (_, first, second) = asset_manager.with_workers(async |workers| {
		std::future::join!(
			release_once_started(&started[1], release),
			workers.bake("first.test"),
			workers.bake("second.test"),
		)
		.await
	});

	assert_eq!((first, second), (Ok(()), Ok(())));
	assert_eq!(coordinated_bakes(&asset_manager), 2);
}

#[r#async::test]
async fn admitted_parent_can_claim_a_dependency_before_a_memory_waiting_root() {
	let (started, started_announcement) = announcement::Announcement::new();

	let (release, release_announcement) = announcement::Announcement::new();

	let parent_started_for_root = started_announcement.listener();

	let parent_started_for_release = started_announcement.listener();

	let mut asset_manager = AssetManager::new(TestStorageBackend::new(), MemoryStorageBackend::new());

	asset_manager.set_bake_memory_budget(NonZeroUsize::MIN);

	asset_manager.add_asset_handler(DelayedDependencyAssetHandler {
		started: Mutex::new(Some(started)),
		release: release_announcement.listener(),
	});

	let (parent, competing_root, ()) = asset_manager.with_workers(async |workers| {
		let parent = workers.bake("root.parent");

		let competing_root = async {
			parent_started_for_root.listen().await.unwrap();

			workers.bake("child.test").await
		};

		let release_parent = async {
			parent_started_for_release.listen().await.unwrap();

			compio::time::sleep(Duration::from_millis(10)).await;

			release.announce(()).unwrap();
		};

		compio::time::timeout(Duration::from_secs(1), async {
			std::future::join!(parent, competing_root, release_parent).await
		})
		.await
		.expect("the admitted parent and competing root should not deadlock")
	});

	assert_eq!(parent, Ok(()));
	assert_eq!(competing_root, Ok(()));
}

#[r#async::test]
async fn batched_dependencies_start_before_parent_continues() {
	let (mut asset_manager, started, release) = coordinating_asset_manager(false, false);

	// A one-byte budget proves child requests inherit the parent's scope instead of waiting behind it.
	asset_manager.set_bake_memory_budget(NonZeroUsize::MIN);

	asset_manager.add_asset_handler(BatchedDependencyAssetHandler);

	let (_, result) = asset_manager.with_workers(async |workers| {
		std::future::join!(release_once_started(&started[1], release), workers.bake("parent.batch")).await
	});

	assert_eq!(result, Ok(()));
	assert_eq!(coordinated_bakes(&asset_manager), 2);
}

#[cfg(debug_assertions)]
#[r#async::test]
async fn handler_trace_keeps_ordered_info_and_warning_items_for_a_baked_resource() {
	let asset_manager = test_asset_manager(TestStorageBackend::new());
	let resource_storage_backend = asset_manager.memory_storage();

	asset_manager
		.bake("messages.test")
		.await
		.expect("message fixture should bake");

	// A new bake replaces the prior trace instead of accumulating stale messages.
	asset_manager
		.bake("messages.test")
		.await
		.expect("message fixture should rebake");

	let items = asset_manager.resource_trace().items("messages.test");

	assert_eq!(items.len(), 2);
	assert_eq!(items[0].level(), ResourceTraceLevel::Info);
	assert_eq!(items[0].message(), "Imported test metadata.");
	assert_eq!(items[1].level(), ResourceTraceLevel::Warn);
	assert_eq!(items[1].message(), "Discarded 1 optional test value.");
	assert_eq!(
		resource_storage_backend
			.read_trace(ResourceId::new("messages.test"))
			.await
			.unwrap(),
		items
	);
}

#[cfg(debug_assertions)]
#[r#async::test]
async fn handler_error_trace_survives_when_the_resource_bake_fails() {
	let asset_manager = test_asset_manager(TestStorageBackend::new());
	let resource_storage_backend = asset_manager.memory_storage();

	let result = asset_manager.bake("failed.test").await;

	assert_eq!(
		result,
		Err(LoadMessages::FailedToBake {
			asset: "failed.test".to_string(),
			error: LoadErrors::FailedToProcess,
		})
	);
	assert!(
		resource_storage_backend
			.get_resource(ResourceId::new("failed.test"))
			.is_none()
	);

	let items = asset_manager.resource_trace().items("failed.test");

	assert_eq!(items.len(), 1);
	assert_eq!(items[0].level(), ResourceTraceLevel::Error);
	assert_eq!(
		items[0].message(),
		"Test resource is malformed. The most likely cause is the intentionally invalid fixture data."
	);
	assert_eq!(
		resource_storage_backend
			.read_trace(ResourceId::new("failed.test"))
			.await
			.unwrap(),
		items
	);
	assert_eq!(asset_manager.resource_trace().resource_ids(), vec!["failed.test"]);
}

#[r#async::test]
async fn bakes_that_store_or_fail_reach_the_bake_reporter() {
	let asset_storage = TestStorageBackend::new();
	asset_storage.add_file("kept.test", b"kept");
	let mut stores = versioned_asset_manager(asset_storage);
	let (reporter, mut reports) = crate::asset::bake_state::Reports::capture();
	stores.set_bake_reporter(reporter);
	stores.bake("kept.test").await.expect("the asset bakes");
	{
		let states = reports.all();
		assert_eq!(states.first().map(|state| state.baking[0].id.as_str()), Some("kept.test"));
		let last = states.last().expect("a report");
		assert!(last.baking.is_empty());
		assert_eq!((last.baked, last.failed), (1, 0));
		assert_eq!(last.finished[0].id, "kept.test");
		assert!(last.finished[0].ok);
	}

	let mut fails = test_asset_manager(TestStorageBackend::new());
	let (reporter, mut reports) = crate::asset::bake_state::Reports::capture();
	fails.set_bake_reporter(reporter);
	assert!(fails.bake("failed.test").await.is_err());
	let last = reports.all().last().cloned().expect("a report");
	assert_eq!((last.baked, last.failed), (0, 1));
	assert_eq!(last.finished[0].id, "failed.test");
	assert!(!last.finished[0].ok);
}

#[r#async::test]
async fn a_bake_that_stores_no_resource_under_the_requested_id_fails() {
	let asset_manager = test_asset_manager(TestStorageBackend::new());

	let result = asset_manager.bake("mismatched.test").await;

	assert_eq!(
		result,
		Err(LoadMessages::FailedToBake {
			asset: "mismatched.test".to_string(),
			error: LoadErrors::RequestedNotStored,
		})
	);
	// Only development builds keep a resource trace.
	#[cfg(debug_assertions)]
	assert!(asset_manager.resource_trace().has_error(ResourceId::new("mismatched.test")));
}

/// The `Products` struct sends what a bake intercepted to a test, which checks that the manager lets go of it.
struct Products(flume::Sender<String>);

impl BakeInterceptor for Products {
	fn wants(&self, _: &str) -> bool {
		true
	}

	fn receive(&self, name: String, _: Vec<u8>) {
		let _ = self.0.send(name);
	}
}

/// Writes `root.script`, whose source and whose slow dependency both changed since `bake`, so the root's
/// freshness check stops at its own source while the dependency's check is still rebaking it.
async fn orphan_a_dependency_rebake(sources: &TestStorageBackend, bake: impl AsyncFn()) {
	sources.add_file("root.script", b"dep slow.script");
	sources.add_file("slow.script", b"payload first");
	bake().await;
	sources.add_file("root.script", b"payload alone");
	sources.add_file("slow.script", b"wait 300\npayload second");
}

#[r#async::test]
async fn dropping_the_manager_after_its_bakes_closes_the_resource_store() {
	let directory = std::env::temp_dir().join(format!("byte-engine-store-release-{}", std::process::id()));
	let _ = std::fs::remove_dir_all(&directory);
	let open = || Box::new(crate::resource::ReDBStorageBackend::new_writable(directory.clone(), None, None).unwrap());

	let first = Scripted::over((Box::new(TestStorageBackend::new()), open()), |_| {});
	orphan_a_dependency_rebake(first.sources(), async || {
		first.manager.bake_if_stale("root.script").await.unwrap()
	})
	.await;
	let (sources, store) = first.manager.into_storage();
	drop(store);

	let second = Scripted::over((sources, open()), |_| {});
	second.manager.bake_if_stale("root.script").await.unwrap();
	drop(second);

	assert!(
		crate::resource::ReDBStorageBackend::new_writable(directory.clone(), None, None).is_ok(),
		"no bake should still hold the store"
	);
	let _ = std::fs::remove_dir_all(&directory);
}

#[r#async::test]
async fn dropping_the_manager_after_its_bakes_releases_the_interceptor() {
	let first = Scripted::new();
	orphan_a_dependency_rebake(first.sources(), async || {
		first.manager.bake_if_stale("root.script").await.unwrap()
	})
	.await;

	let (products, received) = flume::unbounded();
	let second = first.next(|manager| manager.set_interceptor(Box::new(Products(products))));
	second.manager.bake_if_stale("root.script").await.unwrap();
	drop(second);

	assert!(received.is_disconnected(), "no bake should still hold the interceptor");
}

/// The `Marked` struct is a model a post-process can visibly change: each post-process that sees it adds its mark.
#[derive(serde::Serialize, serde::Deserialize, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
struct Marked {
	marks: Vec<String>,
}

impl Model for Marked {
	fn get_class() -> &'static str {
		"Marked"
	}
}

/// The `MarkedAssetHandler` struct bakes `.marked` sources into [`Marked`] resources through every store path: a
/// source line `part` stores a `#part` resource besides the requested one, and `owned` stores the requested one through
/// the owned-payload path, which commits a transaction, instead of `store`. Other sources store a
/// [`TestResource`] when they contain `plain`.
#[derive(Default)]
struct MarkedAssetHandler {
	invocations: AtomicUsize,
}

impl AssetHandler for MarkedAssetHandler {
	fn can_handle(&self, id: &str) -> bool {
		id == "marked"
	}

	async fn bake<'a>(&'a self, context: BakeContext<'a>, id: ResourceId<'a>) -> Result<(), LoadErrors> {
		self.invocations.fetch_add(1, Ordering::SeqCst);
		let source = context.resolve(id).await?;
		let script = String::from_utf8(source.to_vec()).map_err(|_| LoadErrors::FailedToProcess)?;
		let marked = || Marked {
			marks: vec!["baked".to_string()],
		};

		if script.contains("part") {
			let part = format!("{}#part", id.as_ref());
			context
				.store(ProcessedAsset::new(ResourceId::new(&part), marked()), &[])
				.await?;
		}
		if script.contains("plain") {
			return context.store(ProcessedAsset::new(id, TestResource {}), &[]).await.map(drop);
		}
		if script.contains("owned") {
			return context
				.store_owned(ProcessedAsset::new(id, marked()), b"payload".to_vec())
				.await
				.map(drop);
		}
		context.store(ProcessedAsset::new(id, marked()), &[]).await.map(drop)
	}
}

/// The `Mark` struct is a post-process that adds `mark` to every [`Marked`] resource, or fails the bake when `mark`
/// is `fail`. Its identity is `identity`.
struct Mark {
	mark: &'static str,
	identity: u64,
}

impl PostProcess for Mark {
	type Model = Marked;

	fn identity(&self) -> u64 {
		self.identity
	}

	fn process(&self, _: &BakeContext<'_>, _: ResourceId<'_>, model: &mut Marked) -> Result<(), LoadErrors> {
		if self.mark == "fail" {
			return Err(LoadErrors::FailedToProcess);
		}
		model.marks.push(self.mark.to_string());
		Ok(())
	}
}

/// Builds a manager with [`MarkedAssetHandler`] over `storage`, after `configure` installs post-processes.
fn marked_over(
	(sources, resources): (Box<dyn DynStorageBackend>, Box<dyn DynResourceStorageBackend>),
	configure: impl FnOnce(&mut AssetManager),
) -> AssetManager {
	let mut manager = AssetManager::from_boxed(sources, resources);
	manager.add_asset_handler(MarkedAssetHandler::default());
	configure(&mut manager);
	manager
}

/// Returns the marks the stored [`Marked`] resource `id` carries.
async fn stored_marks(manager: &AssetManager, id: &str) -> Vec<String> {
	let (resource, _) = manager
		.memory_storage()
		.read(ResourceId::new(id))
		.await
		.unwrap_or_else(|| panic!("'{id}' should be stored"));
	crate::from_slice::<Marked>(resource.resource()).unwrap().marks
}

fn marked_bakes(manager: &AssetManager) -> usize {
	manager.handler_as::<MarkedAssetHandler>().invocations.load(Ordering::SeqCst)
}

#[r#async::test]
async fn a_post_process_changes_every_resource_of_its_class_whichever_way_it_is_stored() {
	let manager = marked_over(
		(Box::new(TestStorageBackend::new()), Box::new(MemoryStorageBackend::new())),
		|manager| {
			manager.add_post_process(Mark {
				mark: "first",
				identity: 1,
			});
			manager.add_post_process(Mark {
				mark: "second",
				identity: 2,
			});
		},
	);
	manager.test_sources().add_file("borrowed.marked", b"part");
	manager.test_sources().add_file("owned.marked", b"owned");

	manager.bake("borrowed.marked").await.unwrap();
	manager.bake("owned.marked").await.unwrap();

	let expected = ["baked", "first", "second"];
	assert_eq!(
		stored_marks(&manager, "borrowed.marked").await,
		expected,
		"the requested store"
	);
	assert_eq!(
		stored_marks(&manager, "borrowed.marked#part").await,
		expected,
		"another resource of the bake"
	);
	assert_eq!(stored_marks(&manager, "owned.marked").await, expected, "the transaction path");
}

#[r#async::test]
async fn a_post_process_skips_resources_of_other_classes() {
	let manager = marked_over(
		(Box::new(TestStorageBackend::new()), Box::new(MemoryStorageBackend::new())),
		|manager| {
			manager.add_post_process(Mark {
				mark: "fail",
				identity: 1,
			})
		},
	);
	manager.test_sources().add_file("plain.marked", b"plain");

	manager
		.bake("plain.marked")
		.await
		.expect("a failing post-process of another class should not run");
}

#[r#async::test]
async fn a_post_process_that_fails_fails_the_bake_and_stores_nothing() {
	let manager = marked_over(
		(Box::new(TestStorageBackend::new()), Box::new(MemoryStorageBackend::new())),
		|manager| {
			manager.add_post_process(Mark {
				mark: "fail",
				identity: 1,
			})
		},
	);
	manager.test_sources().add_file("source.marked", b"");

	let result = manager.bake("source.marked").await;

	assert_eq!(
		result,
		Err(LoadMessages::FailedToBake {
			asset: "source.marked".to_string(),
			error: LoadErrors::FailedToProcess,
		})
	);
	assert!(manager.memory_storage().get_resources().is_empty());
}

#[r#async::test]
async fn a_post_process_installed_or_reconfigured_makes_its_class_stale() {
	let mut stores: Option<(Box<dyn DynStorageBackend>, Box<dyn DynResourceStorageBackend>)> = Some((
		Box::new({
			let sources = TestStorageBackend::new();
			sources.add_file("source.marked", b"");
			sources.add_file("plain.marked", b"plain");
			sources
		}),
		Box::new(MemoryStorageBackend::new()),
	));
	// Each run is a new manager over the stores the last run baked into, with the post-processes `identities` name.
	let mut run = async |identities: &[u64]| {
		let manager = marked_over(stores.take().unwrap(), |manager| {
			for &identity in identities {
				manager.add_post_process(Mark { mark: "mark", identity });
			}
		});
		manager.bake_if_stale("source.marked").await.unwrap();
		let marked = marked_bakes(&manager);
		manager.bake_if_stale("plain.marked").await.unwrap();
		let bakes = (marked, marked_bakes(&manager) - marked);
		stores = Some(manager.into_storage());
		bakes
	};

	assert_eq!(run(&[]).await, (1, 1));
	assert_eq!(run(&[]).await, (0, 0), "nothing changed");
	assert_eq!(run(&[1]).await, (1, 0), "installing the first post-process of a class");
	assert_eq!(run(&[1]).await, (0, 0), "the same post-process");
	assert_eq!(run(&[2]).await, (1, 0), "a reconfigured post-process");
	assert_eq!(run(&[2, 1]).await, (1, 0), "an added post-process");
	assert_eq!(run(&[1, 2]).await, (1, 0), "reordered post-processes");
	assert_eq!(run(&[]).await, (1, 0), "removed post-processes");
}

/// The `PayloadAssetHandler` struct stores a payload whose size and store path the asset ID selects.
///
/// `<size>.slice.payload` stores borrowed bytes, `<size>.owned.payload` stores an owned buffer,
/// `<size>.stream.payload` writes through a transaction, `<size>.group.payload` stores it in a group after a one-byte
/// `#part`, and `parent.payload` depends on `2048.slice.payload`.
struct PayloadAssetHandler;

impl AssetHandler for PayloadAssetHandler {
	fn can_handle(&self, id: &str) -> bool {
		id == "payload"
	}

	async fn bake<'a>(&'a self, context: BakeContext<'a>, id: ResourceId<'a>) -> Result<(), LoadErrors> {
		let base = id.get_base();
		let mut parts = base.as_ref().split('.');
		let size_or_parent = parts.next().unwrap_or_default();

		if size_or_parent == "parent" {
			context.bake_dependency::<TestResource>("2048.slice.payload").await?;

			return context.store(ProcessedAsset::new(id, TestResource {}), &[]).await.map(drop);
		}

		let data = vec![0u8; size_or_parent.parse().expect("the fixture ID should start with a byte count")];
		let resource = ProcessedAsset::new(id, TestResource {});

		match parts.next() {
			Some("slice") => context.store(resource, &data).await.map(drop),
			Some("owned") => context.store_owned(resource, data).await.map(drop),
			Some("group") => {
				let part = format!("{}#part", id.as_ref());
				let part = ProcessedAsset::new(ResourceId::new(&part), TestResource {});
				context.store_group(vec![(part, vec![0u8]), (resource, data)]).await
			}
			_ => {
				let mut transaction = context.begin_resource(id, data.len()).await?;
				transaction.write_all(&data).await.map_err(|_| LoadErrors::FailedToStore)?;
				context.commit(transaction, resource).await.map(drop)
			}
		}
	}
}

/// The `MaxPayloadSize` struct rejects resources whose payload is larger than a byte limit, like a project rule.
struct MaxPayloadSize(usize);

impl crate::asset::validation::ResourceValidator for MaxPayloadSize {
	fn validate(&self, _: &ProcessedAsset, payload_size: usize) -> Result<(), String> {
		if payload_size <= self.0 {
			return Ok(());
		}
		Err(format!(
			"The payload is {payload_size} bytes, over the {}-byte limit.",
			self.0
		))
	}
}

#[r#async::test]
async fn validators_reject_oversized_resources_on_every_store_path_without_storing_them() {
	let mut asset_manager = AssetManager::new(TestStorageBackend::new(), MemoryStorageBackend::new());
	asset_manager.add_asset_handler(PayloadAssetHandler);
	asset_manager.add_resource_validator(MaxPayloadSize(1024));

	for path in ["slice", "owned", "stream", "group"] {
		let accepted = format!("1024.{path}.payload");
		asset_manager
			.bake(&accepted)
			.await
			.expect("a payload at the limit should bake");
		assert!(
			asset_manager
				.memory_storage()
				.read(ResourceId::new(&accepted))
				.await
				.is_some()
		);

		let rejected = format!("2048.{path}.payload");
		assert_eq!(
			asset_manager.bake(&rejected).await,
			Err(LoadMessages::FailedToBake {
				asset: rejected.clone(),
				error: LoadErrors::ValidationFailed,
			})
		);
		assert!(
			asset_manager
				.memory_storage()
				.read(ResourceId::new(&rejected))
				.await
				.is_none()
		);
	}

	// A group is stored whole or not at all, and its bake is the producer of what it stores besides the requested ID.
	let stored = |id: &'static str| {
		let storage = asset_manager.memory_storage();
		async move { storage.read(ResourceId::new(id)).await.is_some() }
	};
	assert!(stored("1024.group.payload#part").await);
	assert!(!stored("2048.group.payload#part").await, "a part beside a rejected resource");
	assert_eq!(
		asset_manager
			.memory_storage()
			.read_provenance(ResourceId::new("1024.group.payload"))
			.unwrap()
			.unwrap()
			.outputs(),
		["1024.group.payload#part"]
	);

	// A rejected dependency fails the resource that needs it.
	assert!(matches!(
		asset_manager.bake("parent.payload").await,
		Err(LoadMessages::FailedToBake {
			error: LoadErrors::FailedToProcess,
			..
		})
	));

	#[cfg(debug_assertions)]
	assert_eq!(
		asset_manager.resource_trace().items("2048.slice.payload")[0].message(),
		"Rejected resource '2048.slice.payload'. The payload is 2048 bytes, over the 1024-byte limit."
	);
}
