use std::{
	sync::atomic::{AtomicUsize, Ordering},
	time::Duration,
};

use super::*;
#[cfg(debug_assertions)]
use crate::asset::ResourceTraceLevel;
use crate::{
	Model, ProcessedAsset,
	asset::{handler::LoadErrors, storage_backend::tests::TestStorageBackend, validation::ResourceValidator},
	r#async,
	resource::{ReadStorageBackend, WriteStorageBackend, storage_backend::MemoryStorageBackend},
};

#[derive(serde::Serialize, serde::Deserialize, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
struct TestResource {}
impl Model for TestResource {
	fn get_class() -> &'static str {
		"TestResource"
	}
}

#[derive(serde::Serialize, serde::Deserialize, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
struct TestVariant {}
impl Model for TestVariant {
	fn get_class() -> &'static str {
		"TestVariant"
	}
}

#[derive(serde::Serialize, serde::Deserialize, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
struct Marked {
	marks: Vec<String>,
}
impl Model for Marked {
	fn get_class() -> &'static str {
		"Marked"
	}
}

struct CompoundBeadAssetHandler;
impl AssetHandler for CompoundBeadAssetHandler {
	fn can_handle(&self, asset_type: &str) -> bool {
		asset_type.eq_ignore_ascii_case("environment.bead")
	}

	async fn bake<'a>(&'a self, context: BakeContext<'a>, id: ResourceId<'a>) -> Result<(), LoadErrors> {
		let source = context.resolve(id).await?;
		context.store(ProcessedAsset::new(id, TestResource {}), &source).await.map(drop)
	}
}

struct CoordinatingAssetHandler {
	invocations: AtomicUsize,
	started: Vec<Mutex<Option<announcement::Announcer<()>>>>,
	release: announcement::Listener<()>,
	fail: bool,
	block_first_only: bool,
}

impl AssetHandler for CoordinatingAssetHandler {
	fn can_handle(&self, id: &str) -> bool {
		id == "test"
	}

	async fn bake<'a>(&'a self, context: BakeContext<'a>, id: ResourceId<'a>) -> Result<(), LoadErrors> {
		let invocation = self.invocations.fetch_add(1, Ordering::SeqCst);
		self.started[invocation].lock().take().unwrap().announce(()).unwrap();
		if !self.block_first_only || invocation == 0 {
			self.release.listen().await.unwrap();
		}
		if self.fail {
			Err(LoadErrors::FailedToProcess)
		} else {
			context.store(ProcessedAsset::new(id, TestResource {}), &[]).await.map(drop)
		}
	}
}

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

fn coordinated_bakes(manager: &AssetManager) -> usize {
	manager.handler_as::<CoordinatingAssetHandler>().invocations.load(Ordering::SeqCst)
}

async fn release_once_started(started: &announcement::Listener<()>, release: announcement::Announcer<()>) {
	started.listen().await.unwrap();
	release.announce(()).unwrap();
}

struct BatchedDependencyAssetHandler;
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
			self.started.lock().take().unwrap().announce(()).unwrap();
			self.release.listen().await.unwrap();
			context.bake_dependency::<TestResource>("child.test").await?;
		}
		context.store(ProcessedAsset::new(id, TestResource {}), &[]).await.map(drop)
	}
}

/// Bakes `.script` sources line-by-line: `dep`, `try`, `link`, `setting`, `parameter`, `elements`, `under`, `query`, `list`, `load`, `out`, `sidecar`,
/// `resolve`, `info`, `warn`, `error`, `store_only`, `variant`, `marked`, `owned`, `stream`, `group`, `payload`,
/// `zeros`, `fail`, `wait`, and `at <fragment|-> <cmd>`. `group` stores the resource in a group after a one-byte
/// `#part`.
#[derive(Default)]
struct ScriptedAssetHandler {
	invocations: Mutex<HashMap<String, usize>>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ScriptKind {
	Resource,
	Variant,
	Marked,
}

#[derive(Clone, Copy)]
enum StoreMode {
	Slice,
	Owned,
	Stream,
	Group,
}

impl ScriptedAssetHandler {
	fn asset(id: ResourceId<'_>, kind: ScriptKind) -> ProcessedAsset {
		match kind {
			ScriptKind::Resource => ProcessedAsset::new(id, TestResource {}),
			ScriptKind::Variant => ProcessedAsset::new(id, TestVariant {}),
			ScriptKind::Marked => ProcessedAsset::new(id, Marked { marks: vec!["baked".into()] }),
		}
	}
}

impl AssetHandler for ScriptedAssetHandler {
	fn can_handle(&self, id: &str) -> bool {
		id == "script"
	}

	fn classes(&self, _: &str) -> &'static [&'static str] {
		&["TestResource", "Marked"]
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
		let mut payload = Vec::new();
		let mut kind = ScriptKind::Resource;
		let mut store_mode = StoreMode::Slice;

		let fragment = id.get_fragment();
		let fragment = fragment.as_ref().map_or("-", |f| f.as_ref());

		for line in script.lines() {
			let line = match line.strip_prefix("at ").and_then(|rest| rest.split_once(' ')) {
				Some((at, _)) if at != fragment => continue,
				Some((_, rest)) => rest,
				None => line,
			};
			let (cmd, arg) = line.split_once(' ').unwrap_or((line, ""));
			match cmd {
				"dep" => {
					context.bake_dependency::<TestResource>(arg).await?;
				}
				"try" => {
					let _ = context.bake_dependency::<TestResource>(arg).await;
				}
				"link" => {
					let _ = context.link::<TestResource>(arg);
				}
				"setting" => payload.extend_from_slice(context.setting(arg).to_string().as_bytes()),
				"parameter" => {
					let _ = context.get_parameter(arg);
				}
				"elements" => {
					let _ = context.get_elements(arg).count();
				}
				"under" => {
					for parameter in context.parameters_under(arg) {
						payload.extend_from_slice(format!("{}={};", parameter.name(), parameter.value()).as_bytes());
					}
				}
				"query" => {
					let ids = context
						.query_resources(crate::resource::storage_backend::Query::new("TestVariant"))
						.await?;
					context.bake_dependencies::<TestVariant>(&ids, 4).await?;
					payload.extend_from_slice(ids.join(",").as_bytes());
				}
				"list" => payload.extend_from_slice(context.source_ids(arg).await?.join(",").as_bytes()),
				"load" => {
					let _ = context.request::<crate::resources::audio::Audio>(arg).await;
				}
				"out" => {
					let output = format!("{}#{arg}", base.as_ref());
					let bytes = if kind == ScriptKind::Marked { &[][..] } else { arg.as_bytes() };
					context.store(Self::asset(ResourceId::new(&output), kind), bytes).await?;
				}
				"sidecar" => {
					context.load_sidecar(id).await?;
				}
				"resolve" => {
					context.resolve(ResourceId::new(arg)).await?;
				}
				"info" => context.info(arg),
				"warn" => context.warn(arg),
				"error" => context.error(arg),
				"store_only" => {
					return context
						.store(ProcessedAsset::new(ResourceId::new(arg), TestResource {}), &[])
						.await
						.map(drop);
				}
				"variant" => kind = ScriptKind::Variant,
				"marked" => kind = ScriptKind::Marked,
				"owned" => store_mode = StoreMode::Owned,
				"stream" => store_mode = StoreMode::Stream,
				"group" => store_mode = StoreMode::Group,
				"payload" => payload.extend_from_slice(arg.as_bytes()),
				"zeros" => payload.resize(arg.parse().unwrap(), 0),
				"fail" => return Err(LoadErrors::FailedToProcess),
				"wait" => compio::time::sleep(Duration::from_millis(arg.parse().unwrap())).await,
				_ => {}
			}
		}

		let asset = Self::asset(id, kind);
		match store_mode {
			StoreMode::Slice => context.store(asset, &payload).await.map(drop),
			StoreMode::Owned => context.store_owned(asset, payload).await.map(drop),
			StoreMode::Stream => {
				let mut tx = context.begin_resource(id, payload.len()).await?;
				tx.write_all(&payload).await.map_err(|_| LoadErrors::FailedToStore)?;
				context.commit(tx, asset).await.map(drop)
			}
			StoreMode::Group => {
				let part = format!("{}#part", id.as_ref());
				let part = Self::asset(ResourceId::new(&part), kind);
				context.store_group(vec![(part, vec![0u8]), (asset, payload)]).await
			}
		}
	}
}

struct Scripted {
	manager: AssetManager,
}

impl Scripted {
	fn over(
		(sources, resources): (Box<dyn StorageBackend>, Box<dyn ResourceStorageBackend>),
		configure: impl FnOnce(&mut AssetManager),
	) -> Self {
		let mut manager = AssetManager::from_boxed(sources, resources);
		manager.add_asset_handler(ScriptedAssetHandler::default());
		configure(&mut manager);
		Self { manager }
	}

	fn configured(configure: impl FnOnce(&mut AssetManager)) -> Self {
		Self::over(
			(Box::new(TestStorageBackend::new()), Box::new(MemoryStorageBackend::new())),
			configure,
		)
	}

	fn new() -> Self {
		Self::configured(|_| {})
	}

	fn with_files(files: &[(&'static str, &str)]) -> Self {
		let s = Self::new();
		for &(id, body) in files {
			s.add(id, body);
		}
		s
	}

	fn next(self, configure: impl FnOnce(&mut AssetManager)) -> Self {
		Self::over(self.manager.into_storage(), configure)
	}

	fn sources(&self) -> &TestStorageBackend {
		self.manager.test_sources()
	}

	fn resources(&self) -> &MemoryStorageBackend {
		self.manager.memory_storage()
	}

	fn add(&self, id: &'static str, body: &str) {
		self.sources().add_file(id, body.as_bytes());
	}

	fn remove(&self, id: &str) {
		self.sources().remove_file(id);
	}

	async fn bake(&self, id: &str) -> Result<(), LoadMessages> {
		self.manager.bake(id).await
	}

	async fn bake_if_stale(&self, id: &str) -> Result<(), LoadMessages> {
		self.manager.bake_if_stale(id).await
	}

	async fn bake_lazy(&self, id: &str) -> Result<(), LoadMessages> {
		self.manager.bake_if_not_exists::<TestResource>(id).await.map(drop)
	}

	async fn rebuild(&self, id: &str) -> Result<(), LoadMessages> {
		self.manager.rebuild(id).await
	}

	fn bakes(&self, id: &str) -> usize {
		self.manager
			.handler_as::<ScriptedAssetHandler>()
			.invocations
			.lock()
			.get(id)
			.copied()
			.unwrap_or(0)
	}

	fn total_bakes(&self) -> usize {
		self.manager.handler_as::<ScriptedAssetHandler>().invocations.lock().values().sum()
	}

	async fn stored(&self, id: &str) -> bool {
		self.resources().read(ResourceId::new(id)).await.is_some()
	}

	async fn marks(&self, id: &str) -> Vec<String> {
		let (resource, _) = self
			.resources()
			.read(ResourceId::new(id))
			.await
			.unwrap_or_else(|| panic!("'{id}' should be stored"));
		crate::from_slice::<Marked>(resource.resource()).unwrap().marks
	}
}

#[cfg(debug_assertions)]
fn published_updates(manager: &AssetManager) -> flume::Receiver<crate::resource::ResourceUpdate> {
	let (sender, receiver) = flume::unbounded();
	manager.subscribe(sender);
	receiver
}

#[cfg(debug_assertions)]
fn reload_in_turn(manager: &AssetManager, roots: &[&str]) {
	manager.epoch.fetch_add(1, Ordering::AcqRel);
	manager.with_workers(async |workers| {
		for root in roots {
			workers.clone().reload_resource(root.to_string()).await;
		}
	});
}

#[r#async::test]
async fn discovery_filters_backend_sources_through_registered_handlers_and_sorts_ids() {
	let s = Scripted::with_files(&[
		("z-last.script", ""),
		("nested/a-first.script", ""),
		("nested/a-first.script.bead", "{}"),
		("ignored.unknown", ""),
	]);
	assert_eq!(s.manager.discover().await.unwrap(), ["nested/a-first.script", "z-last.script"]);
}

#[r#async::test]
async fn excluded_assets_never_bake_nor_serve_what_needs_them() {
	let s = Scripted::with_files(&[
		("parent.script", "dep child.script"),
		("child.script", "payload child"),
		("wip/draft.script", "payload draft"),
	]);
	s.bake("child.script").await.unwrap();

	let s = s.next(|m| m.set_excluded_assets(vec![Glob::new("WIP/*"), Glob::new("child.*")]));

	assert!(s.manager.is_excluded("wip/draft.script") && !s.manager.is_excluded("parent.script"));
	assert!(matches!(s.bake("wip/draft.script").await, Err(LoadMessages::Excluded { asset }) if asset == "wip/draft.script"));
	assert!(matches!(s.bake_if_stale("child.script").await, Err(LoadMessages::Excluded { .. })));
	assert!(matches!(
		s.bake("parent.script").await,
		Err(LoadMessages::FailedToBake { error: LoadErrors::DependencyExcluded, .. })
	));
	assert_eq!(s.total_bakes(), 1);
	for id in ["wip/draft.script", "parent.script"] {
		assert!(!s.stored(id).await, "{id}");
	}
}

#[r#async::test]
async fn assets_lists_each_source_and_stored_resource_once_and_says_whether_it_is_baked() {
	let s = Scripted::with_files(&[
		("baked.script", "marked\nout part"),
		("deleted.script", "marked\nout part"),
		("excluded.script", "marked"),
		("other.script", ""),
		("notes.unknown", ""),
	]);
	let s = s.next(|manager| manager.set_excluded_assets(vec![Glob::new("excluded.*")]));
	let listed = async || {
		let assets = s.manager.assets(&["Marked"]).await.unwrap();
		assets.into_iter().map(|asset| (asset.id, asset.baked)).collect::<Vec<_>>()
	};
	let expect = |assets: &[(&str, bool)]| assets.iter().map(|(id, baked)| (id.to_string(), *baked)).collect::<Vec<_>>();

	// Any script might bake to the class until it bakes.
	assert_eq!(
		listed().await,
		expect(&[("baked.script", false), ("deleted.script", false), ("other.script", false)])
	);

	for id in ["baked.script", "deleted.script", "other.script"] {
		s.bake(id).await.unwrap();
	}
	s.remove("deleted.script");

	// The other script baked to another class, and the deleted one's resources are still stored.
	assert!(s.stored("deleted.script").await);
	assert_eq!(listed().await, expect(&[("baked.script", true), ("baked.script#part", true)]));
}

#[r#async::test]
async fn compound_bead_sources_are_discoverable_and_dispatch_without_claiming_sidecars() {
	let storage = TestStorageBackend::new();
	storage.add_file("studio.environment.bead", b"environment");
	storage.add_file("studio.environment.bead.bead", b"{ invalid: true }");
	storage.add_file("studio.exr.bead", b"{ image: true }");

	let mut manager = AssetManager::new(storage, MemoryStorageBackend::new());
	manager.add_asset_handler(CompoundBeadAssetHandler);

	assert!(manager.supports("studio.environment.bead") && !manager.supports("studio.exr.bead"));
	assert_eq!(manager.discover().await.unwrap(), ["studio.environment.bead"]);
	manager.bake("studio.environment.bead").await.unwrap();
	let data = manager
		.memory_storage()
		.get_resource_data_by_name(ResourceId::new("studio.environment.bead"))
		.unwrap();
	assert_eq!(data.as_ref(), b"environment");
}

#[cfg(debug_assertions)]
#[r#async::test]
async fn every_tracked_root_a_shared_rebake_stores_again_is_published() {
	let s = Scripted::with_files(&[("parent.script", "dep child.script"), ("child.script", "payload child")]);
	let updates = published_updates(&s.manager);
	for id in ["parent.script", "child.script"] {
		let r = s.manager.bake_if_not_exists_serialized(id).await.unwrap();
		s.manager.track_resource(r.id(), r.baked_at());
	}

	s.add("child.script", "payload changed child");
	reload_in_turn(&s.manager, &["parent.script", "child.script"]);

	let published: Vec<_> = updates.try_iter().map(|u| u.id().to_owned()).collect();
	assert_eq!(published, ["parent.script", "child.script"]);
}

#[cfg(debug_assertions)]
#[r#async::test]
async fn unchanged_watcher_events_do_not_publish_resource_updates() {
	let s = Scripted::with_files(&[("stable.script", "payload stable")]);
	let updates = published_updates(&s.manager);
	let r = s.manager.bake_if_not_exists_serialized("stable.script").await.unwrap();
	s.manager.track_resource(r.id(), r.baked_at());

	s.manager.with_workers(async |w| w.reload_changed());
	assert_eq!(updates.try_recv().ok(), None);
}

#[r#async::test]
async fn lazy_baking_reuses_fresh_assets_and_rebakes_changed_sources_and_sidecars() {
	let s = Scripted::with_files(&[("versioned.script", "sidecar\npayload first source")]);
	let stored_hash = async || s.resources().read(ResourceId::new("versioned.script")).await.unwrap().0.hash();

	s.bake_lazy("versioned.script").await.unwrap();
	let first_hash = stored_hash().await;
	s.bake_lazy("versioned.script").await.unwrap();
	assert_eq!(s.total_bakes(), 1);

	s.add("versioned.script", "sidecar\npayload changed source bytes");
	s.bake_lazy("versioned.script").await.unwrap();
	let changed_hash = stored_hash().await;
	assert_ne!(first_hash, changed_hash);
	assert_eq!(s.total_bakes(), 2);

	s.add("versioned.script.bead", r#"{ purpose: "first" }"#);
	s.bake_lazy("versioned.script").await.unwrap();
	s.add("versioned.script.bead", r#"{ purpose: "changed" }"#);
	s.bake_lazy("versioned.script").await.unwrap();
	assert_eq!(stored_hash().await, changed_hash);
	assert_eq!(s.total_bakes(), 4);

	s.remove("versioned.script.bead");
	s.bake_lazy("versioned.script").await.unwrap();
	s.bake_lazy("versioned.script").await.unwrap();
	assert_eq!(s.total_bakes(), 5);

	s.add(".bead", r#"{ purpose: "directory" }"#);
	s.bake_lazy("versioned.script").await.unwrap();
	s.add(".bead", r#"{ purpose: "changed directory" }"#);
	s.bake_lazy("versioned.script").await.unwrap();
	s.bake_lazy("versioned.script").await.unwrap();
	assert_eq!(s.total_bakes(), 7);
}

#[r#async::test]
async fn lazy_baking_tracks_directly_resolved_source_dependencies() {
	let s = Scripted::with_files(&[
		("external.script", "sidecar\nresolve external.bin"),
		("external.bin", "first dependency"),
	]);
	s.bake_lazy("external.script").await.unwrap();
	s.bake_lazy("external.script").await.unwrap();
	assert_eq!(s.total_bakes(), 1);

	s.add("external.bin.bead", "invalid unrequested settings");
	s.bake_lazy("external.script").await.unwrap();
	assert_eq!(s.total_bakes(), 1);

	s.add("external.bin", "changed dependency");
	s.bake_lazy("external.script").await.unwrap();
	assert_eq!(s.total_bakes(), 2);
}

#[r#async::test]
async fn lazy_baking_propagates_transitive_asset_versions_to_parent_resources() {
	let s = Scripted::with_files(&[("parent.script", "dep child.script"), ("child.script", "payload first child")]);
	s.bake_lazy("parent.script").await.unwrap();
	s.bake_lazy("parent.script").await.unwrap();
	assert_eq!(s.total_bakes(), 2);

	s.add("child.script", "payload changed child");
	s.bake_lazy("parent.script").await.unwrap();
	assert_eq!(s.total_bakes(), 4);
}

#[r#async::test]
async fn a_forced_rebuild_rebakes_root_and_dependencies_once_and_skips_unrelated() {
	let first = Scripted::with_files(&[
		("parent.script", "dep child.script"),
		("child.script", "payload child"),
		("unrelated.script", "payload unrelated"),
	]);
	for id in ["parent.script", "unrelated.script"] {
		first.bake_if_stale(id).await.unwrap();
	}

	let forced = first.next(|_| {});
	forced.rebuild("parent.script").await.unwrap();
	forced.rebuild("child.script").await.unwrap();
	forced.bake_if_stale("unrelated.script").await.unwrap();
	assert_eq!((forced.bakes("parent.script"), forced.bakes("child.script"), forced.bakes("unrelated.script")), (1, 1, 0));
}

#[r#async::test]
async fn stale_resource_is_not_reused_after_its_source_is_removed() {
	let s = Scripted::with_files(&[("removed.script", "payload source")]);
	s.bake_lazy("removed.script").await.unwrap();
	s.remove("removed.script");
	assert!(s.bake_lazy("removed.script").await.is_err());
	assert_eq!(s.total_bakes(), 2);
}

#[r#async::test]
async fn stale_sources_names_only_the_changed_and_removed_sources() {
	let s = Scripted::with_files(&[
		("external.script", "resolve external.bin"),
		("external.bin", "payload"),
		("removed.script", "payload source"),
	]);
	for id in ["external.script", "removed.script"] {
		s.bake_lazy(id).await.unwrap();
	}
	let external = s.resources().read_provenance(ResourceId::new("external.script")).unwrap().unwrap();
	let removed = s.resources().read_provenance(ResourceId::new("removed.script")).unwrap().unwrap();

	assert!(stale_sources(&external, s.sources()).await.is_empty());
	s.add("external.bin", "edited payload");
	s.remove("removed.script");
	assert_eq!(stale_sources(&external, s.sources()).await, ["external.bin"]);
	assert_eq!(stale_sources(&removed, s.sources()).await, ["removed.script"]);
}

#[r#async::test]
async fn a_resource_a_running_bake_stored_waits_for_that_bake() {
	let s = Scripted::with_files(&[("container.script", "at - out part\nat - wait 500\nat part fail")]);
	let part = s.manager.with_workers(async |workers| {
		let container = workers.bake_if_stale("container.script");
		let part = async {
			while !s.stored("container.script#part").await {
				compio::time::sleep(Duration::from_millis(5)).await;
			}
			workers.bake_if_stale("container.script#part").await
		};
		let (container, part) = std::future::join!(container, part).await;
		container.unwrap();
		part
	});
	assert!(part.is_ok(), "{part:?}");
	assert_eq!(s.bakes("container.script#part"), 0);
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
	let s = Scripted::with_files(&[("parent.script", "link child.script"), ("child.script", "wait 1500")]);
	let child_stored_immediately = s.manager.with_workers(async |workers| {
		workers.bake_if_stale("parent.script").await.unwrap();
		s.stored("child.script").await
	});
	assert!(!child_stored_immediately);
	assert!(s.stored("child.script").await);
}

#[r#async::test]
async fn a_linked_resource_is_not_an_input_of_the_linker() {
	let s = Scripted::with_files(&[("parent.script", "link child.script"), ("child.script", "payload first")]);
	s.bake_if_stale("parent.script").await.unwrap();
	s.add("child.script", "payload second");
	s.bake_if_stale("parent.script").await.unwrap();
	assert_eq!(s.bakes("parent.script"), 1);
	s.bake_if_stale("child.script").await.unwrap();
	assert_eq!(s.bakes("child.script"), 2);
}

#[r#async::test]
async fn a_linked_resource_that_fails_leaves_the_linker_baked() {
	let s = Scripted::with_files(&[("parent.script", "link child.script"), ("child.script", "fail")]);
	s.bake_if_stale("parent.script").await.unwrap();
	assert!(s.stored("parent.script").await && !s.stored("child.script").await);
}

#[r#async::test]
async fn a_resource_two_bakes_link_bakes_once() {
	let s = Scripted::with_files(&[
		("first.script", "link child.script"),
		("second.script", "link child.script"),
		("child.script", "wait 50"),
	]);
	s.manager.with_workers(async |w| {
		let (a, b) = std::future::join!(w.bake_if_stale("first.script"), w.bake_if_stale("second.script")).await;
		a.unwrap();
		b.unwrap();
	});
	assert_eq!(s.bakes("child.script"), 1);
}

#[r#async::test]
async fn a_forced_rebuild_does_not_force_what_it_links() {
	let first = Scripted::with_files(&[("parent.script", "link child.script"), ("child.script", "payload child")]);
	first.bake_if_stale("parent.script").await.unwrap();

	let forced = first.next(|_| {});
	forced.rebuild("parent.script").await.unwrap();
	assert_eq!((forced.bakes("parent.script"), forced.bakes("child.script")), (1, 0));
}

#[r#async::test]
async fn a_dependency_baked_again_to_the_same_result_leaves_its_parent_current() {
	let s = Scripted::with_files(&[("parent.script", "dep child.script"), ("child.script", "payload same\nfirst")]);
	s.bake_if_stale("parent.script").await.unwrap();

	s.add("child.script", "payload same\nsecond");
	s.bake_if_stale("parent.script").await.unwrap();
	assert_eq!((s.bakes("child.script"), s.bakes("parent.script")), (2, 1));

	s.add("child.script", "payload other");
	s.bake_if_stale("parent.script").await.unwrap();
	assert_eq!(s.bakes("parent.script"), 2);
}

/// A resource names its dependencies by ID, so what a dependency names is not part of what its parent read.
#[r#async::test]
async fn a_change_two_links_away_rebakes_the_dependency_and_leaves_its_parent_current() {
	let s = Scripted::with_files(&[
		("mesh.script", "dep material.script"),
		("material.script", "dep shader.script\npayload same"),
		("shader.script", "payload first"),
	]);
	s.bake_if_stale("mesh.script").await.unwrap();

	s.add("shader.script", "payload second");
	s.bake_if_stale("mesh.script").await.unwrap();
	assert_eq!(
		(s.bakes("shader.script"), s.bakes("material.script"), s.bakes("mesh.script")),
		(2, 2, 1)
	);
}

#[r#async::test]
async fn a_changed_or_removed_setting_rebakes_only_the_resources_that_read_it() {
	let mut scripted = Some(Scripted::with_files(&[
		("reader.script", "setting quality"),
		("other.script", "payload other"),
	]));
	let mut run = async |quality: Option<u64>| {
		let next = scripted.take().unwrap().next(|m| {
			if let Some(value) = quality {
				m.declare_setting("quality", value);
			}
		});
		next.bake_if_stale("reader.script").await.unwrap();
		next.bake_if_stale("other.script").await.unwrap();
		let bakes = (next.bakes("reader.script"), next.bakes("other.script"));
		scripted = Some(next);
		bakes
	};

	assert_eq!(run(Some(1)).await, (1, 1));
	assert_eq!(run(Some(1)).await, (0, 0));
	assert_eq!(run(Some(2)).await, (1, 0));
	assert_eq!(run(None).await, (1, 0));
}

/// Bakes `script` under each configuration of `runs` in turn, and checks whether each run baked it.
async fn assert_rebakes(script: &str, runs: &[(&str, bool)]) {
	let mut scripted = Scripted::with_files(&[("reader.script", script)]);
	for (index, (configuration, rebakes)) in runs.iter().enumerate() {
		let parameters = crate::parameters::parameters_from_json(configuration).unwrap();
		scripted = scripted.next(|m| m.set_parameters(parameters));
		scripted.bake_if_stale("reader.script").await.unwrap();
		assert_eq!(
			scripted.bakes("reader.script"),
			usize::from(*rebakes),
			"script: {script}, run {index}: {configuration}"
		);
	}
}

#[r#async::test]
async fn a_changed_set_or_unset_parameter_rebakes_only_the_resources_that_read_it() {
	assert_rebakes(
		"parameter game.lods.near",
		&[
			(r#"{ "game": { "lods": { "near": 10, "far": 50 } } }"#, true),
			(r#"{ "game": { "lods": { "near": 10, "far": 50 } } }"#, false),
			// Its siblings and the rest of the file don't matter, nor does how the name is nested.
			(
				r#"{ "game": { "lods": { "near": 10, "far": 60 } }, "audio": { "speakers": "mono" } }"#,
				false,
			),
			(r#"{ "game.lods.near": 10 }"#, false),
			(r#"{ "game": { "lods": { "near": 20 } } }"#, true),
			(r#"{}"#, true),
			(r#"{}"#, false),
			// An empty value is a value.
			(r#"{ "game": { "lods": { "near": "" } } }"#, true),
		],
	)
	.await;
}

#[r#async::test]
async fn a_change_anywhere_under_a_read_prefix_rebakes_the_resource() {
	assert_rebakes(
		"under game.lods",
		&[
			(r#"{ "game": { "lods": { "near": 10, "trees": { "far": 50 } } } }"#, true),
			// The order of the keys doesn't matter, nor does a name that only starts with the same text.
			(
				r#"{ "game": { "lods": { "trees": { "far": 50 }, "near": 10 }, "lods-far": 1 } }"#,
				false,
			),
			(r#"{ "game": { "lods": { "near": 10, "trees": { "far": 60 } } } }"#, true),
			(
				r#"{ "game": { "lods": { "near": 10, "trees": { "far": 60, "near": 5 } } } }"#,
				true,
			),
			(r#"{ "game": { "lods": { "near": 10 } } }"#, true),
			(r#"{ "game": {} }"#, true),
			(r#"{}"#, false),
		],
	)
	.await;
}

#[r#async::test]
async fn an_added_changed_or_removed_element_rebakes_the_resources_that_read_the_array() {
	assert_rebakes(
		"elements game.levels",
		&[
			(r#"{ "game": { "levels": ["a"] } }"#, true),
			(r#"{ "game": { "levels": ["a"] } }"#, false),
			(r#"{ "game": { "levels": ["a", "b"] } }"#, true),
			(r#"{ "game": { "levels": ["a", "c"] } }"#, true),
			(r#"{ "game": { "levels": ["a"] } }"#, true),
		],
	)
	.await;
}

#[r#async::test]
async fn a_dependency_that_bakes_the_same_under_a_changed_parameter_leaves_its_parent_current() {
	let first = Scripted::configured(|m| m.set_parameters(vec![Parameter::new("quality", "1")]));
	first.add("mesh.script", "dep material.script");
	first.add("material.script", "parameter quality");
	first.bake_if_stale("mesh.script").await.unwrap();

	let next = first.next(|m| m.set_parameters(vec![Parameter::new("quality", "2")]));
	next.bake_if_stale("mesh.script").await.unwrap();
	assert_eq!((next.bakes("material.script"), next.bakes("mesh.script")), (1, 0));
}

#[cfg(debug_assertions)]
#[r#async::test]
async fn a_root_request_waits_for_a_background_rebake_of_a_dependency_whose_setting_changed() {
	let first = Scripted::configured(|m| m.declare_setting("transform", 1));
	first.add("pipeline.script", "dep shader.script");
	first.add("shader.script", "setting transform\nwait 300");
	first.bake_if_stale("pipeline.script").await.unwrap();

	let next = first.next(|m| m.declare_setting("transform", 2));
	next.manager.with_workers(async |w| {
		w.refresh("shader.script");
		w.bake_if_stale("pipeline.script").await.unwrap();
	});
	assert_eq!((next.bakes("shader.script"), next.bakes("pipeline.script")), (1, 1));
}

#[r#async::test]
async fn a_resource_another_bake_stores_is_made_current_by_that_bake() {
	let s = Scripted::with_files(&[("container.script", "out first")]);
	s.bake_if_stale("container.script").await.unwrap();
	s.bake_if_stale("container.script#first").await.unwrap();
	assert_eq!((s.bakes("container.script"), s.bakes("container.script#first")), (1, 0));

	s.add("container.script", "out first\nedited");
	s.bake_if_stale("container.script#first").await.unwrap();
	assert_eq!((s.bakes("container.script"), s.bakes("container.script#first")), (2, 0));
}

#[r#async::test]
async fn a_resource_its_bake_no_longer_stores_is_removed() {
	let s = Scripted::with_files(&[("container.script", "out first\nout second")]);
	s.bake_if_stale("container.script").await.unwrap();
	assert!(s.stored("container.script#second").await);

	s.add("container.script", "out first");
	s.bake_if_stale("container.script").await.unwrap();
	assert!(s.stored("container.script#first").await && !s.stored("container.script#second").await);
}

#[r#async::test]
async fn a_resource_a_failed_bake_stored_is_removed_once_its_bake_no_longer_stores_it() {
	let s = Scripted::with_files(&[("container.script", "out part\nfail")]);
	assert!(s.bake_if_stale("container.script").await.is_err());
	assert!(s.stored("container.script#part").await);

	s.add("container.script", "");
	s.bake_if_stale("container.script").await.unwrap();
	assert!(!s.stored("container.script#part").await);
}

#[r#async::test]
async fn a_resource_two_bakes_store_stays_until_neither_stores_it() {
	let s = Scripted::with_files(&[("shared.script", "out skeleton")]);
	s.bake_if_stale("shared.script").await.unwrap();
	s.bake_if_stale("shared.script#clip").await.unwrap();

	s.add("shared.script", "edited");
	s.bake_if_stale("shared.script").await.unwrap();
	assert!(s.stored("shared.script#skeleton").await);

	s.bake_if_stale("shared.script#clip").await.unwrap();
	assert!(!s.stored("shared.script#skeleton").await);
}

#[r#async::test]
async fn a_bake_checks_a_dependency_that_reads_what_the_bake_itself_stores() {
	let s = Scripted::with_files(&[("container.script", "at - out shared")]);
	s.bake_if_stale("container.script").await.unwrap();

	s.add("container.script", "at - out shared\nat - dep container.script#part\nat part dep container.script#shared");
	s.bake_if_stale("container.script").await.unwrap();
	assert_eq!((s.bakes("container.script"), s.bakes("container.script#part")), (2, 1));

	s.bake_if_stale("container.script").await.unwrap();
	assert_eq!((s.bakes("container.script"), s.bakes("container.script#shared")), (2, 0));
}

#[r#async::test]
async fn assets_baked_from_each_other_fail_instead_of_waiting_forever() {
	let s = Scripted::with_files(&[("first.script", "dep second.script"), ("second.script", "dep first.script")]);
	assert_eq!(
		s.bake_if_stale("first.script").await,
		Err(LoadMessages::FailedToBake {
			asset: "first.script".to_string(),
			error: LoadErrors::DependencyCycle,
		})
	);
}

#[r#async::test]
async fn a_resource_read_through_the_bakes_resource_manager_is_an_input() {
	let s = Scripted::with_files(&[("reader.script", "load read.script"), ("read.script", "payload first")]);
	s.bake_if_stale("read.script").await.unwrap();
	s.bake_if_stale("reader.script").await.unwrap();
	s.bake_if_stale("reader.script").await.unwrap();
	assert_eq!(s.bakes("reader.script"), 1);

	s.add("read.script", "payload second");
	s.bake_if_stale("reader.script").await.unwrap();
	assert_eq!((s.bakes("read.script"), s.bakes("reader.script")), (2, 2));
}

#[r#async::test]
async fn a_failed_bake_leaves_the_asset_stale_even_once_its_sources_are_restored() {
	let s = Scripted::with_files(&[("asset.script", "out first")]);
	s.bake_if_stale("asset.script").await.unwrap();

	s.add("asset.script", "out other\nfail");
	assert!(s.bake_if_stale("asset.script").await.is_err());

	s.add("asset.script", "out first");
	s.bake_if_stale("asset.script").await.unwrap();
	assert_eq!(s.bakes("asset.script"), 3);
}

#[r#async::test]
async fn a_dependency_that_failed_rebakes_its_parent_once_it_works() {
	let s = Scripted::with_files(&[("parent.script", "try child.script"), ("child.script", "fail")]);
	s.bake_if_stale("parent.script").await.unwrap();
	s.bake_if_stale("parent.script").await.unwrap();
	assert_eq!(s.bakes("parent.script"), 1);

	s.add("child.script", "payload fixed");
	s.bake_if_stale("parent.script").await.unwrap();
	assert_eq!(s.bakes("parent.script"), 2);
}

#[r#async::test]
async fn a_query_bake_goes_stale_when_a_match_appears_changes_or_disappears() {
	let s = Scripted::with_files(&[("gather.script", "query"), ("a.script", "variant\npayload a")]);
	s.bake_if_stale("a.script").await.unwrap();
	s.bake_if_stale("gather.script").await.unwrap();
	s.bake_if_stale("gather.script").await.unwrap();
	assert_eq!(s.bakes("gather.script"), 1);

	s.add("b.script", "variant\npayload b");
	s.bake_if_stale("b.script").await.unwrap();
	s.bake_if_stale("gather.script").await.unwrap();
	assert_eq!(s.bakes("gather.script"), 2);

	s.add("a.script", "variant\npayload edited");
	s.bake_if_stale("gather.script").await.unwrap();
	assert_eq!((s.bakes("a.script"), s.bakes("gather.script")), (2, 3));

	WriteStorageBackend::delete(s.resources(), ResourceId::new("b.script"), &mut |_| true).await.unwrap();
	s.bake_if_stale("gather.script").await.unwrap();
	assert_eq!(s.bakes("gather.script"), 4);
}

#[r#async::test]
async fn a_query_leaves_out_a_resource_whose_source_was_deleted() {
	let s = Scripted::with_files(&[
		("gather.script", "query"),
		("a.script", "variant\npayload a"),
		("b.script", "variant\npayload b"),
	]);
	s.bake_if_stale("a.script").await.unwrap();
	s.bake_if_stale("b.script").await.unwrap();
	s.bake_if_stale("gather.script").await.unwrap();

	s.remove("b.script");
	s.bake_if_stale("gather.script").await.unwrap();
	assert_eq!(s.bakes("gather.script"), 2);
}

#[r#async::test]
async fn a_query_bake_goes_stale_when_a_match_appears_while_it_runs() {
	let s = Scripted::configured(AssetManager::verify_once);
	s.add("gather.script", "query\ntry late.script");
	s.add("late.script", "variant\npayload late");

	s.bake_if_stale("gather.script").await.unwrap();
	s.bake_if_stale("gather.script").await.unwrap();
	assert_eq!(s.bakes("gather.script"), 2);
}

#[r#async::test]
async fn a_listing_bake_goes_stale_when_a_matching_source_appears() {
	let s = Scripted::with_files(&[("database.script", "list clips/*"), ("clips/walk.script", "")]);
	s.bake_if_stale("database.script").await.unwrap();

	s.add("other/run.script", "");
	s.bake_if_stale("database.script").await.unwrap();
	assert_eq!(s.bakes("database.script"), 1);

	s.add("clips/run.script", "");
	s.bake_if_stale("database.script").await.unwrap();
	assert_eq!(s.bakes("database.script"), 2);
}

#[r#async::test]
async fn a_file_whose_modification_time_changed_but_not_its_content_stays_current() {
	let dir = std::env::temp_dir().join(format!("byte-engine-freshness-{}", std::process::id()));
	let _ = std::fs::remove_dir_all(&dir);
	std::fs::create_dir_all(&dir).unwrap();
	let source = dir.join("asset.script");
	std::fs::write(&source, b"payload first").unwrap();

	let s = Scripted::over(
		(
			Box::new(crate::asset::FileStorageBackend::new(dir.clone())),
			Box::new(MemoryStorageBackend::new()),
		),
		|_| {},
	);
	let touch = |secs: u64| {
		std::fs::File::options()
			.write(true)
			.open(&source)
			.unwrap()
			.set_modified(std::time::UNIX_EPOCH + Duration::from_secs(secs))
			.unwrap();
	};

	touch(1_000_000);
	s.bake_if_stale("asset.script").await.unwrap();
	touch(2_000_000);
	s.bake_if_stale("asset.script").await.unwrap();
	assert_eq!(s.bakes("asset.script"), 1);

	std::fs::write(&source, b"payload other").unwrap();
	touch(3_000_000);
	s.bake_if_stale("asset.script").await.unwrap();
	assert_eq!(s.bakes("asset.script"), 2);
	let _ = std::fs::remove_dir_all(&dir);
}

#[r#async::test]
async fn concurrent_bakes_for_one_asset_and_store_share_one_invocation() {
	let (manager, started, release) = coordinating_asset_manager(false, false);
	let (_, a, b, c) = manager.with_workers(async |w| {
		std::future::join!(
			release_once_started(&started[0], release),
			w.bake("coalesced.test"),
			w.bake("coalesced.test"),
			w.bake("coalesced.test"),
		)
		.await
	});
	assert_eq!((a, b, c), (Ok(()), Ok(()), Ok(())));
	assert_eq!(coordinated_bakes(&manager), 1);
}

#[r#async::test]
async fn concurrent_failures_are_shared_but_later_bakes_retry() {
	let (manager, started, release) = coordinating_asset_manager(true, false);
	let (_, first, follower) = manager.with_workers(async |w| {
		std::future::join!(
			release_once_started(&started[0], release),
			w.bake("failed.test"),
			w.bake("failed.test"),
		)
		.await
	});
	assert_eq!(first, follower);
	assert_eq!(coordinated_bakes(&manager), 1);
	assert_eq!(manager.bake("failed.test").await, first);
	assert_eq!(coordinated_bakes(&manager), 2);
}

#[r#async::test]
async fn completed_explicit_bake_is_not_memoized() {
	let (manager, started, release) = coordinating_asset_manager(false, true);
	let (_, first) = manager.with_workers(async |w| {
		std::future::join!(release_once_started(&started[0], release), w.bake("repeat.test")).await
	});
	assert_eq!((first, manager.bake("repeat.test").await), (Ok(()), Ok(())));
	assert_eq!(coordinated_bakes(&manager), 2);
}

#[r#async::test]
async fn different_assets_run_independently() {
	let (manager, started, release) = coordinating_asset_manager(false, false);
	let (_, a, b) = manager.with_workers(async |w| {
		std::future::join!(
			release_once_started(&started[1], release),
			w.bake("first.test"),
			w.bake("second.test"),
		)
		.await
	});
	assert_eq!((a, b), (Ok(()), Ok(())));
	assert_eq!(coordinated_bakes(&manager), 2);
}

#[r#async::test]
async fn admitted_parent_can_claim_a_dependency_before_a_memory_waiting_root() {
	let (started, started_ann) = announcement::Announcement::new();
	let (release, release_ann) = announcement::Announcement::new();
	let (for_root, for_release) = (started_ann.listener(), started_ann.listener());

	let mut manager = AssetManager::new(TestStorageBackend::new(), MemoryStorageBackend::new());
	manager.set_bake_memory_budget(NonZeroUsize::MIN);
	manager.add_asset_handler(DelayedDependencyAssetHandler {
		started: Mutex::new(Some(started)),
		release: release_ann.listener(),
	});

	let (parent, competing_root, ()) = manager.with_workers(async |w| {
		let parent = w.bake("root.parent");
		let competing = async {
			for_root.listen().await.unwrap();
			w.bake("child.test").await
		};
		let releaser = async {
			for_release.listen().await.unwrap();
			compio::time::sleep(Duration::from_millis(10)).await;
			release.announce(()).unwrap();
		};
		compio::time::timeout(Duration::from_secs(1), async {
			std::future::join!(parent, competing, releaser).await
		})
		.await
		.expect("admitted parent and competing root should not deadlock")
	});
	assert_eq!((parent, competing_root), (Ok(()), Ok(())));
}

#[r#async::test]
async fn batched_dependencies_start_before_parent_continues() {
	let (mut manager, started, release) = coordinating_asset_manager(false, false);
	manager.set_bake_memory_budget(NonZeroUsize::MIN);
	manager.add_asset_handler(BatchedDependencyAssetHandler);

	let (_, result) = manager.with_workers(async |w| {
		std::future::join!(release_once_started(&started[1], release), w.bake("parent.batch")).await
	});
	assert_eq!(result, Ok(()));
	assert_eq!(coordinated_bakes(&manager), 2);
}

#[cfg(debug_assertions)]
#[r#async::test]
async fn handler_trace_keeps_ordered_info_and_warning_items_for_a_baked_resource() {
	let s = Scripted::with_files(&[(
		"messages.script",
		"info Imported test metadata.\nwarn Discarded 1 optional test value.",
	)]);
	s.bake("messages.script").await.unwrap();
	s.bake("messages.script").await.unwrap();

	let items = s.manager.resource_trace().items("messages.script");
	assert_eq!(items.len(), 2);
	assert_eq!((items[0].level(), items[0].message()), (ResourceTraceLevel::Info, "Imported test metadata."));
	assert_eq!(
		(items[1].level(), items[1].message()),
		(ResourceTraceLevel::Warn, "Discarded 1 optional test value.")
	);
	assert_eq!(s.resources().read_trace(ResourceId::new("messages.script")).await.unwrap(), items);
}

#[cfg(debug_assertions)]
#[r#async::test]
async fn handler_error_trace_survives_when_the_resource_bake_fails() {
	let msg = "Test resource is malformed. The most likely cause is the intentionally invalid fixture data.";
	let s = Scripted::with_files(&[("failed.script", &format!("error {msg}\nfail"))]);

	assert_eq!(
		s.bake("failed.script").await,
		Err(LoadMessages::FailedToBake {
			asset: "failed.script".to_string(),
			error: LoadErrors::FailedToProcess,
		})
	);
	assert!(s.resources().get_resource(ResourceId::new("failed.script")).is_none());

	let items = s.manager.resource_trace().items("failed.script");
	assert_eq!(items.len(), 1);
	assert_eq!((items[0].level(), items[0].message()), (ResourceTraceLevel::Error, msg));
	assert_eq!(s.resources().read_trace(ResourceId::new("failed.script")).await.unwrap(), items);
	assert_eq!(s.manager.resource_trace().resource_ids(), vec!["failed.script"]);
}

#[r#async::test]
async fn bakes_that_store_or_fail_reach_the_bake_reporter() {
	let mut stores = Scripted::with_files(&[("kept.script", "payload kept")]);
	let (reporter, mut reports) = crate::asset::bake_state::Reports::capture();
	stores.manager.set_bake_reporter(reporter);
	stores.bake("kept.script").await.unwrap();
	{
		let states = reports.all();
		assert_eq!(states.first().map(|st| st.baking[0].id.as_str()), Some("kept.script"));
		let last = states.last().unwrap();
		assert!(last.baking.is_empty() && (last.baked, last.failed) == (1, 0));
		assert_eq!((last.finished[0].id.as_str(), last.finished[0].ok), ("kept.script", true));
	}

	let mut fails = Scripted::with_files(&[("failed.script", "fail")]);
	let (reporter, mut reports) = crate::asset::bake_state::Reports::capture();
	fails.manager.set_bake_reporter(reporter);
	assert!(fails.bake("failed.script").await.is_err());
	let last = reports.all().last().cloned().unwrap();
	assert_eq!((last.baked, last.failed), (0, 1));
	assert_eq!((last.finished[0].id.as_str(), last.finished[0].ok), ("failed.script", false));
}

#[r#async::test]
async fn a_bake_that_stores_no_resource_under_the_requested_id_fails() {
	let s = Scripted::with_files(&[("mismatched.script", "store_only other.script")]);
	assert_eq!(
		s.bake("mismatched.script").await,
		Err(LoadMessages::FailedToBake {
			asset: "mismatched.script".to_string(),
			error: LoadErrors::RequestedNotStored,
		})
	);
	#[cfg(debug_assertions)]
	assert!(s.manager.resource_trace().has_error(ResourceId::new("mismatched.script")));
}

struct Products(flume::Sender<String>);
impl BakeInterceptor for Products {
	fn wants(&self, _: &str) -> bool {
		true
	}
	fn receive(&self, name: String, _: Vec<u8>) {
		let _ = self.0.send(name);
	}
}

async fn orphan_a_dependency_rebake(s: &Scripted) {
	s.add("root.script", "dep slow.script");
	s.add("slow.script", "payload first");
	s.bake_if_stale("root.script").await.unwrap();
	s.add("root.script", "payload alone");
	s.add("slow.script", "wait 300\npayload second");
}

#[r#async::test]
async fn dropping_the_manager_after_its_bakes_closes_the_resource_store() {
	let dir = std::env::temp_dir().join(format!("byte-engine-store-release-{}", std::process::id()));
	let _ = std::fs::remove_dir_all(&dir);
	let open = || Box::new(crate::resource::ReDBStorageBackend::new_writable(dir.clone(), None, None).unwrap());

	let first = Scripted::over((Box::new(TestStorageBackend::new()), open()), |_| {});
	orphan_a_dependency_rebake(&first).await;
	let (sources, store) = first.manager.into_storage();
	drop(store);

	let second = Scripted::over((sources, open()), |_| {});
	second.bake_if_stale("root.script").await.unwrap();
	drop(second);

	assert!(crate::resource::ReDBStorageBackend::new_writable(dir.clone(), None, None).is_ok());
	let _ = std::fs::remove_dir_all(&dir);
}

#[r#async::test]
async fn dropping_the_manager_after_its_bakes_releases_the_interceptor() {
	let first = Scripted::new();
	orphan_a_dependency_rebake(&first).await;

	let (products, received) = flume::unbounded();
	let second = first.next(|m| m.set_interceptor(Box::new(Products(products))));
	second.bake_if_stale("root.script").await.unwrap();
	drop(second);

	assert!(received.is_disconnected());
}

struct Mark {
	mark: &'static str,
	identity: u64,
}
impl PostProcess for Mark {
	type Model = Marked;
	fn identity(&self) -> u64 {
		self.identity
	}
	fn process<'a, 'c: 'a>(
		&'a self,
		_: &'a BakeContext<'c>,
		_: ResourceId<'a>,
		model: &'a mut Marked,
	) -> crate::r#async::BoxedFuture<'a, Result<(), LoadErrors>> {
		Box::pin(async move {
			if self.mark == "fail" {
				return Err(LoadErrors::FailedToProcess);
			}
			model.marks.push(self.mark.to_string());
			Ok(())
		})
	}
}

#[r#async::test]
async fn a_post_process_changes_every_resource_of_its_class_whichever_way_it_is_stored() {
	let s = Scripted::configured(|m| {
		m.add_post_process(Mark { mark: "first", identity: 1 });
		m.add_post_process(Mark { mark: "second", identity: 2 });
	});
	s.add("borrowed.script", "marked\nout part");
	s.add("owned.script", "marked\nowned\npayload payload");
	s.bake("borrowed.script").await.unwrap();
	s.bake("owned.script").await.unwrap();

	let expected = ["baked", "first", "second"];
	for id in ["borrowed.script", "borrowed.script#part", "owned.script"] {
		assert_eq!(s.marks(id).await, expected, "{id}");
	}
}

#[r#async::test]
async fn a_post_process_skips_resources_of_other_classes() {
	let s = Scripted::configured(|m| m.add_post_process(Mark { mark: "fail", identity: 1 }));
	s.add("plain.script", "");
	s.bake("plain.script").await.unwrap();
}

#[r#async::test]
async fn a_post_process_that_fails_fails_the_bake_and_stores_nothing() {
	let s = Scripted::configured(|m| m.add_post_process(Mark { mark: "fail", identity: 1 }));
	s.add("source.script", "marked");
	assert_eq!(
		s.bake("source.script").await,
		Err(LoadMessages::FailedToBake {
			asset: "source.script".to_string(),
			error: LoadErrors::FailedToProcess,
		})
	);
	assert!(s.resources().get_resources().is_empty());
}

#[r#async::test]
async fn a_post_process_installed_or_reconfigured_makes_its_class_stale() {
	let mut scripted = Some(Scripted::with_files(&[("source.script", "marked"), ("plain.script", "")]));
	let mut run = async |identities: &[u64]| {
		let next = scripted.take().unwrap().next(|m| {
			for &identity in identities {
				m.add_post_process(Mark { mark: "mark", identity });
			}
		});
		next.bake_if_stale("source.script").await.unwrap();
		next.bake_if_stale("plain.script").await.unwrap();
		let bakes = (next.bakes("source.script"), next.bakes("plain.script"));
		scripted = Some(next);
		bakes
	};

	for (ids, expected) in [
		(&[][..], (1, 1)),
		(&[], (0, 0)),
		(&[1], (1, 0)),
		(&[1], (0, 0)),
		(&[2], (1, 0)),
		(&[2, 1], (1, 0)),
		(&[1, 2], (1, 0)),
		(&[], (1, 0)),
	] {
		assert_eq!(run(ids).await, expected, "{ids:?}");
	}
}

struct MaxPayloadSize(usize);
impl ResourceValidator for MaxPayloadSize {
	fn validate(&self, _: &ProcessedAsset, payload_size: usize) -> Result<(), String> {
		if payload_size <= self.0 {
			return Ok(());
		}
		Err(format!("The payload is {payload_size} bytes, over the {}-byte limit.", self.0))
	}
}

#[r#async::test]
async fn validators_reject_oversized_resources_on_every_store_path_without_storing_them() {
	let s = Scripted::configured(|m| m.add_resource_validator(MaxPayloadSize(1024)));
	for (accepted, rejected, prefix) in [
		("1024.slice.script", "2048.slice.script", ""),
		("1024.owned.script", "2048.owned.script", "owned\n"),
		("1024.stream.script", "2048.stream.script", "stream\n"),
		("1024.group.script", "2048.group.script", "group\n"),
	] {
		s.add(accepted, &format!("{prefix}zeros 1024"));
		s.bake(accepted).await.unwrap();
		assert!(s.stored(accepted).await);

		s.add(rejected, &format!("{prefix}zeros 2048"));
		assert_eq!(
			s.bake(rejected).await,
			Err(LoadMessages::FailedToBake {
				asset: rejected.into(),
				error: LoadErrors::ValidationFailed,
			})
		);
		assert!(!s.stored(rejected).await);
	}

	// A group is stored whole or not at all, and its bake is the producer of what it stores besides the requested ID.
	assert!(s.stored("1024.group.script#part").await);
	assert!(!s.stored("2048.group.script#part").await, "a part beside a rejected resource");
	assert_eq!(
		s.resources()
			.read_provenance(ResourceId::new("1024.group.script"))
			.unwrap()
			.unwrap()
			.outputs(),
		["1024.group.script#part"]
	);

	s.add("parent.script", "dep 2048.slice.script");
	assert!(matches!(
		s.bake("parent.script").await,
		Err(LoadMessages::FailedToBake { error: LoadErrors::FailedToProcess, .. })
	));

	#[cfg(debug_assertions)]
	assert_eq!(
		s.manager.resource_trace().items("2048.slice.script")[0].message(),
		"Rejected resource '2048.slice.script'. The payload is 2048 bytes, over the 1024-byte limit."
	);
}

#[r#async::test]
async fn concurrent_roots_share_epoch_while_sequential_roots_catch_edits() {
	let s = Scripted::with_files(&[
		("shared.script", "payload v1"),
		("a.script", "dep shared.script"),
		("b.script", "dep shared.script"),
	]);
	s.bake_if_stale("a.script").await.unwrap();
	s.bake_if_stale("b.script").await.unwrap();

	let epoch_before = s.manager.epoch.load(Ordering::Acquire);
	s.manager.with_workers(async |workers| {
		utils::r#async::try_join_all([workers.bake_if_stale("a.script"), workers.bake_if_stale("b.script")])
			.await
			.unwrap();
	});
	// Both concurrent roots ran in one burst, so epoch advanced once rather than once per root.
	assert_eq!(s.manager.epoch.load(Ordering::Acquire), epoch_before + 1);
	assert_eq!(s.bakes("shared.script"), 1);

	// A source edit between bursts is still caught by the next sequential root.
	s.add("shared.script", "payload v2");
	s.bake_if_stale("a.script").await.unwrap();
	assert_eq!(s.manager.epoch.load(Ordering::Acquire), epoch_before + 2);
	assert_eq!(s.bakes("shared.script"), 2);
}
