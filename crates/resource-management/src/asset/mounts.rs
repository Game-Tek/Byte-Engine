//! Source stores that let asset IDs name files outside the asset directory, such as the project's `config.json`.

use std::{
	alloc::Allocator,
	path::{Path, PathBuf},
};

#[cfg(debug_assertions)]
use super::storage_backend::WatchPath;
use super::{AssetSource, AssetStorageBytes, AssetVersion, FileStorageBackend, SourceError, StorageBackend};
use crate::{
	ResourceId,
	r#async::BoxedFuture,
	parameters::{Parameter, Parameters as _},
	resource_id::is_mount_name,
};

/// The mount every application defines, which reads from the application directory.
pub const APPLICATION_MOUNT: &str = "app";

/// The `Mounts` struct lets one asset manager bake from several directories, so a resource can be baked from, and go
/// stale with, a file that doesn't belong in the asset directory, such as `app:config.json`.
///
/// Build one with [`Self::from_parameters`] for an application's standard mounts, or with [`Self::new`] and
/// [`Self::add`], then hand it to [`AssetManager::new`](crate::asset::manager::AssetManager::new) or
/// [`ResourceManager::install_assets`](crate::ResourceManager::install_assets) like any other source store. An ID
/// without a mount name reads from the default store. See the [mounts reference](/docs/reference/assets#mounts).
pub struct Mounts {
	default: Box<dyn StorageBackend>,
	/// Few enough that a linear scan finds a mount faster than a map would.
	mounts: Vec<Mount>,
}

/// The `Mount` struct pairs a mount's name with the store its IDs read from.
struct Mount {
	name: String,
	/// Whether a full bake and source listings include the mount's files.
	discover: bool,
	backend: Box<dyn StorageBackend>,
}

impl Mounts {
	/// Creates mounts whose IDs without a mount name read from `default`, usually the asset directory.
	///
	/// Next, add other mounts with [`Self::add`].
	pub fn new(default: impl StorageBackend + 'static) -> Self {
		Self {
			default: Box::new(default),
			mounts: Vec::new(),
		}
	}

	/// Makes IDs that start with `name:` read from `backend`, and lists its sources in discovery when `discover` is
	/// set.
	///
	/// Fails when `name` isn't a valid mount name or is already taken.
	pub fn add(&mut self, name: &str, backend: impl StorageBackend + 'static, discover: bool) -> Result<(), String> {
		if !is_mount_name(name) {
			return Err(format!(
				"Asset mount '{name}' is invalid. The most likely cause is a name with characters other than ASCII letters, digits, `-`, and `_`. Rename the mount, such as to `levels`."
			));
		}
		if self.mounts.iter().any(|mount| mount.name == name) {
			return Err(format!(
				"Asset mount '{name}' is defined twice. The most likely cause is an `assets.mounts` entry that reuses a name the application already mounts, such as `{APPLICATION_MOUNT}`. Rename one of them."
			));
		}
		self.mounts.push(Mount {
			name: name.to_owned(),
			discover,
			backend: Box::new(backend),
		});
		Ok(())
	}

	/// Creates an application's standard mounts: `default` for IDs without a mount name, the `app` mount over
	/// `application`, and each mount the `assets.mounts.<name>.path` and `assets.mounts.<name>.discover` parameters
	/// define.
	///
	/// The engine's debug runtime and BELD both build their sources with it, so a debug run and a bake read the same
	/// files under the same IDs. A relative mount path is relative to the working directory, and a missing directory
	/// reads as missing files.
	pub fn from_parameters(
		default: impl StorageBackend + 'static,
		application: &Path,
		parameters: &[Parameter],
	) -> Result<Self, String> {
		let mut mounts = Self::new(default);
		mounts.add(
			APPLICATION_MOUNT,
			FileStorageBackend::existing(application.to_path_buf()),
			false,
		)?;

		// A mount is defined by its `path`; its `discover` is read beside it.
		let entries = parameters.scope("assets.mounts");
		for parameter in parameters {
			let Some(name) = parameter
				.name()
				.strip_prefix("assets.mounts.")
				.and_then(|rest| rest.strip_suffix(".path"))
			else {
				continue;
			};
			let discover = entries
				.scope(name)
				.get_parameter("discover")
				.is_some_and(Parameter::as_bool_simple);
			mounts.add(name, FileStorageBackend::existing(PathBuf::from(parameter.value())), discover)?;
		}

		Ok(mounts)
	}

	/// Returns the store `id` reads from and the ID within that store, or [`SourceError::Missing`] for a mount no one
	/// defined.
	fn route<'a>(&'a self, id: ResourceId<'a>) -> Result<(&'a dyn StorageBackend, ResourceId<'a>), SourceError> {
		let Some(name) = id.mount() else {
			return Ok((self.default.as_ref(), id));
		};
		self.mounts
			.iter()
			.find(|mount| mount.name == name)
			.map(|mount| (mount.backend.as_ref(), id.without_mount()))
			.ok_or(SourceError::Missing)
	}
}

impl StorageBackend for Mounts {
	fn discover(&self) -> BoxedFuture<'_, Result<Vec<AssetSource>, String>> {
		Box::pin(async {
			let mut sources = self.default.discover().await?;
			for mount in self.mounts.iter().filter(|mount| mount.discover) {
				// A discovered mount's files keep their mount name, so each ID still names one file.
				sources.extend(mount.backend.discover().await?.into_iter().map(|source| {
					let has_sidecar = source.has_sidecar();
					AssetSource::new(format!("{}:{}", mount.name, source.id()), has_sidecar)
				}));
			}
			Ok(sources)
		})
	}

	#[cfg(debug_assertions)]
	fn watch_paths(&self, recursive: bool) -> Vec<WatchPath> {
		let mut paths = self.default.watch_paths(recursive);
		for mount in &self.mounts {
			// A mount that isn't discovered, such as the application directory, holds unrelated files below it, such as
			// build output, so only its own files are watched.
			paths.extend(mount.backend.watch_paths(recursive && mount.discover));
		}
		paths
	}

	fn directory_accessible(&self, path: &Path) -> Option<bool> {
		self.default.directory_accessible(path)
	}

	fn resolve<'a>(
		&'a self,
		url: ResourceId<'a>,
		allocator: &'a dyn Allocator,
	) -> BoxedFuture<'a, Result<AssetStorageBytes<'a>, SourceError>> {
		Box::pin(async move {
			let (backend, id) = self.route(url)?;
			backend.resolve(id, allocator).await
		})
	}

	fn version<'a>(&'a self, url: ResourceId<'a>) -> BoxedFuture<'a, Result<AssetVersion, SourceError>> {
		Box::pin(async move {
			match self.route(url) {
				Ok((backend, id)) => backend.version(id).await,
				// A file in a mount no one defined is absent, so defining the mount later makes its readers stale.
				Err(SourceError::Missing) => Ok(AssetVersion::missing()),
				Err(error) => Err(error),
			}
		})
	}

	fn version_in_epoch<'a>(&'a self, url: ResourceId<'a>, epoch: u64) -> BoxedFuture<'a, Result<AssetVersion, SourceError>> {
		Box::pin(async move {
			match self.route(url) {
				Ok((backend, id)) => backend.version_in_epoch(id, epoch).await,
				Err(SourceError::Missing) => Ok(AssetVersion::missing()),
				Err(error) => Err(error),
			}
		})
	}

	fn content_hash<'a>(&'a self, url: ResourceId<'a>) -> BoxedFuture<'a, Result<u64, SourceError>> {
		Box::pin(async move {
			let (backend, id) = self.route(url)?;
			backend.content_hash(id).await
		})
	}

	fn write<'a>(&'a self, id: &'a str, contents: &'a [u8]) -> BoxedFuture<'a, Result<(), String>> {
		Box::pin(async move {
			let (backend, routed) = self.route(ResourceId::new(id)).map_err(|_| {
				format!(
					"Source asset '{id}' could not be written. The most likely cause is that its mount isn't defined. Define it under `assets.mounts`, or write the asset under the asset directory."
				)
			})?;
			backend.write(routed.as_str(), contents).await
		})
	}

	fn remove<'a>(&'a self, id: &'a str) -> BoxedFuture<'a, Result<(), String>> {
		Box::pin(async move {
			let (backend, routed) = self.route(ResourceId::new(id)).map_err(|_| {
				format!(
					"Source asset '{id}' could not be deleted. The most likely cause is that its mount isn't defined. Define it under `assets.mounts`."
				)
			})?;
			backend.remove(routed.as_str()).await
		})
	}

	fn rename<'a>(&'a self, from: &'a str, to: &'a str) -> BoxedFuture<'a, Result<(), String>> {
		Box::pin(async move {
			let unmounted = |_| {
				format!(
					"Source asset '{from}' could not be renamed. The most likely cause is that its mount isn't defined. Define it under `assets.mounts`."
				)
			};
			let (backend, source) = self.route(ResourceId::new(from)).map_err(unmounted)?;
			// A rename stays in its folder, so both lie in one mount.
			let (_, target) = self.route(ResourceId::new(to)).map_err(unmounted)?;
			backend.rename(source.as_str(), target.as_str()).await
		})
	}
}

#[cfg(test)]
mod tests {
	use std::path::Path;

	use super::{APPLICATION_MOUNT, Mounts};
	use crate::asset::storage_backend::tests::TestStorageBackend;
	use crate::{
		ResourceId,
		asset::{AssetSource, AssetVersion, SourceError, StorageBackend as _},
		parameters::Parameter,
	};

	/// Returns mounts whose asset directory holds `texture.png` and whose `app` mount holds `config.json`.
	fn mounts() -> Mounts {
		let assets = TestStorageBackend::new();
		assets.add_file("texture.png", b"pixels");
		let application = TestStorageBackend::new();
		application.add_file("config.json", b"{}");
		application.add_file(".bead", b"{ quality: 2 }");
		let mut mounts = Mounts::new(assets);
		mounts.add(APPLICATION_MOUNT, application, false).unwrap();
		mounts
	}

	#[crate::r#async::test]
	async fn ids_read_from_the_mount_they_name() {
		let mounts = mounts();
		{
			let config = mounts.resolve(ResourceId::new("app:config.json"), &std::alloc::Global).await;
			assert_eq!(config.unwrap().as_slice(), b"{}");
			let texture = mounts.resolve(ResourceId::new("texture.png"), &std::alloc::Global).await;
			assert_eq!(texture.unwrap().as_slice(), b"pixels");

			// Each ID reads from one store only.
			assert_eq!(
				mounts
					.resolve(ResourceId::new("config.json"), &std::alloc::Global)
					.await
					.err(),
				Some(SourceError::Missing)
			);
			assert_eq!(
				mounts
					.resolve(ResourceId::new("assets:texture.png"), &std::alloc::Global)
					.await
					.err(),
				Some(SourceError::Missing)
			);
			assert_eq!(
				mounts.version(ResourceId::new("levels:arena.gltf")).await,
				Ok(AssetVersion::missing())
			);
		}
	}

	#[crate::r#async::test]
	async fn sidecars_come_from_the_source_mount() {
		let mounts = mounts();
		assert!(
			mounts
				.load_sidecar(ResourceId::new("app:config.json"))
				.await
				.unwrap()
				.is_some()
		);
		assert!(mounts.load_sidecar(ResourceId::new("texture.png")).await.unwrap().is_none());
	}

	#[crate::r#async::test]
	async fn only_discovered_mounts_list_their_sources_with_their_mount_name() {
		let mut mounts = mounts();
		let levels = TestStorageBackend::new();
		levels.add_file("arena.gltf", b"{}");
		mounts.add("levels", levels, true).unwrap();

		let mut ids = mounts
			.discover()
			.await
			.unwrap()
			.into_iter()
			.map(AssetSource::into_id)
			.collect::<Vec<_>>();
		ids.sort_unstable();

		assert_eq!(ids, ["levels:arena.gltf", "texture.png"]);
	}

	#[test]
	fn mount_names_follow_the_id_rules_and_are_unique() {
		let mut mounts = mounts();
		assert!(mounts.add("app", TestStorageBackend::new(), false).is_err());
		assert!(mounts.add("a.b", TestStorageBackend::new(), false).is_err());
		assert!(mounts.add("", TestStorageBackend::new(), false).is_err());
		assert!(mounts.add("shared_levels-2", TestStorageBackend::new(), false).is_ok());
	}

	#[test]
	fn parameters_define_mounts_beside_the_application_mount() {
		let parameters = [
			Parameter::new("assets.mounts.levels.path", "levels"),
			Parameter::new("assets.mounts.levels.discover", "true"),
			Parameter::new("assets.mounts.shared.path", "shared"),
		];
		let mounts = Mounts::from_parameters(TestStorageBackend::new(), Path::new("application"), &parameters).unwrap();

		let names = mounts
			.mounts
			.iter()
			.map(|mount| (mount.name.as_str(), mount.discover))
			.collect::<Vec<_>>();
		assert_eq!(names, [("app", false), ("levels", true), ("shared", false)]);

		let taken = [Parameter::new("assets.mounts.app.path", "elsewhere")];
		assert!(Mounts::from_parameters(TestStorageBackend::new(), Path::new("application"), &taken).is_err());
	}
}
