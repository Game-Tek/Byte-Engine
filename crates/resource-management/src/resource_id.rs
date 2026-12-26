//! Parse resource IDs into a base path, physical extension, logical asset type, and optional fragment.
//!
//! A fragment identifies a subresource in a container asset. For example,
//! `meshes/Box.gltf#texture` has the base `meshes/Box.gltf`, the extension
//! `gltf`, and the fragment `texture`.
//!
//! An ID can start with a mount name and a colon, such as `app:config.json`, which names a file below that mount's
//! directory instead of the asset directory. See [`crate::asset::Mounts`].
use std::fmt::Debug;

/// Splits `id` into its mount name and the rest, or returns no mount when `id` doesn't start with one.
///
/// A mount name is one or more ASCII letters, digits, `-`, or `_` before the first `:`, and the `:` isn't the start of
/// `://`, so URLs such as `https://example.com/a.png` and paths with a `:` after a `/` name no mount.
pub(crate) fn split_mount(id: &str) -> (Option<&str>, &str) {
	match id.split_once(':') {
		Some((name, rest)) if is_mount_name(name) && !rest.starts_with("//") => (Some(name), rest),
		_ => (None, id),
	}
}

/// Returns whether `name` is a mount name: one or more ASCII letters, digits, `-`, or `_`.
pub(crate) fn is_mount_name(name: &str) -> bool {
	!name.is_empty()
		&& name
			.bytes()
			.all(|byte| byte.is_ascii_alphanumeric() || byte == b'-' || byte == b'_')
}

pub(crate) fn get_base(url: &str) -> Option<&str> {
	let mut split = url.split('#');
	let url = split.next()?;
	if url.is_empty() || split_mount(url).1.is_empty() {
		return None;
	}
	let path = std::path::Path::new(url);
	path.to_str()
}

pub(crate) fn get_fragment(url: &str) -> Option<&str> {
	let mut split = url.split('#');
	let _ = split.next().filter(|&x| !x.is_empty())?;
	let fragment = split.next().filter(|&x| !x.is_empty())?;
	if split.count() == 0 { Some(fragment) } else { None }
}

/// The `ResourceId` struct provides borrowed access to a full resource ID and its components.
///
/// For `meshes/Box.gltf#texture`, the base is `meshes/Box.gltf`, the extension
/// is `gltf`, and the fragment is `texture`. Use fragments to identify
/// subresources in container formats.
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct ResourceId<'a> {
	full: &'a str,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub struct ResourceIdBase<'a> {
	base: &'a str,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub struct ResourceIdFragment<'a> {
	fragment: &'a str,
}

impl<'a> ResourceId<'a> {
	pub fn new(full: &'a str) -> Self {
		Self { full }
	}

	/// Returns the full ID, borrowed for as long as the string it was created from.
	pub fn as_str(&self) -> &'a str {
		self.full
	}

	/// Returns the name of the mount the ID reads from, or `None` for an ID in the asset directory.
	///
	/// `app:config.json` reads from the `app` mount. See [`crate::asset::Mounts`] for how mounts resolve.
	pub fn mount(&self) -> Option<&'a str> {
		split_mount(self.full).0
	}

	/// Returns the ID without its mount name, which is the path below the mount's directory with any fragment.
	pub fn without_mount(&self) -> ResourceId<'a> {
		ResourceId::new(split_mount(self.full).1)
	}

	/// Returns the base path before any `#` fragment, or `None` when the ID has no base path (such as `""`, `"#"`, or `"app:"`).
	pub fn try_get_base(&self) -> Option<ResourceIdBase<'a>> {
		get_base(self.full).map(|base| ResourceIdBase { base })
	}

	/// Returns the base path before any `#` fragment, or an empty base when the ID has none.
	///
	/// Prefer [`Self::try_get_base`] at untrusted entry points where a missing base path should be rejected explicitly.
	pub fn get_base(&self) -> ResourceIdBase<'a> {
		ResourceIdBase {
			base: get_base(self.full).unwrap_or(""),
		}
	}

	pub fn get_extension(&self) -> &'a str {
		let url = self.full.split('#').next().unwrap_or("");
		let path = std::path::Path::new(url);
		path.extension().and_then(|extension| extension.to_str()).unwrap_or_default()
	}

	/// Resolves a path that a container asset references relative to the container's own directory.
	///
	/// URIs with a scheme and absolute paths pass through unchanged. Importers undo their format's own encoding, such
	/// as glTF percent-encoding or FBX backslashes, before calling this. The result always uses `/` separators.
	///
	/// `.` and `..` segments are folded away, so every path to one file yields one ID. A `..` that would leave the
	/// asset root is kept, and the storage backend then decides whether the path resolves.
	///
	/// The result keeps this ID's mount, so a container in the `app` mount references files in the `app` mount. A
	/// path that names a mount itself passes through unchanged.
	pub fn resolve_relative(&self, path: &str) -> String {
		if path.contains("://") || path.starts_with('/') || split_mount(path).0.is_some() {
			return path.to_string();
		}

		let (mount, base) = split_mount(self.try_get_base().map_or("", |base| base.base));
		let directory = base.rsplit_once(['/', '\\']).map_or("", |(directory, _)| directory);

		let mount_length = mount.map_or(0, |mount| mount.len() + 1);
		let mut resolved = String::with_capacity(mount_length + directory.len() + 1 + path.len());
		if let Some(mount) = mount {
			resolved.push_str(mount);
			resolved.push(':');
		}

		for segment in directory.split(['/', '\\']).chain(path.split(['/', '\\'])) {
			// The path below the mount, which the segments fold into.
			let relative = &resolved[mount_length..];
			match segment {
				"" | "." => {}
				// Step out of the last directory, unless nothing is left to step out of.
				".." if !relative.is_empty() && !relative.ends_with("..") => {
					let end = relative.rfind('/').unwrap_or(0);
					resolved.truncate(mount_length + end);
				}
				segment => {
					if resolved.len() > mount_length {
						resolved.push('/');
					}

					resolved.push_str(segment);
				}
			}
		}

		resolved
	}

	/// Returns the source type used to select an asset handler.
	///
	/// Standalone `.environment.bead`, `.lightmap.bead`, `.mesh.bead`, `.motion.bead`, and `.terrain.bead` declarations use
	/// their compound suffix. Other assets, including ordinary BEAD sidecars, use their physical file extension.
	pub fn get_asset_type(&self) -> &'a str {
		let Some(base) = get_base(self.full) else {
			return "";
		};
		const COMPOUND_SUFFIXES: [&str; 5] = ["environment.bead", "lightmap.bead", "mesh.bead", "motion.bead", "terrain.bead"];
		COMPOUND_SUFFIXES
			.iter()
			.find_map(|compound| {
				let suffix_start = base.len().checked_sub(compound.len())?;
				// The suffix starts the file name or follows a separator, so `not-an-environment.bead` stays a sidecar.
				let has_suffix_boundary = suffix_start == 0
					|| base
						.as_bytes()
						.get(suffix_start - 1)
						.is_some_and(|separator| matches!(separator, b'.' | b'/' | b'\\'));
				base.get(suffix_start..)
					.filter(|suffix| suffix.eq_ignore_ascii_case(compound))
					.filter(|_| has_suffix_boundary)
			})
			.unwrap_or(self.get_extension())
	}

	pub fn get_fragment(&self) -> Option<ResourceIdFragment<'a>> {
		get_fragment(self.full).map(|fragment| ResourceIdFragment { fragment })
	}
}

// All resource-ID views expose their borrowed component through the same formatting and conversion contract.
macro_rules! impl_resource_id_view {
	($view:ident, $field:ident) => {
		impl Debug for $view<'_> {
			fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
				formatter.write_str(self.$field)
			}
		}

		impl ToString for $view<'_> {
			fn to_string(&self) -> String {
				self.$field.to_string()
			}
		}

		impl AsRef<str> for $view<'_> {
			fn as_ref(&self) -> &str {
				self.$field
			}
		}
	};
}

impl_resource_id_view!(ResourceId, full);
impl_resource_id_view!(ResourceIdBase, base);
impl_resource_id_view!(ResourceIdFragment, fragment);

#[cfg(test)]
pub mod tests {
	use super::{ResourceId, get_base, get_fragment};

	#[test]
	fn test_base_url_parse() {
		assert_eq!(get_base("name.extension").unwrap(), "name.extension");
		assert_eq!(get_base("name.extension#").unwrap(), "name.extension");
		assert_eq!(get_base("#fragment"), None);
		assert_eq!(get_base("name.extension#fragment").unwrap(), "name.extension");
		assert_eq!(get_base("dir/name.extension").unwrap(), "dir/name.extension");
		assert_eq!(get_base("dir/name.extension#").unwrap(), "dir/name.extension");
		assert_eq!(get_base("dir/#fragment").unwrap(), "dir/");
		assert_eq!(get_base("dir/name.extension#fragment").unwrap(), "dir/name.extension");
	}

	#[test]
	fn test_fragment_parse() {
		assert_eq!(get_fragment("name.extension"), None);
		assert_eq!(get_fragment("name.extension#"), None);
		assert_eq!(get_fragment("#fragment"), None);
		assert_eq!(get_fragment("name.extension#fragment").unwrap(), "fragment");
	}

	#[test]
	fn extensionless_resource_ids_report_an_empty_format_without_panicking() {
		assert_eq!(super::ResourceId::new("buffers/skeleton").get_extension(), "");
		assert_eq!(super::ResourceId::new("").get_asset_type(), "");
		assert_eq!(super::ResourceId::new("#fragment").get_asset_type(), "");
	}

	#[test]
	fn relative_paths_resolve_against_the_container_directory() {
		let shader = ResourceId::new("rendering/color-grading/dwg.besl");

		assert_eq!(
			shader.resolve_relative("layouts/lut.besl"),
			"rendering/color-grading/layouts/lut.besl"
		);
		assert_eq!(
			shader.resolve_relative("./layouts\\lut.besl"),
			"rendering/color-grading/layouts/lut.besl"
		);
		assert_eq!(shader.resolve_relative("../layouts/lut.besl"), "rendering/layouts/lut.besl");
		assert_eq!(shader.resolve_relative("../../shared/../lut.besl"), "lut.besl");
		// A path that leaves the asset root keeps the steps it could not take.
		assert_eq!(shader.resolve_relative("../../../lut.besl"), "../lut.besl");
		assert_eq!(shader.resolve_relative("/absolute/lut.besl"), "/absolute/lut.besl");
		assert_eq!(
			shader.resolve_relative("https://example.com/lut.besl"),
			"https://example.com/lut.besl"
		);
		assert_eq!(
			ResourceId::new("mesh.gltf#Scene").resolve_relative("textures/albedo.png"),
			"textures/albedo.png"
		);
	}

	#[test]
	fn mount_names_split_off_only_where_the_id_starts_with_one() {
		let config = ResourceId::new("app:config.json");
		assert_eq!(config.mount(), Some("app"));
		assert_eq!(config.without_mount().as_str(), "config.json");
		assert_eq!(config.get_extension(), "json");

		let fragment = ResourceId::new("levels-2:arena/map.gltf#Scene");
		assert_eq!(fragment.mount(), Some("levels-2"));
		assert_eq!(fragment.without_mount().get_base().as_ref(), "arena/map.gltf");

		// Neither URLs, IDs in the asset directory, nor a colon after a directory name a mount.
		for id in [
			"https://example.com/a.png",
			"textures/a.png",
			"textures/a:b.png",
			":a.png",
			"a b:c.png",
		] {
			assert_eq!(ResourceId::new(id).mount(), None, "{id}");
			assert_eq!(ResourceId::new(id).without_mount().as_str(), id);
		}
	}

	#[test]
	fn relative_paths_stay_in_the_container_mount() {
		let shader = ResourceId::new("engine:rendering/dwg.besl");

		assert_eq!(
			shader.resolve_relative("layouts/lut.besl"),
			"engine:rendering/layouts/lut.besl"
		);
		assert_eq!(shader.resolve_relative("../lut.besl"), "engine:lut.besl");
		assert_eq!(shader.resolve_relative("../../lut.besl"), "engine:../lut.besl");
		assert_eq!(shader.resolve_relative("app:shared/lut.besl"), "app:shared/lut.besl");
		assert_eq!(
			ResourceId::new("app:config.json").resolve_relative("data.json"),
			"app:data.json"
		);
		// A container in the asset directory references another mount by naming it.
		assert_eq!(
			ResourceId::new("mesh.gltf").resolve_relative("app:buffers/mesh.bin"),
			"app:buffers/mesh.bin"
		);
	}

	#[test]
	fn environment_bead_assets_report_their_logical_asset_type() {
		let environment = ResourceId::new("lighting/studio.environment.bead#preview");
		let sidecar = ResourceId::new("lighting/studio.exr.bead");

		assert_eq!(environment.get_extension(), "bead");
		assert_eq!(environment.get_asset_type(), "environment.bead");
		assert_eq!(sidecar.get_asset_type(), "bead");
		assert_eq!(ResourceId::new("lighting/studio.exr").get_asset_type(), "exr");
		assert_eq!(ResourceId::new("environment.bead").get_asset_type(), "environment.bead");
		assert_eq!(ResourceId::new("not-an-environment.bead").get_asset_type(), "bead");
		assert_eq!(ResourceId::new("lighting/.bead").get_asset_type(), "");
		assert_eq!(ResourceId::new("lighting.v2/studio.bead").get_asset_type(), "bead");
		assert_eq!(
			ResourceId::new("characters/locomotion.motion.bead").get_asset_type(),
			"motion.bead"
		);
		assert_eq!(ResourceId::new("characters/emotion.bead").get_asset_type(), "bead");
		assert_eq!(
			ResourceId::new("levels/arena.lightmap.bead").get_asset_type(),
			"lightmap.bead"
		);
	}

	#[test]
	fn empty_fragment_and_bare_mount_ids_return_none_without_panicking() {
		for raw in ["", "#", "#fragment", "app:", "app:#fragment"] {
			let id = ResourceId::new(raw);
			assert_eq!(id.try_get_base(), None, "{raw:?}");
			assert_eq!(id.get_base().as_ref(), "", "{raw:?}");
			let _ = id.resolve_relative("child.png");
		}
		assert_eq!(ResourceId::new("app:config.json").try_get_base().map(|b| b.as_ref().to_string()), Some("app:config.json".to_string()));
	}
}
