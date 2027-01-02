//! Load source assets and use format-specific handlers to bake engine resources.

use std::alloc::Allocator;

use serde_json::{Map, Value};

use crate::{
	processing::processors::{
		image::{ImageProcessorSettings, ImageSource, Semantic, gamma_from_semantic},
		impostor::{IMPOSTOR_FRAGMENT, ImpostorLayer, ImpostorSettings},
		mesh::{LightmapUvSettings, LightmapUvSource, MeshLodSettings, MeshPrecision, MeshSettings},
	},
	resources::geometry::mesh::MAX_PRIMITIVE_LODS,
};

mod authored_levels;
mod bake_memory;
pub mod bake_state;
pub mod handler;
pub(crate) mod hull;
pub mod import;
pub mod impostor;
pub mod intercept;
pub mod manager;
pub mod post_process;
pub mod proxy;
pub mod provenance;
pub mod rename;
pub mod settings;
pub mod validation;
pub mod workers;

#[cfg(debug_assertions)]
pub mod resource_trace;

pub(crate) use authored_levels::{AuthoredLevelPattern, authored_level_pattern};
#[cfg(debug_assertions)]
pub use resource_trace::{ResourceTrace, ResourceTraceItem, ResourceTraceLevel};

pub type BEADType = Value;

pub type JsonObject = Map<String, Value>;

/// Parses authored JSON5 text, such as a BEAD sidecar, into a Serde JSON value.
pub fn parse_json(source: &str) -> Result<BEADType, json5::Error> {
	json5::from_str(source)
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
/// The `ContainerDefaultResource` enum identifies the BEAD-selected resource for an unfragmented container asset.
pub(crate) enum ContainerDefaultResource {
	Mesh,
	Animation,
}

/// Reads the optional unfragmented resource choice shared by FBX and glTF BEAD manifests.
pub(crate) fn container_default_resource(spec: Option<&BEADType>) -> Result<Option<ContainerDefaultResource>, String> {
	let Some(value) = spec.and_then(|spec| spec.get("default_resource")) else {
		return Ok(None);
	};

	let Some(value) = value.as_str() else {
		return Err("`default_resource` must be the string `mesh` or `animation`".to_string());
	};

	if value.eq_ignore_ascii_case("mesh") {
		Ok(Some(ContainerDefaultResource::Mesh))
	} else if value.eq_ignore_ascii_case("animation") {
		Ok(Some(ContainerDefaultResource::Animation))
	} else {
		Err(format!(
			"`default_resource` is '{value}', but only `mesh` and `animation` are supported; skeletons require an explicit fragment"
		))
	}
}

/// The `MeshLodsManifest` struct is the optional `lods` object of an FBX or glTF BEAD manifest. A key left out keeps
/// its default, and an unknown key is an error, so a misspelled key cannot silently leave the defaults in place.
#[derive(serde::Deserialize, serde::Serialize)]
#[serde(default, deny_unknown_fields)]
struct MeshLodsManifest {
	enabled: bool,
	max_levels: u8,
	max_error: f32,
	lock_borders: bool,
	/// Left out, each primitive's material decides.
	preserve_area: Option<bool>,
	/// Validated here for every model; handlers that support authored levels read it with [`authored_level_pattern`].
	authored: Option<String>,
}

impl Default for MeshLodsManifest {
	fn default() -> Self {
		let MeshLodSettings {
			max_levels,
			max_error,
			lock_borders,
			preserve_area,
		} = MeshLodSettings::default();
		Self {
			enabled: true,
			max_levels,
			max_error,
			lock_borders,
			preserve_area,
			authored: None,
		}
	}
}

/// The `LightmapUvsManifest` struct is the optional `lightmap_uvs` object of an FBX or glTF BEAD manifest. A key left
/// out keeps its default, and an unknown key is an error.
#[derive(serde::Deserialize, serde::Serialize)]
#[serde(default, deny_unknown_fields)]
struct LightmapUvsManifest {
	enabled: bool,
	source: LightmapUvSource,
	resolution: u32,
}

impl Default for LightmapUvsManifest {
	fn default() -> Self {
		Self {
			enabled: true,
			source: LightmapUvSource::Generated,
			resolution: LightmapUvSettings::default().resolution,
		}
	}
}

/// Reads the mesh settings an FBX or glTF BEAD manifest gives its meshes, or the defaults when it gives none.
///
/// `lightmap_uvs` says whether the bake builds in lightmaps; without them, no primitive gets lightmap UVs whatever the
/// manifest asks.
pub(crate) fn mesh_settings(spec: Option<&BEADType>, lightmap_uvs: bool) -> Result<MeshSettings, String> {
	let lods = mesh_lod_settings(spec)?;
	let manifest = match spec.and_then(|spec| spec.get("lightmap_uvs")) {
		Some(value) => <LightmapUvsManifest as serde::Deserialize>::deserialize(value)
			.map_err(|error| format!("`lightmap_uvs` is invalid: {error}"))?,
		None => LightmapUvsManifest::default(),
	};
	if !(16..=4096).contains(&manifest.resolution) {
		return Err("`lightmap_uvs.resolution` must be from 16 to 4096".to_string());
	}
	Ok(MeshSettings {
		lods,
		lightmap_uvs: (lightmap_uvs && manifest.enabled).then_some(LightmapUvSettings {
			source: manifest.source,
			resolution: manifest.resolution,
		}),
		precision: mesh_precision(spec)?,
	})
}

/// Names the settings [`mesh_settings`] reads without using them, given the same `lightmap_uvs`.
pub(crate) fn ignored_mesh_settings(lightmap_uvs: bool) -> &'static [&'static str] {
	if lightmap_uvs { &[] } else { &["lightmap_uvs"] }
}

/// Returns the mesh settings a model has when no BEAD file sets any, as a BEAD file would hold them.
pub(crate) fn default_mesh_settings() -> BEADType {
	#[derive(Default, serde::Serialize)]
	struct Defaults {
		lods: MeshLodsManifest,
		precision: MeshPrecision,
		lightmap_uvs: LightmapUvsManifest,
		impostor: ImpostorSettings,
	}
	// Written as text first, which keeps `0.0005` from becoming the 32-bit float's longer 64-bit spelling.
	serde_json::to_string(&Defaults::default())
		.and_then(|text| serde_json::from_str(&text))
		.expect("Default mesh settings are plain JSON values.")
}

/// Reads how finely a BEAD manifest asks its meshes to be stored, or the default when it doesn't say.
pub(crate) fn mesh_precision(spec: Option<&BEADType>) -> Result<MeshPrecision, String> {
	let precision = match spec.and_then(|spec| spec.get("precision")) {
		Some(value) => <MeshPrecision as serde::Deserialize>::deserialize(value)
			.map_err(|error| format!("`precision` is invalid: {error}"))?,
		None => MeshPrecision::default(),
	};
	if !(precision.position_step.is_finite() && precision.position_step > 0.0) {
		return Err(format!(
			"`precision.position_step` is {}, but it must be a length above zero",
			precision.position_step
		));
	}
	Ok(precision)
}

/// Reads the impostor an FBX or glTF BEAD manifest asks for, or `None` when it has no `impostor` object, or a `null` one,
/// which drops an inherited one.
pub(crate) fn impostor_settings(spec: Option<&BEADType>) -> Result<Option<ImpostorSettings>, String> {
	let Some(value) = spec.and_then(|spec| spec.get("impostor")).filter(|value| !value.is_null()) else {
		return Ok(None);
	};
	let settings = <ImpostorSettings as serde::Deserialize>::deserialize(value)
		.map_err(|error| format!("`impostor` is invalid: {error}"))?;
	match settings.invalid_reason() {
		Some(reason) => Err(reason.to_string()),
		None => Ok(Some(settings)),
	}
}

/// Reads the detail level settings an FBX or glTF BEAD manifest gives its meshes, or the defaults when it gives none.
fn mesh_lod_settings(spec: Option<&BEADType>) -> Result<MeshLodSettings, String> {
	let Some(value) = spec.and_then(|spec| spec.get("lods")) else {
		return Ok(MeshLodSettings::default());
	};
	let manifest =
		<MeshLodsManifest as serde::Deserialize>::deserialize(value).map_err(|error| format!("`lods` is invalid: {error}"))?;
	if !(1..=MAX_PRIMITIVE_LODS).contains(&(manifest.max_levels as usize)) {
		return Err(format!("`lods.max_levels` must be from 1 to {MAX_PRIMITIVE_LODS}"));
	}
	if !(manifest.max_error > 0.0 && manifest.max_error <= 1.0) {
		return Err("`lods.max_error` must be above 0 and at most 1".to_string());
	}
	if let Some(pattern) = &manifest.authored {
		AuthoredLevelPattern::parse(pattern)?;
	}
	Ok(MeshLodSettings {
		// One level is full detail alone.
		max_levels: if manifest.enabled { manifest.max_levels } else { 1 },
		max_error: manifest.max_error,
		lock_borders: manifest.lock_borders,
		preserve_area: manifest.preserve_area,
	})
}

/// The `ImageSettingsManifest` struct is the optional image settings object of a BEAD manifest: `image` for a
/// standalone image, `images` for every image a model contains. A key left out keeps the default for the image's
/// semantic, and an unknown key is an error, so a misspelled key cannot silently leave the defaults in place.
#[derive(Default, serde::Deserialize)]
#[serde(default, deny_unknown_fields)]
struct ImageSettingsManifest {
	mips: Option<bool>,
	compression: Option<bool>,
	coverage: Option<CoverageManifest>,
	cpu_readable: Option<bool>,
}

/// The `CoverageManifest` enum is the `coverage` key of an image settings object: an alpha cutoff from 0 to 1, or
/// `false` for plain averaged levels.
#[derive(serde::Deserialize)]
#[serde(untagged)]
enum CoverageManifest {
	Cutoff(f32),
	Enabled(bool),
}

impl CoverageManifest {
	/// Returns the cutoff the manifest asks for, or why it is invalid.
	fn cutoff(self) -> Result<Option<f32>, String> {
		match self {
			Self::Cutoff(cutoff) if (0.0..=1.0).contains(&cutoff) => Ok(Some(cutoff)),
			Self::Cutoff(cutoff) => Err(format!("`coverage` is {cutoff}, outside 0 to 1")),
			Self::Enabled(false) => Ok(None),
			Self::Enabled(true) => Err("`coverage` is `true`; give the alpha cutoff instead".to_string()),
		}
	}
}

/// The BEAD key that holds a standalone image's settings.
pub(crate) const IMAGE_SETTINGS_KEY: &str = "image";

/// The `ResolvedImageSettings` struct is what a standalone image bakes with, as a tool shows it: its semantic, the
/// settings in effect, and whether a sidecar of its own sets any.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ResolvedImageSettings {
	/// What the image's texels mean, from its file name, which picks its color space and its defaults.
	pub semantic: Semantic,
	/// The settings its sidecar and directory defaults give, over the defaults for its semantic.
	pub settings: ImageProcessorSettings,
	/// Whether the image has a sidecar of its own, which a change goes to.
	pub sidecar: bool,
	/// The settings its bake [ignores](handler::AssetHandler::ignored_settings), which a tool leaves out.
	pub ignored: &'static [&'static str],
}

/// The BEAD key that holds the settings of every image a model contains.
pub(crate) const MODEL_IMAGE_SETTINGS_KEY: &str = "images";

/// Reads the processing settings a BEAD manifest gives images under `key`, starting from the defaults for `semantic`.
fn parse_image_settings(spec: Option<&BEADType>, key: &str, semantic: Semantic) -> Result<ImageProcessorSettings, String> {
	let defaults = ImageProcessorSettings::for_semantic(semantic);
	let Some(value) = spec.and_then(|spec| spec.get(key)) else {
		return Ok(defaults);
	};
	let manifest = <ImageSettingsManifest as serde::Deserialize>::deserialize(value)
		.map_err(|error| format!("`{key}` is invalid: {error}"))?;
	Ok(ImageProcessorSettings {
		mips: manifest.mips.unwrap_or(defaults.mips),
		compression: manifest.compression.unwrap_or(defaults.compression),
		coverage: manifest.coverage.map_or(Ok(defaults.coverage), CoverageManifest::cutoff)?,
		cpu_readable: manifest.cpu_readable.unwrap_or(defaults.cpu_readable),
	})
}

/// Reads the image settings `spec` gives `id` under `key`, and reports a malformed object on the bake's trace.
pub(crate) fn image_settings(
	context: &handler::BakeContext<'_>,
	id: ResourceId<'_>,
	spec: Option<&BEADType>,
	key: &str,
	semantic: Semantic,
) -> Result<ImageProcessorSettings, handler::LoadErrors> {
	parse_image_settings(spec, key, semantic).map_err(|error| {
		context.error(format_args!(
			"Failed to read image settings for '{}': {error}. The most likely cause is a mistyped `{key}` object in the asset's BEAD file. See {}.",
			id.as_ref(),
			utils::online_docs_url(IMAGE_SETTINGS_DOCS_PATH)
		));
		handler::LoadErrors::FailedToProcess
	})
}

const IMAGE_SETTINGS_DOCS_PATH: &str = "reference/assets#image-settings";

/// The fragment that selects a container's only animation clip.
pub(crate) const DEFAULT_ANIMATION_FRAGMENT: &str = "animation";

/// The fragment prefix that selects one named animation clip of a container.
pub(crate) const ANIMATION_FRAGMENT_PREFIX: &str = "animations/";

/// The fragment prefix that selects one generated material of a container, as `materials/<name>.variant`.
pub(crate) const MATERIAL_FRAGMENT_PREFIX: &str = "materials/";

/// The reference section that lists the fragments a glTF or FBX container answers to.
pub(crate) const ASSETS_FRAGMENTS_DOCS_PATH: &str = "reference/assets#container-fragments";

/// The fragment that selects the skeleton a container generates for its skins and animations.
pub(crate) const SKELETON_FRAGMENT: &str = "skeleton";

/// The model sidecar key that names the skeleton node whose travel moves the owning object.
pub(crate) const ROOT_BONE_KEY: &str = "root_bone";

/// The reference section that specifies the `root_bone` key.
const ROOT_BONE_DOCS_PATH: &str = "reference/assets#root-bone";

/// Sets [`SkeletonModel::root_bone`](crate::resources::geometry::skeleton::SkeletonModel::root_bone) from the model sidecar's
/// `root_bone` key, which names exactly one node of `skeleton`.
///
/// glTF and FBX importers call it on every skeleton they import, so a skeleton and the clips that animate it agree on
/// the root bone. Clips then measure its travel with
/// [`Animation::measure_root_displacement`](crate::resources::geometry::animation::Animation::measure_root_displacement).
pub(crate) fn declare_root_bone(
	context: &handler::BakeContext<'_>,
	spec: Option<&BEADType>,
	skeleton: &mut crate::resources::geometry::skeleton::SkeletonModel,
) -> Result<(), handler::LoadErrors> {
	let Some(value) = spec.and_then(|spec| spec.get(ROOT_BONE_KEY)) else {
		return Ok(());
	};
	let fail = |message: String| {
		context.error(format_args!("{message} See {}.", crate::online_docs_url(ROOT_BONE_DOCS_PATH)));
		handler::LoadErrors::FailedToProcess
	};
	let Some(name) = value.as_str() else {
		return Err(fail(
			"Invalid root bone. The most likely cause is that `root_bone` is not a string. Set it to the name of one skeleton node."
				.to_string(),
		));
	};
	let mut matches = skeleton
		.nodes
		.iter()
		.enumerate()
		.filter(|(_, node)| node.name.as_deref() == Some(name));
	match (matches.next(), matches.next()) {
		(Some((index, _)), None) => {
			skeleton.root_bone = Some(index as u32);
			Ok(())
		}
		(None, _) => Err(fail(format!(
			"Root bone '{name}' is not in the skeleton. The most likely cause is a misspelled `root_bone` or a model whose rig names the node differently. Set `root_bone` to a node name the model contains."
		))),
		(Some(_), Some(_)) => Err(fail(format!(
			"Root bone '{name}' names more than one skeleton node. The most likely cause is a rig that reuses the node name. Rename the node in the source file so the name is unique."
		))),
	}
}

/// The model sidecar key that lists the named moments of a file's one clip.
pub(crate) const EVENTS_KEY: &str = "events";

/// The reference section that specifies the `events` key.
const EVENTS_DOCS_PATH: &str = "reference/assets#clip-events";

/// Sets [`Animation::events`](crate::resources::geometry::animation::Animation::events) from the model
/// sidecar's `events` key. `clips` is how many animations the source file holds; the key applies only to a file with one.
///
/// glTF and FBX importers call it on every clip they bake, after the clip's duration and frame rate are known.
pub(crate) fn declare_clip_events(
	context: &handler::BakeContext<'_>,
	spec: Option<&BEADType>,
	clips: usize,
	animation: &mut crate::resources::geometry::animation::Animation,
) -> Result<(), handler::LoadErrors> {
	let Some(value) = spec.and_then(|spec| spec.get(EVENTS_KEY)) else {
		return Ok(());
	};
	animation.events = clip_events(value, clips, animation.duration, animation.frame_rate).map_err(|message| {
		context.error(format_args!("{message} See {}.", crate::online_docs_url(EVENTS_DOCS_PATH)));
		handler::LoadErrors::FailedToProcess
	})?;
	Ok(())
}

/// Reads an `events` setting into clip events sorted by time, for a clip of `duration` seconds at `frame_rate`, from a
/// file holding `clips` animations. Returns the error message for the first invalid entry.
fn clip_events(
	value: &Value,
	clips: usize,
	duration: f32,
	frame_rate: Option<f32>,
) -> Result<Vec<crate::resources::geometry::animation::ClipEvent>, String> {
	if clips != 1 {
		return Err(format!(
			"Clip events are ambiguous. The most likely cause is an `events` setting on a file with {clips} animations. Move each clip into its own file, or remove `events`."
		));
	}
	let Some(entries) = value.as_array() else {
		return Err(
			"Invalid clip events. The most likely cause is that `events` is not a list. Set it to a list of `{ name, frame }` or `{ name, seconds }` objects."
				.to_string(),
		);
	};
	let mut events = entries
		.iter()
		.enumerate()
		.map(|(index, entry)| {
			let name = entry
				.get("name")
				.and_then(Value::as_str)
				.filter(|name| !name.is_empty())
				.ok_or_else(|| {
					format!(
						"Clip event {index} has no name. The most likely cause is a missing or empty `name`. Give the event a non-empty `name` string."
					)
				})?;
			let time = match (entry.get("frame"), entry.get("seconds")) {
				(Some(frame), None) => {
					let frame = frame.as_f64().ok_or_else(|| {
						format!(
							"Clip event '{name}' has an invalid frame. The most likely cause is a `frame` that is not a number. Set it to a frame number."
						)
					})? as f32;
					let rate = frame_rate.ok_or_else(|| {
						format!(
							"Clip event '{name}' counts frames on a clip without a frame rate. The most likely cause is a glTF clip, which records none. Use `seconds` instead of `frame`."
						)
					})?;
					frame / rate
				}
				(None, Some(seconds)) => seconds.as_f64().ok_or_else(|| {
					format!(
						"Clip event '{name}' has an invalid time. The most likely cause is a `seconds` that is not a number. Set it to a time in seconds."
					)
				})? as f32,
				_ => {
					return Err(format!(
						"Clip event '{name}' needs exactly one time. The most likely cause is an event with both or neither of `frame` and `seconds`. Keep one of them."
					));
				}
			};
			// Frame times round, so a time a hair past the end still names the last frame.
			let end = duration + duration * f32::EPSILON * 4.0;
			if !time.is_finite() || time < 0.0 || time > end {
				return Err(format!(
					"Clip event '{name}' at {time} s is outside the clip. The most likely cause is a frame or time past the clip's {duration} s. Set a time from 0 to {duration} s."
				));
			}
			Ok(crate::resources::geometry::animation::ClipEvent {
				name: name.to_string(),
				time: time.min(duration),
			})
		})
		.collect::<Result<Vec<_>, String>>()?;
	// A stable sort keeps events at one time in the order the list gives.
	events.sort_by(|left, right| left.time.total_cmp(&right.time));
	Ok(events)
}

/// Returns the resource ID of the skeleton generated for the container at `base`.
pub(crate) fn generated_skeleton_id(base: &str) -> String {
	format!("{base}#{SKELETON_FRAGMENT}")
}

/// The `ContainerRequest` enum names what one request of a glTF or FBX container bakes, so both formats answer the
/// same fragments the same way.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ContainerRequest<'f> {
	/// The generated skeleton, `#skeleton`.
	Skeleton,
	/// One generated material, `#materials/<name>.variant`.
	Material,
	/// One animation clip, `#animation` or `#animations/<name>`.
	Animation(&'f str),
	/// One embedded image, which any other fragment names.
	Image(&'f str),
	/// The container's mesh.
	Mesh,
	/// The impostor's variant, `#impostor`, or one of its atlas layers, `#impostor/<layer>`, which bake with the mesh.
	Impostor,
	/// One hull set, `#hulls/<set>`, which holds the set's name as written.
	Hull(&'f str),
}

impl<'f> ContainerRequest<'f> {
	/// Reads what `fragment` names, or `None` for an unfragmented request, which [`Self::unfragmented`] resolves once
	/// the container is parsed.
	pub(crate) fn of(fragment: Option<&'f str>) -> Option<Self> {
		Some(match fragment? {
			SKELETON_FRAGMENT => Self::Skeleton,
			fragment if fragment.starts_with(MATERIAL_FRAGMENT_PREFIX) => Self::Material,
			fragment
				if fragment == IMPOSTOR_FRAGMENT
					|| fragment
						.strip_prefix(IMPOSTOR_FRAGMENT)
						.and_then(|rest| rest.strip_prefix('/'))
						.is_some_and(|layer| ImpostorLayer::from_name(layer).is_some()) =>
			{
				Self::Impostor
			}
			fragment if fragment == DEFAULT_ANIMATION_FRAGMENT || fragment.starts_with(ANIMATION_FRAGMENT_PREFIX) => {
				Self::Animation(fragment)
			}
			fragment if fragment.starts_with(hull::HULL_FRAGMENT_PREFIX) => {
				Self::Hull(&fragment[hull::HULL_FRAGMENT_PREFIX.len()..])
			}
			fragment => Self::Image(fragment),
		})
	}

	/// Picks the resource an unfragmented request bakes.
	///
	/// A BEAD `default_resource` wins. Otherwise a container with a mesh bakes the mesh, and one with no mesh and
	/// exactly one animation bakes that animation. A mesh chosen that way leaves the container's animations out, which
	/// the bake's trace notes. `format` and `clips` name the container format and its animations
	/// in errors.
	pub(crate) fn unfragmented(
		context: &handler::BakeContext<'_>,
		url: ResourceId<'_>,
		spec: Option<&BEADType>,
		has_mesh: bool,
		animation_count: usize,
		format: &str,
		clips: &str,
	) -> Result<Self, handler::LoadErrors> {
		let selected = match container_default_resource(spec) {
			Ok(Some(ContainerDefaultResource::Animation)) if animation_count != 1 => Err(format!(
				"BEAD selects animation, but the {format} contains {animation_count} {clips}; use an explicit animation fragment"
			)),
			Ok(Some(selected)) => Ok(selected),
			Ok(None) if has_mesh => {
				// The file's settings choose nothing, so its animations are left out without anyone asking for that.
				if animation_count > 0 {
					context.info(format_args!(
						"'{}' bakes as a mesh, which leaves its animation out ({clips}: {animation_count}). The most likely cause is that the {format} carries both and has no `default_resource` setting; an animation export then also bakes its own copy of the character and skeleton. To bake the animation, set `default_resource` to `animation` in the file's sidecar or its directory's `.bead` file. To keep the mesh, set `default_resource` to `mesh`. See {}.",
						url.as_ref(),
						crate::online_docs_url("use/animation#import-clips-for-one-skeleton")
					));
				}
				Ok(ContainerDefaultResource::Mesh)
			}
			Ok(None) if animation_count == 1 => Ok(ContainerDefaultResource::Animation),
			Ok(None) => Err(format!(
				"the {format} contains no mesh and {animation_count} {clips}; use an explicit fragment"
			)),
			Err(error) => Err(error),
		};
		match selected {
			Ok(ContainerDefaultResource::Mesh) => Ok(Self::Mesh),
			Ok(ContainerDefaultResource::Animation) => Ok(Self::Animation(DEFAULT_ANIMATION_FRAGMENT)),
			Err(error) => {
				context.error(format_args!(
					"Failed to select the default {format} resource '{}': {error}. The most likely cause is an ambiguous container without an explicit fragment or BEAD override.",
					url.as_ref()
				));
				Err(handler::LoadErrors::FailedToProcess)
			}
		}
	}
}

/// Finishes a processed container mesh and stores it whole, which lets storage compress its payload.
///
/// `materials` holds the material of each slot the mesh's primitives reference.
pub(crate) async fn commit_mesh(
	context: handler::BakeContext<'_>,
	url: ResourceId<'_>,
	mesh: crate::processing::processors::mesh::MeshProcessorSession,
	materials: &[crate::Link<crate::resources::shading::material::VariantModel>],
) -> Result<(), handler::LoadErrors> {
	let masked = masked_slots(&context, materials).await?;
	let (mesh, payload) = finish_mesh(url, mesh, materials, &masked);

	context.store_owned(mesh, payload).await.map(drop)
}

/// Reads whether each of `materials` is alpha-masked, which a mesh bake passes to [`finish_mesh`]. Each variant
/// becomes an input of the bake, so the mesh bakes again when a variant's alpha mode changes.
pub(crate) async fn masked_slots(
	context: &handler::BakeContext<'_>,
	materials: &[crate::Link<crate::resources::shading::material::VariantModel>],
) -> Result<Vec<bool>, handler::LoadErrors> {
	let mut masked = Vec::with_capacity(materials.len());
	for material in materials {
		let variant = context.model(material).await?;
		masked.push(matches!(variant.alpha_mode, crate::types::AlphaMode::Mask(_)));
	}
	Ok(masked)
}

/// Finishes a processed mesh as the resource `url` and its payload, ready to store.
///
/// A bake that stores many meshes collects them and passes them to
/// [`BakeContext::store_group`](handler::BakeContext::store_group). Any other calls [`commit_mesh`]. `masked` is what
/// [`masked_slots`] returns for `materials`.
pub(crate) fn finish_mesh(
	url: ResourceId<'_>,
	mesh: crate::processing::processors::mesh::MeshProcessorSession,
	materials: &[crate::Link<crate::resources::shading::material::VariantModel>],
	masked: &[bool],
) -> (crate::ProcessedAsset, Box<[u8]>) {
	let mesh = mesh.finish(materials, masked);
	(
		crate::ProcessedAsset::new(url, mesh.mesh).with_streams(mesh.stream_descriptions),
		mesh.buffer,
	)
}

/// Bakes every image the variants `materials` sample, so a baker that draws with them finds each stored.
///
/// The impostor and proxy surface bakes call it before their bakers load the materials.
pub(crate) async fn bake_material_images(
	context: handler::BakeContext<'_>,
	materials: impl IntoIterator<Item = &str>,
) -> Result<(), handler::LoadErrors> {
	use crate::resources::image::Image;
	use crate::resources::shading::material::{ValueModel, Variant};

	let mut images = Vec::<String>::new();
	for material in materials {
		let variant = context.request::<Variant>(material).await?;
		for variable in &variant.resource().variables {
			if let ValueModel::Image(image) = &variable.value
				&& !images.iter().any(|known| known == image.id().as_ref())
			{
				images.push(image.id().to_string());
			}
		}
	}
	context.bake_dependencies::<Image>(&images, 8).await?;
	Ok(())
}

/// Encodes a square image of `side × side` RGBA texels of 8 bits, rows from the top, with smaller levels and
/// compression, and stores it under `id`. `coverage` is the alpha cutoff whose coverage the smaller levels keep, for
/// an image whose alpha masks.
///
/// The impostor and proxy surface bakes store the layers their bakers drew with it.
pub(crate) async fn store_rgba_image(
	context: handler::BakeContext<'_>,
	id: &str,
	semantic: crate::processing::processors::Semantic,
	gamma: crate::types::Gamma,
	coverage: Option<f32>,
	side: u32,
	texels: Vec<u8>,
) -> Result<(), handler::LoadErrors> {
	use crate::processing::processors::{ImageProcessorSettings, OwnedImageSource, SourceChannels, SourceEncoding};

	let settings = ImageProcessorSettings {
		mips: true,
		compression: true,
		coverage,
		cpu_readable: false,
	};
	let extent = utils::Extent::square(side);
	// Copy straight into the GPU mip generator's mapped upload buffer when available, skipping intermediate
	// encoded-chain zero-fill and copy passes.
	let image = match context
		.image_processor()
		.try_process_direct_rgba8(semantic, gamma, settings, extent, |dst| {
			dst.copy_from_slice(&texels);
			Ok(())
		})
		.await?
	{
		Some(image) => {
			drop(texels);
			image
		}
		None => {
			context
				.image_processor()
				.process_owned_in(
					semantic,
					gamma,
					settings,
					|| {
						Ok(OwnedImageSource {
							extent,
							channels: SourceChannels::RGBA,
							encoding: SourceEncoding::U8,
							data: texels,
						})
					},
					std::alloc::Global,
				)
				.await?
		}
	};
	let (asset, data) = image.into_asset_vec(ResourceId::new(id));
	context.store_owned_vec(asset, data).await.map(drop)
}

/// Stores one generated model and returns the serialized reference used by its parent resource.
pub(crate) async fn store_model<M: crate::Model>(
	context: handler::BakeContext<'_>,
	id: &str,
	model: M,
	data: &[u8],
) -> Result<crate::Link<M>, handler::LoadErrors> {
	context
		.store(crate::ProcessedAsset::new(ResourceId::new(id), model), data)
		.await
		.map(Into::into)
}

/// Stores one generated model by moving an owned payload into resource storage.
pub(crate) async fn store_model_owned<M: crate::Model, T: compio::buf::IoBuf>(
	context: handler::BakeContext<'_>,
	id: &str,
	model: M,
	data: T,
) -> Result<crate::Link<M>, handler::LoadErrors> {
	context
		.store_owned(crate::ProcessedAsset::new(ResourceId::new(id), model), data)
		.await
		.map(Into::into)
}

/// Processes one texture a mesh importer extracted through the shared image processor and stores it as the requested
/// image resource.
///
/// `spec` is the model's BEAD manifest, whose `images` object applies to every image the model contains.
pub(crate) async fn store_imported_image(
	context: handler::BakeContext<'_>,
	id: ResourceId<'_>,
	semantic: Semantic,
	spec: Option<&BEADType>,
	source: ImageSource<'_>,
) -> Result<(), handler::LoadErrors> {
	let gamma = gamma_from_semantic(semantic);
	let settings = image_settings(&context, id, spec, MODEL_IMAGE_SETTINGS_KEY, semantic)?;
	let image = context
		.image_processor()
		.process_in(semantic, gamma, settings, source, context.allocator())
		.await?;
	let (resource, data) = image.into_asset(id);

	context.store(resource, &data).await.map(drop)
}

/// Tells whether `url` names the material or variant a container generates under `base_id`.
///
/// A generated material stores `<base_id>.material` and `<base_id>.variant`, so a material fragment names one of them.
pub(crate) fn names_generated_material(url: ResourceId<'_>, base_id: &str) -> bool {
	url.as_ref()
		.strip_prefix(base_id)
		.is_some_and(|suffix| suffix == ".variant" || suffix == ".material")
}

/// Reports a material fragment that names no generated material of its container, and returns the load error.
pub(crate) fn missing_generated_material(context: handler::BakeContext<'_>, url: ResourceId<'_>) -> handler::LoadErrors {
	let base = url.get_base();
	context.error(format_args!(
		"Material '{}' isn't generated by its container. The most likely cause is an ID without its `.variant` suffix, or a material that no mesh uses or that a BEAD sidecar overrides. Use an ID the container's mesh lists, such as `{}#materials/<name>.variant`; `beld bake --dry-run --format json {}` shows them. See {}.",
		url.as_ref(),
		base.as_ref(),
		base.as_ref(),
		crate::online_docs_url(ASSETS_FRAGMENTS_DOCS_PATH)
	));
	handler::LoadErrors::FailedToProcess
}

/// Reports a fragment request that names no resource its container's bake stores, and returns the load error.
pub(crate) fn missing_fragment(context: handler::BakeContext<'_>, url: ResourceId<'_>) -> handler::LoadErrors {
	let base = url.get_base();
	context.error(format_args!(
		"'{}' isn't a resource its container stores. The most likely cause is a fragment its source doesn't produce. Request one the container lists; `beld bake --dry-run --format json {}` shows them. See {}.",
		url.as_ref(),
		base.as_ref(),
		crate::online_docs_url(ASSETS_FRAGMENTS_DOCS_PATH)
	));
	handler::LoadErrors::FailedToProcess
}

/// Converts authored material names into stable resource-ID path components.
pub(crate) fn sanitize_material_name(name: &str) -> String {
	let sanitized = name
		.chars()
		.map(|character| {
			if character.is_ascii_alphanumeric() || character == '_' || character == '-' {
				character
			} else {
				'_'
			}
		})
		.collect::<String>();

	if sanitized.is_empty() {
		"material".to_string()
	} else {
		sanitized
	}
}

#[cfg(test)]
mod container_default_resource_tests {

	use super::{ContainerDefaultResource, container_default_resource};

	#[test]
	fn bead_default_resource_accepts_mesh_and_animation_but_never_skeleton() {
		for (value, expected) in [
			("mesh", ContainerDefaultResource::Mesh),
			("Animation", ContainerDefaultResource::Animation),
		] {
			let spec = super::parse_json(&format!(r#"{{ "default_resource": "{value}" }}"#)).unwrap();

			assert_eq!(container_default_resource(Some(&spec)), Ok(Some(expected)));
		}

		let skeleton = super::parse_json(r#"{ "default_resource": "skeleton" }"#).unwrap();

		assert!(container_default_resource(Some(&skeleton)).is_err());
	}
}

#[cfg(test)]
mod image_settings_tests {
	use super::parse_image_settings;
	use crate::processing::processors::image::{ImageProcessorSettings, Semantic};

	fn settings(source: &str, semantic: Semantic) -> Result<ImageProcessorSettings, String> {
		parse_image_settings(Some(&super::parse_json(source).unwrap()), "image", semantic)
	}

	#[test]
	fn image_settings_override_only_the_keys_they_name() {
		let albedo = ImageProcessorSettings::for_semantic(Semantic::Albedo);

		assert_eq!(parse_image_settings(None, "image", Semantic::Albedo), Ok(albedo));
		assert_eq!(settings("{ image: {} }", Semantic::Albedo), Ok(albedo));
		assert_eq!(
			settings("{ image: { mips: false } }", Semantic::Albedo),
			Ok(ImageProcessorSettings { mips: false, ..albedo })
		);
		assert_eq!(
			settings("{ image: { compression: true } }", Semantic::Height),
			Ok(ImageProcessorSettings {
				mips: true,
				compression: true,
				coverage: None,
				cpu_readable: false,
			})
		);
		assert_eq!(
			settings("{ image: { cpu_readable: true } }", Semantic::Other),
			Ok(ImageProcessorSettings {
				cpu_readable: true,
				..ImageProcessorSettings::for_semantic(Semantic::Other)
			})
		);

		// Unknown keys and non-boolean values are rejected.
		assert!(settings("{ image: { mipmaps: false } }", Semantic::Albedo).is_err());
		assert!(settings("{ image: { mips: 0 } }", Semantic::Albedo).is_err());
		assert!(settings("{ image: false }", Semantic::Albedo).is_err());
	}

	#[test]
	fn opacity_maps_keep_coverage_unless_their_settings_change_the_cutoff() {
		let coverage = |source: &str, semantic| settings(source, semantic).map(|settings| settings.coverage);

		assert_eq!(coverage("{ image: {} }", Semantic::Opacity), Ok(Some(0.5)));
		assert_eq!(coverage("{ image: {} }", Semantic::Albedo), Ok(None));
		assert_eq!(coverage("{ image: { coverage: 0.3 } }", Semantic::Opacity), Ok(Some(0.3)));
		assert_eq!(coverage("{ image: { coverage: 0.5 } }", Semantic::Albedo), Ok(Some(0.5)));
		assert_eq!(coverage("{ image: { coverage: false } }", Semantic::Opacity), Ok(None));
		for invalid in [
			"{ image: { coverage: true } }",
			"{ image: { coverage: 1.5 } }",
			"{ image: { coverage: -0.1 } }",
		] {
			assert!(coverage(invalid, Semantic::Opacity).is_err(), "{invalid}");
		}
	}
}

#[cfg(test)]
mod mesh_lod_settings_tests {
	use super::mesh_lod_settings;
	use crate::processing::processors::mesh::MeshLodSettings;

	fn settings(source: &str) -> Result<MeshLodSettings, String> {
		mesh_lod_settings(Some(&super::parse_json(source).unwrap()))
	}

	#[test]
	fn bead_lods_default_when_absent_and_override_each_key() {
		assert_eq!(mesh_lod_settings(None), Ok(MeshLodSettings::default()));
		assert_eq!(settings("{ default_resource: 'mesh' }"), Ok(MeshLodSettings::default()));
		assert_eq!(settings("{ lods: {} }"), Ok(MeshLodSettings::default()));

		assert_eq!(
			settings("{ lods: { max_levels: 3, max_error: 0.05, lock_borders: true, preserve_area: false } }"),
			Ok(MeshLodSettings {
				max_levels: 3,
				max_error: 0.05,
				lock_borders: true,
				preserve_area: Some(false),
			})
		);

		// Detail levels can be turned off, and what they can't apply is rejected.
		assert_eq!(
			settings("{ lods: { enabled: false, max_levels: 4 } }").map(|lods| lods.max_levels),
			Ok(1)
		);

		for source in [
			"{ lods: true }",
			"{ lods: { levels: 4 } }",
			"{ lods: { enabled: 1 } }",
			"{ lods: { max_levels: 0 } }",
			"{ lods: { max_levels: 9 } }",
			"{ lods: { max_error: 0 } }",
			"{ lods: { max_error: 1.5 } }",
		] {
			assert!(settings(source).is_err(), "{source} should be rejected");
		}
	}

	#[test]
	fn bead_precision_fills_in_defaults_and_rejects_what_it_does_not_know() {
		let parse = |source: &str| {
			let spec = super::parse_json(source).unwrap();
			super::mesh_settings(Some(&spec), false).map(|settings| settings.precision)
		};
		let default = super::MeshPrecision::default();

		assert_eq!(parse("{}"), Ok(default));
		assert_eq!(parse("{ precision: {} }"), Ok(default));
		assert_eq!(
			parse("{ precision: { position_step: 0.01 } }"),
			Ok(super::MeshPrecision {
				position_step: 0.01,
				..default
			})
		);
		assert_eq!(
			parse("{ precision: { normals: \"full\" } }"),
			Ok(super::MeshPrecision {
				normals: crate::processing::processors::mesh::NormalPrecision::Full,
				..default
			})
		);
		for source in [
			"{ precision: { position_step: 0 } }",
			"{ precision: { position_step: -1 } }",
			"{ precision: { normals: \"half\" } }",
			"{ precision: { tangents: \"full\" } }",
		] {
			let error = parse(source).expect_err(source);
			assert!(error.contains("`precision"), "{error} should name what to fix");
		}
	}

	#[test]
	fn bead_lightmap_uvs_follow_the_bake_and_the_manifest() {
		let parse = |source: &str, built_in| super::mesh_settings(Some(&super::parse_json(source).unwrap()), built_in);
		let resolution = |resolution| {
			Some(super::LightmapUvSettings {
				resolution,
				..super::LightmapUvSettings::default()
			})
		};

		assert_eq!(parse("{}", false).map(|settings| settings.lightmap_uvs), Ok(None));
		assert_eq!(parse("{}", true).map(|settings| settings.lightmap_uvs), Ok(resolution(64)));
		assert_eq!(
			parse("{ lightmap_uvs: { resolution: 256 } }", true).map(|settings| settings.lightmap_uvs),
			Ok(resolution(256))
		);
		assert_eq!(
			parse("{ lightmap_uvs: { enabled: false } }", true).map(|settings| settings.lightmap_uvs),
			Ok(None)
		);
		assert_eq!(
			parse("{ lightmap_uvs: { source: \"texture\" } }", true)
				.map(|settings| settings.lightmap_uvs.map(|uvs| uvs.source)),
			Ok(Some(super::LightmapUvSource::Texture))
		);
		for source in [
			"{ lightmap_uvs: { resolution: 8 } }",
			"{ lightmap_uvs: { size: 64 } }",
			"{ lightmap_uvs: { source: \"second\" } }",
		] {
			assert!(parse(source, true).is_err(), "{source} should be rejected");
		}
	}
}

pub mod mounts;
pub mod storage_backend;

/// The `Asset` struct is one asset a tool offers a person to use, whether or not it was baked yet.
///
/// [`AssetManager::assets`](manager::AssetManager::assets) lists them. Request an unbaked one from the
/// [`ResourceManager`](crate::ResourceManager) next, which bakes it.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct Asset {
	/// The ID that names both the asset's source file and the resource it bakes to.
	pub id: String,
	/// The stored resource's class once baked, or every class the source file can bake to before.
	pub classes: Vec<String>,
	/// Whether the store holds a resource under the ID, even a stale one.
	pub baked: bool,
}

pub use handler::implementations::models::gltf::{
	ModelMaterial, ModelMaterialBinding, ModelNode, ModelParameter, ModelSource, PartProblem,
};
pub use mounts::Mounts;
pub use provenance::{BakeInput, Provenance};
#[cfg(debug_assertions)]
pub use storage_backend::WatchPath;
pub use storage_backend::{AssetSource, AssetStorageBytes, AssetVersion, FileStorageBackend, SourceError, StorageBackend};

use crate::ResourceId;
use crate::r#async::read;
use crate::resource::reader::MappedFileBacking;

/// Generous upper bound on a single source asset file read into memory (4 GiB).
const MAX_SOURCE_ASSET_BYTES: u64 = 4 * 1024 * 1024 * 1024;

/// Loads the exact source file without looking for or parsing an adjacent BEAD sidecar.
///
/// Paths are relative to `base_path`. Request settings separately through [`StorageBackend::load_sidecar`].
pub async fn read_asset_from_source<'a>(
	url: ResourceId<'a>,
	base_path: Option<&'a std::path::Path>,
	allocator: &'a dyn Allocator,
) -> Result<AssetStorageBytes<'a>, SourceError> {
	let Some(base) = url.try_get_base() else {
		return Err(SourceError::Missing);
	};

	// No file can hold a web address.
	if base.as_ref().starts_with("http://") || base.as_ref().starts_with("https://") {
		return Err(SourceError::Missing);
	}

	let base_path = base_path.unwrap_or(std::path::Path::new(""));
	let path = storage_backend::source_path(base_path, base.as_ref()).map_err(|_| SourceError::Unreadable)?;
	// Asset IDs are case-sensitive on every platform, so a case-insensitive file system doesn't read a file whose name
	// only differs in case.
	#[cfg(target_os = "windows")]
	{
		let Some(info) = windows_find_exact_case(base_path, base.as_ref())? else {
			return Err(SourceError::Missing);
		};
		if info.is_reparse_point() {
			ensure_file_symlink_stays_in_root(base_path, &path)?;
		} else if info.is_dir() || info.is_device() || info.size > MAX_SOURCE_ASSET_BYTES {
			return Err(SourceError::Unreadable);
		}
	}
	#[cfg(not(target_os = "windows"))]
	{
		if !path_has_exact_case(base_path, base.as_ref())? {
			return Err(SourceError::Missing);
		}
		ensure_file_symlink_stays_in_root(base_path, &path)?;
	}
	read_asset_bytes(&path, allocator).await
}

/// Rejects a file symbolic link whose target resolves outside `base_path`, while still allowing intentional linked
/// asset directories (such as `byte_engine`).
pub(crate) fn ensure_file_symlink_stays_in_root(base_path: &std::path::Path, path: &std::path::Path) -> Result<(), SourceError> {
	let Ok(link_meta) = std::fs::symlink_metadata(path) else {
		return Ok(());
	};
	if !link_meta.file_type().is_symlink() {
		return Ok(());
	}
	let root = if base_path.as_os_str().is_empty() {
		std::path::Path::new(".")
	} else {
		base_path
	};
	let canonical_root = std::fs::canonicalize(root).map_err(SourceError::from)?;
	let canonical_target = std::fs::canonicalize(path).map_err(SourceError::from)?;
	if !canonical_target.starts_with(&canonical_root) {
		return Err(SourceError::Unreadable);
	}
	Ok(())
}

/// Returns whether every component of `relative`, under `base`, names a directory entry spelled exactly as written.
///
/// Checks every component of `relative` under `base` against its exact on-disk spelling with `FindFirstFileExW`,
/// returning the leaf entry's attributes, byte length, and last-write `FILETIME` when every component exists with the
/// exact spelling, or `None` when any component is absent or differs in case.
///
/// Using `FindFirstFileExW` avoids opening file handles (and the minifilter/antivirus `IRP_MJ_CREATE` overhead and
/// symlink `canonicalize` + `read_dir` fallback that make `std::fs::canonicalize` slow on Windows, especially through
/// directory symlinks such as `byte_engine`).
#[cfg(target_os = "windows")]
pub(crate) fn windows_find_exact_case(
	base: &std::path::Path,
	relative: &str,
) -> std::io::Result<Option<WindowsFileFindInfo>> {
	use std::path::Component;

	// Fast reject: check the full path's leaf component first so missing files (most `.bead` checks) pay one call.
	let relative_path = std::path::Path::new(relative);
	let mut normal_components = smallvec::SmallVec::<[&std::ffi::OsStr; 8]>::new();
	let mut all_normal = true;
	for component in relative_path.components() {
		match component {
			Component::Normal(name) => normal_components.push(name),
			Component::CurDir => {}
			_ => {
				all_normal = false;
				break;
			}
		}
	}

	if all_normal {
		let Some(&leaf_name) = normal_components.last() else {
			return Ok(None);
		};
		let full_path = base.join(relative_path);
		let Some(leaf) = windows_find_component_exact(&full_path, leaf_name)? else {
			return Ok(None);
		};
		// Verify each parent directory component's exact case when nested.
		if normal_components.len() > 1 {
			let mut current = base.to_path_buf();
			for &dir_name in &normal_components[..normal_components.len() - 1] {
				current.push(dir_name);
				if windows_find_component_exact(&current, dir_name)?.is_none() {
					return Ok(None);
				}
			}
		}
		return Ok(Some(leaf));
	}

	let mut current = base.to_path_buf();
	let mut leaf = None;

	for component in relative_path.components() {
		match component {
			Component::Normal(name) => {
				current.push(name);
				let Some(info) = windows_find_component_exact(&current, name)? else {
					return Ok(None);
				};
				leaf = Some(info);
			}
			Component::ParentDir => {
				current.pop();
				leaf = None;
			}
			Component::CurDir => {}
			Component::RootDir | Component::Prefix(_) => {
				current = std::path::PathBuf::from(component.as_os_str());
				leaf = None;
			}
		}
	}

	Ok(leaf)
}

/// The `WindowsFileFindInfo` struct carries the filesystem attributes, size, and write timestamp returned by one
/// `FindFirstFileExW` query for an exact-case path component on Windows.
#[cfg(target_os = "windows")]
#[derive(Clone, Copy, Debug)]
pub(crate) struct WindowsFileFindInfo {
	pub(crate) attributes: u32,
	pub(crate) size: u64,
	pub(crate) modified: Option<(u64, u32)>,
}

#[cfg(target_os = "windows")]
impl WindowsFileFindInfo {
	fn from_find_data(data: &windows::Win32::Storage::FileSystem::WIN32_FIND_DATAW) -> Self {
		let size = (u64::from(data.nFileSizeHigh) << 32) | u64::from(data.nFileSizeLow);
		let modified = filetime_to_unix(data.ftLastWriteTime.dwLowDateTime, data.ftLastWriteTime.dwHighDateTime);
		Self {
			attributes: data.dwFileAttributes,
			size,
			modified,
		}
	}

	pub(crate) fn is_dir(self) -> bool {
		use windows::Win32::Storage::FileSystem::FILE_ATTRIBUTE_DIRECTORY;
		(self.attributes & FILE_ATTRIBUTE_DIRECTORY.0) != 0
	}

	pub(crate) fn is_reparse_point(self) -> bool {
		use windows::Win32::Storage::FileSystem::FILE_ATTRIBUTE_REPARSE_POINT;
		(self.attributes & FILE_ATTRIBUTE_REPARSE_POINT.0) != 0
	}

	pub(crate) fn is_device(self) -> bool {
		use windows::Win32::Storage::FileSystem::FILE_ATTRIBUTE_DEVICE;
		(self.attributes & FILE_ATTRIBUTE_DEVICE.0) != 0
	}
}

/// Returns the UTF-16 entry name slice (before the first NUL) from `WIN32_FIND_DATAW`.
#[cfg(target_os = "windows")]
fn find_data_name(data: &windows::Win32::Storage::FileSystem::WIN32_FIND_DATAW) -> &[u16] {
	let len = data
		.cFileName
		.iter()
		.position(|&ch| ch == 0)
		.unwrap_or(data.cFileName.len());
	&data.cFileName[..len]
}

/// Returns whether a Win32 error code from `FindFirstFileExW` indicates an absent file or directory.
#[cfg(target_os = "windows")]
fn is_windows_not_found(code: u32) -> bool {
	use windows::Win32::Foundation::{ERROR_DIRECTORY, ERROR_FILE_NOT_FOUND, ERROR_PATH_NOT_FOUND};
	code == ERROR_FILE_NOT_FOUND.0 || code == ERROR_PATH_NOT_FOUND.0 || code == ERROR_DIRECTORY.0
}

/// Queries one exact path component via `FindFirstFileExW`, returning `None` if it is missing or spelled in a
/// different case.
#[cfg(target_os = "windows")]
fn windows_find_component_exact(
	path: &std::path::Path,
	expected_name: &std::ffi::OsStr,
) -> std::io::Result<Option<WindowsFileFindInfo>> {
	use std::os::windows::ffi::OsStrExt as _;
	use windows::Win32::Storage::FileSystem::{
		FIND_FIRST_EX_FLAGS, FindClose, FindExInfoBasic, FindExSearchNameMatch, FindFirstFileExW, WIN32_FIND_DATAW,
	};
	use windows::core::PCWSTR;

	// Reject wildcard characters so `FindFirstFileExW` never interprets a literal component as a glob pattern.
	let expected_wide: smallvec::SmallVec<[u16; 64]> = expected_name.encode_wide().collect();
	if expected_wide.iter().any(|&ch| ch == b'*' as u16 || ch == b'?' as u16) {
		return Ok(None);
	}

	let mut wide_path: smallvec::SmallVec<[u16; 260]> = path.as_os_str().encode_wide().collect();
	wide_path.push(0);

	let mut data = WIN32_FIND_DATAW::default();
	// SAFETY: `wide_path` is NUL-terminated for the duration of the call, and `data` is a valid out-parameter.
	let handle = unsafe {
		FindFirstFileExW(
			PCWSTR(wide_path.as_ptr()),
			FindExInfoBasic,
			(&mut data as *mut WIN32_FIND_DATAW).cast(),
			FindExSearchNameMatch,
			None,
			FIND_FIRST_EX_FLAGS(0),
		)
	};
	let handle = match handle {
		Ok(handle) => handle,
		Err(error) => {
			let code = (error.code().0 as u32) & 0xFFFF;
			return if is_windows_not_found(code) {
				Ok(None)
			} else {
				Err(std::io::Error::from_raw_os_error(code as i32))
			};
		}
	};
	// SAFETY: `handle` is a valid search handle returned by `FindFirstFileExW`.
	let _ = unsafe { FindClose(handle) };

	if find_data_name(&data) != expected_wide.as_slice() {
		return Ok(None);
	}

	Ok(Some(WindowsFileFindInfo::from_find_data(&data)))
}

/// Converts a Windows `FILETIME` (100-nanosecond ticks since 1601-01-01 UTC) to `(secs, subsec_nanos)` since
/// `UNIX_EPOCH`, matching `std::fs::Metadata::modified().duration_since(UNIX_EPOCH)`.
#[cfg(target_os = "windows")]
fn filetime_to_unix(low: u32, high: u32) -> Option<(u64, u32)> {
	const WINDOWS_TO_UNIX_TICKS: u64 = 116_444_736_000_000_000;
	const TICKS_PER_SECOND: u64 = 10_000_000;

	let ticks = (u64::from(high) << 32) | u64::from(low);
	let unix_ticks = ticks.checked_sub(WINDOWS_TO_UNIX_TICKS)?;
	Some((unix_ticks / TICKS_PER_SECOND, ((unix_ticks % TICKS_PER_SECOND) * 100) as u32))
}

/// Lists every UTF-8 entry in `directory` with its exact on-disk spelling, attributes, byte length, and last-write
/// timestamp in one `FindFirstFileExW` / `FindNextFileW` scan, returning `Ok(None)` when `directory` does not exist.
///
/// Scanning a directory once lets an epoch's freshness checks verify exact case, missing sidecars, and non-symlink
/// file versions in memory instead of opening the parent directory for every component of every path.
#[cfg(target_os = "windows")]
pub(crate) fn windows_read_dir_entries(
	directory: &std::path::Path,
) -> std::io::Result<Option<utils::hash::HashMap<String, WindowsFileFindInfo>>> {
	use std::os::windows::ffi::OsStrExt as _;
	use windows::Win32::Foundation::ERROR_NO_MORE_FILES;
	use windows::Win32::Storage::FileSystem::{
		FIND_FIRST_EX_LARGE_FETCH, FindClose, FindExInfoBasic, FindExSearchNameMatch, FindFirstFileExW, FindNextFileW,
		WIN32_FIND_DATAW,
	};
	use windows::core::PCWSTR;

	let mut pattern: smallvec::SmallVec<[u16; 260]> = directory.as_os_str().encode_wide().collect();
	if let Some(&last) = pattern.last()
		&& last != b'\\' as u16
		&& last != b'/' as u16
	{
		pattern.push(b'\\' as u16);
	}
	pattern.push(b'*' as u16);
	pattern.push(0);

	let mut data = WIN32_FIND_DATAW::default();
	// SAFETY: `pattern` is NUL-terminated for the duration of the call, and `data` is a valid out-parameter.
	let handle = unsafe {
		FindFirstFileExW(
			PCWSTR(pattern.as_ptr()),
			FindExInfoBasic,
			(&mut data as *mut WIN32_FIND_DATAW).cast(),
			FindExSearchNameMatch,
			None,
			FIND_FIRST_EX_LARGE_FETCH,
		)
	};
	let handle = match handle {
		Ok(handle) => handle,
		Err(error) => {
			let code = (error.code().0 as u32) & 0xFFFF;
			return if is_windows_not_found(code) {
				Ok(None)
			} else {
				Err(std::io::Error::from_raw_os_error(code as i32))
			};
		}
	};

	let mut entries = utils::hash::HashMap::default();
	loop {
		let name_slice = find_data_name(&data);
		let is_dot = name_slice == [b'.' as u16] || name_slice == [b'.' as u16, b'.' as u16];
		if !is_dot
			&& let Ok(name) = String::from_utf16(name_slice)
		{
			entries.insert(name, WindowsFileFindInfo::from_find_data(&data));
		}

		// SAFETY: `handle` is an open search handle from `FindFirstFileExW` and `data` is a valid out-parameter.
		if let Err(error) = unsafe { FindNextFileW(handle, &mut data) } {
			let code = (error.code().0 as u32) & 0xFFFF;
			if code == ERROR_NO_MORE_FILES.0 {
				break;
			}
			// SAFETY: `handle` is an open search handle returned by `FindFirstFileExW`.
			let _ = unsafe { FindClose(handle) };
			return Err(std::io::Error::from_raw_os_error(code as i32));
		}
	}

	// SAFETY: `handle` is an open search handle returned by `FindFirstFileExW`.
	let _ = unsafe { FindClose(handle) };
	Ok(Some(entries))
}

/// Checks every component of `relative` under `base` against its directory's on-disk spelling so asset IDs remain
/// case-sensitive on case-insensitive file systems. Returns `false` when a component doesn't exist, and the error of a
/// directory that exists but can't be listed.
#[cfg(not(target_os = "windows"))]
pub(crate) fn path_has_exact_case(base: &std::path::Path, relative: &str) -> std::io::Result<bool> {
	use std::path::Component;

	let mut directory = base.to_path_buf();
	let mut components = std::path::Path::new(relative).components();

	loop {
		// Canonicalizing a path returns the spelling on disk in one call, instead of listing every directory along it. A
		// path that matches it is spelled exactly. One that goes through a symbolic link doesn't match, so the directory
		// that holds the link is listed below, and the rest of the path tries again from inside the link.
		let rest = components.as_path();
		if rest.components().all(|component| matches!(component, Component::Normal(_))) {
			match std::fs::canonicalize(directory.join(rest)) {
				Ok(canonical) if canonical.ends_with(rest) => return Ok(true),
				Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(false),
				_ => {}
			}
		}

		let Some(component) = components.next() else {
			return Ok(true);
		};
		match component {
			Component::Normal(name) => {
				let listed = if directory.as_os_str().is_empty() {
					std::path::Path::new(".")
				} else {
					&directory
				};
				let mut entries = match std::fs::read_dir(listed) {
					Ok(entries) => entries,
					Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(false),
					Err(error) => return Err(error),
				};
				if !entries.any(|entry| entry.is_ok_and(|entry| entry.file_name() == name)) {
					return Ok(false);
				}
				directory.push(name);
			}
			Component::ParentDir => {
				directory.pop();
			}
			Component::CurDir => {}
			// An absolute ID starts from its own root.
			Component::RootDir | Component::Prefix(_) => directory = std::path::PathBuf::from(component.as_os_str()),
		}
	}
}

/// Maps source bytes when possible, falling back to an allocated asynchronous read.
async fn read_asset_bytes<'a>(
	path: &std::path::Path,
	allocator: &'a dyn Allocator,
) -> Result<AssetStorageBytes<'a>, SourceError> {
	// On Unix, stat before opening so FIFOs, sockets, and device nodes such as `/dev/zero` are rejected without
	// blocking. On Windows, `windows_find_exact_case` already rejected directories and devices before opening.
	#[cfg(not(target_os = "windows"))]
	{
		let metadata = std::fs::metadata(path)?;
		if !metadata.is_file() || metadata.len() > MAX_SOURCE_ASSET_BYTES {
			return Err(SourceError::Unreadable);
		}
	}
	let file = std::fs::File::open(path)?;
	let open_metadata = file.metadata()?;
	if !open_metadata.is_file() || open_metadata.len() > MAX_SOURCE_ASSET_BYTES {
		return Err(SourceError::Unreadable);
	}
	match MappedFileBacking::new(&file) {
		Ok(mapped_file) => Ok(AssetStorageBytes::MappedFile(mapped_file)),
		Err(_) => {
			// Mapping can fail where reading doesn't, such as for an empty file.
			drop(file);
			let source_bytes = read(path).await?;
			if source_bytes.len() as u64 > MAX_SOURCE_ASSET_BYTES {
				return Err(SourceError::Unreadable);
			}

			let mut source_data = Vec::new_in(allocator);
			source_data
				.try_reserve_exact(source_bytes.len())
				.map_err(|_| SourceError::Unreadable)?;

			source_data.extend_from_slice(&source_bytes);

			Ok(AssetStorageBytes::Allocated(source_data.into_boxed_slice()))
		}
	}
}
