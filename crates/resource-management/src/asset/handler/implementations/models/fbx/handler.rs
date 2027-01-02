use super::*;
use crate::asset::{
	AssetStorageBytes,
	handler::implementations::models::{
		gltf::{MeshFile, mesh_file_missing},
		model_holds,
	},
	import::Outline,
};

/// Maps imported FBX skeleton indices into a compatible canonical skeleton by unique node name.
pub(crate) fn canonical_animation_node_map(source: &SkeletonModel, target: &SkeletonModel) -> Result<Vec<u32>, String> {
	let mut target_by_name = std::collections::HashMap::with_capacity(target.nodes.len());
	for (index, node) in target.nodes.iter().enumerate() {
		let Some(name) = node.name.as_deref() else {
			continue;
		};
		target_by_name
			.entry(name)
			.and_modify(|target| *target = None)
			.or_insert(Some(index as u32));
	}

	source
		.nodes
		.iter()
		.enumerate()
		.map(|(source_index, node)| {
			if let Some(name) = node.name.as_deref() {
				return target_by_name.get(name).copied().flatten().ok_or_else(|| {
					format!(
						"Animation skeleton is incompatible. The most likely cause is that source node '{name}' is missing or duplicated in the canonical skeleton."
					)
				});
			}

			target
				.nodes
				.get(source_index)
				.filter(|target| target.name.is_none())
				.map(|_| source_index as u32)
				.ok_or_else(|| {
					format!(
						"Animation skeleton is incompatible. The most likely cause is that unnamed source node {source_index} has no matching canonical node."
					)
				})
		})
		.collect()
}

/// Resolves the canonical animation skeleton and composes source FBX node indices into its node order.
async fn resolve_animation_skeleton(
	context: &BakeContext<'_>,
	spec: Option<&asset::BEADType>,
	imported: ImportedFbxSkeleton,
	base: &str,
) -> Result<(Link<SkeletonModel>, Vec<u32>), LoadErrors> {
	// The sidecar's `skeleton` setting names the canonical skeleton resource its animations target.
	let target_id = spec
		.and_then(|spec| spec.get("skeleton"))
		.map(|value| {
			value.as_str().ok_or_else(|| {
				context
					.error("Invalid animation skeleton. The most likely cause is that `skeleton` is not a resource ID string.");
				LoadErrors::FailedToProcess
			})
		})
		.transpose()?;

	let Some(target_id) = target_id else {
		let skeleton_id = generated_skeleton_id(base);
		let skeleton = store_model::<SkeletonModel>(*context, &skeleton_id, imported.model, &[]).await?;
		return Ok((skeleton, imported.source_to_skeleton));
	};

	let target = context.bake_dependency::<SkeletonModel>(target_id).await?;
	let target_model = context.model(&target).await.inspect_err(|_| {
		context.error(format_args!(
			"Animation skeleton could not be read. The most likely cause is that '{target_id}' contains invalid skeleton metadata. Bake '{target_id}' again."
		));
	})?;
	let source_to_target = canonical_animation_node_map(&imported.model, &target_model).map_err(|error| {
		context.error(error);
		LoadErrors::FailedToProcess
	})?;
	let source_to_skeleton = imported
		.source_to_skeleton
		.into_iter()
		.map(|source| source_to_target[source as usize])
		.collect();
	Ok((target, source_to_skeleton))
}

/// The docs section that specifies authored detail levels.
const AUTHORED_LEVELS_DOCS_PATH: &str = "reference/assets#authored-detail-levels";

/// Parses the files the `lods.authored` pattern of `spec` names as the coarser levels of the model at `base`, finest
/// first, each with the detail level its number gives it. A level without a file is skipped and left for the bake to
/// fill. Returns none when the pattern is unset or doesn't match the model,
/// when detail levels are off, and, with a warning, when the model is skinned or the bake gives it lightmap UVs.
///
/// A mesh `file` that lists its levels takes the pattern's place, and a file it lists has to be there.
async fn load_authored_levels(
	context: BakeContext<'_>,
	file: Option<(ResourceId<'_>, &MeshFile)>,
	spec: Option<&asset::BEADType>,
	base: &str,
	settings: MeshSettings,
	skinned: bool,
) -> Result<Vec<(String, u8, ufbx::SceneRoot)>, LoadErrors> {
	let pattern = asset::authored_level_pattern(spec).map_err(|error| {
		context.error(format_args!(
			"Failed to read the authored detail levels of model asset '{base}': {error}. The most likely cause is a mistyped `lods.authored` pattern in the asset's BEAD file. Write it like \"{{name}}_LOD{{level}}\"."
		));
		LoadErrors::FailedToProcess
	})?;
	let file = file.filter(|(_, file)| !file.levels.is_empty());
	let count = usize::from(settings.lods.max_levels.saturating_sub(1));
	let ids: Vec<Option<String>> = match (file, &pattern) {
		(Some((_, file)), _) => file.levels.iter().take(count).cloned().collect(),
		(None, Some(pattern)) => {
			let ids = pattern.coarser_level_ids(base).into_iter().flatten();
			ids.take(count).map(Some).collect()
		}
		(None, None) => Vec::new(),
	};
	if ids.is_empty() {
		return Ok(Vec::new());
	}
	if skinned || settings.lightmap_uvs.is_some() {
		let reason = if skinned {
			"it has a skeleton"
		} else {
			"the bake gives it lightmap UVs"
		};
		context.warn(format_args!(
			"Model asset '{base}' leaves its authored detail levels out because {reason}, which authored levels don't support. Its levels are generated instead. See {}.",
			crate::online_docs_url(AUTHORED_LEVELS_DOCS_PATH)
		));
		return Ok(Vec::new());
	}
	let mut levels = Vec::new();
	for (level, id) in (1..).zip(ids) {
		let Some(id) = id else { continue };
		let data = match (context.resolve(ResourceId::new(&id)).await, file) {
			(Ok(data), _) => data,
			(Err(error), Some((url, _))) => {
				if error.blames_source() {
					mesh_file_missing(&context, url, ResourceId::new(&id), "levels");
				}
				return Err(error);
			}
			// A missing file is a gap the bake fills. The bake records its absence, so adding it later rebakes the model.
			(Err(_), None) => continue,
		};
		// The scene owns its geometry, so the source bytes drop once it's parsed.
		let scene = load_scene(context, ResourceId::new(&id), &data, false).await?;
		drop(data);
		levels.push((id, level, scene));
	}
	Ok(levels)
}

/// Returns whether `id` names a Wavefront OBJ file.
fn is_obj(id: ResourceId<'_>) -> bool {
	id.get_asset_type().eq_ignore_ascii_case("obj")
}

/// Finds the first Wavefront `mtllib` path in an OBJ file without validating UTF-8 on geometry lines.
///
/// A library name can contain spaces.
pub(crate) fn material_library<'a>(id: ResourceId<'_>, data: &'a [u8]) -> Option<&'a str> {
	if !is_obj(id) {
		return None;
	}
	let data = data.strip_prefix(b"\xEF\xBB\xBF").unwrap_or(data);
	data.split(|&byte| byte == b'\n').find_map(|line| {
		let rest = line.trim_ascii_start().strip_prefix(b"mtllib")?;
		if !rest.first().is_some_and(|byte| matches!(byte, b' ' | b'\t')) {
			return None;
		}
		let path = rest.split(|&byte| byte == b'#').next()?.trim_ascii();
		(!path.is_empty()).then(|| std::str::from_utf8(path).ok()).flatten()
	})
}

/// Resolves an OBJ model's material library through the bake context so edits invalidate the mesh and its resources.
async fn resolve_mtl<'b>(
	context: &'b BakeContext<'_>,
	owner: ResourceId<'_>,
	path: &'b str,
) -> Result<AssetStorageBytes<'b>, LoadErrors> {
	context.resolve(ResourceId::new(path)).await.inspect_err(|error| {
		if error.blames_source() {
			context.error(format_args!(
				"OBJ material library '{path}' could not be loaded for '{}'. The most likely cause is a missing `.mtl` file beside the model. Export the `.mtl` file alongside the `.obj`, or remove the `mtllib` line.",
				owner.as_ref()
			));
		}
	})
}

/// Reads the library through the bake context so edits invalidate the mesh and its generated resources.
async fn load_scene(
	context: BakeContext<'_>,
	id: ResourceId<'_>,
	data: &[u8],
	textures_only: bool,
) -> Result<ufbx::SceneRoot, LoadErrors> {
	let library = material_library(id, data).map(|path| id.resolve_relative(path));
	let mtl = match &library {
		Some(path) => Some(resolve_mtl(&context, id, path).await?),
		None => None,
	};
	load_fbx_scene_with(data, id.as_ref(), textures_only, mtl.as_deref().unwrap_or_default()).map_err(|error| {
		let format = if is_obj(id) { "OBJ" } else { "FBX" };
		context.error(format_args!(
			"Failed to import {format} asset '{}': {error}. Export the model and its materials again.",
			id.as_ref()
		));
		LoadErrors::FailedToProcess
	})
}

/// The `FBXAssetHandler` struct supports FBX scenes and Wavefront OBJ meshes with an optional MTL library.
///
/// Generated materials target the asset manager's
/// [`ProgramGenerator`](crate::shader::program::ProgramGenerator).
#[derive(Default)]
pub struct FBXAssetHandler {
	lightmap_uvs: bool,
}

impl FBXAssetHandler {
	/// Returns this handler set to give every unskinned primitive lightmap UVs when `enabled`, unless the model's BEAD
	/// file sets `lightmap_uvs.enabled` to `false`.
	///
	/// The engine's default bake configuration enables it when the bake builds in baked GI, so lightmaps can bake
	/// the model's meshes.
	pub fn with_lightmap_uvs(mut self, enabled: bool) -> Self {
		self.lightmap_uvs = enabled;
		self
	}

	/// Bakes one texture of a model as its own image resource.
	///
	/// Materials request these as dependencies, so the scene is parsed without geometry or animation data. For Wavefront
	/// OBJ models, all textures come from the referenced MTL library, so only the MTL file is parsed. The texture bakes
	/// with the semantic of the material input that samples it, from [`fbx_image_semantics`]. `spec` is the model's BEAD
	/// manifest, whose `images` object applies to every texture.
	async fn store_texture(
		&self,
		context: BakeContext<'_>,
		url: ResourceId<'_>,
		source_id: ResourceId<'_>,
		spec: Option<&asset::BEADType>,
		data: AssetStorageBytes<'_>,
		texture_index: usize,
	) -> Result<(), LoadErrors> {
		let missing_texture = || {
			context.error(format_args!(
				"Model texture '{}' does not exist. The most likely cause is that the model changed after the material referencing it was baked.",
				url.as_ref()
			));
			LoadErrors::FailedToProcess
		};

		let (scene, owner) = if is_obj(source_id) {
			let library = material_library(source_id, &data).map(|path| source_id.resolve_relative(path));
			// Drop the OBJ source bytes before reading the MTL or decoding and compressing the image.
			drop(data);
			let library = library.ok_or_else(missing_texture)?;
			let mtl = resolve_mtl(&context, source_id, &library).await?;
			let scene = load_fbx_scene_with(&mtl, &library, true, &[]).map_err(|error| {
				context.error(format_args!(
					"Failed to import OBJ material library '{library}': {error}. Export the model and its materials again."
				));
				LoadErrors::FailedToProcess
			})?;
			drop(mtl);
			(scene, Some(library))
		} else {
			let scene = load_scene(context, source_id, &data, true).await?;
			drop(data);
			(scene, None)
		};

		let texture = scene.textures.as_ref().get(texture_index).ok_or_else(missing_texture)?;

		// Map paths in a library are relative to that library.
		let owner = owner.as_deref().map(ResourceId::new).unwrap_or(source_id);
		let (pixels, width, height) = load_fbx_texture_image(context, owner, texture).await?;

		// The surface input that samples the texture picks its semantic; an unsampled texture keeps all of its color.
		let semantic = fbx_image_semantics(&scene)
			.get(texture_index)
			.copied()
			.flatten()
			.unwrap_or(Semantic::Albedo);
		drop(scene);

		let source = ImageSource::new(
			Extent::rectangle(width, height),
			SourceChannels::RGBA,
			SourceEncoding::U8,
			&pixels,
		);

		store_imported_image(context, url, semantic, spec, source).await
	}
}

impl AssetHandler for FBXAssetHandler {
	fn can_handle(&self, r#type: &str) -> bool {
		r#type.eq_ignore_ascii_case("fbx") || r#type.eq_ignore_ascii_case("obj")
	}

	fn imports(&self) -> &'static [&'static str] {
		&["fbx", "obj"]
	}

	fn reads_dependencies(&self, extension: &str) -> bool {
		self.can_handle(extension) || extension.eq_ignore_ascii_case("mtl")
	}

	fn outline(&self, name: ResourceId<'_>, bytes: &[u8]) -> Result<Outline, String> {
		// Everything but the geometry and the keys, which the bake reads.
		let scene = load_fbx_scene_with(bytes, name.as_ref(), true, &[])
			.map_err(|error| format!("{error} The most likely cause is a damaged file. Export it again."))?;
		// An image inside the FBX needs no file, and the bake reads none that no material draws with.
		let mut files: Vec<_> = std::iter::zip(&scene.textures, fbx_image_semantics(&scene))
			.filter(|(texture, semantic)| semantic.is_some() && texture.content.is_empty())
			.filter_map(|(texture, _)| fbx_texture_source_path(texture).map(str::to_string))
			.collect();
		files.extend(material_library(name, bytes).map(str::to_owned));
		Ok(Outline {
			plain: {
				let mut materials: Vec<_> = scene.meshes.iter().flat_map(|mesh| &mesh.materials).collect();
				let mut seen = std::collections::HashSet::new();
				materials.retain(|material| seen.insert(material.element.element_id));
				crate::asset::import::plain(materials.iter().map(|material| {
					// Only the textures its surface draws with count, as in the bake.
					let mut drawn = vec![None; scene.textures.len()];
					if let Ok(material) = fbx_material(Some(material)) {
						material.merge_image_semantics(&mut drawn);
					}
					(Some(&*material.element.name), drawn.iter().any(Option::is_some))
				}))
			},
			holds: model_holds(
				scene.nodes.iter().filter(|node| node.mesh.is_some()).count(),
				scene.anim_stacks.len(),
				scene.textures.iter().filter(|texture| !texture.content.is_empty()).count(),
			),
			files,
		})
	}

	fn classes(&self, extension: &str) -> &'static [&'static str] {
		if extension.eq_ignore_ascii_case("obj") {
			return &["Mesh"];
		}
		// The file's content and its `default_resource` setting decide which.
		&["Mesh", "Animation"]
	}

	fn identity(&self) -> u64 {
		// Lightmap UVs add a vertex stream to every mesh the handler bakes.
		u64::from(self.lightmap_uvs)
	}

	fn ignored_settings(&self) -> &'static [&'static str] {
		ignored_mesh_settings(self.lightmap_uvs)
	}

	async fn bake<'a>(&'a self, context: BakeContext<'a>, url: ResourceId<'a>) -> Result<(), LoadErrors> {
		self.bake_model(context, url, None).await
	}
}

impl FBXAssetHandler {
	/// Bakes the model `url`, or the mesh `file` of that ID, which names the model to read.
	pub(crate) async fn bake_model(
		&self,
		context: BakeContext<'_>,
		url: ResourceId<'_>,
		file: Option<&MeshFile>,
	) -> Result<(), LoadErrors> {
		let allocator = context.allocator();

		// Resolve the container base so animation fragments never become part of the source filename.
		let base = url.get_base();
		let asset_id = ResourceId::new(base.as_ref());
		let source_id = file.map_or(asset_id, |file| ResourceId::new(&file.source));

		let data = context.resolve(source_id).await.inspect_err(|error| {
			if file.is_some() && error.blames_source() {
				mesh_file_missing(&context, asset_id, source_id, "source");
			}
		})?;
		let mut spec = context.load_sidecar(source_id).await?;
		if let Some(file) = file {
			spec = Some(file.settings_over(spec));
		}

		let fragment = url.get_fragment();
		let fragment = fragment.as_ref().map(|fragment| fragment.as_ref());
		let request = ContainerRequest::of(fragment).or_else(|| file.map(|_| ContainerRequest::Mesh));
		// Everything else a model stores stays the source's, except the variants the file's own settings hold.
		let own_variant = request == Some(ContainerRequest::Material) && url.as_ref().ends_with(".variant");
		if file.is_some()
			&& !own_variant
			&& !matches!(
				request,
				Some(ContainerRequest::Mesh | ContainerRequest::Impostor | ContainerRequest::Hull(_))
			) {
			return Err(crate::asset::missing_fragment(context, url));
		}

		// Images parse the scene without geometry or animation data, so they bake before the whole scene loads.
		if let Some(ContainerRequest::Image(fragment)) = request {
			let texture_index =
				fbx_image_fragment_texture_index(fragment).ok_or_else(|| crate::asset::missing_fragment(context, url))?;
			return self
				.store_texture(context, url, source_id, spec.as_ref(), data, texture_index)
				.await;
		}

		let scene = load_scene(context, source_id, &data, false).await?;
		// The scene owns its parsed data, so release the source buffer before mesh processing and material baking.
		drop(data);

		// An unfragmented request bakes the container's default resource, and its diagnostics say so.
		let default_clip = fragment.is_none();
		let request = match request {
			Some(request) => request,
			None => ContainerRequest::unfragmented(
				&context,
				url,
				spec.as_ref(),
				!scene.meshes.is_empty(),
				scene.anim_stacks.len(),
				if is_obj(source_id) { "OBJ" } else { "FBX" },
				"animation stacks",
			)?,
		};

		if let ContainerRequest::Hull(set) = request {
			return store_fbx_hull(context, url, spec.as_ref(), &scene, set).await;
		}

		// A material fragment bakes that one generated material, its shader, and the images it samples, without the mesh.
		if request == ContainerRequest::Material {
			// A source variant can inherit the container graph. Only a variant request follows its binding.
			let binding = spec.as_ref().filter(|_| !url.as_ref().ends_with(".material"));
			let key = generated_material_key_for_id(&scene, binding, url, allocator)
				.ok_or_else(|| missing_generated_material(context, url))?;
			let name = fbx_material_for_key(&scene, key).1;
			if file.is_some()
				&& !matches!(
					fbx_material_binding(binding, source_id, name),
					Ok(Some(MaterialBinding::Inline(_)))
				) {
				return Err(crate::asset::missing_fragment(context, url));
			}

			return resolve_fbx_materials(context, binding, source_id, asset_id, &scene, &[key])
				.await
				.map(drop);
		}

		if let ContainerRequest::Skeleton | ContainerRequest::Animation(_) = request {
			let mut imported_skeleton = import_fbx_skeleton(&scene).map_err(|error| {
				let skeleton = if default_clip { "animation skeleton" } else { "skeleton" };
				context.error(format_args!("Failed to import FBX {skeleton} '{}': {error}", url.as_ref()));

				LoadErrors::FailedToProcess
			})?;

			declare_root_bone(&context, spec.as_ref(), &mut imported_skeleton.model)?;

			let ContainerRequest::Animation(fragment) = request else {
				return context
					.store(ProcessedAsset::new(url, imported_skeleton.model), &[])
					.await
					.map(drop);
			};

			let (skeleton, source_to_skeleton) =
				resolve_animation_skeleton(&context, spec.as_ref(), imported_skeleton, source_id.as_ref()).await?;

			let mut animation = import_fbx_animation(&scene, fragment, skeleton, &source_to_skeleton).map_err(|error| {
				let animation = if default_clip {
					"default FBX animation"
				} else {
					"FBX animation"
				};
				context.error(format_args!("Failed to import {animation} '{}': {error}", url.as_ref()));

				LoadErrors::FailedToProcess
			})?;
			declare_clip_events(&context, spec.as_ref(), scene.anim_stacks.len(), &mut animation)?;
			// A clip that targets another file's skeleton measures that skeleton's root bone.
			// Read as stored, so the clip measures the root bone a post-process may have set on the skeleton.
			let skeleton = context.model(&animation.skeleton).await.inspect_err(|_| {
				context.error(format_args!(
					"Animation skeleton '{}' could not be read. The most likely cause is a skeleton that failed to bake. Bake it again.",
					animation.skeleton.id().as_str()
				));
			})?;
			animation.measure_root_displacement(&skeleton);

			return context.store(ProcessedAsset::new(url, animation), &[]).await.map(drop);
		}

		let imported_skeleton = (scene.meshes.iter().any(|mesh| !mesh.skin_deformers.is_empty())
			|| !scene.anim_stacks.is_empty())
		.then(|| import_fbx_skeleton(&scene))
		.transpose()
		.map_err(|error| {
			context.error(format_args!("Failed to import FBX skeleton '{}': {error}", url.as_ref()));

			LoadErrors::FailedToProcess
		})?;

		let (skeleton, source_to_skeleton) = if let Some(mut imported) = imported_skeleton {
			declare_root_bone(&context, spec.as_ref(), &mut imported.model)?;
			let skeleton_id = generated_skeleton_id(source_id.as_ref());

			(
				Some(store_model::<SkeletonModel>(context, &skeleton_id, imported.model, &[]).await?),
				imported.source_to_skeleton,
			)
		} else {
			(None, Vec::new())
		};

		// Geometry doesn't depend on material contents, so it is processed while the material textures and shaders
		// bake on the worker pool, and the resolved materials are attached when the mesh is committed.
		let (settings, impostor) = mesh_settings(spec.as_ref(), self.lightmap_uvs)
			.and_then(|settings| Ok((settings, impostor_settings(spec.as_ref())?)))
			.map_err(|error| {
				context.error(format_args!(
					"Failed to read model mesh settings '{}': {error}. The most likely cause is a mistyped `lods`, `lightmap_uvs`, or `impostor` object in the asset's BEAD file.",
					url.as_ref()
				));
				LoadErrors::FailedToProcess
			})?;
		// An impostor bakes with its mesh, which is stored under the asset's own ID.
		let url = if request == ContainerRequest::Impostor {
			asset_id
		} else {
			url
		};
		let level_scenes = load_authored_levels(
			context,
			file.map(|file| (asset_id, file)),
			spec.as_ref(),
			source_id.as_ref(),
			settings,
			skeleton.is_some(),
		)
		.await?;
		let levels: Vec<FbxLevelScene> = level_scenes
			.iter()
			.map(|(id, level, scene)| FbxLevelScene {
				id: id.as_str(),
				level: *level,
				scene,
			})
			.collect();
		// A level file that uses other materials starts a stage: primitives of its own, which take over from the
		// model's. Each stage's scene is followed by the level files up to the next stage's.
		let starts = authored_stage_starts(&scene, &levels).map_err(|error| {
			context.error(format_args!(
				"Failed to read the authored detail levels of model mesh '{}': {error}",
				url.as_ref()
			));
			LoadErrors::FailedToProcess
		})?;
		let stage_scenes = fbx_stage_scenes(source_id.as_ref(), &scene, &levels, &starts);
		let stage_keys: Vec<_> = stage_scenes
			.iter()
			.map(|stage| used_material_keys(stage.scene, allocator))
			.collect();
		let stages = fbx_stages(&stage_scenes, &levels, &starts, &stage_keys);
		let mut level_notes = FbxAuthoredLevelNotes::default();
		let mut culled_polygons = FbxCulledPolygonCounts::default();
		let (materials, mesh) = std::future::join!(
			async {
				// Every stage's materials, in stage order, which is the order the primitives' slots follow.
				let mut materials = Vec::new();
				for stage in &stages {
					materials.extend(
						resolve_fbx_materials(context, spec.as_ref(), source_id, asset_id, stage.scene, stage.material_keys)
							.await?,
					);
				}
				Ok::<_, LoadErrors>(materials)
			},
			async {
				import_fbx_mesh_session(
					&stages,
					skeleton,
					&source_to_skeleton,
					allocator,
					&mut culled_polygons,
					settings,
					&mut level_notes,
				)
			},
		)
		.await;

		culled_polygons.trace(context);
		for warning in &level_notes.warnings {
			context.warn(format_args!(
				"Model asset '{}': {warning} See {}.",
				url.as_ref(),
				crate::online_docs_url(AUTHORED_LEVELS_DOCS_PATH)
			));
		}
		for note in &level_notes.info {
			context.info(format_args!("Model asset '{}': {note}", url.as_ref()));
		}

		let mesh = mesh.map_err(|error| {
			context.error(format_args!("Failed to process model mesh '{}': {error}", url.as_ref()));
			LoadErrors::FailedToProcess
		})?;
		let materials = materials?;

		commit_model_mesh(context, url, impostor, mesh, &materials).await
	}
}
