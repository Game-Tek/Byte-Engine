use super::*;
use crate::asset::{MODEL_IMAGE_SETTINGS_KEY, SourceError, StorageBackend, storage_backend::merge_bead};

/// The `ModelSource` struct shows a tool what a glTF or FBX holds and how it bakes, without baking it.
///
/// Read one with [`AssetManager::model`](crate::asset::manager::AssetManager::model). To make a mesh of one of its
/// [`nodes`](Self::nodes), write a `.mesh.bead` file that names it; to change a setting, call
/// [`AssetManager::set_settings`](crate::asset::manager::AssetManager::set_settings).
#[derive(Clone, Debug, PartialEq, serde::Serialize)]
pub struct ModelSource {
	/// The node a mesh part is made of, or `None` for a whole model. A part lists no nodes, materials, or clips, which
	/// are its model's.
	pub part: Option<String>,
	/// The nodes of the model's scenes, each before its children, without hull nodes.
	pub nodes: Vec<ModelNode>,
	/// The materials the model's meshes use.
	pub materials: Vec<ModelMaterial>,
	/// The name of each clip, empty for one without a name.
	pub clips: Vec<String>,
	/// Whether the model has a skeleton worth naming a root bone of: a skin or a clip.
	pub skeletal: bool,
	/// The hull sets the model's hull nodes author, each once, sorted.
	pub hulls: Vec<String>,
	/// The settings in effect, with the default of every key that has one. `impostor` is `null` without one, and a
	/// `null` key is decided per image or per material.
	pub settings: serde_json::Value,
	/// The settings the asset's own file holds, or `None` when it has none. The rest of [`settings`](Self::settings)
	/// comes from directory defaults and the engine.
	pub own: Option<serde_json::Value>,
	/// The settings its bake [ignores](crate::asset::handler::AssetHandler::ignored_settings), which a tool leaves out.
	pub ignored: &'static [&'static str],
}

/// The `ModelNode` struct is one node of a [`ModelSource`], as a tool lists it to pick parts from.
#[derive(Clone, Debug, PartialEq, serde::Serialize)]
pub struct ModelNode {
	/// The node's name, empty for one without a name.
	pub name: String,
	/// How many listed nodes it lies under.
	pub depth: u32,
	/// The triangles the node draws, with everything under it.
	pub triangles: usize,
	/// Why the node can't be a mesh part, or `None` when it can.
	pub problem: Option<PartProblem>,
}

/// The `ModelMaterial` struct is one material of a [`ModelSource`], with what its model's settings draw it with.
#[derive(Clone, Debug, PartialEq, serde::Serialize)]
pub struct ModelMaterial {
	/// The material binding key, including a generated name for an unnamed material.
	pub name: Option<String>,
	/// Where its variant comes from.
	pub binding: ModelMaterialBinding,
}

/// The `ModelMaterialBinding` enum says where a model material's variant comes from.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelMaterialBinding {
	/// The model's own material, which the bake generates.
	Generated,
	/// The `.bema` variant with this ID.
	Variant(String),
	/// A variant written in the settings, or a binding the bake can't read.
	Inline,
}

impl From<Result<Option<MaterialBinding>, String>> for ModelMaterialBinding {
	fn from(binding: Result<Option<MaterialBinding>, String>) -> Self {
		match binding {
			Ok(None) => Self::Generated,
			Ok(Some(MaterialBinding::Asset(id))) => Self::Variant(id),
			Ok(Some(MaterialBinding::Inline(_))) | Err(_) => Self::Inline,
		}
	}
}

/// Reads the settings the model or part `id` bakes with, given the settings its `own` file holds, and the ID of the
/// model it reads. The error is a whole message.
pub(crate) async fn load_model_settings(
	backend: &dyn StorageBackend,
	id: ResourceId<'_>,
	own: Option<&serde_json::Value>,
) -> Result<(String, Option<MeshPart>, serde_json::Value), String> {
	let unreadable = |error: SourceError, of: &str| {
		error.describe(of, || {
			format!(
				"The settings of model '{of}' could not be read. The most likely cause is a BEAD file beside it, or above it, that isn't valid JSON5. Fix the file the bake log names."
			)
		})
	};
	let layered = |base: Option<serde_json::Value>, layer: Option<serde_json::Value>| match (base, layer) {
		(Some(base), Some(layer)) => merge_bead(base, layer),
		(base, layer) => layer
			.or(base)
			.unwrap_or_else(|| serde_json::Value::Object(serde_json::Map::new())),
	};

	if id.get_asset_type().eq_ignore_ascii_case(MESH_PART_ASSET_TYPE) {
		let part = own
			.and_then(serde_json::Value::as_object)
			.ok_or_else(|| "a missing file, or one that isn't an object".to_string())
			.and_then(|fields| MeshPart::from_fields(id, fields.clone()))
			.map_err(|cause| {
				format!(
					"Mesh part '{}' is invalid. The most likely cause is {cause}. Fix the field.",
					id.as_ref()
				)
			})?;
		let model = backend
			.load_sidecar(ResourceId::new(&part.source))
			.await
			.map_err(|error| unreadable(error, &part.source))?;
		let settings = layered(model, Some(part.settings.clone()));
		return Ok((part.source.clone(), Some(part), settings));
	}

	let defaults = backend
		.load_directory_settings(id)
		.await
		.map_err(|error| unreadable(error, id.as_ref()))?;
	Ok((id.as_ref().to_string(), None, layered(defaults, own.cloned())))
}

/// Describes the glTF, FBX, or mesh part `id`, whose own settings file holds `own` and whose bake ignores the settings
/// `ignored`. The error is a whole message.
pub(crate) async fn describe_model(
	backend: &dyn StorageBackend,
	id: ResourceId<'_>,
	own: Option<serde_json::Value>,
	ignored: &'static [&'static str],
	variants: Option<&mut Vec<crate::asset::import::TextureVariant>>,
) -> Result<ModelSource, String> {
	let (source, part, settings) = load_model_settings(backend, id, own.as_ref()).await?;
	let source_id = ResourceId::new(&source);
	let gltf = match source_id.get_asset_type() {
		"gltf" | "glb" => true,
		"fbx" | "obj" => false,
		_ => {
			return Err(format!(
				"'{source}' can't be described. The most likely cause is a model in another format. Pass the ID of a `.gltf`, `.glb`, `.fbx`, or `.obj` file, or of a mesh part."
			));
		}
	};
	let settings_in_effect = merge_bead(
		default_settings(settings.get("impostor").is_some_and(|impostor| !impostor.is_null())),
		settings.clone(),
	);
	let mut described = ModelSource {
		part: part.map(|part| part.node),
		nodes: Vec::new(),
		materials: Vec::new(),
		clips: Vec::new(),
		skeletal: false,
		hulls: Vec::new(),
		settings: settings_in_effect,
		own,
		ignored,
	};
	if described.part.is_some() {
		return Ok(described);
	}

	let damaged = || {
		format!(
			"Model '{source}' could not be read. The most likely cause is a damaged or truncated export. Export the model again."
		)
	};
	let data = backend
		.resolve(source_id, &std::alloc::Global)
		.await
		.map_err(|error| error.describe(&source, damaged))?;
	if gltf {
		describe_gltf(source_id, &data, &settings, &mut described, variants)?;
	} else {
		use super::super::fbx;
		// An OBJ stores its texture assignments in a separate material library.
		let library = fbx::material_library(source_id, &data).map(|path| source_id.resolve_relative(path));
		let mtl = match library.as_deref() {
			Some(path) => Some(backend.resolve(ResourceId::new(path), &std::alloc::Global).await.map_err(|error| {
				error.describe(path, || format!("The material library '{path}' could not be read. The OBJ file may name a missing library. Export the model with its MTL file."))
			})?),
			None => None,
		};
		fbx::describe_fbx(source_id, &data, mtl.as_deref().unwrap_or_default(), &settings, &mut described, variants)
			.ok_or_else(damaged)?;
	}
	Ok(described)
}

/// Fills `described` with what the glTF `source_id`, whose file holds `data`, holds, given the `settings` that bind its
/// materials. The error is a whole message.
fn describe_gltf(
	source_id: ResourceId<'_>,
	data: &[u8],
	settings: &serde_json::Value,
	described: &mut ModelSource,
	mut variants: Option<&mut Vec<crate::asset::import::TextureVariant>>,
) -> Result<(), String> {
	let (gltf, _) = parse_gltf(source_id, data)
		.map_err(|problem| format!("Model '{}' could not be read. {problem}", source_id.as_ref()))?;
	described.nodes.reserve(gltf.nodes().len());
	for node in gltf.scenes().flat_map(|scene| scene.nodes()) {
		describe_node(&gltf, node, 0, &mut described.nodes);
	}
	let used = render_nodes(&gltf)
		.filter_map(|node| node.mesh())
		.flat_map(|mesh| mesh.primitives())
		.map(|primitive| primitive.material());
	let semantics = variants.as_ref().map(|_| gltf_image_semantics(&gltf)).unwrap_or_default();
	described.materials = unique_gltf_materials(used)
		.0
		.iter()
		.map(|material| {
			let base_id = generated_material_base_id(source_id, material);
			let binding = gltf_material_binding(Some(settings), source_id, material, &base_id).into();
			let name = material.name().unwrap_or_else(|| base_id.rsplit('/').next().unwrap());
			if let Some(variants) = variants.as_deref_mut()
				&& binding == ModelMaterialBinding::Generated
				&& let Ok(imported) = generated_gltf_material(material, &semantics)
				&& !imported.images.is_empty()
			{
				variants.push(crate::asset::import::TextureVariant {
					key: name.to_owned(),
					parent: format!("{base_id}.material"),
					images: imported
						.images
						.into_iter()
						.map(|(name, i)| {
							let image = gltf.images().nth(i as usize);
							(name, generated_gltf_image_id(source_id, i, image.and_then(|image| image.name())))
						})
						.collect(),
				});
			}
			ModelMaterial {
				name: Some(name.to_owned()),
				binding,
			}
		})
		.collect();
	for node in gltf.nodes() {
		described.hulls.extend(gltf_hull_set(&node).map(str::to_string));
	}
	dedup(&mut described.hulls);
	described.clips = gltf
		.animations()
		.map(|clip| clip.name().unwrap_or_default().to_string())
		.collect();
	described.skeletal = gltf.skins().next().is_some() || !described.clips.is_empty();
	Ok(())
}

/// Sorts the names of hull sets and keeps each once.
pub(crate) fn dedup(sets: &mut Vec<String>) {
	sets.sort_unstable();
	sets.dedup();
}

/// Appends `node` and everything under it to `nodes`, and returns the triangles they draw. A hull node isn't listed, and
/// its children take its place.
fn describe_node<'a>(gltf: &'a gltf::Gltf, node: gltf::Node<'a>, depth: u32, nodes: &mut Vec<ModelNode>) -> usize {
	let listed = gltf_hull_set(&node).is_none();
	let index = nodes.len();
	let mut triangles = 0;
	if listed {
		triangles += node.mesh().map_or(0, |mesh| mesh.primitives().map(|primitive| triangle_count(&primitive)).sum());
		nodes.push(ModelNode {
			name: node.name().unwrap_or_default().to_string(),
			depth,
			triangles: 0,
			problem: part_nodes(gltf, node.name().unwrap_or_default()).err(),
		});
	}
	for child in node.children() {
		triangles += describe_node(gltf, child, depth + u32::from(listed), nodes);
	}
	if listed {
		nodes[index].triangles = triangles;
	}
	triangles
}

/// Returns how many triangles `primitive` holds, from the size of its accessors.
fn triangle_count(primitive: &gltf::Primitive<'_>) -> usize {
	primitive
		.indices()
		.or_else(|| primitive.get(&gltf::Semantic::Positions))
		.map_or(0, |accessor| accessor.count() / 3)
}

/// Returns every setting a model has when nothing sets any, with those of an impostor for a model that has an `impostor`.
fn default_settings(impostor: bool) -> serde_json::Value {
	let mut settings = crate::asset::default_mesh_settings();
	settings[MODEL_IMAGE_SETTINGS_KEY] =
		serde_json::json!({ "mips": null, "compression": null, "coverage": null, "cpu_readable": null });
	if !impostor {
		settings["impostor"] = serde_json::Value::Null;
	}
	settings["hulls"] = serde_json::json!({});
	settings
}
