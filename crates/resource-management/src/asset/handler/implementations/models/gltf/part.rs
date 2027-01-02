use super::*;

/// The reference page of mesh files, relative to the documentation site.
const MESH_FILES_DOCS_PATH: &str = "reference/assets/mesh-parts";

/// The asset type of a mesh file, which makes a mesh of one node of a glTF or of an FBX with its detail levels.
pub const MESH_FILE_ASSET_TYPE: &str = "mesh.bead";

/// The source settings a mesh file may replace. The others, such as `images`, belong to the source, whose images every
/// mesh made of it shares.
const MESH_FILE_SETTINGS: [&str; 5] = ["lods", "precision", "lightmap_uvs", "impostor", "hulls"];

/// The `MeshFile` struct tells a bake what a `.mesh.bead` asset makes its mesh of: one node of a glTF, which is a mesh
/// part, or an FBX with the files of its coarser detail levels.
pub(crate) struct MeshFile {
	/// The model's asset ID.
	pub(crate) source: String,
	/// The name of the glTF node the mesh is made of, with everything under it. `None` for a whole FBX.
	pub(crate) node: Option<String>,
	/// The asset ID of the FBX that holds each coarser detail level, from level 1, or `None` for one the bake fills.
	pub(crate) levels: Vec<Option<String>>,
	/// The settings the file replaces, to merge over the source's.
	pub(crate) settings: serde_json::Value,
}

impl MeshFile {
	/// Reads the mesh file `id` from its bytes. The error is the likely cause, for the caller's message.
	pub(crate) fn parse(id: ResourceId<'_>, manifest: &[u8]) -> Result<Self, String> {
		let text = std::str::from_utf8(manifest).map_err(|_| "a file that isn't UTF-8 text".to_string())?;
		let fields = json5::from_str(text).map_err(|error| format!("a JSON5 mistake: {error}"))?;
		Self::from_fields(id, fields)
	}

	/// Reads the mesh file `id` from the `fields` of its file, as [`Self::parse`] does.
	pub(crate) fn from_fields(
		id: ResourceId<'_>,
		mut fields: serde_json::Map<String, serde_json::Value>,
	) -> Result<Self, String> {
		fields.remove("$schema");

		let name = |fields: &mut serde_json::Map<String, serde_json::Value>, field: &str| match fields.remove(field) {
			Some(serde_json::Value::String(name)) if !name.is_empty() => Ok(name),
			_ => Err(format!("a missing or empty `{field}`")),
		};
		let source = id.resolve_relative(&name(&mut fields, "source")?);
		let fbx = is_fbx(&source);
		if !fbx && !matches!(ResourceId::new(&source).get_asset_type(), "gltf" | "glb") {
			return Err(format!("a `source`, '{source}', that isn't a `.gltf`, `.glb`, or `.fbx` file"));
		}
		let node = if fbx { None } else { Some(name(&mut fields, "node")?) };
		let levels = match fields.remove("levels").filter(|_| fbx) {
			None => Vec::new(),
			Some(levels) => <Vec<Option<String>> as serde::Deserialize>::deserialize(levels)
				.ok()
				.filter(|levels| levels.iter().flatten().all(|level| is_fbx(level)))
				.ok_or("a `levels` that isn't an array of `.fbx` paths and `null`s")?
				.into_iter()
				.map(|level| level.map(|level| id.resolve_relative(&level)))
				.collect(),
		};
		// The parts of a glTF share its materials. An FBX has one mesh file, which can bind them itself.
		let known = |key: &str| MESH_FILE_SETTINGS.contains(&key) || (fbx && key == "asset");
		if let Some(unknown) = fields.keys().find(|key| !known(key)) {
			return Err(format!(
				"the key `{unknown}`, which a mesh file of '{source}' can't set; what isn't its own is set on its source"
			));
		}

		Ok(Self {
			source,
			node,
			levels,
			settings: serde_json::Value::Object(fields),
		})
	}

	/// Merges the file's settings over those of its source.
	pub(crate) fn settings_over(&self, source: Option<serde_json::Value>) -> serde_json::Value {
		match source {
			Some(source) => crate::asset::storage_backend::merge_bead(source, self.settings.clone()),
			None => self.settings.clone(),
		}
	}

	/// The files that are only part of this mesh, by their asset IDs: an FBX with its detail levels. A glTF is a mesh of
	/// its own too, so a part has none.
	pub(crate) fn into_parts(self) -> impl Iterator<Item = String> {
		let source = self.node.is_none().then_some(self.source);
		source.into_iter().chain(self.levels.into_iter().flatten())
	}
}

/// Whether `id` names an FBX.
fn is_fbx(id: &str) -> bool {
	ResourceId::new(id).get_asset_type().eq_ignore_ascii_case("fbx")
}

/// Logs why the mesh file `url` can't bake and returns the error the bake fails with. `problem` holds the statement's
/// detail, the likely cause, and the suggestion.
pub(crate) fn mesh_file_error(context: &BakeContext<'_>, url: ResourceId<'_>, problem: impl std::fmt::Display) -> LoadErrors {
	context.error(format_args!(
		"Mesh file '{}' can't bake: {problem} See {}.",
		url.as_ref(),
		crate::online_docs_url(MESH_FILES_DOCS_PATH)
	));
	LoadErrors::FailedToProcess
}

/// Logs that the mesh file `url` can't bake because the `model` its `field` names can't be read.
pub(crate) fn mesh_file_missing(context: &BakeContext<'_>, url: ResourceId<'_>, model: ResourceId<'_>, field: &str) {
	mesh_file_error(
		context,
		url,
		format_args!(
			"its model '{}' can't be read. The most likely cause is a model that was moved, renamed, or deleted. Set `{field}` to the model's path from the mesh file's folder.",
			model.as_ref()
		),
	);
}

/// The `PartProblem` enum says why a node of a model can't be a mesh part, as [`ModelNode::problem`] reports it.
///
/// Its text is the problem, its likely cause, and what to do.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum PartProblem {
	/// No node has the name.
	Missing,
	/// The node has no name to refer to it by.
	Unnamed,
	/// This many nodes share the name.
	Repeated(usize),
	/// The node or one under it is skinned.
	Skinned,
	/// Neither the node nor one under it draws anything.
	Empty,
	/// The model isn't a glTF, which is the only format parts are made of.
	Format,
}

impl std::fmt::Display for PartProblem {
	fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
		match self {
			Self::Missing => formatter.write_str(
				"no node has the name. The most likely cause is a node that was renamed or deleted in the modeling tool. Set `node` to a name the model has.",
			),
			Self::Unnamed => formatter.write_str(
				"the node has no name. The most likely cause is an exporter that leaves names out. Name the node in the modeling tool, then export the model again.",
			),
			Self::Repeated(count) => write!(
				formatter,
				"{count} nodes share the name. The most likely cause is an exporter that doesn't keep names unique. Give the node a name of its own in the modeling tool, then export the model again."
			),
			Self::Skinned => formatter.write_str(
				"the node or one under it is skinned. The most likely cause is a character or cloth that an armature deforms, and a part is a rigid mesh. Use the whole model, or remove the skin in the modeling tool.",
			),
			Self::Empty => formatter.write_str(
				"the node has no mesh to draw. The most likely cause is an empty, a light, a camera, or a hull node. Pick a node that holds a mesh or has one under it.",
			),
			Self::Format => formatter.write_str(
				"the model isn't a glTF. The most likely cause is an FBX, which parts can't be made of. Export the model as `.glb`.",
			),
		}
	}
}

/// Returns the one node named `name` followed by everything under it, or why it can't be a part.
pub(crate) fn part_nodes<'a>(gltf: &'a gltf::Gltf, name: &str) -> Result<Vec<gltf::Node<'a>>, PartProblem> {
	if name.is_empty() {
		return Err(PartProblem::Unnamed);
	}
	let mut named = gltf.nodes().filter(|node| node.name() == Some(name));
	let root = named.next().ok_or(PartProblem::Missing)?;
	let others = named.count();
	if others > 0 {
		return Err(PartProblem::Repeated(others + 1));
	}

	let mut nodes = Vec::new();
	append_gltf_node_subtree(root, &mut nodes);
	if nodes.iter().any(|node| node.skin().is_some()) {
		return Err(PartProblem::Skinned);
	}
	if !nodes.iter().any(|node| node.mesh().is_some() && gltf_hull_set(node).is_none()) {
		return Err(PartProblem::Empty);
	}
	Ok(nodes)
}

/// The `GltfSelection` struct lets a whole model and one of its parts bake the same way: it holds the nodes a mesh is
/// made of and where their geometry goes.
pub(crate) struct GltfSelection<'a> {
	/// The selected nodes, hull nodes included, each before its children.
	pub(crate) nodes: Vec<gltf::Node<'a>>,
	/// Takes the file's space to the mesh's.
	pub(crate) to_mesh: math::Matrix,
}

impl<'a> GltfSelection<'a> {
	/// Selects every node of every scene, which is what a model bakes.
	pub(crate) fn scenes(gltf: &'a gltf::Gltf) -> Self {
		let mut nodes = Vec::with_capacity(gltf.nodes().len());
		for scene in gltf.scenes() {
			for node in scene.nodes() {
				append_gltf_node_subtree(node, &mut nodes);
			}
		}
		Self {
			nodes,
			to_mesh: handedness_matrix(),
		}
	}

	/// Selects the one node named `name` and everything under it, moved so that node's origin is the mesh's origin.
	///
	/// The node keeps the rotation and scale it has in the file.
	pub(crate) fn part(gltf: &'a gltf::Gltf, graph: &GltfNodeGraph, name: &str) -> Result<Self, PartProblem> {
		let nodes = part_nodes(gltf, name)?;
		let origin = graph.source_global_transforms[nodes[0].index()];

		Ok(Self {
			nodes,
			to_mesh: handedness_matrix()
				* math::Matrix::from_translation(Vec3::new(-origin[(0, 3)], -origin[(1, 3)], -origin[(2, 3)])),
		})
	}
}

/// Returns the variants a part draws with: the ones its model `source_id` uses for `materials`, in the order given.
///
/// Every part and the model link the same resources, so a kit's textures bake and load once.
pub(crate) async fn bake_part_materials(
	context: BakeContext<'_>,
	spec: Option<&serde_json::Value>,
	source_id: ResourceId<'_>,
	materials: &[gltf::Material<'_>],
) -> Result<Vec<Link<VariantModel>>, LoadErrors> {
	/// Bounds the material bakes one part waits for at a time.
	const CONCURRENCY: usize = 8;

	let variants = materials
		.iter()
		.map(|material| {
			let base_id = generated_material_base_id(source_id, material);
			// A variant the sidecar names is a file of its own. Any other one belongs to the model, whose bake also
			// reports a binding it can't read.
			match gltf_material_binding(spec, source_id, material, &base_id) {
				Ok(Some(MaterialBinding::Asset(id))) => id,
				_ => format!("{base_id}.variant"),
			}
		})
		.collect::<Vec<_>>();

	context.bake_dependencies(&variants, CONCURRENCY).await
}
