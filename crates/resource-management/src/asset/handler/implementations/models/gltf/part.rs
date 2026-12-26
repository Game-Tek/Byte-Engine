use super::*;

/// The reference page of mesh part assets, relative to the documentation site.
const MESH_PARTS_DOCS_PATH: &str = "reference/assets/mesh-parts";

/// The asset type of a mesh part: a file that names one node of a model.
pub const MESH_PART_ASSET_TYPE: &str = "mesh.bead";

/// The model settings a part may replace. The others, such as `asset` and `images`, belong to the model, whose
/// materials and images every part shares.
const PART_SETTINGS: [&str; 5] = ["lods", "precision", "lightmap_uvs", "impostor", "hulls"];

/// The `MeshPart` struct tells a bake which node of which model a `.mesh.bead` asset stands for.
pub(crate) struct MeshPart {
	/// The model's asset ID.
	pub(crate) source: String,
	/// The name of the node the mesh is made of, with everything under it.
	pub(crate) node: String,
	/// The settings the part replaces, to merge over the model's.
	pub(crate) settings: serde_json::Value,
}

impl MeshPart {
	/// Reads the part asset `id` from its bytes. The error is the likely cause, for the caller's message.
	pub(crate) fn parse(id: ResourceId<'_>, manifest: &[u8]) -> Result<Self, String> {
		let text = std::str::from_utf8(manifest).map_err(|_| "a file that isn't UTF-8 text".to_string())?;
		let fields = json5::from_str(text).map_err(|error| format!("a JSON5 mistake: {error}"))?;
		Self::from_fields(id, fields)
	}

	/// Reads the part asset `id` from the `fields` of its file, as [`Self::parse`] does.
	pub(crate) fn from_fields(
		id: ResourceId<'_>,
		mut fields: serde_json::Map<String, serde_json::Value>,
	) -> Result<Self, String> {
		fields.remove("$schema");

		let mut name = |field: &str| match fields.remove(field) {
			Some(serde_json::Value::String(name)) if !name.is_empty() => Ok(name),
			_ => Err(format!("a missing or empty `{field}`")),
		};
		let source = id.resolve_relative(&name("source")?);
		let node = name("node")?;

		if !matches!(ResourceId::new(&source).get_asset_type(), "gltf" | "glb") {
			return Err(format!("a `source`, '{source}', that isn't a `.gltf` or `.glb` file"));
		}
		if let Some(unknown) = fields.keys().find(|key| !PART_SETTINGS.contains(&key.as_str())) {
			return Err(format!(
				"the key `{unknown}`, which a part can't set; materials and images are set on its model"
			));
		}

		Ok(Self {
			source,
			node,
			settings: serde_json::Value::Object(fields),
		})
	}
}

/// Logs why the part `url` can't bake and returns the error the bake fails with. `problem` holds the statement's
/// detail, the likely cause, and the suggestion.
pub(crate) fn mesh_part_error(context: &BakeContext<'_>, url: ResourceId<'_>, problem: impl std::fmt::Display) -> LoadErrors {
	context.error(format_args!(
		"Mesh part '{}' can't bake: {problem} See {}.",
		url.as_ref(),
		crate::online_docs_url(MESH_PARTS_DOCS_PATH)
	));
	LoadErrors::FailedToProcess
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
