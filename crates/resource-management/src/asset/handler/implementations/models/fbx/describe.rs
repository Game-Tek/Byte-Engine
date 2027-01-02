use super::*;
use crate::asset::{ModelMaterial, ModelNode, ModelSource, PartProblem, handler::implementations::models::gltf::dedup};

/// Fills `described` with what the FBX `source_id`, whose file holds `data`, holds, given the `settings` that bind its
/// materials. Returns `None` for a file that doesn't parse.
pub(crate) fn describe_fbx(
	source_id: ResourceId<'_>,
	data: &[u8],
	mtl: &[u8],
	settings: &Value,
	described: &mut ModelSource,
) -> Option<()> {
	let scene = if mtl.is_empty() {
		load_fbx_scene(data, source_id.as_ref())
	} else {
		load_fbx_scene_with(data, source_id.as_ref(), false, mtl)
	}
	.ok()?;
	for node in &scene.root_node.children {
		describe_node(node, 0, described);
	}
	dedup(&mut described.hulls);
	described.materials = used_material_keys(&scene, &std::alloc::Global)
		.into_iter()
		.map(|key| {
			let (material, name) = fbx_material_for_key(&scene, key);
			let binding = fbx_material_binding(Some(settings), source_id, name);
			// A material that can't be generated fails its bake, which says why.
			let images = fbx_material(material).map_or(Vec::new(), |material| material.images);
			let image_id = |index: u32| generated_fbx_image_id(source_id, &scene.textures[index as usize]);
			ModelMaterial {
				binding: crate::asset::ModelMaterialBinding::of(binding, settings, name),
				name: Some(name.to_string()),
				original: format!("{}.material", generated_fbx_material_base_id(source_id, key, material)),
				textures: images.into_iter().map(|(name, index)| (name, image_id(index))).collect(),
			}
		})
		.collect();
	described.clips = scene.anim_stacks.iter().map(|clip| clip.element.name.to_string()).collect();
	described.skeletal =
		!described.clips.is_empty() || scene.meshes.iter().any(|mesh| !mesh.skin_deformers.is_empty());
	Some(())
}

/// Appends `node` and everything under it to the nodes of `described`, and returns the triangles they draw. A hull node,
/// or one the import adds for a pivot, isn't listed, and its children take its place.
fn describe_node(node: &ufbx::Node, depth: u32, described: &mut ModelSource) -> usize {
	let hull = hull_node_set(node.element.name.as_ref()).map(str::to_string);
	let listed = hull.is_none() && !node.is_geometry_transform_helper;
	let mut triangles = match (&node.mesh, &hull) {
		(Some(mesh), None) => mesh.num_triangles,
		_ => 0,
	};
	described.hulls.extend(hull);
	let index = described.nodes.len();
	if listed {
		described.nodes.push(ModelNode {
			name: node.element.name.to_string(),
			depth,
			triangles: 0,
			problem: Some(PartProblem::Format),
		});
	}
	for child in &node.children {
		triangles += describe_node(child, depth + u32::from(listed), described);
	}
	if listed {
		described.nodes[index].triangles = triangles;
	}
	triangles
}
