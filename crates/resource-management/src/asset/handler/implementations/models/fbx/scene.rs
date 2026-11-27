//! The ufbx scene reads that the mesh, material, and skeleton importers share: which nodes carry meshes, and the
//! conversions from ufbx's double-precision values to the engine's finite single-precision ones.

use super::*;

/// Yields each mesh instance that can contribute triangles, with its node, in scene node order.
///
/// Material keys, the vertex layout, scratch estimates, and geometry import all walk these instances.
pub(crate) fn fbx_mesh_instances(scene: &ufbx::Scene) -> impl Iterator<Item = (&ufbx::Node, &ufbx::Mesh)> {
	(&scene.nodes).into_iter().filter_map(|node| {
		let mesh = node.mesh.as_deref()?;
		(mesh.num_indices != 0 && mesh.num_faces != 0 && mesh.num_triangles != 0).then_some((node, mesh))
	})
}

/// Converts ufbx's double-precision vectors to the engine's finite single-precision representation.
pub(crate) fn vec3_to_f32(value: ufbx::Vec3, context: &'static str) -> Result<[f32; 3], FbxImportError> {
	Ok([
		finite_f32(value.x, context)?,
		finite_f32(value.y, context)?,
		finite_f32(value.z, context)?,
	])
}

/// Converts ufbx's x/y/z/w quaternion layout to a normalized orientation.
pub(crate) fn quat_to_orientation(value: ufbx::Quat, context: &'static str) -> Result<Orientation, FbxImportError> {
	Orientation::try_from_array([
		finite_f32(value.x, context)?,
		finite_f32(value.y, context)?,
		finite_f32(value.z, context)?,
		finite_f32(value.w, context)?,
	])
	.map_err(|_| FbxImportError::ZeroRotation(context))
}

/// Converts imported numeric data to f32 while retaining an error context for malformed files.
pub(crate) fn finite_f32(value: f64, context: &'static str) -> Result<f32, FbxImportError> {
	if value.is_finite() && value >= f32::MIN as f64 && value <= f32::MAX as f64 {
		Ok(value as f32)
	} else {
		Err(FbxImportError::NonFinite(context))
	}
}

/// Copies authored names only when they contain a useful resource label.
pub(crate) fn non_empty_name(name: &ufbx::String) -> Option<String> {
	(!name.is_empty()).then(|| name.as_ref().to_string())
}
