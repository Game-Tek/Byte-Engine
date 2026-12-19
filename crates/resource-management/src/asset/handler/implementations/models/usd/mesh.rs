//! Reading a USD mesh spec from its layer and turning its faces into triangles.
//!
//! [`read_mesh_spec`] only reads attribute values out of one layer. [`triangulate`] only turns polygons into
//! triangles. [`TriangleMesh`] presents the result to the shared mesh processor.

use std::convert::Infallible;

use math::Point;
use openusd::{sdf, vt};

use super::axes::LayerAxes;
use crate::{processing::processors::mesh::MeshPrimitiveSource, resources::ModelSpace};

/// The `MeshSpec` struct holds the attributes of one `Mesh` spec that its geometry and material read.
#[derive(Debug, Default)]
pub(super) struct MeshSpec {
	pub(super) points: Vec<[f32; 3]>,
	pub(super) face_vertex_counts: Vec<i32>,
	pub(super) face_vertex_indices: Vec<i32>,
	pub(super) hole_indices: Vec<i32>,
	pub(super) left_handed: bool,
	/// The constant `primvars:displayColor`, in linear RGB, when the spec authors exactly one.
	pub(super) display_color: Option<[f32; 3]>,
}

/// Reads the mesh spec at `path` from `layer`, as the [geometry](/docs/reference/assets/usd#geometry) rules
/// describe, along with the layer's change of basis.
pub(super) fn read_mesh_spec(layer: &sdf::Layer, path: &sdf::Path) -> Result<(MeshSpec, LayerAxes), String> {
	let data = layer.data();
	let value = |name: &str| -> Result<Option<vt::Value>, String> {
		let property = path
			.append_property(name)
			.map_err(|error| format!("'{path}.{name}' isn't a property path: {error}"))?;
		let read = |field: &str| {
			data.try_field(&property, field)
				.map(|value| value.map(|value| value.into_owned()))
				.map_err(|error| format!("the `{name}` of '{path}' doesn't decode: {error}"))
		};
		// The default wins; a value with only time samples reads its earliest one.
		if let Some(value) = read("default")? {
			return Ok(Some(value));
		}
		Ok(match read("timeSamples")? {
			Some(vt::Value::TimeSamples(samples)) => samples
				.into_iter()
				.min_by(|(a, _), (b, _)| a.total_cmp(b))
				.map(|(_, value)| value),
			_ => None,
		})
	};
	let ints = |name: &str| -> Result<Vec<i32>, String> {
		Ok(match value(name)? {
			Some(vt::Value::IntVec(values)) => values,
			_ => Vec::new(),
		})
	};

	let points = match value("points")? {
		Some(vt::Value::Vec3fVec(points)) => points.into_iter().map(|point| [point.x, point.y, point.z]).collect(),
		Some(vt::Value::Vec3dVec(points)) => points
			.into_iter()
			.map(|point| [point.x as f32, point.y as f32, point.z as f32])
			.collect(),
		_ => return Err(format!("'{path}' authors no `points`")),
	};
	let left_handed = matches!(value("orientation")?, Some(vt::Value::Token(token)) if token.as_str() == "leftHanded");
	let display_color = match value("primvars:displayColor")? {
		Some(vt::Value::Vec3fVec(colors)) if colors.len() == 1 => Some([colors[0].x, colors[0].y, colors[0].z]),
		Some(vt::Value::Vec3f(color)) => Some([color.x, color.y, color.z]),
		_ => None,
	};
	let spec = MeshSpec {
		points,
		face_vertex_counts: ints("faceVertexCounts")?,
		face_vertex_indices: ints("faceVertexIndices")?,
		hole_indices: ints("holeIndices")?,
		left_handed,
		display_color,
	};
	let root = sdf::Path::abs_root();
	let axes = LayerAxes::from_metadata(|name| data.try_field(&root, name).ok().flatten().map(|value| value.into_owned()));
	Ok((spec, axes))
}

/// The `TriangleMesh` struct is a mesh spec as triangles in engine coordinates, one primitive's worth. It has positions
/// alone, since USD normals and texture coordinates aren't read.
#[derive(Debug, Default, PartialEq)]
pub(super) struct TriangleMesh {
	pub(super) positions: Vec<[f32; 3]>,
	/// Three per triangle, wound for [`MeshPrimitiveSource::indices`].
	pub(super) indices: Vec<u32>,
}

/// Turns the faces of `spec` into triangles in the engine coordinates `axes` gives. Faces are fans from their first
/// vertex, and the faces around a point share its vertex.
pub(super) fn triangulate(spec: &MeshSpec, axes: &LayerAxes) -> Result<TriangleMesh, String> {
	let points: Vec<[f32; 3]> = spec
		.points
		.iter()
		.map(|point| axes.point(point.map(f64::from)))
		.collect();
	// A right-handed face turns counterclockwise seen from its front, so its edges' cross product points out. A
	// mirroring change of basis turns that cross product into the surface, which is what the processor wants, and a
	// left-handed face turns it back out. The winding flips when the two cancel or neither applies.
	let flip = spec.left_handed == axes.mirrors();
	let mut holes = spec.hole_indices.clone();
	holes.sort_unstable();

	let mut mesh = TriangleMesh::default();
	// The vertex each point became, which points that no face uses never do.
	const UNUSED: u32 = u32::MAX;
	let mut vertices = vec![UNUSED; points.len()];
	let mut corners: Vec<u32> = Vec::new();
	let mut start = 0usize;
	for (face, &count) in spec.face_vertex_counts.iter().enumerate() {
		let count = usize::try_from(count).map_err(|_| format!("face {face} has a negative vertex count"))?;
		let end = start + count;
		let face_indices = spec
			.face_vertex_indices
			.get(start..end)
			.ok_or_else(|| format!("face {face} runs past the end of `faceVertexIndices`"))?;
		start = end;
		if count < 3 || holes.binary_search(&(face as i32)).is_ok() {
			continue;
		}
		corners.clear();
		for &index in face_indices {
			let vertex = u32::try_from(index)
				.ok()
				.filter(|&vertex| (vertex as usize) < points.len())
				.ok_or_else(|| format!("face {face} names vertex {index}, outside its {} points", points.len()))?;
			corners.push(vertex);
		}
		for pair in corners[1..].windows(2) {
			let [first, b, c] = [corners[0], pair[0], pair[1]].map(|point| {
				let vertex = &mut vertices[point as usize];
				if *vertex == UNUSED {
					*vertex = mesh.positions.len() as u32;
					mesh.positions.push(points[point as usize]);
				}
				*vertex
			});
			if flip {
				mesh.indices.extend([first, c, b]);
			} else {
				mesh.indices.extend([first, b, c]);
			}
		}
	}
	if mesh.indices.is_empty() {
		return Err("no face has three or more vertices".to_string());
	}
	Ok(mesh)
}

impl MeshPrimitiveSource for TriangleMesh {
	type Error = Infallible;

	fn material_slot(&self) -> usize {
		0
	}

	fn indices(&self) -> Result<impl ExactSizeIterator<Item = Result<u32, Infallible>> + '_, Infallible> {
		Ok(self.indices.iter().map(|&index| Ok(index)))
	}

	fn positions(&self) -> Result<impl ExactSizeIterator<Item = Result<Point<ModelSpace>, Infallible>> + '_, Infallible> {
		Ok(self.positions.iter().map(|&[x, y, z]| Ok(Point::new(x, y, z))))
	}

}

#[cfg(test)]
mod tests {
	use openusd_schemas::geom::UpAxis;

	use super::*;

	/// A unit square in the layer's XY plane, facing +Z, wound counterclockwise seen from +Z.
	fn square() -> MeshSpec {
		MeshSpec {
			points: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]],
			face_vertex_counts: vec![4],
			face_vertex_indices: vec![0, 1, 2, 3],
			..MeshSpec::default()
		}
	}

	fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
		[a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
	}

	/// The cross product of the first triangle's edges, which the processor wants pointing into the surface.
	fn winding(mesh: &TriangleMesh) -> [f32; 3] {
		let [a, b, c] = [0, 1, 2].map(|corner| mesh.positions[mesh.indices[corner] as usize]);
		cross(std::array::from_fn(|i| b[i] - a[i]), std::array::from_fn(|i| c[i] - a[i]))
	}

	#[test]
	fn a_polygon_becomes_a_fan_that_faces_the_converted_up_axis() {
		let mesh = triangulate(&square(), &LayerAxes::new(UpAxis::Z, 1.0)).unwrap();

		assert_eq!(mesh.indices.len(), 6);
		assert_eq!(mesh.positions.len(), 4);
		// Layer +Z is engine +Y.
		assert!(winding(&mesh)[1] < 0.0, "the winding should point into the surface");
	}

	#[test]
	fn left_handed_faces_front_the_other_side() {
		let spec = MeshSpec {
			left_handed: true,
			..square()
		};
		let mesh = triangulate(&spec, &LayerAxes::new(UpAxis::Z, 1.0)).unwrap();

		assert!(winding(&mesh)[1] > 0.0);
	}

	#[test]
	fn faces_share_the_vertices_of_their_points_and_holes_are_skipped() {
		// Two quads folded along the edge from vertex 1 to vertex 2, a third face marked as a hole, and a point no face
		// uses.
		let spec = MeshSpec {
			points: vec![
				[0.0, 0.0, 0.0],
				[1.0, 0.0, 0.0],
				[1.0, 1.0, 0.0],
				[0.0, 1.0, 0.0],
				[1.0, 0.0, 1.0],
				[1.0, 1.0, 1.0],
				[5.0, 5.0, 5.0],
			],
			face_vertex_counts: vec![4, 4, 3],
			face_vertex_indices: vec![0, 1, 2, 3, 1, 4, 5, 2, 0, 1, 2],
			hole_indices: vec![2],
			..MeshSpec::default()
		};
		let mesh = triangulate(&spec, &LayerAxes::new(UpAxis::Y, 1.0)).unwrap();

		assert_eq!(mesh.indices.len(), 12);
		assert_eq!(mesh.positions.len(), 6);
	}

	#[test]
	fn an_index_outside_the_points_is_rejected() {
		let spec = MeshSpec {
			face_vertex_indices: vec![0, 1, 2, 9],
			..square()
		};
		assert!(triangulate(&spec, &LayerAxes::new(UpAxis::Y, 1.0)).is_err());
	}
}
