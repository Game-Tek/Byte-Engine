//! Reading a USD mesh spec from its layer and turning its faces into flat-shaded triangles.
//!
//! [`read_mesh_spec`] only reads attribute values out of one layer. [`flat_triangles`] only turns polygons into
//! triangles with generated normals. [`FlatMesh`] presents the result to the shared mesh processor.

use std::{collections::HashMap, convert::Infallible};

use math::{Point, Vector};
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

/// The `FlatMesh` struct is a mesh spec as flat-shaded triangles in engine coordinates, one primitive's worth.
#[derive(Debug, Default, PartialEq)]
pub(super) struct FlatMesh {
	pub(super) positions: Vec<[f32; 3]>,
	pub(super) normals: Vec<[f32; 3]>,
	/// Three per triangle, wound for [`MeshPrimitiveSource::indices`].
	pub(super) indices: Vec<u32>,
}

/// Turns the faces of `spec` into triangles in the engine coordinates `axes` gives, with flat normals.
///
/// Faces are fans from their first vertex. Each face's normal is its Newell normal, and a vertex is copied for each
/// distinct normal among the faces that use it, so faces meeting at an edge keep sharp shading while faces in one
/// plane share their vertices.
pub(super) fn flat_triangles(spec: &MeshSpec, axes: &LayerAxes) -> Result<FlatMesh, String> {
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

	let mut mesh = FlatMesh::default();
	// The copy of each source vertex for one quantized normal.
	let mut copies: HashMap<(u32, [i32; 3]), u32> = HashMap::new();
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
		let normal = newell_normal(&points, &corners, flip);
		let key = normal.map(|component| (component * 1024.0).round() as i32);
		let mut copy = |vertex: u32| {
			*copies.entry((vertex, key)).or_insert_with(|| {
				mesh.positions.push(points[vertex as usize]);
				mesh.normals.push(normal);
				mesh.positions.len() as u32 - 1
			})
		};
		let first = copy(corners[0]);
		for pair in corners[1..].windows(2) {
			let (b, c) = (copy(pair[0]), copy(pair[1]));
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

/// Returns the unit normal of the polygon `corners` of `points` by Newell's method, pointing out of the front face.
///
/// Newell's method sums every edge's contribution, so it stays defined for polygons whose first corners are in a
/// line, and averages over polygons that aren't quite planar. `flip` is whether the corners' own turn points out of
/// the front face; otherwise it points into the surface.
fn newell_normal(points: &[[f32; 3]], corners: &[u32], flip: bool) -> [f32; 3] {
	let mut normal = [0.0f64; 3];
	for (index, &corner) in corners.iter().enumerate() {
		let a = points[corner as usize].map(f64::from);
		let b = points[corners[(index + 1) % corners.len()] as usize].map(f64::from);
		normal[0] += (a[1] - b[1]) * (a[2] + b[2]);
		normal[1] += (a[2] - b[2]) * (a[0] + b[0]);
		normal[2] += (a[0] - b[0]) * (a[1] + b[1]);
	}
	let length = (normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2]).sqrt();
	if length == 0.0 {
		// A face with no area has no direction; any unit normal keeps the stream valid.
		return [0.0, 1.0, 0.0];
	}
	let sign = if flip { 1.0 } else { -1.0 };
	normal.map(|component| (sign * component / length) as f32)
}

impl MeshPrimitiveSource for FlatMesh {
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

	fn normals(
		&self,
	) -> Result<Option<impl ExactSizeIterator<Item = Result<Vector<ModelSpace>, Infallible>> + '_>, Infallible> {
		Ok(Some(self.normals.iter().map(|&[x, y, z]| Ok(Vector::new(x, y, z)))))
	}

	fn uvs(&self) -> Result<Option<impl ExactSizeIterator<Item = Result<[f32; 2], Infallible>> + '_>, Infallible> {
		// The renderer reads a UV stream from every mesh, even one whose material samples no texture.
		Ok(Some(std::iter::repeat_n(Ok([0.0, 0.0]), self.positions.len())))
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
	fn winding(mesh: &FlatMesh) -> [f32; 3] {
		let [a, b, c] = [0, 1, 2].map(|corner| mesh.positions[mesh.indices[corner] as usize]);
		cross(std::array::from_fn(|i| b[i] - a[i]), std::array::from_fn(|i| c[i] - a[i]))
	}

	#[test]
	fn a_polygon_becomes_a_fan_that_faces_the_converted_up_axis() {
		let mesh = flat_triangles(&square(), &LayerAxes::new(UpAxis::Z, 1.0)).unwrap();

		assert_eq!(mesh.indices.len(), 6);
		assert_eq!(mesh.positions.len(), 4);
		// Layer +Z is engine +Y.
		assert!(mesh.normals.iter().all(|&normal| normal == [0.0, 1.0, 0.0]));
		assert!(winding(&mesh)[1] < 0.0, "the winding should point into the surface");
	}

	#[test]
	fn left_handed_faces_front_the_other_side() {
		let spec = MeshSpec {
			left_handed: true,
			..square()
		};
		let mesh = flat_triangles(&spec, &LayerAxes::new(UpAxis::Z, 1.0)).unwrap();

		assert!(mesh.normals.iter().all(|&normal| normal == [0.0, -1.0, 0.0]));
		assert!(winding(&mesh)[1] > 0.0);
	}

	#[test]
	fn faces_at_an_edge_split_their_shared_vertices_and_holes_are_skipped() {
		// Two quads folded along the edge from vertex 1 to vertex 2, and a third face marked as a hole.
		let spec = MeshSpec {
			points: vec![
				[0.0, 0.0, 0.0],
				[1.0, 0.0, 0.0],
				[1.0, 1.0, 0.0],
				[0.0, 1.0, 0.0],
				[1.0, 0.0, 1.0],
				[1.0, 1.0, 1.0],
			],
			face_vertex_counts: vec![4, 4, 3],
			face_vertex_indices: vec![0, 1, 2, 3, 1, 4, 5, 2, 0, 1, 2],
			hole_indices: vec![2],
			..MeshSpec::default()
		};
		let mesh = flat_triangles(&spec, &LayerAxes::new(UpAxis::Y, 1.0)).unwrap();

		assert_eq!(mesh.indices.len(), 12);
		assert_eq!(mesh.positions.len(), 8);
	}

	#[test]
	fn an_index_outside_the_points_is_rejected() {
		let spec = MeshSpec {
			face_vertex_indices: vec![0, 1, 2, 9],
			..square()
		};
		assert!(flat_triangles(&spec, &LayerAxes::new(UpAxis::Y, 1.0)).is_err());
	}
}
