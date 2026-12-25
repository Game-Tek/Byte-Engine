//! Splitting primitives that hold more vertices than one primitive can index.
//!
//! The work is in two layers. [`partition_triangles`] only decides which triangles go together and which source
//! vertices each part copies. [`SplitPrimitive`] reads a source primitive once into owned streams, and each of its
//! [`SplitPart`]s presents one part as a [`MeshPrimitiveSource`] that the packer processes like any other.

use std::convert::Infallible;

use math::{Point, Vector};

use super::{
	packing::MeshPrimitiveProcessingError,
	source::{MeshPrimitiveSource, VertexSkin},
	validation::MeshProcessingError,
};
use crate::{resources::ModelSpace, types::VertexSemantics};

/// The `TrianglePart` struct is one group of triangles that fits a primitive, with the source vertices it copies.
#[derive(Debug, PartialEq, Eq)]
pub(super) struct TrianglePart {
	/// The source vertex each of the part's vertices copies, in first-use order.
	pub(super) vertices: Vec<u32>,
	/// The part's triangles, three indices each into [`Self::vertices`].
	pub(super) indices: Vec<u32>,
}

/// Groups the triangles of `indices`, in order, into parts that each use at most `max_vertices` distinct vertices
/// out of `vertex_count`.
///
/// Each part takes triangles until the next one would bring in one vertex too many. Source order is kept, so a
/// source that lists neighboring triangles together gets compact parts. Fails when an index is outside
/// `vertex_count`.
pub(super) fn partition_triangles(
	indices: &[u32],
	vertex_count: usize,
	max_vertices: usize,
) -> Result<Vec<TrianglePart>, MeshProcessingError> {
	debug_assert!(max_vertices >= 3, "a part must fit at least one triangle");
	// Which part last copied each source vertex, and its index in that part. A stamp avoids clearing the table
	// between parts.
	let mut stamp = vec![u32::MAX; vertex_count];
	let mut local = vec![0u32; vertex_count];
	let mut parts = Vec::new();
	let mut part = TrianglePart {
		vertices: Vec::new(),
		indices: Vec::new(),
	};

	for triangle in indices.as_chunks::<3>().0 {
		if let Some(&index) = triangle.iter().find(|&&index| index as usize >= vertex_count) {
			return Err(MeshProcessingError::IndexOutOfRange {
				index,
				vertices: vertex_count,
			});
		}
		let current = parts.len() as u32;
		// Distinct vertices of this triangle that the current part doesn't hold yet.
		let mut new = 0;
		for (corner, &index) in triangle.iter().enumerate() {
			if stamp[index as usize] != current && !triangle[..corner].contains(&index) {
				new += 1;
			}
		}
		if part.vertices.len() + new > max_vertices {
			parts.push(std::mem::replace(
				&mut part,
				TrianglePart {
					vertices: Vec::new(),
					indices: Vec::new(),
				},
			));
		}
		let current = parts.len() as u32;
		for &index in triangle {
			let vertex = index as usize;
			if stamp[vertex] != current {
				stamp[vertex] = current;
				local[vertex] = part.vertices.len() as u32;
				part.vertices.push(index);
			}
			part.indices.push(local[vertex]);
		}
	}
	if !part.indices.is_empty() {
		parts.push(part);
	}
	Ok(parts)
}

/// The `SplitPrimitive` struct holds a source primitive read whole, so the parts of a split can copy any of its
/// vertices.
///
/// Read one with [`Self::read`], partition its [`Self::indices`] with [`partition_triangles`], and push each
/// [`SplitPart`] to the packer.
pub(super) struct SplitPrimitive {
	pub(super) indices: Vec<u32>,
	positions: Vec<Point<ModelSpace>>,
	normals: Option<Vec<Vector<ModelSpace>>>,
	tangents: Option<Vec<[f32; 4]>>,
	bitangents: Option<Vec<Vector<ModelSpace>>>,
	uvs: Option<Vec<[f32; 2]>>,
	colors: Option<Vec<[f32; 4]>>,
	vertex_skin: Option<Vec<VertexSkin>>,
	material_slot: usize,
	transform_node: Option<u32>,
	skin: Option<u32>,
	level_count: Option<u8>,
	caster_radius: Option<f32>,
}

/// Collects an optional attribute stream, keeping the source's error.
fn collect_optional<T, E, I: Iterator<Item = Result<T, E>>>(stream: Result<Option<I>, E>) -> Result<Option<Vec<T>>, E> {
	stream?.map(|values| values.collect()).transpose()
}

impl SplitPrimitive {
	/// Reads every stream of `primitive`, validates optional attribute lengths against `positions`, and stores them.
	pub(super) fn read<P: MeshPrimitiveSource>(primitive: &P) -> Result<Self, MeshPrimitiveProcessingError<P::Error>> {
		let indices = primitive
			.indices()
			.map_err(MeshPrimitiveProcessingError::Source)?
			.collect::<Result<Vec<_>, _>>()
			.map_err(MeshPrimitiveProcessingError::Source)?;
		let positions = primitive
			.positions()
			.map_err(MeshPrimitiveProcessingError::Source)?
			.collect::<Result<Vec<_>, _>>()
			.map_err(MeshPrimitiveProcessingError::Source)?;
		let vertex_count = positions.len();
		let normals = collect_optional(primitive.normals()).map_err(MeshPrimitiveProcessingError::Source)?;
		let tangents = collect_optional(primitive.tangents()).map_err(MeshPrimitiveProcessingError::Source)?;
		let bitangents = collect_optional(primitive.bitangents()).map_err(MeshPrimitiveProcessingError::Source)?;
		let uvs = collect_optional(primitive.uvs()).map_err(MeshPrimitiveProcessingError::Source)?;
		let colors = collect_optional(primitive.colors()).map_err(MeshPrimitiveProcessingError::Source)?;
		let vertex_skin = collect_optional(primitive.vertex_skin()).map_err(MeshPrimitiveProcessingError::Source)?;

		for (length, semantic) in [
			(normals.as_ref().map(Vec::len), VertexSemantics::Normal),
			(tangents.as_ref().map(Vec::len), VertexSemantics::Tangent),
			(bitangents.as_ref().map(Vec::len), VertexSemantics::BiTangent),
			(uvs.as_ref().map(Vec::len), VertexSemantics::UV),
			(colors.as_ref().map(Vec::len), VertexSemantics::Color),
			(vertex_skin.as_ref().map(Vec::len), VertexSemantics::Joints),
		] {
			if length.is_some_and(|length| length != vertex_count) {
				return Err(MeshProcessingError::AttributeLengthMismatch(semantic).into());
			}
		}

		Ok(Self {
			indices,
			positions,
			normals,
			tangents,
			bitangents,
			uvs,
			colors,
			vertex_skin,
			material_slot: primitive.material_slot(),
			transform_node: primitive.transform_node(),
			skin: primitive.skin(),
			level_count: primitive.level_count(),
			caster_radius: primitive.caster_radius(),
		})
	}

	pub(super) fn vertex_count(&self) -> usize {
		self.positions.len()
	}

	/// Returns `part` of this primitive as a source the packer reads.
	pub(super) fn part<'a>(&'a self, part: &'a TrianglePart) -> SplitPart<'a> {
		SplitPart { source: self, part }
	}
}

/// The `SplitPart` struct presents one [`TrianglePart`] of a [`SplitPrimitive`] as a primitive of its own, with the
/// source's material, skin, transform node, level count, and caster radius.
pub(super) struct SplitPart<'a> {
	source: &'a SplitPrimitive,
	part: &'a TrianglePart,
}

impl SplitPart<'_> {
	/// Copies the part's vertices out of `values`, one source stream.
	fn gather<'v, T: Copy>(
		&'v self,
		values: &'v Option<Vec<T>>,
	) -> Result<Option<impl ExactSizeIterator<Item = Result<T, Infallible>> + 'v>, Infallible> {
		Ok(values.as_ref().map(|values| {
			self.part
				.vertices
				.iter()
				.map(move |&vertex| Ok(values[vertex as usize]))
		}))
	}
}

impl MeshPrimitiveSource for SplitPart<'_> {
	type Error = Infallible;

	fn material_slot(&self) -> usize {
		self.source.material_slot
	}

	fn transform_node(&self) -> Option<u32> {
		self.source.transform_node
	}

	fn skin(&self) -> Option<u32> {
		self.source.skin
	}

	fn level_count(&self) -> Option<u8> {
		self.source.level_count
	}

	fn caster_radius(&self) -> Option<f32> {
		self.source.caster_radius
	}

	fn indices(&self) -> Result<impl ExactSizeIterator<Item = Result<u32, Infallible>> + '_, Infallible> {
		Ok(self.part.indices.iter().map(|&index| Ok(index)))
	}

	fn positions(&self) -> Result<impl ExactSizeIterator<Item = Result<Point<ModelSpace>, Infallible>> + '_, Infallible> {
		Ok(self
			.part
			.vertices
			.iter()
			.map(|&vertex| Ok(self.source.positions[vertex as usize])))
	}

	fn normals(
		&self,
	) -> Result<Option<impl ExactSizeIterator<Item = Result<Vector<ModelSpace>, Infallible>> + '_>, Infallible> {
		self.gather(&self.source.normals)
	}

	fn tangents(&self) -> Result<Option<impl ExactSizeIterator<Item = Result<[f32; 4], Infallible>> + '_>, Infallible> {
		self.gather(&self.source.tangents)
	}

	fn bitangents(
		&self,
	) -> Result<Option<impl ExactSizeIterator<Item = Result<Vector<ModelSpace>, Infallible>> + '_>, Infallible> {
		self.gather(&self.source.bitangents)
	}

	fn uvs(&self) -> Result<Option<impl ExactSizeIterator<Item = Result<[f32; 2], Infallible>> + '_>, Infallible> {
		self.gather(&self.source.uvs)
	}

	fn colors(&self) -> Result<Option<impl ExactSizeIterator<Item = Result<[f32; 4], Infallible>> + '_>, Infallible> {
		self.gather(&self.source.colors)
	}

	fn vertex_skin(&self) -> Result<Option<impl ExactSizeIterator<Item = Result<VertexSkin, Infallible>> + '_>, Infallible> {
		self.gather(&self.source.vertex_skin)
	}
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn triangles_that_fit_stay_in_one_part() {
		let parts = partition_triangles(&[0, 1, 2, 2, 1, 3], 4, 4).unwrap();
		assert_eq!(
			parts,
			vec![TrianglePart {
				vertices: vec![0, 1, 2, 3],
				indices: vec![0, 1, 2, 2, 1, 3],
			}]
		);
	}

	#[test]
	fn a_part_ends_before_the_triangle_that_would_exceed_the_limit_and_shared_vertices_are_copied() {
		let parts = partition_triangles(&[0, 1, 2, 2, 1, 3], 4, 3).unwrap();
		assert_eq!(
			parts,
			vec![
				TrianglePart {
					vertices: vec![0, 1, 2],
					indices: vec![0, 1, 2],
				},
				TrianglePart {
					vertices: vec![2, 1, 3],
					indices: vec![0, 1, 2],
				},
			]
		);
	}

	#[test]
	fn a_repeated_vertex_in_one_triangle_counts_once() {
		let parts = partition_triangles(&[0, 1, 2, 3, 3, 0], 4, 4).unwrap();
		assert_eq!(parts.len(), 1);
		assert_eq!(parts[0].vertices, vec![0, 1, 2, 3]);
	}

	#[test]
	fn an_index_outside_the_vertices_is_rejected() {
		assert_eq!(
			partition_triangles(&[0, 1, 5], 3, 3),
			Err(MeshProcessingError::IndexOutOfRange { index: 5, vertices: 3 })
		);
	}
}
