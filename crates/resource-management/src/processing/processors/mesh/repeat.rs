//! Reading a baked primitive back, and repeating it at many placements as the source of one primitive that holds
//! every copy.
//!
//! A level bake stores each cluster of placements as a mesh of its own: it reads the placed mesh's full detail back
//! with [`BakedPrimitive::read`], and pushes a [`ClusterPrimitive`] for each primitive into a
//! [`MeshProcessorSession`](super::MeshProcessorSession), which bakes the copies as one primitive with detail levels
//! simplified across the whole cluster. A cell's [proxy](super::ProxyGeometry) reads any detail level back the same way.

use std::convert::Infallible;

use math::{AABB, Orientation, Point, Vector};

use super::{MeshPrimitiveSource, VertexSkin};
use crate::{
	resources::{
		ModelSpace,
		geometry::{
			mesh::{Mesh, Primitive},
			streams::decode_position,
		},
	},
	types::{Streams, VertexSemantics},
};

/// The `Placement` struct places one copy of a mesh, as a level's `transform` payload does: scaled axis by axis, then
/// turned, then moved.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Placement {
	pub position: [f32; 3],
	pub orientation: Orientation,
	pub scale: [f32; 3],
}

impl Placement {
	/// Leaves a mesh where its own space puts it.
	pub const IDENTITY: Self = Self {
		position: [0.0; 3],
		orientation: Orientation::identity(),
		scale: [1.0; 3],
	};

	/// Returns the smallest box around the eight corners of `bounds` once placed.
	pub fn bounds(&self, bounds: &AABB<ModelSpace>) -> AABB<ModelSpace> {
		let corners = [bounds.min().to_array(), bounds.max().to_array()];
		let (mut min, mut max) = ([f32::INFINITY; 3], [f32::NEG_INFINITY; 3]);
		for corner in 0..8 {
			// Each bit of the corner's number picks the low or the high side of one axis.
			let placed = self.point(std::array::from_fn(|axis| corners[corner >> axis & 1][axis]));
			for axis in 0..3 {
				min[axis] = min[axis].min(placed[axis]);
				max[axis] = max[axis].max(placed[axis]);
			}
		}
		AABB::new(Point::new(min[0], min[1], min[2]), Point::new(max[0], max[1], max[2]))
	}

	/// Returns where the placement puts the model-space point `point`.
	pub(super) fn point(&self, [x, y, z]: [f32; 3]) -> [f32; 3] {
		let [sx, sy, sz] = self.scale;
		let turned = self
			.orientation
			.rotate_vector(Vector::<ModelSpace>::new(x * sx, y * sy, z * sz))
			.to_array();
		std::array::from_fn(|axis| self.position[axis] + turned[axis])
	}

	/// Returns which way the model-space direction `direction` points once placed: scaled by `scale`, turned, and
	/// made unit length again. A direction that scales to nothing stays as it is.
	pub(super) fn direction(&self, [x, y, z]: [f32; 3], [sx, sy, sz]: [f32; 3]) -> [f32; 3] {
		let turned = self
			.orientation
			.rotate_vector(Vector::<ModelSpace>::new(x * sx, y * sy, z * sz));
		turned.normalized().map_or([x, y, z], |unit| unit.into_vector().to_array())
	}

	/// Returns whether the placement mirrors the mesh, which an odd number of negative scale axes does.
	pub(super) fn mirrors(&self) -> bool {
		self.scale.iter().filter(|axis| **axis < 0.0).count() % 2 == 1
	}

	/// Returns the largest factor the placement scales any length by.
	pub fn largest_scale(&self) -> f32 {
		self.scale.iter().map(|axis| axis.abs()).fold(0.0, f32::max)
	}
}

/// The `BakedPrimitive` struct holds one detail level of one primitive of a baked mesh, read back so it can be baked
/// again, such as repeated at a cluster's placements.
///
/// Read it with [`Self::read`], then repeat it with [`ClusterPrimitive`] or merge it with
/// [`ProxyGeometry::place`](super::ProxyGeometry::place).
pub struct BakedPrimitive {
	/// Index of the primitive's material in [`Mesh::materials`].
	pub(super) material: u32,
	/// Radius of the largest thing the primitive draws, which a copy's caster radius scales.
	pub(super) radius: f32,
	pub(super) positions: Vec<[f32; 3]>,
	pub(super) normals: Option<Vec<[f32; 3]>>,
	pub(super) tangents: Option<Vec<[f32; 4]>>,
	pub(super) bitangents: Option<Vec<[f32; 3]>>,
	pub(super) uvs: Option<Vec<[f32; 2]>>,
	pub(super) colors: Option<Vec<[f32; 4]>>,
	/// The level's triangles as the mesh stores them, already wound as the engine's front faces are.
	pub(super) triangles: Vec<[u16; 3]>,
}

/// Why a primitive that doesn't hold what its mesh describes can't be read, and how to fix it.
const UNREADABLE: &str = "The most likely cause is a mesh baked by another engine version. Bake the mesh again.";

/// Joins the values each detail level adds, coarsest level first, into one for each of `count` vertices, or returns
/// `None` when no level has any.
fn gather<T>(levels: impl Iterator<Item = impl Iterator<Item = T>>, count: usize) -> Result<Option<Vec<T>>, &'static str> {
	let mut values: Vec<T> = levels.flatten().collect();
	if values.is_empty() {
		return Ok(None);
	}
	if values.len() < count {
		return Err(UNREADABLE);
	}
	// Full detail's streams end with the vertices no triangle uses.
	values.truncate(count);
	Ok(Some(values))
}

/// Reads stored elements of `N` floats each.
fn floats<const N: usize>(stored: &[u8]) -> impl Iterator<Item = [f32; N]> {
	let components = stored.as_chunks::<4>().0.as_chunks::<N>().0.iter();
	components.map(|components| components.map(f32::from_le_bytes))
}

impl BakedPrimitive {
	/// Reads detail level `level` of `primitive` of `mesh` from the mesh's whole loaded `payload`. Level 0 is full
	/// detail.
	///
	/// Every vertex stream the primitive stores is read, except generated lightmap UVs, which a bake generates again for
	/// the geometry it makes. Returns the most likely cause and its fix for a primitive that can't be read: one that is
	/// skinned or animated by a node, or one whose payload doesn't hold what the mesh describes.
	pub fn read(mesh: &Mesh, primitive: &Primitive, payload: &[u8], level: u8) -> Result<Self, &'static str> {
		if primitive.skin.is_some() || primitive.transform_node.is_some() {
			return Err(
				"The most likely cause is that the mesh is skinned or animated, and repeated geometry never moves. Use a static mesh.",
			);
		}
		let detail = primitive.lods.get(level as usize).ok_or(UNREADABLE)?;
		let count = detail.vertex_count as usize;
		// Each level's vertex streams hold the vertices it adds to the coarser levels, so they are read coarsest first,
		// up to the level itself.
		let levels = || (level..primitive.lods.len() as u8).rev();
		let stored = |semantic| {
			levels().filter_map(move |level| mesh.stream_bytes(primitive, payload, Streams::Vertices(semantic), level))
		};
		// A level that keeps its pieces' area has positions of its own, for the same vertices.
		let own = mesh
			.stream_bytes(primitive, payload, Streams::LevelPositions, level)
			.map(|own| {
				let own = own.as_chunks().0.iter();
				own.map(|position| decode_position(position, mesh.position_step))
			});
		let positions = match own {
			Some(own) => gather(std::iter::once(own), count)?,
			None => gather(levels().filter_map(|level| mesh.positions(primitive, payload, level)), count)?,
		};
		let mut triangles = Vec::new();
		mesh.visit_triangles(primitive, payload, level, |triangle| triangles.push(triangle))
			.filter(|()| triangles.as_flattened().iter().all(|&vertex| (vertex as usize) < count))
			.ok_or(UNREADABLE)?;
		Ok(Self {
			material: primitive.material,
			radius: primitive.caster_radius.unwrap_or(primitive.bounding_sphere[3]),
			positions: positions.ok_or(UNREADABLE)?,
			normals: gather(levels().filter_map(|level| mesh.normals(primitive, payload, level)), count)?,
			tangents: gather(stored(VertexSemantics::Tangent).map(floats), count)?,
			bitangents: gather(stored(VertexSemantics::BiTangent).map(floats), count)?,
			uvs: gather(stored(VertexSemantics::UV).map(floats), count)?,
			colors: gather(stored(VertexSemantics::Color).map(floats), count)?,
			triangles,
		})
	}

	/// Returns how many vertices the primitive has.
	pub fn vertex_count(&self) -> usize {
		self.positions.len()
	}
}

/// The `ClusterPrimitive` struct is a [`MeshPrimitiveSource`] that holds one [`BakedPrimitive`] once at each of a
/// cluster's placements.
///
/// Push it into a [`MeshProcessorSession`](super::MeshProcessorSession) with the materials of the mesh the baked
/// primitive came from. The copies follow one another in the order of the placements, each with every attribute of
/// the baked primitive placed: positions moved, normals, tangents, and bitangents turned, and the rest copied. Its
/// iterators compute each value as they go, so repeating a primitive allocates nothing.
pub struct ClusterPrimitive<'a> {
	source: &'a BakedPrimitive,
	placements: &'a [Placement],
}

impl<'a> ClusterPrimitive<'a> {
	/// Repeats `source` once at each of `placements`.
	pub fn new(source: &'a BakedPrimitive, placements: &'a [Placement]) -> Self {
		Self { source, placements }
	}

	/// Returns one value for each vertex of every copy, from the baked primitive's `values` and how one copy places one
	/// of them.
	fn repeated<T: Copy, U>(
		&self,
		values: &'a [T],
		place: impl Fn(&Placement, T) -> U + 'a,
	) -> impl ExactSizeIterator<Item = Result<U, Infallible>> + 'a {
		let (placements, count) = (self.placements, values.len());
		(0..placements.len() * count).map(move |index| Ok(place(&placements[index / count], values[index % count])))
	}
}

impl MeshPrimitiveSource for ClusterPrimitive<'_> {
	type Error = Infallible;

	fn material_slot(&self) -> usize {
		self.source.material as usize
	}

	fn caster_radius(&self) -> Option<f32> {
		// Every copy's sphere is the baked sphere scaled, so the largest copy is the one scaled the most.
		let largest = self.placements.iter().map(Placement::largest_scale).fold(0.0, f32::max);
		Some(self.source.radius * largest)
	}

	fn indices(&self) -> Result<impl ExactSizeIterator<Item = Result<u32, Self::Error>> + '_, Self::Error> {
		let (triangles, count) = (&self.source.triangles, self.source.vertex_count());
		Ok((0..self.placements.len() * triangles.len() * 3).map(move |index| {
			let (copy, corner) = (index / (triangles.len() * 3), index % (triangles.len() * 3));
			let (triangle, mut corner) = (corner / 3, corner % 3);
			// Mesh processing swaps the last two corners of every triangle it receives, which the stored triangles
			// already had done. Swapping them back here returns them to how they were authored, and the processor's
			// swap restores the engine's winding. A mirrored copy is wound the other way by its placement, so it keeps
			// the stored order, which the processor's swap then turns back to face out.
			if !self.placements[copy].mirrors() && corner != 0 {
				corner = 3 - corner;
			}
			Ok((copy * count) as u32 + u32::from(triangles[triangle][corner]))
		}))
	}

	fn positions(&self) -> Result<impl ExactSizeIterator<Item = Result<Point<ModelSpace>, Self::Error>> + '_, Self::Error> {
		Ok(self.repeated(&self.source.positions, |placement, position| {
			let [x, y, z] = placement.point(position);
			Point::new(x, y, z)
		}))
	}

	fn normals(
		&self,
	) -> Result<Option<impl ExactSizeIterator<Item = Result<Vector<ModelSpace>, Self::Error>> + '_>, Self::Error> {
		// A normal scales by the inverse of the placement's scale, so it stays perpendicular to its surface.
		Ok(self.source.normals.as_deref().map(|normals| {
			self.repeated(normals, |placement, normal| {
				let [x, y, z] = placement.direction(normal, placement.scale.map(f32::recip));
				Vector::new(x, y, z)
			})
		}))
	}

	fn tangents(&self) -> Result<Option<impl ExactSizeIterator<Item = Result<[f32; 4], Self::Error>> + '_>, Self::Error> {
		// A tangent lies along its surface, so it scales as the surface does. Mirroring flips the bitangent's side.
		Ok(self.source.tangents.as_deref().map(|tangents| {
			self.repeated(tangents, |placement, [x, y, z, w]| {
				let [x, y, z] = placement.direction([x, y, z], placement.scale);
				[x, y, z, if placement.mirrors() { -w } else { w }]
			})
		}))
	}

	fn bitangents(
		&self,
	) -> Result<Option<impl ExactSizeIterator<Item = Result<Vector<ModelSpace>, Self::Error>> + '_>, Self::Error> {
		Ok(self.source.bitangents.as_deref().map(|bitangents| {
			self.repeated(bitangents, |placement, bitangent| {
				let [x, y, z] = placement.direction(bitangent, placement.scale);
				Vector::new(x, y, z)
			})
		}))
	}

	fn uvs(&self) -> Result<Option<impl ExactSizeIterator<Item = Result<[f32; 2], Self::Error>> + '_>, Self::Error> {
		Ok(self.source.uvs.as_deref().map(|uvs| self.repeated(uvs, |_, uv| uv)))
	}

	fn colors(&self) -> Result<Option<impl ExactSizeIterator<Item = Result<[f32; 4], Self::Error>> + '_>, Self::Error> {
		Ok(self
			.source
			.colors
			.as_deref()
			.map(|colors| self.repeated(colors, |_, color| color)))
	}

	fn vertex_skin(&self) -> Result<Option<impl ExactSizeIterator<Item = Result<VertexSkin, Self::Error>> + '_>, Self::Error> {
		// Repeated geometry never moves, so it has no skin.
		Ok(None::<std::iter::Empty<Result<VertexSkin, Self::Error>>>)
	}
}

#[cfg(test)]
mod tests {
	use std::convert::Infallible;

	use math::{Orientation, Point, Vector};

	use super::{BakedPrimitive, ClusterPrimitive, Placement};
	use crate::{
		ReferenceModel,
		processing::processors::mesh::{MeshPrimitiveSource, MeshProcessorSession, MeshSettings},
		resources::{ModelSpace, geometry::mesh::Mesh, shading::material::VariantModel},
		types::{AlphaMode, VertexComponent, VertexSemantics},
	};

	/// The `Quad` struct is a source of two triangles that face +Z, as authored, with normals and tangents.
	struct Quad;

	const QUAD: [[f32; 3]; 4] = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]];

	impl MeshPrimitiveSource for Quad {
		type Error = Infallible;

		fn material_slot(&self) -> usize {
			0
		}

		fn indices(&self) -> Result<impl ExactSizeIterator<Item = Result<u32, Self::Error>> + '_, Self::Error> {
			Ok([0, 1, 2, 0, 2, 3].into_iter().map(Ok))
		}

		fn positions(&self) -> Result<impl ExactSizeIterator<Item = Result<Point<ModelSpace>, Self::Error>> + '_, Self::Error> {
			Ok(QUAD.into_iter().map(|[x, y, z]| Ok(Point::new(x, y, z))))
		}

		fn normals(
			&self,
		) -> Result<Option<impl ExactSizeIterator<Item = Result<Vector<ModelSpace>, Self::Error>> + '_>, Self::Error> {
			Ok(Some((0..4).map(|_| Ok(Vector::new(0.0, 0.0, 1.0)))))
		}

		fn tangents(&self) -> Result<Option<impl ExactSizeIterator<Item = Result<[f32; 4], Self::Error>> + '_>, Self::Error> {
			Ok(Some((0..4).map(|_| Ok([1.0, 0.0, 0.0, 1.0]))))
		}
	}

	/// Bakes the primitives `push` pushes into a mesh with positions, normals, and tangents, and returns it with its
	/// payload.
	fn bake(push: impl FnOnce(&mut MeshProcessorSession)) -> (Mesh, Box<[u8]>) {
		let layout = [VertexSemantics::Position, VertexSemantics::Normal, VertexSemantics::Tangent]
			.map(VertexComponent::canonical)
			.to_vec();
		let mut session = MeshProcessorSession::new(layout, None, Vec::new(), MeshSettings::default());
		push(&mut session);
		finish(session)
	}

	/// Finishes `session` with one opaque material, and returns the mesh with its payload.
	fn finish(session: MeshProcessorSession) -> (Mesh, Box<[u8]>) {
		let variant = VariantModel {
			material: ReferenceModel::new_serialized("quad.material", 0, 0, Vec::new(), None),
			variables: Vec::new(),
			alpha_mode: AlphaMode::Opaque,
			double_sided: false,
			displacement_bound: 0.0,
		};
		let material = ReferenceModel::new_serialized("quad.variant", 0, 0, crate::to_vec(&variant).unwrap(), None);
		let processed = session.finish(&[material]);
		let model = processed.mesh;
		let mesh = Mesh {
			skeleton: None,
			skins: model.skins,
			vertex_components: model.vertex_components,
			position_step: model.position_step,
			streams: model.streams,
			materials: model.materials,
			primitives: model.primitives,
		};
		(mesh, processed.buffer)
	}

	/// Returns, for each triangle of `primitive`, the dot product of its face normal, by its stored winding, with its
	/// first corner's normal.
	fn facing(primitive: &BakedPrimitive) -> Vec<f32> {
		let normals = primitive.normals.as_ref().unwrap();
		primitive
			.triangles
			.iter()
			.map(|triangle| {
				let [a, b, c] = triangle.map(|index| primitive.positions[index as usize]);
				let (u, v) = (
					std::array::from_fn::<f32, 3, _>(|i| b[i] - a[i]),
					std::array::from_fn::<f32, 3, _>(|i| c[i] - a[i]),
				);
				let face = [
					u[1] * v[2] - u[2] * v[1],
					u[2] * v[0] - u[0] * v[2],
					u[0] * v[1] - u[1] * v[0],
				];
				let normal = normals[triangle[0] as usize];
				face.iter().zip(normal).map(|(f, n)| f * n).sum()
			})
			.collect()
	}

	/// The quad with positions alone.
	struct BareQuad;

	impl MeshPrimitiveSource for BareQuad {
		type Error = Infallible;

		fn material_slot(&self) -> usize {
			0
		}

		fn indices(&self) -> Result<impl ExactSizeIterator<Item = Result<u32, Self::Error>> + '_, Self::Error> {
			Quad.indices().map(|indices| indices.collect::<Vec<_>>().into_iter())
		}

		fn positions(&self) -> Result<impl ExactSizeIterator<Item = Result<Point<ModelSpace>, Self::Error>> + '_, Self::Error> {
			Quad.positions().map(|positions| positions.collect::<Vec<_>>().into_iter())
		}
	}

	#[test]
	fn each_primitive_reads_back_the_attributes_it_has() {
		let (mesh, payload) = bake(|session| {
			session.push_primitive(&Quad).unwrap();
			session.push_primitive(&BareQuad).unwrap();
		});
		let [quad, bare] =
			[0, 1].map(|index| BakedPrimitive::read(&mesh, &mesh.primitives[index], &payload, 0).expect("it should read back"));
		assert_eq!([quad.normals.is_some(), quad.tangents.is_some()], [true; 2]);
		assert_eq!([bare.normals.is_some(), bare.tangents.is_some()], [false; 2]);
		assert_eq!(bare.positions.len(), 4);
	}

	#[test]
	fn copies_are_placed_and_mirrored_copies_keep_facing_out() {
		let (quad, payload) = bake(|session| session.push_primitive(&Quad).unwrap());
		let source = BakedPrimitive::read(&quad, &quad.primitives[0], &payload, 0).unwrap();
		let turned = Orientation::try_from_axis_angle(
			Vector::<ModelSpace>::new(0.0, 1.0, 0.0).normalized().unwrap(),
			math::Radians::new(std::f32::consts::PI),
		)
		.unwrap();
		let placements = [
			Placement {
				position: [10.0, 0.0, 0.0],
				orientation: Orientation::identity(),
				scale: [1.0; 3],
			},
			// Mirrored along x and stretched along y.
			Placement {
				position: [0.0, 0.0, 5.0],
				orientation: turned,
				scale: [-1.0, 2.0, 1.0],
			},
		];
		let repeated = ClusterPrimitive::new(&source, &placements);
		assert_eq!(repeated.caster_radius(), Some(2.0 * source.radius));
		let (cluster, payload) = bake(|session| session.push_primitive(&repeated).unwrap());
		let cluster = BakedPrimitive::read(&cluster, &cluster.primitives[0], &payload, 0).unwrap();

		assert_eq!(cluster.vertex_count(), 2 * source.vertex_count());
		assert_eq!(cluster.triangles.len(), 2 * source.triangles.len());
		// Every triangle faces the way its normals point, as the quad's do.
		let expected = facing(&source)[0].signum();
		assert!(
			facing(&cluster).iter().all(|facing| facing.signum() == expected),
			"{:?}",
			facing(&cluster)
		);
		// The first copy is moved, and the second mirrored, stretched, turned half a turn about y, and moved.
		let corners = |filter: fn(&[f32; 3]) -> bool| {
			let mut corners: Vec<[f32; 3]> = cluster.positions.iter().copied().filter(filter).collect();
			corners.sort_by(|a, b| a.partial_cmp(b).unwrap());
			corners
		};
		// Stored positions and normals are rounded, to far less than this.
		let near =
			|a: &[[f32; 3]], b: &[[f32; 3]]| a.iter().flatten().zip(b.iter().flatten()).all(|(a, b)| (a - b).abs() < 1e-4);
		assert!(near(
			&corners(|p| p[0] >= 9.0),
			&[[10.0, 0.0, 0.0], [10.0, 1.0, 0.0], [11.0, 0.0, 0.0], [11.0, 1.0, 0.0]]
		));
		assert!(near(
			&corners(|p| p[0] < 9.0),
			&[[0.0, 0.0, 5.0], [0.0, 2.0, 5.0], [1.0, 0.0, 5.0], [1.0, 2.0, 5.0]]
		));
		// The mirrored copy faces -Z after its half turn, with its bitangent on the other side.
		let normals = cluster.normals.as_ref().unwrap();
		let tangents = cluster.tangents.as_ref().unwrap();
		for (index, position) in cluster.positions.iter().enumerate() {
			let (normal, tangent) = (normals[index], tangents[index]);
			if position[0] >= 9.0 {
				assert!(near(&[normal], &[[0.0, 0.0, 1.0]]) && tangent == [1.0, 0.0, 0.0, 1.0]);
			} else {
				assert!(near(&[normal], &[[0.0, 0.0, -1.0]]), "{normal:?}");
				assert!(
					near(&[[tangent[0], tangent[1], tangent[2]]], &[[1.0, 0.0, 0.0]]) && tangent[3] == -1.0,
					"{tangent:?}"
				);
			}
		}
	}

	/// The `Dome` struct is a smooth bump over a grid, with enough triangles to have coarser levels.
	struct Dome;

	const DOME_SIDE: u32 = 33;

	impl MeshPrimitiveSource for Dome {
		type Error = Infallible;

		fn material_slot(&self) -> usize {
			0
		}

		fn indices(&self) -> Result<impl ExactSizeIterator<Item = Result<u32, Self::Error>> + '_, Self::Error> {
			let quads = DOME_SIDE - 1;
			Ok((0..quads * quads * 6).map(move |index| {
				let (quad, corner) = (index / 6, index % 6);
				let first = quad / quads * DOME_SIDE + quad % quads;
				Ok(first + [0, 1, DOME_SIDE + 1, 0, DOME_SIDE + 1, DOME_SIDE][corner as usize])
			}))
		}

		fn positions(&self) -> Result<impl ExactSizeIterator<Item = Result<Point<ModelSpace>, Self::Error>> + '_, Self::Error> {
			Ok((0..DOME_SIDE * DOME_SIDE).map(|vertex| {
				let [x, y] = [vertex % DOME_SIDE, vertex / DOME_SIDE].map(|index| index as f32 / (DOME_SIDE - 1) as f32);
				Ok(Point::new(
					x,
					y,
					(x * std::f32::consts::PI).sin() * (y * std::f32::consts::PI).sin() * 0.3,
				))
			}))
		}

		fn normals(
			&self,
		) -> Result<Option<impl ExactSizeIterator<Item = Result<Vector<ModelSpace>, Self::Error>> + '_>, Self::Error> {
			Ok(Some((0..DOME_SIDE * DOME_SIDE).map(|_| Ok(Vector::new(0.0, 0.0, 1.0)))))
		}
	}

	#[test]
	fn every_detail_level_reads_back_as_its_own_surface() {
		let (dome, payload) = bake(|session| session.push_primitive(&Dome).unwrap());
		let primitive = &dome.primitives[0];
		assert!(primitive.lods.len() > 2, "the dome should have coarser levels");

		let mut finer = usize::MAX;
		for (level, lod) in primitive.lods.iter().enumerate() {
			let read = BakedPrimitive::read(&dome, primitive, &payload, level as u8).unwrap();
			assert_eq!(read.vertex_count(), lod.vertex_count as usize);
			assert!(
				read.triangles.len() < finer,
				"level {level} should have fewer triangles than the one before"
			);
			finer = read.triangles.len();
			// The surface covers the whole grid at every level, and faces the same way.
			let area: f32 = facing(&read).iter().sum::<f32>() / 2.0;
			assert!((area.abs() - 1.0).abs() < 1e-3, "level {level} covers {area}");
			// Every vertex lies on the dome.
			assert!(read.positions.iter().all(|&[x, y, z]| {
				let height = (x * std::f32::consts::PI).sin() * (y * std::f32::consts::PI).sin() * 0.3;
				(z - height).abs() < 1e-5
			}));
		}
		let coarsest = primitive.lods.len() as u8;
		assert!(BakedPrimitive::read(&dome, primitive, &payload, coarsest).is_err());
	}

	/// The `Faceted` struct is the dome with a flat normal for each triangle, so no two triangles share a vertex.
	struct Faceted;

	impl MeshPrimitiveSource for Faceted {
		type Error = Infallible;

		fn material_slot(&self) -> usize {
			0
		}

		fn indices(&self) -> Result<impl ExactSizeIterator<Item = Result<u32, Self::Error>> + '_, Self::Error> {
			Ok((0..Dome.indices()?.len() as u32).map(Ok))
		}

		fn positions(&self) -> Result<impl ExactSizeIterator<Item = Result<Point<ModelSpace>, Self::Error>> + '_, Self::Error> {
			let positions: Vec<_> = Dome.positions()?.map(|position| position.unwrap()).collect();
			Ok(Dome.indices()?.map(move |index| Ok(positions[index.unwrap() as usize])))
		}

		fn normals(
			&self,
		) -> Result<Option<impl ExactSizeIterator<Item = Result<Vector<ModelSpace>, Self::Error>> + '_>, Self::Error> {
			let corners: Vec<_> = self.positions()?.map(|position| position.unwrap()).collect();
			Ok(Some((0..corners.len()).map(move |corner| {
				let triangle = &corners[corner / 3 * 3..][..3];
				// The processor takes triangles whose edges' cross product points into the surface.
				let normal = (triangle[2] - triangle[0]).cross(triangle[1] - triangle[0]);
				Ok(normal.normalized().unwrap().into_vector())
			})))
		}
	}

	#[test]
	fn a_flat_shaded_primitive_has_coarser_levels() {
		let (dome, _) = bake(|session| session.push_primitive(&Faceted).unwrap());
		let levels = &dome.primitives[0].lods;
		assert!(levels.len() > 2, "{levels:?}");
		assert!(levels.last().unwrap().vertex_count * 4 < levels[0].vertex_count, "{levels:?}");
	}

	#[test]
	fn merged_placements_face_out_mirrored_or_not() {
		let (quad, payload) = bake(|session| session.push_primitive(&Quad).unwrap());
		let source = BakedPrimitive::read(&quad, &quad.primitives[0], &payload, 0).unwrap();
		let mut geometry = super::super::ProxyGeometry::default();
		for scale in [[1.0, 1.0, 1.0], [-1.0, 2.0, 1.0]] {
			let placement = Placement {
				position: [scale[0] * 5.0, 0.0, 0.0],
				orientation: Orientation::identity(),
				scale,
			};
			geometry.place(0, &source, &placement);
		}
		geometry.simplify(0.01);
		assert_eq!(geometry.triangle_count(), 4);

		let session = geometry.into_session(MeshSettings::default()).unwrap();
		let (proxy, payload) = finish(session);
		let proxy = BakedPrimitive::read(&proxy, &proxy.primitives[0], &payload, 0).unwrap();
		let expected = facing(&source)[0].signum();
		assert!(
			facing(&proxy).iter().all(|facing| facing.signum() == expected),
			"{:?}",
			facing(&proxy)
		);
	}

	#[test]
	fn a_reduced_surface_is_shaded_as_the_triangles_it_has_left() {
		let (dome, payload) = bake(|session| session.push_primitive(&Faceted).unwrap());
		let source = BakedPrimitive::read(&dome, &dome.primitives[0], &payload, 0).unwrap();
		let mut geometry = super::super::ProxyGeometry::default();
		for x in 0..3 {
			let position = [x as f32, 0.0, 0.0];
			geometry.place(
				0,
				&source,
				&Placement {
					position,
					..Placement::IDENTITY
				},
			);
		}
		let placed = geometry.triangle_count();
		geometry.simplify(0.02);
		geometry.join(0.1);
		assert!(
			(1..placed / 4).contains(&geometry.triangle_count()),
			"{}",
			geometry.triangle_count()
		);

		let (proxy, payload) = finish(geometry.into_session(MeshSettings::default()).unwrap());
		let proxy = BakedPrimitive::read(&proxy, &proxy.primitives[0], &payload, 0).unwrap();
		let normals = proxy.normals.as_ref().unwrap();
		let outward = facing(&source)[0].signum();
		for triangle in &proxy.triangles {
			let [a, b, c] = triangle.map(|vertex| {
				let [x, y, z] = proxy.positions[vertex as usize];
				Point::<ModelSpace>::new(x, y, z)
			});
			let face = (b - a).cross(c - a);
			for &corner in triangle {
				let [x, y, z] = normals[corner as usize];
				let cosine = Vector::new(x, y, z).dot(face) / face.length() * outward;
				// Only triangles within 45 degrees add to a corner's normal, so it never leans further than that.
				assert!(cosine > 0.7, "{cosine}");
			}
		}
	}
}
