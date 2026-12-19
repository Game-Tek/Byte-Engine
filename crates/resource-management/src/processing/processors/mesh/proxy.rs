//! Merging many placed meshes into the one simplified mesh that stands in for them from afar.
//!
//! The [proxy rules](/docs/reference/assets/levels#proxies) define the result. [`level_within`] only picks the detail
//! level a placement contributes. [`ProxyGeometry`] only merges and simplifies what it's given. Which placements it
//! gets, at what error, and when to try again with a larger one is up to the bake of a level's cells.

use std::{collections::HashMap, convert::Infallible};

use math::{Point, Vector};

use super::{BakedPrimitive, MeshPrimitiveSource, MeshProcessorSession, MeshSettings, Placement};
use crate::{
	resources::{ModelSpace, geometry::mesh::Primitive},
	types::{VertexComponent, VertexSemantics},
};

/// Returns the coarsest detail level of `primitive` whose error is at most `error`, in the mesh's own units, or `None`
/// for a primitive that isn't part of the mesh's full detail, such as a billboard or an impostor that takes over from
/// the others at a distance.
///
/// Next, read the level with [`BakedPrimitive::read`].
pub fn level_within(primitive: &Primitive, error: f32) -> Option<u8> {
	// Errors never fall from one level to the next, and only a primitive that takes over starts above zero.
	if primitive.lods.first()?.error > 0.0 {
		return None;
	}
	primitive
		.lods
		.iter()
		.rposition(|level| level.error <= error)
		.map(|level| level as u8)
}

/// The `ProxyGeometry` struct gathers the geometry of many placed meshes into one mesh, with a primitive for
/// each material and set of vertex attributes.
///
/// Add every placement with [`Self::place`], reduce the result with [`Self::simplify`], check it with
/// [`Self::triangle_count`], and bake it with [`Self::into_session`].
#[derive(Default)]
pub struct ProxyGeometry {
	primitives: Vec<MergedPrimitive>,
}

/// The `MergedPrimitive` struct holds every placed triangle of one material whose vertices have the same attributes.
///
/// Each attribute has a value for every vertex, or is empty when the primitive's sources don't have it.
#[derive(Default)]
struct MergedPrimitive {
	material: usize,
	/// Whether its vertices have normals, tangents, UVs, and colors.
	attributes: [bool; 4],
	/// The radius of the largest placement merged in.
	caster_radius: f32,
	/// Three indices for each triangle, wound as [`MeshPrimitiveSource::indices`] asks for.
	indices: Vec<u32>,
	positions: Vec<[f32; 3]>,
	normals: Vec<[f32; 3]>,
	tangents: Vec<[f32; 4]>,
	uvs: Vec<[f32; 2]>,
	colors: Vec<[f32; 4]>,
	/// Whether it lost triangles, so its normals are those of surfaces that are gone.
	reduced: bool,
}

/// The cosine of the largest angle between two triangles that are shaded as one smooth surface: 45 degrees.
const SMOOTH_COSINE: f32 = std::f32::consts::FRAC_1_SQRT_2;

impl ProxyGeometry {
	/// Adds `source`, drawn with material slot `material`, where `placement` puts it.
	///
	/// Positions, normals, and tangents are transformed, and a mirrored placement's triangles keep facing out.
	pub fn place(&mut self, material: usize, source: &BakedPrimitive, placement: &Placement) {
		let attributes = [
			source.normals.is_some(),
			source.tangents.is_some(),
			source.uvs.is_some(),
			source.colors.is_some(),
		];
		let index = self
			.primitives
			.iter()
			.position(|primitive| primitive.material == material && primitive.attributes == attributes)
			.unwrap_or_else(|| {
				self.primitives.push(MergedPrimitive {
					material,
					attributes,
					..MergedPrimitive::default()
				});
				self.primitives.len() - 1
			});
		let merged = &mut self.primitives[index];
		let first = merged.positions.len();
		let mirrored = placement.mirrors();

		merged.caster_radius = merged.caster_radius.max(source.radius * placement.largest_scale());
		// Mesh processing swaps the last two corners of every triangle it receives, which the stored triangles already
		// had done, so they're swapped back. A mirrored copy is wound the other way by its placement and stays.
		merged.indices.extend(source.triangles.iter().flat_map(|&[a, b, c]| {
			let triangle = if mirrored { [a, b, c] } else { [a, c, b] };
			triangle.map(|corner| first as u32 + u32::from(corner))
		}));
		merged
			.positions
			.extend(source.positions.iter().map(|&position| placement.point(position)));
		// A normal scales by the inverse of the placement's scale, so it stays perpendicular to its surface.
		let inverse_scale = placement.scale.map(f32::recip);
		let normals = source.normals.iter().flatten();
		merged
			.normals
			.extend(normals.map(|&normal| placement.direction(normal, inverse_scale)));
		merged.tangents.extend(source.tangents.iter().flatten().map(|&[x, y, z, w]| {
			let [x, y, z] = placement.direction([x, y, z], placement.scale);
			[x, y, z, if mirrored { -w } else { w }]
		}));
		merged.uvs.extend(source.uvs.iter().flatten());
		merged.colors.extend(source.colors.iter().flatten());
	}

	/// Returns how many triangles the geometry has.
	pub fn triangle_count(&self) -> usize {
		self.primitives.iter().map(|primitive| primitive.indices.len() / 3).sum()
	}

	/// Removes as many triangles as it can while the surface moves by at most `error`, keeping the pieces it's made of
	/// apart, and drops pieces smaller than `error`.
	///
	/// When too many triangles are left, call [`Self::join`] next.
	pub fn simplify(&mut self, error: f32) {
		self.reduce(|primitive, positions| {
			// Permissive lets edges collapse across seams in the attributes, without which flat-shaded geometry, where
			// every edge is a seam, hardly simplifies. Prune lets whole pieces smaller than the error go.
			let options = meshopt::SimplifyOptions::Permissive
				| meshopt::SimplifyOptions::Prune
				| meshopt::SimplifyOptions::ErrorAbsolute;
			meshopt::simplify(&primitive.indices, positions, 0, error, options, None)
		});
	}

	/// Merges vertices that are within about `error` of each other, whatever pieces they belong to, which is what a
	/// proxy of many small pieces needs: none of them can lose more triangles without disappearing, but a heap of them
	/// can.
	///
	/// The surface is no longer whole up close, so call it only after [`Self::simplify`] leaves too many triangles.
	pub fn join(&mut self, error: f32) {
		self.reduce(|primitive, positions| {
			// This simplifier only measures relative to the geometry's extent.
			let relative = error / meshopt::simplify_scale(positions);
			meshopt::simplify_sloppy(&primitive.indices, positions, 0, relative, None)
		});
	}

	/// Replaces each primitive's triangles with the ones `reduced` returns, and drops the vertices and the primitives
	/// left without any. Geometry that would disappear altogether stays as it is.
	fn reduce(&mut self, reduced: impl Fn(&MergedPrimitive, &meshopt::VertexDataAdapter<'_>) -> Vec<u32>) {
		let simplified: Vec<Vec<u32>> = self
			.primitives
			.iter()
			.map(|primitive| {
				let positions = meshopt::VertexDataAdapter::new(bytemuck::cast_slice(&primitive.positions), 12, 0)
					.expect("positions are three tightly packed floats");
				reduced(primitive, &positions)
			})
			.collect();
		if simplified.iter().all(Vec::is_empty) {
			return;
		}
		for (primitive, indices) in self.primitives.iter_mut().zip(simplified) {
			primitive.keep(indices);
		}
		self.primitives.retain(|primitive| !primitive.indices.is_empty());
	}

	/// Starts the bake of the geometry as one mesh with `settings`, whose primitives name the material slots that
	/// [`Self::place`] received.
	///
	/// Next, store the session as any model's, with the material of each slot.
	pub fn into_session(mut self, settings: MeshSettings) -> Result<MeshProcessorSession, String> {
		let mut layout = vec![VertexComponent::canonical(VertexSemantics::Position)];
		let semantics = [
			VertexSemantics::Normal,
			VertexSemantics::Tangent,
			VertexSemantics::UV,
			VertexSemantics::Color,
		];
		for (attribute, semantic) in semantics.into_iter().enumerate() {
			if self.primitives.iter().any(|primitive| primitive.attributes[attribute]) {
				layout.push(VertexComponent::canonical(semantic));
			}
		}

		let mut session = MeshProcessorSession::new(layout, None, Vec::new(), settings);
		for primitive in &mut self.primitives {
			if primitive.reduced && !primitive.normals.is_empty() {
				primitive.shade();
			}
			session.push_primitive(&*primitive).map_err(|error| format!("{error:?}"))?;
			// Its vertices now live in the session, so a large proxy doesn't hold them twice.
			*primitive = MergedPrimitive::default();
		}
		Ok(session)
	}
}

impl MergedPrimitive {
	/// Replaces the triangles with `indices` and keeps only the vertices they use, in first-use order.
	fn keep(&mut self, mut indices: Vec<u32>) {
		const UNUSED: u32 = u32::MAX;
		let mut remap = vec![UNUSED; self.positions.len()];
		let mut order = Vec::new();
		for index in &mut indices {
			let vertex = &mut remap[*index as usize];
			if *vertex == UNUSED {
				*vertex = order.len() as u32;
				order.push(*index);
			}
			*index = *vertex;
		}
		gather(&mut self.positions, &order);
		gather(&mut self.normals, &order);
		gather(&mut self.tangents, &order);
		gather(&mut self.uvs, &order);
		gather(&mut self.colors, &order);
		indices.shrink_to_fit();
		self.reduced |= indices.len() < self.indices.len();
		self.indices = indices;
	}

	/// Replaces every normal with one that fits the triangles that are left, and splits the vertices where they meet at
	/// an edge.
	///
	/// A reduced surface keeps the vertices of the one it was made from. Their normals no longer fit it, which shades
	/// flat walls with gradients and whole pieces too dark.
	fn shade(&mut self) {
		let positions = meshopt::VertexDataAdapter::new(bytemuck::cast_slice(&self.positions), 12, 0)
			.expect("positions are three tightly packed floats");
		let welded = meshopt::generate_position_remap(&positions);
		// Twice each triangle's area along its normal. The processor takes triangles whose edges' own cross product points
		// into the surface, so the edges go in the other order to point out of it. The length makes larger triangles
		// weigh more where several meet.
		let faces: Vec<Vector<ModelSpace>> = self
			.indices
			.as_chunks::<3>()
			.0
			.iter()
			.map(|triangle| {
				let [a, b, c] = triangle.map(|vertex| {
					let [x, y, z] = self.positions[vertex as usize];
					Point::<ModelSpace>::new(x, y, z)
				});
				(c - a).cross(b - a)
			})
			.collect();
		// The triangles at each position, all in one list: those of a position end where the next one's start.
		let mut starts = vec![0u32; self.positions.len() + 1];
		for &vertex in &self.indices {
			starts[welded[vertex as usize] as usize + 1] += 1;
		}
		for position in 1..starts.len() {
			starts[position] += starts[position - 1];
		}
		let mut next = starts.clone();
		let mut touching = vec![0u32; self.indices.len()];
		for (corner, &vertex) in self.indices.iter().enumerate() {
			let slot = &mut next[welded[vertex as usize] as usize];
			touching[*slot as usize] = (corner / 3) as u32;
			*slot += 1;
		}

		let mut split = HashMap::<(u32, [u32; 3]), u32>::with_capacity(self.positions.len());
		let mut order = Vec::with_capacity(self.positions.len());
		let mut normals = Vec::with_capacity(self.positions.len());
		for (corner, index) in self.indices.iter_mut().enumerate() {
			let face = faces[corner / 3];
			let position = welded[*index as usize] as usize;
			let mut sum = Vector::<ModelSpace>::new(0.0, 0.0, 0.0);
			for &other in &touching[starts[position] as usize..starts[position + 1] as usize] {
				let other = faces[other as usize];
				if face.dot(other) >= SMOOTH_COSINE * face.length() * other.length() {
					sum += other;
				}
			}
			// Only a triangle without area has no normal, and it doesn't show.
			let normal = sum
				.normalized()
				.map_or([0.0, 1.0, 0.0], |normal| normal.into_vector().to_array());
			*index = *split.entry((*index, normal.map(f32::to_bits))).or_insert_with(|| {
				order.push(*index);
				normals.push(normal);
				order.len() as u32 - 1
			});
		}
		gather(&mut self.positions, &order);
		gather(&mut self.tangents, &order);
		gather(&mut self.uvs, &order);
		gather(&mut self.colors, &order);
		self.normals = normals;
	}
}

/// Replaces an attribute with its values for the vertices `order` lists, unless no vertex has it.
fn gather<T: Copy>(values: &mut Vec<T>, order: &[u32]) {
	if !values.is_empty() {
		*values = order.iter().map(|&vertex| values[vertex as usize]).collect();
	}
}

/// Lends `values` as a source's attribute stream, or no stream when there are none.
fn stream<T: Copy>(values: &[T]) -> Option<impl ExactSizeIterator<Item = Result<T, Infallible>> + '_> {
	(!values.is_empty()).then(|| values.iter().map(|&value| Ok(value)))
}

impl MeshPrimitiveSource for MergedPrimitive {
	type Error = Infallible;

	fn material_slot(&self) -> usize {
		self.material
	}

	fn caster_radius(&self) -> Option<f32> {
		Some(self.caster_radius)
	}

	fn indices(&self) -> Result<impl ExactSizeIterator<Item = Result<u32, Self::Error>> + '_, Self::Error> {
		Ok(self.indices.iter().map(|&index| Ok(index)))
	}

	fn positions(&self) -> Result<impl ExactSizeIterator<Item = Result<Point<ModelSpace>, Self::Error>> + '_, Self::Error> {
		Ok(self.positions.iter().map(|&[x, y, z]| Ok(Point::new(x, y, z))))
	}

	fn normals(
		&self,
	) -> Result<Option<impl ExactSizeIterator<Item = Result<Vector<ModelSpace>, Self::Error>> + '_>, Self::Error> {
		Ok(stream(&self.normals).map(|normals| normals.map(|normal| normal.map(|[x, y, z]| Vector::new(x, y, z)))))
	}

	fn tangents(&self) -> Result<Option<impl ExactSizeIterator<Item = Result<[f32; 4], Self::Error>> + '_>, Self::Error> {
		Ok(stream(&self.tangents))
	}

	fn uvs(&self) -> Result<Option<impl ExactSizeIterator<Item = Result<[f32; 2], Self::Error>> + '_>, Self::Error> {
		Ok(stream(&self.uvs))
	}

	fn colors(&self) -> Result<Option<impl ExactSizeIterator<Item = Result<[f32; 4], Self::Error>> + '_>, Self::Error> {
		Ok(stream(&self.colors))
	}
}

#[cfg(test)]
mod tests {
	use super::*;
	use crate::{ReferenceModel, resources::shading::material::VariantModel, types::Streams};

	#[test]
	fn surfaces_with_and_without_normals_stay_in_primitives_of_their_own() {
		let source = |normals| BakedPrimitive {
			material: 0,
			triangles: vec![[0, 1, 2]],
			positions: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
			normals,
			tangents: None,
			bitangents: None,
			uvs: None,
			colors: None,
			radius: 1.0,
		};
		let placement = |x| Placement {
			position: [x, 0.0, 0.0],
			..Placement::IDENTITY
		};
		let mut geometry = ProxyGeometry::default();
		geometry.place(0, &source(Some(vec![[0.0, 0.0, 1.0]; 3])), &placement(0.0));
		geometry.place(0, &source(None), &placement(2.0));
		geometry.place(0, &source(None), &placement(4.0));

		let material = ReferenceModel::<VariantModel>::new_serialized("gray.variant", 0, 0, Vec::new(), None);
		let proxy = geometry.into_session(MeshSettings::default()).unwrap().finish(&[material]);

		let primitives = proxy.mesh.primitives.iter().map(|primitive| {
			let normals = primitive.stream(Streams::Vertices(VertexSemantics::Normal), 0);
			(primitive.vertex_count, normals.is_some())
		});
		assert_eq!(primitives.collect::<Vec<_>>(), [(3, true), (6, false)]);
	}
}
