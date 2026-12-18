//! Merging many placed meshes into the one simplified mesh that stands in for them from afar.
//!
//! The [proxy rules](/docs/reference/assets/levels#proxies) define the result. [`level_within`] only picks the detail
//! level a placement contributes. [`ProxyGeometry`] only merges and simplifies what it's given. Which placements it
//! gets, at what error, and when to try again with a larger one is up to the bake of a level's cells.

use std::convert::Infallible;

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

/// The `ProxyGeometry` struct gathers the geometry of many placed meshes into one mesh with a primitive for each
/// material.
///
/// Add every placement with [`Self::place`], reduce the result with [`Self::simplify`], check it with
/// [`Self::triangle_count`], and bake it with [`Self::into_session`].
#[derive(Default)]
pub struct ProxyGeometry {
	primitives: Vec<MergedPrimitive>,
}

/// The `MergedPrimitive` struct holds every placed triangle of one material.
///
/// An attribute is empty while no placement had it, and may be shorter than the positions when only the latest ones
/// didn't. [`Self::pad`] gives the vertices without it a neutral value.
#[derive(Default)]
struct MergedPrimitive {
	material: usize,
	/// The radius of the largest placement merged in.
	caster_radius: f32,
	/// Three indices for each triangle, wound as [`MeshPrimitiveSource::indices`] asks for.
	indices: Vec<u32>,
	positions: Vec<[f32; 3]>,
	normals: Vec<[f32; 3]>,
	tangents: Vec<[f32; 4]>,
	uvs: Vec<[f32; 2]>,
	colors: Vec<[f32; 4]>,
}

/// What a vertex without an attribute gets when others of its primitive have it.
const NO_NORMAL: [f32; 3] = [0.0, 1.0, 0.0];
const NO_TANGENT: [f32; 4] = [1.0, 0.0, 0.0, 1.0];
const NO_UV: [f32; 2] = [0.0; 2];
const NO_COLOR: [f32; 4] = [1.0; 4];

impl ProxyGeometry {
	/// Adds `source`, drawn with material slot `material`, where `placement` puts it.
	///
	/// Positions, normals, and tangents are transformed, and a mirrored placement's triangles keep facing out.
	pub fn place(&mut self, material: usize, source: &BakedPrimitive, placement: &Placement) {
		let index = self
			.primitives
			.iter()
			.position(|primitive| primitive.material == material)
			.unwrap_or_else(|| {
				self.primitives.push(MergedPrimitive {
					material,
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
		append(&mut merged.normals, first, NO_NORMAL, source.normals.as_deref(), |normal| {
			placement.direction(normal, inverse_scale)
		});
		append(
			&mut merged.tangents,
			first,
			NO_TANGENT,
			source.tangents.as_deref(),
			|[x, y, z, w]| {
				let [x, y, z] = placement.direction([x, y, z], placement.scale);
				[x, y, z, if mirrored { -w } else { w }]
			},
		);
		append(&mut merged.uvs, first, NO_UV, source.uvs.as_deref(), |uv| uv);
		append(&mut merged.colors, first, NO_COLOR, source.colors.as_deref(), |color| color);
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
		// Every primitive of a mesh has the same attributes, so one that any primitive has is padded in the others.
		let mut declare = |semantic, declared: bool| {
			if declared {
				layout.push(VertexComponent::canonical(semantic));
			}
			declared
		};
		let any = |has: fn(&MergedPrimitive) -> bool| self.primitives.iter().any(has);
		let normals = declare(VertexSemantics::Normal, any(|primitive| !primitive.normals.is_empty()));
		let tangents = declare(VertexSemantics::Tangent, any(|primitive| !primitive.tangents.is_empty()));
		let uvs = declare(VertexSemantics::UV, any(|primitive| !primitive.uvs.is_empty()));
		let colors = declare(VertexSemantics::Color, any(|primitive| !primitive.colors.is_empty()));

		let mut session = MeshProcessorSession::new(layout, None, Vec::new(), settings);
		for primitive in &mut self.primitives {
			primitive.pad(normals, tangents, uvs, colors);
			session.push_primitive(&*primitive).map_err(|error| format!("{error:?}"))?;
			// Its vertices now live in the session, so a large proxy doesn't hold them twice.
			*primitive = MergedPrimitive::default();
		}
		Ok(session)
	}
}

/// Appends each of `values`, placed by `place`, to the attribute `merged` of a primitive that had `first` vertices
/// before them. Vertices before them that don't have the attribute get `neutral`.
fn append<T: Copy>(merged: &mut Vec<T>, first: usize, neutral: T, values: Option<&[T]>, place: impl Fn(T) -> T) {
	if let Some(values) = values {
		merged.resize(first, neutral);
		merged.extend(values.iter().map(|&value| place(value)));
	}
}

impl MergedPrimitive {
	/// Gives every vertex each attribute whose flag is set, with a neutral value where it has none.
	fn pad(&mut self, normals: bool, tangents: bool, uvs: bool, colors: bool) {
		let count = |wanted| if wanted { self.positions.len() } else { 0 };
		self.normals.resize(count(normals), NO_NORMAL);
		self.tangents.resize(count(tangents), NO_TANGENT);
		self.uvs.resize(count(uvs), NO_UV);
		self.colors.resize(count(colors), NO_COLOR);
	}

	/// Replaces the triangles with `indices` and keeps only the vertices they use, in first-use order.
	fn keep(&mut self, mut indices: Vec<u32>) {
		self.pad(
			!self.normals.is_empty(),
			!self.tangents.is_empty(),
			!self.uvs.is_empty(),
			!self.colors.is_empty(),
		);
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
		fn gather<T: Copy>(values: &mut Vec<T>, order: &[u32]) {
			if !values.is_empty() {
				*values = order.iter().map(|&vertex| values[vertex as usize]).collect();
			}
		}
		gather(&mut self.positions, &order);
		gather(&mut self.normals, &order);
		gather(&mut self.tangents, &order);
		gather(&mut self.uvs, &order);
		gather(&mut self.colors, &order);
		indices.shrink_to_fit();
		self.indices = indices;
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
