//! Baked hulls: simple convex geometry that stands in for a model wherever its shape matters and its looks don't.
//!
//! A model bakes each of its hull sets into one [`Hull`], named `<model>#hulls/<set>`. Request it by that ID and
//! read its [`Hull::pieces`] to build whatever the reader needs, such as a collision shape. A hull is small, so
//! all of it lives in the resource's metadata and it has no payload to load.

use math::{AABB, Point, convex_hull::convex_hull_surface};

use crate::resources::ModelSpace;

/// The fragment prefix of every hull's ID, as in `wall.glb#hulls/collision`, which tells a link to a hull from a link
/// to any other resource.
pub const HULL_FRAGMENT_PREFIX: &str = "hulls/";

/// The most pieces one hull holds.
pub const MAX_HULL_PIECES: usize = 256;

/// The most corners one piece holds, which lets a triangle name its corners with 16 bits.
pub const MAX_PIECE_VERTICES: usize = 1 << 16;

/// The `Hull` struct gives systems that need a model's shape, such as physics, a set of convex pieces to read
/// instead of the mesh the model draws.
///
/// Build one with [`Hull::default`] and [`Hull::push_piece`] in an asset handler, or request a baked one and walk
/// [`Hull::pieces`].
#[derive(
	Debug, Clone, PartialEq, Default, serde::Serialize, serde::Deserialize, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize,
)]
pub struct Hull {
	/// Where each piece's corners and triangles are.
	pub pieces: Vec<HullPiece>,
	/// The corners of every piece, one piece after another, in the model's space.
	pub vertices: Vec<[f32; 3]>,
	/// The surface of every piece, one piece after another. Each index counts from its piece's first corner.
	pub triangles: Vec<[u16; 3]>,
}

/// The `HullPiece` struct locates one convex piece in its [`Hull`]'s corners and triangles.
#[derive(
	Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize,
)]
pub struct HullPiece {
	/// The index of the piece's first corner in [`Hull::vertices`].
	pub first_vertex: u32,
	/// How many corners the piece has.
	pub vertex_count: u32,
	/// The index of the piece's first triangle in [`Hull::triangles`].
	pub first_triangle: u32,
	/// How many triangles the piece has.
	pub triangle_count: u32,
	/// The box around the piece.
	pub bounding_box: AABB<ModelSpace>,
}

/// The `HullPieceView` struct lends one piece's geometry to a reader of [`Hull::pieces`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HullPieceView<'a> {
	/// The piece's corners. None lies inside the piece or within one of its flat sides.
	pub vertices: &'a [[f32; 3]],
	/// The piece's closed surface, as indices into `vertices`, wound so each normal points out.
	pub triangles: &'a [[u16; 3]],
	/// The box around the piece.
	pub bounding_box: AABB<ModelSpace>,
}

/// The `HullPieceError` enum says why a set of points can't become a piece of a [`Hull`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HullPieceError {
	/// A coordinate isn't finite, or the points don't enclose a volume.
	NoVolume,
	/// The piece would have more than [`MAX_PIECE_VERTICES`] corners.
	TooManyVertices,
	/// The hull already has [`MAX_HULL_PIECES`] pieces.
	TooManyPieces,
}

impl std::fmt::Display for HullPieceError {
	fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
		match self {
			Self::NoVolume => write!(
				formatter,
				"its points don't enclose a volume. The most likely cause is flat geometry, such as a single quad, or a position that isn't finite. Give the piece at least four points that aren't coplanar"
			),
			Self::TooManyVertices => write!(
				formatter,
				"its convex hull has more than {MAX_PIECE_VERTICES} corners. The most likely cause is a finely tessellated round shape. Model the piece with fewer vertices"
			),
			Self::TooManyPieces => write!(
				formatter,
				"the set already has {MAX_HULL_PIECES} pieces. The most likely cause is a set that covers a whole level. Split it into several sets"
			),
		}
	}
}

impl Hull {
	/// Adds the convex hull of `points` as the next piece.
	///
	/// The points can be any cloud, such as every vertex of a mesh: only the corners of their hull are kept.
	pub fn push_piece(&mut self, points: &[Point<ModelSpace>]) -> Result<(), HullPieceError> {
		if self.pieces.len() == MAX_HULL_PIECES {
			return Err(HullPieceError::TooManyPieces);
		}
		let (corners, triangles) = convex_hull_surface(points).ok_or(HullPieceError::NoVolume)?;
		if corners.len() > MAX_PIECE_VERTICES {
			return Err(HullPieceError::TooManyVertices);
		}

		let mut bounding_box = AABB::new(corners[0], corners[0]);
		for corner in &corners[1..] {
			bounding_box = bounding_box.union(&AABB::new(*corner, *corner));
		}
		self.pieces.push(HullPiece {
			first_vertex: self.vertices.len() as u32,
			vertex_count: corners.len() as u32,
			first_triangle: self.triangles.len() as u32,
			triangle_count: triangles.len() as u32,
			bounding_box,
		});
		self.vertices.extend(corners.iter().map(|corner| corner.to_array()));
		// The corner count was checked above, so every index fits.
		self.triangles
			.extend(triangles.iter().map(|triangle| triangle.map(|corner| corner as u16)));
		Ok(())
	}

	/// Returns each piece's geometry, in the order the pieces were added.
	pub fn pieces(&self) -> impl ExactSizeIterator<Item = HullPieceView<'_>> + '_ {
		self.pieces.iter().map(|piece| {
			let (vertex, triangle) = (piece.first_vertex as usize, piece.first_triangle as usize);
			HullPieceView {
				vertices: &self.vertices[vertex..vertex + piece.vertex_count as usize],
				triangles: &self.triangles[triangle..triangle + piece.triangle_count as usize],
				bounding_box: piece.bounding_box,
			}
		})
	}

	/// Returns the box around every piece, or `None` for a hull without pieces.
	pub fn bounding_box(&self) -> Option<AABB<ModelSpace>> {
		self.pieces
			.iter()
			.map(|piece| piece.bounding_box)
			.reduce(|all, piece| all.union(&piece))
	}
}

super::super::impl_direct_resource!(Hull, "Hull");

#[cfg(test)]
mod tests {
	use super::*;

	/// Returns the corners of a box from `min` to `max`.
	fn corners(min: [f32; 3], max: [f32; 3]) -> Vec<Point<ModelSpace>> {
		(0..8u32)
			.map(|corner| {
				Point::from_array(std::array::from_fn(|axis| {
					if corner >> axis & 1 == 0 { min[axis] } else { max[axis] }
				}))
			})
			.collect()
	}

	#[test]
	fn pieces_keep_their_own_corners_and_order() {
		let mut hull = Hull::default();
		hull.push_piece(&corners([0.0; 3], [1.0; 3])).unwrap();
		// A point inside the second box isn't one of its corners.
		let mut second = corners([2.0, 0.0, 0.0], [3.0, 4.0, 1.0]);
		second.push(Point::new(2.5, 2.0, 0.5));
		hull.push_piece(&second).unwrap();

		let pieces: Vec<_> = hull.pieces().collect();

		assert_eq!(pieces.len(), 2);
		for piece in &pieces {
			assert_eq!(piece.vertices.len(), 8);
			assert_eq!(piece.triangles.len(), 12);
			assert!(
				piece
					.triangles
					.iter()
					.flatten()
					.all(|&corner| (corner as usize) < piece.vertices.len())
			);
		}
		assert!(pieces[0].vertices.iter().all(|corner| corner[0] <= 1.0));
		assert!(pieces[1].vertices.iter().all(|corner| corner[0] >= 2.0));
		let bounds = hull.bounding_box().unwrap();
		assert_eq!(bounds.min().to_array(), [0.0, 0.0, 0.0]);
		assert_eq!(bounds.max().to_array(), [3.0, 4.0, 1.0]);
	}

	#[test]
	fn flat_points_are_not_a_piece() {
		let mut hull = Hull::default();
		let flat = corners([0.0; 3], [1.0, 0.0, 1.0]);

		assert_eq!(hull.push_piece(&flat), Err(HullPieceError::NoVolume));
		assert!(hull.pieces.is_empty() && hull.vertices.is_empty());
	}
}
