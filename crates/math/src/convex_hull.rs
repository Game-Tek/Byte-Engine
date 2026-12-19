//! Convex hulls of point clouds, on a grid of whole numbers so no rounding decides which side of a face a point is on.
//!
//! Call [`convex_hull_surface`] for the corners and triangles of a hull. The face and grid types are public for
//! code that grows a hull one corner at a time with [`add_corner`], such as a penetration search.

use crate::{Point, is_finite};

/// The corners of a convex solid and its triangles, each naming three corners, as [`convex_hull_surface`] returns
/// them.
pub type HullSurface<Space> = (Vec<Point<Space>>, Vec<[u32; 3]>);

/// Returns the corners and the surface of the smallest convex solid that holds `points`.
///
/// The corners are a subset of `points`: none lies inside the solid or within one of its flat sides. Each triangle
/// names three corners, wound so `(b - a) x (c - a)` points out of the solid. Returns `None` when a coordinate isn't
/// finite or the points don't enclose a volume, which needs four that aren't coplanar.
///
/// Use it to bake a hull from a mesh's positions, or as the first step of building a collision shape.
pub fn convex_hull_surface<Space>(points: &[Point<Space>]) -> Option<HullSurface<Space>> {
	if points.len() < 4 {
		return None;
	}
	// Faces name points with a `u32`.
	let count = u32::try_from(points.len()).ok()?;
	let (grid, tolerance) = snap_to_grid(points)?;
	let grid = grid.as_slice();
	let (mut faces, anchor) = build_tetrahedron(grid, tolerance)?;

	// Incremental quickhull on exact integer grid coordinates so visible-face patches always have one clean rim.
	let mut outside: Vec<Outsider> = (0..count)
		.filter_map(|point| {
			furthest_face(&faces, grid[point as usize], tolerance).map(|(face, height)| Outsider { point, face, height })
		})
		.collect();
	let mut rim: Vec<[u32; 2]> = Vec::new();
	let mut moved: Vec<u32> = Vec::new();
	let mut heights: Vec<f64> = Vec::new();

	while let Some(start) = outside.iter().max_by(|left, right| left.height.total_cmp(&right.height)) {
		// Pick the furthest point from a face with outsiders; no point is further that way, so it is a final corner.
		let face = faces[start.face as usize];
		let (index, _) = most_extreme(
			outside.len(),
			|index| face.height(grid[outside[index].point as usize]),
			|index| distance_squared(anchor, grid[outside[index].point as usize]),
			tolerance,
			&mut heights,
		)?;
		let eye = outside.swap_remove(index).point;
		moved.clear();
		add_corner(&mut faces, |point| grid[point as usize], eye, &mut rim, |to| moved.push(to));

		// A point that was above a removed face may be above any other face now, or inside the hull.
		outside.retain_mut(|outsider| {
			let face = moved[outsider.face as usize];
			if face != REMOVED {
				outsider.face = face;
				return true;
			}
			let Some((face, height)) = furthest_face(&faces, grid[outsider.point as usize], tolerance) else {
				return false;
			};
			outsider.face = face;
			outsider.height = height;
			true
		});
	}

	// Compact only vertices still referenced by final faces (Euler's formula: V = F/2 + 2).
	let slots = &mut moved;
	slots.clear();
	slots.resize(points.len(), REMOVED);
	let mut vertices = Vec::with_capacity(faces.len() / 2 + 2);
	let triangles = faces
		.iter()
		.map(|face| {
			face.corners().map(|corner| {
				let slot = &mut slots[corner as usize];
				if *slot == REMOVED {
					*slot = vertices.len() as u32;
					vertices.push(Point::from_array(points[corner as usize].to_array()));
				}
				*slot
			})
		})
		.collect::<Vec<_>>();
	Some((vertices, triangles))
}

/// Adapter allowing [`add_corner`] to manage hull faces with extra per-face metadata.
pub trait HullFace: Copy {
	/// Returns the triangle and its plane.
	fn face(&self) -> &Face;

	/// Makes a face of a hull from a triangle and its plane.
	fn from_face(face: Face) -> Self;
}

impl HullFace for Face {
	fn face(&self) -> &Face {
		self
	}

	fn from_face(face: Face) -> Self {
		face
	}
}

/// Removes faces visible from `eye`, caps the rim with new faces, and reports old-to-new indices (or [`REMOVED`]) via `moved`.
pub fn add_corner<F: HullFace>(
	faces: &mut Vec<F>,
	position_of: impl Fn(u32) -> GridPoint,
	eye: u32,
	rim: &mut Vec<[u32; 2]>,
	mut moved: impl FnMut(u32),
) {
	let position = position_of(eye);

	// Remove the faces below the new corner, and note where each of the others moves to.
	rim.clear();
	let mut kept = 0;
	for index in 0..faces.len() {
		let face = faces[index];
		if face.face().side(position) > 0 {
			let [a, b, c] = face.face().corners;
			rim.extend([[a, b], [b, c], [c, a]]);
			moved(REMOVED);
		} else {
			faces[kept] = face;
			moved(kept as u32);
			kept += 1;
		}
	}
	faces.truncate(kept);

	// Cancel interior edges (listed twice in opposite directions); remaining single edges form the outward rim.
	rim.sort_unstable_by_key(|&[from, to]| (from.min(to), from.max(to)));
	let mut index = 0;
	while index < rim.len() {
		let [from, to] = rim[index];
		if rim.get(index + 1) == Some(&[to, from]) {
			index += 2;
		} else {
			let corners = [from, to, eye];
			faces.push(F::from_face(Face::new(
				corners,
				[position_of(from), position_of(to), position],
			)));
			index += 1;
		}
	}
}

/// Integer grid precision (`2^26` steps): finer than `f32` rounding while keeping exact `i64`/`i128` predicates overflow-free.
pub const GRID_BITS: u32 = 26;

/// Marks a face that was removed, or a point that is not a corner, in a table of new indices.
pub const REMOVED: u32 = u32::MAX;

/// A point's whole coordinates on the grid.
pub type GridPoint = [i32; 3];

/// Hull triangle with exact integer plane normal for roundoff-free side predicates.
#[derive(Clone, Copy)]
pub struct Face {
	/// The points at the triangle's corners, counterclockwise when seen from outside the hull.
	pub corners: [u32; 3],
	/// The first corner's position.
	origin: GridPoint,
	/// The exact cross product of two of the triangle's sides, which points out of the hull.
	normal: [i64; 3],
	/// The length of `normal`.
	length: f64,
}

impl Face {
	/// Returns the points at the triangle's corners, counterclockwise when seen from outside the hull.
	pub fn corners(&self) -> [u32; 3] {
		self.corners
	}

	/// Makes the face with these `corners`, which are at these `positions` on the grid.
	pub fn new(corners: [u32; 3], [a, b, c]: [GridPoint; 3]) -> Self {
		let normal = cross(offset(a, b), offset(a, c));
		debug_assert!(
			normal != [0; 3],
			"A hull face has no area. The most likely cause is a corner in line with the edge it was joined to."
		);
		Self {
			corners,
			origin: a,
			normal,
			length: length(normal),
		}
	}

	/// Exact signed orientation (`> 0` outside, `< 0` inside, `0` coplanar).
	pub fn side(&self, point: GridPoint) -> i128 {
		dot(self.normal, offset(self.origin, point))
	}

	/// Approximate signed distance in grid steps (for ranking only, never side tests); computed in `f64` to avoid slow `i128 -> f64` casts.
	pub fn height(&self, point: GridPoint) -> f64 {
		let offset = offset(self.origin, point);
		(0..3).map(|axis| self.normal[axis] as f64 * offset[axis] as f64).sum::<f64>() / self.length
	}

	/// Returns the direction that the face looks in, out of the hull, with a length of one.
	pub fn outward(&self) -> [f32; 3] {
		self.normal.map(|part| (part as f64 / self.length) as f32)
	}
}

/// The `Outsider` struct tracks a point that is not known to be inside the hull yet, with one face that proves it.
struct Outsider {
	point: u32,
	/// A face that the point is more than the tolerance above.
	face: u32,
	/// How many grid steps the point is above that face.
	height: f64,
}

/// Quantizes `points` onto an exact integer grid and returns `(grid, grid_tolerance)`, or `None` if non-finite/degenerate.
fn snap_to_grid<Space>(points: &[Point<Space>]) -> Option<(Vec<GridPoint>, f64)> {
	if !points.iter().all(|point| is_finite(*point)) {
		return None;
	}

	let mut min = [f64::INFINITY; 3];
	let mut max = [f64::NEG_INFINITY; 3];
	for point in points {
		let coordinates = point.to_array();
		for axis in 0..3 {
			min[axis] = min[axis].min(f64::from(coordinates[axis]));
			max[axis] = max[axis].max(f64::from(coordinates[axis]));
		}
	}

	// Coplanar tolerance scaled to `3 * f32::EPSILON * L1_reach` to absorb plane-defining roundoff.
	let reach: f64 = (0..3).map(|axis| min[axis].abs().max(max[axis].abs())).sum();
	let tolerance = 3.0 * f64::from(f32::EPSILON) * reach;
	let extent = (0..3).map(|axis| max[axis] - min[axis]).fold(0.0, f64::max);
	if extent <= tolerance {
		return None;
	}

	// One scale for every axis keeps distances on the grid in proportion to distances between the points.
	let scale = f64::from(1u32 << GRID_BITS) / extent;
	let grid = points
		.iter()
		.map(|point| {
			let coordinates = point.to_array();
			[0, 1, 2].map(|axis| ((f64::from(coordinates[axis]) - min[axis]) * scale).round() as i32)
		})
		.collect();

	Some((grid, tolerance * scale))
}

/// Builds an initial outward-wound tetrahedron from 4 extreme hull corners, or `None` if points are collinear/coplanar.
fn build_tetrahedron(grid: &[GridPoint], tolerance: f64) -> Option<(Vec<Face>, GridPoint)> {
	let points = 0..grid.len();
	let mut heights = Vec::new();

	// The point furthest from any given position is a corner of the hull.
	let first = *grid.first()?;
	let a = points.clone().max_by_key(|&point| distance_squared(first, grid[point]))?;
	let b = points.max_by_key(|&point| distance_squared(grid[a], grid[point]))?;

	let side = offset(grid[a], grid[b]);
	let side_length = length(side);
	let (c, width) = most_extreme(
		grid.len(),
		|point| length(cross(side, offset(grid[a], grid[point]))) / side_length,
		|point| distance_squared(grid[a], grid[point]),
		tolerance,
		&mut heights,
	)?;
	if width <= tolerance {
		return None;
	}

	let base = Face::new([a as u32, b as u32, c as u32], [grid[a], grid[b], grid[c]]);
	let (d, depth) = most_extreme(
		grid.len(),
		|point| base.height(grid[point]).abs(),
		|point| distance_squared(grid[a], grid[point]),
		tolerance,
		&mut heights,
	)?;
	if depth <= tolerance {
		return None;
	}

	// The base has to face away from the fourth corner for the faces below to face outward.
	let (a, b) = if base.side(grid[d]) > 0 { (b, a) } else { (a, b) };
	let [a, b, c, d] = [a, b, c, d].map(|point| point as u32);
	let faces = [[a, b, c], [a, c, d], [c, b, d], [b, a, d]];

	Some((
		faces
			.into_iter()
			.map(|corners| Face::new(corners, corners.map(|corner| grid[corner as usize])))
			.collect(),
		grid[a as usize],
	))
}

/// Picks the candidate maximizing `height`, breaking ties within `tolerance` by max `spread` so flat-face corners beat interior points.
fn most_extreme(
	count: usize,
	height: impl Fn(usize) -> f64,
	spread: impl Fn(usize) -> i128,
	tolerance: f64,
	heights: &mut Vec<f64>,
) -> Option<(usize, f64)> {
	heights.clear();
	heights.extend((0..count).map(height));
	let highest = heights.iter().copied().max_by(f64::total_cmp)?;
	let candidate = (0..count)
		.filter(|&candidate| heights[candidate] >= highest - tolerance)
		.max_by_key(|&candidate| spread(candidate))?;
	Some((candidate, highest))
}

/// Face that `point` is furthest above if exceeding `tolerance`, else `None`.
fn furthest_face(faces: &[Face], point: GridPoint, tolerance: f64) -> Option<(u32, f64)> {
	faces
		.iter()
		.enumerate()
		.map(|(index, face)| (index as u32, face.height(point)))
		.max_by(|left, right| left.1.total_cmp(&right.1))
		.filter(|&(_, height)| height > tolerance)
}

// Bit widths for 26-bit grid: offset <= 27 bits, cross <= 55 bits (fits i64), dot <= 83 bits (fits i128).

/// Returns the exact step from `from` to `to`.
pub fn offset(from: GridPoint, to: GridPoint) -> [i64; 3] {
	[0, 1, 2].map(|axis| i64::from(to[axis]) - i64::from(from[axis]))
}

/// Returns the exact cross product of two [`offset`]s.
pub fn cross(left: [i64; 3], right: [i64; 3]) -> [i64; 3] {
	[
		left[1] * right[2] - left[2] * right[1],
		left[2] * right[0] - left[0] * right[2],
		left[0] * right[1] - left[1] * right[0],
	]
}

/// Returns the exact dot product of a [`cross`] product and an [`offset`], or of two offsets.
pub fn dot(left: [i64; 3], right: [i64; 3]) -> i128 {
	(0..3).map(|axis| i128::from(left[axis]) * i128::from(right[axis])).sum()
}

// In floating point from the start, for the reason given at `Face::height`.
fn length(vector: [i64; 3]) -> f64 {
	vector.iter().map(|&part| part as f64 * part as f64).sum::<f64>().sqrt()
}

/// Returns the exact squared distance between two grid points.
pub fn distance_squared(from: GridPoint, to: GridPoint) -> i128 {
	let offset = offset(from, to);
	dot(offset, offset)
}


#[cfg(test)]
mod tests {
	use super::convex_hull_surface;
	use crate::Point;

	/// Returns the eight corners of the cube from -1 to 1.
	fn cube() -> Vec<Point> {
		(0..8u32)
			.map(|corner| Point::from_array(std::array::from_fn(|axis| if corner >> axis & 1 == 0 { -1.0 } else { 1.0 })))
			.collect()
	}

	#[test]
	fn surface_keeps_only_corners() {
		let mut points = cube();
		// Inside the cube, in the middle of a side, and in the middle of an edge: none is a corner.
		points.extend([Point::new(0.1, 0.2, 0.3), Point::new(1.0, 0.0, 0.0), Point::new(1.0, 1.0, 0.0)]);

		let (corners, triangles) = convex_hull_surface(&points).expect("a cube encloses a volume");

		assert_eq!(corners.len(), 8);
		assert_eq!(triangles.len(), 12);
		assert!(corners.iter().all(|corner| corner.to_array().iter().all(|part| part.abs() == 1.0)));
	}

	#[test]
	fn surface_triangles_face_outward() {
		let (corners, triangles) = convex_hull_surface(&cube()).expect("a cube encloses a volume");

		for triangle in triangles {
			let [a, b, c] = triangle.map(|corner| corners[corner as usize].to_array());
			let (ab, ac) = ([0, 1, 2].map(|axis| b[axis] - a[axis]), [0, 1, 2].map(|axis| c[axis] - a[axis]));
			let normal = [
				ab[1] * ac[2] - ab[2] * ac[1],
				ab[2] * ac[0] - ab[0] * ac[2],
				ab[0] * ac[1] - ab[1] * ac[0],
			];
			// The cube is centered on the origin, so an outward normal points the way its corner does.
			assert!((0..3).map(|axis| normal[axis] * a[axis]).sum::<f32>() > 0.0);
		}
	}

	#[test]
	fn flat_points_have_no_surface() {
		let flat: Vec<Point> = cube().into_iter().map(|point| Point::new(point.x(), 0.0, point.z())).collect();

		assert!(convex_hull_surface(&flat).is_none());
	}
}
