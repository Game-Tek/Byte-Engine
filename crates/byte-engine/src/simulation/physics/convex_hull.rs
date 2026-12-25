//! Convex hulls of point clouds, such as the vertices of a mesh that should collide as one simple solid.

use std::simd::{
	Select as _,
	cmp::{SimdPartialEq as _, SimdPartialOrd as _},
	f32x4,
	num::{SimdFloat as _, SimdUint as _},
	u32x4,
};

use math::{AABB, Point, Vector, convex_hull::convex_hull_surface};
// The exact grid types that the penetration search grows its own hull with.
pub(super) use math::convex_hull::{Face, GRID_BITS, GridPoint, HullFace, add_corner, cross, distance_squared, dot, offset};

use crate::simulation::physics::{LocalSpace, Shapes};

/// Convex solid built via [`build_convex_hull`] for [`crate::simulation::physics::Shapes::convex_hull`]; collides with corners/edges rounded by [`ConvexHull::margin`].
#[derive(Debug, Clone, PartialEq)]
pub struct ConvexHull {
	corners: Corners,
	triangles: Vec<[u32; 3]>,
	bounds: AABB<LocalSpace>,
	center_of_mass: Point<LocalSpace>,
	inertia_tensor: [[f32; 3]; 3],
	volume: f32,
	/// The corners of the hull with every side moved in by `margin`.
	core: Corners,
	margin: f32,
}

/// Default collision rounding margin (meters); keeps resting hull cores separated so GJK avoids slow EPA.
const MARGIN: f32 = 0.02;

/// Max fraction of center-to-nearest-face distance allowed as margin so thin hulls retain their shape.
const MARGIN_SHARE: f64 = 0.25;

impl ConvexHull {
	/// Extreme hull vertices (all from input points; none interior or coplanar/collinear).
	pub fn vertices(&self) -> &[Point<LocalSpace>] {
		self.corners.points()
	}

	/// Closed outward-wound (`(b - a) x (c - a)`) surface triangles indexing [`ConvexHull::vertices`].
	pub fn triangles(&self) -> &[[u32; 3]] {
		&self.triangles
	}

	/// Returns the axis-aligned box around the hull.
	pub fn bounds(&self) -> AABB<LocalSpace> {
		self.bounds
	}

	/// Furthest hull vertex along `direction` (first in [`ConvexHull::vertices`] on ties) for [`crate::simulation::physics::rounded_shapes_contact`].
	pub fn support_point(&self, direction: Vector<LocalSpace>) -> Point<LocalSpace> {
		self.corners.furthest(direction)
	}

	/// Corner/edge rounding margin (`min(0.02, 0.25 * nearest_face_dist)`); flat faces stay exact while shrunk cores keep resting GJK fast.
	pub fn margin(&self) -> f32 {
		self.margin
	}

	/// Furthest vertex of the shrunk core along `direction` (collision shape is core expanded by [`ConvexHull::margin`]).
	pub(crate) fn core_support(&self, direction: Vector<LocalSpace>) -> Point<LocalSpace> {
		self.core.furthest(direction)
	}

	/// Returns the corners of the hull's core, which [`ConvexHull::core_support`] picks from.
	pub(crate) fn core_vertices(&self) -> &[Point<LocalSpace>] {
		self.core.points()
	}

	/// Uniform-density center of mass (origin of [`ConvexHull::inertia_tensor`]).
	pub fn center_of_mass(&self) -> Point<LocalSpace> {
		self.center_of_mass
	}

	/// Symmetric unit-mass inertia tensor about [`ConvexHull::center_of_mass`] in local axes (scale by body mass).
	#[inline]
	pub fn inertia_tensor(&self) -> [[f32; 3]; 3] {
		self.inertia_tensor
	}

	/// Returns the volume the hull encloses, which decides its share of the mass of a [`HullSet`].
	pub fn volume(&self) -> f32 {
		self.volume
	}
}

/// The `HullSet` struct lets one body collide as several convex hulls that move as one solid, such as the pieces of a
/// concave model.
///
/// Build it with [`build_hull_set`] from hulls [`build_convex_hull`] made, for example from the pieces of a baked
/// hull resource, then give it to [`Shapes::hull_set`].
#[derive(Debug, Clone)]
pub struct HullSet {
	/// Each piece as a [`Shapes::ConvexHull`], so the narrow phase tests a piece the way it tests a lone hull.
	pieces: Vec<Shapes>,
	bounds: AABB<LocalSpace>,
	center_of_mass: Point<LocalSpace>,
	inertia_tensor: [[f32; 3]; 3],
}

impl HullSet {
	/// Returns the pieces, each a [`Shapes::ConvexHull`], in the order they were given.
	pub fn pieces(&self) -> &[Shapes] {
		&self.pieces
	}

	/// Returns the axis-aligned box around every piece.
	pub fn bounds(&self) -> AABB<LocalSpace> {
		self.bounds
	}

	/// Returns the center of mass of the pieces together, each weighed by its volume.
	pub fn center_of_mass(&self) -> Point<LocalSpace> {
		self.center_of_mass
	}

	/// Returns the symmetric unit-mass inertia tensor of the pieces together about [`HullSet::center_of_mass`].
	#[inline]
	pub fn inertia_tensor(&self) -> [[f32; 3]; 3] {
		self.inertia_tensor
	}
}

/// Joins `hulls` into one shape, or returns `None` when there are none.
///
/// Mass is spread over the pieces by volume. Volume that two pieces share counts once for each, so keep overlaps
/// small where balance matters.
pub fn build_hull_set(hulls: impl IntoIterator<Item = ConvexHull>) -> Option<HullSet> {
	let hulls: Vec<ConvexHull> = hulls.into_iter().collect();
	let mut bounds = hulls.first()?.bounds();
	let volume: f64 = hulls.iter().map(|hull| f64::from(hull.volume())).sum();
	if !volume.is_finite() || volume <= 0.0 {
		return None;
	}

	let mut center = [0.0f64; 3];
	for hull in &hulls {
		let hull_volume = f64::from(hull.volume());
		if !hull_volume.is_finite() || hull_volume <= 0.0 {
			return None;
		}
		bounds = bounds.union(&hull.bounds());
		let share = hull_volume / volume;
		let middle = hull.center_of_mass().to_array();
		for axis in 0..3 {
			center[axis] += share * f64::from(middle[axis]);
		}
	}

	// Each piece's own tensor, moved from its center of mass to the set's by the parallel-axis theorem.
	let mut tensor = [[0.0f64; 3]; 3];
	for hull in &hulls {
		let share = f64::from(hull.volume()) / volume;
		let middle = hull.center_of_mass().to_array();
		let offset = [0, 1, 2].map(|axis| f64::from(middle[axis]) - center[axis]);
		let distance_squared: f64 = offset.iter().map(|part| part * part).sum();
		let own = hull.inertia_tensor();
		for row in 0..3 {
			for column in 0..3 {
				let around = if row == column { distance_squared } else { 0.0 };
				tensor[row][column] += share * (f64::from(own[row][column]) + around - offset[row] * offset[column]);
			}
		}
	}

	let [x, y, z] = center.map(|part| part as f32);
	let center_of_mass = Point::new(x, y, z);
	let inertia_tensor = tensor.map(|row| row.map(|entry| entry as f32));
	if !math::is_finite(center_of_mass) || !inertia_tensor.iter().flatten().all(|entry| entry.is_finite()) {
		return None;
	}
	Some(HullSet {
		pieces: hulls.into_iter().map(Shapes::convex_hull).collect(),
		bounds,
		center_of_mass,
		inertia_tensor,
	})
}

/// Dual vertex storage (AoS points + 4-wide SoA chunks) for branchless SIMD support queries.
#[derive(Debug, Clone, PartialEq)]
struct Corners {
	points: Vec<Point<LocalSpace>>,
	/// 4-wide SoA coordinates matching `points` order (tail padded with last vertex).
	fours: Vec<[f32x4; 3]>,
}

impl Corners {
	/// Returns the corners in the order the fours lay them out.
	fn points(&self) -> &[Point<LocalSpace>] {
		&self.points
	}

	/// Keeps `points`, of which there has to be at least one.
	fn new(points: Vec<Point<LocalSpace>>) -> Self {
		let fours = points
			.chunks(4)
			.map(|four| {
				let corners: [[f32; 3]; 4] = std::array::from_fn(|lane| four[lane.min(four.len() - 1)].to_array());
				[0, 1, 2].map(|axis| f32x4::from_array(corners.map(|corner| corner[axis])))
			})
			.collect();
		Self { points, fours }
	}

	/// Furthest vertex along `direction` (lowest index on ties).
	fn furthest(&self, direction: Vector<LocalSpace>) -> Point<LocalSpace> {
		let [x, y, z] = direction.to_array().map(f32x4::splat);
		// Track per-lane max projection and earliest winning vertex index.
		let mut reach = f32x4::splat(f32::NEG_INFINITY);
		let mut found = u32x4::splat(0);
		let mut corners = u32x4::from_array([0, 1, 2, 3]);
		for four in &self.fours {
			let along = four[0] * x + four[1] * y + four[2] * z;
			let further = along.simd_gt(reach);
			reach = further.select(along, reach);
			found = further.select(corners, found);
			corners += u32x4::splat(4);
		}

		// Branchless horizontal tie-break (lowest index among max lanes) to avoid unpredictable mispredicts.
		let furthest = reach.simd_eq(f32x4::splat(reach.reduce_max()));
		let first = furthest.select(found, u32x4::splat(u32::MAX)).reduce_min() as usize;
		// A copy that fills up the last four stands for the last corner.
		self.points[first.min(self.points.len() - 1)]
	}
}

/// Computes uniform-density center of mass, unit-mass inertia tensor, and volume in one tetrahedralized pass over `triangles`.
/// Returns `None` when the volume underflows/overflows `f32` or the resulting mass properties are not finite.
fn mass_distribution(
	vertices: &[Point<LocalSpace>],
	triangles: &[[u32; 3]],
) -> Option<(Point<LocalSpace>, [[f32; 3]; 3], f32)> {
	// Anchor tetrahedra at `vertices[0]` for numerical accuracy far from origin and strictly non-negative volumes.
	let reference = vertices[0].to_array().map(f64::from);
	let mut volume = 0.0;
	let mut first = [0.0; 3];
	let mut second = [[0.0; 3]; 3];

	for triangle in triangles {
		let [a, b, c] = triangle.map(|vertex| {
			let position = vertices[vertex as usize].to_array();
			[0, 1, 2].map(|axis| f64::from(position[axis]) - reference[axis])
		});
		let part =
			(a[0] * (b[1] * c[2] - b[2] * c[1]) + a[1] * (b[2] * c[0] - b[0] * c[2]) + a[2] * (b[0] * c[1] - b[1] * c[0]))
				/ 6.0;
		let sum = [0, 1, 2].map(|axis| a[axis] + b[axis] + c[axis]);

		// Accumulate first and symmetric second moments of each origin-anchored tetrahedron.
		volume += part;
		for row in 0..3 {
			first[row] += part * sum[row] / 4.0;
			for column in row..3 {
				let products = a[row] * a[column] + b[row] * b[column] + c[row] * c[column];
				second[row][column] += part * (products + sum[row] * sum[column]) / 20.0;
			}
		}
	}

	if !volume.is_finite() || volume <= 0.0 {
		return None;
	}
	let volume_f32 = volume as f32;
	if !volume_f32.is_finite() || volume_f32 <= 0.0 {
		return None;
	}

	// Shift second moments from reference vertex to center of mass via parallel-axis theorem.
	let offset = first.map(|sum| sum / volume);
	let spread = |row: usize, column: usize| {
		let (row, column) = (row.min(column), row.max(column));
		second[row][column] / volume - offset[row] * offset[column]
	};
	// Convert covariance spread to inertia tensor (`I_ii = trace - cov_ii`, `I_ij = -cov_ij`).
	let trace = spread(0, 0) + spread(1, 1) + spread(2, 2);
	let tensor = std::array::from_fn(|row| {
		std::array::from_fn(|column| {
			let moment = if row == column { trace } else { 0.0 };
			(moment - spread(row, column)) as f32
		})
	});
	let [x, y, z] = [0, 1, 2].map(|axis| (reference[axis] + offset[axis]) as f32);
	let center_of_mass = Point::new(x, y, z);
	if !math::is_finite(center_of_mass) || !tensor.iter().flatten().all(|entry| entry.is_finite()) {
		return None;
	}
	Some((center_of_mass, tensor, volume_f32))
}

/// Builds the smallest convex hull enclosing `points`, or `None` if degenerate/non-finite (O(n * h); filters coplanar rounding noise).
pub fn build_convex_hull(points: &[Point<LocalSpace>]) -> Option<ConvexHull> {
	let (vertices, triangles) = convex_hull_surface(points)?;

	let (mut min, mut max) = (vertices[0].to_array(), vertices[0].to_array());
	for vertex in &vertices[1..] {
		let vertex = vertex.to_array();
		for axis in 0..3 {
			min[axis] = min[axis].min(vertex[axis]);
			max[axis] = max[axis].max(vertex[axis]);
		}
	}
	let (center_of_mass, inertia_tensor, volume) = mass_distribution(&vertices, &triangles)?;
	// A hull that has no core collides as it is.
	let (core, margin) = core(&vertices, &triangles, center_of_mass).unwrap_or_else(|| (vertices.clone(), 0.0));
	Some(ConvexHull {
		bounds: AABB::new(Point::from_array(min), Point::from_array(max)),
		corners: Corners::new(vertices),
		triangles,
		center_of_mass,
		inertia_tensor,
		volume,
		core: Corners::new(core),
		margin,
	})
}

/// Returns a hull with the corners of a box of `half_sizes` around `middle`, for tests that collide boxes as hulls.
#[cfg(test)]
pub(crate) fn box_hull(half_sizes: [f32; 3], middle: [f32; 3]) -> ConvexHull {
	// The corners run along z fastest and x slowest.
	let corners: Vec<_> = (0..8)
		.map(|corner: u32| {
			Point::from_array(std::array::from_fn(|axis| {
				let side = if corner >> (2 - axis) & 1 == 0 { -1.0 } else { 1.0 };
				middle[axis] + side * half_sizes[axis]
			}))
		})
		.collect();
	build_convex_hull(&corners).expect("a box encloses a volume")
}

/// Normal dot-product tolerance for merging coplanar hull triangles into one flat side.
const SAME_SIDE: f64 = 1e-6;

/// Computes the margin-shrunk core vertices via polar duality (faces -> dual points -> dual hull -> core vertices), handling vanished/split faces.
/// Returns `None` if the hull has no room for a core.
fn core(
	vertices: &[Point<LocalSpace>],
	triangles: &[[u32; 3]],
	center: Point<LocalSpace>,
) -> Option<(Vec<Point<LocalSpace>>, f32)> {
	let center = center.to_array().map(f64::from);
	let from_center = |point: Point<LocalSpace>| {
		let point = point.to_array();
		[0, 1, 2].map(|axis| f64::from(point[axis]) - center[axis])
	};
	let subtract = |left: [f64; 3], right: [f64; 3]| [0, 1, 2].map(|axis| left[axis] - right[axis]);
	let cross = |left: [f64; 3], right: [f64; 3]| {
		[
			left[1] * right[2] - left[2] * right[1],
			left[2] * right[0] - left[0] * right[2],
			left[0] * right[1] - left[1] * right[0],
		]
	};
	let dot = |left: [f64; 3], right: [f64; 3]| left[0] * right[0] + left[1] * right[1] + left[2] * right[2];

	// Deduplicate coplanar triangles into unique `(outward_normal, min_distance)` half-spaces.
	let mut sides: Vec<([f64; 3], f64)> = Vec::new();
	let mut size: f64 = 0.0;
	for triangle in triangles {
		let [a, b, c] = triangle.map(|vertex| from_center(vertices[vertex as usize]));
		let outward = cross(subtract(b, a), subtract(c, a));
		let length = dot(outward, outward).sqrt();
		if !length.is_finite() || length <= 0.0 {
			return None;
		}
		let outward = outward.map(|part| part / length);
		let distance = dot(outward, a);
		size = size.max(dot(a, a).sqrt());
		match sides.iter_mut().find(|(other, _)| dot(*other, outward) > 1.0 - SAME_SIDE) {
			Some((_, nearest)) => *nearest = nearest.min(distance),
			None => sides.push((outward, distance)),
		}
	}
	let nearest = sides.iter().map(|(_, distance)| *distance).fold(f64::INFINITY, f64::min);
	let margin = f64::from(MARGIN).min(nearest * MARGIN_SHARE);
	if margin <= 0.0 || !margin.is_finite() {
		return None;
	}

	// Map each inward-shifted plane to its polar dual point `n / (d - margin)`; redundant planes fall inside the dual hull.
	let moved: Vec<Point<LocalSpace>> = sides
		.iter()
		.map(|(outward, distance)| {
			let [x, y, z] = outward.map(|part| (part / (distance - margin)) as f32);
			Point::new(x, y, z)
		})
		.collect();
	let (moved, faces) = convex_hull_surface(&moved)?;

	// Rounding may leave a corner this far outside a side, or two corners that are one this far apart.
	let (outside, same) = (1e-5 * size, 1e-6 * size);
	let mut corners: Vec<[f64; 3]> = Vec::new();
	for face in &faces {
		// Solve `dot(dual_i, corner) = 1` for the 3-plane intersection vertex.
		let [a, b, c] = face.map(|side| moved[side as usize].to_array().map(f64::from));
		let level = cross(subtract(b, a), subtract(c, a));
		let scale = dot(level, a);
		if scale <= 0.0 || scale.is_nan() {
			continue;
		}
		let corner = level.map(|part| part / scale);
		// Reject sliver intersections that shoot outside the shifted half-spaces.
		let inside = sides
			.iter()
			.all(|(outward, distance)| dot(*outward, corner) <= distance - margin + outside);
		let known = corners.iter().any(|&other| {
			let apart = subtract(other, corner);
			dot(apart, apart) < same * same
		});
		if inside && !known && corner.iter().all(|part| part.is_finite()) {
			corners.push(corner);
		}
	}
	if corners.len() < 4 {
		return None;
	}
	let core = corners
		.into_iter()
		.map(|corner| {
			let [x, y, z] = [0, 1, 2].map(|axis| (center[axis] + corner[axis]) as f32);
			Point::new(x, y, z)
		})
		.collect();
	Some((core, margin as f32))
}

#[cfg(test)]
mod tests {
	use std::collections::HashSet;

	use super::*;

	const TETRA: [[f64; 3]; 4] = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

	fn steps(n: usize) -> impl Iterator<Item = f64> + Clone { (0..n).map(move |i| -1.0 + 2.0 * i as f64 / (n - 1) as f64) }
	fn local(pts: &[[f64; 3]]) -> Vec<Point<LocalSpace>> { pts.iter().map(|&[x, y, z]| Point::new(x as f32, y as f32, z as f32)).collect() }
	fn hull(pts: &[Point<LocalSpace>]) -> ConvexHull { build_convex_hull(pts).expect("encloses volume") }
	fn coords(p: Point<LocalSpace>) -> [f64; 3] { p.to_array().map(f64::from) }
	fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] { [a[0] - b[0], a[1] - b[1], a[2] - b[2]] }
	fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] { [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]] }
	fn dot(a: [f64; 3], b: [f64; 3]) -> f64 { a[0] * b[0] + a[1] * b[1] + a[2] * b[2] }
	fn along(dir: Vector<LocalSpace>, p: Point<LocalSpace>) -> f32 { let (d, p) = (dir.to_array(), p.to_array()); d[0] * p[0] + d[1] * p[1] + d[2] * p[2] }
	fn lcg(s: &mut u64) -> u64 { *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); *s }

	fn lattice(n: usize, surface: bool) -> Vec<[f64; 3]> {
		steps(n)
			.flat_map(|x| steps(n).flat_map(move |y| steps(n).filter_map(move |z| (!surface || [x, y, z].iter().any(|c| c.abs() == 1.0)).then_some([x, y, z]))))
			.collect()
	}

	fn place([x, y, z]: [f64; 3], scale: f64, origin: [f64; 3]) -> Point<LocalSpace> {
		let (s1, c1) = 0.7f64.sin_cos();
		let (x, y) = (x * c1 - y * s1, x * s1 + y * c1);
		let (s2, c2) = 0.4f64.sin_cos();
		let (y, z) = (y * c2 - z * s2, y * s2 + z * c2);
		Point::new((x * scale + origin[0]) as f32, (y * scale + origin[1]) as f32, (z * scale + origin[2]) as f32)
	}

	fn scattered(count: usize) -> Vec<[f64; 3]> {
		let mut state = 0x2545_f491_4f6c_dd1du64;
		let mut next = || (lcg(&mut state) >> 40) as f64 / (1u64 << 23) as f64 - 1.0;
		(0..count).map(|_| [next(), next(), next()]).collect()
	}

	fn sphere_points(count: usize) -> Vec<[f64; 3]> {
		(0..count).map(|i| {
			let y = 1.0 - 2.0 * (i as f64 + 0.5) / count as f64;
			let r = (1.0 - y * y).sqrt();
			let (s, c) = (i as f64 * 2.399963229728653).sin_cos();
			[r * c, y, r * s]
		}).collect()
	}

	fn prism_points(sides: usize, radius: f64, half_h: f64) -> Vec<[f64; 3]> {
		(0..sides).flat_map(|i| {
			let (s, c) = (i as f64 / sides as f64 * std::f64::consts::TAU).sin_cos();
			[-half_h, half_h].map(|y| [radius * c, y, radius * s])
		}).collect()
	}

	fn unit_normal(a: [f64; 3], b: [f64; 3], c: [f64; 3]) -> [f64; 3] {
		let n = cross(sub(b, a), sub(c, a));
		let len = dot(n, n).sqrt();
		assert!(len > 0.0, "degenerate triangle");
		n.map(|part| part / len)
	}

	fn heights(h: &ConvexHull, point: Point<LocalSpace>) -> impl Iterator<Item = f64> + '_ {
		let p = coords(point);
		h.triangles().iter().map(move |tri| {
			let [a, b, c] = tri.map(|v| coords(h.vertices()[v as usize]));
			dot(unit_normal(a, b, c), sub(p, a))
		})
	}

	fn assert_encloses(h: &ConvexHull, points: &[Point<LocalSpace>], margin: f64) {
		let (verts, tris) = (h.vertices(), h.triangles());
		assert!(verts.iter().all(|v| points.contains(v)) && tris.len() == 2 * verts.len() - 4);
		let edges: HashSet<[u32; 2]> = tris.iter().flat_map(|&[a, b, c]| [[a, b], [b, c], [c, a]]).collect();
		assert!(edges.len() == 3 * tris.len() && edges.iter().all(|&[u, v]| edges.contains(&[v, u])));
		for &p in points {
			let dist = heights(h, p).fold(f64::NEG_INFINITY, f64::max);
			assert!(dist <= margin, "point is {dist} outside hull");
		}
	}

	fn directions(count: usize) -> Vec<Vector<LocalSpace>> {
		let spiral = sphere_points(count).into_iter().map(|[x, y, z]| Vector::new(x as f32, y as f32, z as f32));
		let axes = [-1.0, 1.0].into_iter().flat_map(|s| [Vector::new(s, 0.0, 0.0), Vector::new(0.0, s, 0.0), Vector::new(0.0, 0.0, s)]);
		spiral.chain(axes).collect()
	}

	fn solids() -> Vec<(&'static str, Vec<Point<LocalSpace>>)> {
		let diamond = [[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, -1.0]];
		let pyramid = [[-1.0, 0.0, -1.0], [1.0, 0.0, -1.0], [1.0, 0.0, 1.0], [-1.0, 0.0, 1.0], [0.3, 1.5, -0.2]];
		vec![("cube", local(&lattice(2, false))), ("diamond", local(&diamond)), ("prism", local(&prism_points(6, 0.5, 0.5))), ("pyramid", local(&pyramid))]
	}

	#[test]
	fn clouds_keep_exactly_their_corners() {
		let corners = lattice(2, false);
		let plate: Vec<_> = corners.iter().map(|&[x, y, z]| [x, y * 1e-3, z]).collect();
		for (name, raw, count) in [
			("tetrahedron", TETRA.to_vec(), Some(4)),
			("filled cube", lattice(5, false), Some(8)),
			("repeated corners", [corners.clone(), corners.clone(), corners].concat(), Some(8)),
			("thin plate", plate, Some(8)),
			("sphere", sphere_points(300), Some(300)),
			("prism", prism_points(32, 1.0, 1.0), Some(64)),
			("cloud", scattered(4000), None),
		] {
			let points = local(&raw);
			let h = hull(&points);
			match count {
				Some(n) => assert_eq!(h.vertices().len(), n, "{name}"),
				None => assert!(h.vertices().len() < points.len(), "{name}"),
			}
			assert_encloses(&h, &points, 1e-6);
		}
	}

	#[test]
	fn points_that_rounding_lifts_off_a_side_add_no_corners() {
		for (scale, origin) in [(1.0, [0.0; 3]), (1e-4, [0.0; 3]), (1e4, [0.0; 3]), (1.0, [100.0, -50.0, 25.0])] {
			let points: Vec<_> = lattice(9, true).into_iter().map(|p| place(p, scale, origin)).collect();
			let h = hull(&points);
			assert_eq!((h.vertices().len(), h.triangles().len()), (8, 12), "scale {scale}, origin {origin:?}");
			assert_encloses(&h, &points, 1e-5 * (scale * 2.0 + origin.iter().map(|c| c.abs()).sum::<f64>()));
		}
	}

	#[test]
	fn clouds_on_a_coarse_lattice_get_exactly_their_corners() {
		let mut state = 0x9e37_79b9_7f4a_7c15u64;
		let mut next = |bound: u64| (lcg(&mut state) >> 33) % bound;
		for round in 0..500 {
			let size = 2 + next(5);
			let cloud: Vec<_> = (0..1 + next(60)).map(|_| [next(size) as f64, next(size) as f64, next(size) as f64]).collect();
			let points = local(&cloud);
			let turned: Vec<_> = cloud.iter().map(|&p| place(p, 0.37, [5.0, -3.0, 11.0])).collect();
			let Some(h) = build_convex_hull(&points) else {
				let a = cloud[0];
				let flat = cloud.iter().all(|&b| cloud.iter().all(|&c| cloud.iter().all(|&d| dot(cross(sub(b, a), sub(c, a)), sub(d, a)) == 0.0)));
				assert!(flat && build_convex_hull(&turned).is_none(), "round {round}");
				continue;
			};
			assert_encloses(&h, &points, 1e-12);
			for (i, &v) in h.vertices().iter().enumerate() {
				let mut others = h.vertices().to_vec();
				others.remove(i);
				if let Some(smaller) = build_convex_hull(&others) {
					assert!(heights(&smaller, v).any(|d| d > 0.0), "round {round}: redundant corner");
				}
			}
			let turned_hull = hull(&turned);
			assert_eq!(turned_hull.vertices().len(), h.vertices().len(), "round {round}");
			assert_encloses(&turned_hull, &turned, 2e-5);
		}
	}

	#[test]
	fn a_tetrahedron_hull_has_products_of_inertia() {
		let h = hull(&local(&TETRA));
		assert!((h.center_of_mass() - Point::new(0.25, 0.25, 0.25)).length() <= 1e-6);
		let tensor = h.inertia_tensor();
		for r in 0..3 {
			for c in 0..3 {
				let expected = if r == c { 3.0 / 40.0 } else { 1.0 / 80.0 };
				assert!((tensor[r][c] - expected).abs() <= 1e-6, "{tensor:?}");
			}
		}
	}

	#[test]
	fn a_turned_box_hull_turns_its_inertia_with_it() {
		let (half, scale, origin) = ([0.5, 1.0, 1.5], 2.0, [10.0, 20.0, -30.0]);
		let pts: Vec<_> = lattice(2, false).into_iter().map(|[x, y, z]| place([x * half[0], y * half[1], z * half[2]], scale, origin)).collect();
		let h = hull(&pts);
		assert!((h.center_of_mass() - place([0.0; 3], scale, origin)).length() <= 1e-4);

		let (tensor, zero, sizes) = (h.inertia_tensor(), coords(place([0.0; 3], 1.0, [0.0; 3])), half.map(|s| 2.0 * s * scale));
		for axis in 0..3 {
			let mut unit = [0.0; 3];
			unit[axis] = 1.0;
			let dir = sub(coords(place(unit, 1.0, [0.0; 3])), zero);
			let moment = (sizes[(axis + 1) % 3].powi(2) + sizes[(axis + 2) % 3].powi(2)) / 12.0;
			for r in 0..3 {
				let turned: f64 = (0..3).map(|c| f64::from(tensor[r][c]) * dir[c]).sum();
				assert!((turned - moment * dir[r]).abs() <= 1e-4 * moment, "axis {axis}: {tensor:?}");
			}
		}
	}

	#[test]
	fn the_support_point_is_the_first_of_the_corners_that_are_furthest_along() {
		let mut clouds = solids();
		clouds.extend([("tetrahedron", local(&TETRA)), ("cloud", local(&scattered(200)))]);
		for (name, points) in clouds {
			let h = hull(&points);
			for dir in directions(96) {
				let furthest = h.vertices().iter().copied().fold(h.vertices()[0], |b, v| if along(dir, v) > along(dir, b) { v } else { b });
				assert_eq!(h.support_point(dir), furthest, "{name} along {dir:?}");
			}
		}
	}

	#[test]
	fn a_hull_has_a_margin_that_a_small_hull_has_less_of() {
		let cube = |half: f64| hull(&local(&lattice(2, false).into_iter().map(|c| c.map(|v| v * half)).collect::<Vec<_>>())).margin();
		for (half, expected, tol) in [(1.0, 0.02, 0.0), (100.0, 0.02, 0.0), (0.04, 0.01, 1e-6), (0.001, 0.00025, 1e-7)] {
			assert!((cube(half) - expected).abs() <= tol, "half {half}");
		}
	}

	#[test]
	fn the_core_has_every_side_of_the_hull_moved_in_by_the_margin() {
		for (name, points) in solids() {
			let h = hull(&points);
			let margin = h.margin();
			assert!(margin > 0.0, "{name}");
			for tri in h.triangles() {
				let [a, b, c] = tri.map(|v| coords(h.vertices()[v as usize]));
				let [x, y, z] = unit_normal(a, b, c).map(|p| p as f32);
				let outward = Vector::new(x, y, z);
				let (side, core) = (along(outward, h.support_point(outward)), along(outward, h.core_support(outward)));
				assert!((core + margin - side).abs() <= 1e-5, "{name}: {core} + {margin} != {side}");
			}
		}
	}

	#[test]
	fn every_point_within_the_margin_of_the_core_is_in_the_hull() {
		let ball: Vec<_> = lattice(5, true).into_iter().map(|[x, y, z]| { let l = (x * x + y * y + z * z).sqrt(); [x / l, y / l, z / l] }).collect();
		let mut clouds = solids();
		clouds.extend([("cloud", local(&scattered(60))), ("ball", local(&ball))]);
		for (name, points) in clouds {
			let h = hull(&points);
			let margin = h.margin();
			assert!(margin > 0.0 && h.core_vertices().len() >= 4, "{name}");
			for dir in directions(200) {
				let (reach, rounded) = (along(dir, h.support_point(dir)), along(dir, h.core_support(dir)) + margin);
				assert!(rounded <= reach + 1e-5 && rounded >= reach - 10.0 * margin, "{name} along {dir:?}: {rounded} vs {reach}");
			}
		}
	}

	#[test]
	fn points_without_volume_or_that_are_not_finite_have_no_hull() {
		let with_bad = |p| { let mut pts = local(&lattice(2, false)); pts.push(p); pts };
		let line: Vec<_> = steps(9).map(|x| place([x, 0.0, 0.0], 1.0, [0.0; 3])).collect();
		let plane: Vec<_> = steps(9).flat_map(|x| steps(9).map(move |y| place([x, y, 0.0], 1.0, [3.0, 2.0, 1.0]))).collect();
		for pts in [
			vec![],
			with_bad(Point::new(f32::NAN, 0.0, 0.0)),
			with_bad(Point::new(0.0, f32::INFINITY, 0.0)),
			local(&[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
			vec![Point::new(1.0, 2.0, 3.0); 8],
			line,
			plane,
		] {
			assert!(build_convex_hull(&pts).is_none());
		}
	}

	#[test]
	fn a_hull_set_balances_like_the_solid_its_pieces_make() {
		let set = build_hull_set([box_hull([1.0; 3], [-1.0, 0.0, 2.0]), box_hull([1.0; 3], [1.0, 0.0, 2.0])]).unwrap();
		let whole = box_hull([2.0, 1.0, 1.0], [0.0, 0.0, 2.0]);
		assert_eq!((set.pieces().len(), set.bounds()), (2, whole.bounds()));
		for i in 0..3 {
			assert!((set.center_of_mass().to_array()[i] - whole.center_of_mass().to_array()[i]).abs() < 1e-5);
			for j in 0..3 {
				assert!((set.inertia_tensor()[i][j] - whole.inertia_tensor()[i][j]).abs() < 1e-4);
			}
		}
		assert!(build_hull_set([]).is_none());
	}

	#[test]
	fn extreme_scale_hulls_do_not_underflow_or_overflow_into_non_finite_mass_properties() {
		let scaled_cube = |half: f64| -> Vec<Point<LocalSpace>> {
			local(&lattice(2, false).into_iter().map(|c| c.map(|v| v * half)).collect::<Vec<_>>())
		};
		// Volume underflows `f32` (`~8e-48`) or overflows `f32` (`~8e42`), so neither may yield a hull with 0/Inf volume.
		assert!(build_convex_hull(&scaled_cube(1e-16)).is_none());
		assert!(build_convex_hull(&scaled_cube(1e14)).is_none());
		// A tiny subnormal-volume hull (if accepted) must still produce finite mass properties in a hull set.
		if let Some(tiny) = build_convex_hull(&scaled_cube(1e-15)) {
			let set = build_hull_set([tiny]).expect("positive subnormal hull volume should combine cleanly");
			assert!(math::is_finite(set.center_of_mass()));
			assert!(set.inertia_tensor().iter().flatten().all(|entry| entry.is_finite()));
		}

		// Two valid regular tetrahedra (inscribed in [-4.5e12, 4.5e12]^3, volume ≈ 2.43e38 < f32::MAX) whose
		// parallel-axis separation (1.9e19)^2 = 3.61e38 overflows `f32` inertia are rejected by `build_hull_set`.
		let tet_at = |x: f32| {
			let h = 4.5e12_f32;
			build_convex_hull(&[
				Point::new(x - h, -h, -h),
				Point::new(x + h, h, -h),
				Point::new(x + h, -h, h),
				Point::new(x - h, h, h),
			])
			.expect("a regular tetrahedron with volume < f32::MAX should build")
		};
		assert!(build_hull_set([tet_at(-1.9e19), tet_at(1.9e19)]).is_none());
	}
}
