//! Points of the Minkowski difference of two convex shapes, and the point of a simplex of them nearest the origin.
//!
//! GJK in [`super::gjk`] closes in on the origin with these points, and EPA in [`super::epa`] grows a solid from where
//! GJK ends, so both work out nearest points the same way.

use math::{Point, Vector, WorldSpace};

/// The `MinkowskiPoint` struct keeps a point of the Minkowski difference of two shapes with the point of each shape
/// that it came from, so that a result found in the difference can be turned back into points on the shapes.
///
/// Get one from [`minkowski_support`].
#[derive(Debug, PartialEq)]
pub struct MinkowskiPoint<Space = WorldSpace> {
	difference: Vector<Space>,
	point_on_a: Point<Space>,
	point_on_b: Point<Space>,
}

// `derive` would make the point copyable only in a space that is copyable itself, and spaces are bare markers.
impl<Space> Copy for MinkowskiPoint<Space> {}

impl<Space> Clone for MinkowskiPoint<Space> {
	fn clone(&self) -> Self {
		*self
	}
}

impl<Space> MinkowskiPoint<Space> {
	/// Pairs a point of shape A with a point of shape B, as a ray cast pairs its moving point with a point of a core.
	pub(super) fn between(point_on_a: Point<Space>, point_on_b: Point<Space>) -> Self {
		Self {
			difference: point_on_a - point_on_b,
			point_on_a,
			point_on_b,
		}
	}

	/// Returns the point of the difference, as its offset from the origin: the point on shape A minus the point on
	/// shape B.
	pub fn difference(&self) -> Vector<Space> {
		self.difference
	}

	/// Returns the point of shape A that the difference was taken from.
	pub fn point_on_a(&self) -> Point<Space> {
		self.point_on_a
	}

	/// Returns the point of shape B that the difference was taken from.
	pub fn point_on_b(&self) -> Point<Space> {
		self.point_on_b
	}
}

/// Returns the point of the Minkowski difference of shape A and shape B that is furthest along `direction`.
///
/// `support_a` and `support_b` each return the point of their shape that is furthest along the direction they are
/// given, as [`crate::simulation::physics::ConvexHull::support_point`] does for a hull. Both have to answer in one space, so for
/// two bodies they have to place each shape where its body is.
///
/// No point of shape A is further along `direction` than the one `support_a` returns, and no point of shape B is
/// less far along it than the one `support_b` returns for the opposite direction. So no difference between a point
/// of each is further along it than the difference between those two.
pub fn minkowski_support<Space>(
	support_a: impl Fn(Vector<Space>) -> Point<Space>,
	support_b: impl Fn(Vector<Space>) -> Point<Space>,
	direction: Vector<Space>,
) -> MinkowskiPoint<Space> {
	MinkowskiPoint::between(support_a(direction), support_b(-direction))
}

/// The `Nearest` struct holds the point of a simplex that is nearest the origin with what was worked out on the way
/// to it, so that a larger simplex built on this one, and GJK after it, use those values and do not work them out
/// again.
pub(super) struct Nearest<const N: usize, Space> {
	/// How much of each corner of the simplex makes up the nearest point. The weights add up to one, and a corner
	/// with a weight of zero is not needed to reach the point, so GJK drops it from its simplex.
	pub(super) weights: [f32; N],
	/// The nearest point, as its offset from the origin.
	pub(super) point: Vector<Space>,
	/// The length of `point`, squared.
	pub(super) distance_squared: f32,
}

// `derive` would make this copyable only in a space that is copyable itself, and spaces are bare markers.
impl<const N: usize, Space> Copy for Nearest<N, Space> {}

impl<const N: usize, Space> Clone for Nearest<N, Space> {
	fn clone(&self) -> Self {
		*self
	}
}

impl<const N: usize, Space> Nearest<N, Space> {
	fn new(weights: [f32; N], point: Vector<Space>) -> Self {
		Self {
			weights,
			point,
			distance_squared: point.length_squared(),
		}
	}

	/// Returns the same point as one of a larger simplex that has `corners[n]` of its corners where this simplex has
	/// its corner `n`. The larger simplex's other corners get no weight.
	fn among<const M: usize>(self, corners: [usize; N]) -> Nearest<M, Space> {
		let mut weights = [0.0; M];
		for (corner, weight) in corners.into_iter().zip(self.weights) {
			weights[corner] = weight;
		}
		Nearest {
			weights,
			point: self.point,
			distance_squared: self.distance_squared,
		}
	}
}

/// Returns the point of `simplex` that is nearest the origin.
///
/// The simplex is the one to four points of the Minkowski difference that GJK holds: a point, a segment, a triangle,
/// or a tetrahedron. The weights past its last point are zero.
///
/// # Panics
///
/// Panics when the simplex has no points or more than four.
pub(super) fn nearest_on_simplex<Space>(simplex: &[MinkowskiPoint<Space>]) -> Nearest<4, Space> {
	match simplex {
		[a] => Nearest::new([1.0], a.difference).among([0]),
		[a, b] => nearest_on_segment(a.difference, b.difference).among([0, 1]),
		[a, b, c] => nearest_on_triangle(a.difference, b.difference, c.difference).among([0, 1, 2]),
		[a, b, c, d] => nearest_on_tetrahedron(a.difference, b.difference, c.difference, d.difference),
		_ => panic!(
			"A simplex has one to four points, not {}. The most likely cause is a point added to a simplex that already held the origin.",
			simplex.len()
		),
	}
}

/// Returns the point of the segment from `a` to `b` that is nearest the origin.
///
/// The ends are points of a Minkowski difference, given as their offsets from the origin.
pub(super) fn nearest_on_segment<Space>(a: Vector<Space>, b: Vector<Space>) -> Nearest<2, Space> {
	let along = b - a;
	let length_squared = along.length_squared();
	// A segment without length is one point, and the first end stands for it.
	if length_squared == 0.0 {
		return Nearest::new([1.0, 0.0], a);
	}

	// The point of the whole line through the ends that is nearest the origin.
	let projected = a + along * (along.dot(-a) / length_squared);

	// That point is compared with the ends on one axis: the one the segment is longest on, where dividing by the
	// segment's extent loses the least to rounding.
	let along = along.to_array();
	let axis = (0..3)
		.max_by(|&left: &usize, &right: &usize| along[left].abs().total_cmp(&along[right].abs()))
		.unwrap_or(0);
	let (start, end, between) = (a.to_array()[axis], b.to_array()[axis], projected.to_array()[axis]);

	// Each end's weight is the signed length from the projected point to the other end, as a share of the segment.
	// Both are positive when the projected point is between the ends.
	let weights = [(end - between) / along[axis], (between - start) / along[axis]];
	if weights[0] > 0.0 && weights[1] > 0.0 {
		Nearest::new(weights, projected)
	} else if weights[1] <= 0.0 {
		// The projected point is at the first end or beyond it.
		Nearest::new([1.0, 0.0], a)
	} else {
		Nearest::new([0.0, 1.0], b)
	}
}

/// Returns the point of the triangle `a`, `b`, `c` that is nearest the origin.
///
/// The corners are points of a Minkowski difference, given as their offsets from the origin.
pub(super) fn nearest_on_triangle<Space>(a: Vector<Space>, b: Vector<Space>, c: Vector<Space>) -> Nearest<3, Space> {
	let corners = [a, b, c];
	let normal = (b - a).cross(c - a);
	nearest_on_face(corners, normal, a.dot(normal), |first, second| {
		nearest_on_segment(corners[first], corners[second])
	})
}

/// Returns the point of the triangle with these `corners` that is nearest the origin, from values that whoever asks
/// may already have: the triangle's `normal`, which is the cross product of its sides from the first corner to the
/// second and to the third, and its `height`, which is the first corner's length along that normal.
///
/// `edge` returns the nearest point on the edge from one corner to another, both given by their place in `corners`.
/// It is asked only when the nearest point is not inside the triangle, and then once for each edge.
fn nearest_on_face<Space>(
	corners: [Vector<Space>; 3],
	normal: Vector<Space>,
	height: f32,
	mut edge: impl FnMut(usize, usize) -> Nearest<2, Space>,
) -> Nearest<3, Space> {
	let normal_squared = normal.length_squared();

	// A triangle without area has no plane to project on, and is covered by its edges below.
	if normal_squared > 0.0 {
		// The point of the triangle's whole plane that is nearest the origin.
		let projected = normal * (height / normal_squared);

		// That point is compared with the triangle looking along one axis: the one the triangle shows the most of its
		// area along, where dividing by that area loses the least to rounding. Seen along an axis, the triangle's
		// area is that component of its normal.
		let areas = normal.to_array();
		let axis = (0..3)
			.max_by(|&left: &usize, &right: &usize| areas[left].abs().total_cmp(&areas[right].abs()))
			.unwrap_or(0);
		let flat = |vector: Vector<Space>| {
			let vector = vector.to_array();
			[vector[(axis + 1) % 3], vector[(axis + 2) % 3]]
		};
		let center = flat(projected);
		let spokes = corners.map(|corner| {
			let corner = flat(corner);
			[corner[0] - center[0], corner[1] - center[1]]
		});

		// Each corner's weight is the signed area of the triangle that the projected point makes with the other two
		// corners, as a share of the whole triangle. All are positive when the projected point is inside it.
		let weights = [0, 1, 2].map(|corner| {
			let (from, to) = (spokes[(corner + 1) % 3], spokes[(corner + 2) % 3]);
			(from[0] * to[1] - from[1] * to[0]) / areas[axis]
		});
		if weights.iter().all(|&weight| weight > 0.0) {
			return Nearest::new(weights, projected);
		}
	}

	// The nearest point is on an edge. Find it on each, and keep the nearest of the three.
	let mut nearest = edge(1, 2).among([1, 2]);
	for [first, second] in [[2, 0], [0, 1]] {
		let on_edge = edge(first, second);
		if on_edge.distance_squared < nearest.distance_squared {
			nearest = on_edge.among([first, second]);
		}
	}
	nearest
}

/// Returns the point of the tetrahedron `a`, `b`, `c`, `d` that is nearest the origin. When every weight is more than
/// zero, the origin is inside the tetrahedron, and the point is the origin itself.
///
/// The corners are points of a Minkowski difference, given as their offsets from the origin.
pub(super) fn nearest_on_tetrahedron<Space>(
	a: Vector<Space>,
	b: Vector<Space>,
	c: Vector<Space>,
	d: Vector<Space>,
) -> Nearest<4, Space> {
	let corners = [a, b, c, d];

	// Each face is three corners in a row, counted around from its first one, and leaves the corner before its first
	// one out. Its normal and how far along it the face is serve twice: for telling whether the origin is inside the
	// tetrahedron, and for finding the nearest point on the face when it is not.
	let faces: [[usize; 3]; 4] = std::array::from_fn(|first| [first, (first + 1) % 4, (first + 2) % 4]);
	let normals = faces.map(|[first, second, third]| (corners[second] - corners[first]).cross(corners[third] - corners[first]));
	let heights: [f32; 4] = std::array::from_fn(|face| corners[faces[face][0]].dot(normals[face]));

	// Each corner's weight is the signed volume of the tetrahedron that the origin makes with the other three
	// corners, as a share of the whole tetrahedron. That volume is the height of the face that leaves the corner
	// out, with the sign that the face's place around the tetrahedron gives it. These are the cofactors of the
	// bottom row of the matrix that has a corner and a one in each column, which is why their signs alternate, and
	// they add up to that matrix's determinant.
	let mut volumes = [0.0; 4];
	for face in 0..4 {
		volumes[(face + 3) % 4] = if face % 2 == 0 { heights[face] } else { -heights[face] };
	}
	let volume: f32 = volumes.iter().sum();

	// All are positive when the origin is inside. A tetrahedron without volume has no inside, and is covered by its
	// faces below.
	let weights = volumes.map(|part| part / volume);
	if volume != 0.0 && weights.iter().all(|&weight| weight > 0.0) {
		return Nearest {
			weights,
			point: Vector::zero(),
			distance_squared: 0.0,
		};
	}

	// The nearest point is on a face. Find it on each, and keep the nearest of the four. Every edge is shared by two
	// faces, and its nearest point is worked out for the first that asks.
	let mut edges: [Option<Nearest<2, Space>>; 6] = [None; 6];
	let mut nearest: Option<Nearest<4, Space>> = None;
	for face in 0..4 {
		let on_face = nearest_on_face(
			faces[face].map(|corner| corners[corner]),
			normals[face],
			heights[face],
			|first, second| shared_edge(&mut edges, &corners, faces[face][first], faces[face][second]),
		);
		if nearest.is_none_or(|nearest| on_face.distance_squared < nearest.distance_squared) {
			nearest = Some(on_face.among(faces[face]));
		}
	}
	nearest.unwrap_or(Nearest::new([1.0, 0.0, 0.0, 0.0], a))
}

/// Returns the nearest point on the edge of a tetrahedron from corner `from` to corner `to`, and keeps it in `edges`
/// for the other face that shares the edge.
fn shared_edge<Space>(
	edges: &mut [Option<Nearest<2, Space>>; 6],
	corners: &[Vector<Space>; 4],
	from: usize,
	to: usize,
) -> Nearest<2, Space> {
	// An edge is kept as worked out from its lower corner to its higher one, in the slot of that pair among the six
	// pairs of four corners.
	let (low, high) = (from.min(to), from.max(to));
	let edge = *edges[low * (5 - low) / 2 + high - 1].get_or_insert_with(|| nearest_on_segment(corners[low], corners[high]));
	if from == low { edge } else { edge.among([1, 0]) }
}
