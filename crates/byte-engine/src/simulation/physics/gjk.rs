//! The parts of the GJK algorithm, which finds how far apart two convex shapes are, or that they overlap.
//!
//! GJK works on the Minkowski difference of the two shapes: every point of shape A minus every point of shape B,
//! which is the Minkowski sum of shape A and the mirror image of shape B. The shapes overlap exactly when the
//! difference holds the origin, and otherwise its point closest to the origin is as far from the origin as the shapes
//! are from each other. The difference is never built. [`minkowski_support`] finds its furthest point along one
//! direction from the furthest point of each shape, and GJK closes in on the origin with a few of those.
//!
//! Call [`shapes_overlap`] to test two shapes, [`shapes_contact`] to also find where and how deep they overlap, or
//! [`shapes_closest_points`] to find how far apart they are. All three run one search, and each takes from it what
//! it needs. [`rounded_shapes_contact`] is for shapes that are a simpler shape made thicker all around, as a ball
//! and a capsule are. [`rounded_shape_ray_cast`] finds where a ray meets such a shape.

use math::{Point, Ray, UnitVector, Vector, collision::Intersection};

use super::epa::{self, ContactScratch};
use super::minkowski::{MinkowskiPoint, Nearest, minkowski_support, nearest_on_simplex};

/// Returns whether shape A and shape B overlap, for any two convex shapes.
///
/// `support_a` and `support_b` each return the point of their shape that is furthest along the direction they are
/// given, as [`crate::simulation::physics::ConvexHull::support_point`] does for a hull. Both have to answer in one space, so for
/// two bodies they have to place each shape where its body is.
///
/// Shapes that only touch, or that are less than a ten-thousandth of a unit apart or into each other, may be
/// reported either way.
pub fn shapes_overlap<Space>(
	support_a: impl Fn(Vector<Space>) -> Point<Space>,
	support_b: impl Fn(Vector<Space>) -> Point<Space>,
) -> bool {
	close_in(
		|direction| minkowski_support(&support_a, &support_b, direction),
		0.0,
		any_direction(),
	)
	.holds_origin
}

/// Returns whether two rounded convex shapes overlap, where each shape is every point within its radius of a core
/// shape.
///
/// Uses only GJK without EPA, so it never allocates and works for any combination of core shapes and radii.
pub fn rounded_shapes_overlap<Space>(
	support_a: impl Fn(Vector<Space>) -> Point<Space>,
	radius_a: f32,
	support_b: impl Fn(Vector<Space>) -> Point<Space>,
	radius_b: f32,
	toward_b: Option<Vector<Space>>,
) -> bool {
	let support = |direction| minkowski_support(&support_a, &support_b, direction);
	let reach = radius_a + radius_b;
	let search = close_in(support, reach, toward_b.unwrap_or_else(any_direction));
	search.holds_origin || search.nearest.distance_squared <= reach * reach
}

/// Returns the contact between shape A and shape B when they overlap, for any two convex shapes.
///
/// The contact's normal is the direction in which shape B has the shortest way out of shape A, its depth is how far
/// that is, and its points are where each shape reaches furthest into the other.
///
/// `support_a` and `support_b` each return the point of their shape that is furthest along the direction they are
/// given, as [`crate::simulation::physics::ConvexHull::support_point`] does for a hull. Both have to answer in one space, so for
/// two bodies they have to place each shape where its body is.
///
/// `scratch` is working storage. Pass the same one each time to find contact after contact without allocating.
///
/// Returns `None` when the shapes are apart. Shapes less than a ten-thousandth of a unit apart may get a contact
/// without depth. Also returns `None` when the shapes overlap but have no volume between them, as two points or two
/// segments on one line have not, because nothing then says which way is out.
pub fn shapes_contact<Space>(
	support_a: impl Fn(Vector<Space>) -> Point<Space>,
	support_b: impl Fn(Vector<Space>) -> Point<Space>,
	scratch: &mut ContactScratch<Space>,
) -> Option<Intersection<Space>> {
	rounded_shapes_contact(support_a, 0.0, support_b, 0.0, None, None, 0.0, scratch)
}

/// Returns the contact between shape A and shape B when they overlap, where each shape is every point within its
/// radius of a core shape. A ball is a point with a radius, and a capsule is a segment with one.
///
/// This finds a round shape's contact from its core, which has few corners, so the contact is as exact as that of
/// two shapes with flat sides and takes as little work. Passing the round shape's own furthest points to
/// [`shapes_contact`] takes more, because flat faces follow a round surface only roughly.
///
/// `support_a` and `support_b` each return the point of their core shape that is furthest along the direction they
/// are given, as [`crate::simulation::physics::ConvexHull::support_point`] does for a hull. Both have to answer in one space, so
/// for two bodies they have to place each shape where its body is. A radius of zero leaves a shape as its core.
///
/// `toward_b` is a direction that leads from shape A toward shape B, such as from the middle of one to the middle
/// of the other. The search starts along it, and when the shapes are apart along it, which most shapes that are
/// apart are, that is all the search takes. Any direction leads to the same contact. Pass `None` when there is
/// none at hand.
///
/// `extent` is a bound on how far apart a point of one core and a point of the other can be along any one
/// coordinate axis, which the boxes around the two shapes give. It may be several times too large, and must not be
/// too small. Pass `None` when there is none at hand: the cores are then asked for six more of their furthest
/// points when they overlap.
///
/// `within` is how far apart the shapes may be and still get a contact. Such a contact has a negative depth, which
/// is the gap between the shapes, a normal that leads from shape A to shape B across the gap, and the points of the
/// two shapes that are nearest each other. Pass zero to get contacts only for shapes that touch. Pass infinity to
/// learn how far apart any two shapes are and in which direction, as moving a fast body up to another one needs.
///
/// `scratch` is working storage. Pass the same one each time to find contact after contact without allocating.
///
/// Returns `None` when the shapes are more than `within` apart, or when their cores overlap but have no volume
/// between them, as two points at one place have not, because nothing then says which way is out.
pub fn rounded_shapes_contact<Space>(
	support_a: impl Fn(Vector<Space>) -> Point<Space>,
	radius_a: f32,
	support_b: impl Fn(Vector<Space>) -> Point<Space>,
	radius_b: f32,
	toward_b: Option<Vector<Space>>,
	extent: Option<f32>,
	within: f32,
	scratch: &mut ContactScratch<Space>,
) -> Option<Intersection<Space>> {
	// GJK settles most pairs, the ones that are apart, with a few points of the difference between the cores.
	let support = |direction| minkowski_support(&support_a, &support_b, direction);
	let reach = radius_a + radius_b;
	// Cores that are further apart than this belong to shapes that are more than `within` apart.
	let furthest = reach + within;
	let search = close_in(support, furthest, toward_b.unwrap_or_else(any_direction));

	let (normal, depth, on_a, on_b) = if search.holds_origin {
		// The cores overlap. The difference's surface is explored to find how far inside it the origin is, starting
		// from the points that GJK ended with. The shapes are deeper in each other than their cores by their radii.
		let cores = epa::penetration(support, &search.simplex[..search.count], extent, scratch)?;
		(cores.normal(), cores.depth() + reach, cores.point_on_a(), cores.point_on_b())
	} else {
		// The cores are apart, and the shapes overlap when that is by less than their radii. Their surfaces are
		// nearest each other along the line between the cores' closest points.
		if search.nearest.distance_squared > furthest * furthest {
			return None;
		}
		let (on_a, on_b) = search.points();
		let (normal, distance) = (-search.nearest.point).normalize_with_length().ok()?;
		(normal, reach - distance, on_a, on_b)
	};
	Some(Intersection::new(
		normal,
		depth,
		on_a + normal * radius_a,
		on_b - normal * radius_b,
	))
}

/// Returns the point of shape A and the point of shape B that are closest to each other, in that sequence, for any
/// two convex shapes that are apart. The distance between the two points is the gap between the shapes.
///
/// `support_a` and `support_b` each return the point of their shape that is furthest along the direction they are
/// given, as [`crate::simulation::physics::ConvexHull::support_point`] does for a hull. Both have to answer in one space, so for
/// two bodies they have to place each shape where its body is.
///
/// Returns `None` when the shapes overlap, touch, or are less than a ten-thousandth of a unit apart. Use
/// [`shapes_contact`] for those. Where the shapes face each other with flat sides or parallel edges, many pairs of
/// points are equally close, and one of them is returned.
pub fn shapes_closest_points<Space>(
	support_a: impl Fn(Vector<Space>) -> Point<Space>,
	support_b: impl Fn(Vector<Space>) -> Point<Space>,
) -> Option<(Point<Space>, Point<Space>)> {
	let search = close_in(
		|direction| minkowski_support(&support_a, &support_b, direction),
		f32::INFINITY,
		any_direction(),
	);
	(!search.holds_origin).then(|| search.points())
}

/// Returns how far along `ray` the ray first meets a shape that is every point within `radius` of a convex core
/// shape, and the shape's outward normal there, when that is no further than `max_distance` along it.
///
/// This is how a ray or segment query tests one shape, after the boxes around shapes have ruled out the ones the
/// ray does not come near. For a segment, start the ray at one end, point it at the other, and pass the segment's
/// length as `max_distance`. Pass infinity for a ray without an end.
///
/// `support` returns the point of the core that is furthest along the direction it is given, as
/// [`crate::simulation::physics::ConvexHull::support_point`] does for a hull. It has to answer in the ray's space. A ball is a
/// point with a radius, and a capsule is a segment with one. A radius of zero leaves the shape as its core.
///
/// A ray that starts inside the shape or on its surface meets it at a distance of zero, with a normal that leads
/// back along the ray, since it does not enter the shape anywhere.
///
/// The distance is short of where the ray meets the shape by about a ten-thousandth of a unit at most, so the
/// point it gives is never inside the shape.
///
/// Returns `None` when the ray passes the shape or ends before it. A ray that only grazes the shape may be reported
/// either way.
pub fn rounded_shape_ray_cast<Space>(
	support: impl Fn(Vector<Space>) -> Point<Space>,
	radius: f32,
	ray: &Ray<Space>,
	max_distance: f32,
) -> Option<(f32, UnitVector<Space>)> {
	// This is the ray cast of Gino van den Bergen's "Ray Casting against General Convex Objects with Application to
	// Continuous Collision Detection". A point moves along the ray, and GJK closes in on the core's point nearest
	// it. The core's furthest point toward the moving point puts a plane across the way to it, and the shape is
	// behind that plane moved out by the radius. While the moving point is beyond that plane, it can move up to it
	// without entering the shape. The simplex is of differences between the moving point and points of the core,
	// which are taken again whenever the point moves.
	let direction = ray.direction();
	let from_core = MinkowskiPoint::between;
	let mut distance = 0.0;
	let mut at = ray.origin();
	let mut simplex = [from_core(at, support(any_direction())); 4];
	let mut count = 1;
	let mut nearest = nearest_on_simplex(&simplex[..count]);
	// The direction of the last plane the point moved up to. Where a flat side stops the ray, it is the side's
	// normal.
	let mut facing = None;

	for _ in 0..STEP_LIMIT {
		// The simplex is part of the core, so the core is no further from the point than the simplex is. The ray has
		// met the shape once what is left between them is less than a ten-thousandth of a unit along the ray. A ray
		// that slants across the shape's surface covers more than the gap before it meets it, by one over how
		// directly it heads in, which `nearest.point` gives scaled by the gap.
		let gap = nearest.distance_squared.sqrt();
		let heading_in = nearest.point.dot(direction.into_vector()).abs();
		if (gap - radius) * gap <= RAY_REACH * heading_in || count == 4 {
			break;
		}

		// Both of these are scaled by the gap, which is the length of `nearest.point`.
		let on_core = support(nearest.point);
		let beyond = nearest.point.dot(at - on_core) - radius * gap;
		let moves = beyond > 0.0;
		if moves {
			// The point is beyond the plane. A ray that does not lead toward the plane never reaches the shape behind
			// it.
			let approach = -nearest.point.dot(direction.into_vector());
			if approach.is_nan() || approach <= 0.0 {
				return None;
			}
			distance += beyond / approach;
			if distance.is_nan() || distance > max_distance {
				return None;
			}
			at = ray.point_at(distance);
			facing = Some(nearest.point);
			for point in &mut simplex[..count] {
				*point = from_core(at, point.point_on_b());
			}
		}

		let point = from_core(at, on_core);
		let added = !has_point(&simplex[..count], &point);
		if added {
			simplex[count] = point;
		}
		let next = nearest_on_simplex(&simplex[..count + usize::from(added)]);
		// When the point stays where it is and the simplex does not get nearer to it, GJK has found the core's point
		// nearest it, as far as rounding lets it.
		if !moves && (!added || next.weights[count] == 0.0) {
			break;
		}
		nearest = next;
		count = keep_weighted(&mut simplex, &mut nearest.weights);
	}

	// The search ran out of steps or rounding stopped it short of the shape, which only happens to rays that graze
	// it. A ray whose point came within a ten-thousandth of a unit of the shape meets it there.
	if nearest.distance_squared.sqrt() > radius + RAY_REACH {
		return None;
	}
	let Some(facing) = facing else {
		return Some((0.0, -direction));
	};
	// Where the shape is round, its normal leads from the core's nearest point to where the ray meets it. Where it is
	// flat, the core is the shape and that point is where the ray meets it, so the plane that stopped the ray gives
	// the normal.
	let normal = if radius > 0.0 {
		nearest.point.normalized()
	} else {
		facing.normalized()
	};
	Some((distance, normal.or_else(|_| facing.normalized()).ok()?))
}

/// The `Search` struct holds what GJK ends with, so that the test for overlap, the contact, and the closest points
/// all come from one search.
struct Search<Space> {
	/// The points of the Minkowski difference that the search ended on. Only the first `count` mean anything.
	simplex: [MinkowskiPoint<Space>; 4],
	count: usize,
	/// The simplex's point nearest the origin, with how much of each of those points makes it up.
	nearest: Nearest<4, Space>,
	/// Whether that nearest point is the origin, which is when the shapes touch or overlap.
	holds_origin: bool,
}

impl<Space> Search<Space> {
	/// Returns the point of shape A and the point of shape B that the simplex's nearest point is the offset between.
	///
	/// A point of the difference is a point of shape A minus one of shape B. So the nearest point's share of each
	/// point of the simplex, taken of the points on each shape that they came from, gives the two points.
	fn points(&self) -> (Point<Space>, Point<Space>) {
		let on_shape = |point_on: fn(&MinkowskiPoint<Space>) -> Point<Space>| {
			(0..self.count).fold(Point::origin(), |sum, index| {
				sum + (point_on(&self.simplex[index]) - Point::origin()) * self.nearest.weights[index]
			})
		};
		(on_shape(MinkowskiPoint::point_on_a), on_shape(MinkowskiPoint::point_on_b))
	}
}

/// How near the origin a simplex's nearest point has to be to count as the origin.
const ORIGIN_REACH: f32 = 0.0001;

/// How much further along the way to the origin a new point has to be than the simplex is, as a share of the
/// distances involved, for the search to go on. Less than this is rounding.
const FURTHER_REACH: f32 = 1e-6;

/// How near a ray's point has to come to a shape, along the ray, to count as meeting it.
const RAY_REACH: f32 = 0.0001;

/// How many points the search asks for at most. Shapes with flat sides need under ten, and balls needed up to 35. A
/// search that is cut off here ends with the nearest simplex found so far.
const STEP_LIMIT: usize = 64;

/// Moves a simplex of points of the Minkowski difference toward the origin, with points from `support`, until it
/// holds the origin or the difference has no point nearer the origin than the simplex has.
///
/// The simplex is made of points of the difference, so it is inside the difference. When it holds the origin, the
/// shapes overlap. When it cannot get nearer, its nearest point is the difference's nearest, which is the offset
/// between the closest points of the two shapes.
///
/// The search also ends as soon as the shapes are known to be more than `reach` apart, which is sooner than the
/// nearest point is known. The simplex is then further than `reach` from the origin too. Pass zero to only learn
/// whether the shapes overlap, and infinity to always get the nearest point.
///
/// `first` is the direction the search starts along. Any direction will do. One that leads from the first shape
/// toward the second starts the simplex where the difference is nearest the origin, and for most shapes that are
/// apart already shows that they are.
fn close_in<Space>(
	support: impl Fn(Vector<Space>) -> MinkowskiPoint<Space>,
	reach: f32,
	first: Vector<Space>,
) -> Search<Space> {
	// Any point of the difference can start the simplex.
	let start = support(first);
	let mut simplex = [start; 4];
	let mut count = 1;
	let mut nearest = nearest_on_simplex(&simplex[..count]);
	// The difference reaches no further along the first direction than its first point. When that is short of the
	// origin by more than `reach`, the shapes are that far apart, as in the search below. A first point that counts
	// as the origin is left to the search, which ends on it.
	let along = first.dot(start.difference());
	let at_origin = nearest.distance_squared < ORIGIN_REACH * ORIGIN_REACH;
	if !at_origin && along < 0.0 && along * along > reach * reach * first.length_squared() {
		return Search {
			simplex,
			count,
			nearest,
			holds_origin: false,
		};
	}

	for _ in 0..STEP_LIMIT {
		if nearest.distance_squared < ORIGIN_REACH * ORIGIN_REACH {
			break;
		}

		// Look for the point of the difference that is furthest toward the origin from the simplex.
		let direction = -nearest.point;
		let point = support(direction);
		// The simplex already reaches as far that way as the difference does.
		if has_point(&simplex[..count], &point) {
			break;
		}
		// Even the furthest point that way is short of the origin, so the whole difference is, by that point's
		// distance along the way. The direction is as long as the simplex is far from the origin.
		let along = direction.dot(point.difference());
		if along < 0.0 && along * along > reach * reach * nearest.distance_squared {
			break;
		}
		// No point of the difference is further along the way to the origin than the new one. When it is no further
		// along than the simplex is, the simplex's nearest point is the difference's.
		//
		// This is told from how far along the new point is, and not from whether it brings the simplex nearer the
		// origin. Sliding the nearest point sideways along a flat side or an edge of the difference changes its
		// distance from the origin by too little for rounding to show, long before it is under the origin.
		//
		// The simplex's points are rounded in proportion to how far from the origin they are, and so is the nearest
		// point made of them. Further along by less than a share of those distances is not further along at all.
		if along + nearest.distance_squared <= FURTHER_REACH * (nearest.distance_squared + point.difference().length_squared())
		{
			break;
		}

		simplex[count] = point;
		let next = nearest_on_simplex(&simplex[..count + 1]);
		// A new point that is further along has a share in the new nearest point. When rounding leaves it none, the
		// simplex stays as it was, and would stay so for every point after this one.
		if next.weights[count] == 0.0 {
			break;
		}
		nearest = next;
		// Only the points that the nearest point is made of are needed to carry on from it.
		count = keep_weighted(&mut simplex, &mut nearest.weights);
	}

	Search {
		simplex,
		count,
		holds_origin: nearest.distance_squared < ORIGIN_REACH * ORIGIN_REACH,
		nearest,
	}
}

/// Moves the points of `simplex` that have a weight, and their `weights`, to the front, in their sequence, and
/// returns how many they are. The points and weights after them are left over and mean nothing.
fn keep_weighted<Space>(simplex: &mut [MinkowskiPoint<Space>; 4], weights: &mut [f32; 4]) -> usize {
	let mut kept = 0;
	for index in 0..4 {
		if weights[index] != 0.0 {
			simplex[kept] = simplex[index];
			weights[kept] = weights[index];
			kept += 1;
		}
	}
	kept
}

/// Returns a direction to start a search along when nothing is known about where the shapes are.
fn any_direction<Space>() -> Vector<Space> {
	Vector::new(1.0, 1.0, 1.0)
}

/// How near each other two points of a Minkowski difference have to be to count as the same point.
const SAME_POINT: f32 = 1e-6;

/// Returns whether `simplex` already holds `point`: a point of the Minkowski difference at the same place, to within
/// a millionth of a unit, whichever points of the shapes it came from.
///
/// When [`minkowski_support`] returns a point that the simplex already holds, the difference reaches no further
/// toward the origin than the simplex does, so GJK has found the nearest point and stops.
fn has_point<Space>(simplex: &[MinkowskiPoint<Space>], point: &MinkowskiPoint<Space>) -> bool {
	simplex
		.iter()
		.any(|held| (held.difference() - point.difference()).length_squared() < SAME_POINT * SAME_POINT)
}

#[cfg(test)]
mod tests {
	use std::f32::consts::{FRAC_1_SQRT_2, SQRT_2};

	use math::AABB;

	use super::*;
	use crate::simulation::physics::{
		ConvexHull, LocalSpace, build_convex_hull,
		convex_hull::box_hull,
		minkowski::{nearest_on_segment, nearest_on_tetrahedron, nearest_on_triangle},
	};

	fn v(x: f32, y: f32, z: f32) -> Vector<LocalSpace> { Vector::new(x, y, z) }
	fn pt(x: f32, y: f32, z: f32) -> Point<LocalSpace> { Point::new(x, y, z) }
	fn unit_box() -> ConvexHull { box_hull([1.0; 3], [0.0; 3]) }
	fn hull_support(hull: &ConvexHull) -> impl Fn(Vector<LocalSpace>) -> Point<LocalSpace> + Copy + '_ { move |d| hull.support_point(d) }
	fn at(diff: [f32; 3]) -> MinkowskiPoint<LocalSpace> { minkowski_support(|_| Point::from_array(diff), |_| Point::origin(), Vector::zero()) }

	fn shapes_contact(
		a: impl Fn(Vector<LocalSpace>) -> Point<LocalSpace>,
		b: impl Fn(Vector<LocalSpace>) -> Point<LocalSpace>,
	) -> Option<Intersection<LocalSpace>> {
		super::shapes_contact(a, b, &mut ContactScratch::default())
	}

	fn rounded_shapes_contact(
		a: impl Fn(Vector<LocalSpace>) -> Point<LocalSpace>,
		ra: f32,
		b: impl Fn(Vector<LocalSpace>) -> Point<LocalSpace>,
		rb: f32,
	) -> Option<Intersection<LocalSpace>> {
		super::rounded_shapes_contact(a, ra, b, rb, None, None, 0.0, &mut ContactScratch::default())
	}

	fn ball(center: [f32; 3], radius: f32) -> impl Fn(Vector<LocalSpace>) -> Point<LocalSpace> {
		move |d| d.normalized().map_or(Point::from_array(center), |n| Point::from_array(center) + n * radius)
	}

	fn turned_cube(mid: [f32; 3]) -> ConvexHull {
		let mut corners = Vec::with_capacity(8);
		for [x, y] in [[SQRT_2, 0.0], [0.0, SQRT_2], [-SQRT_2, 0.0], [0.0, -SQRT_2]] {
			for z in [-1.0, 1.0] {
				corners.push(pt(mid[0] + x, mid[1] + y, mid[2] + z));
			}
		}
		build_convex_hull(&corners).unwrap()
	}

	fn aligned_box(min: [f32; 3], max: [f32; 3]) -> impl Fn(Vector<LocalSpace>) -> Point<LocalSpace> + Copy {
		move |d| {
			let a = d.to_array();
			Point::from_array([0, 1, 2].map(|i| if a[i] >= 0.0 { max[i] } else { min[i] }))
		}
	}

	fn ray(origin: [f32; 3], toward: [f32; 3]) -> Ray<LocalSpace> {
		Ray::new(Point::from_array(origin), Vector::from_array(toward).normalized().unwrap())
	}

	fn assert_f32_near(a: f32, b: f32, eps: f32) { assert!((a - b).abs() <= eps, "{a} not within {eps} of {b}"); }
	fn assert_vec_near(a: Vector<LocalSpace>, b: Vector<LocalSpace>, eps: f32) { assert!((a - b).length() <= eps, "{a:?} vs {b:?}"); }
	fn assert_point_near(a: Point<LocalSpace>, b: Point<LocalSpace>, eps: f32) { assert!((a - b).length() <= eps, "{a:?} vs {b:?}"); }

	fn assert_contact_near(c: &Intersection<LocalSpace>, normal: [f32; 3], depth: f32, eps: f32) {
		assert_vec_near(c.normal().into_vector(), Vector::from_array(normal), eps);
		assert_f32_near(c.depth(), depth, eps);
	}

	fn assert_near<const N: usize>(w: [f32; N], expected: [f32; N]) {
		assert!((0..N).all(|i| (w[i] - expected[i]).abs() <= 1e-6), "{w:?} != {expected:?}");
	}

	fn assert_hit(hit: Option<(f32, UnitVector<LocalSpace>)>, dist: f32, normal: [f32; 3]) {
		let (d, n) = hit.expect("ray hits shape");
		assert_f32_near(d, dist, 1e-4);
		assert_vec_near(n.into_vector(), Vector::from_array(normal).normalized().unwrap().into_vector(), 1e-4);
	}

	struct Scattered(u64);
	impl Scattered {
		fn new() -> Self { Self(0x2545_f491_4f6c_dd1d) }
		fn scalar(&mut self) -> f32 {
			self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
			(self.0 >> 40) as f32 / (1u64 << 23) as f32 - 1.0
		}
		fn vec(&mut self) -> Vector<LocalSpace> { v(self.scalar(), self.scalar(), self.scalar()) }
		fn half_sizes(&mut self) -> [f32; 3] { self.vec().to_array().map(|s| s.abs() + 0.1) }
		fn radius(&mut self) -> f32 { self.vec().x().abs() + 0.05 }
	}

	fn for_scattered_box_pairs(n: usize, b_scale: f32, mut f: impl FnMut([f32; 3], [f32; 3], [f32; 3], [f32; 3]) -> bool) -> usize {
		let mut rng = Scattered::new();
		(0..n).filter(|_| f(rng.vec().to_array(), rng.half_sizes(), (rng.vec() * b_scale).to_array(), rng.half_sizes())).count()
	}

	fn for_scattered_ball_pairs(n: usize, b_scale: f32, mut f: impl FnMut(Point<LocalSpace>, f32, Point<LocalSpace>, f32) -> bool) -> usize {
		let mut rng = Scattered::new();
		(0..n).filter(|_| f(Point::origin() + rng.vec(), rng.radius(), Point::origin() + rng.vec() * b_scale, rng.radius())).count()
	}

	fn weighted<const N: usize>(corners: [Vector<LocalSpace>; N], weights: [f32; N]) -> Vector<LocalSpace> {
		(0..N).fold(Vector::zero(), |sum, i| sum + corners[i] * weights[i])
	}

	fn assert_closest<const N: usize>(corners: [Vector<LocalSpace>; N], weights: [f32; N], margin: f32) {
		assert!(weights.iter().all(|&w| w >= 0.0), "{weights:?}");
		assert_f32_near(weights.iter().sum::<f32>(), 1.0, 1e-5);
		let closest = weighted(corners, weights);
		for c in corners {
			assert!(closest.dot(closest - c) <= margin, "nearer corner for {weights:?}");
		}
	}

	fn assert_nearest<const N: usize>(corners: [Vector<LocalSpace>; N], nearest: Nearest<N, LocalSpace>) {
		assert_closest(corners, nearest.weights, 1e-4);
		assert_vec_near(weighted(corners, nearest.weights), nearest.point, 1e-5);
		assert_f32_near(nearest.point.length_squared(), nearest.distance_squared, 1e-6);
	}

	fn assert_contact(
		c: &Intersection<LocalSpace>,
		sa: impl Fn(Vector<LocalSpace>) -> Point<LocalSpace>,
		sb: impl Fn(Vector<LocalSpace>) -> Point<LocalSpace>,
		margin: f32,
	) {
		let n: Vector<LocalSpace> = c.normal().into();
		assert_vec_near(c.point_on_a() - c.point_on_b(), n * c.depth(), margin);
		assert!(n.dot(sa(n) - c.point_on_a()).abs() <= margin, "{c:?}");
		assert!(n.dot(c.point_on_b() - sb(-n)).abs() <= margin, "{c:?}");
	}

	fn assert_closest_points(
		(on_a, on_b): (Point<LocalSpace>, Point<LocalSpace>),
		sa: impl Fn(Vector<LocalSpace>) -> Point<LocalSpace>,
		sb: impl Fn(Vector<LocalSpace>) -> Point<LocalSpace>,
		margin: f32,
	) {
		let dir = (on_b - on_a) / (on_b - on_a).length();
		assert!(dir.dot(sa(dir) - on_a).abs() <= margin);
		assert!(dir.dot(on_b - sb(-dir)).abs() <= margin);
	}

	#[test]
	fn minkowski_support_reaches_furthest_difference_and_preserves_gap() {
		let (a, b) = (box_hull([1.0, 2.0, 0.5], [0.0; 3]), box_hull([0.5, 0.5, 3.0], [4.0, 1.0, -2.0]));
		for dir in [[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [0.3, -2.0, 0.7], [-0.2, 0.9, -1.5], [1.0, 1.0, 1.0]] {
			let dir = Vector::from_array(dir);
			let s = minkowski_support(hull_support(&a), hull_support(&b), dir);
			assert!(a.vertices().contains(&s.point_on_a()) && b.vertices().contains(&s.point_on_b()));
			assert_eq!(s.difference(), s.point_on_a() - s.point_on_b());
			let furthest = a.vertices().iter()
				.flat_map(|&pa| b.vertices().iter().map(move |&pb| dir.dot(pa - pb)))
				.fold(f32::NEG_INFINITY, f32::max);
			assert_eq!(dir.dot(s.difference()), furthest);
		}
		let (c, d) = (unit_box(), box_hull([1.0; 3], [4.0, 0.0, 0.0]));
		assert_eq!(minkowski_support(hull_support(&c), hull_support(&d), v(1.0, 0.0, 0.0)).difference().x(), -2.0);
	}

	#[test]
	fn nearest_on_segment_handles_interior_endpoints_and_degenerate() {
		let (a, b) = (v(-1.0, 1.0, 0.0), v(3.0, 1.0, 0.0));
		assert_eq!(nearest_on_segment(a, b).weights, [0.75, 0.25]);
		assert_eq!(nearest_on_segment(b, a).weights, [0.25, 0.75]);

		let (sa, sb) = (v(2.0, -1.0, 0.5), v(-1.0, 3.0, 4.0));
		let w = nearest_on_segment(sa, sb).weights;
		assert!(w.iter().all(|&x| x > 0.0) && (w[0] + w[1] - 1.0).abs() <= 1e-6);
		assert!(weighted([sa, sb], w).dot(sb - sa).abs() <= 1e-5);

		let (near, far, end) = (v(1.0, 2.0, 0.0), v(5.0, 2.0, 0.0), v(0.0, 2.0, 0.0));
		assert_eq!(nearest_on_segment(near, far).weights, [1.0, 0.0]);
		assert_eq!(nearest_on_segment(far, near).weights, [0.0, 1.0]);
		assert_eq!(nearest_on_segment(end, far).weights, [1.0, 0.0]);
		assert_eq!(nearest_on_segment(far, end).weights, [0.0, 1.0]);

		let p = v(1.0, 2.0, 3.0);
		assert_eq!(nearest_on_segment(p, p).weights, [1.0, 0.0]);
	}

	#[test]
	fn nearest_on_triangle_handles_interior_boundary_and_degenerate() {
		let (a, b, c) = (v(-1.0, -1.0, 2.0), v(2.0, -1.0, 2.0), v(-1.0, 2.0, 2.0));
		assert_near(nearest_on_triangle(a, b, c).weights, [1.0 / 3.0; 3]);
		assert_near(nearest_on_triangle(c, b, a).weights, [1.0 / 3.0; 3]);

		let (a, b, c) = (v(1.0, -1.0, 0.0), v(1.0, 1.0, 0.0), v(3.0, 0.0, 0.0));
		assert_eq!(nearest_on_triangle(a, b, c).weights, [0.5, 0.5, 0.0]);
		assert_eq!(nearest_on_triangle(c, a, b).weights, [0.0, 0.5, 0.5]);

		let (a, b, c) = (v(1.0, 1.0, 0.0), v(3.0, 1.0, 0.0), v(1.0, 3.0, 1.0));
		assert_eq!(nearest_on_triangle(a, b, c).weights, [1.0, 0.0, 0.0]);
		assert_eq!(nearest_on_triangle(b, c, a).weights, [0.0, 0.0, 1.0]);

		// Collinear and single-point degenerate triangles.
		let line = [v(-4.0, 1.0, 0.0), v(-1.0, 1.0, 0.0), v(3.0, 1.0, 0.0)];
		let w = nearest_on_triangle(line[0], line[1], line[2]).weights;
		assert_closest(line, w, 1e-6);
		assert_eq!(weighted(line, w), v(0.0, 1.0, 0.0));
		let p = v(1.0, 2.0, 3.0);
		assert_closest([p; 3], nearest_on_triangle(p, p, p).weights, 1e-6);
	}

	#[test]
	fn nearest_on_tetrahedron_handles_interior_surface_and_degenerate() {
		let tet = [v(1.0, 1.0, 1.0), v(-1.0, -1.0, 1.0), v(-1.0, 1.0, -1.0), v(1.0, -1.0, -1.0)];
		assert_near(nearest_on_tetrahedron(tet[0], tet[1], tet[2], tet[3]).weights, [0.25; 4]);
		assert_near(nearest_on_tetrahedron(tet[1], tet[0], tet[2], tet[3]).weights, [0.25; 4]);
		let moved = tet.map(|c| c - v(0.5, 0.5, 0.5));
		let w = nearest_on_tetrahedron(moved[0], moved[1], moved[2], moved[3]).weights;
		assert_near(w, [0.625, 0.125, 0.125, 0.125]);
		assert!(weighted(moved, w).length() <= 1e-6);

		// Outside faces, edge, corner, and slanted face.
		let simplex = [v(0.0, 0.0, 0.0), v(1.0, 0.0, 0.0), v(0.0, 1.0, 0.0), v(0.0, 0.0, 1.0)];
		for (origin, expected) in [
			([0.25, 0.25, -2.0], [0.5, 0.25, 0.25, 0.0]),
			([0.25, -2.0, 0.25], [0.5, 0.25, 0.0, 0.25]),
			([-2.0, 0.25, 0.25], [0.5, 0.0, 0.25, 0.25]),
			([0.25, -1.0, -1.0], [0.75, 0.25, 0.0, 0.0]),
			([0.0, 0.0, 3.0], [0.0, 0.0, 0.0, 1.0]),
			([1.0, 1.0, 1.0], [0.0, 1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0]),
		] {
			let [a, b, c, d] = simplex.map(|c| c - Vector::from_array(origin));
			assert_near(nearest_on_tetrahedron(a, b, c, d).weights, expected);
		}

		// Coplanar degenerate tetrahedron.
		let flat = [v(-1.0, -1.0, 2.0), v(1.0, -1.0, 2.0), v(1.0, 1.0, 2.0), v(-1.0, 1.0, 2.0)];
		let w = nearest_on_tetrahedron(flat[0], flat[1], flat[2], flat[3]).weights;
		assert_closest(flat, w, 1e-6);
		assert_vec_near(weighted(flat, w), v(0.0, 0.0, 2.0), 1e-6);
	}

	#[test]
	fn scattered_simplices_get_their_closest_point() {
		let mut rng = Scattered::new();
		for _ in 0..2000 {
			let offset = rng.vec() * 2.0;
			let [a, b, c, d] = [rng.vec(), rng.vec(), rng.vec(), rng.vec()].map(|p| p + offset);
			assert_nearest([a, b], nearest_on_segment(a, b));
			assert_nearest([a, b, c], nearest_on_triangle(a, b, c));
			assert_nearest([a, b, c, d], nearest_on_tetrahedron(a, b, c, d));
			let [a, b, c, d] = [rng.vec(), rng.vec(), rng.vec(), rng.vec()];
			assert_nearest([a, b, c, d], nearest_on_tetrahedron(a, b, c, d));
		}
	}

	#[test]
	fn nearest_on_simplex_dispatches_all_sizes_with_weights_and_distance() {
		let single = nearest_on_simplex(&[at([1.0, -2.0, 3.0])]);
		assert_eq!((single.weights, single.point, single.distance_squared), ([1.0, 0.0, 0.0, 0.0], v(1.0, -2.0, 3.0), 14.0));

		let seg = nearest_on_simplex(&[at([-1.0, 1.0, 0.0]), at([3.0, 1.0, 0.0])]);
		assert_eq!((seg.weights, seg.point, seg.distance_squared), ([0.75, 0.25, 0.0, 0.0], v(0.0, 1.0, 0.0), 1.0));

		let tri = nearest_on_simplex(&[at([-1.0, -1.0, 2.0]), at([2.0, -1.0, 2.0]), at([-1.0, 2.0, 2.0])]);
		assert_near(tri.weights, [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0, 0.0]);
		assert_vec_near(tri.point, v(0.0, 0.0, 2.0), 1e-6);
		assert_f32_near(tri.distance_squared, 4.0, 1e-5);

		let tet_out = nearest_on_simplex(&[at([-0.25, -0.25, 2.0]), at([0.75, -0.25, 2.0]), at([-0.25, 0.75, 2.0]), at([-0.25, -0.25, 3.0])]);
		assert_near(tet_out.weights, [0.5, 0.25, 0.25, 0.0]);
		assert_vec_near(tet_out.point, v(0.0, 0.0, 2.0), 1e-6);
		assert_f32_near(tet_out.distance_squared, 4.0, 1e-5);

		let tet_in = nearest_on_simplex(&[at([1.0, 1.0, 1.0]), at([-1.0, -1.0, 1.0]), at([-1.0, 1.0, -1.0]), at([1.0, -1.0, -1.0])]);
		assert_near(tet_in.weights, [0.25; 4]);
		assert_eq!((tet_in.point, tet_in.distance_squared), (Vector::zero(), 0.0));
	}

	#[test]
	#[should_panic(expected = "A simplex has one to four points")]
	fn a_simplex_without_points_has_no_nearest_point() {
		nearest_on_simplex::<LocalSpace>(&[]);
	}

	#[test]
	fn a_simplex_holds_a_point_at_the_same_place() {
		let simplex = [at([1.0, 0.0, 0.0]), at([0.0, 2.0, 0.0]), at([0.0, 0.0, 3.0])];
		assert!(has_point(&simplex, &at([0.0, 2.0, 0.0])));
		assert!(has_point(&simplex, &at([0.0, 2.0, 0.0000005])));
		assert!(!has_point(&simplex, &at([0.0, 2.0, 0.00001])));
		assert!(!has_point(&simplex, &at([1.0, 2.0, 3.0])));
		assert!(!has_point(&[], &at([1.0, 0.0, 0.0])));
		assert!(has_point(&simplex, &minkowski_support(|_| pt(5.0, 0.0, 0.0), |_| pt(4.0, 0.0, 0.0), Vector::zero())));
	}

	#[test]
	fn shapes_overlap_handles_hulls_balls_and_degenerate_points() {
		let a = unit_box();
		let hits_hull = |b: &ConvexHull| shapes_overlap(hull_support(&a), hull_support(b));
		for (b, expected) in [
			(box_hull([1.0; 3], [1.5, 0.5, -0.5]), true),
			(box_hull([1.0; 3], [2.5, 0.5, -0.5]), false),
			(box_hull([0.25; 3], [0.5, -0.5, 0.25]), true),
			(box_hull([5.0, 6.0, 7.0], [1.0, 2.0, 3.0]), true),
			(turned_cube([2.3, 2.3, 0.0]), false),
			(turned_cube([1.75, 1.75, 0.0]), false),
			(turned_cube([1.65, 1.65, 0.0]), true),
			(turned_cube([1.0, 1.5, 0.5]), true),
		] {
			assert_eq!(hits_hull(&b), expected);
		}
		assert!(hits_hull(&a));

		for (center, radius, expected) in [
			([2.0, 0.0, 0.0], 1.1, true),
			([2.0, 0.0, 0.0], 0.9, false),
			([2.0, 2.0, 0.0], 1.5, true),
			([2.0, 2.0, 0.0], 1.3, false),
			([2.0, 2.0, 2.0], 1.8, true),
			([2.0, 2.0, 2.0], 1.6, false),
		] {
			assert_eq!(shapes_overlap(hull_support(&a), ball(center, radius)), expected);
		}

		let point = |_| pt(3.0, -2.0, 1.0);
		assert!(shapes_overlap(point, point));
		assert!(!shapes_overlap(point, |_| pt(3.0, -2.0, 1.5)));
		assert!(shapes_overlap(point, |_| pt(3.00005, -2.0, 1.0)));
		assert!(!shapes_overlap(point, |_| pt(3.0002, -2.0, 1.0)));
	}

	#[test]
	fn scattered_shapes_overlap_matches_analytic_bounds() {
		let box_hits = for_scattered_box_pairs(500, 2.0, |ma, ha, mb, hb| {
			let gap = (0..3).map(|i| (ma[i] - mb[i]).abs() - ha[i] - hb[i]).fold(f32::NEG_INFINITY, f32::max);
			let (a, b) = (box_hull(ha, ma), box_hull(hb, mb));
			let hit = shapes_overlap(hull_support(&a), hull_support(&b));
			if gap.abs() > 1e-3 { assert_eq!(hit, gap < 0.0, "boxes {gap} apart"); }
			hit
		});
		assert!((50..450).contains(&box_hits), "{box_hits} of 500 overlap");

		let ball_hits = for_scattered_ball_pairs(2000, 1.0, |ca, ra, cb, rb| {
			let gap = (ca - cb).length() - ra - rb;
			let hit = shapes_overlap(ball(ca.to_array(), ra), ball(cb.to_array(), rb));
			if gap.abs() > 1e-3 { assert_eq!(hit, gap < 0.0, "balls {gap} apart"); }
			hit
		});
		assert!((400..1600).contains(&ball_hits), "{ball_hits} of 2000 overlap");
	}

	#[test]
	fn shapes_contact_for_hulls_balls_and_flat_shapes() {
		let a = unit_box();
		let sa = hull_support(&a);

		// Axis-aligned boxes + swapped symmetry.
		let b = box_hull([1.0; 3], [1.75, 0.5, -0.25]);
		let sb = hull_support(&b);
		let c = shapes_contact(sa, sb).expect("boxes overlap");
		assert_contact_near(&c, [1.0, 0.0, 0.0], 0.25, 1e-6);
		assert_contact(&c, sa, sb, 1e-5);
		assert_f32_near(c.point_on_a().x(), 1.0, 1e-6);
		assert_f32_near(c.point_on_b().x(), 0.75, 1e-6);
		assert!((-0.5..=1.0).contains(&c.point_on_a().y()) && (-1.0..=0.75).contains(&c.point_on_a().z()));
		let swapped = shapes_contact(sb, sa).expect("swapped overlap");
		assert_contact_near(&swapped, [-1.0, 0.0, 0.0], 0.25, 1e-6);
		assert_contact(&swapped, sb, sa, 1e-5);

		// Slanted side of turned cube.
		let reach = 0.8 / SQRT_2;
		let turned = turned_cube([1.0 + reach, 1.0 + reach, 0.0]);
		let c = shapes_contact(sa, hull_support(&turned)).expect("slanted overlap");
		assert_contact_near(&c, [FRAC_1_SQRT_2, FRAC_1_SQRT_2, 0.0], 0.2, 1e-5);
		assert_contact(&c, sa, hull_support(&turned), 1e-5);
		assert_f32_near(c.point_on_a().x(), 1.0, 1e-5);
		assert_f32_near(c.point_on_a().y(), 1.0, 1e-5);

		// Contained box exits through nearest side.
		let (outer, inner) = (box_hull([2.0, 3.0, 4.0], [0.0; 3]), box_hull([0.25; 3], [1.5, 0.5, -1.0]));
		let c = shapes_contact(hull_support(&outer), hull_support(&inner)).expect("contained");
		assert_contact_near(&c, [1.0, 0.0, 0.0], 0.75, 1e-6);
		assert_contact(&c, hull_support(&outer), hull_support(&inner), 1e-5);

		// Ball against hull side.
		let c = shapes_contact(sa, ball([1.75, 0.25, -0.5], 1.0)).expect("ball vs box");
		assert!(c.normal().dot(v(1.0, 0.0, 0.0)) >= 0.9999);
		assert_f32_near(c.depth(), 0.25, 2e-4);
		assert_point_near(c.point_on_a(), pt(1.0, 0.25, -0.5), 0.02);
		assert_point_near(c.point_on_b(), pt(0.75, 0.25, -0.5), 0.02);

		// Flat square inside solid box.
		let square = |d: Vector<LocalSpace>| pt(d.x().signum() * 0.5, 0.75, d.z().signum() * 0.5);
		let c = shapes_contact(sa, square).expect("flat vs solid");
		assert_contact_near(&c, [0.0, 1.0, 0.0], 0.25, 1e-6);
		assert_contact(&c, sa, square, 1e-5);
	}

	#[test]
	fn shapes_apart_or_without_volume_have_no_contact() {
		let (a, b) = (unit_box(), box_hull([1.0; 3], [2.5, 0.0, 0.0]));
		assert!(shapes_contact(hull_support(&a), hull_support(&b)).is_none());
		assert!(shapes_contact(ball([0.0; 3], 1.0), ball([0.0, 3.0, 0.0], 1.5)).is_none());
		let point = |_| pt(3.0, -2.0, 1.0);
		assert!(shapes_contact(point, point).is_none());
	}

	#[test]
	fn scattered_boxes_get_the_contact_of_their_bounds() {
		let contacts = for_scattered_box_pairs(500, 2.0, |ma, ha, mb, hb| {
			let overlaps: [f32; 3] = std::array::from_fn(|i| ha[i] + hb[i] - (ma[i] - mb[i]).abs());
			let mut sorted = overlaps;
			sorted.sort_by(f32::total_cmp);
			let (a, b) = (box_hull(ha, ma), box_hull(hb, mb));
			let (sa, sb) = (hull_support(&a), hull_support(&b));
			let contact = shapes_contact(sa, sb);
			if sorted[0].abs() <= 1e-3 { return false; }
			let Some(c) = contact else {
				assert!(sorted[0] < 0.0, "missing contact for overlap {}", sorted[0]);
				return false;
			};
			assert!(sorted[0] > 0.0);
			assert_f32_near(c.depth(), sorted[0], 1e-5);
			assert_contact(&c, sa, sb, 1e-4);
			if sorted[1] - sorted[0] > 1e-3 {
				let axis = (0..3).find(|&i| overlaps[i] == sorted[0]).unwrap();
				assert_f32_near(c.normal().into_vector().to_array()[axis], (mb[axis] - ma[axis]).signum(), 1e-5);
			}
			true
		});
		assert!(contacts > 50, "{contacts} of 500");
	}

	#[test]
	fn scattered_balls_get_the_contact_between_their_centers() {
		let contacts = for_scattered_ball_pairs(500, 1.0, |ca, ra, cb, rb| {
			let reach = ra + rb;
			let gap = (ca - cb).length() - reach;
			let (sa, sb) = (ball(ca.to_array(), ra), ball(cb.to_array(), rb));
			let contact = shapes_contact(&sa, &sb);
			if gap.abs() <= 1e-3 { return false; }
			let Some(c) = contact else {
				assert!(gap > 0.0, "missing contact for gap {gap}");
				return false;
			};
			assert!(gap < 0.0 && (-2e-4..=1e-5).contains(&(c.depth() + gap)));
			if (cb - ca).length() > 0.05 {
				assert!(c.normal().dot((cb - ca) / (cb - ca).length()) >= 0.999);
			}
			assert_contact(&c, &sa, &sb, 1e-3 + 0.02 * reach);
			true
		});
		assert!(contacts > 100, "{contacts} of 500");
	}

	#[test]
	fn shapes_closest_points_for_apart_and_overlapping_shapes() {
		let a = unit_box();
		let sa = hull_support(&a);

		// Apart boxes + swapped symmetry.
		let b = box_hull([1.0; 3], [2.5, 0.5, -0.25]);
		let (on_a, on_b) = shapes_closest_points(sa, hull_support(&b)).expect("apart");
		assert_vec_near(on_b - on_a, v(0.5, 0.0, 0.0), 1e-6);
		assert_f32_near(on_a.x(), 1.0, 1e-6);
		assert!((-0.5..=1.0).contains(&on_a.y()) && (-1.0..=0.75).contains(&on_a.z()));
		let (on_b, on_a) = shapes_closest_points(hull_support(&b), sa).expect("swapped apart");
		assert_vec_near(on_b - on_a, v(0.5, 0.0, 0.0), 1e-6);

		// Ball beside face, edge, and corner of hull.
		for (center, on_hull) in [
			([3.0, 0.25, -0.5], [1.0, 0.25, -0.5]),
			([3.0, 2.5, 0.5], [1.0, 1.0, 0.5]),
			([2.0, 3.0, -2.5], [1.0, 1.0, -1.0]),
		] {
			let (c, h) = (Point::from_array(center), Point::from_array(on_hull));
			let toward = (h - c) / (h - c).length();
			let (on_a, on_b) = shapes_closest_points(sa, ball(center, 0.5)).expect("outside");
			assert_point_near(on_a, h, 1e-3);
			assert_point_near(on_b, c + toward * 0.5, 1e-3);
		}

		// Overlapping shapes return None.
		assert!(shapes_closest_points(sa, hull_support(&box_hull([1.0; 3], [1.5, 0.5, -0.5]))).is_none());
		assert!(shapes_closest_points(sa, hull_support(&box_hull([0.25; 3], [0.5, -0.5, 0.25]))).is_none());
		assert!(shapes_closest_points(sa, ball([1.5, 0.0, 0.0], 1.0)).is_none());
		assert!(shapes_closest_points(sa, sa).is_none());
	}

	#[test]
	fn scattered_shapes_closest_points_match_analytic_distance() {
		let boxes_apart = for_scattered_box_pairs(500, 3.0, |ma, ha, mb, hb| {
			let gaps: [f32; 3] = std::array::from_fn(|i| (ma[i] - mb[i]).abs() - ha[i] - hb[i]);
			let dist = gaps.iter().map(|g| g.max(0.0).powi(2)).sum::<f32>().sqrt();
			let (a, b) = (box_hull(ha, ma), box_hull(hb, mb));
			let (sa, sb) = (hull_support(&a), hull_support(&b));
			let closest = shapes_closest_points(sa, sb);
			if gaps.into_iter().fold(f32::NEG_INFINITY, f32::max).abs() <= 1e-3 { return false; }
			let Some((on_a, on_b)) = closest else {
				assert!(dist == 0.0);
				return false;
			};
			assert_f32_near((on_b - on_a).length(), dist, 1e-5);
			assert_closest_points((on_a, on_b), sa, sb, 1e-5 + 2e-7 / dist);
			true
		});
		assert!(boxes_apart > 100, "{boxes_apart} of 500");

		let balls_apart = for_scattered_ball_pairs(500, 2.0, |ca, ra, cb, rb| {
			let between = cb - ca;
			let gap = between.length() - ra - rb;
			let closest = shapes_closest_points(ball(ca.to_array(), ra), ball(cb.to_array(), rb));
			if gap.abs() <= 1e-3 { return false; }
			let Some((on_a, on_b)) = closest else {
				assert!(gap < 0.0);
				return false;
			};
			let dir = between / between.length();
			assert_point_near(on_a, ca + dir * ra, 5e-3);
			assert_point_near(on_b, cb - dir * rb, 5e-3);
			assert_f32_near((on_b - on_a).length(), gap, 1e-5);
			true
		});
		assert!(balls_apart > 100, "{balls_apart} of 500");
	}

	#[test]
	fn rounded_points_get_the_contact_of_two_balls() {
		let contacts = for_scattered_ball_pairs(500, 1.0, |ca, ra, cb, rb| {
			let expected = math::collision::sphere_vs_sphere(&math::Sphere::new(ca, ra), &math::Sphere::new(cb, rb));
			let contact = rounded_shapes_contact(|_| ca, ra, |_| cb, rb);
			let gap = (cb - ca).length() - ra - rb;
			if gap.abs() <= 1e-3 || (cb - ca).length() <= 1e-3 { return false; }
			assert_eq!(contact.is_some(), expected.is_some());
			let (Some(c), Some(e)) = (contact, expected) else { return false; };
			assert_contact_near(&c, e.normal().into_vector().to_array(), e.depth(), 1e-5);
			assert_point_near(c.point_on_a(), e.point_on_a(), 1e-5);
			assert_point_near(c.point_on_b(), e.point_on_b(), 1e-5);
			true
		});
		assert!(contacts > 100, "{contacts} of 500");
	}

	#[test]
	fn a_rounded_point_gets_an_exact_contact_with_a_hull() {
		let hull = unit_box();
		let contact_with = |center: [f32; 3], r: f32| {
			let c = Point::from_array(center);
			rounded_shapes_contact(hull_support(&hull), 0.0, move |_| c, r)
		};

		let c = contact_with([1.75, 0.25, -0.5], 1.0).expect("hits side");
		assert_contact_near(&c, [1.0, 0.0, 0.0], 0.25, 1e-6);
		assert_point_near(c.point_on_a(), pt(1.0, 0.25, -0.5), 1e-6);
		assert_point_near(c.point_on_b(), pt(0.75, 0.25, -0.5), 1e-6);
		assert!(contact_with([1.75, 0.25, -0.5], 0.7).is_none());

		let c = contact_with([2.0, 2.0, 2.0], 1.8).expect("hits corner");
		let slant = 1.0 / 3f32.sqrt();
		assert_contact_near(&c, [slant; 3], 1.8 - 3f32.sqrt(), 1e-6);
		assert_point_near(c.point_on_a(), pt(1.0, 1.0, 1.0), 1e-6);
		assert!(contact_with([2.0, 2.0, 2.0], 1.7).is_none());

		let c = contact_with([0.5, 0.0, 0.0], 0.25).expect("center inside");
		assert_contact_near(&c, [1.0, 0.0, 0.0], 0.75, 1e-6);
		assert_point_near(c.point_on_a(), pt(1.0, 0.0, 0.0), 1e-6);
		assert_point_near(c.point_on_b(), pt(0.25, 0.0, 0.0), 1e-6);
	}

	#[test]
	fn a_rounded_segment_gets_the_contact_of_a_capsule() {
		let hull = unit_box();
		let seg = |d: Vector<LocalSpace>| pt(1.2, 0.6f32.copysign(d.y()), 0.25);
		let c = rounded_shapes_contact(hull_support(&hull), 0.0, seg, 0.3).expect("capsule hits");
		assert_contact_near(&c, [1.0, 0.0, 0.0], 0.1, 1e-6);
		assert_vec_near(c.point_on_a() - c.point_on_b(), v(0.1, 0.0, 0.0), 1e-6);
		assert_f32_near(c.point_on_a().x(), 1.0, 1e-6);
		assert!(c.point_on_a().y().abs() <= 0.6);
	}

	#[test]
	fn working_storage_that_was_used_finds_the_same_contacts_as_new_storage() {
		let (mut rng, mut used, mut contacts) = (Scattered::new(), ContactScratch::default(), 0);
		for i in 0..300 {
			let (ma, mb, sa, sb) = (rng.vec().to_array(), rng.vec().to_array(), rng.half_sizes(), rng.half_sizes());
			let (reused, fresh) = if i % 2 == 0 {
				let (a, b) = (box_hull(sa, ma), box_hull(sb, mb));
				(super::shapes_contact(hull_support(&a), hull_support(&b), &mut used), shapes_contact(hull_support(&a), hull_support(&b)))
			} else {
				let (a, b) = (ball(ma, sa[0]), ball(mb, sb[0]));
				(super::shapes_contact(&a, &b, &mut used), shapes_contact(&a, &b))
			};
			assert_eq!(reused, fresh, "pair {i}");
			contacts += usize::from(reused.is_some());
		}
		assert!(contacts > 50, "{contacts} of 300");
	}

	#[test]
	fn a_contact_is_the_same_whichever_direction_the_search_starts_along() {
		let a = unit_box();
		let starts = [None, Some(v(1.0, 0.0, 0.0)), Some(v(-3.0, 0.0, 0.0)), Some(v(0.0, 0.0, 2.0)), Some(v(0.4, -0.7, 0.2)), Some(Vector::zero())];
		for (place, depth) in [(1.5, Some(0.7)), (2.1, Some(0.1)), (2.5, None)] {
			let b = box_hull([1.0; 3], [place, 0.3, -0.2]);
			for start in starts {
				let c = super::rounded_shapes_contact(hull_support(&a), 0.1, hull_support(&b), 0.1, start, None, 0.0, &mut ContactScratch::default());
				assert_eq!(c.is_some(), depth.is_some(), "at {place} from {start:?}");
				if let (Some(c), Some(d)) = (c, depth) {
					assert_contact_near(&c, [1.0, 0.0, 0.0], d, 1e-5);
				}
			}
		}
	}

	#[test]
	fn shapes_that_are_apart_get_a_contact_with_their_gap_when_it_is_within_reach() {
		let (a, b) = (unit_box(), box_hull([1.0; 3], [2.5, 0.3, -0.2]));
		let query = |within| super::rounded_shapes_contact(hull_support(&a), 0.1, hull_support(&b), 0.1, None, None, within, &mut ContactScratch::default());

		assert!(query(0.0).is_none() && query(0.2).is_none());
		for within in [0.4, f32::INFINITY] {
			let c = query(within).expect("within reach");
			let n: Vector<LocalSpace> = c.normal().into();
			assert_contact_near(&c, [1.0, 0.0, 0.0], -0.3, 1e-5);
			assert_f32_near(c.point_on_a().x(), 1.1, 1e-5);
			assert_vec_near(c.point_on_b() - c.point_on_a(), n * 0.3, 1e-5);
		}
	}

	#[test]
	fn a_contact_is_on_the_surface_when_another_plane_is_as_near() {
		let tips = [[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, -1.0]]
			.map(Point::<LocalSpace>::from_array);
		let (diamond, cube) = (build_convex_hull(&tips).unwrap(), box_hull([0.5; 3], [1.25, -0.25, 0.25]));
		let (sa, sb) = (hull_support(&diamond), hull_support(&cube));
		for extent in [None, Some(4.0), Some(100.0)] {
			let c = super::rounded_shapes_contact(sa, 0.0, sb, 0.0, None, extent, 0.0, &mut ContactScratch::default()).expect("inside");
			assert_contact_near(&c, [1.0, 0.0, 0.0], 0.25, 1e-5);
			assert_contact(&c, sa, sb, 1e-5);
		}
	}

	#[test]
	fn a_ray_meets_a_box_and_capsule_at_the_entry_surface() {
		let cube = unit_box();
		let cast_box = |r| rounded_shape_ray_cast(hull_support(&cube), 0.0, &r, f32::INFINITY);
		assert_hit(cast_box(ray([5.0, 0.3, -0.2], [-1.0, 0.0, 0.0])), 4.0, [1.0, 0.0, 0.0]);
		assert_hit(cast_box(ray([0.4, -3.0, 0.9], [0.0, 1.0, 0.0])), 2.0, [0.0, -1.0, 0.0]);
		assert_hit(cast_box(ray([0.0, 3.0, 0.0], [0.0, -2.0, 0.5])), 4.25f32.sqrt(), [0.0, 1.0, 0.0]);

		let turned = turned_cube([0.0; 3]);
		let hit = rounded_shape_ray_cast(hull_support(&turned), 0.0, &ray([5.0, 0.5, 0.0], [-1.0, 0.0, 0.0]), f32::INFINITY);
		assert_hit(hit, 5.0 - (SQRT_2 - 0.5), [1.0, 1.0, 0.0]);

		let seg = |d: Vector<LocalSpace>| pt(0.0, 0.6f32.copysign(d.y()), 0.0);
		let cast_cap = |r| rounded_shape_ray_cast(seg, 0.3, &r, f32::INFINITY);
		assert_hit(cast_cap(ray([5.0, 0.2, 0.0], [-1.0, 0.0, 0.0])), 4.7, [1.0, 0.0, 0.0]);
		assert_hit(cast_cap(ray([0.0, 5.0, 0.0], [0.0, -1.0, 0.0])), 4.1, [0.0, 1.0, 0.0]);
		let h = 0.08f32.sqrt();
		assert_hit(cast_cap(ray([0.1, 5.0, 0.0], [0.0, -1.0, 0.0])), 4.4 - h, [0.1, h, 0.0]);
	}

	#[test]
	fn a_ray_misses_or_hits_at_once_at_boundaries() {
		let cube = aligned_box([-1.0; 3], [1.0; 3]);
		let ball = |_| Point::<LocalSpace>::origin();
		for (support, radius) in [(&cube as &dyn Fn(_) -> _, 0.0), (&ball, 1.0)] {
			let cast = |r, max| rounded_shape_ray_cast(support, radius, &r, max);
			assert!(cast(ray([5.0, 1.01, 0.0], [-1.0, 0.0, 0.0]), f32::INFINITY).is_none());
			assert!(cast(ray([5.0, 0.0, 0.0], [1.0, 0.0, 0.0]), f32::INFINITY).is_none());
			assert!(cast(ray([5.0, 0.0, 0.0], [-1.0, 0.0, 0.0]), 3.9).is_none());
			assert_hit(cast(ray([5.0, 0.0, 0.0], [-1.0, 0.0, 0.0]), 4.0), 4.0, [1.0, 0.0, 0.0]);

			assert_hit(cast(ray([0.5, 0.0, 0.0], [1.0, 0.0, 0.0]), 0.5), 0.0, [-1.0, 0.0, 0.0]);
			assert_hit(cast(ray([0.0, 0.0, 0.0], [0.0, 1.0, 1.0]), 0.5), 0.0, [0.0, -1.0, -1.0]);
			assert_hit(cast(ray([1.0, 0.0, 0.0], [1.0, 0.0, 0.0]), 0.5), 0.0, [-1.0, 0.0, 0.0]);
		}
	}

	#[test]
	fn scattered_rays_and_segments_meet_boxes_where_they_enter_their_slabs() {
		let (mut rng, mut hits) = (Scattered::new(), 0);
		for _ in 0..2000 {
			let (mid, half) = (rng.vec().to_array(), rng.half_sizes());
			let grown = |by: f32| AABB::new(Point::from_array(mid) - Vector::from_array(half.map(|s| s + by)), Point::from_array(mid) + Vector::from_array(half.map(|s| s + by)));
			let (min, max) = (grown(0.0).min().to_array(), grown(0.0).max().to_array());
			let origin = Point::from_array(mid) + rng.vec() * 4.0;
			let Ok(dir) = (Point::from_array(mid) + rng.vec() * 1.5 - origin).normalized() else { continue; };
			let (r, len) = (Ray::new(origin, dir), rng.vec().x().abs() * 6.0);

			let entry = |aabb: &AABB<LocalSpace>, l: f32| math::collision::ray_aabb_intersection(&r, aabb).filter(|&t| t <= l);
			if entry(&grown(-1e-3), len - 1e-3).is_some() != entry(&grown(1e-3), len + 1e-3).is_some() { continue; }
			let expected = entry(&grown(0.0), len);
			let hit = rounded_shape_ray_cast(aligned_box(min, max), 0.0, &r, len);
			assert_eq!(hit.is_some(), expected.is_some());
			let (Some((dist, normal)), Some(expected)) = (hit, expected) else { continue; };
			hits += 1;
			assert_f32_near(dist, expected, 1e-4);
			if dist > 0.0 {
				assert!(normal.dot(dir.into_vector()) < 0.0);
				assert_f32_near(normal.dot(aligned_box(min, max)(normal.into_vector()) - r.point_at(dist)), 0.0, 1e-4);
			}
		}
		assert!(hits > 200, "{hits} of 2000");
	}

	#[test]
	fn scattered_rays_meet_balls_where_their_lines_cross_the_ball() {
		let (mut rng, mut hits) = (Scattered::new(), 0);
		for _ in 0..2000 {
			let (center, radius) = (Point::<LocalSpace>::origin() + rng.vec(), rng.radius());
			let origin = center + rng.vec() * 4.0;
			let Ok(dir) = (center + rng.vec() * 1.5 * radius - origin).normalized() else { continue; };
			let r = Ray::new(origin, dir);
			let offset = center - r.origin();
			if ((offset - dir * dir.dot(offset)).length() - radius).abs() <= 1e-3 { continue; }

			let (off, along) = (offset.to_array().map(f64::from), dir.into_vector().to_array().map(f64::from));
			let proj: f64 = (0..3).map(|i| off[i] * along[i]).sum();
			let disc = f64::from(radius).powi(2) - (off.iter().map(|x| x * x).sum::<f64>() - proj * proj);
			let expected = (disc >= 0.0)
				.then(|| (proj - disc.sqrt(), proj + disc.sqrt()))
				.filter(|&(_, exit)| exit >= 0.0)
				.map(|(entry, _)| entry.max(0.0) as f32);

			let hit = rounded_shape_ray_cast(|_| center, radius, &r, f32::INFINITY);
			assert_eq!(hit.is_some(), expected.is_some());
			let (Some((dist, normal)), Some(expected)) = (hit, expected) else { continue; };
			hits += 1;
			assert_f32_near(dist, expected, 2e-4);
			let gap = (r.point_at(dist) - center).length() - radius;
			assert!(gap <= 1.1e-4 && (dist == 0.0 || gap >= -1e-5));
			if dist > 0.0 {
				assert_vec_near(normal.into_vector(), (r.point_at(dist) - center).normalized().unwrap().into_vector(), 1e-3);
			}
		}
		assert!(hits > 300, "{hits} of 2000");
	}
}
