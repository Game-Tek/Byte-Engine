use math::{NormalizationError, Point, Ray, UnitVector};

use crate::core::handle::Handle;

/// The `RayQuery` struct asks the physics world which body a ray or a segment meets first, for gameplay that needs
/// to know what lies along a line, such as the ground under a character or what a shot hits.
///
/// Create it on the world scope with [`crate::core::factory::Creator::create`], and keep the handle that
/// returns. The physics world answers every
/// query once, after its next step, by creating a [`RayQueryResponse`] that carries the query's handle. Read the
/// responses from a listener of the world's factory for `RayQueryResponse`, created before the query.
///
/// Give it a radius with [`Self::with_radius`] to sweep a ball along the ray, for things that need room along the
/// line, such as a camera held back from walls, and name the asker's own body with [`Self::ignoring`] so it doesn't
/// meet itself.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RayQuery {
	ray: Ray,
	max_distance: f32,
	/// The radius of the ball swept along the ray; zero sweeps a point.
	radius: f32,
	/// The body the query passes over as if it weren't there.
	ignored: Option<Handle>,
}

impl RayQuery {
	/// Creates a query for the first body that `ray` meets within `max_distance` of its origin. Pass infinity for a
	/// ray without an end. Queries with a non-finite origin or a negative or NaN `max_distance` report no hit.
	pub fn new(ray: Ray, max_distance: f32) -> Self {
		Self {
			ray,
			max_distance,
			radius: 0.0,
			ignored: None,
		}
	}

	/// Returns the query sweeping a ball of `radius` along the ray instead of a point. Its hit distance is then how
	/// far the ball's center travels before the ball touches a body. A negative or non-finite radius reports no hit.
	pub fn with_radius(self, radius: f32) -> Self {
		Self { radius, ..self }
	}

	/// Returns the query passing over `body`, such as the body of the character that asks, so the answer is the first
	/// other body met.
	pub fn ignoring(self, body: Handle) -> Self {
		Self {
			ignored: Some(body),
			..self
		}
	}

	/// Creates a query for the first body that the segment from `start` to `end` meets, counted from `start`.
	///
	/// Returns an error when `start` or `end` is non-finite or both are at the same place, which leaves the segment
	/// without a direction.
	pub fn segment(start: Point, end: Point) -> Result<Self, NormalizationError> {
		if !math::is_finite(start) || !math::is_finite(end) {
			return Err(NormalizationError::NonFinite);
		}
		let (direction, length) = (end - start).normalize_with_length()?;
		Ok(Self::new(Ray::new(start, direction), length))
	}

	/// Returns the ray the query is made along.
	pub fn ray(&self) -> Ray {
		self.ray
	}

	/// Returns how far along the ray the query looks.
	pub fn max_distance(&self) -> f32 {
		self.max_distance
	}

	/// Returns the radius of the ball swept along the ray; zero for a point.
	pub fn radius(&self) -> f32 {
		self.radius
	}

	/// Returns the body the query passes over, if any.
	pub fn ignored(&self) -> Option<Handle> {
		self.ignored
	}
}

/// The `RayQueryResponse` struct answers a [`RayQuery`], so that the gameplay that asked can match the answer to its
/// question by the query's handle.
///
/// The physics world creates one for every query, with a handle of its own. Read the query's handle with
/// [`Self::query`], and what the ray met with [`Self::hit`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RayQueryResponse {
	query: Handle,
	hit: Option<RayHit>,
}

impl RayQueryResponse {
	/// Creates the response to the query created with the handle `query`.
	pub(crate) fn new(query: Handle, hit: Option<RayHit>) -> Self {
		Self { query, hit }
	}

	/// Returns the handle the answered [`RayQuery`] was created with.
	pub fn query(&self) -> Handle {
		self.query
	}

	/// Returns where the ray first met a body, or `None` when it met none within its length.
	pub fn hit(&self) -> Option<RayHit> {
		self.hit
	}
}

/// The `RayHit` struct describes where a queried ray first meets a body, so that gameplay can act on that body and
/// place things on its surface.
///
/// A ray that starts inside a body, or on its surface, meets it at a distance of zero, with a normal that leads back
/// along the ray.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RayHit {
	body: Handle,
	distance: f32,
	point: Point,
	normal: UnitVector,
}

impl RayHit {
	/// Creates a hit on the body created with the handle `body`, `distance` along `ray`.
	pub(crate) fn new(body: Handle, ray: &Ray, distance: f32, normal: UnitVector) -> Self {
		Self {
			body,
			distance,
			point: ray.point_at(distance),
			normal,
		}
	}

	/// Returns the handle the body was created with.
	pub fn body(&self) -> Handle {
		self.body
	}

	/// Returns how far along the ray it meets the body.
	pub fn distance(&self) -> f32 {
		self.distance
	}

	/// Returns where the ray meets the body, in world space. For a query with a radius, it is where the swept ball's
	/// center is when the ball touches the body.
	pub fn point(&self) -> Point {
		self.point
	}

	/// Returns the body's outward surface normal where the ray meets it.
	pub fn normal(&self) -> UnitVector {
		self.normal
	}
}
