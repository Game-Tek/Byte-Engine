use math::{
	Degrees, Matrix, Orientation, Plane, Point, Ray, UnitVector, Vector, WorldSpace, asymmetric_projection_matrix, inverse,
	orthographic_matrix, projection_matrix,
};
use maths_rs::{Vec3f, Vec4f, mat::MatTranslate as _};

/// The `View` struct provides projection and orientation data shared by
/// cameras, lights, render sinks, and shader setup.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct View {
	projection: Matrix,
	view: Matrix,

	near: f32,
	far: f32,
	y_fov: Degrees,
	aspect_ratio: f32,
	/// The left, right, up, and down field-of-view tangents of an asymmetric frustum, so new clipping planes keep it.
	/// `None` for a frustum centered on the view direction.
	tangents: Option<[f32; 4]>,
}

impl View {
	/// Creates a perspective view for camera-style scene rendering.
	pub fn new_perspective(
		fov: Degrees,
		aspect_ratio: f32,
		near: f32,
		far: f32,
		position: Point,
		direction: UnitVector,
	) -> Self {
		Self::new_perspective_with_up(fov, aspect_ratio, near, far, position, direction, up_reference(direction))
	}

	/// Creates a perspective view with an explicit up direction when a stable image orientation matters.
	pub fn new_perspective_with_up(
		fov: Degrees,
		aspect_ratio: f32,
		near: f32,
		far: f32,
		position: Point,
		direction: UnitVector,
		up: UnitVector,
	) -> Self {
		let up = if direction.dot(up.into_vector()).abs() < 0.99 {
			up
		} else {
			up_reference(direction)
		};
		let fov_degrees = if fov.value().is_finite() {
			fov.value().clamp(0.001, 179.999)
		} else {
			45.0
		};
		let fov = Degrees::new(fov_degrees);
		let aspect_ratio = if aspect_ratio.is_finite() && aspect_ratio > 0.0 {
			aspect_ratio.max(1e-6)
		} else {
			1.0
		};
		let (near, far) = sanitize_clip_planes(near, far);
		Self {
			projection: projection_matrix(fov, aspect_ratio, near, far),
			view: world_view_matrix_with_up(position, direction, up),
			near,
			far,
			y_fov: fov,
			aspect_ratio,
			tangents: None,
		}
	}

	/// Creates the view that leaves positions unchanged, for a sink that shows no scene, such as a window that shows
	/// only an interface.
	pub fn identity() -> Self {
		Self {
			projection: Matrix::identity(),
			view: Matrix::identity(),
			near: 0.0,
			far: 1.0,
			y_fov: Degrees::new(0.0),
			aspect_ratio: 1.0,
			tangents: None,
		}
	}

	/// Creates an orthographic view for light, editor, or flat scene rendering.
	pub fn new_orthographic(
		left: f32,
		right: f32,
		bottom: f32,
		top: f32,
		near: f32,
		far: f32,
		position: Point,
		direction: UnitVector,
	) -> Self {
		Self {
			projection: orthographic_matrix(left, right, bottom, top, near, far),
			view: world_view_matrix_with_up(position, direction, up_reference(direction)),
			near,
			far,
			y_fov: Degrees::new(0.0),
			aspect_ratio: 0.0,
			tangents: None,
		}
	}

	/// Creates a perspective view whose frustum the four field-of-view tangents bound, placed at `position` and turned
	/// by `orientation`, which keeps its roll.
	///
	/// Use it for a view whose frustum isn't centered on its view direction, such as one eye of an XR display, which
	/// [`crate::rendering::make_xr_view_from_camera`] builds. The view looks along `orientation` applied to +Z. See
	/// [Views](/docs/reference/xr#views).
	pub fn new_asymmetric(
		[tan_left, tan_right, tan_up, tan_down]: [f32; 4],
		near: f32,
		far: f32,
		position: Point,
		orientation: Orientation,
	) -> Self {
		let [right, up, forward] = orientation.axes::<WorldSpace>();
		// The basis rows are the view's right, up, and forward axes, as for a view built from a direction.
		let basis = Matrix::from((
			Vec4f::from((right.into_maths(), 0.0)),
			Vec4f::from((up.into_maths(), 0.0)),
			Vec4f::from((forward.into_maths(), 0.0)),
			Vec4f::new(0.0, 0.0, 0.0, 1.0),
		));
		let (near, far) = sanitize_clip_planes(near, far);
		let vertical_span = tan_up - tan_down;
		let horizontal_span = tan_right - tan_left;
		let (tan_left, tan_right, tan_up, tan_down) = if tan_left.is_finite()
			&& tan_right.is_finite()
			&& tan_up.is_finite()
			&& tan_down.is_finite()
			&& horizontal_span.abs() > f32::EPSILON
			&& vertical_span.abs() > f32::EPSILON
		{
			(tan_left, tan_right, tan_up, tan_down)
		} else {
			(-1.0, 1.0, 1.0, -1.0)
		};
		let y_fov_degrees = (tan_up.atan() - tan_down.atan()).to_degrees().abs().clamp(0.001, 179.999);
		let aspect_ratio = ((tan_right - tan_left) / (tan_up - tan_down)).abs().max(1e-6);
		Self {
			projection: asymmetric_projection_matrix(tan_left, tan_right, tan_up, tan_down, near, far),
			view: basis * Matrix::from_translation(-position.into_maths()),
			near,
			far,
			// The equivalent symmetric frustum, for passes that only need its size, such as level-of-detail selection.
			y_fov: Degrees::new(y_fov_degrees),
			aspect_ratio,
			tangents: Some([tan_left, tan_right, tan_up, tan_down]),
		}
	}

	/// Creates a perspective view with this view's settings and new clipping planes.
	pub fn from_from_z_planes(&self, near: f32, far: f32) -> Self {
		let (near, far) = sanitize_clip_planes(near, far);
		if let Some([tan_left, tan_right, tan_up, tan_down]) = self.tangents {
			return Self {
				projection: asymmetric_projection_matrix(tan_left, tan_right, tan_up, tan_down, near, far),
				near,
				far,
				..*self
			};
		}
		Self {
			projection: projection_matrix(self.y_fov, self.aspect_ratio, near, far),
			near,
			far,
			..*self
		}
	}

	/// Creates the view that shows every point `offset` pixels away from where this view shows it, on an image of
	/// `extent` pixels, with `x` growing right and `y` growing down. Depth is unchanged.
	///
	/// Temporal antialiasing renders each frame through a different sub-pixel offset; see
	/// `Sink::with_jitter`.
	pub fn with_pixel_offset(&self, offset: [f32; 2], extent: utils::Extent) -> Self {
		// A clip-space translation scaled by w moves every point by the same amount in normalized device coordinates,
		// whose y grows up, while pixel rows grow down.
		let x = 2.0 * offset[0] / extent.width().max(1) as f32;
		let y = -2.0 * offset[1] / extent.height().max(1) as f32;
		let translation = Matrix::from((
			Vec4f::new(1.0, 0.0, 0.0, x),
			Vec4f::new(0.0, 1.0, 0.0, y),
			Vec4f::new(0.0, 0.0, 1.0, 0.0),
			Vec4f::new(0.0, 0.0, 0.0, 1.0),
		));
		Self {
			projection: translation * self.projection,
			..*self
		}
	}

	/// Returns the projection matrix.
	pub fn projection(&self) -> Matrix {
		self.projection
	}

	/// Returns the view matrix.
	pub fn view(&self) -> Matrix {
		self.view
	}

	/// Returns the camera's world-space position, for passes that measure distances or rays from the eye.
	pub fn eye(&self) -> Vec3f {
		// The translation column of the inverse view is the camera's world position.
		Vec3f::from(inverse(self.view).get_column(3))
	}

	/// Returns the projection matrix multiplied by the view matrix.
	pub fn view_projection(&self) -> Matrix {
		self.projection * self.view
	}

	/// Returns the vertical field of view used by perspective projections.
	pub fn y_fov(&self) -> Degrees {
		self.y_fov
	}

	/// Returns the near clipping plane distance.
	pub fn near(&self) -> f32 {
		self.near
	}

	/// Returns the far clipping plane distance.
	pub fn far(&self) -> f32 {
		self.far
	}

	/// Returns the constants that turn this view's reversed device depth `d` into positive view depth, as
	/// `numerator / (d + denominator_offset)`, in that order. Shaders that read `Depth` and need distances, such as
	/// temporal antialiasing and motion blur, take them as parameters.
	pub fn depth_unprojection(&self) -> (f32, f32) {
		if !(self.near.is_finite() && self.far.is_finite() && self.near > 0.0 && self.far > self.near) {
			return (0.0, 0.0);
		}
		let clip_range = self.far - self.near;
		// The projection maps z to depth as a + b / z. These constants reconstruct positive z as b / (depth - a).
		(self.near * self.far / clip_range, self.near / clip_range)
	}

	/// Returns the horizontal field of view, the vertical one scaled by the aspect ratio, and the vertical one.
	pub fn fov(&self) -> [f32; 2] {
		[self.y_fov.value() * self.aspect_ratio, self.y_fov.value()]
	}

	/// Returns the width-to-height aspect ratio used by perspective projections.
	pub fn aspect_ratio(&self) -> f32 {
		self.aspect_ratio
	}

	/// Returns where this view shows the world-space `point`, in normalized device coordinates: `x` from `-1` at the
	/// left edge to `1` at the right, `y` from `-1` at the bottom to `1` at the top. Returns `None` for a point at or
	/// behind the eye, which a perspective view cannot show.
	///
	/// Use it to place screen-space marks, such as an editor gizmo, over what the view shows. [`Self::ray`] maps the
	/// other way.
	pub fn project(&self, point: Point) -> Option<[f32; 2]> {
		let clip = self.view_projection() * Vec4f::new(point.x(), point.y(), point.z(), 1.0);
		(clip.w > f32::EPSILON).then_some([clip.x / clip.w, clip.y / clip.w])
	}

	/// Returns the world-space ray from the near plane through the point at normalized device coordinates `ndc`, as
	/// [`Self::project`] gives them.
	///
	/// Use it to find what lies under the pointer, such as with
	/// [`RayQuery`](crate::simulation::physics::RayQuery), or to drag something along a line or plane in the world.
	pub fn ray(&self, ndc: [f32; 2]) -> Ray {
		let fallback = || {
			let eye = self.eye();
			let origin = if eye.x.is_finite() && eye.y.is_finite() && eye.z.is_finite() {
				Point::from_maths(eye)
			} else {
				Point::origin()
			};
			Ray::new(origin, UnitVector::z_axis())
		};
		if !ndc[0].is_finite() || !ndc[1].is_finite() {
			return fallback();
		}
		let inverse_view_projection = inverse(self.view_projection());
		// Depth is reversed: the near plane sits at 1 and the far plane at 0.
		let unproject = |depth: f32| -> Option<Point> {
			let point = inverse_view_projection * Vec4f::new(ndc[0], ndc[1], depth, 1.0);
			if !point.w.is_finite() || point.w.abs() <= f32::EPSILON {
				return None;
			}
			let world = Vec3f::from(point) / point.w;
			(world.x.is_finite() && world.y.is_finite() && world.z.is_finite()).then(|| Point::from_maths(world))
		};
		let (Some(near), Some(far)) = (unproject(1.0), unproject(0.0)) else {
			return fallback();
		};
		let Ok(direction) = (far - near).normalized() else {
			return Ray::new(near, UnitVector::z_axis());
		};
		Ray::new(near, direction)
	}

	/// Returns the view-frustum corners as world-space points.
	pub fn get_frustum_corners(&self) -> [Point; 8] {
		let inverse_view_projection = inverse(self.view_projection());
		let mut corners = [Point::origin(); 8];

		for (index, corner) in corners.iter_mut().enumerate() {
			let x = if index & 1 == 0 { -1.0 } else { 1.0 };
			let y = if index & 2 == 0 { -1.0 } else { 1.0 };
			let z = if index & 4 == 0 { 0.0 } else { 1.0 };
			let homogeneous_corner = inverse_view_projection * Vec4f::new(x, y, z, 1.0);

			if homogeneous_corner.w.is_finite() && homogeneous_corner.w.abs() > f32::EPSILON {
				// Perspective division converts the explicit clip-space boundary back into a world point.
				let world = Vec3f::from(homogeneous_corner) / homogeneous_corner.w;
				if world.x.is_finite() && world.y.is_finite() && world.z.is_finite() {
					*corner = Point::from_maths(world);
				}
			}
		}

		corners
	}

	/// Returns the view-frustum planes in world space.
	pub fn get_frustum_planes(&self) -> [Plane; 6] {
		let pv = self.view_projection();

		let r0 = Vec4f::new(pv[0], pv[1], pv[2], pv[3]); // Right
		let r1 = Vec4f::new(pv[4], pv[5], pv[6], pv[7]); // Up
		let r2 = Vec4f::new(pv[8], pv[9], pv[10], pv[11]); // Forward
		let r3 = Vec4f::new(pv[12], pv[13], pv[14], pv[15]); // Clip space

		[
			plane_from_coefficients(Vec4f::new(r3.x + r0.x, r3.y + r0.y, r3.z + r0.z, r3.w + r0.w)), // Left
			plane_from_coefficients(Vec4f::new(r3.x - r0.x, r3.y - r0.y, r3.z - r0.z, r3.w - r0.w)), // Right
			plane_from_coefficients(Vec4f::new(r3.x + r1.x, r3.y + r1.y, r3.z + r1.z, r3.w + r1.w)), // Bottom
			plane_from_coefficients(Vec4f::new(r3.x - r1.x, r3.y - r1.y, r3.z - r1.z, r3.w - r1.w)), // Top
			plane_from_coefficients(Vec4f::new(r3.x + r2.x, r3.y + r2.y, r3.z + r2.z, r3.w + r2.w)), // Near
			plane_from_coefficients(Vec4f::new(r3.x - r2.x, r3.y - r2.y, r3.z - r2.z, r3.w - r2.w)), // Far
		]
	}
}

/// Returns the up direction a view along `direction` is oriented by: the world's y axis, or its z axis when looking
/// straight up or down, where the y axis is nearly colinear with the view.
fn up_reference(direction: UnitVector) -> UnitVector {
	let up = UnitVector::<WorldSpace>::y_axis();
	if direction.dot(up.into_vector()).abs() > 0.99 {
		UnitVector::<WorldSpace>::z_axis()
	} else {
		up
	}
}

/// Builds a view matrix from explicit, non-colinear forward and up directions.
fn world_view_matrix_with_up(position: Point, direction: UnitVector, up: UnitVector) -> Matrix {
	let x_basis = maths_rs::normalize(maths_rs::cross(up.into_maths(), direction.into_maths()));
	// Whatever the up axis, keep the same winding so raster and normal-cone culling agree.
	let y_basis = maths_rs::normalize(maths_rs::cross(direction.into_maths(), x_basis));
	let orientation = Matrix::from((
		Vec4f::from((x_basis, 0.0)),
		Vec4f::from((y_basis, 0.0)),
		Vec4f::from((direction.into_maths(), 0.0)),
		Vec4f::new(0.0, 0.0, 0.0, 1.0),
	));

	orientation * Matrix::from_translation(-position.into_maths())
}

/// Sanitizes perspective clip planes so `0 < near < far` and both are finite.
fn sanitize_clip_planes(near: f32, far: f32) -> (f32, f32) {
	let near = if near.is_finite() && near > 0.0 {
		near.clamp(1e-6, 1e15)
	} else {
		0.1
	};
	let far = if far.is_finite() && far > near {
		far.min(1e16)
	} else {
		(near * 2.0).max(near + 0.1).min(1e16)
	};
	(near, far)
}

/// Converts an extracted homogeneous plane into the unit-normal representation required by [`Plane`].
fn plane_from_coefficients(coefficients: Vec4f) -> Plane {
	let unnormalized_normal = Vector::<WorldSpace>::from_maths(Vec3f::new(coefficients.x, coefficients.y, coefficients.z));
	match unnormalized_normal.normalize_with_length() {
		Ok((normal, length)) if length.is_finite() && length > 0.0 && coefficients.w.is_finite() => {
			Plane::new(normal, coefficients.w / length)
		}
		_ => Plane::new(UnitVector::z_axis(), 0.0),
	}
}

#[cfg(test)]
mod tests {
	use super::*;

	fn assert_point_near(actual: Point, expected: Point) {
		assert!((actual.x() - expected.x()).abs() < 0.001);
		assert!((actual.y() - expected.y()).abs() < 0.001);
		assert!((actual.z() - expected.z()).abs() < 0.001);
	}

	/// Where `view` shows the view-space point `point`, in normalized device coordinates.
	fn project(view: View, point: Vec3f) -> Vec3f {
		let clip = view.projection() * Vec4f::new(point.x, point.y, point.z, 1.0);
		Vec3f::new(clip.x / clip.w, clip.y / clip.w, clip.z / clip.w)
	}

	#[test]
	fn a_pixel_offset_moves_every_depth_by_the_same_pixels_and_keeps_depth() {
		let view = View::new_perspective(Degrees::new(50.0), 2.0, 0.1, 100.0, Point::origin(), UnitVector::z_axis());
		let extent = utils::Extent::rectangle(200, 100);
		let offset = [0.25, -0.375];
		let moved = view.with_pixel_offset(offset, extent);
		for point in [Vec3f::new(0.4, -0.2, 3.0), Vec3f::new(-5.0, 2.0, 40.0)] {
			let (original, shifted) = (project(view, point), project(moved, point));
			// Normalized device coordinates span 2 across the image, and y grows up while pixel rows grow down.
			assert!((shifted.x - original.x - offset[0] * 2.0 / 200.0).abs() < 1e-5, "{point:?}");
			assert!((shifted.y - original.y + offset[1] * 2.0 / 100.0).abs() < 1e-5, "{point:?}");
			assert!((shifted.z - original.z).abs() < 1e-6, "{point:?}");
		}
	}

	#[test]
	fn project_maps_points_to_screen_edges_and_rejects_points_behind_the_eye() {
		let view = View::new_perspective(Degrees::new(90.0), 1.0, 0.1, 100.0, Point::origin(), UnitVector::z_axis());

		let [x, y] = view.project(Point::new(0.0, 0.0, 5.0)).expect("a point ahead is shown");
		assert!(x.abs() < 1e-5 && y.abs() < 1e-5);
		// With a 90 degree field of view, a point as far up or right as it is ahead sits on the screen's edge.
		let [_, top] = view.project(Point::new(0.0, 5.0, 5.0)).expect("a point ahead is shown");
		assert!((top - 1.0).abs() < 1e-4, "{top}");
		let [right, _] = view.project(Point::new(5.0, 0.0, 5.0)).expect("a point ahead is shown");
		assert!((right - 1.0).abs() < 1e-4, "{right}");

		assert_eq!(view.project(Point::new(0.0, 0.0, -5.0)), None);

		// A ray passes through the point it was projected from.
		let view = View::new_perspective(
			Degrees::new(60.0),
			1.5,
			0.1,
			100.0,
			Point::new(1.0, 2.0, -3.0),
			Vector::new(0.2, -0.3, 1.0).normalized().unwrap(),
		);
		let point = Point::new(2.0, 0.5, 6.0);

		let ray = view.ray(view.project(point).expect("the point is ahead"));

		let distance = (point - ray.origin()).length();
		assert_point_near(ray.point_at(distance), point);
	}

	/// Perspective and orthographic views return world-space frustum corners, and frustum planes keep world-space
	/// normals.
	#[test]
	fn views_return_world_space_frustum_points_and_planes() {
		let view = View::new_perspective(Degrees::new(90.0), 1.0, 0.1, 100.0, Point::origin(), UnitVector::z_axis());
		let corners = view.get_frustum_corners();
		assert_point_near(corners[0], Point::new(-100.0, -100.0, 100.0));
		assert_point_near(corners[7], Point::new(0.1, 0.1, 0.1));
		let planes = view.get_frustum_planes();
		assert!((planes[0].normal().x() - 0.707).abs() < 0.001);
		assert!((planes[0].normal().z() - 0.707).abs() < 0.001);
		assert!((planes[4].distance() - 0.1).abs() < 0.001);

		let view = View::new_orthographic(-1.0, 1.0, -1.0, 1.0, 0.1, 100.0, Point::origin(), UnitVector::z_axis());
		let corners = view.get_frustum_corners();
		assert_point_near(corners[0], Point::new(-1.0, -1.0, 100.0));
		assert_point_near(corners[7], Point::new(1.0, 1.0, 0.1));
	}

	/// Front-facing triangles keep their winding when a view turns toward either vertical axis.
	#[test]
	fn vertical_views_preserve_front_facing_triangle_winding() {
		for direction in [
			UnitVector::z_axis(),
			UnitVector::y_axis(),
			-UnitVector::y_axis(),
			Vector::new(0.05, -1.0, 0.02).normalized().unwrap(),
		] {
			let orientation = math::orientation_from_direction(direction);
			// Rotate the same front-facing triangle with the view, so changing its direction cannot change its face.
			let vertices = [(-0.5, -0.5), (0.0, 0.5), (0.5, -0.5)].map(|(x, y)| {
				let point = orientation.rotate_vector(Vector::<WorldSpace>::new(x, y, 2.0));
				Vec4f::new(point.x(), point.y(), point.z(), 1.0)
			});
			for view in [
				View::new_perspective(Degrees::new(75.0), 1.0, 0.1, 10.0, Point::origin(), direction),
				View::new_orthographic(-1.0, 1.0, -1.0, 1.0, 0.1, 10.0, Point::origin(), direction),
			] {
				let [a, b, c] = vertices.map(|point| {
					let clip = view.view_projection() * point;
					[clip.x / clip.w, clip.y / clip.w]
				});
				let signed_area = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
				assert!(
					signed_area < 0.0,
					"Front-facing triangle reversed winding for {direction:?}: {signed_area}"
				);
			}
		}
	}

	#[test]
	fn degenerate_views_do_not_panic_in_frustum_planes_corners_or_ray() {
		let views = [
			View::identity(),
			View::new_perspective_with_up(
				Degrees::new(f32::NAN),
				0.0,
				-1.0,
				-2.0,
				Point::origin(),
				UnitVector::y_axis(),
				UnitVector::y_axis(),
			),
			View::new_perspective(
				Degrees::new(180.0),
				f32::INFINITY,
				10.0,
				5.0,
				Point::origin(),
				UnitVector::z_axis(),
			),
			View::new_asymmetric(
				[0.0, 0.0, 0.0, 0.0],
				0.0,
				0.0,
				Point::origin(),
				Orientation::identity(),
			),
		];
		for view in views {
			let planes = view.get_frustum_planes();
			for plane in planes {
				assert!(plane.distance().is_finite());
			}
			let corners = view.get_frustum_corners();
			for corner in corners {
				assert!(corner.x().is_finite() && corner.y().is_finite() && corner.z().is_finite());
			}
			let ray = view.ray([f32::NAN, f32::INFINITY]);
			assert!(ray.origin().x().is_finite() && ray.origin().y().is_finite() && ray.origin().z().is_finite());
			let (num, offset) = view.depth_unprojection();
			assert!(num.is_finite() && offset.is_finite());
		}
	}
}
