//! Reverse-Z view frustum extraction and sphere intersection for CPU culling.
//!
//! The six planes match `meshlet-task.besl` (`0 <= z_clip <= w_clip`), so CPU culling agrees with the GPU task stage
//! for both perspective and orthographic views.

use ghi::pod::Mat4f;

use super::lod::WorldSphere;
use crate::rendering::View;

/// The `ViewFrustum` struct holds one view's six inward-pointing unit-normal planes in world space.
///
/// Build one per active view with [`Self::from_view`] or [`Self::from_view_projection`], then test world-space spheres
/// with [`Self::intersects_sphere`] or [`any_view_sees`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub(in super::super) struct ViewFrustum {
	/// Normalized `[nx, ny, nz, d]` plane equations where points inside the view satisfy `dot(n, p) + d >= 0`.
	planes: [[f32; 4]; 6],
}

impl ViewFrustum {
	/// Extracts the six normalized reverse-Z frustum planes from `view`.
	pub(in super::super) fn from_view(view: View) -> Self {
		Self::from_view_projection(&view.view_projection().into())
	}

	/// Extracts the six normalized reverse-Z frustum planes from a column-major `view_projection` matrix.
	pub(in super::super) fn from_view_projection(m: &Mat4f) -> Self {
		let row0 = [m.x.x, m.y.x, m.z.x, m.w.x];
		let row1 = [m.x.y, m.y.y, m.z.y, m.w.y];
		let row2 = [m.x.z, m.y.z, m.z.z, m.w.z];
		let row3 = [m.x.w, m.y.w, m.z.w, m.w.w];
		let add = |a: [f32; 4], b: [f32; 4]| [a[0] + b[0], a[1] + b[1], a[2] + b[2], a[3] + b[3]];
		let sub = |a: [f32; 4], b: [f32; 4]| [a[0] - b[0], a[1] - b[1], a[2] - b[2], a[3] - b[3]];
		Self {
			planes: [
				normalize_plane(add(row3, row0)), // Left: x + w >= 0
				normalize_plane(sub(row3, row0)), // Right: w - x >= 0
				normalize_plane(sub(row3, row1)), // Top: w - y >= 0
				normalize_plane(add(row3, row1)), // Bottom: y + w >= 0
				normalize_plane(row2),            // Far: z >= 0 (reverse-Z)
				normalize_plane(sub(row3, row2)), // Near: w - z >= 0 (reverse-Z)
			],
		}
	}

	/// Returns whether `sphere` intersects this frustum. Non-finite bounds return `true` so malformed transforms are
	/// never silently dropped.
	pub(in super::super) fn intersects_sphere(&self, sphere: WorldSphere) -> bool {
		let center = sphere.center();
		let radius = sphere.radius();
		if !(radius.is_finite() && center.iter().all(|component| component.is_finite())) {
			return true;
		}
		let neg_radius = -radius;
		self.planes
			.iter()
			.all(|&[nx, ny, nz, d]| nx * center[0] + ny * center[1] + nz * center[2] + d >= neg_radius)
	}
}

/// Returns whether `sphere` intersects at least one frustum in `views`. Returns `false` when `views` is empty.
pub(in super::super) fn any_view_sees(views: &[ViewFrustum], sphere: WorldSphere) -> bool {
	views.iter().any(|view| view.intersects_sphere(sphere))
}

/// Normalizes `plane` so its xyz normal has unit length, matching `normalize_plane` in `meshlet-task.besl`.
fn normalize_plane(plane: [f32; 4]) -> [f32; 4] {
	let length_squared = plane[0] * plane[0] + plane[1] * plane[1] + plane[2] * plane[2];
	let scale = 1.0 / length_squared.max(1e-12).sqrt();
	[plane[0] * scale, plane[1] * scale, plane[2] * scale, plane[3] * scale]
}

#[cfg(test)]
mod tests {
	use ghi::pod::Mat4x3f;
	use math::{Degrees, Point, UnitVector};

	use super::*;

	fn sphere_at(x: f32, y: f32, z: f32, radius: f32) -> WorldSphere {
		let identity: Mat4x3f = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, 0.0]].into();
		WorldSphere::new(&identity, [x, y, z, radius])
	}

	#[test]
	fn perspective_frustum_keeps_inside_and_overlapping_spheres_and_culls_outside() {
		let view = View::new_perspective(Degrees::new(90.0), 1.0, 1.0, 50.0, Point::origin(), UnitVector::z_axis());
		let frustum = ViewFrustum::from_view(view);

		assert!(frustum.intersects_sphere(sphere_at(0.0, 0.0, 10.0, 1.0)));
		// Behind the camera, past the far plane, and off to the side.
		assert!(!frustum.intersects_sphere(sphere_at(0.0, 0.0, -5.0, 1.0)));
		assert!(!frustum.intersects_sphere(sphere_at(0.0, 0.0, 55.0, 1.0)));
		assert!(!frustum.intersects_sphere(sphere_at(20.0, 0.0, 10.0, 1.0)));
		// Just outside the right plane at z = 10 (edge is x = 10), but a grown displacement bound reaches across.
		let outside_rest = sphere_at(11.5, 0.0, 10.0, 0.5);
		assert!(!frustum.intersects_sphere(outside_rest));
		assert!(frustum.intersects_sphere(outside_rest.grown(1.0)));
	}

	#[test]
	fn orthographic_frustum_matches_its_box_bounds() {
		let view = View::new_orthographic(-10.0, 10.0, -5.0, 5.0, 2.0, 20.0, Point::origin(), UnitVector::z_axis());
		let frustum = ViewFrustum::from_view(view);

		assert!(frustum.intersects_sphere(sphere_at(0.0, 0.0, 10.0, 0.5)));
		assert!(frustum.intersects_sphere(sphere_at(10.5, 0.0, 10.0, 1.0)));
		assert!(!frustum.intersects_sphere(sphere_at(12.0, 0.0, 10.0, 0.5)));
		assert!(!frustum.intersects_sphere(sphere_at(0.0, 0.0, 0.5, 0.5)));
		assert!(!frustum.intersects_sphere(sphere_at(0.0, 0.0, 22.0, 0.5)));
	}

	#[test]
	fn any_view_sees_is_false_without_views_and_true_when_any_view_intersects() {
		let front = ViewFrustum::from_view(View::new_perspective(
			Degrees::new(90.0),
			1.0,
			1.0,
			50.0,
			Point::origin(),
			UnitVector::z_axis(),
		));
		let back = ViewFrustum::from_view(View::new_perspective(
			Degrees::new(90.0),
			1.0,
			1.0,
			50.0,
			Point::origin(),
			-UnitVector::z_axis(),
		));
		let behind = sphere_at(0.0, 0.0, -10.0, 1.0);

		assert!(!any_view_sees(&[], behind));
		assert!(!any_view_sees(&[front], behind));
		assert!(any_view_sees(&[front, back], behind));
	}
}
