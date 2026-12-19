//! The change of basis from a USD layer's axes and units to the engine's.
//!
//! OpenUSD layers are right-handed, with `upAxis` and `metersPerUnit` as layer metadata. The engine is left-handed,
//! Y-up, and in meters. One matrix `C` per layer maps a position in that layer to an engine position. A mesh's vertices
//! are multiplied by the `C` of the layer that authors them, and a placement is `C_mesh⁻¹ · W · C_stage`, which keeps
//! rotations proper because both matrices turn handedness. Matrices follow OpenUSD's row-vector convention: a point
//! transforms as `p · M`.

use openusd::{gf, vt};
use openusd_schemas::geom::UpAxis;

use crate::processing::processors::mesh::Placement;

/// The `LayerAxes` struct is the change of basis from one layer's coordinates to the engine's.
///
/// Build it from a layer's metadata with [`Self::from_metadata`], then convert the layer's vertices with
/// [`Self::point`], and transforms with the stage's [`Self::placement`].
#[derive(Clone, Copy, Debug)]
pub(super) struct LayerAxes {
	basis: gf::Mat4d,
	inverse: gf::Mat4d,
}

/// The `EnginePlacement` struct is a stage transform as the level's `transform` kind writes it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct EnginePlacement {
	pub(super) position: [f64; 3],
	/// `[x, y, z, w]`.
	pub(super) orientation: [f64; 4],
	pub(super) scale: [f64; 3],
	/// The transform had shear, which the placement leaves out.
	pub(super) sheared: bool,
}

impl EnginePlacement {
	/// Returns the placement as mesh processing reads one, or `None` when its orientation isn't a rotation.
	pub(super) fn to_placement(self) -> Option<Placement> {
		Some(Placement {
			position: self.position.map(|value| value as f32),
			orientation: math::Orientation::try_from_array(self.orientation.map(|value| value as f32)).ok()?,
			scale: self.scale.map(|value| value as f32),
		})
	}
}

impl LayerAxes {
	/// Returns the change of basis of a layer whose metadata `field` reads, with OpenUSD's fallbacks of Y up and
	/// centimeters for metadata the layer doesn't author.
	pub(super) fn from_metadata(field: impl Fn(&str) -> Option<vt::Value>) -> Self {
		let up_axis = match field("upAxis") {
			Some(vt::Value::Token(axis)) if axis.as_str() == "Z" => UpAxis::Z,
			_ => UpAxis::Y,
		};
		let meters_per_unit = match field("metersPerUnit") {
			Some(vt::Value::Double(meters)) if meters > 0.0 => meters,
			Some(vt::Value::Float(meters)) if meters > 0.0 => f64::from(meters),
			_ => 0.01,
		};
		Self::new(up_axis, meters_per_unit)
	}

	/// Returns the change of basis for a layer that authors `up_axis` and `meters_per_unit`.
	pub(super) fn new(up_axis: UpAxis, meters_per_unit: f64) -> Self {
		let m = meters_per_unit;
		// Each row is where one layer axis lands in the engine. Both mappings swap or mirror one axis, which turns
		// right-handed coordinates left-handed.
		let rows = match up_axis {
			UpAxis::Y => [[m, 0.0, 0.0], [0.0, m, 0.0], [0.0, 0.0, -m]],
			UpAxis::Z => [[m, 0.0, 0.0], [0.0, 0.0, m], [0.0, m, 0.0]],
		};
		let basis = gf::Mat4d([
			rows[0][0], rows[0][1], rows[0][2], 0.0, //
			rows[1][0], rows[1][1], rows[1][2], 0.0, //
			rows[2][0], rows[2][1], rows[2][2], 0.0, //
			0.0, 0.0, 0.0, 1.0,
		]);
		let inverse = basis.inverse().expect("the change of basis is a scaled permutation, which inverts");
		Self { basis, inverse }
	}

	/// Returns the engine position of the layer position `point`.
	pub(super) fn point(&self, point: [f64; 3]) -> [f32; 3] {
		let p = self.basis.transform_affine(gf::Vec3d {
			x: point[0],
			y: point[1],
			z: point[2],
		});
		[p.x as f32, p.y as f32, p.z as f32]
	}

	/// Returns whether the change of basis turns faces over, which it does for every right-handed layer.
	pub(super) fn mirrors(&self) -> bool {
		self.basis.determinant3() < 0.0
	}

	/// Returns the engine placement of a mesh whose vertices `mesh` converted and whose stage transform is `world`,
	/// where `self` is the root layer's change of basis: `C_mesh⁻¹ · world · C_stage` in row-vector form, split into a
	/// position, an orientation, and a scale.
	///
	/// Returns `None` for a transform that collapses an axis, which places nothing visible.
	pub(super) fn placement(&self, mesh: &LayerAxes, world: gf::Mat4d) -> Option<EnginePlacement> {
		let engine = mesh.inverse * world * self.basis;
		let factors = engine.factor(gf::Mat4d::FACTOR_EPSILON);
		if factors.singular {
			return None;
		}
		let mut rotation = factors.rotation;
		if !rotation.orthonormalize() {
			return None;
		}
		// The scale applies along rotated axes when the matrix scales unevenly after a rotation; the placement can't
		// hold that, so it keeps the scale along its own axes and reports the difference as shear.
		let quaternion = rotation.extract_rotation_quat();
		let (translation, scale) = (factors.translation, factors.scale);
		let recomposed = gf::Mat4d::from_trs(translation.to_f32(), quaternion.to_f32(), scale.to_f32());
		// Compare relative to the transform's largest entry, so large scales and far positions aren't called sheared
		// for rounding.
		let size = engine.0[..15].iter().fold(1.0f64, |size, value| size.max(value.abs()));
		let sheared = !recomposed.is_close(engine, 1e-5 * size);
		Some(EnginePlacement {
			position: [translation.x, translation.y, translation.z],
			orientation: [quaternion.x, quaternion.y, quaternion.z, quaternion.w],
			scale: [scale.x, scale.y, scale.z],
			sheared,
		})
	}
}

#[cfg(test)]
mod tests {
	use super::*;

	fn rotate(orientation: [f64; 4], v: [f64; 3]) -> [f64; 3] {
		// v' = q v q*, written out.
		let [x, y, z, w] = orientation;
		let u = [x, y, z];
		let dot = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
		let cross = |a: [f64; 3], b: [f64; 3]| [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
		let (uv, uu) = (dot(u, v), dot(u, u));
		let c = cross(u, v);
		std::array::from_fn(|i| 2.0 * uv * u[i] + (w * w - uu) * v[i] + 2.0 * w * c[i])
	}

	fn assert_close(a: [f64; 3], b: [f64; 3]) {
		assert!(a.iter().zip(b).all(|(a, b)| (a - b).abs() < 1e-5), "{a:?} != {b:?}");
	}

	#[test]
	fn z_up_inches_map_to_y_up_meters() {
		let axes = LayerAxes::new(UpAxis::Z, 0.0254);
		assert_eq!(axes.point([100.0, 200.0, 300.0]), [2.54, 7.62, 5.08]);
		assert!(axes.mirrors());
	}

	#[test]
	fn y_up_layers_mirror_z() {
		let axes = LayerAxes::new(UpAxis::Y, 1.0);
		assert_eq!(axes.point([1.0, 2.0, 3.0]), [1.0, 2.0, -3.0]);
	}

	#[test]
	fn a_stage_rotation_turns_the_same_engine_axes_as_its_converted_points() {
		let axes = LayerAxes::new(UpAxis::Z, 1.0);
		// A quarter turn about stage Z, which carries stage X to stage Y, then a move along stage Z.
		let world = gf::Mat4d::rotation_z(std::f64::consts::FRAC_PI_2) * gf::Mat4d::translation([0.0, 0.0, 5.0]);

		let placement = axes.placement(&axes, world).unwrap();

		assert_close(placement.position, [0.0, 5.0, 0.0]);
		assert_close(placement.scale, [1.0, 1.0, 1.0]);
		// Stage X is engine X and stage Y is engine Z, so engine X turns to engine Z.
		assert_close(rotate(placement.orientation, [1.0, 0.0, 0.0]), [0.0, 0.0, 1.0]);
		assert!(!placement.sheared);
	}

	#[test]
	fn a_mesh_layer_in_other_units_scales_into_the_stage() {
		let stage = LayerAxes::new(UpAxis::Z, 0.0254);
		let mesh = LayerAxes::new(UpAxis::Z, 0.01);

		let placement = stage.placement(&mesh, gf::Mat4d::IDENTITY).unwrap();

		// The mesh stored its vertices in centimeters; the stage reads the same numbers as inches.
		assert_close(placement.scale, [2.54, 2.54, 2.54]);
	}

	#[test]
	fn uneven_scale_after_a_rotation_is_reported_as_shear() {
		let axes = LayerAxes::new(UpAxis::Y, 1.0);
		let world = gf::Mat4d::rotation_z(0.7) * gf::Mat4d::scale([1.0, 3.0, 1.0]);

		assert!(axes.placement(&axes, world).unwrap().sheared);
	}
}
