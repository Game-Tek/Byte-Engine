//! How finely a baked mesh stores its positions and normals, as [precision](/docs/reference/assets#precision) specifies.

/// The `MeshPrecision` struct lets an asset trade the size of its stored meshes for the detail of their positions and
/// normals.
///
/// Set it in [`MeshSettings`](super::MeshSettings). The default is finer than renderers draw; an asset whose mesh an
/// application measures or deforms overrides it through the `precision` key of its BEAD file.
#[derive(Clone, Copy, Debug, PartialEq, serde::Deserialize, serde::Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct MeshPrecision {
	/// The largest distance between neighboring positions a coordinate can take, in meters. Above zero.
	pub position_step: f32,
	pub normals: NormalPrecision,
}

impl Default for MeshPrecision {
	fn default() -> Self {
		Self {
			position_step: 0.0005,
			normals: NormalPrecision::Octahedral,
		}
	}
}

impl MeshPrecision {
	/// Returns the position step of a mesh whose largest extent is `extent` and whose largest coordinate is `largest`.
	///
	/// It is a power of two, so two meshes with the same step round a position they share to the same place, and a float
	/// holds every multiple exactly. A small mesh takes a smaller step than asked, to keep its shape.
	pub(crate) fn step(&self, extent: f32, largest: f32) -> f32 {
		debug_assert!(self.position_step > 0.0, "a position step should be above zero");
		let limit = if extent > 0.0 {
			self.position_step.min(extent / 65_536.0)
		} else {
			self.position_step
		};
		// Clearing the fraction of a float leaves the power of two below it.
		let mut step = f32::from_bits(limit.clamp(f32::MIN_POSITIVE, f32::MAX).to_bits() & 0x7F80_0000);
		// A small mesh far from its origin has coordinates with more steps than 32 bits count.
		while (f64::from(largest) / f64::from(step)).round() > f64::from(i32::MAX) {
			step *= 2.0;
		}
		step
	}
}

/// The `NormalPrecision` enum chooses how a baked mesh stores its normals.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Deserialize, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum NormalPrecision {
	/// Two 16-bit integers, which turn a normal by less than 0.01°. Decode them with
	/// [`decode_octahedral_normal`](crate::resources::geometry::streams::decode_octahedral_normal).
	Octahedral,
	/// Three floats, as authored.
	Full,
}

impl NormalPrecision {
	/// Returns the format of the mesh's normal stream.
	pub(super) const fn format(self) -> &'static str {
		match self {
			Self::Octahedral => "vec2u16",
			Self::Full => "vec3f",
		}
	}
}

#[cfg(test)]
mod tests {
	use super::MeshPrecision;

	#[test]
	fn the_step_is_the_largest_power_of_two_the_mesh_allows() {
		let precision = MeshPrecision::default();
		// Large meshes share the default's step, whatever their size, and a point sets no limit.
		for extent in [0.0, 32.0, 100.0, 40_000.0] {
			assert_eq!(precision.step(extent, extent), 2.0_f32.powi(-11));
		}
		// A meter over 65,536, and a smaller step asked for.
		assert_eq!(precision.step(1.0, 1.0), 2.0_f32.powi(-16));
		let finer = MeshPrecision {
			position_step: 0.0001,
			..precision
		};
		assert_eq!(finer.step(100.0, 100.0), 2.0_f32.powi(-14));
		// A centimeter ten kilometers from its origin: the smallest step at which its coordinates fit 32 bits.
		assert_eq!(precision.step(0.01, 10_000.0), 2.0_f32.powi(-17));
	}
}
