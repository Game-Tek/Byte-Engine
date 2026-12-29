//! The elements of a baked mesh's streams, as [the store](/docs/reference/resource-store#resource-classes) holds them.
//!
//! Mesh processing writes these and every reader of a [`Mesh`](super::mesh::Mesh) payload decodes with them: positions
//! with [`decode_position`], normals with [`decode_octahedral_normal`], meshlets with [`MeshletRecord`], and the vertices
//! meshlets name with [`IndexDistances`]. A reader that only wants a level's triangles calls [`visit_triangles`].

/// The size of one stored position, a vertex's or a level's own.
pub const POSITION_SIZE: usize = 12;
/// The size of one stored octahedral normal.
pub const OCTAHEDRAL_NORMAL_SIZE: usize = 4;
/// The size of one stored [`MeshletRecord`].
pub const MESHLET_RECORD_SIZE: usize = 16;

/// Stores `position` as the nearest whole multiples of `step`, which must be large enough for them to fit 32 bits.
pub(crate) fn encode_position(position: [f32; 3], step: f32) -> [u8; POSITION_SIZE] {
	let stored = position.map(|coordinate| ((f64::from(coordinate) / f64::from(step)).round() as i32).to_le_bytes());
	bytemuck::cast(stored)
}

/// Returns the position `stored` holds, for a mesh whose position step is `step`.
pub fn decode_position(stored: &[u8; POSITION_SIZE], step: f32) -> [f32; 3] {
	let coordinates: &[[u8; 4]; 3] = bytemuck::cast_ref(stored);
	// The step is a power of two, so the multiplication is exact and only the integer's own conversion can round.
	coordinates.map(|coordinate| i32::from_le_bytes(coordinate) as f32 * step)
}

/// Encodes a direction as two 16-bit integers: its place on an octahedron unfolded into a square. The direction needs no
/// particular length; a zero or non-finite one encodes as +Z.
///
/// Decode it with [`decode_octahedral_normal`].
pub fn encode_octahedral_normal([x, y, z]: [f32; 3]) -> [u16; 2] {
	let length = x.abs() + y.abs() + z.abs();
	if !length.is_finite() || length == 0.0 {
		return [32768, 32768];
	}
	let (x, y, z) = (x / length, y / length, z / length);
	let sign = |value: f32| if value < 0.0 { -1.0 } else { 1.0 };
	// The lower hemisphere folds into the square's outer triangles.
	let (x, y) = if z < 0.0 {
		((1.0 - y.abs()) * sign(x), (1.0 - x.abs()) * sign(y))
	} else {
		(x, y)
	};
	[x, y].map(|value| ((value * 0.5 + 0.5).clamp(0.0, 1.0) * f32::from(u16::MAX)).round() as u16)
}

/// Returns the unit vector that [`encode_octahedral_normal`] encoded.
pub fn decode_octahedral_normal(encoded: [u16; 2]) -> [f32; 3] {
	let [x, y] = encoded.map(|value| f32::from(value) / f32::from(u16::MAX) * 2.0 - 1.0);
	let z = 1.0 - x.abs() - y.abs();
	// The square's outer triangles hold the lower hemisphere, folded.
	let fold = (-z).max(0.0);
	let x = x + if x >= 0.0 { -fold } else { fold };
	let y = y + if y >= 0.0 { -fold } else { fold };
	let length = (x * x + y * y + z * z).sqrt();
	[x / length, y / length, z / length]
}

/// Returns the normal `stored` holds: an octahedral one when it's [`OCTAHEDRAL_NORMAL_SIZE`] bytes, and otherwise three
/// floats, as a mesh baked with full normals stores it.
pub fn decode_normal(stored: &[u8]) -> [f32; 3] {
	if stored.len() == OCTAHEDRAL_NORMAL_SIZE {
		decode_octahedral_normal([0, 2].map(|offset| u16::from_le_bytes([stored[offset], stored[offset + 1]])))
	} else {
		[0, 4, 8].map(|offset| f32::from_le_bytes([0, 1, 2, 3].map(|byte| stored[offset + byte])))
	}
}

/// The `IndexDistances` struct turns the vertices one detail level's meshlets name into the small numbers the store
/// holds, and back.
///
/// Vertices are ordered by where meshlets first name them, so most names are the next new vertex or one shortly before
/// it. Walk a level's whole `VertexIndices` range of one primitive with one value, from its first entry to its last.
pub struct IndexDistances {
	/// The vertex the next first mention names. It wraps at 16 bits, as the stored distances do.
	next: u16,
}

impl IndexDistances {
	/// Starts at a level's first entry, where `coarser_vertices` is the vertex count of the next coarser level, or zero
	/// for the coarsest one.
	pub fn new(coarser_vertices: u32) -> Self {
		Self {
			next: coarser_vertices as u16,
		}
	}

	/// Returns what the store holds for a meshlet entry that names `vertex`.
	pub(crate) fn encode(&mut self, vertex: u16) -> u16 {
		let distance = self.next.wrapping_sub(vertex);
		self.next = self.next.wrapping_add(u16::from(distance == 0));
		distance
	}

	/// Returns the vertex that the stored `distance` names.
	pub fn decode(&mut self, distance: u16) -> u16 {
		let vertex = self.next.wrapping_sub(distance);
		self.next = self.next.wrapping_add(u16::from(distance == 0));
		vertex
	}
}

/// The `MeshletRecord` struct describes one meshlet of a baked mesh: how much of its level's index streams it takes, and
/// the bounds a renderer culls it with.
///
/// Read each 16 bytes of a `Meshlets` stream with [`Self::from_bytes`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MeshletRecord {
	/// How many entries of the level's `VertexIndices` the meshlet takes.
	pub vertex_count: u8,
	/// How many triangles of the level's `MeshletTriangles` the meshlet takes.
	pub triangle_count: u8,
	cone_axis: [i8; 3],
	cone_cutoff: i8,
	center: [u16; 3],
	radius: u16,
}

impl MeshletRecord {
	/// Describes a meshlet by its counts alone, until the positions it draws are known.
	pub(crate) fn unbounded(vertex_count: u8, triangle_count: u8) -> Self {
		Self {
			vertex_count,
			triangle_count,
			..Self::default()
		}
	}

	/// Describes a meshlet that draws `vertices`, with a normal cone already rounded outward.
	///
	/// `center` is where its sphere should be, and `low` and `high` are the corners of the level's box, which holds every
	/// position the level draws. The stored sphere contains every one of `vertices`.
	pub(crate) fn new(
		[vertex_count, triangle_count]: [u8; 2],
		vertices: impl Iterator<Item = [f32; 3]>,
		center: [f32; 3],
		(cone_axis, cone_cutoff): ([i8; 3], i8),
		(low, high): ([f32; 3], [f32; 3]),
	) -> Self {
		let mut record = Self {
			cone_axis,
			cone_cutoff,
			center: std::array::from_fn(|axis| {
				let extent = high[axis] - low[axis];
				let share = if extent > 0.0 {
					(center[axis] - low[axis]) / extent
				} else {
					0.0
				};
				(share.clamp(0.0, 1.0) * f32::from(u16::MAX)).round() as u16
			}),
			..Self::unbounded(vertex_count, triangle_count)
		};
		// The radius is measured from the center as readers decode it, so rounding the center loses no vertex.
		let [x, y, z, _] = record.sphere(low, high);
		let (cx, cy, cz) = (f64::from(x), f64::from(y), f64::from(z));
		let mut radius_sq = 0.0_f64;
		for vertex in vertices {
			let dx = f64::from(vertex[0]) - cx;
			let dy = f64::from(vertex[1]) - cy;
			let dz = f64::from(vertex[2]) - cz;
			let d2 = dx * dx + dy * dy + dz * dz;
			if d2 > radius_sq {
				radius_sq = d2;
			}
		}
		let radius = radius_sq.sqrt();
		let diagonal = f64::from(diagonal(low, high));
		if diagonal > 0.0 {
			record.radius = (radius / diagonal * f64::from(u16::MAX)).ceil() as u16;
			// The decoded radius is a product of floats, which can land just below the exact one.
			while f64::from(record.sphere(low, high)[3]) < radius && record.radius < u16::MAX {
				record.radius += 1;
			}
		}
		record
	}

	/// Reads a record from the 16 bytes the store holds.
	pub fn from_bytes(bytes: &[u8; MESHLET_RECORD_SIZE]) -> Self {
		let short = |offset: usize| u16::from_le_bytes([bytes[offset], bytes[offset + 1]]);
		Self {
			vertex_count: bytes[0],
			triangle_count: bytes[1],
			cone_axis: [bytes[2], bytes[3], bytes[4]].map(|byte| byte as i8),
			cone_cutoff: bytes[5] as i8,
			center: [short(6), short(8), short(10)],
			radius: short(12),
		}
	}

	/// Returns the 16 bytes the store holds.
	pub(crate) fn to_bytes(self) -> [u8; MESHLET_RECORD_SIZE] {
		let [cone_x, cone_y, cone_z] = self.cone_axis.map(|component| component as u8);
		let [x, y, z, radius] = [self.center[0], self.center[1], self.center[2], self.radius].map(u16::to_le_bytes);
		bytemuck::cast([
			[self.vertex_count, self.triangle_count],
			[cone_x, cone_y],
			[cone_z, self.cone_cutoff as u8],
			x,
			y,
			z,
			radius,
			[0, 0],
		])
	}

	/// Returns the meshlet's bounding sphere in model space, as xyz center and w radius.
	///
	/// `low` and `high` are the corners of the smallest box around the positions the level draws its first vertices at, as
	/// many as [`PrimitiveLod::vertex_count`](super::mesh::PrimitiveLod::vertex_count) says.
	pub fn sphere(&self, low: [f32; 3], high: [f32; 3]) -> [f32; 4] {
		let share = |value: u16| f32::from(value) / f32::from(u16::MAX);
		let [x, y, z] = std::array::from_fn(|axis| low[axis] + share(self.center[axis]) * (high[axis] - low[axis]));
		[x, y, z, share(self.radius) * diagonal(low, high)]
	}

	/// Returns the axis and the cutoff of the cone that holds the meshlet's normals. A cutoff of one means the meshlet has
	/// no such cone and is never turned away as a whole.
	pub fn cone(&self) -> ([f32; 3], f32) {
		let share = |value: i8| f32::from(value) / 127.0;
		(self.cone_axis.map(share), share(self.cone_cutoff))
	}
}

/// Returns the length of the diagonal of the box from `low` to `high`.
fn diagonal(low: [f32; 3], high: [f32; 3]) -> f32 {
	distance(low, high) as f32
}

fn distance(a: [f32; 3], b: [f32; 3]) -> f64 {
	let dx = f64::from(a[0]) - f64::from(b[0]);
	let dy = f64::from(a[1]) - f64::from(b[1]);
	let dz = f64::from(a[2]) - f64::from(b[2]);
	(dx * dx + dy * dy + dz * dz).sqrt()
}

/// Calls `visit` with every triangle of one detail level of one primitive, as three of the primitive's vertices, in the
/// order the level stores them.
///
/// `records`, `vertex_indices`, and `corners` are the primitive's ranges of the level's `Meshlets`, `VertexIndices`, and
/// `MeshletTriangles` streams, and `coarser_vertices` is the vertex count of the next coarser level, or zero for the
/// coarsest one. Returns `None`, part way, when the streams don't agree with each other, as those of a corrupt mesh.
pub fn visit_triangles(
	records: &[u8],
	vertex_indices: &[u8],
	corners: &[u8],
	coarser_vertices: u32,
	mut visit: impl FnMut([u16; 3]),
) -> Option<()> {
	let mut entries = vertex_indices.as_chunks::<2>().0;
	let mut corners = corners.as_chunks::<3>().0;
	let mut distances = IndexDistances::new(coarser_vertices);
	// A record counts its vertices in one byte, so no meshlet has more.
	let mut vertices = [0; u8::MAX as usize];
	for record in records.as_chunks().0 {
		let record = MeshletRecord::from_bytes(record);
		let (meshlet, rest) = entries.split_at_checked(record.vertex_count as usize)?;
		entries = rest;
		for (vertex, distance) in vertices.iter_mut().zip(meshlet) {
			*vertex = distances.decode(u16::from_le_bytes(*distance));
		}
		let vertices = &vertices[..meshlet.len()];
		let (triangles, rest) = corners.split_at_checked(record.triangle_count as usize)?;
		corners = rest;
		for &[a, b, c] in triangles {
			visit([
				*vertices.get(a as usize)?,
				*vertices.get(b as usize)?,
				*vertices.get(c as usize)?,
			]);
		}
	}
	Some(())
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn octahedral_encoding_preserves_axes_and_folds_the_lower_hemisphere() {
		assert_eq!(encode_octahedral_normal([0.0, 0.0, 1.0]), [32768, 32768]);
		assert_eq!(encode_octahedral_normal([1.0, 0.0, 0.0]), [65535, 32768]);
		assert_eq!(encode_octahedral_normal([0.0, -1.0, 0.0]), [32768, 0]);
		assert_eq!(encode_octahedral_normal([0.0, 0.0, -1.0]), [65535, 65535]);
		assert_eq!(encode_octahedral_normal([0.0, 0.0, 0.0]), [32768, 32768]);
	}

	#[test]
	fn octahedral_normals_turn_by_less_than_a_hundredth_of_a_degree() {
		for step in 0..10_000 {
			// Directions spread over the whole sphere along a spiral.
			let z = step as f32 / 5_000.0 - 1.0;
			let (sin, cos) = (step as f32 * 2.4).sin_cos();
			let around = (1.0 - z * z).sqrt();
			let normal = [cos * around, sin * around, z];
			let decoded = decode_octahedral_normal(encode_octahedral_normal(normal));
			assert!(
				distance(normal, decoded) < 0.01_f64.to_radians(),
				"{normal:?} decoded as {decoded:?}"
			);
		}
	}

	#[test]
	fn index_distances_name_the_same_vertices_past_sixteen_bits() {
		// New vertices in order, with mentions of earlier ones between them, up to the last vertex a primitive holds.
		let vertices = (0..=u16::MAX).flat_map(|vertex| [vertex, vertex / 2, vertex.saturating_sub(3)]);
		let mut encoder = IndexDistances::new(0);
		let mut decoder = IndexDistances::new(0);
		for vertex in vertices {
			assert_eq!(decoder.decode(encoder.encode(vertex)), vertex);
		}
	}

	#[test]
	fn a_meshlets_stored_sphere_contains_its_vertices() {
		let (low, high) = ([-900.0, 3.0, 0.1], [1_300.0, 3.0, 0.2]);
		let vertices = [[-900.0, 3.0, 0.1], [-899.3, 3.0, 0.17], [-898.11, 3.0, 0.2]];
		let record = MeshletRecord::new(
			[3, 1],
			vertices.into_iter(),
			[-899.2, 3.0, 0.15],
			([0, 127, 0], 5),
			(low, high),
		);
		let record = MeshletRecord::from_bytes(&record.to_bytes());

		let [x, y, z, radius] = record.sphere(low, high);
		for vertex in vertices {
			assert!(distance(vertex, [x, y, z]) <= f64::from(radius), "{vertex:?} lies outside");
		}
		assert!(
			radius < 1.2,
			"a sphere of radius {radius} is far larger than its vertices need"
		);
		assert_eq!((record.vertex_count, record.triangle_count), (3, 1));
		assert_eq!(record.cone(), ([0.0, 1.0, 0.0], 5.0 / 127.0));
	}

	#[test]
	fn triangles_name_primitive_vertices_through_each_meshlet() {
		// Two meshlets over eight vertices, of which a coarser level introduced the first five: three vertices and one
		// triangle, then three vertices and two triangles.
		let record = |vertex_count, triangle_count| MeshletRecord::unbounded(vertex_count, triangle_count).to_bytes();
		let records = [record(3, 1), record(3, 2)];
		let mut distances = IndexDistances::new(5);
		let vertex_indices = [5u16, 6, 7, 1, 2, 3].map(|vertex| distances.encode(vertex).to_le_bytes());
		let corners = [[2, 0, 1], [0, 2, 1], [1, 1, 0]];
		let mut triangles = Vec::new();

		let whole = visit_triangles(
			records.as_flattened(),
			vertex_indices.as_flattened(),
			corners.as_flattened(),
			5,
			|triangle| triangles.push(triangle),
		);

		assert_eq!(whole, Some(()));
		assert_eq!(triangles, [[7, 5, 6], [1, 3, 2], [2, 2, 1]]);
		// A truncated stream, and a corner past its meshlet's vertices.
		let truncated = visit_triangles(records.as_flattened(), &[0; 4], corners.as_flattened(), 5, |_| ());
		assert_eq!(truncated, None);
		let stray = visit_triangles(&record(3, 1), &[0; 6], &[0, 1, 3], 0, |_| ());
		assert_eq!(stray, None);
	}
}
