/// The `MeshLodSettings` struct lets an asset choose how many coarser detail levels its meshes get when they are baked.
///
/// Pass it to [`MeshProcessorSession::new`](super::MeshProcessorSession::new). The default suits most meshes; an asset
/// overrides it through the `lods` key of its BEAD file.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MeshLodSettings {
	/// Levels a primitive may hold, counting full detail. One turns generation off. Values above
	/// [`MAX_PRIMITIVE_LODS`] are treated as that limit.
	pub max_levels: u8,
	/// Largest error a level may carry, as a fraction of the primitive's largest extent.
	pub max_error: f32,
	/// Whether vertices on an open border stay in place. Set it for meshes whose primitives meet along a border, so
	/// that neighbors at different levels leave no gap.
	pub lock_borders: bool,
	/// Whether coarser levels scale each of their pieces back to the area it has in the finest level, so foliage keeps its coverage
	/// with distance. `None` lets each primitive's material decide: alpha-masked materials preserve area.
	pub preserve_area: Option<bool>,
}

impl Default for MeshLodSettings {
	fn default() -> Self {
		Self {
			max_levels: MAX_PRIMITIVE_LODS as u8,
			max_error: 0.25,
			lock_borders: false,
			preserve_area: None,
		}
	}
}

/// The `SimplifiedLod` struct carries one simplified triangle list from simplification to meshlet building.
pub(super) struct SimplifiedLod {
	/// Triangle list that indexes the primitive's own vertices, ordered for the vertex cache like full detail.
	pub(super) indices: Vec<u32>,
	/// Estimated largest distance, in model-space units, between this level's surface and full detail.
	pub(super) error: f32,
	/// Whether the bake simplified the level, rather than an artist modeling it. Only these levels preserve area.
	pub(super) generated: bool,
}

/// Returns the levels coarser than `indices`, finest first. Returns none when the triangle list is too small to be
/// worth simplifying.
///
/// Each level is simplified from `indices` itself instead of from the level before it, so its error measures the
/// distance to `indices` directly. `base_error` is how far `indices` already lies from full detail, zero when it is
/// full detail; each level's error adds it, which bounds the level's distance to full detail. `normals` holds three
/// components per vertex, or nothing; with them, shading changes no more than the surface does. `cross_seams` lets edges
/// collapse where vertices at one position differ in an attribute, which the caller allows only when the difference is
/// in shading. `vertex_locks` is scratch storage.
pub(super) fn simplify_levels(
	indices: &[u32],
	base_error: f32,
	positions: &meshopt::VertexDataAdapter<'_>,
	normals: &[f32],
	cross_seams: bool,
	vertex_locks: &mut Vec<bool>,
	settings: MeshLodSettings,
) -> Vec<SimplifiedLod> {
	let max_levels = (settings.max_levels as usize).clamp(1, MAX_PRIMITIVE_LODS);
	let mut options = meshopt::SimplifyOptions::Prune;
	if settings.lock_borders {
		options |= meshopt::SimplifyOptions::LockBorder;
	}
	if cross_seams {
		options |= meshopt::SimplifyOptions::Permissive;
	}
	// The simplifier reports error relative to the mesh extent; this converts it to model-space units.
	let scale = meshopt::simplify_scale(positions);
	// The simplifier takes attributes only together with locks, and reads one lock per vertex. None is set.
	vertex_locks.clear();
	vertex_locks.resize(positions.vertex_count, false);
	let normal_weights: &[f32] = if normals.is_empty() { &[] } else { &[LOD_NORMAL_WEIGHT; 3] };

	let mut levels: Vec<SimplifiedLod> = Vec::new();
	while levels.len() + 1 < max_levels {
		let (triangles, error) = levels.last().map_or((indices.len() / 3, base_error), |level| {
			(level.indices.len() / 3, level.error)
		});
		if triangles <= LOD_MIN_TRIANGLES {
			break;
		}
		let mut relative_error = 0.0f32;
		let mut simplified = meshopt::simplify_with_attributes_and_locks(
			indices,
			positions,
			normals,
			normal_weights,
			size_of::<[f32; 3]>(),
			vertex_locks,
			(triangles as f32 * LOD_TRIANGLE_RATIO) as usize * 3,
			settings.max_error,
			options,
			Some(&mut relative_error),
		);
		// A level that removes little costs storage and a visible switch for almost no saved work. The simplifier
		// stalls like this at the error limit, on locked borders, and on meshes whose vertices are not welded.
		if simplified.is_empty() || (simplified.len() / 3) as f32 > triangles as f32 * (1.0 - LOD_MIN_REDUCTION) {
			break;
		}
		// The simplifier returns storage as large as its input.
		simplified.shrink_to_fit();
		meshopt::optimize_vertex_cache_in_place(&mut simplified, positions.vertex_count);
		// Selection assumes error never falls as levels get coarser.
		let level = SimplifiedLod {
			indices: simplified,
			error: (relative_error * scale + base_error).max(error),
			generated: true,
		};
		match levels.last_mut() {
			// A level that costs no more error than the one before it makes that one useless: selection would
			// always skip it for this one. This happens when both reach the error limit.
			Some(last) if level.error <= last.error => *last = level,
			_ => levels.push(level),
		}
	}
	levels
}

/// Returns an estimate of the largest distance between the surfaces of two triangle lists over the same vertices: the
/// farthest any vertex of either list lies from the other list's triangles.
///
/// Measures an authored detail level against full detail, since such a level is modeled separately and carries no
/// error of its own. Vertices stand in for their surfaces, so a deviation in the middle of a large triangle can go
/// unseen. Returns infinity when exactly one list has no triangles.
pub(super) fn level_distance(positions: &[[f32; 3]], full: &[u32], level: &[u32]) -> f32 {
	if full.is_empty() || level.is_empty() {
		return if full.is_empty() && level.is_empty() {
			0.0
		} else {
			f32::INFINITY
		};
	}
	let one_way = |from: &[u32], to: &[u32]| {
		let mut visited = vec![false; positions.len()];
		// Any vertex referenced by a triangle in `to` lies at distance 0 from `to` and cannot increase `farthest_sq`.
		for &vertex in &to[..to.len() - to.len() % 3] {
			visited[vertex as usize] = true;
		}
		if from.iter().all(|&vertex| visited[vertex as usize]) {
			return 0.0;
		}
		let grid = TriangleGrid::new(positions, to);
		let mut farthest_sq = 0.0f32;
		for &vertex in from {
			if !std::mem::replace(&mut visited[vertex as usize], true) {
				farthest_sq = farthest_sq.max(grid.distance_sq_above(positions[vertex as usize], farthest_sq));
			}
		}
		farthest_sq.sqrt()
	};
	one_way(level, full).max(one_way(full, level))
}

/// Maximum total grid cells allocated by [`TriangleGrid`] so degenerate bounds cannot exhaust memory.
const MAX_GRID_CELLS: usize = 65_536;
/// Maximum total cell-triangle entries allocated by [`TriangleGrid`] (~36 MiB) before coarsening the grid.
const MAX_GRID_ENTRIES: usize = 1_000_000;

/// The `TriangleGrid` struct buckets a triangle list into a uniform grid so [`level_distance`] can find the triangles
/// near a point without testing them all.
struct TriangleGrid {
	origin: [f32; 3],
	cell: f32,
	inv_cell: f32,
	dimensions: [usize; 3],
	/// Where each cell's triangles start in `triangles`, with one extra entry at the end.
	starts: Vec<usize>,
	/// Pre-fetched triangle corner positions per cell for sequential cache-friendly distance tests.
	triangles: Vec<[[f32; 3]; 3]>,
}

impl TriangleGrid {
	/// Buckets every triangle of `indices` into each cell its bounding box overlaps.
	fn new(positions: &[[f32; 3]], indices: &[u32]) -> Self {
		let triangle_count = indices.len() / 3;
		let (mut min, mut max) = ([f32::INFINITY; 3], [f32::NEG_INFINITY; 3]);
		for &vertex in indices {
			for axis in 0..3 {
				min[axis] = min[axis].min(positions[vertex as usize][axis]);
				max[axis] = max[axis].max(positions[vertex as usize][axis]);
			}
		}
		let extent = (0..3).map(|axis| max[axis] - min[axis]).fold(0.0f32, f32::max);
		let corners_of = |triangle: usize| -> [[f32; 3]; 3] {
			std::array::from_fn(|corner| positions[indices[triangle * 3 + corner] as usize])
		};
		// About one cell per triangle along the cube root of the count, coarsened whenever spanning triangles would
		// create too many cell references.
		let mut cell = if extent.is_finite() && extent > 0.0 {
			(extent / (triangle_count as f32).cbrt().max(1.0)).max(f32::MIN_POSITIVE)
		} else {
			1.0
		};
		let mut force_single_cell = !extent.is_finite() || extent <= 0.0;

		loop {
			let (inv_cell, dimensions) = if force_single_cell {
				(1.0, [1, 1, 1])
			} else {
				let inv_cell = 1.0 / cell;
				let dimensions = std::array::from_fn(|axis| {
					let span = ((max[axis] - min[axis]) * inv_cell).max(0.0);
					if span.is_finite() && span < 256.0 {
						(span as usize + 1).min(256)
					} else {
						256
					}
				});
				(inv_cell, dimensions)
			};

			let total_cells = dimensions
				.iter()
				.try_fold(1usize, |product, &axis| product.checked_mul(axis));
			if !force_single_cell && total_cells.is_none_or(|cells| cells > MAX_GRID_CELLS) {
				cell *= 2.0;
				if !cell.is_finite() {
					force_single_cell = true;
				}
				continue;
			}
			let total_cells = total_cells.unwrap_or(1);

			let mut grid = Self {
				origin: min,
				cell,
				inv_cell,
				dimensions,
				starts: Vec::new(),
				triangles: Vec::new(),
			};

			// Counts each cell's triangles with checked arithmetic, coarsening if spanning triangles exceed the cap.
			let mut starts = vec![0usize; total_cells + 1];
			let mut total_entries = 0usize;
			let mut exceeded = false;
			for triangle in 0..triangle_count {
				let corners = corners_of(triangle);
				grid.for_each_cell_of(corners, |cell_index| {
					if !exceeded {
						starts[cell_index + 1] += 1;
						match total_entries.checked_add(1) {
							Some(next) if next <= MAX_GRID_ENTRIES || dimensions == [1, 1, 1] => total_entries = next,
							_ => exceeded = true,
						}
					}
				});
				if exceeded {
					break;
				}
			}
			if exceeded && dimensions != [1, 1, 1] {
				cell *= 2.0;
				if !cell.is_finite() {
					force_single_cell = true;
				}
				continue;
			}

			for cell_index in 1..starts.len() {
				starts[cell_index] = starts[cell_index]
					.checked_add(starts[cell_index - 1])
					.expect("Triangle grid entry offsets should not overflow usize");
			}
			let mut triangles = Vec::new();
			if triangles.try_reserve_exact(total_entries).is_err() {
				if dimensions != [1, 1, 1] {
					force_single_cell = true;
					continue;
				}
				// Even the single-cell fallback could not allocate; return an empty grid rather than aborting.
				return grid;
			}
			triangles.resize(total_entries, [[0.0f32; 3]; 3]);
			let mut cursor = starts.clone();
			for triangle in 0..triangle_count {
				let corners = corners_of(triangle);
				grid.for_each_cell_of(corners, |cell_index| {
					triangles[cursor[cell_index]] = corners;
					cursor[cell_index] += 1;
				});
			}
			grid.starts = starts;
			grid.triangles = triangles;
			return grid;
		}
	}

	fn cell_of(&self, point: [f32; 3]) -> [usize; 3] {
		std::array::from_fn(|axis| {
			(((point[axis] - self.origin[axis]) * self.inv_cell).max(0.0) as usize).min(self.dimensions[axis] - 1)
		})
	}

	fn cell_index(&self, [x, y, z]: [usize; 3]) -> usize {
		(z * self.dimensions[1] + y) * self.dimensions[0] + x
	}

	/// Calls `visit` with every cell the triangle's bounding box overlaps.
	fn for_each_cell_of(&self, corners: [[f32; 3]; 3], mut visit: impl FnMut(usize)) {
		let bound = |pick: fn(f32, f32) -> f32, start: f32| {
			std::array::from_fn(|axis| corners.iter().map(|corner| corner[axis]).fold(start, pick))
		};
		let (low, high) = (
			self.cell_of(bound(f32::min, f32::INFINITY)),
			self.cell_of(bound(f32::max, f32::NEG_INFINITY)),
		);
		for z in low[2]..=high[2] {
			for y in low[1]..=high[1] {
				for x in low[0]..=high[0] {
					visit(self.cell_index([x, y, z]));
				}
			}
		}
	}

	/// Returns the squared distance from `point` to the nearest triangle, or a value `<= cutoff_sq` as soon as a
	/// triangle within `cutoff_sq` is found, searching shells of cells outward from the point's cell.
	fn distance_sq_above(&self, point: [f32; 3], cutoff_sq: f32) -> f32 {
		let center = self.cell_of(point);
		let max_radius = self.dimensions.iter().copied().max().unwrap_or(1);
		let mut nearest_sq = f32::INFINITY;
		if self.visit_cell(center, point, cutoff_sq, &mut nearest_sq) {
			return nearest_sq;
		}
		for radius in 1..=max_radius {
			// Every cell of this shell lies at least `radius - 1` cells from the point.
			let shell_bound = (radius - 1) as f32 * self.cell;
			if nearest_sq <= shell_bound * shell_bound {
				break;
			}
			let low: [usize; 3] = std::array::from_fn(|axis| center[axis].saturating_sub(radius));
			let high: [usize; 3] = std::array::from_fn(|axis| (center[axis] + radius).min(self.dimensions[axis] - 1));
			if self.visit_shell(low, high, point, cutoff_sq, &mut nearest_sq) {
				return nearest_sq;
			}
		}
		nearest_sq
	}

	/// Visits the cells on the surface of the box `low..=high`, skipping its interior and avoiding duplicate face
	/// visits when a clamped dimension collapses `low[axis] == high[axis]`. Returns `true` if `nearest_sq <= cutoff_sq`.
	fn visit_shell(
		&self,
		low: [usize; 3],
		high: [usize; 3],
		point: [f32; 3],
		cutoff_sq: f32,
		nearest_sq: &mut f32,
	) -> bool {
		let (x0, x1) = (low[0], high[0]);
		let (y0, y1) = (low[1], high[1]);
		let (z0, z1) = (low[2], high[2]);
		// The z faces (one pass when z0 == z1).
		for z in z0..=z1 {
			if z != z0 && z != z1 {
				continue;
			}
			for y in y0..=y1 {
				for x in x0..=x1 {
					if self.visit_cell([x, y, z], point, cutoff_sq, nearest_sq) {
						return true;
					}
				}
			}
		}
		// The y faces, between the z faces.
		for z in (z0 + 1)..z1 {
			for y in y0..=y1 {
				if y != y0 && y != y1 {
					continue;
				}
				for x in x0..=x1 {
					if self.visit_cell([x, y, z], point, cutoff_sq, nearest_sq) {
						return true;
					}
				}
			}
		}
		// The x faces, between the z and y faces.
		for z in (z0 + 1)..z1 {
			for y in (y0 + 1)..y1 {
				for x in x0..=x1 {
					if x != x0 && x != x1 {
						continue;
					}
					if self.visit_cell([x, y, z], point, cutoff_sq, nearest_sq) {
						return true;
					}
				}
			}
		}
		false
	}

	/// Returns the squared minimum distance from `point` to the axis-aligned box of `cell`.
	#[inline(always)]
	fn cell_distance_sq(&self, cell: [usize; 3], point: [f32; 3]) -> f32 {
		let mut dist_sq = 0.0f32;
		for axis in 0..3 {
			let lo = self.origin[axis] + cell[axis] as f32 * self.cell;
			let hi = lo + self.cell;
			let d = if point[axis] < lo {
				lo - point[axis]
			} else if point[axis] > hi {
				point[axis] - hi
			} else {
				0.0
			};
			dist_sq += d * d;
		}
		dist_sq
	}

	/// Lowers `nearest_sq` to the closest triangle in `cell`. Returns `true` if `nearest_sq <= cutoff_sq`.
	fn visit_cell(&self, cell: [usize; 3], point: [f32; 3], cutoff_sq: f32, nearest_sq: &mut f32) -> bool {
		if self.starts.is_empty() {
			return false;
		}
		let index = self.cell_index(cell);
		let range = self.starts[index]..self.starts[index + 1];
		if range.is_empty() || self.cell_distance_sq(cell, point) >= *nearest_sq {
			return false;
		}
		for &corners in &self.triangles[range] {
			*nearest_sq = (*nearest_sq).min(point_triangle_distance_sq(point, corners));
			if *nearest_sq <= cutoff_sq {
				return true;
			}
		}
		false
	}
}

/// Returns the squared distance from `point` to the closest point of triangle `[a, b, c]`.
fn point_triangle_distance_sq(point: [f32; 3], [a, b, c]: [[f32; 3]; 3]) -> f32 {
	let sub = |u: [f32; 3], v: [f32; 3]| [u[0] - v[0], u[1] - v[1], u[2] - v[2]];
	let dot = |u: [f32; 3], v: [f32; 3]| u[0] * v[0] + u[1] * v[1] + u[2] * v[2];
	let along = |origin: [f32; 3], direction: [f32; 3], t: f32| {
		[
			origin[0] + direction[0] * t,
			origin[1] + direction[1] * t,
			origin[2] + direction[2] * t,
		]
	};
	// Closest point by Voronoi region, after Ericson's Real-Time Collision Detection, section 5.1.5.
	let (ab, ac, ap) = (sub(b, a), sub(c, a), sub(point, a));
	let (d1, d2) = (dot(ab, ap), dot(ac, ap));
	let closest = if d1 <= 0.0 && d2 <= 0.0 {
		a
	} else {
		let bp = sub(point, b);
		let (d3, d4) = (dot(ab, bp), dot(ac, bp));
		let cp = sub(point, c);
		let (d5, d6) = (dot(ab, cp), dot(ac, cp));
		let (vc, vb, va) = (d1 * d4 - d3 * d2, d5 * d2 - d1 * d6, d3 * d6 - d5 * d4);
		if d3 >= 0.0 && d4 <= d3 {
			b
		} else if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
			along(a, ab, d1 / (d1 - d3))
		} else if d6 >= 0.0 && d5 <= d6 {
			c
		} else if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
			along(a, ac, d2 / (d2 - d6))
		} else if va <= 0.0 && d4 - d3 >= 0.0 && d5 - d6 >= 0.0 {
			along(b, sub(c, b), (d4 - d3) / ((d4 - d3) + (d5 - d6)))
		} else {
			let sum = va + vb + vc;
			// A triangle without area has no interior; its corner is as good as any point of it.
			if sum == 0.0 {
				a
			} else {
				let on_ab = along(a, ab, vb / sum);
				along(on_ab, ac, vc / sum)
			}
		}
	};
	let offset = sub(point, closest);
	dot(offset, offset)
}

/// Share of the previous level's triangles that each level aims to keep.
const LOD_TRIANGLE_RATIO: f32 = 0.5;
/// Smallest share of the previous level's triangles a level must remove to be kept.
pub(super) const LOD_MIN_REDUCTION: f32 = 0.25;
/// Triangle count at or below which a level gets no coarser one (~half a meshlet, so distant foliage simplifies to 1 meshlet).
const LOD_MIN_TRIANGLES: usize = MESHLET_MAX_TRIANGLES / 2;
/// Weight of each normal component against position error, which is measured relative to the mesh extent.
const LOD_NORMAL_WEIGHT: f32 = 0.5;

use super::MESHLET_MAX_TRIANGLES;
use crate::resources::geometry::mesh::MAX_PRIMITIVE_LODS;

#[cfg(test)]
mod tests {
	use super::*;

	/// The grid search must measure the same distance as testing every triangle.
	#[test]
	fn level_distance_matches_brute_force() {
		const SIDE: usize = 12;
		let mut positions = Vec::new();
		for z in 0..SIDE {
			for x in 0..SIDE {
				positions.push([x as f32 * 0.7, ((x * 7 + z * 3) % 5) as f32 * 0.3, z as f32 * 0.9]);
			}
		}
		let mut full = Vec::new();
		for z in 0..SIDE - 1 {
			for x in 0..SIDE - 1 {
				let a = (z * SIDE + x) as u32;
				let b = a + 1;
				let c = a + SIDE as u32;
				let d = c + 1;
				full.extend([a, b, c, b, d, c]);
			}
		}
		// A coarser level drops every other quad, so the two lists differ.
		let level = full.as_chunks::<6>().0.iter().step_by(2).flatten().copied().collect::<Vec<_>>();
		let brute_one_way = |from: &[u32], to: &[u32]| {
			let mut seen = vec![false; positions.len()];
			let mut farthest = 0.0f32;
			for &vertex in from {
				if !std::mem::replace(&mut seen[vertex as usize], true) {
					let point = positions[vertex as usize];
					let nearest = to
						.as_chunks::<3>()
						.0
						.iter()
						.map(|triangle| {
							let corners = [triangle[0] as usize, triangle[1] as usize, triangle[2] as usize]
								.map(|vertex| positions[vertex]);
							point_triangle_distance_sq(point, corners).sqrt()
						})
						.fold(f32::INFINITY, f32::min);
					farthest = farthest.max(nearest);
				}
			}
			farthest
		};
		let expected = brute_one_way(&level, &full).max(brute_one_way(&full, &level));
		let found = level_distance(&positions, &full, &level);
		let tolerance = 1e-4 * expected.max(1.0);
		assert!(
			(found - expected).abs() <= tolerance,
			"level distance found {found}, brute force found {expected}"
		);
	}

	#[test]
	fn spanning_triangles_coarsen_the_grid_without_exhausting_memory() {
		// 1,000 triangles each spanning the entire bounding box would overflow a fine grid; coarsening keeps memory
		// bounded while still measuring the exact distance to an offset vertex.
		let mut positions = vec![[0.0, 0.0, 0.0], [100.0, 100.0, 100.0], [100.0, 0.0, 100.0], [50.0, 200.0, 50.0]];
		let mut full = Vec::with_capacity(1_000 * 3);
		for i in 0..1_000u32 {
			let jitter = (i as f32) * 1e-4;
			let base = positions.len() as u32;
			positions.push([jitter, 0.0, 0.0]);
			positions.push([100.0, 100.0, 100.0 - jitter]);
			positions.push([100.0 - jitter, 0.0, 100.0]);
			full.extend([base, base + 1, base + 2]);
		}
		let coarse = [0, 1, 3];
		let distance = level_distance(&positions, &full, &coarse);
		assert!(distance.is_finite() && distance > 0.0);
	}
}
