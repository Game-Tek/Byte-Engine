//! Turn a height map into a tree of terrain nodes: where each node lies, how far it strays from the height map, and its
//! mesh.
//!
//! The steps are separate so each can be tested alone: decode the samples with [`decode_height_map_in`], scale them to
//! heights with [`HeightField::from_height_map`], lay out the tree with [`TerrainLayout::new`], measure every node
//! with [`plan_terrain`], then build each node's mesh directly with [`TerrainNodeScratch::build_node`]. The rules are
//! specified in the [terrain reference](/docs/reference/assets/terrain).

pub(crate) mod height_map;
mod mesh;

use std::sync::atomic::{AtomicUsize, Ordering};

pub use height_map::{HeightMap, HeightMapError, decode_height_map_in, decode_raw_height_map_in};
pub(crate) use height_map::decode_raw_height_map_scaled_in;
pub use mesh::{
	TerrainNodeBuild, TerrainNodeContext, TerrainNodeScratch, TerrainNormalPrecision, TerrainPrecision, UvPrecision,
};

use crate::resources::geometry::terrain::{TerrainLevel, TerrainNodeKey, child_keys, node_index};

/// The `HeightField` struct gives every terrain step the height of any sample, in meters, without knowing where the
/// samples came from.
pub struct HeightField<'a> {
	extent: [u32; 2],
	/// Heights in meters, row by row from the height map's top row.
	heights: &'a [f32],
}

impl<'a> HeightField<'a> {
	/// Scales a decoded height map's values in place to heights between `heights[0]` and `heights[1]` meters, and
	/// reads them as a height field.
	///
	/// Next, lay out the terrain with [`TerrainLayout::new`] over [`Self::extent`].
	pub fn from_height_map<A: std::alloc::Allocator>(map: &'a mut HeightMap<A>, heights: [f32; 2]) -> Self {
		let [low, high] = heights;
		if low != 0.0 || high != 1.0 {
			let range = high - low;
			for value in &mut map.values {
				*value = low + *value * range;
			}
		}
		Self::new(map.extent, &map.values)
	}

	/// Reads `heights` as `extent[1]` rows of `extent[0]` heights in meters, from the top row.
	///
	/// Panics when `heights` doesn't hold exactly that many samples.
	pub fn new(extent: [u32; 2], heights: &'a [f32]) -> Self {
		assert_eq!(heights.len(), extent[0] as usize * extent[1] as usize);
		Self { extent, heights }
	}

	/// Returns the samples along X, then along Z.
	pub fn extent(&self) -> [u32; 2] {
		self.extent
	}

	/// Returns the height of the sample at `column` and `row`.
	#[inline]
	fn at(&self, column: u32, row: u32) -> f32 {
		self.heights[row as usize * self.extent[0] as usize + column as usize]
	}

	/// Returns row `row`'s samples starting at column 0.
	#[inline]
	fn row(&self, row: u32) -> &[f32] {
		let width = self.extent[0] as usize;
		let start = row as usize * width;
		&self.heights[start..start + width]
	}
}

/// The `TerrainLayout` struct fixes which samples each node of a terrain spans, so planning, mesh building, and the
/// baked [`Terrain`](crate::resources::geometry::terrain::Terrain) agree on one tree.
pub struct TerrainLayout {
	extent: [u32; 2],
	tile_size: u32,
	levels: Vec<TerrainLevel>,
}

/// The `NodeSpan` struct is the rectangle of samples one node covers and the stride its vertices take through it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct NodeSpan {
	/// The first and last sample column, inclusive.
	pub(super) columns: [u32; 2],
	/// The first and last sample row, inclusive.
	pub(super) rows: [u32; 2],
	/// Samples between neighboring vertices.
	pub(super) step: u32,
}

impl NodeSpan {
	/// Returns how many vertex columns, then vertex rows, the node has.
	pub(super) fn vertex_counts(&self) -> [u32; 2] {
		[self.columns, self.rows].map(|[first, last]| (last - first).div_ceil(self.step) + 1)
	}

	/// Returns the sample column of vertex column `index`: every `step`-th sample from the first, then the last
	/// sample, which a narrow edge node can hold off that lattice.
	pub(super) fn vertex_column(&self, index: u32) -> u32 {
		(self.columns[0] + index * self.step).min(self.columns[1])
	}

	/// Returns the sample row of vertex row `index`, as [`Self::vertex_column`] does for columns.
	pub(super) fn vertex_row(&self, index: u32) -> u32 {
		(self.rows[0] + index * self.step).min(self.rows[1])
	}
}

impl TerrainLayout {
	/// Lays out the node tree of a height map `extent` samples wide and tall, with `tile_size` quads along each side of
	/// a node.
	///
	/// `extent` needs at least two samples on each side and `tile_size` must be at least one. Next, measure the nodes
	/// with [`plan_terrain`].
	pub fn new(extent: [u32; 2], tile_size: u32) -> Self {
		assert!(
			extent.iter().all(|&side| side >= 2),
			"Terrain height map extent {extent:?} is too small. The most likely cause is a height map with fewer than two samples on a side. Supply an extent of at least [2, 2]."
		);
		assert!(
			tile_size >= 1,
			"Terrain tile size must be at least 1. The most likely cause is a terrain manifest with `tile_size = 0`. Set `tile_size` to a positive power of two."
		);
		let quads = extent.map(|side| u64::from(side - 1));
		let mut levels = Vec::new();
		let mut first_node = 0u32;
		loop {
			let shift = u32::try_from(levels.len()).expect("Terrain level count fits in u32.");
			let size = u64::from(tile_size).checked_shl(shift).unwrap_or(u64::MAX);
			let [columns, rows] = quads.map(|quads| {
				u32::try_from(quads.div_ceil(size)).expect("Terrain grid dimensions fit in u32.")
			});
			levels.push(TerrainLevel {
				columns,
				rows,
				first_node,
			});
			let level_nodes = columns
				.checked_mul(rows)
				.expect("Terrain level node count overflows u32. Raise `tile_size` or reduce the height map extent.");
			first_node = first_node
				.checked_add(level_nodes)
				.expect("Terrain total node count overflows u32. Raise `tile_size` or reduce the height map extent.");
			if columns == 1 && rows == 1 {
				break;
			}
		}
		Self {
			extent,
			tile_size,
			levels,
		}
	}

	/// Returns the node grid of each level, from level 0, the finest.
	pub fn levels(&self) -> &[TerrainLevel] {
		&self.levels
	}

	/// Returns the key of every node, in the order the baked terrain lists them: by level, then row, then column.
	pub fn keys(&self) -> impl Iterator<Item = TerrainNodeKey> + '_ {
		self.levels.iter().zip(0..).flat_map(|(grid, level)| {
			(0..grid.rows).flat_map(move |row| (0..grid.columns).map(move |column| TerrainNodeKey { level, column, row }))
		})
	}

	/// Returns how many nodes the layout has.
	pub fn node_count(&self) -> usize {
		self.levels
			.last()
			.map_or(0, |root| (root.first_node + root.columns * root.rows) as usize)
	}

	/// Returns where `key` is in [`Self::keys`], or `None` when the layout has no such node.
	pub fn index(&self, key: TerrainNodeKey) -> Option<usize> {
		node_index(&self.levels, key)
	}

	/// Returns the lowest and highest corner of the box that holds `key`'s mesh and the meshes of every node below it.
	///
	/// `key` must name a node of this layout, which `plan` measured.
	pub fn bounds(&self, space: TerrainSpace, key: TerrainNodeKey, plan: &TerrainPlan) -> ([f32; 3], [f32; 3]) {
		let span = self.span(key);
		let node = plan.nodes[self.index(key).expect("the key belongs to the layout")];
		let skirt = plan.skirt_depths[key.level as usize];
		(
			[space.x(span.columns[0]), node.lowest - skirt, space.z(span.rows[1])],
			[space.x(span.columns[1]), node.highest, space.z(span.rows[0])],
		)
	}

	/// Returns the samples `key` spans. `key` must name a node of this layout.
	pub(super) fn span(&self, key: TerrainNodeKey) -> NodeSpan {
		let size = u64::from(self.tile_size)
			.checked_shl(key.level)
			.unwrap_or(u64::MAX);
		let edge = |index: u32, samples: u32| {
			let last_sample = u64::from(samples - 1);
			let first = u64::from(index).saturating_mul(size).min(last_sample) as u32;
			let last = u64::from(index)
				.saturating_add(1)
				.saturating_mul(size)
				.min(last_sample) as u32;
			[first, last]
		};
		let step = 1u32
			.checked_shl(key.level)
			.expect("Terrain node level exceeds u32 step range.");
		NodeSpan {
			columns: edge(key.column, self.extent[0]),
			rows: edge(key.row, self.extent[1]),
			step,
		}
	}
}

/// The `TerrainPlan` struct holds what a terrain bake measures across the whole tree before it builds any mesh, since
/// a node's error and skirt depth depend on other nodes.
pub struct TerrainPlan {
	/// Each node's measurements, in [`TerrainLayout::keys`] order.
	pub nodes: Vec<NodeMeasure>,
	/// How far below its edge each level's skirts reach, in meters, from level 0.
	pub skirt_depths: Vec<f32>,
}

/// The `NodeMeasure` struct is what a renderer needs to know about one node before loading its mesh.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NodeMeasure {
	/// The largest vertical distance between the node's surface and the samples below it, or any child's, in meters.
	pub error: f32,
	/// The lowest sample the node spans, in meters.
	pub lowest: f32,
	/// The highest sample the node spans, in meters.
	pub highest: f32,
}

/// Target sample count per parallel planning strip so coarse levels (including the root) scale across all workers.
const PLAN_STRIP_SAMPLES: u64 = 512 * 1024;

/// One independent planning work unit: either a level-0 min/max range or a horizontal strip of quad rows of a coarser
/// node's surface error.
#[derive(Clone, Copy)]
enum PlanWork {
	Level0Range {
		node: usize,
		span: NodeSpan,
	},
	SurfaceError {
		node: usize,
		span: NodeSpan,
		quad_rows: [u32; 2],
	},
}

/// Measures every node of `layout` over `field`: its error, its lowest and highest sample, and each level's skirt
/// depth, where `spacing` is the meters between neighboring samples.
///
/// Every level but the finest reads each sample about once, so the cost grows with the samples times the levels.
pub fn plan_terrain(field: &HeightField<'_>, layout: &TerrainLayout, spacing: f32) -> TerrainPlan {
	plan_terrain_parallel(field, layout, spacing, 1)
}

/// Measures every node of `layout` over `field` using up to `threads` workers, producing the exact same [`TerrainPlan`]
/// as [`plan_terrain`].
pub(crate) fn plan_terrain_parallel(
	field: &HeightField<'_>,
	layout: &TerrainLayout,
	spacing: f32,
	threads: usize,
) -> TerrainPlan {
	let node_count = layout.node_count();
	let mut work = Vec::with_capacity(node_count);
	for (node, key) in layout.keys().enumerate() {
		let span = layout.span(key);
		if key.level == 0 {
			work.push(PlanWork::Level0Range { node, span });
		} else {
			let [_, height] = span.vertex_counts();
			let quad_rows = height - 1;
			let row_samples = u64::from(span.columns[1] - span.columns[0] + 1) * u64::from(span.step);
			let strip_rows = (PLAN_STRIP_SAMPLES / row_samples.max(1)).clamp(1, u64::from(quad_rows)) as u32;
			let mut start = 0;
			while start < quad_rows {
				let end = (start + strip_rows).min(quad_rows);
				work.push(PlanWork::SurfaceError {
					node,
					span,
					quad_rows: [start, end],
				});
				start = end;
			}
		}
	}

	// Each work unit writes only its own slot, avoiding synchronization on partial results.
	let mut partials = vec![(0.0f32, 0.0f32); work.len()];
	let workers = threads.max(1).min(work.len().max(1));
	if workers == 1 || field.heights.len() < 65_536 {
		for (item, slot) in work.iter().zip(&mut partials) {
			*slot = run_plan_work(field, *item);
		}
	} else {
		let next = AtomicUsize::new(0);
		// Store per-worker results locally to keep the shared slice immutable without unsafe aliasing.
		// TODO: upgrade to a shared compute worker pool instead of spawning per-call scoped threads; see todo.md.
		let collected = std::thread::scope(|scope| {
			let handles = (0..workers)
				.map(|_| {
					let (work, next) = (&work, &next);
					scope.spawn(move || {
						let mut local = Vec::new();
						loop {
							let index = next.fetch_add(1, Ordering::Relaxed);
							if index >= work.len() {
								break;
							}
							local.push((index, run_plan_work(field, work[index])));
						}
						local
					})
				})
				.collect::<Vec<_>>();
			handles
				.into_iter()
				.flat_map(|handle| handle.join().unwrap_or_else(|panic| std::panic::resume_unwind(panic)))
				.collect::<Vec<_>>()
		});
		for (index, result) in collected {
			partials[index] = result;
		}
	}

	let mut nodes = vec![
		NodeMeasure {
			error: 0.0,
			lowest: f32::INFINITY,
			highest: f32::NEG_INFINITY,
		};
		node_count
	];
	for (item, (a, b)) in work.iter().zip(partials) {
		match *item {
			PlanWork::Level0Range { node, .. } => {
				nodes[node] = NodeMeasure {
					error: 0.0,
					lowest: a,
					highest: b,
				};
			}
			PlanWork::SurfaceError { node, .. } => {
				nodes[node].error = nodes[node].error.max(a);
			}
		}
	}

	// Propagate children's errors and height bounds bottom-up: children always precede their parents in key order.
	for (node, key) in layout.keys().enumerate() {
		if key.level == 0 {
			continue;
		}
		let mut measure = nodes[node];
		for child in child_keys(layout.levels(), key) {
			let child = nodes[layout.index(child).expect("children belong to the layout")];
			measure.error = measure.error.max(child.error);
			measure.lowest = measure.lowest.min(child.lowest);
			measure.highest = measure.highest.max(child.highest);
		}
		nodes[node] = measure;
	}

	let level_errors = layout
		.levels()
		.iter()
		.map(|grid| {
			let first = grid.first_node as usize;
			nodes[first..first + (grid.columns * grid.rows) as usize]
				.iter()
				.fold(0.0f32, |error, node| error.max(node.error))
		})
		.collect::<Vec<_>>();
	// A level's skirts must reach the deepest gap to a neighbor one level coarser, which is at most both nodes'
	// errors, and those never exceed the coarser level's largest. The root has no coarser neighbor.
	let skirt_depths = (0..level_errors.len())
		.map(|level| (2.0 * level_errors[(level + 1).min(level_errors.len() - 1)]).max(spacing))
		.collect();
	TerrainPlan { nodes, skirt_depths }
}

fn run_plan_work(field: &HeightField<'_>, work: PlanWork) -> (f32, f32) {
	match work {
		PlanWork::Level0Range { span, .. } => sample_range(field, span),
		PlanWork::SurfaceError { span, quad_rows, .. } => (surface_error_rows(field, span, quad_rows), 0.0),
	}
}

/// Returns the lowest and highest sample in `span`.
fn sample_range(field: &HeightField<'_>, span: NodeSpan) -> (f32, f32) {
	let (c0, c1) = (span.columns[0] as usize, span.columns[1] as usize);
	let mut lowest = f32::INFINITY;
	let mut highest = f32::NEG_INFINITY;
	for row in span.rows[0]..=span.rows[1] {
		for &height in &field.row(row)[c0..=c1] {
			if height < lowest {
				lowest = height;
			}
			if height > highest {
				highest = height;
			}
		}
	}
	(lowest, highest)
}

/// Returns the largest vertical distance between a sample in `quad_rows[0]..quad_rows[1]` of `span` and the surface of
/// the node's own triangles above or below it.
fn surface_error_rows(field: &HeightField<'_>, span: NodeSpan, quad_rows: [u32; 2]) -> f32 {
	let [width, _] = span.vertex_counts();
	let mut error = 0.0f32;
	for quad_row in quad_rows[0]..quad_rows[1] {
		let (r0, r1) = (span.vertex_row(quad_row), span.vertex_row(quad_row + 1));
		let dr = r1 - r0;
		let inv_dr = 1.0 / dr as f32;
		let top_row = field.row(r0);
		let bot_row = field.row(r1);
		for quad_column in 0..width - 1 {
			let (c0, c1) = (span.vertex_column(quad_column), span.vertex_column(quad_column + 1));
			let dc = c1 - c0;
			let inv_dc = 1.0 / dc as f32;
			// The quad's corners, named as the triangles `a b c` and `a c d` name them.
			let (a, b, c, d) = (
				top_row[c0 as usize],
				top_row[c1 as usize],
				bot_row[c1 as usize],
				bot_row[c0 as usize],
			);
			let ba = b - a;
			let cb = c - b;
			let da = d - a;
			let cd = c - d;
			let du_right = ba * inv_dc;
			let du_left = cd * inv_dc;

			for row in r0..=r1 {
				let v = (row - r0) as f32 * inv_dr;
				let row_slice = field.row(row);
				// `u >= v` holds for columns `c0 + col_off` where `col_off * dr >= (row - r0) * dc`.
				let split_off = ((u64::from(row - r0) * u64::from(dc)).div_ceil(u64::from(dr)) as u32).min(dc + 1);
				let split_col = c0 + split_off;

				// Lower-left triangle (`a c d`, `u < v`): surface = a + v * (d - a) + u * (c - d).
				let mut surface = a + v * da;
				for &sample in &row_slice[c0 as usize..split_col as usize] {
					let diff = (sample - surface).abs();
					if diff > error {
						error = diff;
					}
					surface += du_left;
				}
				// Upper-right triangle (`a b c`, `u >= v`): surface = a + u * (b - a) + v * (c - b).
				let mut surface = a + v * cb + (split_off as f32) * du_right;
				for &sample in &row_slice[split_col as usize..=c1 as usize] {
					let diff = (sample - surface).abs();
					if diff > error {
						error = diff;
					}
					surface += du_right;
				}
			}
		}
	}
	error
}

/// The `TerrainSpace` struct places samples in terrain space, so every node and its bounds share one origin: the
/// terrain's center.
#[derive(Clone, Copy)]
pub struct TerrainSpace {
	pub(super) extent: [u32; 2],
	pub(super) spacing: f32,
}

impl TerrainSpace {
	/// Places the samples of a height map `extent` samples wide and tall, `spacing` meters apart.
	pub fn new(extent: [u32; 2], spacing: f32) -> Self {
		Self { extent, spacing }
	}

	/// Returns the X coordinate of sample column `column`.
	pub(super) fn x(&self, column: u32) -> f32 {
		(column as f32 - (self.extent[0] - 1) as f32 / 2.0) * self.spacing
	}

	/// Returns the Z coordinate of sample row `row`. Rows run from the image's top, which faces +Z.
	pub(super) fn z(&self, row: u32) -> f32 {
		((self.extent[1] - 1) as f32 / 2.0 - row as f32) * self.spacing
	}
}

#[cfg(test)]
mod tests {
	use exr::prelude::f16;

	use super::{
		HeightField, TerrainLayout, TerrainNodeContext, TerrainNodeScratch, TerrainNormalPrecision, TerrainPrecision,
		TerrainSpace, UvPrecision, plan_terrain, plan_terrain_parallel,
	};
	use crate::{
		Link,
		processing::processors::mesh::ProcessedMesh,
		resources::{
			geometry::{
				mesh::Mesh,
				streams::MeshletRecord,
				terrain::{TerrainLevel, TerrainNodeKey, child_keys},
			},
			shading::material::VariantModel,
		},
		types::{Streams, VertexSemantics},
	};

	fn key(level: u32, column: u32, row: u32) -> TerrainNodeKey {
		TerrainNodeKey { level, column, row }
	}

	/// Returns `width` by `height` heights from `height_at(column, row)`, row by row.
	fn heights(width: u32, height: u32, height_at: impl Fn(u32, u32) -> f32) -> Vec<f32> {
		(0..height)
			.flat_map(|row| (0..width).map(move |column| (column, row)))
			.map(|(column, row)| height_at(column, row))
			.collect()
	}

	/// Returns a rolling surface with detail at every scale, so every level but the finest strays from it.
	fn hills(column: u32, row: u32) -> f32 {
		let (x, z) = (column as f32, row as f32);
		(x * 0.7).sin() * 3.0 + (z * 0.31).cos() * 5.0 + ((x + z) * 0.13).sin() * 8.0
	}

	/// Builds `key` over `field`, with samples 2 meters apart, using `precision`.
	fn built_with(
		field: &HeightField<'_>,
		layout: &TerrainLayout,
		key: TerrainNodeKey,
		skirt: f32,
		precision: TerrainPrecision,
	) -> (Mesh, Box<[u8]>) {
		let space = TerrainSpace::new(field.extent(), 2.0);
		let plan = plan_terrain(field, layout, 2.0);
		let root = plan.nodes[layout.index(TerrainNodeKey {
			level: (layout.levels().len() - 1) as u32,
			column: 0,
			row: 0,
		})
		.unwrap()];
		let position_step = precision.position_step_for_terrain(
			space,
			root.lowest - skirt.max(plan.skirt_depths[0]),
			root.highest,
		);
		let material = Link::<VariantModel>::new("ground.bema");
		let context = TerrainNodeContext {
			field,
			layout,
			space,
			precision,
			position_step,
			material: &material,
		};
		let measure = plan.nodes[layout.index(key).unwrap()];
		let ProcessedMesh { mesh, buffer, .. } =
			TerrainNodeScratch::new().build_processed_mesh(&context, key, measure, skirt);
		(
			Mesh {
				skeleton: None,
				skins: mesh.skins,
				vertex_components: mesh.vertex_components,
				position_step: mesh.position_step,
				streams: mesh.streams,
				materials: mesh.materials,
				primitives: mesh.primitives,
			},
			buffer,
		)
	}

	fn built(field: &HeightField<'_>, layout: &TerrainLayout, key: TerrainNodeKey, skirt: f32) -> (Mesh, Box<[u8]>) {
		built_with(field, layout, key, skirt, TerrainPrecision::default())
	}

	/// Returns each stored triangle's unnormalized front-face normal and centroid for `primitive`.
	fn faces(mesh: &Mesh, payload: &[u8], primitive_index: usize) -> Vec<([f32; 3], [f32; 3])> {
		let primitive = &mesh.primitives[primitive_index];
		let positions: Vec<[f32; 3]> = mesh.positions(primitive, payload, 0).unwrap().collect();
		let mut out = Vec::new();
		mesh.visit_triangles(primitive, payload, 0, |[i0, i1, i2]| {
			let [a, b, c] = [positions[i0 as usize], positions[i1 as usize], positions[i2 as usize]];
			let (u, v) = (
				[b[0] - a[0], b[1] - a[1], b[2] - a[2]],
				[c[0] - a[0], c[1] - a[1], c[2] - a[2]],
			);
			let normal = [
				u[1] * v[2] - u[2] * v[1],
				u[2] * v[0] - u[0] * v[2],
				u[0] * v[1] - u[1] * v[0],
			];
			let centroid = [0, 1, 2].map(|axis| (a[axis] + b[axis] + c[axis]) / 3.0);
			out.push((normal, centroid));
		})
		.unwrap();
		out
	}

	fn uvs(mesh: &Mesh, payload: &[u8], primitive_index: usize) -> Vec<[f32; 2]> {
		let primitive = &mesh.primitives[primitive_index];
		let stream_type = Streams::Vertices(VertexSemantics::UV);
		let stride = mesh.stream(stream_type, 0).unwrap().stride;
		let bytes = mesh.stream_bytes(primitive, payload, stream_type, 0).unwrap();
		if stride == 4 {
			bytes
				.as_chunks::<4>()
				.0
				.iter()
				.map(|chunk| {
					[
						f16::from_le_bytes([chunk[0], chunk[1]]).to_f32(),
						f16::from_le_bytes([chunk[2], chunk[3]]).to_f32(),
					]
				})
				.collect()
		} else {
			bytes
				.as_chunks::<8>()
				.0
				.iter()
				.map(|chunk| {
					[
						f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]),
						f32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]),
					]
				})
				.collect()
		}
	}

	#[test]
	fn each_level_halves_the_grid_until_one_node_covers_the_terrain() {
		let layout = TerrainLayout::new([10, 7], 4);

		assert_eq!(
			layout.levels(),
			[
				TerrainLevel {
					columns: 3,
					rows: 2,
					first_node: 0
				},
				TerrainLevel {
					columns: 2,
					rows: 1,
					first_node: 6
				},
				TerrainLevel {
					columns: 1,
					rows: 1,
					first_node: 8
				},
			]
		);
		assert_eq!(layout.node_count(), 9);
		assert_eq!(layout.keys().nth(4), Some(key(0, 1, 1)));
		assert_eq!(TerrainLayout::new([5, 5], 4).levels().len(), 1);
	}

	#[test]
	fn planes_bake_without_error_at_every_level() {
		let samples = heights(33, 17, |column, row| column as f32 * 0.5 - row as f32 * 2.0 + 7.0);
		let field = HeightField::new([33, 17], &samples);
		let layout = TerrainLayout::new([33, 17], 4);

		let plan = plan_terrain(&field, &layout, 1.0);

		assert!(plan.nodes.iter().all(|node| node.error.abs() < 1e-4));
		assert_eq!(plan.skirt_depths, vec![1.0; layout.levels().len()]);
	}

	#[test]
	fn parallel_planning_matches_single_threaded_planning() {
		let samples = heights(260, 260, hills);
		let field = HeightField::new([260, 260], &samples);
		let layout = TerrainLayout::new([260, 260], 32);

		let single = plan_terrain(&field, &layout, 1.0);
		let parallel = plan_terrain_parallel(&field, &layout, 1.0, 4);

		assert_eq!(single.nodes, parallel.nodes);
		assert_eq!(single.skirt_depths, parallel.skirt_depths);
	}

	#[test]
	fn a_spike_between_vertices_is_the_error_of_every_node_above_it() {
		// Column 3 lies between level 1's vertex columns 2 and 4, so only level 0 holds the spike.
		let samples = heights(9, 9, |column, row| if (column, row) == (3, 1) { 6.0 } else { 0.0 });
		let field = HeightField::new([9, 9], &samples);
		let layout = TerrainLayout::new([9, 9], 4);

		let plan = plan_terrain(&field, &layout, 0.5);
		let error = |key| plan.nodes[layout.index(key).unwrap()].error;

		assert_eq!(error(key(0, 0, 0)), 0.0);
		assert_eq!(error(key(1, 0, 0)), 6.0);
		// Level 0's skirts reach twice the coarser level's largest error, and the root's twice its own.
		assert_eq!(plan.skirt_depths, [12.0, 12.0]);
	}

	#[test]
	fn a_node_never_strays_less_than_its_children_and_its_bounds_hold_them() {
		let samples = heights(65, 41, hills);
		let field = HeightField::new([65, 41], &samples);
		let layout = TerrainLayout::new([65, 41], 4);
		let space = TerrainSpace::new([65, 41], 2.0);
		let plan = plan_terrain(&field, &layout, 2.0);

		for key in layout.keys().filter(|key| key.level > 0) {
			let node = plan.nodes[layout.index(key).unwrap()];
			let (min, max) = layout.bounds(space, key, &plan);
			for child in child_keys(layout.levels(), key) {
				assert!(node.error >= plan.nodes[layout.index(child).unwrap()].error);
				let (child_min, child_max) = layout.bounds(space, child, &plan);
				assert!((0..3).all(|axis| min[axis] <= child_min[axis] && child_max[axis] <= max[axis]));
			}
		}
		assert!(plan.nodes[layout.index(key(4, 0, 0)).unwrap()].error > 0.0);
	}

	#[test]
	fn surfaces_face_up_and_skirts_face_away_from_their_node() {
		let samples = heights(17, 17, hills);
		let field = HeightField::new([17, 17], &samples);
		let layout = TerrainLayout::new([17, 17], 4);

		for key in layout.keys() {
			let (mesh, payload) = built(&field, &layout, key, 3.0);
			assert!(faces(&mesh, &payload, 0).iter().all(|(normal, _)| normal[1] > 0.0));

			let positions: Vec<[f32; 3]> = mesh.positions(&mesh.primitives[0], &payload, 0).unwrap().collect();
			let center = positions
				.iter()
				.fold([0.0; 3], |sum, p| [sum[0] + p[0], sum[1] + p[1], sum[2] + p[2]])
				.map(|value| value / positions.len() as f32);
			assert!(faces(&mesh, &payload, 1).iter().all(|(normal, centroid)| {
				normal[0] * (centroid[0] - center[0]) + normal[2] * (centroid[2] - center[2]) > 0.0
			}));
		}
	}

	#[test]
	fn vertices_lie_on_their_samples_in_terrain_space() {
		let samples = heights(9, 5, |column, row| (column * 10 + row) as f32);
		let field = HeightField::new([9, 5], &samples);
		let layout = TerrainLayout::new([9, 5], 4);

		let (mesh, payload) = built(&field, &layout, key(0, 1, 0), 1.0);
		let positions: Vec<[f32; 3]> = mesh.positions(&mesh.primitives[0], &payload, 0).unwrap().collect();
		let surface_uvs = uvs(&mesh, &payload, 0);
		let skirt_positions: Vec<[f32; 3]> = mesh.positions(&mesh.primitives[1], &payload, 0).unwrap().collect();

		// Sample (4, 0) is the second node's first vertex. Samples are 2 meters apart around the center sample (4, 2).
		assert_eq!(positions[0], [0.0, 40.0, 4.0]);
		assert_eq!(surface_uvs[0], [0.5, 0.0]);
		assert_eq!(*positions.last().unwrap(), [8.0, 84.0, -4.0]);
		assert_eq!(*surface_uvs.last().unwrap(), [1.0, 1.0]);
		// A skirt's lower vertex hangs straight below its edge vertex.
		assert_eq!(skirt_positions[1], [0.0, 39.0, 4.0]);
	}

	#[test]
	fn narrow_edge_nodes_end_at_the_last_sample() {
		// 11 samples hold 10 quads: each level 1 node spans 8, so the second holds the last 2 between two vertices.
		let samples = heights(11, 3, hills);
		let field = HeightField::new([11, 3], &samples);
		let layout = TerrainLayout::new([11, 3], 4);

		let (mesh, payload) = built(&field, &layout, key(1, 1, 0), 1.0);
		// Row 0 runs left-to-right (8, 10) and serpentine row 1 runs right-to-left (10, 8).
		let columns = uvs(&mesh, &payload, 0)
			.into_iter()
			.map(|uv| (uv[0] * 10.0).round() as u32)
			.collect::<Vec<_>>();

		assert_eq!(columns, [8, 10, 10, 8]);
	}

	#[test]
	fn neighbors_of_one_level_share_their_edge_vertices() {
		let samples = heights(17, 17, hills);
		let field = HeightField::new([17, 17], &samples);
		let layout = TerrainLayout::new([17, 17], 4);
		let (left_mesh, left_payload) = built(&field, &layout, key(1, 0, 0), 1.0);
		let (right_mesh, right_payload) = built(&field, &layout, key(1, 1, 0), 1.0);

		let seam = |mesh: &Mesh, payload: &[u8], x: f32| {
			let mut edge = mesh
				.positions(&mesh.primitives[0], payload, 0)
				.unwrap()
				.zip(mesh.normals(&mesh.primitives[0], payload, 0).unwrap())
				.filter(|(pos, _)| pos[0] == x)
				.collect::<Vec<_>>();
			edge.sort_by(|a, b| b.0[2].total_cmp(&a.0[2]));
			edge
		};
		// Both level-1 nodes meet along sample column 8 (x = 0).
		assert_eq!(seam(&left_mesh, &left_payload, 0.0), seam(&right_mesh, &right_payload, 0.0));
		assert_eq!(seam(&left_mesh, &left_payload, 0.0).len(), 5);
	}

	#[test]
	fn skirts_cover_the_seam_between_neighbors_one_level_apart() {
		let samples = heights(33, 33, hills);
		let field = HeightField::new([33, 33], &samples);
		let layout = TerrainLayout::new([33, 33], 4);
		let plan = plan_terrain(&field, &layout, 2.0);
		let space = TerrainSpace::new([33, 33], 2.0);

		// Level 0's node (2, 0) borders level 1's node (0, 0) along sample column 8, rows 0 through 4.
		let (fine_mesh, fine_payload) = built(&field, &layout, key(0, 2, 0), 0.0);
		let (coarse_mesh, coarse_payload) = built(&field, &layout, key(1, 0, 0), 0.0);
		let edge_height = |mesh: &Mesh, payload: &[u8], z: f32| {
			let mut edge = mesh
				.positions(&mesh.primitives[0], payload, 0)
				.unwrap()
				.filter(|position| (position[0] - space.x(8)).abs() <= mesh.position_step)
				.collect::<Vec<_>>();
			edge.sort_by(|a, b| b[2].total_cmp(&a[2]));
			let segment = edge.windows(2).find(|pair| pair[0][2] >= z && z >= pair[1][2]).unwrap();
			let t = (segment[0][2] - z) / (segment[0][2] - segment[1][2]);
			segment[0][1] + t * (segment[1][1] - segment[0][1])
		};
		let gap = (0..=4)
			.map(|row| space.z(row))
			.map(|z| (edge_height(&fine_mesh, &fine_payload, z) - edge_height(&coarse_mesh, &coarse_payload, z)).abs())
			.fold(0.0f32, f32::max);

		assert!(gap > 0.0);
		assert!(gap <= plan.skirt_depths[0] && gap <= plan.skirt_depths[1]);
	}

	#[test]
	fn multi_meshlet_nodes_keep_every_triangle_and_contain_every_vertex() {
		let samples = heights(33, 33, hills);
		let field = HeightField::new([33, 33], &samples);
		let layout = TerrainLayout::new([33, 33], 32);

		let (mesh, payload) = built(&field, &layout, key(0, 0, 0), 4.0);
		assert_eq!(mesh.primitives.len(), 2);
		assert_eq!(mesh.primitives[0].vertex_count, 33 * 33);
		assert_eq!(mesh.primitives[1].vertex_count, 128 * 2);
		assert_eq!(faces(&mesh, &payload, 0).len(), 32 * 32 * 2);
		assert_eq!(faces(&mesh, &payload, 1).len(), 128 * 2);

		// Every meshlet's stored bounding sphere contains every vertex its triangles draw.
		for primitive in &mesh.primitives {
			let positions: Vec<[f32; 3]> = mesh.positions(primitive, &payload, 0).unwrap().collect();
			let (low, high) = (
				primitive.bounding_box.min().to_array(),
				primitive.bounding_box.max().to_array(),
			);
			let mut tris = Vec::new();
			mesh.visit_triangles(primitive, &payload, 0, |tri| tris.push(tri)).unwrap();
			let mut tri_iter = tris.into_iter();
			let records = mesh.stream_bytes(primitive, &payload, Streams::Meshlets, 0).unwrap();
			for record in records.as_chunks().0 {
				let record = MeshletRecord::from_bytes(record);
				let [x, y, z, radius] = record.sphere(low, high);
				for tri in tri_iter.by_ref().take(record.triangle_count as usize) {
					for vertex in tri {
						let [vx, vy, vz] = positions[vertex as usize];
						let dist = ((vx - x).powi(2) + (vy - y).powi(2) + (vz - z).powi(2)).sqrt();
						assert!(dist <= radius * 1.000_001);
					}
				}
			}
		}
	}

	#[test]
	fn flat_nodes_collapse_to_one_quad() {
		let samples = vec![12.0; 33 * 33];
		let field = HeightField::new([33, 33], &samples);
		let layout = TerrainLayout::new([33, 33], 16);

		let (mesh, payload) = built(&field, &layout, key(0, 0, 0), 2.0);
		assert_eq!(mesh.primitives[0].vertex_count, 4);
		assert_eq!(faces(&mesh, &payload, 0).len(), 2);
		assert_eq!(mesh.primitives[1].vertex_count, 8);
		assert_eq!(faces(&mesh, &payload, 1).len(), 8);
	}

	#[test]
	fn precision_configures_uv_and_normal_formats() {
		let samples = heights(9, 9, hills);
		let field = HeightField::new([9, 9], &samples);
		let layout = TerrainLayout::new([9, 9], 8);

		let (half_mesh, _) = built(&field, &layout, key(0, 0, 0), 1.0);
		assert_eq!(
			half_mesh
				.vertex_components
				.iter()
				.find(|c| c.semantic == VertexSemantics::UV)
				.unwrap()
				.format,
			"vec2f16"
		);
		assert!(
			!half_mesh
				.vertex_components
				.iter()
				.any(|c| c.semantic == VertexSemantics::Tangent)
		);

		let full_precision = TerrainPrecision {
			normals: TerrainNormalPrecision::Full,
			uvs: UvPrecision::Full,
			..TerrainPrecision::default()
		};
		let (full_mesh, full_payload) = built_with(&field, &layout, key(0, 0, 0), 1.0, full_precision);
		assert_eq!(
			full_mesh
				.vertex_components
				.iter()
				.find(|c| c.semantic == VertexSemantics::UV)
				.unwrap()
				.format,
			"vec2f"
		);
		assert_eq!(
			full_mesh
				.vertex_components
				.iter()
				.find(|c| c.semantic == VertexSemantics::Normal)
				.unwrap()
				.format,
			"vec3f"
		);

		let compact_precision = TerrainPrecision {
			normals: TerrainNormalPrecision::Compact,
			..TerrainPrecision::default()
		};
		let (compact_mesh, compact_payload) = built_with(&field, &layout, key(0, 0, 0), 1.0, compact_precision);
		assert_eq!(
			compact_mesh
				.vertex_components
				.iter()
				.find(|c| c.semantic == VertexSemantics::Normal)
				.unwrap()
				.format,
			"vec2u16"
		);
		// Every stored u16 coordinate in compact mode keeps its low 6 bits zeroed and stays within 0.25 degrees.
		let raw_normals = compact_mesh
			.stream_bytes(&compact_mesh.primitives[0], &compact_payload, Streams::Vertices(VertexSemantics::Normal), 0)
			.unwrap();
		for chunk in raw_normals.as_chunks::<2>().0 {
			assert_eq!(u16::from_le_bytes(*chunk) & 0x3F, 0);
		}
		for (exact, compact) in full_mesh
			.normals(&full_mesh.primitives[0], &full_payload, 0)
			.unwrap()
			.zip(compact_mesh.normals(&compact_mesh.primitives[0], &compact_payload, 0).unwrap())
		{
			let dot = (exact[0] * compact[0] + exact[1] * compact[1] + exact[2] * compact[2]).clamp(-1.0, 1.0);
			assert!(dot.acos().to_degrees() < 0.25, "compact normal drifted by {}°", dot.acos().to_degrees());
		}
	}

	#[test]
	#[should_panic(expected = "tile size")]
	fn terrain_layout_rejects_zero_tile_size() {
		let _ = TerrainLayout::new([17, 17], 0);
	}

	#[test]
	#[should_panic(expected = "too small")]
	fn terrain_layout_rejects_degenerate_extent() {
		let _ = TerrainLayout::new([1, 17], 4);
	}
}
