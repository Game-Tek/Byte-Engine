//! Direct meshlet-packed mesh builder for terrain nodes.
//!
//! A terrain node is a regular 2D heightfield grid plus a perimeter skirt, so building its meshlets directly skips
//! vertex-cache reordering, general-purpose meshlet clustering, seam welding, and mesh simplification. Interior 7×7-quad
//! meshlets repeat one local triangle layout and step through vertices in serpentine spatial tile order, which
//! compresses both index and vertex streams to a fraction of their generic-mesh size.

use exr::prelude::f16;
use math::{AABB, Point};

use super::{HeightField, NodeMeasure, NodeSpan, TerrainLayout, TerrainSpace};
use crate::{
	Link, StreamDescription,
	processing::processors::mesh::{MeshPrecision, NormalPrecision, ProcessedMesh},
	resources::{
		ModelSpace,
		geometry::{
			mesh::{MeshModel, Primitive, PrimitiveLod},
			streams::{
				IndexDistances, MESHLET_RECORD_SIZE, MeshletRecord, OCTAHEDRAL_NORMAL_SIZE, POSITION_SIZE,
				encode_octahedral_normal,
			},
		},
		geometry::terrain::TerrainNodeKey,
		shading::material::VariantModel,
	},
	types::{IndexStreamTypes, Stream, Streams, VertexComponent, VertexSemantics},
};

/// Quads along each side of one surface meshlet: 8×8 = 64 vertices (`MESHLET_MAX_VERTICES`) and 98 triangles (≤ 124).
const SURFACE_MESHLET_QUADS: u32 = 7;
/// Consecutive perimeter quads per skirt meshlet: 32 edge pairs = 64 vertices and 62 triangles (≤ 124).
const SKIRT_MESHLET_QUADS: usize = 31;

/// Low bits zeroed on each `u16` octahedral normal coordinate in [`TerrainNormalPrecision::Compact`].
///
/// Keeping 10 significant bits (`step = 64`, max error ~0.23°, typical ~0.08°) strips sub-millimeter float32 heightmap
/// slope jitter from the low byte so `meshopt`'s vertex codec compresses the `Normal` stream sharply while keeping the
/// exact same `vec2u16` wire format that GPU shaders already decode.
const COMPACT_OCTAHEDRAL_SHIFT: u32 = 6;
const COMPACT_OCTAHEDRAL_STEP: u32 = 1 << COMPACT_OCTAHEDRAL_SHIFT;
const COMPACT_OCTAHEDRAL_MAX: u32 = 1023 << COMPACT_OCTAHEDRAL_SHIFT;

/// Maps local quad-grid corner `(lc, lr)` inside a `vc`-wide meshlet to its serpentine (boustrophedon) local vertex
/// index: even rows run left-to-right and odd rows run right-to-left, eliminating the backward X jump at every row wrap
/// so `Position`, `Normal`, and `UV` delta-compress better.
const fn serpentine_vertex(lr: u32, lc: u32, vc: u32) -> u8 {
	let step_c = if (lr & 1) == 0 { lc } else { vc - 1 - lc };
	(lr * vc + step_c) as u8
}

/// Precomputed local triangle indices for every full 7×7-quad surface meshlet (98 clockwise +Y triangles).
const SURFACE_7X7_TRIS: [u8; (SURFACE_MESHLET_QUADS * SURFACE_MESHLET_QUADS * 6) as usize] = {
	let vc = SURFACE_MESHLET_QUADS + 1;
	let mut tris = [0u8; (SURFACE_MESHLET_QUADS * SURFACE_MESHLET_QUADS * 6) as usize];
	let mut out = 0;
	let mut lr = 0;
	while lr < SURFACE_MESHLET_QUADS {
		let mut lc = 0;
		while lc < SURFACE_MESHLET_QUADS {
			let a = serpentine_vertex(lr, lc, vc);
			let b = serpentine_vertex(lr, lc + 1, vc);
			let d = serpentine_vertex(lr + 1, lc, vc);
			let c = serpentine_vertex(lr + 1, lc + 1, vc);
			tris[out] = a;
			tris[out + 1] = b;
			tris[out + 2] = c;
			tris[out + 3] = a;
			tris[out + 4] = c;
			tris[out + 5] = d;
			out += 6;
			lc += 1;
		}
		lr += 1;
	}
	tris
};

/// Precomputed local triangle indices for every full 31-quad skirt meshlet (62 outward-facing clockwise triangles).
const SKIRT_31_TRIS: [u8; SKIRT_MESHLET_QUADS * 6] = {
	let mut tris = [0u8; SKIRT_MESHLET_QUADS * 6];
	let mut quad = 0;
	while quad < SKIRT_MESHLET_QUADS {
		let top = (quad * 2) as u8;
		let bottom = top + 1;
		let next = top + 2;
		let out = quad * 6;
		tris[out] = top;
		tris[out + 1] = next + 1;
		tris[out + 2] = next;
		tris[out + 3] = top;
		tris[out + 4] = bottom;
		tris[out + 5] = next + 1;
		quad += 1;
	}
	tris
};

/// The `TerrainNormalPrecision` enum chooses how a baked terrain node stores its vertex normals.
///
/// Both [`Self::Octahedral`] and [`Self::Compact`] emit the standard `vec2u16` octahedral stream format, so renderers
/// and GPU shaders decode them identically without any format or shader changes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Deserialize, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum TerrainNormalPrecision {
	/// Two 16-bit octahedral integers (`vec2u16`), turning a normal by less than 0.01°.
	#[default]
	Octahedral,
	/// Two 16-bit octahedral integers (`vec2u16`) rounded to 10-bit multiples of 64 (~0.23° max error, ~0.08° typical).
	///
	/// Float32 height maps carry fine slope jitter that fills the low 6 bits of a 16-bit octahedral normal with noise
	/// that vertex compression cannot predict. Rounding each `u16` to a multiple of 64 zeroes those 6 bits across every
	/// vertex so `meshopt`'s vertex codec compresses terrain normals dramatically smaller while staying wire-compatible
	/// with the existing `vec2u16` octahedral shader decoder.
	Compact,
	/// Three 32-bit floats (`vec3f`), unquantized.
	Full,
}

impl TerrainNormalPrecision {
	const fn format(self) -> &'static str {
		match self {
			Self::Octahedral | Self::Compact => "vec2u16",
			Self::Full => "vec3f",
		}
	}

	const fn stride(self) -> usize {
		match self {
			Self::Octahedral | Self::Compact => OCTAHEDRAL_NORMAL_SIZE,
			Self::Full => size_of::<[f32; 3]>(),
		}
	}
}

/// The `UvPrecision` enum chooses how a baked terrain node stores its texture coordinates.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Deserialize, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum UvPrecision {
	/// Two 16-bit floats (`vec2f16`), matching what the visibility pipeline uploads to the GPU.
	#[default]
	Half,
	/// Two 32-bit floats (`vec2f`), for renderers or tools that need full UV precision across large maps.
	Full,
}

impl UvPrecision {
	/// Returns the vertex-component format name stored in [`MeshModel::vertex_components`].
	pub(crate) const fn format(self) -> &'static str {
		match self {
			Self::Half => "vec2f16",
			Self::Full => "vec2f",
		}
	}

	/// Returns the byte stride of one encoded UV.
	const fn stride(self) -> usize {
		match self {
			Self::Half => 4,
			Self::Full => 8,
		}
	}
}

/// The `TerrainPrecision` struct lets a terrain asset trade stored node size for position, normal, and UV precision.
///
/// The defaults match what the visibility pipeline uploads (`position_step = 0.0005`, octahedral normals, half-float
/// UVs). Large terrains can raise `position_step` (e.g. `0.004` for ~4 mm precision) and set `normals: "compact"` to
/// cut stored disk space substantially with no visible change.
#[derive(Clone, Copy, Debug, PartialEq, serde::Deserialize, serde::Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct TerrainPrecision {
	/// The largest distance between neighboring positions a coordinate can take, in meters. Above zero.
	pub position_step: f32,
	/// How node meshes store their normals.
	pub normals: TerrainNormalPrecision,
	/// How node meshes store their UVs.
	pub uvs: UvPrecision,
}

impl Default for TerrainPrecision {
	fn default() -> Self {
		Self {
			position_step: MeshPrecision::default().position_step,
			normals: TerrainNormalPrecision::Octahedral,
			uvs: UvPrecision::Half,
		}
	}
}

impl TerrainPrecision {
	/// Returns one shared power-of-two quantization step for every node of a terrain, so neighboring nodes always round
	/// shared edge vertices to identical coordinates.
	pub fn position_step_for_terrain(&self, space: TerrainSpace, lowest: f32, highest: f32) -> f32 {
		let [width, height] = space.extent;
		let half_x = space.x(width - 1).abs().max(space.x(0).abs());
		let half_z = space.z(0).abs().max(space.z(height - 1).abs());
		let extent = (half_x * 2.0).max(half_z * 2.0).max((highest - lowest).max(0.0));
		let largest = half_x.max(half_z).max(lowest.abs()).max(highest.abs());
		MeshPrecision {
			position_step: self.position_step,
			normals: match self.normals {
				TerrainNormalPrecision::Full => NormalPrecision::Full,
				TerrainNormalPrecision::Octahedral | TerrainNormalPrecision::Compact => NormalPrecision::Octahedral,
			},
		}
		.step(extent, largest)
	}
}

/// The `TerrainNodeBuild` struct holds the metadata of one built terrain node mesh while its uncompressed payload lives
/// in [`TerrainNodeScratch::payload`], letting a worker compress straight out of reusable scratch without copying.
pub struct TerrainNodeBuild {
	pub mesh: MeshModel,
	pub stream_descriptions: Vec<StreamDescription>,
}

/// The `TerrainNodeScratch` struct holds reusable per-worker staging buffers for building terrain node meshes without
/// per-node heap allocations.
///
/// Create one per worker thread with [`Self::new`] and pass it to [`Self::build_node`] for every node that thread
/// processes.
#[derive(Default)]
pub struct TerrainNodeScratch {
	/// Per-vertex-column precomputed X coordinates and U values for the current node (`<= 129` entries).
	col_x: Vec<f32>,
	col_qx: Vec<i32>,
	col_u_f32: Vec<f32>,
	col_u_f16: Vec<[u8; 2]>,
	/// Per-vertex-row precomputed Z coordinates and V values for the current node (`<= 129` entries).
	row_z: Vec<f32>,
	row_qz: Vec<i32>,
	row_v_f32: Vec<f32>,
	row_v_f16: Vec<[u8; 2]>,
	/// Maps `grid_row * width + grid_col` to emitted surface vertex index, or `u32::MAX` before first visit.
	grid_to_vertex: Vec<u32>,
	/// Perimeter grid coordinates `(grid_col, grid_row, sample_col, sample_row)` for the current node's skirt.
	skirt_edge: Vec<[u32; 4]>,
	/// Quantized model-space positions of the current primitive, for bounding sphere and meshlet bounds.
	positions: Vec<[f32; 3]>,
	/// Global vertex indices referenced by each meshlet of the current primitive, concatenated.
	meshlet_vertices: Vec<u32>,
	/// `[vertex_count, triangle_count]` of each meshlet of the current primitive before bounds finalize.
	pending_meshlets: Vec<[u8; 2]>,
	pos_bytes: Vec<u8>,
	norm_bytes: Vec<u8>,
	uv_bytes: Vec<u8>,
	vidx_bytes: Vec<u8>,
	mtri_bytes: Vec<u8>,
	mlet_bytes: Vec<u8>,
	/// Contiguous uncompressed payload for the last built node; read through [`Self::payload`].
	payload: Vec<u8>,
}

/// The `TerrainNodeContext` struct bundles the immutable per-terrain parameters shared by every node build.
#[derive(Clone, Copy)]
pub struct TerrainNodeContext<'a> {
	pub field: &'a HeightField<'a>,
	pub layout: &'a TerrainLayout,
	pub space: TerrainSpace,
	pub precision: TerrainPrecision,
	pub position_step: f32,
	pub material: &'a Link<VariantModel>,
}

impl TerrainNodeScratch {
	/// Creates empty reusable scratch storage.
	pub fn new() -> Self {
		Self::default()
	}

	/// Returns the uncompressed stream payload produced by the most recent [`Self::build_node`] call.
	pub fn payload(&self) -> &[u8] {
		&self.payload
	}

	/// Builds `key`'s mesh directly into this scratch storage and returns its metadata and stream descriptions.
	///
	/// Read the uncompressed payload through [`Self::payload`], or call [`Self::build_processed_mesh`] when an owned
	/// [`ProcessedMesh`] is needed.
	pub fn build_node(
		&mut self,
		context: &TerrainNodeContext<'_>,
		key: TerrainNodeKey,
		measure: NodeMeasure,
		skirt_depth: f32,
	) -> TerrainNodeBuild {
		self.clear_streams();
		let span = context.layout.span(key);
		let flat = is_flat_tile(context.field, span, measure);
		self.reserve_for_node(span, flat, context.precision);
		self.prepare_axis_tables(context, span, flat);

		let surface = self.build_surface(context, span, flat);
		let skirt = self.build_skirt(context, span, flat, skirt_depth);
		let (streams, stream_descriptions) = self.pack_payload(context.precision);

		let vertex_components = vec![
			VertexComponent::canonical(VertexSemantics::Position),
			VertexComponent {
				semantic: VertexSemantics::Normal,
				format: context.precision.normals.format().to_string(),
				channel: 0,
			},
			VertexComponent {
				semantic: VertexSemantics::UV,
				format: context.precision.uvs.format().to_string(),
				channel: 0,
			},
		];

		TerrainNodeBuild {
			mesh: MeshModel {
				skeleton: None,
				skins: Vec::new(),
				vertex_components,
				position_step: context.position_step,
				streams,
				materials: vec![context.material.clone()],
				primitives: vec![surface, skirt],
			},
			stream_descriptions,
		}
	}

	/// Builds `key`'s mesh and clones its payload into an owned [`ProcessedMesh`].
	pub fn build_processed_mesh(
		&mut self,
		context: &TerrainNodeContext<'_>,
		key: TerrainNodeKey,
		measure: NodeMeasure,
		skirt_depth: f32,
	) -> ProcessedMesh {
		let built = self.build_node(context, key, measure, skirt_depth);
		ProcessedMesh {
			mesh: built.mesh,
			stream_descriptions: built.stream_descriptions,
			buffer: self.payload.as_slice().into(),
		}
	}

	fn clear_streams(&mut self) {
		self.pos_bytes.clear();
		self.norm_bytes.clear();
		self.uv_bytes.clear();
		self.vidx_bytes.clear();
		self.mtri_bytes.clear();
		self.mlet_bytes.clear();
		self.payload.clear();
	}

	/// Pre-reserves stream storage on the first large node so subsequent appends never reallocate mid-node.
	fn reserve_for_node(&mut self, span: NodeSpan, flat: bool, precision: TerrainPrecision) {
		if flat {
			return;
		}
		let [width, height] = span.vertex_counts();
		let surface_verts = (width * height) as usize;
		let skirt_corners = ((width - 1 + height - 1) * 2) as usize;
		let total_verts = surface_verts + skirt_corners * 2;
		let meshlets_x = (width - 1).div_ceil(SURFACE_MESHLET_QUADS) as usize;
		let meshlets_z = (height - 1).div_ceil(SURFACE_MESHLET_QUADS) as usize;
		let surface_meshlets = meshlets_x * meshlets_z;
		let skirt_meshlets = skirt_corners.div_ceil(SKIRT_MESHLET_QUADS);
		let total_meshlets = surface_meshlets + skirt_meshlets;
		let total_tris = ((width - 1) * (height - 1) * 2) as usize + skirt_corners * 2;

		self.pos_bytes.reserve(total_verts * POSITION_SIZE);
		self.norm_bytes.reserve(total_verts * precision.normals.stride());
		self.uv_bytes.reserve(total_verts * precision.uvs.stride());
		self.vidx_bytes.reserve(total_meshlets * 64 * size_of::<u16>());
		self.mtri_bytes.reserve(total_tris * 3);
		self.mlet_bytes.reserve(total_meshlets * MESHLET_RECORD_SIZE);
		self.positions.reserve(surface_verts);
		self.meshlet_vertices.reserve(surface_meshlets * 64);
		self.pending_meshlets.reserve(surface_meshlets);
	}

	fn clear_primitive(&mut self) {
		self.positions.clear();
		self.meshlet_vertices.clear();
		self.pending_meshlets.clear();
	}

	/// Precomputes quantized X/Z coordinates and encoded U/V coordinates once per grid column/row (at most 129 entries
	/// each instead of once per vertex).
	fn prepare_axis_tables(&mut self, context: &TerrainNodeContext<'_>, span: NodeSpan, flat: bool) {
		self.col_x.clear();
		self.col_qx.clear();
		self.col_u_f32.clear();
		self.col_u_f16.clear();
		self.row_z.clear();
		self.row_qz.clear();
		self.row_v_f32.clear();
		self.row_v_f16.clear();

		let [map_w, map_h] = context.field.extent();
		let inv_w = 1.0 / (map_w - 1) as f32;
		let inv_h = 1.0 / (map_h - 1) as f32;
		let step = context.position_step;
		let inv_step = 1.0 / f64::from(step);
		let half_uv = context.precision.uvs == UvPrecision::Half;

		let mut push_col = |sample_col: u32| {
			let qx = (f64::from(context.space.x(sample_col)) * inv_step).round() as i32;
			self.col_qx.push(qx);
			self.col_x.push(qx as f32 * step);
			let u = sample_col as f32 * inv_w;
			if half_uv {
				self.col_u_f16.push(f16::from_f32(u).to_le_bytes());
			} else {
				self.col_u_f32.push(u);
			}
		};
		let mut push_row = |sample_row: u32| {
			let qz = (f64::from(context.space.z(sample_row)) * inv_step).round() as i32;
			self.row_qz.push(qz);
			self.row_z.push(qz as f32 * step);
			let v = sample_row as f32 * inv_h;
			if half_uv {
				self.row_v_f16.push(f16::from_f32(v).to_le_bytes());
			} else {
				self.row_v_f32.push(v);
			}
		};

		if flat {
			push_col(span.columns[0]);
			push_col(span.columns[1]);
			push_row(span.rows[0]);
			push_row(span.rows[1]);
		} else {
			let [width, height] = span.vertex_counts();
			for gc in 0..width {
				push_col(span.vertex_column(gc));
			}
			for gr in 0..height {
				push_row(span.vertex_row(gr));
			}
		}
	}

	/// Emits the surface primitive as serpentine 7×7-quad meshlets (or one 1×1 quad when `flat`).
	fn build_surface(&mut self, context: &TerrainNodeContext<'_>, span: NodeSpan, flat: bool) -> Primitive {
		let offsets = self.stream_offsets();
		self.clear_primitive();
		let inv_step = 1.0 / f64::from(context.position_step);
		let inv_2step_spacing = 1.0 / ((2 * span.step) as f32 * context.space.spacing);

		if flat {
			let cols = [(0usize, span.columns[0]), (1usize, span.columns[1])];
			let rows = [(0usize, span.rows[0]), (1usize, span.rows[1])];
			let mut distances = IndexDistances::new(0);
			for &(gr, sample_row) in &rows {
				for &(gc, sample_col) in &cols {
					let vertex = self.push_vertex(
						context,
						inv_step,
						inv_2step_spacing,
						span.step,
						gc,
						gr,
						sample_col,
						sample_row,
						0.0,
					);
					self.meshlet_vertices.push(vertex);
					self.vidx_bytes
						.extend_from_slice(&distances.encode(vertex as u16).to_le_bytes());
				}
			}
			// Clockwise +Y triangles: a b c and a c d where 0=a, 1=b, 2=d, 3=c.
			self.mtri_bytes.extend_from_slice(&[0, 1, 3, 0, 3, 2]);
			self.pending_meshlets.push([4, 2]);
		} else {
			let [width, height] = span.vertex_counts();
			let vertex_count = (width * height) as usize;
			self.grid_to_vertex.clear();
			self.grid_to_vertex.resize(vertex_count, u32::MAX);

			let mut distances = IndexDistances::new(0);
			let quad_rows = height - 1;
			let quad_cols = width - 1;
			let mut tile_row = 0;
			while tile_row < quad_rows {
				let qr = (quad_rows - tile_row).min(SURFACE_MESHLET_QUADS);
				let vr = qr + 1;
				let mut tile_col = 0;
				while tile_col < quad_cols {
					let qc = (quad_cols - tile_col).min(SURFACE_MESHLET_QUADS);
					let vc = qc + 1;
					for lr in 0..vr {
						let gr = tile_row + lr;
						let sample_row = span.vertex_row(gr);
						let row_base = (gr * width) as usize;
						let reverse = (lr & 1) != 0;
						for step_c in 0..vc {
							let lc = if reverse { vc - 1 - step_c } else { step_c };
							let gc = tile_col + lc;
							let grid_index = row_base + gc as usize;
							let vertex = match self.grid_to_vertex[grid_index] {
								u32::MAX => {
									let sample_col = span.vertex_column(gc);
									let v = self.push_vertex(
										context,
										inv_step,
										inv_2step_spacing,
										span.step,
										gc as usize,
										gr as usize,
										sample_col,
										sample_row,
										0.0,
									);
									self.grid_to_vertex[grid_index] = v;
									v
								}
								existing => existing,
							};
							self.meshlet_vertices.push(vertex);
							self.vidx_bytes
								.extend_from_slice(&distances.encode(vertex as u16).to_le_bytes());
						}
					}
					if qc == SURFACE_MESHLET_QUADS && qr == SURFACE_MESHLET_QUADS {
						self.mtri_bytes.extend_from_slice(&SURFACE_7X7_TRIS);
					} else {
						for lr in 0..qr {
							for lc in 0..qc {
								let a = serpentine_vertex(lr, lc, vc);
								let b = serpentine_vertex(lr, lc + 1, vc);
								let d = serpentine_vertex(lr + 1, lc, vc);
								let c = serpentine_vertex(lr + 1, lc + 1, vc);
								// Clockwise +Y triangles: a b c and a c d.
								self.mtri_bytes.extend_from_slice(&[a, b, c, a, c, d]);
							}
						}
					}
					self.pending_meshlets.push([(vc * vr) as u8, (qc * qr * 2) as u8]);
					tile_col += qc;
				}
				tile_row += qr;
			}
		}

		self.finish_primitive(context.precision, offsets)
	}

	/// Emits the outward-facing perimeter skirt primitive in 31-quad meshlets, copying already-encoded edge normals and
	/// UVs directly from the surface primitive on non-flat tiles.
	fn build_skirt(&mut self, context: &TerrainNodeContext<'_>, span: NodeSpan, flat: bool, skirt_depth: f32) -> Primitive {
		let offsets = self.stream_offsets();
		self.clear_primitive();
		self.skirt_edge.clear();
		let inv_step = 1.0 / f64::from(context.position_step);

		if flat {
			let inv_2step_spacing = 1.0 / ((2 * span.step) as f32 * context.space.spacing);
			let [c0, c1] = span.columns;
			let [r0, r1] = span.rows;
			self.skirt_edge
				.extend_from_slice(&[[0, 0, c0, r0], [1, 0, c1, r0], [1, 1, c1, r1], [0, 1, c0, r1]]);
			for index in 0..self.skirt_edge.len() {
				let [gc, gr, col, row] = self.skirt_edge[index];
				self.push_vertex(
					context,
					inv_step,
					inv_2step_spacing,
					span.step,
					gc as usize,
					gr as usize,
					col,
					row,
					0.0,
				);
				self.push_vertex(
					context,
					inv_step,
					inv_2step_spacing,
					span.step,
					gc as usize,
					gr as usize,
					col,
					row,
					skirt_depth,
				);
			}
		} else {
			let [width, height] = span.vertex_counts();
			let (last_col, last_row) = (width - 1, height - 1);
			// Clockwise perimeter seen from above: top left->right, right down, bottom right->left, left up.
			for col in 0..last_col {
				self.skirt_edge
					.push([col, 0, span.vertex_column(col), span.vertex_row(0)]);
			}
			for row in 0..last_row {
				self.skirt_edge
					.push([last_col, row, span.vertex_column(last_col), span.vertex_row(row)]);
			}
			for col in (1..=last_col).rev() {
				self.skirt_edge
					.push([col, last_row, span.vertex_column(col), span.vertex_row(last_row)]);
			}
			for row in (1..=last_row).rev() {
				self.skirt_edge
					.push([0, row, span.vertex_column(0), span.vertex_row(row)]);
			}

			// Surface edge vertices start at offset 0 of each stream, so every skirt pair reuses its edge vertex's
			// exact encoded position, normal, and UV without recomputing central differences or octahedral encoding.
			let norm_stride = context.precision.normals.stride();
			let uv_stride = context.precision.uvs.stride();
			let pos_step = context.position_step;
			for index in 0..self.skirt_edge.len() {
				let [gc, gr, col, row] = self.skirt_edge[index];
				let sv = self.grid_to_vertex[(gr * width + gc) as usize] as usize;
				let pos_start = sv * POSITION_SIZE;
				let norm_start = sv * norm_stride;
				let uv_start = sv * uv_stride;

				let mut top_pos = [0u8; POSITION_SIZE];
				top_pos.copy_from_slice(&self.pos_bytes[pos_start..pos_start + POSITION_SIZE]);
				let qy_top = i32::from_le_bytes([top_pos[4], top_pos[5], top_pos[6], top_pos[7]]);
				let qy_bot = (f64::from(context.field.at(col, row) - skirt_depth) * inv_step).round() as i32;
				let mut bot_pos = top_pos;
				bot_pos[4..8].copy_from_slice(&qy_bot.to_le_bytes());

				self.pos_bytes.extend_from_slice(&top_pos);
				self.pos_bytes.extend_from_slice(&bot_pos);
				self.positions
					.push([self.col_x[gc as usize], qy_top as f32 * pos_step, self.row_z[gr as usize]]);
				self.positions
					.push([self.col_x[gc as usize], qy_bot as f32 * pos_step, self.row_z[gr as usize]]);

				self.norm_bytes.extend_from_within(norm_start..norm_start + norm_stride);
				self.norm_bytes.extend_from_within(norm_start..norm_start + norm_stride);
				self.uv_bytes.extend_from_within(uv_start..uv_start + uv_stride);
				self.uv_bytes.extend_from_within(uv_start..uv_start + uv_stride);
			}
		}

		let corners = self.skirt_edge.len();
		let mut distances = IndexDistances::new(0);
		if corners <= SKIRT_MESHLET_QUADS {
			// Entire perimeter fits one meshlet without duplicating corner 0.
			for vertex in 0..(corners * 2) as u32 {
				self.meshlet_vertices.push(vertex);
				self.vidx_bytes
					.extend_from_slice(&distances.encode(vertex as u16).to_le_bytes());
			}
			for corner in 0..corners {
				let top = (corner * 2) as u8;
				let bottom = top + 1;
				let next = (((corner + 1) % corners) * 2) as u8;
				// Clockwise outward-facing triangles: top next+1 next, top bottom next+1.
				self.mtri_bytes
					.extend_from_slice(&[top, next + 1, next, top, bottom, next + 1]);
			}
			self.pending_meshlets.push([(corners * 2) as u8, (corners * 2) as u8]);
		} else {
			let mut q_start = 0;
			while q_start < corners {
				let q_count = (corners - q_start).min(SKIRT_MESHLET_QUADS);
				for offset in 0..=q_count {
					let corner = (q_start + offset) % corners;
					let top = (corner * 2) as u32;
					let bottom = top + 1;
					self.meshlet_vertices.push(top);
					self.meshlet_vertices.push(bottom);
					self.vidx_bytes
						.extend_from_slice(&distances.encode(top as u16).to_le_bytes());
					self.vidx_bytes
						.extend_from_slice(&distances.encode(bottom as u16).to_le_bytes());
				}
				if q_count == SKIRT_MESHLET_QUADS {
					self.mtri_bytes.extend_from_slice(&SKIRT_31_TRIS);
				} else {
					for quad in 0..q_count {
						let top = (quad * 2) as u8;
						let bottom = top + 1;
						let next = top + 2;
						self.mtri_bytes
							.extend_from_slice(&[top, next + 1, next, top, bottom, next + 1]);
					}
				}
				self.pending_meshlets.push([((q_count + 1) * 2) as u8, (q_count * 2) as u8]);
				q_start += q_count;
			}
		}

		self.finish_primitive(context.precision, offsets)
	}

	/// Quantizes and appends one vertex at grid cell `(gc, gr)` / sample `(column, row)` dropped by `drop` meters,
	/// returning its primitive-local index.
	#[expect(clippy::too_many_arguments, reason = "hot per-vertex helper taking precomputed grid/sample indices")]
	fn push_vertex(
		&mut self,
		context: &TerrainNodeContext<'_>,
		inv_step: f64,
		inv_2step_spacing: f32,
		step: u32,
		gc: usize,
		gr: usize,
		column: u32,
		row: u32,
		drop: f32,
	) -> u32 {
		let index = self.positions.len() as u32;
		let field = context.field;
		let [width, height] = field.extent();
		let pos_step = context.position_step;

		let qx = self.col_qx[gc];
		let qy = (f64::from(field.at(column, row) - drop) * inv_step).round() as i32;
		let qz = self.row_qz[gr];
		let mut pos_chunk = [0u8; POSITION_SIZE];
		pos_chunk[0..4].copy_from_slice(&qx.to_le_bytes());
		pos_chunk[4..8].copy_from_slice(&qy.to_le_bytes());
		pos_chunk[8..12].copy_from_slice(&qz.to_le_bytes());
		self.pos_bytes.extend_from_slice(&pos_chunk);
		self.positions.push([self.col_x[gc], qy as f32 * pos_step, self.row_z[gr]]);

		let dx = if column >= step && column + step < width {
			(field.at(column + step, row) - field.at(column - step, row)) * inv_2step_spacing
		} else {
			let (left, right) = (column.saturating_sub(step), (column + step).min(width - 1));
			(field.at(right, row) - field.at(left, row)) / ((right - left) as f32 * context.space.spacing)
		};
		// Rows run toward -Z, so the upper row lies farther along +Z.
		let dz = if row >= step && row + step < height {
			(field.at(column, row - step) - field.at(column, row + step)) * inv_2step_spacing
		} else {
			let (up, down) = (row.saturating_sub(step), (row + step).min(height - 1));
			(field.at(column, up) - field.at(column, down)) / ((down - up) as f32 * context.space.spacing)
		};
		let normal = normalize([-dx, 1.0, -dz]);
		match context.precision.normals {
			TerrainNormalPrecision::Octahedral => {
				let [ox, oy] = encode_octahedral_normal(normal);
				let mut norm_chunk = [0u8; OCTAHEDRAL_NORMAL_SIZE];
				norm_chunk[0..2].copy_from_slice(&ox.to_le_bytes());
				norm_chunk[2..4].copy_from_slice(&oy.to_le_bytes());
				self.norm_bytes.extend_from_slice(&norm_chunk);
			}
			TerrainNormalPrecision::Compact => {
				let [ox, oy] = quantize_compact_octahedral(encode_octahedral_normal(normal));
				let mut norm_chunk = [0u8; OCTAHEDRAL_NORMAL_SIZE];
				norm_chunk[0..2].copy_from_slice(&ox.to_le_bytes());
				norm_chunk[2..4].copy_from_slice(&oy.to_le_bytes());
				self.norm_bytes.extend_from_slice(&norm_chunk);
			}
			TerrainNormalPrecision::Full => {
				self.norm_bytes
					.extend_from_slice(normal.map(f32::to_le_bytes).as_flattened());
			}
		}

		match context.precision.uvs {
			UvPrecision::Half => {
				let u = self.col_u_f16[gc];
				let v = self.row_v_f16[gr];
				self.uv_bytes.extend_from_slice(&[u[0], u[1], v[0], v[1]]);
			}
			UvPrecision::Full => {
				self.uv_bytes.extend_from_slice(&self.col_u_f32[gc].to_le_bytes());
				self.uv_bytes.extend_from_slice(&self.row_v_f32[gr].to_le_bytes());
			}
		}

		index
	}

	/// Computes AABB, bounding sphere, and `MeshletRecord` bounds for the current primitive from its quantized positions.
	fn finish_primitive(&mut self, precision: TerrainPrecision, start: [usize; 6]) -> Primitive {
		let first = self.positions[0];
		let (mut low, mut high) = (first, first);
		for &pos in &self.positions[1..] {
			if pos[0] < low[0] {
				low[0] = pos[0];
			}
			if pos[1] < low[1] {
				low[1] = pos[1];
			}
			if pos[2] < low[2] {
				low[2] = pos[2];
			}
			if pos[0] > high[0] {
				high[0] = pos[0];
			}
			if pos[1] > high[1] {
				high[1] = pos[1];
			}
			if pos[2] > high[2] {
				high[2] = pos[2];
			}
		}
		let bounds = AABB::new(Point::from_array(low), Point::from_array(high));
		let center = bounds.center().to_array();
		let mut radius_sq = 0.0f32;
		for &pos in &self.positions {
			let dx = pos[0] - center[0];
			let dy = pos[1] - center[1];
			let dz = pos[2] - center[2];
			let d2 = dx * dx + dy * dy + dz * dz;
			if d2 > radius_sq {
				radius_sq = d2;
			}
		}
		let bounding_sphere = [center[0], center[1], center[2], radius_sq.sqrt()];

		let mut vertices = self.meshlet_vertices.as_slice();
		let mut triangles = &self.mtri_bytes[start[4]..];
		let corners = (low, high);
		for &[v_count, t_count] in &self.pending_meshlets {
			let (m_verts, rest_v) = vertices.split_at(v_count as usize);
			vertices = rest_v;
			let (m_tris, rest_t) = triangles.split_at(t_count as usize * 3);
			triangles = rest_t;
			let (m_center, cone) = compute_terrain_meshlet_bounds(&self.positions, m_verts, m_tris);
			let record = MeshletRecord::new(
				[v_count, t_count],
				m_verts.iter().map(|&vertex| self.positions[vertex as usize]),
				m_center,
				cone,
				corners,
			);
			self.mlet_bytes.extend_from_slice(&record.to_bytes());
		}

		let normal_stride = precision.normals.stride();
		let uv_stride = precision.uvs.stride();
		let streams = vec![
			Stream {
				offset: start[0],
				size: self.pos_bytes.len() - start[0],
				stream_type: Streams::Vertices(VertexSemantics::Position),
				level: 0,
				stride: POSITION_SIZE,
			},
			Stream {
				offset: start[1],
				size: self.norm_bytes.len() - start[1],
				stream_type: Streams::Vertices(VertexSemantics::Normal),
				level: 0,
				stride: normal_stride,
			},
			Stream {
				offset: start[2],
				size: self.uv_bytes.len() - start[2],
				stream_type: Streams::Vertices(VertexSemantics::UV),
				level: 0,
				stride: uv_stride,
			},
			Stream {
				offset: start[3],
				size: self.vidx_bytes.len() - start[3],
				stream_type: Streams::Indices(IndexStreamTypes::VertexIndices),
				level: 0,
				stride: size_of::<u16>(),
			},
			Stream {
				offset: start[4],
				size: self.mtri_bytes.len() - start[4],
				stream_type: Streams::Indices(IndexStreamTypes::MeshletTriangles),
				level: 0,
				stride: size_of::<u8>(),
			},
			Stream {
				offset: start[5],
				size: self.mlet_bytes.len() - start[5],
				stream_type: Streams::Meshlets,
				level: 0,
				stride: MESHLET_RECORD_SIZE,
			},
		];

		let vertex_count = self.positions.len() as u32;
		let meshlet_count = self.pending_meshlets.len() as u32;
		Primitive {
			material: 0,
			transform_node: None,
			skin: None,
			streams,
			bounding_box: bounds,
			bounding_sphere,
			vertex_count,
			lods: vec![PrimitiveLod {
				meshlet_count,
				vertex_count,
				error: 0.0,
				authored: true,
			}],
			replaced_at: None,
			caster_radius: None,
		}
	}

	fn stream_offsets(&self) -> [usize; 6] {
		[
			self.pos_bytes.len(),
			self.norm_bytes.len(),
			self.uv_bytes.len(),
			self.vidx_bytes.len(),
			self.mtri_bytes.len(),
			self.mlet_bytes.len(),
		]
	}

	/// Concatenates the six level-0 streams into `self.payload` and returns their metadata and compression descriptions.
	fn pack_payload(&mut self, precision: TerrainPrecision) -> (Vec<Stream>, Vec<StreamDescription>) {
		let normal_stride = precision.normals.stride();
		let uv_stride = precision.uvs.stride();
		let total_bytes = self.pos_bytes.len()
			+ self.norm_bytes.len()
			+ self.uv_bytes.len()
			+ self.vidx_bytes.len()
			+ self.mtri_bytes.len()
			+ self.mlet_bytes.len();
		self.payload.clear();
		self.payload.reserve(total_bytes);

		let entries: [(Streams, &'static str, usize, bool, &[u8]); 6] = [
			(
				Streams::Vertices(VertexSemantics::Position),
				"level[0].Vertex.Position",
				POSITION_SIZE,
				true,
				&self.pos_bytes,
			),
			(
				Streams::Vertices(VertexSemantics::Normal),
				"level[0].Vertex.Normal",
				normal_stride,
				true,
				&self.norm_bytes,
			),
			(
				Streams::Vertices(VertexSemantics::UV),
				"level[0].Vertex.UV",
				uv_stride,
				true,
				&self.uv_bytes,
			),
			(
				Streams::Indices(IndexStreamTypes::VertexIndices),
				"level[0].VertexIndices",
				size_of::<u16>(),
				false,
				&self.vidx_bytes,
			),
			(
				Streams::Indices(IndexStreamTypes::MeshletTriangles),
				"level[0].MeshletTriangles",
				size_of::<u8>(),
				false,
				&self.mtri_bytes,
			),
			(
				Streams::Meshlets,
				"level[0].Meshlets",
				MESHLET_RECORD_SIZE,
				true,
				&self.mlet_bytes,
			),
		];

		let mut streams = Vec::with_capacity(6);
		let mut descriptions = Vec::with_capacity(6);
		for (stream_type, name, stride, array_coded, bytes) in entries {
			let offset = self.payload.len();
			let size = bytes.len();
			self.payload.extend_from_slice(bytes);
			streams.push(Stream {
				offset,
				size,
				stream_type,
				level: 0,
				stride,
			});
			let desc = StreamDescription::new(name.to_string(), size, offset);
			descriptions.push(if array_coded { desc.with_element_size(stride) } else { desc });
		}
		(streams, descriptions)
	}
}

/// Rounds each 16-bit octahedral normal coordinate to the nearest 10-bit multiple of 64 (`0..=65472`).
///
/// Leaving the bottom 6 bits zero on every vertex lets `meshopt`'s bit-rotated XOR channel pack the 10 active bits
/// densely while the GPU shader decodes the exact same `vec2u16` octahedral format without any changes.
#[inline]
fn quantize_compact_octahedral(encoded: [u16; 2]) -> [u16; 2] {
	encoded.map(|value| {
		let rounded = ((u32::from(value) + (COMPACT_OCTAHEDRAL_STEP >> 1)) >> COMPACT_OCTAHEDRAL_SHIFT)
			<< COMPACT_OCTAHEDRAL_SHIFT;
		rounded.min(COMPACT_OCTAHEDRAL_MAX) as u16
	})
}

/// Returns whether every sample inside `span` and along its 1-ring normal neighborhood shares one exact height, so the
/// node collapses losslessly to a single 1×1 quad without changing any surface height or edge normal.
fn is_flat_tile(field: &HeightField<'_>, span: NodeSpan, measure: NodeMeasure) -> bool {
	if measure.lowest != measure.highest {
		return false;
	}
	let [width, height] = span.vertex_counts();
	if width <= 2 && height <= 2 {
		return false;
	}
	let h = measure.lowest;
	let [map_w, map_h] = field.extent();
	let left = span.columns[0].saturating_sub(span.step);
	let right = (span.columns[1] + span.step).min(map_w - 1);
	for row_idx in 0..height {
		let row = span.vertex_row(row_idx);
		if field.at(left, row) != h || field.at(right, row) != h {
			return false;
		}
	}
	let up = span.rows[0].saturating_sub(span.step);
	let down = (span.rows[1] + span.step).min(map_h - 1);
	for col_idx in 0..width {
		let col = span.vertex_column(col_idx);
		if field.at(col, up) != h || field.at(col, down) != h {
			return false;
		}
	}
	true
}

/// Computes a meshlet's bounding-sphere center (AABB midpoint of its vertices) and a conservative 8-bit backface
/// normal cone `(cone_axis_s8, cone_cutoff_s8)` directly without calling `meshopt_computeMeshletBounds`.
fn compute_terrain_meshlet_bounds(
	positions: &[[f32; 3]],
	meshlet_vertices: &[u32],
	meshlet_triangles: &[u8],
) -> ([f32; 3], ([i8; 3], i8)) {
	let first = positions[meshlet_vertices[0] as usize];
	let (mut low, mut high) = (first, first);
	for &vertex in &meshlet_vertices[1..] {
		let p = positions[vertex as usize];
		if p[0] < low[0] {
			low[0] = p[0];
		}
		if p[1] < low[1] {
			low[1] = p[1];
		}
		if p[2] < low[2] {
			low[2] = p[2];
		}
		if p[0] > high[0] {
			high[0] = p[0];
		}
		if p[1] > high[1] {
			high[1] = p[1];
		}
		if p[2] > high[2] {
			high[2] = p[2];
		}
	}
	let center = [
		(low[0] + high[0]) * 0.5,
		(low[1] + high[1]) * 0.5,
		(low[2] + high[2]) * 0.5,
	];

	// Accumulate unit face normals' AABB to find a tight cone axis, matching meshopt's cone-cutoff formula.
	let mut normals = [[0.0f32; 3]; 124];
	let mut n_count = 0usize;
	let (mut n_low, mut n_high) = ([f32::INFINITY; 3], [f32::NEG_INFINITY; 3]);
	for tri in meshlet_triangles.as_chunks::<3>().0 {
		let a = positions[meshlet_vertices[tri[0] as usize] as usize];
		let b = positions[meshlet_vertices[tri[1] as usize] as usize];
		let c = positions[meshlet_vertices[tri[2] as usize] as usize];
		let ux = b[0] - a[0];
		let uy = b[1] - a[1];
		let uz = b[2] - a[2];
		let vx = c[0] - a[0];
		let vy = c[1] - a[1];
		let vz = c[2] - a[2];
		let nx = uy * vz - uz * vy;
		let ny = uz * vx - ux * vz;
		let nz = ux * vy - uy * vx;
		let len_sq = nx * nx + ny * ny + nz * nz;
		if len_sq <= 0.0 {
			continue;
		}
		let inv_len = 1.0 / len_sq.sqrt();
		let n = [nx * inv_len, ny * inv_len, nz * inv_len];
		normals[n_count] = n;
		n_count += 1;
		if n[0] < n_low[0] {
			n_low[0] = n[0];
		}
		if n[1] < n_low[1] {
			n_low[1] = n[1];
		}
		if n[2] < n_low[2] {
			n_low[2] = n[2];
		}
		if n[0] > n_high[0] {
			n_high[0] = n[0];
		}
		if n[1] > n_high[1] {
			n_high[1] = n[1];
		}
		if n[2] > n_high[2] {
			n_high[2] = n[2];
		}
	}
	if n_count == 0 {
		return (center, ([0, 0, 0], 127));
	}
	let ax = n_low[0] + n_high[0];
	let ay = n_low[1] + n_high[1];
	let az = n_low[2] + n_high[2];
	let axis_len = (ax * ax + ay * ay + az * az).sqrt();
	if axis_len <= 0.0 {
		return (center, ([0, 0, 0], 127));
	}
	let axis = [ax / axis_len, ay / axis_len, az / axis_len];
	let mut min_dot = 1.0f32;
	for n in &normals[..n_count] {
		let dot = n[0] * axis[0] + n[1] * axis[1] + n[2] * axis[2];
		if dot < min_dot {
			min_dot = dot;
		}
	}
	// Normal cone wider than ~168 degrees: disable backface culling for this meshlet.
	if min_dot <= 0.1 {
		return (center, ([0, 0, 0], 127));
	}
	let cutoff = (1.0 - min_dot * min_dot).max(0.0).sqrt();
	let quantize_snorm8 = |value: f32| (value.clamp(-1.0, 1.0) * 127.0).round() as i8;
	let axis_s8 = [
		quantize_snorm8(axis[0]),
		quantize_snorm8(axis[1]),
		quantize_snorm8(axis[2]),
	];
	// Add the L1 quantization error of `axis_s8` and round up by 1 so culling stays conservative.
	let err = (f32::from(axis_s8[0]) / 127.0 - axis[0]).abs()
		+ (f32::from(axis_s8[1]) / 127.0 - axis[1]).abs()
		+ (f32::from(axis_s8[2]) / 127.0 - axis[2]).abs();
	let cutoff_s8 = ((127.0 * (cutoff + err)) as i32 + 1).min(127) as i8;
	(center, (axis_s8, cutoff_s8))
}

fn normalize([x, y, z]: [f32; 3]) -> [f32; 3] {
	let length = (x * x + y * y + z * z).sqrt();
	[x / length, y / length, z / length]
}
