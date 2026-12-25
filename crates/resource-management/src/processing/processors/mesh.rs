mod clusters;
mod coverage;
mod lightmap_uvs;
mod lod;
mod packing;
mod precision;
mod proxy;
mod repeat;
mod source;
mod split;
mod validation;

pub use clusters::{cluster_placements, copies_that_fit};
pub use lightmap_uvs::{LightmapUvSettings, LightmapUvSource, inset_lightmap_uv, place_lightmap_charts};
pub use lod::MeshLodSettings;
pub use packing::{MeshPrimitiveProcessingError, MeshProcessorSession, ProcessedMesh};
pub use precision::{MeshPrecision, NormalPrecision};
pub use proxy::{ProxyGeometry, ProxySurfaceGeometry, level_within};
pub use repeat::{BakedPrimitive, Placement, ClusterPrimitive};
pub use source::{AuthoredLevel, MeshPrimitiveSource, VertexSkin};
pub use validation::MeshProcessingError;

/// The most triangles one meshlet holds, which packing fills meshlets up to and level of detail sizes its last level by.
const MESHLET_MAX_TRIANGLES: usize = 124;

/// The `MeshSettings` struct gathers what an asset chooses about how mesh processing bakes its primitives.
///
/// Pass it to [`MeshProcessorSession::new`]. The default suits most meshes and leaves lightmap UVs out; an asset
/// overrides it through the `lods`, `lightmap_uvs`, and `precision` keys of its BEAD file.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct MeshSettings {
	/// How many coarser detail levels each primitive gets.
	pub lods: MeshLodSettings,
	/// The lightmap UVs each unskinned primitive gets, or `None` to leave the `Vertex.LightmapUV` stream out.
	pub lightmap_uvs: Option<LightmapUvSettings>,
	/// How finely positions and normals are stored.
	pub precision: MeshPrecision,
}

#[cfg(test)]
pub(crate) mod tests {
	use std::convert::Infallible;

	use super::{
		AuthoredLevel, LightmapUvSettings, LightmapUvSource, MeshLodSettings, MeshPrecision, MeshPrimitiveProcessingError,
		MeshPrimitiveSource, MeshProcessingError, MeshProcessorSession, MeshSettings, NormalPrecision, ProcessedMesh,
		VertexSkin,
	};
	use crate::{
		Link,
		resources::{
			ModelSpace,
			geometry::mesh::Mesh,
			geometry::skeleton::{SkeletonModel, SkinBinding, SkinJoint, SkinPaletteEntry},
			geometry::streams::{MeshletRecord, decode_normal, decode_position, visit_triangles},
			shading::material::VariantModel,
		},
		types::{IndexStreamTypes, Streams, VertexComponent, VertexSemantics},
	};

	const DISC_SPACING: f32 = 3.0;

	fn layout(semantics: &[VertexSemantics]) -> Vec<VertexComponent> {
		semantics.iter().copied().map(VertexComponent::canonical).collect()
	}

	fn pos_layout() -> Vec<VertexComponent> {
		layout(&[VertexSemantics::Position])
	}

	fn settings_preserve_area(preserve_area: Option<bool>) -> MeshSettings {
		MeshSettings {
			lods: MeshLodSettings {
				preserve_area,
				..MeshLodSettings::default()
			},
			..MeshSettings::default()
		}
	}

	fn settings_max_levels(max_levels: u8) -> MeshSettings {
		MeshSettings {
			lods: MeshLodSettings {
				max_levels,
				..MeshLodSettings::default()
			},
			..MeshSettings::default()
		}
	}

	fn process_pos(primitives: &[TestPrimitive], settings: MeshSettings) -> Result<ProcessedMesh, MeshProcessingError> {
		process_with(pos_layout(), primitives, None, Vec::new(), settings)
	}

	fn stream_f32s(processed: &ProcessedMesh, semantic: VertexSemantics, level: u8) -> Vec<f32> {
		stream_bytes(processed, Streams::Vertices(semantic), level)
			.as_chunks::<4>()
			.0
			.iter()
			.map(|bytes| f32::from_le_bytes(*bytes))
			.collect()
	}

	#[test]
	fn stores_each_distinct_material_once_in_first_use_order() {
		let materials = [
			variant("materials/a.variant"),
			variant("materials/b.variant"),
			variant("materials/a.variant"),
			variant("materials/c.variant"),
		];
		let mut session = MeshProcessorSession::new(pos_layout(), None, Vec::new(), MeshSettings::default());
		for slot in [2, 1, 0] {
			session.push_primitive(&TestPrimitive::triangle().with_material_slot(slot)).unwrap();
		}
		let processed = session.finish(&materials, &[]);

		let material_ids: Vec<_> = processed.mesh.materials.iter().map(|m| m.id().as_ref().to_owned()).collect();
		let primitive_materials: Vec<_> = processed.mesh.primitives.iter().map(|p| p.material).collect();
		assert_eq!(material_ids, ["materials/a.variant", "materials/b.variant"]);
		assert_eq!(primitive_materials, [0, 1, 0]);
	}

	#[test]
	fn omits_unused_streams_and_rejects_attributes_that_do_not_match_positions() {
		let processed = process(
			layout(&[VertexSemantics::Position, VertexSemantics::BiTangent]),
			&[TestPrimitive::triangle()],
			None,
			Vec::new(),
		)
		.unwrap();
		assert_eq!(processed.mesh.vertex_components.len(), 1);
		assert_eq!(processed.mesh.vertex_components[0].semantic, VertexSemantics::Position);

		let mut primitive = TestPrimitive::triangle().with_normals();
		primitive.normals.as_mut().unwrap().pop();
		let error = process(
			layout(&[VertexSemantics::Position, VertexSemantics::Normal]),
			&[primitive],
			None,
			Vec::new(),
		)
		.unwrap_err();
		assert_eq!(error, MeshProcessingError::AttributeLengthMismatch(VertexSemantics::Normal));
	}

	#[test]
	fn detailed_primitives_gain_coarser_levels_over_a_shared_vertex_prefix() {
		for with_normals in [true, false] {
			let mut prim_layout = pos_layout();
			let mut primitive = TestPrimitive::wavy_grid(32);
			if with_normals {
				prim_layout.push(VertexComponent::canonical(VertexSemantics::Normal));
				primitive = primitive.with_normals();
			}
			let (vertex_count, index_count) = (primitive.positions.len(), primitive.indices.len());
			let processed = process(prim_layout, &[primitive], None, Vec::new()).unwrap();
			let lods = &processed.mesh.primitives[0].lods;
			assert!(lods.len() >= 2);

			let triangles: Vec<usize> = (0..lods.len() as u8)
				.map(|level| {
					let records = stream_bytes(&processed, Streams::Meshlets, level).as_chunks().0;
					assert_eq!(records.len(), lods[level as usize].meshlet_count as usize);
					records.iter().map(|r| MeshletRecord::from_bytes(r).triangle_count as usize).sum()
				})
				.collect();
			assert_eq!((triangles[0], lods[0].error), (index_count / 3, 0.0));
			assert!(triangles.is_sorted_by(|finer, coarser| finer > coarser));
			assert!(lods[1..].is_sorted_by(|finer, coarser| finer.error < coarser.error) && lods[1].error > 0.0);

			assert_eq!(lods[0].vertex_count as usize, vertex_count);
			assert!(lods.is_sorted_by(|finer, coarser| finer.vertex_count >= coarser.vertex_count));
			assert!(lods.last().unwrap().vertex_count < lods[0].vertex_count);
			for (level, lod) in lods.iter().enumerate() {
				let level = level as u8;
				let tris = level_triangles(&processed, level);
				assert_eq!(tris.len(), triangles[level as usize]);
				assert!(tris.as_flattened().iter().all(|&vertex| vertex < lod.vertex_count));
				let added = lod.vertex_count - lods.get(level as usize + 1).map_or(0, |coarser| coarser.vertex_count);
				assert_eq!(
					stream_bytes(&processed, Streams::Vertices(VertexSemantics::Position), level).len(),
					added as usize * 12
				);
			}
		}
	}

	#[test]
	fn preserved_area_restores_each_piece_area_at_every_coarser_level() {
		let processed = process_pos(&[TestPrimitive::discs(10, 32)], settings_preserve_area(Some(true))).unwrap();
		assert!(processed.mesh.primitives[0].lods.len() >= 3);
		assert_coarser_levels_keep_disc_areas(&processed, 0);
	}

	#[test]
	fn levels_simplified_from_an_authored_level_keep_its_area() {
		let full = TestPrimitive::discs(10, 32);
		let authored = TestPrimitive::discs(10, 32);
		let offset = full.positions.len() as u32;
		let primitive = TestPrimitive {
			authored_levels: vec![AuthoredLevel {
				start: full.indices.len(),
				level: 1,
			}],
			indices: full
				.indices
				.iter()
				.copied()
				.chain(authored.indices.iter().map(|i| i + offset))
				.collect(),
			positions: full
				.positions
				.iter()
				.copied()
				.chain(authored.positions.iter().map(|[x, y, z]| [*x, *y, z + 1.0]))
				.collect(),
			..TestPrimitive::triangle()
		};
		let processed = process_pos(&[primitive], settings_preserve_area(Some(true))).unwrap();

		assert!(processed.mesh.primitives[0].lods.len() >= 3);
		assert!(
			!processed
				.mesh
				.streams
				.iter()
				.any(|s| s.stream_type == Streams::LevelPositions && s.level == 1)
		);
		assert_coarser_levels_keep_disc_areas(&processed, 1);
	}

	fn assert_coarser_levels_keep_disc_areas(processed: &ProcessedMesh, kept_level: usize) {
		let lods = &processed.mesh.primitives[0].lods;
		let shared = positions(processed);
		let full = disc_areas(&shared, &level_triangles(processed, kept_level as u8));
		let mut shrank = false;

		for (level, lod) in lods.iter().enumerate().skip(kept_level + 1) {
			let level = level as u8;
			let own: Vec<[f32; 3]> = stream_bytes(processed, Streams::LevelPositions, level)
				.as_chunks::<12>()
				.0
				.iter()
				.map(|stored| decode_position(stored, processed.mesh.position_step))
				.collect();
			assert_eq!(own.len(), lod.vertex_count as usize);
			let triangles = level_triangles(processed, level);
			let simplified = disc_areas(&shared, &triangles);
			let mut preserved = vec![0.0; full.len()];
			for triangle in &triangles {
				preserved[disc_of(shared[triangle[0] as usize])] += triangle_area(triangle.map(|c| own[c as usize]));
			}
			for disc in 0..full.len() {
				if simplified[disc] == 0.0 {
					continue;
				}
				shrank |= simplified[disc] < full[disc] * 0.99;
				let restored = full[disc].min(simplified[disc] * 1.5 * 1.5);
				assert!(
					(preserved[disc] - restored).abs() <= restored * 1e-3,
					"disc {disc} at level {level}: {} vs {}",
					preserved[disc],
					full[disc]
				);
			}
			let moved = triangles
				.iter()
				.flatten()
				.map(|&c| {
					let (from, to) = (shared[c as usize], own[c as usize]);
					(0..3).map(|axis| (to[axis] - from[axis]).powi(2)).sum::<f32>().sqrt()
				})
				.fold(0.0, f32::max);
			assert!(lod.error >= moved, "level {level} error {} < {moved}", lod.error);
		}
		assert!(shrank);
		assert!(lods.is_sorted_by(|finer, coarser| finer.error <= coarser.error));
	}

	#[test]
	fn alpha_masked_materials_preserve_area_unless_the_settings_say_otherwise() {
		let level_positions = |preserve_area: Option<bool>, masked: bool| {
			let mut session =
				MeshProcessorSession::new(pos_layout(), None, Vec::new(), settings_preserve_area(preserve_area));
			session.push_primitive(&TestPrimitive::discs(10, 32)).unwrap();
			let processed = session.finish(&[test_material()], &[masked]);
			processed.mesh.streams.iter().any(|s| s.stream_type == Streams::LevelPositions)
		};

		for (preserve_area, masked, expected) in [
			(None, true, true),
			(None, false, false),
			(Some(true), false, true),
			(Some(false), true, false),
		] {
			assert_eq!(level_positions(preserve_area, masked), expected);
		}
	}

	pub(crate) fn detailed_mesh() -> (Mesh, Box<[u8]>, usize) {
		baked_grid(TestPrimitive::wavy_grid(32).with_normals())
	}

	pub(crate) fn mesh_without_normals() -> (Mesh, Box<[u8]>, usize) {
		baked_grid(TestPrimitive::wavy_grid(128))
	}

	fn baked_grid(grid: TestPrimitive) -> (Mesh, Box<[u8]>, usize) {
		let triangles = grid.indices.len() / 3;
		let processed = process(
			layout(&[VertexSemantics::Position, VertexSemantics::Normal]),
			&[grid],
			None,
			Vec::new(),
		)
		.unwrap();
		assert!(processed.mesh.primitives[0].lods.len() > 1);
		let model = processed.mesh;
		let mesh = Mesh {
			skeleton: None,
			skins: model.skins,
			vertex_components: model.vertex_components,
			position_step: model.position_step,
			streams: model.streams,
			materials: model.materials,
			primitives: model.primitives,
		};
		(mesh, processed.buffer, triangles)
	}

	fn level_triangles(processed: &ProcessedMesh, level: u8) -> Vec<[u32; 3]> {
		let mut triangles = Vec::new();
		visit_triangles(
			stream_bytes(processed, Streams::Meshlets, level),
			stream_bytes(processed, Streams::Indices(IndexStreamTypes::VertexIndices), level),
			stream_bytes(processed, Streams::Indices(IndexStreamTypes::MeshletTriangles), level),
			processed.mesh.primitives[0].coarser_vertex_count(level as usize),
			|triangle| triangles.push(triangle.map(u32::from)),
		)
		.unwrap();
		triangles
	}

	fn positions(processed: &ProcessedMesh) -> Vec<[f32; 3]> {
		let stream_type = Streams::Vertices(VertexSemantics::Position);
		(0..processed.mesh.primitives[0].lods.len() as u8)
			.rev()
			.filter(|&level| processed.mesh.streams.iter().any(|s| s.stream_type == stream_type && s.level == level))
			.flat_map(|level| stream_bytes(processed, stream_type, level).as_chunks().0)
			.map(|stored| decode_position(stored, processed.mesh.position_step))
			.collect()
	}

	fn disc_of(position: [f32; 3]) -> usize {
		(position[1] / DISC_SPACING).round() as usize * 10 + (position[0] / DISC_SPACING).round() as usize
	}

	fn disc_areas(positions: &[[f32; 3]], triangles: &[[u32; 3]]) -> Vec<f32> {
		let mut areas = vec![0.0; 100];
		for triangle in triangles {
			areas[disc_of(positions[triangle[0] as usize])] += triangle_area(triangle.map(|c| positions[c as usize]));
		}
		areas
	}

	fn triangle_area([a, b, c]: [[f32; 3]; 3]) -> f32 {
		let (u, v) = (
			[b[0] - a[0], b[1] - a[1], b[2] - a[2]],
			[c[0] - a[0], c[1] - a[1], c[2] - a[2]],
		);
		let cross = [
			u[1] * v[2] - u[2] * v[1],
			u[2] * v[0] - u[0] * v[2],
			u[0] * v[1] - u[1] * v[0],
		];
		0.5 * (cross[0] * cross[0] + cross[1] * cross[1] + cross[2] * cross[2]).sqrt()
	}

	#[test]
	fn a_level_with_more_meshlets_than_a_level_holds_fails_to_bake() {
		let vertex_count = 1u32 << 16;
		let mut state = 0x9E37_79B9u32;
		let mut next = || {
			state ^= state << 13;
			state ^= state >> 17;
			state ^= state << 5;
			state % vertex_count
		};
		let scattered = TestPrimitive {
			positions: (0..vertex_count)
				.map(|v| [(v % 256) as f32, (v / 256) as f32, ((v * 7) % 13) as f32])
				.collect(),
			indices: (0..200_000).flat_map(|_| [next(), next(), next()]).collect(),
			..TestPrimitive::triangle()
		};

		let error = process_pos(&[scattered], settings_max_levels(1)).unwrap_err();
		assert!(
			matches!(error, MeshProcessingError::TooManyLevelMeshlets { primitive: 0, level: 0, meshlets } if meshlets > 4096),
			"{error:?}"
		);
	}

	#[test]
	fn a_primitive_past_the_vertex_limit_splits_into_primitives_that_keep_every_triangle() {
		let grid = TestPrimitive::wavy_grid(300);
		let triangles = grid.indices.len() / 3;
		let processed = process_pos(&[grid], settings_max_levels(1)).unwrap();

		let primitives = &processed.mesh.primitives;
		assert_eq!(primitives.len(), 2);
		assert!(primitives.iter().all(|p| p.vertex_count as usize <= 1 << 16));
		let packed: usize = stream_bytes(&processed, Streams::Meshlets, 0)
			.as_chunks()
			.0
			.iter()
			.map(|r| MeshletRecord::from_bytes(r).triangle_count as usize)
			.sum();
		assert_eq!(packed, triangles);
	}

	#[test]
	fn a_primitive_with_authored_levels_past_the_vertex_limit_fails() {
		let oversized = TestPrimitive {
			positions: (0..=1u32 << 16).map(|v| [v as f32, 0.0, 0.0]).collect(),
			indices: vec![0, 1, 2, 0, 1, 2],
			authored_levels: vec![AuthoredLevel { start: 3, level: 1 }],
			..TestPrimitive::triangle()
		};
		let error = process_pos(&[oversized], MeshSettings::default()).unwrap_err();
		assert_eq!(
			error,
			MeshProcessingError::TooManyVertices {
				primitive: 0,
				vertices: 65_537
			}
		);
	}

	#[test]
	fn out_of_range_triangle_indices_fail_before_meshopt_ffi() {
		let bad = TestPrimitive {
			positions: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
			indices: vec![0, 1, 99],
			..TestPrimitive::triangle()
		};
		let error = process_pos(&[bad], settings_max_levels(1)).unwrap_err();
		assert_eq!(
			error,
			MeshProcessingError::IndexOutOfRange {
				index: 99,
				vertices: 3,
			}
		);
	}

	#[test]
	fn oversized_split_primitive_with_short_normals_returns_attribute_mismatch() {
		let vertex_count = (1usize << 16) + 4;
		let bad_split = TestPrimitive {
			positions: (0..vertex_count).map(|v| [v as f32, 0.0, 0.0]).collect(),
			normals: Some(vec![[0.0, 1.0, 0.0]; 3]),
			indices: vec![0, 1, 2],
			..TestPrimitive::triangle()
		};
		let layout = vec![
			VertexComponent::canonical(VertexSemantics::Position),
			VertexComponent::canonical(VertexSemantics::Normal),
		];
		let mut session = MeshProcessorSession::new(layout, None, Vec::new(), settings_max_levels(1));
		let error = session.push_primitive(&bad_split).unwrap_err();
		assert_eq!(
			error,
			MeshPrimitiveProcessingError::Processing(MeshProcessingError::AttributeLengthMismatch(
				VertexSemantics::Normal
			))
		);
	}

	fn grid_with_authored_level(level: u8) -> TestPrimitive {
		let mut authored = TestPrimitive::wavy_grid(32);
		let coarse = TestPrimitive::wavy_grid_spanning(4, 32.0 * 0.25);
		let (full_vertices, full_indices) = (authored.positions.len() as u32, authored.indices.len());
		authored.positions.extend(&coarse.positions);
		authored.indices.extend(coarse.indices.iter().map(|i| i + full_vertices));
		authored.authored_levels = vec![AuthoredLevel {
			start: full_indices,
			level,
		}];
		authored
	}

	#[test]
	fn an_authored_level_right_after_full_detail_takes_level_one() {
		let processed = process_pos(&[grid_with_authored_level(1)], MeshSettings::default()).unwrap();
		assert_eq!(processed.mesh.primitives[0].lods[1].vertex_count, 25);
	}

	#[test]
	fn a_missing_level_number_fills_with_simplified_levels_and_the_coarsest_seeds_the_rest() {
		let processed = process_pos(&[grid_with_authored_level(3)], MeshSettings::default()).unwrap();
		let lods = &processed.mesh.primitives[0].lods;

		let authored_level = lods.iter().position(|lod| lod.vertex_count == 25).unwrap();
		assert_eq!(
			stream_bytes(&processed, Streams::Indices(IndexStreamTypes::MeshletTriangles), authored_level as u8).len(),
			32 * 3
		);
		let authored_error = lods[authored_level].error;
		assert!(authored_error > 0.0 && authored_error.is_finite());
		assert_eq!(authored_level, 3);
		for level in 1..authored_level as u8 {
			assert!(lods[level as usize].error < authored_error);
			assert!(stream_bytes(&processed, Streams::Indices(IndexStreamTypes::MeshletTriangles), level).len() * 3 >= 32 * 3 * 4);
		}
		assert!(lods.windows(2).all(|pair| pair[0].error <= pair[1].error));
		assert_eq!(lods[0].vertex_count as usize, 33 * 33 + 25);
	}

	#[test]
	fn small_skinned_and_limited_primitives_keep_fewer_levels() {
		let level_count = |p: ProcessedMesh| p.mesh.primitives[0].lods.len();
		assert_eq!(level_count(process_pos(&[TestPrimitive::triangle()], MeshSettings::default()).unwrap()), 1);
		for max_levels in [1, 2] {
			assert_eq!(
				level_count(process_pos(&[TestPrimitive::wavy_grid(32)], settings_max_levels(max_levels)).unwrap()),
				max_levels as usize
			);
		}
		let grid = TestPrimitive::wavy_grid(32);
		let skin = vec![valid_vertex_skin(); grid.positions.len()];
		assert_eq!(level_count(process_skinned(grid.with_skin(0, skin)).unwrap()), 1);
	}

	#[test]
	fn lightmap_uvs_follow_every_level_and_keep_each_vertex_attributes() {
		let mut grid = TestPrimitive::wavy_grid(32);
		grid.uvs = Some(grid.positions.iter().map(|p| [p[0], p[1]]).collect());
		let triangles = grid.indices.len() / 3;
		let settings = MeshSettings {
			lightmap_uvs: Some(LightmapUvSettings::default()),
			..MeshSettings::default()
		};
		let processed = process_with(
			layout(&[VertexSemantics::Position, VertexSemantics::UV]),
			&[grid],
			None,
			Vec::new(),
			settings,
		)
		.unwrap();
		let primitive = &processed.mesh.primitives[0];
		assert!(primitive.lods.len() > 1);
		assert_eq!(level_triangles(&processed, 0).len(), triangles);

		for level in 0..primitive.lods.len() as u8 {
			let pos_bytes = stream_bytes(&processed, Streams::Vertices(VertexSemantics::Position), level);
			let pos_iter = pos_bytes
				.as_chunks()
				.0
				.iter()
				.map(|stored| decode_position(stored, processed.mesh.position_step));
			let uvs = stream_f32s(&processed, VertexSemantics::UV, level);
			let lm_uvs = stream_f32s(&processed, VertexSemantics::LightmapUV, level);
			assert_eq!(lm_uvs.len() / 2, pos_iter.len());
			assert!(lm_uvs.iter().all(|v| (0.0..=1.0).contains(v)));
			for (pos, uv) in pos_iter.zip(uvs.as_chunks::<2>().0) {
				assert!((0..2).all(|axis| (pos[axis] - uv[axis]).abs() <= processed.mesh.position_step));
			}
		}
	}

	#[test]
	fn texture_sourced_lightmap_uvs_are_the_texture_uvs_of_the_same_vertices() {
		let grid = |repeat: f32| {
			let mut grid = TestPrimitive::wavy_grid(32);
			let bound = |axis: usize| {
				grid.positions
					.iter()
					.map(|p| p[axis])
					.fold([f32::MAX, f32::MIN], |[lo, hi], v| [lo.min(v), hi.max(v)])
			};
			let [x, y] = [bound(0), bound(1)];
			grid.uvs = Some(
				grid.positions
					.iter()
					.map(|p| [(p[0] - x[0]) / (x[1] - x[0]) * repeat, (p[1] - y[0]) / (y[1] - y[0])])
					.collect(),
			);
			grid
		};
		let bake = |grid: TestPrimitive| {
			let settings = MeshSettings {
				lightmap_uvs: Some(LightmapUvSettings {
					source: LightmapUvSource::Texture,
					..LightmapUvSettings::default()
				}),
				..MeshSettings::default()
			};
			process_with(
				layout(&[VertexSemantics::Position, VertexSemantics::UV]),
				&[grid],
				None,
				Vec::new(),
				settings,
			)
			.unwrap()
		};

		let vertices = grid(1.0).positions.len();
		let processed = bake(grid(1.0));
		assert_eq!(processed.mesh.primitives[0].vertex_count as usize, vertices);
		for level in 0..processed.mesh.primitives[0].lods.len() as u8 {
			assert_eq!(
				stream_f32s(&processed, VertexSemantics::LightmapUV, level),
				stream_f32s(&processed, VertexSemantics::UV, level)
			);
		}

		let repeated = bake(grid(4.0));
		let lightmap_uvs = stream_f32s(&repeated, VertexSemantics::LightmapUV, 0);
		assert!(lightmap_uvs.iter().all(|v| (0.0..=1.0).contains(v)));
		assert_ne!(lightmap_uvs, stream_f32s(&repeated, VertexSemantics::UV, 0));
	}

	#[test]
	fn positions_round_to_the_meshes_step_and_stay_whole_across_primitives() {
		let mut left = TestPrimitive::wavy_grid(8);
		for pos in &mut left.positions {
			*pos = pos.map(|c| c * 1.37 + 0.123);
		}
		let mut right = TestPrimitive::wavy_grid(8);
		right.positions = left.positions.iter().map(|&[x, y, z]| [x, y, z + 0.7]).collect();
		let authored = [left.positions.clone(), right.positions.clone()];
		let processed = process_pos(&[left, right], MeshSettings::default()).unwrap();

		let step = processed.mesh.position_step;
		assert_eq!(step.log2().fract(), 0.0);
		let stored = stream_bytes(&processed, Streams::Vertices(VertexSemantics::Position), 0)
			.as_chunks()
			.0;
		for (primitive, authored) in processed.mesh.primitives.iter().zip(&authored) {
			let range = primitive.stream(Streams::Vertices(VertexSemantics::Position), 0).unwrap();
			for pos in stored[range.offset / 12..][..range.size / 12]
				.iter()
				.map(|s| decode_position(s, step))
			{
				assert!(authored.iter().any(|a| {
					(0..3).all(|axis| f64::from(a[axis] - pos[axis]).abs() <= f64::from(step) * 0.5001)
				}));
				let sphere = primitive.bounding_sphere;
				let dist = (0..3).map(|axis| (pos[axis] - sphere[axis]).powi(2)).sum::<f32>().sqrt();
				assert!(dist <= sphere[3] + 1e-6);
				let bounds = primitive.bounding_box;
				assert!((0..3).all(|axis| (bounds.min().to_array()[axis]..=bounds.max().to_array()[axis]).contains(&pos[axis])));
			}
		}
	}

	#[test]
	fn every_meshlets_sphere_contains_what_it_draws_at_every_level() {
		for preserve_area in [false, true] {
			let processed =
				process_pos(&[TestPrimitive::discs(10, 32)], settings_preserve_area(Some(preserve_area))).unwrap();
			let shared = positions(&processed);
			for (level, lod) in processed.mesh.primitives[0].lods.iter().enumerate() {
				let drawn = if preserve_area && level > 0 {
					stream_bytes(&processed, Streams::LevelPositions, level as u8)
						.as_chunks()
						.0
						.iter()
						.map(|s| decode_position(s, processed.mesh.position_step))
						.collect()
				} else {
					shared[..lod.vertex_count as usize].to_vec()
				};
				let corner = |pick: fn(f32, f32) -> f32| {
					let mut it = drawn.iter().copied();
					let first = it.next().unwrap();
					it.fold(first, |c, p| std::array::from_fn(|axis| pick(c[axis], p[axis])))
				};
				let (low, high) = (corner(f32::min), corner(f32::max));
				let mut triangles = level_triangles(&processed, level as u8).into_iter();
				for record in stream_bytes(&processed, Streams::Meshlets, level as u8).as_chunks().0 {
					let record = MeshletRecord::from_bytes(record);
					let [x, y, z, radius] = record.sphere(low, high);
					for vertex in triangles.by_ref().take(record.triangle_count as usize).flatten() {
						let [vx, vy, vz] = drawn[vertex as usize];
						let dist = ((vx - x).powi(2) + (vy - y).powi(2) + (vz - z).powi(2)).sqrt();
						assert!(dist <= radius * 1.000_001, "vertex {vertex} level {level}");
					}
				}
			}
		}
	}

	#[test]
	fn full_normals_are_stored_as_authored_and_octahedral_ones_point_the_same_way() {
		let grid = || {
			let mut grid = TestPrimitive::wavy_grid(4).with_normals();
			for (index, normal) in grid.normals.as_mut().unwrap().iter_mut().enumerate() {
				let (sin, cos) = (index as f32).sin_cos();
				*normal = [sin * 0.6, cos * 0.6, -0.8];
			}
			grid
		};
		let normals = |precision| {
			let settings = MeshSettings {
				precision: MeshPrecision {
					normals: precision,
					..MeshPrecision::default()
				},
				..MeshSettings::default()
			};
			let processed = process_with(
				layout(&[VertexSemantics::Position, VertexSemantics::Normal]),
				&[grid()],
				None,
				Vec::new(),
				settings,
			)
			.unwrap();
			let stream_type = Streams::Vertices(VertexSemantics::Normal);
			let stride = processed.mesh.streams.iter().find(|s| s.stream_type == stream_type).unwrap().stride;
			let component = processed
				.mesh
				.vertex_components
				.iter()
				.find(|c| c.semantic == VertexSemantics::Normal)
				.unwrap();
			assert_eq!(component.size(), Some(stride));
			stream_bytes(&processed, stream_type, 0)
				.chunks_exact(stride)
				.map(decode_normal)
				.collect::<Vec<_>>()
		};
		let (full, octahedral) = (normals(NormalPrecision::Full), normals(NormalPrecision::Octahedral));

		let mut authored = grid().normals.unwrap();
		let mut sorted = full.clone();
		authored.sort_by(|a, b| a.partial_cmp(b).unwrap());
		sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
		assert_eq!(sorted, authored);
		for (full, oct) in full.iter().zip(&octahedral) {
			assert!((0..3).all(|axis| (full[axis] - oct[axis]).abs() < 1e-4), "{oct:?} vs {full:?}");
		}
	}

	#[test]
	fn skinned_primitives_and_bakes_without_lightmaps_have_no_lightmap_uvs() {
		let has_lm = |p: &ProcessedMesh| {
			p.mesh
				.streams
				.iter()
				.any(|s| s.stream_type == Streams::Vertices(VertexSemantics::LightmapUV))
		};
		assert!(!has_lm(&process_pos(&[TestPrimitive::wavy_grid(4)], MeshSettings::default()).unwrap()));

		let grid = TestPrimitive::wavy_grid(4);
		let skin = vec![valid_vertex_skin(); grid.positions.len()];
		let settings = MeshSettings {
			lightmap_uvs: Some(LightmapUvSettings::default()),
			..MeshSettings::default()
		};
		let skinned = process_with(
			skinned_layout(),
			&[grid.with_skin(0, skin)],
			Some(test_skeleton()),
			vec![test_skin(SkinJoint::Node(0))],
			settings,
		)
		.unwrap();
		assert!(!has_lm(&skinned));
	}

	fn stream_bytes(processed: &ProcessedMesh, stream_type: Streams, level: u8) -> &[u8] {
		let stream = processed
			.mesh
			.streams
			.iter()
			.find(|s| s.stream_type == stream_type && s.level == level)
			.unwrap();
		&processed.buffer[stream.offset..stream.offset + stream.size]
	}

	fn process(
		layout: Vec<VertexComponent>,
		primitives: &[TestPrimitive],
		skeleton: Option<Link<SkeletonModel>>,
		skins: Vec<SkinBinding>,
	) -> Result<ProcessedMesh, MeshProcessingError> {
		process_with(layout, primitives, skeleton, skins, MeshSettings::default())
	}

	fn process_with(
		layout: Vec<VertexComponent>,
		primitives: &[TestPrimitive],
		skeleton: Option<Link<SkeletonModel>>,
		skins: Vec<SkinBinding>,
		settings: MeshSettings,
	) -> Result<ProcessedMesh, MeshProcessingError> {
		let mut processor = MeshProcessorSession::new(layout, skeleton, skins, settings);
		for primitive in primitives {
			processor.push_primitive(primitive).map_err(|error| match error {
				MeshPrimitiveProcessingError::Source(never) => match never {},
				MeshPrimitiveProcessingError::Processing(error) => error,
			})?;
		}
		Ok(processor.finish(&[test_material()], &[]))
	}

	#[test]
	fn authored_takeover_caps_large_hausdorff_distance() {
		let front = TestPrimitive {
			positions: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
			indices: vec![0, 1, 2],
			..TestPrimitive::triangle()
		};
		// A perpendicular card spanning the same volume has a large 3D Hausdorff distance (~0.5–1.0)
		// even though its projected silhouette covers the same bounding sphere.
		let card = TestPrimitive {
			positions: vec![[0.5, 0.0, -0.5], [0.5, 0.0, 0.5], [0.5, 1.0, 0.5]],
			indices: vec![0, 1, 2],
			..TestPrimitive::triangle()
		};
		let mut processor = MeshProcessorSession::new(pos_layout(), None, Vec::new(), MeshSettings::default());
		processor.push_primitive(&front).unwrap();
		processor.push_primitive(&card).unwrap();
		processor.replace_primitives(0..1, 1..2);
		let mesh = processor.finish(&[test_material()], &[]);

		let replaced_at = mesh.mesh.primitives[0]
			.replaced_at
			.expect("replaced primitive should record a takeover threshold");
		let takeover_error = mesh.mesh.primitives[1].lods[0].error;
		assert_eq!(replaced_at, takeover_error);
		let radius = mesh.mesh.primitives[0].bounding_sphere[3];
		assert!(
			replaced_at < radius * 0.1,
			"expected billboard takeover error ({replaced_at}) to be capped far below raw 3D Hausdorff distance for radius {radius}"
		);
	}

	fn process_skinned(primitive: TestPrimitive) -> Result<ProcessedMesh, MeshProcessingError> {
		process(
			skinned_layout(),
			&[primitive],
			Some(test_skeleton()),
			vec![test_skin(SkinJoint::Node(0))],
		)
	}

	fn skinned_layout() -> Vec<VertexComponent> {
		layout(&[VertexSemantics::Position, VertexSemantics::Joints, VertexSemantics::Weights])
	}

	fn valid_vertex_skin() -> VertexSkin {
		VertexSkin {
			joints: [0; 4],
			weights: [1.0, 0.0, 0.0, 0.0],
		}
	}

	fn test_skeleton() -> Link<SkeletonModel> {
		Link::new("skeletons/test.skeleton")
	}

	fn test_skin(joint: SkinJoint) -> SkinBinding {
		SkinBinding {
			entries: vec![SkinPaletteEntry {
				joint,
				adjusted_inverse_bind_matrix: math::AffineMatrix::identity(),
			}],
		}
	}

	fn test_material() -> Link<VariantModel> {
		variant("materials/test.variant")
	}

	fn variant(id: &str) -> Link<VariantModel> {
		Link::new(id)
	}

	struct TestPrimitive {
		indices: Vec<u32>,
		positions: Vec<[f32; 3]>,
		normals: Option<Vec<[f32; 3]>>,
		uvs: Option<Vec<[f32; 2]>>,
		vertex_skin: Option<Vec<VertexSkin>>,
		material_slot: usize,
		transform_node: Option<u32>,
		skin: Option<u32>,
		authored_levels: Vec<AuthoredLevel>,
	}

	impl TestPrimitive {
		fn triangle() -> Self {
			Self {
				indices: vec![0, 1, 2],
				positions: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
				normals: None,
				uvs: None,
				vertex_skin: None,
				material_slot: 0,
				transform_node: None,
				skin: None,
				authored_levels: Vec::new(),
			}
		}

		fn wavy_grid(side: u32) -> Self {
			Self::wavy_grid_spanning(side, side as f32 * 0.25)
		}

		fn wavy_grid_spanning(side: u32, extent: f32) -> Self {
			let step = extent / side as f32;
			let mut positions = Vec::new();
			for row in 0..=side {
				for col in 0..=side {
					let (x, y) = (col as f32 * step, row as f32 * step);
					positions.push([x, y, 0.5 * x.sin() * y.cos()]);
				}
			}
			let mut indices = Vec::new();
			for row in 0..side {
				for col in 0..side {
					let corner = row * (side + 1) + col;
					let (right, above) = (corner + 1, corner + side + 1);
					indices.extend([corner, right, above, right, above + 1, above]);
				}
			}
			Self {
				indices,
				positions,
				..Self::triangle()
			}
		}

		fn discs(side: u32, segments: u32) -> Self {
			let (mut positions, mut indices) = (Vec::new(), Vec::new());
			for disc in 0..side * side {
				let center = [(disc % side) as f32 * DISC_SPACING, (disc / side) as f32 * DISC_SPACING, 0.0];
				let first = positions.len() as u32;
				positions.push(center);
				for seg in 0..segments {
					let angle = seg as f32 / segments as f32 * std::f32::consts::TAU;
					positions.push([center[0] + 0.5 * angle.cos(), center[1] + 0.5 * angle.sin(), 0.0]);
				}
				for seg in 0..segments {
					indices.extend([first, first + 1 + seg, first + 1 + (seg + 1) % segments]);
				}
			}
			Self {
				indices,
				positions,
				..Self::triangle()
			}
		}

		fn with_material_slot(mut self, material_slot: usize) -> Self {
			self.material_slot = material_slot;
			self
		}

		fn with_normals(mut self) -> Self {
			self.normals = Some(vec![[0.0, 0.0, 1.0]; self.positions.len()]);
			self
		}

		fn with_skin(mut self, skin: u32, values: Vec<VertexSkin>) -> Self {
			self.skin = Some(skin);
			self.vertex_skin = Some(values);
			self
		}
	}

	impl MeshPrimitiveSource for TestPrimitive {
		type Error = Infallible;

		fn material_slot(&self) -> usize {
			self.material_slot
		}

		fn transform_node(&self) -> Option<u32> {
			self.transform_node
		}

		fn skin(&self) -> Option<u32> {
			self.skin
		}

		fn authored_levels(&self) -> &[AuthoredLevel] {
			&self.authored_levels
		}

		fn indices(&self) -> Result<impl ExactSizeIterator<Item = Result<u32, Self::Error>> + '_, Self::Error> {
			Ok(self.indices.iter().copied().map(Ok))
		}

		fn positions(
			&self,
		) -> Result<impl ExactSizeIterator<Item = Result<math::Point<ModelSpace>, Self::Error>> + '_, Self::Error> {
			Ok(self.positions.iter().copied().map(|p| Ok(math::Point::from_array(p))))
		}

		fn normals(
			&self,
		) -> Result<Option<impl ExactSizeIterator<Item = Result<math::Vector<ModelSpace>, Self::Error>> + '_>, Self::Error> {
			Ok(self
				.normals
				.as_deref()
				.map(|vals| vals.iter().copied().map(|n| Ok(math::Vector::from_array(n)))))
		}

		fn uvs(&self) -> Result<Option<impl ExactSizeIterator<Item = Result<[f32; 2], Self::Error>> + '_>, Self::Error> {
			Ok(self.uvs.as_deref().map(|vals| vals.iter().copied().map(Ok)))
		}

		fn vertex_skin(
			&self,
		) -> Result<Option<impl ExactSizeIterator<Item = Result<VertexSkin, Self::Error>> + '_>, Self::Error> {
			Ok(self.vertex_skin.as_deref().map(|vals| vals.iter().copied().map(Ok)))
		}
	}
}
