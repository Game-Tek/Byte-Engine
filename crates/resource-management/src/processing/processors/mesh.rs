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
pub use proxy::{ProxyGeometry, level_within};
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
		ReferenceModel,
		resources::{
			ModelSpace,
			shading::material::VariantModel,
			geometry::mesh::Mesh,
			geometry::skeleton::{LocalTransform, SkeletonModel, SkeletonNode, SkinBinding, SkinJoint, SkinPaletteEntry},
			geometry::streams::{MeshletRecord, decode_normal, decode_position, visit_triangles},
		},
		types::{AlphaMode, IndexStreamTypes, Streams, VertexComponent, VertexSemantics},
	};

	#[test]
	fn stores_each_distinct_material_once_in_first_use_order() {
		// Slots 0 and 2 resolve to the same variant, and no primitive uses slot 3.
		let materials = [
			variant("materials/a.variant"),
			variant("materials/b.variant"),
			variant("materials/a.variant"),
			variant("materials/c.variant"),
		];
		let mut session = MeshProcessorSession::new(
			vec![VertexComponent::canonical(VertexSemantics::Position)],
			None,
			Vec::new(),
			MeshSettings::default(),
		);
		for slot in [2, 1, 0] {
			session
				.push_primitive(&TestPrimitive::triangle().with_material_slot(slot))
				.unwrap();
		}
		let processed = session.finish(&materials);

		let material_ids = processed
			.mesh
			.materials
			.iter()
			.map(|material| material.id().as_ref().to_owned())
			.collect::<Vec<_>>();
		let primitive_materials = processed
			.mesh
			.primitives
			.iter()
			.map(|primitive| primitive.material)
			.collect::<Vec<_>>();
		assert_eq!(material_ids, ["materials/a.variant", "materials/b.variant"]);
		assert_eq!(primitive_materials, [0, 1, 0]);
	}

	#[test]
	fn omits_unused_streams_and_rejects_attributes_that_do_not_match_positions() {
		let processed = process(
			[VertexSemantics::Position, VertexSemantics::BiTangent]
				.map(VertexComponent::canonical)
				.to_vec(),
			&[TestPrimitive::triangle()],
			None,
			Vec::new(),
		)
		.expect("unused optional stream should be omitted");
		assert_eq!(processed.mesh.vertex_components.len(), 1);
		assert_eq!(processed.mesh.vertex_components[0].semantic, VertexSemantics::Position);

		let mut primitive = TestPrimitive::triangle().with_normals();
		primitive.normals.as_mut().expect("normal values should exist").pop();
		let error = process(
			[VertexSemantics::Position, VertexSemantics::Normal]
				.map(VertexComponent::canonical)
				.to_vec(),
			&[primitive],
			None,
			Vec::new(),
		)
		.expect_err("normal count should match positions");
		assert_eq!(error, MeshProcessingError::AttributeLengthMismatch(VertexSemantics::Normal));
	}

	#[test]
	fn detailed_primitives_gain_coarser_levels_over_a_shared_vertex_prefix() {
		for with_normals in [true, false] {
			let mut layout = vec![VertexComponent::canonical(VertexSemantics::Position)];
			let mut primitive = TestPrimitive::wavy_grid(32);
			if with_normals {
				layout.push(VertexComponent::canonical(VertexSemantics::Normal));
				primitive = primitive.with_normals();
			}
			let (vertex_count, index_count) = (primitive.positions.len(), primitive.indices.len());
			let processed = process(layout, &[primitive], None, Vec::new()).unwrap();
			let lods = &processed.mesh.primitives[0].lods;
			assert!(
				lods.len() >= 2,
				"a 2,048-triangle surface should get at least one coarser level"
			);

			let triangles = (0..lods.len() as u8)
				.map(|level| {
					let records = stream_bytes(&processed, Streams::Meshlets, level);
					let records = records.as_chunks().0;
					assert_eq!(records.len(), lods[level as usize].meshlet_count as usize);
					let triangle_count = |record| MeshletRecord::from_bytes(record).triangle_count as usize;
					records.iter().map(triangle_count).sum::<usize>()
				})
				.collect::<Vec<_>>();
			assert_eq!((triangles[0], lods[0].error), (index_count / 3, 0.0));
			assert!(triangles.is_sorted_by(|finer, coarser| finer > coarser));
			assert!(lods[1..].is_sorted_by(|finer, coarser| finer.error < coarser.error) && lods[1].error > 0.0);

			// Each level's meshlets index a prefix of the vertices that shrinks toward coarser levels, and each level's
			// position stream holds what it adds to that prefix.
			assert_eq!(lods[0].vertex_count as usize, vertex_count);
			assert!(lods.is_sorted_by(|finer, coarser| finer.vertex_count >= coarser.vertex_count));
			assert!(lods.last().unwrap().vertex_count < lods[0].vertex_count);
			for (level, lod) in lods.iter().enumerate() {
				let level = level as u8;
				let level_triangles = level_triangles(&processed, level);
				assert_eq!(level_triangles.len(), triangles[level as usize]);
				assert!(level_triangles.as_flattened().iter().all(|&vertex| vertex < lod.vertex_count));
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
		let settings = MeshSettings {
			lods: MeshLodSettings {
				preserve_area: Some(true),
				..MeshLodSettings::default()
			},
			..MeshSettings::default()
		};
		let processed = process_with(
			vec![VertexComponent::canonical(VertexSemantics::Position)],
			&[TestPrimitive::discs(10, 32)],
			None,
			Vec::new(),
			settings,
		)
		.unwrap();
		assert!(
			processed.mesh.primitives[0].lods.len() >= 3,
			"a field of discs should get several coarser levels"
		);
		assert_coarser_levels_keep_disc_areas(&processed, 0);
	}

	#[test]
	fn levels_simplified_from_an_authored_level_keep_its_area() {
		// Full detail is one field of discs, and the authored level another, a unit above it, so its pieces first
		// appear in the authored level.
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
				.chain(authored.indices.iter().map(|index| index + offset))
				.collect(),
			positions: full
				.positions
				.iter()
				.copied()
				.chain(authored.positions.iter().map(|[x, y, z]| [*x, *y, z + 1.0]))
				.collect(),
			..TestPrimitive::triangle()
		};
		let settings = MeshSettings {
			lods: MeshLodSettings {
				preserve_area: Some(true),
				..MeshLodSettings::default()
			},
			..MeshSettings::default()
		};
		let processed = process_with(
			vec![VertexComponent::canonical(VertexSemantics::Position)],
			&[primitive],
			None,
			Vec::new(),
			settings,
		)
		.unwrap();

		assert!(
			processed.mesh.primitives[0].lods.len() >= 3,
			"the authored level should be simplified further"
		);
		assert!(
			!processed
				.mesh
				.streams
				.iter()
				.any(|stream| stream.stream_type == Streams::LevelPositions && stream.level == 1),
			"the authored level keeps the positions it was modeled with"
		);
		assert_coarser_levels_keep_disc_areas(&processed, 1);
	}

	/// Asserts that every level of a mesh of [`TestPrimitive::discs`] coarser than `kept_level` covers each disc with
	/// the area `kept_level` covers it with, as far as the largest scale allows, and that each level's error covers how
	/// far its vertices moved.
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
			// Each disc is named by its shared positions, which its level positions scale about its own center.
			let mut preserved = vec![0.0; full.len()];
			for triangle in &triangles {
				preserved[disc_of(shared[triangle[0] as usize])] += triangle_area(triangle.map(|corner| own[corner as usize]));
			}
			for disc in 0..full.len() {
				if simplified[disc] == 0.0 {
					continue;
				}
				shrank |= simplified[disc] < full[disc] * 0.99;
				// A disc grows back to its full area, unless that would take more than the largest scale.
				let restored = full[disc].min(simplified[disc] * 1.5 * 1.5);
				assert!(
					(preserved[disc] - restored).abs() <= restored * 1e-3,
					"disc {disc} at level {level} covers {} of its {} full-detail area",
					preserved[disc],
					full[disc]
				);
			}
			let moved = triangles
				.iter()
				.flatten()
				.map(|&corner| {
					let (from, to) = (shared[corner as usize], own[corner as usize]);
					(0..3).map(|axis| (to[axis] - from[axis]).powi(2)).sum::<f32>().sqrt()
				})
				.fold(0.0, f32::max);
			assert!(
				lod.error >= moved,
				"level {level} error {} hides a move of {moved}",
				lod.error
			);
		}
		assert!(shrank, "simplification should have taken area from some disc");
		assert!(lods.is_sorted_by(|finer, coarser| finer.error <= coarser.error));
	}

	#[test]
	fn alpha_masked_materials_preserve_area_unless_the_settings_say_otherwise() {
		let level_positions = |preserve_area: Option<bool>, material: ReferenceModel<VariantModel>| {
			let settings = MeshSettings {
				lods: MeshLodSettings {
					preserve_area,
					..MeshLodSettings::default()
				},
				..MeshSettings::default()
			};
			let mut session = MeshProcessorSession::new(
				vec![VertexComponent::canonical(VertexSemantics::Position)],
				None,
				Vec::new(),
				settings,
			);
			session.push_primitive(&TestPrimitive::discs(10, 32)).unwrap();
			let materials = [material];
			let processed = session.finish(&materials);
			processed
				.mesh
				.streams
				.iter()
				.any(|stream| stream.stream_type == Streams::LevelPositions)
		};

		assert!(level_positions(None, masked_material()));
		assert!(!level_positions(None, test_material()));
		assert!(level_positions(Some(true), test_material()));
		assert!(!level_positions(Some(false), masked_material()));
	}

	/// Returns a mesh of one rippled grid with normals and several detail levels, as a reader loads it, its payload, and how
	/// many triangles its full detail has.
	pub(crate) fn detailed_mesh() -> (Mesh, Box<[u8]>, usize) {
		baked_grid(TestPrimitive::wavy_grid(32).with_normals())
	}

	/// Returns a mesh as [`detailed_mesh`] does, of a larger grid that has positions alone.
	pub(crate) fn mesh_without_normals() -> (Mesh, Box<[u8]>, usize) {
		baked_grid(TestPrimitive::wavy_grid(128))
	}

	/// Bakes `grid` and returns the mesh, its payload, and how many triangles the grid has.
	fn baked_grid(grid: TestPrimitive) -> (Mesh, Box<[u8]>, usize) {
		let layout = [VertexSemantics::Position, VertexSemantics::Normal]
			.map(VertexComponent::canonical)
			.to_vec();
		let triangles = grid.indices.len() / 3;
		let processed = process(layout, &[grid], None, Vec::new()).unwrap();
		assert!(
			processed.mesh.primitives[0].lods.len() > 1,
			"the grid should get coarser levels"
		);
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

	/// Returns the triangles of one level of a mesh processed from a single primitive, as indices of its vertices.
	fn level_triangles(processed: &ProcessedMesh, level: u8) -> Vec<[u32; 3]> {
		let mut triangles = Vec::new();
		visit_triangles(
			stream_bytes(processed, Streams::Meshlets, level),
			stream_bytes(processed, Streams::Indices(IndexStreamTypes::VertexIndices), level),
			stream_bytes(processed, Streams::Indices(IndexStreamTypes::MeshletTriangles), level),
			processed.mesh.primitives[0].coarser_vertex_count(level as usize),
			|triangle| triangles.push(triangle.map(u32::from)),
		)
		.expect("a processed mesh's streams should agree");
		triangles
	}

	/// Returns the positions of a mesh processed from a single primitive, in the order its triangles name them: each
	/// level's after those of the coarser ones.
	fn positions(processed: &ProcessedMesh) -> Vec<[f32; 3]> {
		let stream_type = Streams::Vertices(VertexSemantics::Position);
		let levels = 0..processed.mesh.primitives[0].lods.len() as u8;
		levels
			.rev()
			.filter(|&level| {
				let mut streams = processed.mesh.streams.iter();
				streams.any(|stream| stream.stream_type == stream_type && stream.level == level)
			})
			.flat_map(|level| stream_bytes(processed, stream_type, level).as_chunks().0)
			.map(|stored| decode_position(stored, processed.mesh.position_step))
			.collect()
	}

	/// The distance between the centers of neighboring discs of [`TestPrimitive::discs`].
	const DISC_SPACING: f32 = 3.0;

	/// Returns the disc of [`TestPrimitive::discs`] that a position at full detail lies on.
	fn disc_of(position: [f32; 3]) -> usize {
		let (column, row) = (
			(position[0] / DISC_SPACING).round() as usize,
			(position[1] / DISC_SPACING).round() as usize,
		);
		row * 10 + column
	}

	/// Returns the area `triangles` cover on each disc of a 10 by 10 [`TestPrimitive::discs`] field.
	fn disc_areas(positions: &[[f32; 3]], triangles: &[[u32; 3]]) -> Vec<f32> {
		let mut areas = vec![0.0; 100];
		for triangle in triangles {
			areas[disc_of(positions[triangle[0] as usize])] += triangle_area(triangle.map(|corner| positions[corner as usize]));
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
		// Triangles over scattered vertices share few of them, so meshlets fill on vertices at about 31 triangles each.
		// 200,000 such triangles need over 6,000 meshlets while staying under the vertex limit.
		let vertex_count = 1u32 << 16;
		let mut state = 0x9E37_79B9u32;
		let mut next = || {
			state ^= state << 13;
			state ^= state >> 17;
			state ^= state << 5;
			state % vertex_count
		};
		let positions = (0..vertex_count)
			.map(|vertex| [(vertex % 256) as f32, (vertex / 256) as f32, ((vertex * 7) % 13) as f32])
			.collect();
		let indices = (0..200_000).flat_map(|_| [next(), next(), next()]).collect();
		let scattered = TestPrimitive {
			indices,
			positions,
			..TestPrimitive::triangle()
		};
		let settings = MeshSettings {
			lods: MeshLodSettings {
				max_levels: 1,
				..MeshLodSettings::default()
			},
			..MeshSettings::default()
		};

		let error = process_with(
			vec![VertexComponent::canonical(VertexSemantics::Position)],
			&[scattered],
			None,
			Vec::new(),
			settings,
		)
		.expect_err("a level past the meshlet limit should fail to bake");

		assert!(
			matches!(error, MeshProcessingError::TooManyLevelMeshlets { primitive: 0, level: 0, meshlets } if meshlets > 4096),
			"unexpected error: {error:?}"
		);
	}

	#[test]
	fn a_primitive_past_the_vertex_limit_splits_into_primitives_that_keep_every_triangle() {
		// 301 by 301 vertices, about 1.4 times what one primitive holds.
		let grid = TestPrimitive::wavy_grid(300);
		let triangles = grid.indices.len() / 3;
		let settings = MeshSettings {
			lods: MeshLodSettings {
				max_levels: 1,
				..MeshLodSettings::default()
			},
			..MeshSettings::default()
		};

		let processed = process_with(
			vec![VertexComponent::canonical(VertexSemantics::Position)],
			&[grid],
			None,
			Vec::new(),
			settings,
		)
		.expect("a primitive past the vertex limit should split");

		let primitives = &processed.mesh.primitives;
		assert_eq!(primitives.len(), 2);
		assert!(primitives.iter().all(|primitive| primitive.vertex_count as usize <= 1 << 16));
		let records = stream_bytes(&processed, Streams::Meshlets, 0).as_chunks().0;
		let packed: usize = records
			.iter()
			.map(|record| MeshletRecord::from_bytes(record).triangle_count as usize)
			.sum();
		assert_eq!(packed, triangles);
	}

	#[test]
	fn a_primitive_with_authored_levels_past_the_vertex_limit_fails() {
		let oversized = TestPrimitive {
			positions: (0..=1u32 << 16).map(|vertex| [vertex as f32, 0.0, 0.0]).collect(),
			indices: vec![0, 1, 2, 0, 1, 2],
			authored_levels: vec![AuthoredLevel { start: 3, level: 1 }],
			..TestPrimitive::triangle()
		};

		let error = process(
			vec![VertexComponent::canonical(VertexSemantics::Position)],
			&[oversized],
			None,
			Vec::new(),
		)
		.expect_err("a primitive with authored levels past the vertex limit should fail to bake");

		assert_eq!(
			error,
			MeshProcessingError::TooManyVertices {
				primitive: 0,
				vertices: 65_537
			}
		);
	}

	/// Returns a 32 by 32 rippled grid whose authored level, numbered `level`, samples the same surface with 4 by 4
	/// quads over its own 25 vertices.
	fn grid_with_authored_level(level: u8) -> TestPrimitive {
		let full = TestPrimitive::wavy_grid(32);
		let coarse = TestPrimitive::wavy_grid_spanning(4, 32.0 * 0.25);
		let full_vertices = full.positions.len() as u32;
		let full_indices = full.indices.len();
		let mut authored = full;
		authored.positions.extend(&coarse.positions);
		authored
			.indices
			.extend(coarse.indices.iter().map(|index| index + full_vertices));
		authored.authored_levels = vec![AuthoredLevel {
			start: full_indices,
			level,
		}];
		authored
	}

	#[test]
	fn an_authored_level_right_after_full_detail_takes_level_one() {
		let processed = process(
			vec![VertexComponent::canonical(VertexSemantics::Position)],
			&[grid_with_authored_level(1)],
			None,
			Vec::new(),
		)
		.expect("a primitive with an authored level should bake");

		// The authored level draws only its own 25 vertices, so no level simplified from full detail comes before it.
		assert_eq!(processed.mesh.primitives[0].lods[1].vertex_count, 25);
	}

	#[test]
	fn a_missing_level_number_fills_with_simplified_levels_and_the_coarsest_seeds_the_rest() {
		let authored = grid_with_authored_level(3);

		let processed = process(
			vec![VertexComponent::canonical(VertexSemantics::Position)],
			&[authored],
			None,
			Vec::new(),
		)
		.expect("a primitive with an authored level should bake");
		let lods = &processed.mesh.primitives[0].lods;

		// The authored level draws only its own 25 vertices, which sort ahead of full detail's.
		let authored_level = lods
			.iter()
			.position(|lod| lod.vertex_count == 25)
			.expect("the authored level should bake");
		assert_eq!(
			stream_bytes(&processed, Streams::Indices(IndexStreamTypes::MeshletTriangles), authored_level as u8).len(),
			32 * 3
		);
		let authored_error = lods[authored_level].error;
		assert!(authored_error > 0.0 && authored_error.is_finite());
		// Levels 1 and 2 have no authored level, so levels simplified from full detail fill them, each with less error
		// than the authored level and at least a third more triangles.
		assert_eq!(authored_level, 3, "levels simplified from full detail should fill the gap");
		for level in 1..authored_level as u8 {
			assert!(lods[level as usize].error < authored_error);
			assert!(stream_bytes(&processed, Streams::Indices(IndexStreamTypes::MeshletTriangles), level).len() * 3 >= 32 * 3 * 4);
		}
		assert!(lods.windows(2).all(|pair| pair[0].error <= pair[1].error));
		assert_eq!(lods[0].vertex_count as usize, 33 * 33 + 25);
	}

	#[test]
	fn small_skinned_and_limited_primitives_keep_fewer_levels() {
		let level_count = |processed: ProcessedMesh| processed.mesh.primitives[0].lods.len();
		let position_layout = || vec![VertexComponent::canonical(VertexSemantics::Position)];
		let limited_to = |max_levels| {
			let settings = MeshSettings {
				lods: MeshLodSettings {
					max_levels,
					..MeshLodSettings::default()
				},
				..MeshSettings::default()
			};
			let grid = [TestPrimitive::wavy_grid(32)];
			level_count(process_with(position_layout(), &grid, None, Vec::new(), settings).unwrap())
		};

		assert_eq!(
			level_count(process(position_layout(), &[TestPrimitive::triangle()], None, Vec::new()).unwrap()),
			1
		);
		assert_eq!(limited_to(1), 1);
		assert_eq!(limited_to(2), 2);

		let grid = TestPrimitive::wavy_grid(32);
		let skin = vec![valid_vertex_skin(); grid.positions.len()];
		assert_eq!(level_count(process_skinned(grid.with_skin(0, skin)).unwrap()), 1);
	}

	#[test]
	fn lightmap_uvs_follow_every_level_and_keep_each_vertex_attributes() {
		let layout = vec![
			VertexComponent::canonical(VertexSemantics::Position),
			VertexComponent::canonical(VertexSemantics::UV),
		];
		let mut grid = TestPrimitive::wavy_grid(32);
		// Each authored UV is its vertex's x and y, so a split vertex shows whether its attributes followed it.
		grid.uvs = Some(grid.positions.iter().map(|position| [position[0], position[1]]).collect());
		let triangles = grid.indices.len() / 3;
		let settings = MeshSettings {
			lightmap_uvs: Some(LightmapUvSettings::default()),
			..MeshSettings::default()
		};
		let processed = process_with(layout, &[grid], None, Vec::new(), settings).unwrap();
		let primitive = &processed.mesh.primitives[0];

		assert!(primitive.lods.len() > 1, "lightmap UVs keep coarser levels");
		assert_eq!(level_triangles(&processed, 0).len(), triangles);
		let floats = |bytes: &[u8]| {
			bytes
				.as_chunks::<4>()
				.0
				.iter()
				.map(|bytes| f32::from_le_bytes(*bytes))
				.collect::<Vec<_>>()
		};
		for level in 0..primitive.lods.len() as u8 {
			let positions = stream_bytes(&processed, Streams::Vertices(VertexSemantics::Position), level);
			let positions = positions
				.as_chunks()
				.0
				.iter()
				.map(|stored| decode_position(stored, processed.mesh.position_step));
			let uvs = floats(stream_bytes(&processed, Streams::Vertices(VertexSemantics::UV), level));
			let lightmap_uvs = floats(stream_bytes(
				&processed,
				Streams::Vertices(VertexSemantics::LightmapUV),
				level,
			));
			assert_eq!(
				lightmap_uvs.len() / 2,
				positions.len(),
				"level {level} has a lightmap UV per vertex"
			);
			assert!(lightmap_uvs.iter().all(|value| (0.0..=1.0).contains(value)));
			let step = processed.mesh.position_step;
			for (position, uv) in positions.zip(uvs.as_chunks::<2>().0) {
				assert!(
					(0..2).all(|axis| (position[axis] - uv[axis]).abs() <= step),
					"a split vertex at {position:?} keeps its authored UV, not {uv:?}"
				);
			}
		}
	}

	#[test]
	fn texture_sourced_lightmap_uvs_are_the_texture_uvs_of_the_same_vertices() {
		let layout = vec![
			VertexComponent::canonical(VertexSemantics::Position),
			VertexComponent::canonical(VertexSemantics::UV),
		];
		// A grid whose texture UVs are its x and y, scaled into the unit square and then `repeat` times along u.
		let grid = |repeat: f32| {
			let mut grid = TestPrimitive::wavy_grid(32);
			let bound = |axis: usize| {
				grid.positions
					.iter()
					.map(|position| position[axis])
					.fold([f32::MAX, f32::MIN], |[low, high], value| [low.min(value), high.max(value)])
			};
			let [x, y] = [bound(0), bound(1)];
			grid.uvs = Some(
				grid.positions
					.iter()
					.map(|position| {
						[
							(position[0] - x[0]) / (x[1] - x[0]) * repeat,
							(position[1] - y[0]) / (y[1] - y[0]),
						]
					})
					.collect(),
			);
			grid
		};
		let texture = |grid: TestPrimitive| {
			let settings = MeshSettings {
				lightmap_uvs: Some(LightmapUvSettings {
					source: LightmapUvSource::Texture,
					..LightmapUvSettings::default()
				}),
				..MeshSettings::default()
			};
			process_with(layout.clone(), &[grid], None, Vec::new(), settings).unwrap()
		};
		let floats = |processed: &ProcessedMesh, semantic, level| {
			stream_bytes(processed, Streams::Vertices(semantic), level)
				.as_chunks::<4>()
				.0
				.iter()
				.map(|bytes| f32::from_le_bytes(*bytes))
				.collect::<Vec<_>>()
		};

		let vertices = grid(1.0).positions.len();
		let processed = texture(grid(1.0));
		assert_eq!(processed.mesh.primitives[0].vertex_count as usize, vertices, "no vertex splits");
		for level in 0..processed.mesh.primitives[0].lods.len() as u8 {
			assert_eq!(
				floats(&processed, VertexSemantics::LightmapUV, level),
				floats(&processed, VertexSemantics::UV, level),
				"level {level} keeps each vertex's texture UV as its lightmap UV"
			);
		}

		// Texture UVs that repeat past the square would clamp onto its edge, so the primitive gets generated ones.
		let repeated = texture(grid(4.0));
		let lightmap_uvs = floats(&repeated, VertexSemantics::LightmapUV, 0);
		assert!(lightmap_uvs.iter().all(|value| (0.0..=1.0).contains(value)));
		assert_ne!(lightmap_uvs, floats(&repeated, VertexSemantics::UV, 0));
	}

	#[test]
	fn positions_round_to_the_meshes_step_and_stay_whole_across_primitives() {
		// Two grids that share an edge at coordinates no step holds exactly.
		let mut left = TestPrimitive::wavy_grid(8);
		for position in &mut left.positions {
			*position = position.map(|coordinate| coordinate * 1.37 + 0.123);
		}
		let mut right = TestPrimitive::wavy_grid(8);
		right.positions = left.positions.iter().map(|&[x, y, z]| [x, y, z + 0.7]).collect();
		let authored = [left.positions.clone(), right.positions.clone()];
		let layout = vec![VertexComponent::canonical(VertexSemantics::Position)];
		let processed = process(layout, &[left, right], None, Vec::new()).unwrap();

		let step = processed.mesh.position_step;
		assert_eq!(step.log2().fract(), 0.0, "a step of {step} isn't a power of two");
		let stored = stream_bytes(&processed, Streams::Vertices(VertexSemantics::Position), 0)
			.as_chunks()
			.0;
		for (primitive, authored) in processed.mesh.primitives.iter().zip(&authored) {
			let range = primitive.stream(Streams::Vertices(VertexSemantics::Position), 0).unwrap();
			let stored = &stored[range.offset / 12..][..range.size / 12];
			for position in stored.iter().map(|stored| decode_position(stored, step)) {
				let nearest = authored.iter().any(|authored| {
					(0..3).all(|axis| f64::from(authored[axis] - position[axis]).abs() <= f64::from(step) * 0.5001)
				});
				assert!(nearest, "{position:?} isn't within half a step of an authored position");
				let sphere = primitive.bounding_sphere;
				let distance = (0..3).map(|axis| (position[axis] - sphere[axis]).powi(2)).sum::<f32>().sqrt();
				assert!(distance <= sphere[3] + 1e-6, "{position:?} leaves its primitive's sphere");
				let bounds = primitive.bounding_box;
				assert!(
					(0..3).all(|axis| {
						(bounds.min().to_array()[axis]..=bounds.max().to_array()[axis]).contains(&position[axis])
					})
				);
			}
		}
	}

	#[test]
	fn every_meshlets_sphere_contains_what_it_draws_at_every_level() {
		// Discs preserve area, so their coarser levels draw positions of their own.
		for preserve_area in [false, true] {
			let settings = MeshSettings {
				lods: MeshLodSettings {
					preserve_area: Some(preserve_area),
					..MeshLodSettings::default()
				},
				..MeshSettings::default()
			};
			let layout = vec![VertexComponent::canonical(VertexSemantics::Position)];
			let processed = process_with(layout, &[TestPrimitive::discs(10, 32)], None, Vec::new(), settings).unwrap();
			let shared = positions(&processed);
			for (level, lod) in processed.mesh.primitives[0].lods.iter().enumerate() {
				let drawn = if preserve_area && level > 0 {
					let own = stream_bytes(&processed, Streams::LevelPositions, level as u8).as_chunks().0;
					own.iter()
						.map(|stored| decode_position(stored, processed.mesh.position_step))
						.collect()
				} else {
					shared[..lod.vertex_count as usize].to_vec()
				};
				let corner = |pick: fn(f32, f32) -> f32| {
					let mut positions = drawn.iter().copied();
					let first = positions.next().unwrap();
					positions.fold(first, |corner, position| {
						std::array::from_fn(|axis| pick(corner[axis], position[axis]))
					})
				};
				let (low, high) = (corner(f32::min), corner(f32::max));
				let mut triangles = level_triangles(&processed, level as u8).into_iter();
				for record in stream_bytes(&processed, Streams::Meshlets, level as u8).as_chunks().0 {
					let record = MeshletRecord::from_bytes(record);
					let [x, y, z, radius] = record.sphere(low, high);
					for vertex in triangles.by_ref().take(record.triangle_count as usize).flatten() {
						let [vx, vy, vz] = drawn[vertex as usize];
						let distance = ((vx - x).powi(2) + (vy - y).powi(2) + (vz - z).powi(2)).sqrt();
						assert!(
							distance <= radius * 1.000_001,
							"vertex {vertex} of level {level} leaves its meshlet's sphere"
						);
					}
				}
			}
		}
	}

	#[test]
	fn full_normals_are_stored_as_authored_and_octahedral_ones_point_the_same_way() {
		let layout = || {
			[VertexSemantics::Position, VertexSemantics::Normal]
				.map(VertexComponent::canonical)
				.to_vec()
		};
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
			let processed = process_with(layout(), &[grid()], None, Vec::new(), settings).unwrap();
			let stream_type = Streams::Vertices(VertexSemantics::Normal);
			let stride = processed
				.mesh
				.streams
				.iter()
				.find(|stream| stream.stream_type == stream_type)
				.unwrap()
				.stride;
			let component = processed
				.mesh
				.vertex_components
				.iter()
				.find(|component| component.semantic == VertexSemantics::Normal);
			assert_eq!(component.unwrap().size(), Some(stride));
			let stored = stream_bytes(&processed, stream_type, 0).chunks_exact(stride);
			stored.map(decode_normal).collect::<Vec<_>>()
		};
		let (full, octahedral) = (normals(NormalPrecision::Full), normals(NormalPrecision::Octahedral));

		let mut authored = grid().normals.unwrap();
		let mut sorted = full.clone();
		authored.sort_by(|a, b| a.partial_cmp(b).unwrap());
		sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
		assert_eq!(sorted, authored);
		for (full, octahedral) in full.iter().zip(&octahedral) {
			assert!(
				(0..3).all(|axis| (full[axis] - octahedral[axis]).abs() < 1e-4),
				"{octahedral:?} isn't {full:?}"
			);
		}
	}

	#[test]
	fn skinned_primitives_and_bakes_without_lightmaps_have_no_lightmap_uvs() {
		let has_lightmap_uvs = |processed: &ProcessedMesh| {
			processed
				.mesh
				.streams
				.iter()
				.any(|stream| stream.stream_type == Streams::Vertices(VertexSemantics::LightmapUV))
		};
		let layout = vec![VertexComponent::canonical(VertexSemantics::Position)];
		let without = process(layout, &[TestPrimitive::wavy_grid(4)], None, Vec::new()).unwrap();
		assert!(!has_lightmap_uvs(&without));

		let grid = TestPrimitive::wavy_grid(4);
		let skin = vec![valid_vertex_skin(); grid.positions.len()];
		let settings = MeshSettings {
			lightmap_uvs: Some(LightmapUvSettings::default()),
			..MeshSettings::default()
		};
		let skinned = process_with(
			skinned_layout(),
			&[grid.with_skin(0, skin)],
			Some(test_skeleton(1)),
			vec![test_skin(SkinJoint::Node(0))],
			settings,
		)
		.unwrap();
		assert!(!has_lightmap_uvs(&skinned));
	}

	/// Returns the bytes of one stream at one level of a mesh that was processed from a single primitive.
	fn stream_bytes(processed: &ProcessedMesh, stream_type: Streams, level: u8) -> &[u8] {
		let stream = processed
			.mesh
			.streams
			.iter()
			.find(|stream| stream.stream_type == stream_type && stream.level == level)
			.expect("processed mesh should hold the stream");
		&processed.buffer[stream.offset..stream.offset + stream.size]
	}

	fn process(
		layout: Vec<VertexComponent>,
		primitives: &[TestPrimitive],
		skeleton: Option<ReferenceModel<SkeletonModel>>,
		skins: Vec<SkinBinding>,
	) -> Result<ProcessedMesh, MeshProcessingError> {
		process_with(layout, primitives, skeleton, skins, MeshSettings::default())
	}

	fn process_with(
		layout: Vec<VertexComponent>,
		primitives: &[TestPrimitive],
		skeleton: Option<ReferenceModel<SkeletonModel>>,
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
		Ok(processor.finish(&[test_material()]))
	}

	/// Processes one primitive with the skinned layout, a one-node skeleton, and one skin bound to that node.
	fn process_skinned(primitive: TestPrimitive) -> Result<ProcessedMesh, MeshProcessingError> {
		process(
			skinned_layout(),
			&[primitive],
			Some(test_skeleton(1)),
			vec![test_skin(SkinJoint::Node(0))],
		)
	}

	fn skinned_layout() -> Vec<VertexComponent> {
		vec![
			VertexComponent::canonical(VertexSemantics::Position),
			VertexComponent::canonical(VertexSemantics::Joints),
			VertexComponent::canonical(VertexSemantics::Weights),
		]
	}

	fn valid_vertex_skin() -> VertexSkin {
		VertexSkin {
			joints: [0; 4],
			weights: [1.0, 0.0, 0.0, 0.0],
		}
	}

	fn test_skeleton(node_count: usize) -> ReferenceModel<SkeletonModel> {
		ReferenceModel::new(
			"skeletons/test.skeleton",
			0,
			0,
			&SkeletonModel {
				nodes: (0..node_count)
					.map(|index| SkeletonNode {
						name: None,
						parent: index.checked_sub(1).map(|parent| parent as u32),
						rest_local: LocalTransform::identity(),
					})
					.collect(),
				root_bone: None,
			},
			None,
		)
	}

	fn test_skin(joint: SkinJoint) -> SkinBinding {
		SkinBinding {
			entries: vec![SkinPaletteEntry {
				joint,
				adjusted_inverse_bind_matrix: math::AffineMatrix::identity(),
			}],
		}
	}

	fn test_material() -> ReferenceModel<VariantModel> {
		variant("materials/test.variant")
	}

	/// Returns a material that cuts out the surface where its opacity falls below half, as foliage does.
	fn masked_material() -> ReferenceModel<VariantModel> {
		ReferenceModel::new_serialized(
			"materials/leaf.variant",
			0,
			0,
			crate::to_vec(&VariantModel {
				material: ReferenceModel::new_serialized("materials/leaf.material", 0, 0, Vec::new(), None),
				variables: Vec::new(),
				alpha_mode: AlphaMode::Mask(0.5),
				double_sided: true,
				displacement_bound: 0.0,
			})
			.expect("variant should serialize"),
			None,
		)
	}

	fn variant(id: &str) -> ReferenceModel<VariantModel> {
		ReferenceModel::new_serialized(
			id,
			0,
			0,
			crate::to_vec(&VariantModel {
				material: ReferenceModel::new_serialized("materials/test.material", 0, 0, Vec::new(), None),
				variables: Vec::new(),
				alpha_mode: AlphaMode::Opaque,
				double_sided: false,
				displacement_bound: 0.0,
			})
			.expect("variant should serialize"),
			None,
		)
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
		/// Where each authored coarser level starts in `indices`.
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

		/// Returns a rippled square surface of `side` by `side` quads, z = 0.5 sin(x) cos(y).
		///
		/// The ripples make simplification cost measurable error; a flat grid would simplify for free.
		fn wavy_grid(side: u32) -> Self {
			Self::wavy_grid_spanning(side, side as f32 * 0.25)
		}

		/// Returns the surface of [`Self::wavy_grid`] over a square `extent` wide, sampled by `side` by `side` quads.
		fn wavy_grid_spanning(side: u32, extent: f32) -> Self {
			let step = extent / side as f32;
			let mut positions = Vec::new();
			for row in 0..=side {
				for column in 0..=side {
					let (x, y) = (column as f32 * step, row as f32 * step);
					positions.push([x, y, 0.5 * x.sin() * y.cos()]);
				}
			}
			let mut indices = Vec::new();
			for row in 0..side {
				for column in 0..side {
					let corner = row * (side + 1) + column;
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

		/// Returns a `side` by `side` field of flat discs one unit across, [`DISC_SPACING`] apart, each a fan of
		/// `segments` triangles around its center, the way a plant's leaf cards are separate pieces.
		fn discs(side: u32, segments: u32) -> Self {
			let (mut positions, mut indices) = (Vec::new(), Vec::new());
			for disc in 0..side * side {
				let center = [(disc % side) as f32 * DISC_SPACING, (disc / side) as f32 * DISC_SPACING, 0.0];
				let first = positions.len() as u32;
				positions.push(center);
				for segment in 0..segments {
					let angle = segment as f32 / segments as f32 * std::f32::consts::TAU;
					positions.push([center[0] + 0.5 * angle.cos(), center[1] + 0.5 * angle.sin(), 0.0]);
				}
				for segment in 0..segments {
					indices.extend([first, first + 1 + segment, first + 1 + (segment + 1) % segments]);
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
			Ok(self
				.positions
				.iter()
				.copied()
				.map(|position| Ok(math::Point::from_array(position))))
		}

		fn normals(
			&self,
		) -> Result<Option<impl ExactSizeIterator<Item = Result<math::Vector<ModelSpace>, Self::Error>> + '_>, Self::Error> {
			Ok(self
				.normals
				.as_deref()
				.map(|values| values.iter().copied().map(|normal| Ok(math::Vector::from_array(normal)))))
		}

		fn uvs(&self) -> Result<Option<impl ExactSizeIterator<Item = Result<[f32; 2], Self::Error>> + '_>, Self::Error> {
			Ok(self.uvs.as_deref().map(|values| values.iter().copied().map(Ok)))
		}

		fn vertex_skin(
			&self,
		) -> Result<Option<impl ExactSizeIterator<Item = Result<VertexSkin, Self::Error>> + '_>, Self::Error> {
			Ok(self.vertex_skin.as_deref().map(|values| values.iter().copied().map(Ok)))
		}
	}
}
