mod describe;
mod error;
mod handler;
mod material;
mod mesh;
mod scene;
mod skeleton;

pub(crate) use describe::describe_fbx;
pub(crate) use error::*;
pub use handler::FBXAssetHandler;
pub(crate) use handler::*;
pub(crate) use material::*;
pub(crate) use mesh::*;
pub(crate) use scene::*;
pub(crate) use skeleton::*;

#[cfg(test)]
mod tests {
	use std::alloc::{Allocator, Global};

	use super::super::test_helpers::{
		assert_close, assert_matrix_close, generated_rgba8_png, model_asset_manager, next_run_with, stored_model,
	};
	use super::{
		FBXAssetHandler, FbxAuthoredLevelNotes, FbxCulledPolygonCounts, FbxImportError, FbxLevelScene, FbxMeshProcessingError,
		MaterialKey, authored_stage_starts, decode_fbx_texture_image, fbx_material, fbx_stage_scenes, fbx_stages,
		fbx_texture_source_path, import_fbx_animation, import_fbx_mesh_session, import_fbx_skeleton, import_fbx_skin_binding,
		load_fbx_scene, matrix_to_affine, resolve_fbx_texture_path, select_fbx_skin, skin_weights, used_material_keys,
	};
	#[cfg(debug_assertions)]
	use crate::{
		ProcessedAsset,
		asset::{ResourceTraceLevel, handler::AssetHandler, handler::BakeContext, handler::LoadErrors},
	};
	use crate::{
		Link,
		asset::{ResourceId, manager::AssetManager},
		r#async,
		formats::bemx::{self, import::ImportedMaterial},
		processing::processors::mesh::{MeshSettings, ProcessedMesh},
		resources::{
			geometry::{
				animation::{Animation, RotationCurve, TranslationCurve},
				mesh::MeshModel,
				skeleton::{SkeletonModel, SkinJoint},
			},
			image::Image,
			shading::material::{MaterialModel, ValueModel, VariantModel},
			geometry::streams::{decode_position, visit_triangles},
		},
		types::{AlphaMode, Formats, Gamma, IndexStreamTypes, Streams, VertexSemantics},
	};

	const TRIANGLE_MOVE_FBX: &[u8] = include_bytes!("../../../test_data/triangle_move_ascii.fbx");
	const ANIMATION_ONLY_FBX: &[u8] = include_bytes!("../../../test_data/animation_only_ascii.fbx");
	const DEGENERATE_QUAD_FBX: &[u8] = include_bytes!("../../../test_data/degenerate_quad_ascii.fbx");
	const MATERIAL_FACTORS_FBX: &[u8] = include_bytes!("../../../test_data/material_factors_ascii.fbx");
	const TEXTURED_MATERIAL_FBX: &[u8] = include_bytes!("../../../test_data/textured_material_ascii.fbx");
	const SKINNED_TRIANGLE_FBX: &[u8] = include_bytes!("../../../test_data/skinned_triangle_ascii.fbx");
	const SHARED_EDGE_UV_SEAM_FBX: &[u8] = include_bytes!("../../../test_data/shared_edge_uv_seam_ascii.fbx");
	const LEAF_LOD0_FBX: &[u8] = include_bytes!("../../../test_data/leaf_lod0_ascii.fbx");
	const LEAF_LOD1_FBX: &[u8] = include_bytes!("../../../test_data/leaf_lod1_ascii.fbx");
	const LEAF_LOD2_FBX: &[u8] = include_bytes!("../../../test_data/leaf_lod2_ascii.fbx");

	fn load(bytes: &[u8], name: &str) -> ufbx::SceneRoot {
		load_fbx_scene(bytes, name).unwrap()
	}

	fn fbx_asset_manager(files: &[(&'static str, &[u8])]) -> AssetManager {
		model_asset_manager(files, FBXAssetHandler::default())
	}

	fn texture_id(scene: &ufbx::Scene, name: &str) -> u32 {
		scene
			.textures
			.iter()
			.find(|texture| texture.element.name.as_ref() == name)
			.unwrap()
			.element
			.typed_id
	}

	fn first_skinned_mesh(scene: &ufbx::Scene) -> (&ufbx::Node, &ufbx::SkinDeformer) {
		let mesh_node = scene.nodes.iter().find(|node| node.mesh.is_some()).unwrap();
		let skin = select_fbx_skin(mesh_node.mesh.as_ref().unwrap()).unwrap().unwrap();
		(mesh_node, skin)
	}

	fn node_globals(scene: &ufbx::Scene, source_to_skeleton: &[u32], node_count: usize) -> Vec<math::AffineMatrix> {
		let mut globals = vec![math::AffineMatrix::identity(); node_count];
		for node in &scene.nodes {
			let mapped = source_to_skeleton[node.element.typed_id as usize] as usize;
			globals[mapped] = matrix_to_affine(&node.node_to_world).unwrap();
		}
		globals
	}

	fn opaque_variant_model() -> VariantModel {
		VariantModel {
			material: Link::<MaterialModel>::new("materials/test.material"),
			domain: String::new(),
			variables: Vec::new(),
			alpha_mode: AlphaMode::Opaque,
			double_sided: false,
			displacement_bound: 0.0,
		}
	}

	fn import_test_fbx_meshes<'a>(
		scene: &ufbx::Scene,
		skeleton: Option<Link<SkeletonModel>>,
		source_to_skeleton: &[u32],
		allocator: &'a dyn Allocator,
	) -> Result<ProcessedMesh, FbxMeshProcessingError> {
		import_test_fbx_levels(scene, &[], skeleton, source_to_skeleton, allocator).map(|(processed, _)| processed)
	}

	fn import_test_fbx_levels<'a>(
		scene: &ufbx::Scene,
		levels: &[FbxLevelScene<'_>],
		skeleton: Option<Link<SkeletonModel>>,
		source_to_skeleton: &[u32],
		allocator: &'a dyn Allocator,
	) -> Result<(ProcessedMesh, FbxAuthoredLevelNotes), FbxMeshProcessingError> {
		let mut notes = FbxAuthoredLevelNotes::default();
		let starts = authored_stage_starts(scene, levels)?;
		let scenes = fbx_stage_scenes("model.fbx", scene, levels, &starts);
		let keys: Vec<_> = scenes.iter().map(|stage| used_material_keys(stage.scene, allocator)).collect();
		let materials: Vec<_> = scenes
			.iter()
			.zip(&keys)
			.flat_map(|(FbxLevelScene { scene, .. }, keys)| {
				keys.iter().map(move |&key| match key {
					MaterialKey::Default => test_material("default"),
					MaterialKey::Material(id) => test_material(scene.materials[id as usize].element.name.as_ref()),
				})
			})
			.collect();
		let session = import_fbx_mesh_session(
			&fbx_stages(&scenes, levels, &starts, &keys),
			skeleton,
			source_to_skeleton,
			allocator,
			&mut FbxCulledPolygonCounts::default(),
			MeshSettings::default(),
			&mut notes,
		)?;
		Ok((session.finish(&materials, &[]), notes))
	}

	#[cfg(debug_assertions)]
	struct TestVariantAssetHandler;

	#[cfg(debug_assertions)]
	impl AssetHandler for TestVariantAssetHandler {
		fn can_handle(&self, resource_type: &str) -> bool {
			resource_type == "variant"
		}

		async fn bake<'a>(&'a self, context: BakeContext<'a>, id: ResourceId<'a>) -> Result<(), LoadErrors> {
			context
				.store(ProcessedAsset::new(id, opaque_variant_model()), &[])
				.await
				.map(drop)
		}
	}

	#[test]
	fn imports_triangulated_mesh_attributes_and_meter_scaled_bounds() {
		let scene = load(TRIANGLE_MOVE_FBX, "triangle_move.fbx");
		let processed = import_test_fbx_meshes(&scene, None, &[], &Global).unwrap();

		assert!(processed.mesh.skeleton.is_none());
		assert!(processed.mesh.skins.is_empty());
		assert_eq!(processed.mesh.primitives.len(), 1);
		assert_eq!(processed.mesh.primitives[0].vertex_count, 3);
		for semantic in [VertexSemantics::Position, VertexSemantics::Normal, VertexSemantics::UV] {
			assert!(processed.mesh.vertex_components.iter().any(|c| c.semantic == semantic));
		}

		let bounds = processed.mesh.primitives[0].bounding_box;
		assert_eq!(bounds.min().to_array(), [0.0, 0.0, 0.0]);
		assert_close([bounds.max().x(), bounds.max().y()], [0.01, 0.01]);
		assert_eq!(bounds.max().z(), 0.0);
		// FBX UVs start at the bottom left; texture coordinates start at the top left. Importing turns the triangle's
		// winding around, and vertices are stored in the order its corners use them.
		let uvs = primitive_f32_values::<2>(&processed, 0, VertexSemantics::UV);
		assert_eq!(uvs, [[0.0, 1.0], [0.25, 0.0], [1.0, 0.75]]);
	}

	#[test]
	fn a_mesh_without_normals_stores_them_only_where_the_file_marks_smoothing() {
		let source = std::str::from_utf8(SHARED_EDGE_UV_SEAM_FBX).unwrap();
		let start = source.find("LayerElementNormal: 0").unwrap();
		let end = source.find("LayerElementUV: 0").unwrap();
		for (smoothing, stores_normals) in [(None, false), (Some("0,0"), false), (Some("1,1"), true)] {
			let layer = smoothing.map_or(String::new(), |faces| {
				format!(
					"LayerElementSmoothing: 0 {{\nVersion: 102\nName: \"\"\nMappingInformationType: \"ByPolygon\"\nReferenceInformationType: \"Direct\"\nSmoothing: *2 {{\na: {faces}\n}}\n}}\n"
				)
			});
			let kind = if smoothing.is_some() {
				"LayerElementSmoothing"
			} else {
				"LayerElementUnknown"
			};
			let source = [&source[..start], &layer, &source[end..]]
				.concat()
				.replace("\"LayerElementNormal\"", &format!("\"{kind}\""));
			let scene = load_fbx_scene(source.as_bytes(), "bare.fbx").expect("the edited fixture should parse");

			let processed = import_test_fbx_meshes(&scene, None, &[], &Global).expect("a mesh without normals should import");

			let stores = |semantic| processed.mesh.primitives[0].stream(Streams::Vertices(semantic), 0).is_some();
			assert_eq!(stores(VertexSemantics::Normal), stores_normals, "smoothing {smoothing:?}");
			assert!(stores(VertexSemantics::UV));
			// The faces share the vertices that only a normal could have split.
			assert_eq!(processed.mesh.primitives[0].vertex_count, 5);
		}
	}

	#[test]
	fn discards_degenerate_polygons_without_rejecting_valid_mesh_geometry() {
		let scene = load(DEGENERATE_QUAD_FBX, "degenerate_quad.fbx");
		let processed = import_test_fbx_meshes(&scene, None, &[], &Global).unwrap();
		assert_eq!(processed.mesh.primitives[0].vertex_count, 3);
		assert_eq!(primitive_triangle_indices(&processed, 0).len(), 3);
	}

	#[test]
	fn corners_with_equal_vertex_data_import_as_one_vertex_and_seams_stay_split() {
		let scene = load(SHARED_EDGE_UV_SEAM_FBX, "shared_edge_uv_seam.fbx");
		let processed = import_test_fbx_meshes(&scene, None, &[], &Global).unwrap();

		assert_eq!(processed.mesh.primitives[0].vertex_count, 5);
		assert_eq!(primitive_triangle_indices(&processed, 0).len(), 6);
		let mut uvs = primitive_f32_values::<2>(&processed, 0, VertexSemantics::UV);
		uvs.sort_by(|a, b| a.partial_cmp(b).unwrap());
		assert_eq!(uvs, [[0.0, 0.0], [0.0, 1.0], [0.5, 0.0], [1.0, 0.0], [1.0, 1.0]]);
	}

	#[test]
	fn zero_tangents_and_bitangents_import_as_unit_frames_along_the_surface() {
		// Adds a tangent and a bitangent layer beside the fixture's normals of +Z: the first face's are authored and
		// the second's are zero, as exporters write them where a face's UVs have no area.
		let layer = |kind: &str, values: &str, authored: &str| {
			format!(
				"LayerElement{kind}: 0 {{\nVersion: 101\nName: \"\"\nMappingInformationType: \"ByPolygonVertex\"\nReferenceInformationType: \"Direct\"\n{values}: *18 {{\na: {authored},{authored},{authored},0,0,0,0,0,0,0,0,0\n}}\n}}\n"
			)
		};
		let entry = |kind: &str| format!("LayerElement: {{\nType: \"LayerElement{kind}\"\nTypedIndex: 0\n}}\n");
		let layers = layer("Tangent", "Tangents", "1,0,0") + &layer("Binormal", "Binormals", "0,1,0");
		let source = std::str::from_utf8(SHARED_EDGE_UV_SEAM_FBX)
			.unwrap()
			.replace("LayerElementUV: 0 {", &(layers + "LayerElementUV: 0 {"))
			.replacen("LayerElement: {", &(entry("Tangent") + &entry("Binormal") + "LayerElement: {"), 1);
		let scene = load(source.as_bytes(), "zero_tangents.fbx");

		let processed = import_test_fbx_meshes(&scene, None, &[], &Global).expect("zero tangents should import");

		let tangents = primitive_f32_values::<4>(&processed, 0, VertexSemantics::Tangent);
		let bitangents = primitive_f32_values::<3>(&processed, 0, VertexSemantics::BiTangent);
		assert_eq!([tangents.len(), bitangents.len()], [6; 2]);
		let dot = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f32>();
		for (tangent, bitangent) in tangents.iter().zip(&bitangents) {
			let tangent = &tangent[..3];
			assert_close([dot(tangent, tangent), dot(bitangent, bitangent)], [1.0, 1.0]);
			// Every normal lies along Z.
			assert_close([tangent[2], bitangent[2]], [0.0, 0.0]);
			assert_close([dot(tangent, bitangent)], [0.0]);
		}
	}

	#[test]
	fn a_level_file_with_other_materials_takes_over_from_the_levels_before_it() {
		let scene = load(LEAF_LOD0_FBX, "leaf_LOD0.fbx");
		let lod1 = load(LEAF_LOD1_FBX, "leaf_LOD1.fbx");
		let lod2 = load(LEAF_LOD2_FBX, "leaf_LOD2.fbx");

		let (processed, notes) = import_test_fbx_levels(
			&scene,
			&[
				FbxLevelScene { id: "leaf_LOD1.fbx", level: 1, scene: &lod1 },
				FbxLevelScene { id: "leaf_LOD2.fbx", level: 2, scene: &lod2 },
			],
			None,
			&[],
			&Global,
		)
		.unwrap();
		let alone = import_test_fbx_meshes(&scene, None, &[], &Global).unwrap();
		let [leaf, billboard] = &processed.mesh.primitives[..] else {
			panic!("expected 2 primitives, got {}", processed.mesh.primitives.len());
		};

		assert_eq!(leaf.vertex_count, alone.mesh.primitives[0].vertex_count + 4);
		assert_eq!(leaf.lods.len(), 2);
		assert_eq!(leaf.lods[1].vertex_count, 4);
		assert_close([leaf.lods[1].error], [0.002]);
		assert!(notes.warnings.is_empty(), "{:?}", notes.warnings);
		assert_ne!(leaf.material, billboard.material);
		let takeover = leaf.replaced_at.unwrap();
		assert!(takeover >= leaf.lods[1].error);
		assert_eq!(billboard.replaced_at, None);
		assert_eq!(billboard.lods[0].error, takeover);
		assert_eq!(leaf.bounding_sphere, billboard.bounding_sphere);
		assert!(notes.info.iter().any(|n| n.contains("leaf_LOD2.fbx") && n.contains("take over")));
	}

	#[test]
	fn normalizes_handedness_and_mirrored_instance_winding_before_mesh_processing() {
		let fixture = std::str::from_utf8(MATERIAL_FACTORS_FBX).unwrap();
		let right_handed = fixture.replace(
			"P: \"FrontAxisSign\", \"int\", \"Integer\", \"\",-1",
			"P: \"FrontAxisSign\", \"int\", \"Integer\", \"\",1",
		);
		let mirrored = fixture.replace(
			"P: \"Lcl Scaling\", \"Lcl Scaling\", \"\", \"A\",1,1,1",
			"P: \"Lcl Scaling\", \"Lcl Scaling\", \"\", \"A\",-1,1,1",
		);
		assert_ne!(right_handed, fixture);
		assert_ne!(mirrored, fixture);

		let base_scene = load(MATERIAL_FACTORS_FBX, "base.fbx");
		let right_handed_scene = load(right_handed.as_bytes(), "right_handed.fbx");
		let mirrored_scene = load(mirrored.as_bytes(), "mirrored.fbx");

		assert!(!right_handed_scene.meshes[0].reversed_winding);
		let base_area = first_clockwise_triangle_area(&base_scene);
		assert!(base_area.abs() > f32::EPSILON);
		assert_eq!(first_clockwise_triangle_area(&right_handed_scene).signum(), base_area.signum());
		assert_eq!(first_clockwise_triangle_area(&mirrored_scene).signum(), base_area.signum());
	}

	#[test]
	fn imports_named_and_indexed_animation_fragments_with_zero_based_seconds() {
		let scene = load(TRIANGLE_MOVE_FBX, "triangle_move.fbx");
		let imported = import_fbx_skeleton(&scene).unwrap();
		let skeleton = test_skeleton();

		let named = import_fbx_animation(&scene, "animations/MoveX", skeleton.clone(), &imported.source_to_skeleton).unwrap();
		for fragment in ["animations/0", "animation"] {
			let anim = import_fbx_animation(&scene, fragment, skeleton.clone(), &imported.source_to_skeleton).unwrap();
			assert_eq!(anim.name, named.name);
		}
		assert_eq!(named.name.as_deref(), Some("MoveX"));
		assert!((named.duration - 1.0).abs() < f32::EPSILON);
		assert_eq!(named.frame_rate, Some(30.0));

		let track = named.tracks.iter().find(|t| t.translation.is_some()).unwrap();
		let Some(TranslationCurve::Linear { times, values }) = &track.translation else {
			panic!("expected linear translation curve");
		};
		assert_eq!((times.first().copied(), times.last().copied()), (Some(0.0), Some(1.0)));
		assert!((values.last().unwrap().x() - 0.02).abs() < 1.0e-6);
		assert!(matches!(
			import_fbx_animation(&scene, "mesh", skeleton, &imported.source_to_skeleton),
			Err(FbxImportError::UnsupportedFragment(_))
		));
	}

	#[test]
	fn imports_skinned_hierarchy_binding_weights_and_remapped_rotation_track() {
		let scene = load(SKINNED_TRIANGLE_FBX, "skinned_triangle.fbx");
		let imported = import_fbx_skeleton(&scene).unwrap();
		let root = ufbx::find_node(&scene, "RootJoint").unwrap();
		let child = ufbx::find_node(&scene, "ChildJoint").unwrap();
		let root_index = imported.source_to_skeleton[root.element.typed_id as usize];
		let child_index = imported.source_to_skeleton[child.element.typed_id as usize];
		assert!(root_index < child_index);
		assert_eq!(imported.model.nodes[child_index as usize].parent, Some(root_index));

		let (mesh_node, skin) = first_skinned_mesh(&scene);
		let mesh_node_index = imported.source_to_skeleton[mesh_node.element.typed_id as usize];
		let (binding, fallback_joint) = import_fbx_skin_binding(mesh_node, skin, &imported.source_to_skeleton).unwrap();
		assert_eq!(fallback_joint, None);
		assert_eq!(
			binding.entries.iter().map(|e| e.joint).collect::<Vec<_>>(),
			[SkinJoint::Node(root_index), SkinJoint::Node(child_index)]
		);

		let globals = node_globals(&scene, &imported.source_to_skeleton, imported.model.nodes.len());
		let mut palette = vec![math::AffineMatrix::identity(); binding.entries.len()];
		binding.write_matrix_palette(&globals, &mut palette).unwrap();
		let flattened_inverse = ufbx::matrix_invert(&mesh_node.geometry_to_world);
		for (matrix, cluster) in palette.into_iter().zip(&skin.clusters) {
			let expected = ufbx::matrix_mul(&cluster.geometry_to_world, &flattened_inverse);
			assert_matrix_close(matrix, matrix_to_affine(&expected).unwrap());
		}

		let (joints, weights) = skin_weights(skin, 1, fallback_joint).unwrap();
		assert_eq!(&joints[..2], &[1, 0]);
		assert_close([weights[0], weights[1]], [0.75, 0.25]);

		let skeleton = test_skeleton();
		let processed = import_test_fbx_meshes(&scene, Some(skeleton.clone()), &imported.source_to_skeleton, &Global).unwrap();
		assert_eq!(processed.mesh.skeleton.as_ref().map(|v| v.id()), Some(skeleton.id()));
		assert_eq!(processed.mesh.skins.len(), 1);
		assert_eq!((processed.mesh.primitives[0].transform_node, processed.mesh.primitives[0].skin), (Some(mesh_node_index), Some(0)));

		let animation = import_fbx_animation(&scene, "animations/Bend", skeleton, &imported.source_to_skeleton).unwrap();
		let track = animation.tracks.iter().find(|t| t.node == child_index).unwrap();
		let Some(RotationCurve::Linear { times, values }) = &track.rotation else {
			panic!("expected linear quaternion curve");
		};
		assert_eq!((times.first().copied(), times.last().copied()), (Some(0.0), Some(1.0)));
		assert_ne!(values.first(), values.last());
	}

	#[test]
	fn routes_unweighted_vertices_to_the_animated_mesh_node() {
		let fixture = std::str::from_utf8(SKINNED_TRIANGLE_FBX).unwrap();
		let without_last_weight = fixture.replace(
			"Indexes: *2 {\n            a: 1,2\n        }\n        Weights: *2 {\n            a: 0.75,1\n        }",
			"Indexes: *1 {\n            a: 1\n        }\n        Weights: *1 {\n            a: 0.75\n        }",
		);
		assert_ne!(without_last_weight, fixture);

		let scene = load(without_last_weight.as_bytes(), "unweighted_triangle.fbx");
		let imported = import_fbx_skeleton(&scene).unwrap();
		let (mesh_node, skin) = first_skinned_mesh(&scene);
		let (binding, fallback_joint) = import_fbx_skin_binding(mesh_node, skin, &imported.source_to_skeleton).unwrap();

		let fallback_joint = fallback_joint.unwrap();
		let mesh_node_index = imported.source_to_skeleton[mesh_node.element.typed_id as usize];
		assert_eq!(binding.entries[fallback_joint as usize].joint, SkinJoint::Node(mesh_node_index));

		let mut globals = node_globals(&scene, &imported.source_to_skeleton, imported.model.nodes.len());
		let mut palette = vec![math::AffineMatrix::identity(); binding.entries.len()];
		binding.write_matrix_palette(&globals, &mut palette).unwrap();
		assert_matrix_close(palette[fallback_joint as usize], math::AffineMatrix::identity());

		// Moving the mesh node after bind must move the fallback palette entry instead of freezing the vertex.
		let mut moved = globals[mesh_node_index as usize].columns();
		moved[3][0] += 1.0;
		globals[mesh_node_index as usize] = math::AffineMatrix::from_columns(moved);
		binding.write_matrix_palette(&globals, &mut palette).unwrap();
		assert!((palette[fallback_joint as usize].columns()[3][0] - 1.0).abs() < 1.0e-6);

		let (joints, weights) = skin_weights(skin, 2, Some(fallback_joint)).unwrap();
		assert_eq!((joints[0], weights), (fallback_joint, [1.0, 0.0, 0.0, 0.0]));
	}

	#[test]
	fn accepts_pure_dual_quaternion_and_rejects_blended_or_multiple_skin_deformers() {
		let fixture = std::str::from_utf8(SKINNED_TRIANGLE_FBX).unwrap();

		let dq = fixture.replace("SkinningType: \"Linear\"", "SkinningType: \"DualQuaternion\"");
		assert_ne!(dq, fixture);
		assert!(select_fbx_skin(&load(dq.as_bytes(), "dq.fbx").meshes[0]).unwrap().is_some());

		let blended = fixture.replace("SkinningType: \"Linear\"", "SkinningType: \"Blend\"");
		assert_ne!(blended, fixture);
		assert!(matches!(
			select_fbx_skin(&load(blended.as_bytes(), "blended.fbx").meshes[0]),
			Err(FbxImportError::UnsupportedBlendedDualQuaternionSkinning)
		));

		let extra_skin = "    Deformer: 1300, \"Deformer::ExtraSkin\", \"Skin\" {\n        Version: 101\n        Link_DeformAcuracy: 50\n        SkinningType: \"Linear\"\n    }\n\n";
		let multiple = fixture
			.replace(
				"    Deformer: 1301, \"Deformer::TriangleSkin\", \"Skin\" {",
				&format!("{extra_skin}    Deformer: 1301, \"Deformer::TriangleSkin\", \"Skin\" {{"),
			)
			.replace("    C: \"OO\",1301,1001", "    C: \"OO\",1300,1001\n    C: \"OO\",1301,1001");
		assert_ne!(multiple, fixture);
		assert!(matches!(
			select_fbx_skin(&load(multiple.as_bytes(), "multi.fbx").meshes[0]),
			Err(FbxImportError::MultipleSkinDeformers)
		));
	}

	#[test]
	fn preserves_explicit_opacity_and_diffuse_textures_for_legacy_phong_materials() {
		let scene = load(MATERIAL_FACTORS_FBX, "material_factors.fbx");
		let phong = ufbx::find_material(&scene, "FactoredPhong").unwrap();
		let metal_rough = ufbx::find_material(&scene, "FactoredMetalRough").unwrap();
		let diffuse_texture = phong.pbr.base_color.texture.as_ref().unwrap();

		assert!(!phong.pbr.opacity.has_value);
		assert_eq!(phong.element.props.find_prop("Opacity").unwrap().value_vec4.x, 1.0);

		let phong_material = fbx_material(Some(phong)).unwrap();
		let (base_color, metallic, roughness, emission) = material_values(&phong_material);
		assert_close(base_color, [0.2, 0.1, 0.05, 1.0]);
		assert_close([metallic, roughness], [0.0, 0.6]);
		assert_close(emission, [0.2, 0.6, 1.0]);
		assert_eq!(phong_material.alpha_mode, AlphaMode::Opaque);
		assert_eq!(phong_material.images, [("base_color".to_owned(), diffuse_texture.element.typed_id)]);

		let pbr_material = fbx_material(Some(metal_rough)).unwrap();
		let (base_color, metallic, roughness, emission) = material_values(&pbr_material);
		assert_close(base_color, [0.25, 0.5, 0.75, 0.4]);
		assert_close([metallic, roughness], [0.65, 0.35]);
		assert_close(emission, [0.05, 0.1, 0.15]);

		let processed = import_test_fbx_meshes(&scene, None, &[], &Global).unwrap();
		let material_ids: Vec<_> = processed
			.mesh
			.primitives
			.iter()
			.map(|p| processed.mesh.materials[p.material as usize].id().as_ref().to_string())
			.collect();
		assert_eq!(processed.mesh.primitives.len(), 2);
		assert!(material_ids.iter().any(|id| id.ends_with("FactoredPhong.variant")));
		assert!(material_ids.iter().any(|id| id.ends_with("FactoredMetalRough.variant")));
	}

	#[test]
	fn resolves_windows_fbx_texture_paths_and_decodes_external_images() {
		let scene = load(MATERIAL_FACTORS_FBX, "materials/material_factors.fbx");
		let texture = ufbx::find_material(&scene, "FactoredPhong")
			.unwrap()
			.pbr
			.base_color
			.texture
			.as_ref()
			.unwrap();
		let path = fbx_texture_source_path(texture).unwrap();
		assert_eq!(path, "textures\\factored_diffuse.png");
		assert_eq!(
			resolve_fbx_texture_path(ResourceId::new("materials/material_factors.fbx"), path).unwrap(),
			"materials/textures/factored_diffuse.png"
		);

		let encoded = generated_rgba8_png(1, 1, &[255, 64, 32, 255]);
		let (pixels, width, height) = decode_fbx_texture_image(&encoded).unwrap();
		assert_eq!((width, height, pixels.len()), (1, 1, 4));
	}

	#[r#async::test]
	async fn a_material_fragment_bakes_that_material_without_the_mesh() {
		let bake = |id: String| async move {
			let png = generated_rgba8_png(1, 1, &[255, 64, 32, 255]);
			let asset_manager = fbx_asset_manager(&[
				("material_factors.fbx", MATERIAL_FACTORS_FBX),
				("textures/factored_diffuse.png", &png),
			]);
			let result = asset_manager.bake(&id).await;
			(result, asset_manager.memory_storage().get_resources())
		};

		let (_, resources) = bake("material_factors.fbx".to_string()).await;
		let variant_id = resources
			.iter()
			.find(|r| r.class == "Variant" && r.id.ends_with("FactoredPhong.variant"))
			.unwrap()
			.id
			.clone();

		let (result, resources) = bake(variant_id.clone()).await;
		result.unwrap();
		let mut classes: Vec<_> = resources.iter().map(|r| r.class.as_str()).collect();
		classes.sort();
		assert_eq!(classes, ["Image", "Material", "Shader", "Variant"]);
		assert!(resources.iter().any(|r| r.id == variant_id));

		let (result, _) = bake(variant_id.trim_end_matches(".variant").to_string()).await;
		assert!(result.is_err());
	}

	#[r#async::test]
	async fn a_level_file_after_a_missing_one_keeps_its_level() {
		let asset_manager = fbx_asset_manager(&[
			("leaf_LOD0.fbx", LEAF_LOD0_FBX),
			("leaf_LOD2.fbx", LEAF_LOD1_FBX),
			("leaf_LOD0.fbx.bead", br#"{ "lods": { "authored": "{name}_LOD{level}" } }"#),
		]);
		let mesh: Link<MeshModel> = asset_manager.bake_if_not_exists("leaf_LOD0.fbx").await.unwrap();
		let mesh = stored_model::<MeshModel>(&asset_manager, &mesh);
		let lods = &mesh.primitives[0].lods;
		assert_eq!(lods.last().map(|lod| lod.vertex_count), Some(4));
		assert!(lods.len() <= 3);
	}

	#[r#async::test]
	async fn a_mesh_file_draws_its_levels_with_the_materials_their_files_bring() {
		let mut asset_manager = fbx_asset_manager(&[
			("fine.fbx", LEAF_LOD0_FBX),
			("coarse.fbx", LEAF_LOD1_FBX),
			("billboard.fbx", LEAF_LOD2_FBX),
			(
				"leaf.mesh.bead",
				br#"{ "source": "fine.fbx", "levels": ["coarse.fbx", "billboard.fbx"] }"#,
			),
			("gap.mesh.bead", br#"{ "source": "fine.fbx", "levels": [null, "coarse.fbx"] }"#),
			("lost.mesh.bead", br#"{ "source": "fine.fbx", "levels": ["moved.fbx"] }"#),
		]);
		asset_manager.add_asset_handler(crate::asset::handler::implementations::GLTFAssetHandler::default());
		let mesh: Link<MeshModel> = asset_manager.bake_if_not_exists("leaf.mesh.bead").await.unwrap();
		let mesh = stored_model::<MeshModel>(&asset_manager, &mesh);
		assert_eq!(mesh.primitives.len(), 2, "the billboard takes over from the leaf");
		assert!(mesh.primitives.iter().any(|primitive| primitive.lods.len() == 2));
		assert!(mesh.primitives.iter().flat_map(|primitive| &primitive.lods).all(|level| level.authored));
		let materials: Vec<_> = mesh.materials.iter().map(|material| material.id().as_ref().to_owned()).collect();
		assert!(materials.iter().any(|id| id.contains("Billboard")), "{materials:?}");
		for material in &materials {
			asset_manager.rebuild(material).await.unwrap();
		}

		let mesh: Link<MeshModel> = asset_manager.bake_if_not_exists("gap.mesh.bead").await.unwrap();
		let mesh = stored_model::<MeshModel>(&asset_manager, &mesh);
		assert_eq!(mesh.primitives[0].lods.last().map(|level| (level.vertex_count, level.authored)), Some((4, true)));

		assert!(asset_manager.bake("lost.mesh.bead").await.is_err(), "a file it lists is missing");
	}

	#[r#async::test]
	async fn a_material_from_a_detail_level_file_is_made_current_through_its_model() {
		let next_run = |am| next_run_with(am, FBXAssetHandler::default());
		let asset_manager = fbx_asset_manager(&[
			("leaf_LOD0.fbx", LEAF_LOD0_FBX),
			("leaf_LOD1.fbx", LEAF_LOD1_FBX),
			("leaf_LOD2.fbx", LEAF_LOD2_FBX),
			("leaf_LOD0.fbx.bead", br#"{ "lods": { "authored": "{name}_LOD{level}" } }"#),
		]);
		asset_manager.bake_if_stale("leaf_LOD0.fbx").await.unwrap();
		let billboard = asset_manager
			.memory_storage()
			.get_resources()
			.into_iter()
			.find(|r| r.class == "Variant" && r.id.contains("Billboard"))
			.unwrap()
			.id;

		let asset_manager = next_run(asset_manager);
		asset_manager.bake_if_stale(&billboard).await.unwrap();
		let asset_manager = next_run(asset_manager);
		asset_manager.rebuild(&billboard).await.unwrap();

		asset_manager.test_sources().add_file(
			"leaf_LOD0.fbx.bead",
			br#"{ "lods": { "authored": "{name}_LOD{level}" }, "edited": true }"#,
		);
		next_run(asset_manager).bake_if_stale(&billboard).await.unwrap();
	}

	#[r#async::test]
	async fn bakes_fbx_diffuse_textures_into_opaque_material_variants() {
		let encoded = generated_rgba8_png(1, 1, &[255, 64, 32, 255]);
		let scene = load(MATERIAL_FACTORS_FBX, "material_factors.fbx");
		let image_index = ufbx::find_material(&scene, "FactoredPhong")
			.unwrap()
			.pbr
			.base_color
			.texture
			.as_ref()
			.unwrap()
			.element
			.typed_id;
		let asset_manager = fbx_asset_manager(&[
			("material_factors.fbx", MATERIAL_FACTORS_FBX),
			("textures/factored_diffuse.png", &encoded),
		]);
		asset_manager.bake("material_factors.fbx").await.unwrap();

		let variant_resource = asset_manager
			.memory_storage()
			.get_resources()
			.into_iter()
			.find(|r| r.class == "Variant" && r.id.ends_with("FactoredPhong.variant"))
			.unwrap();
		let variant: VariantModel = crate::from_slice(&variant_resource.resource).unwrap();
		assert_eq!(variant.alpha_mode, AlphaMode::Opaque);
		assert_eq!(variant.variables.len(), 1);
		assert_eq!(variant.variables[0].r#type, "Texture2D");
		assert_eq!(variant.variables[0].name, "base_color");

		let ValueModel::Image(image) = &variant.variables[0].value else {
			panic!("expected image variable");
		};
		assert_eq!(image.id().as_ref(), format!("material_factors.fbx#images/{image_index}"));

		let image_resource = asset_manager
			.memory_storage()
			.get_resource(ResourceId::new(image.id().as_ref()))
			.unwrap();
		let image: Image = crate::from_slice(&image_resource.resource).unwrap();
		assert_eq!((image_resource.class.as_str(), image.extent), ("Image", [1, 1, 0]));
	}

	#[test]
	fn pbr_texture_maps_feed_their_surface_inputs() {
		let scene = load(TEXTURED_MATERIAL_FBX, "textured_material.fbx");
		let source = ufbx::find_material(&scene, "TexturedMetalRough").unwrap();
		let material = fbx_material(Some(source)).unwrap();
		let graph = &material.graph;
		let surface = graph.surface();
		let image = |node: bemx::NodeId| match graph.node(node) {
			bemx::Node::Image { texture, .. } => material.image(texture),
			other => panic!("expected image node, got {other:#?}"),
		};
		let factor_times_red = |node: bemx::NodeId| {
			let bemx::Node::Binary { operator: bemx::BinaryOperator::Multiply, left, right } = graph.node(node) else {
				panic!("expected factor product");
			};
			let bemx::Node::Extract { value, index: 0 } = graph.node(*right) else {
				panic!("expected red channel read");
			};
			(graph.node(*left).clone(), image(*value))
		};

		assert_eq!(material.alpha_mode, AlphaMode::Mask(0.5));
		let bemx::Node::NormalMap { value, .. } = graph.node(surface.normal.unwrap()) else {
			panic!("expected normal map node");
		};
		assert_eq!(image(*value), Some(texture_id(&scene, "Normal")));
		assert_eq!(
			factor_times_red(surface.roughness.unwrap()),
			(bemx::Node::Constant(bemx::Value::Float(0.8)), Some(texture_id(&scene, "Rough")))
		);
		assert_eq!(factor_times_red(surface.opacity.unwrap()).1, Some(texture_id(&scene, "Cutout")));
		assert_eq!(constant_value(graph, surface.metalness), bemx::Value::Float(0.25));
		assert!(surface.occlusion.is_none());
	}

	#[r#async::test]
	async fn obj_import_bakes_a_quad_without_normals_or_materials() {
		let manager = fbx_asset_manager(&[("quad.obj", b"v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nf -4 -3 -2 -1\n")]);
		let mesh: Link<MeshModel> = manager.bake_if_not_exists("quad.obj").await.unwrap();
		let mesh = stored_model::<MeshModel>(&manager, &mesh);
		assert_eq!(mesh.primitives[0].lods[0].vertex_count, 4);
	}

	#[r#async::test]
	async fn obj_import_bakes_the_diffuse_map_relative_to_the_library() {
		let png = generated_rgba8_png(4, 4, &[128u8; 64]);
		let manager = fbx_asset_manager(&[
			(
				"chair.obj",
				b"\xEF\xBB\xBFmtllib mats/chair.mtl # library\r\nv 0 0 0\r\nv 1 0 0\r\nv 0 1 0\r\nvt 0 0\r\nvt 1 0\r\nvt 0 1\r\nusemtl Wood\r\nf 1/1 2/2 3/3\r\n",
			),
			(
				"mats/chair.mtl",
				b"newmtl Wood\nKd 1 1 1\nmap_Kd grain.png\nmap_Bump bump.png\n",
			),
			("mats/grain.png", &png),
			("mats/bump.png", &png),
		]);
		manager.bake("chair.obj").await.unwrap();
		let diffuse: Image = stored_model(&manager, "chair.obj#images/0");
		assert_eq!((diffuse.format, diffuse.gamma), (Formats::BC7SRGB, Gamma::SRGB));
		let normal: Image = stored_model(&manager, "chair.obj#images/1");
		assert_eq!((normal.format, normal.gamma), (Formats::BC5, Gamma::Linear));
	}

	#[r#async::test]
	async fn obj_with_missing_mtl_reports_clear_error() {
		let manager = fbx_asset_manager(&[(
			"chair.obj",
			b"mtllib mats/missing.mtl\nv 0 0 0\nv 1 0 0\nv 0 1 0\nusemtl Wood\nf 1 2 3\n",
		)]);
		assert!(manager.bake("chair.obj").await.is_err());
		let items = manager.resource_trace().items("chair.obj");
		assert!(
			items
				.iter()
				.any(|item| item.level() == ResourceTraceLevel::Error && item.message().contains("mats/missing.mtl"))
		);
	}

	#[r#async::test]
	async fn fbx_textures_bake_with_the_semantic_of_the_input_that_samples_them() {
		let png = generated_rgba8_png(4, 4, &[128u8; 4 * 4 * 4]);
		let asset_manager = fbx_asset_manager(&[
			("textured_material.fbx", TEXTURED_MATERIAL_FBX),
			("textures/base.png", &png),
			("textures/normal.png", &png),
			("textures/rough.png", &png),
			("textures/cutout.png", &png),
		]);
		asset_manager.bake("textured_material.fbx").await.unwrap();

		let variant = asset_manager
			.memory_storage()
			.get_resources()
			.into_iter()
			.find(|r| r.class == "Variant")
			.unwrap();
		let variant: VariantModel = crate::from_slice(&variant.resource).unwrap();
		assert_eq!((variant.alpha_mode, variant.variables.len()), (AlphaMode::Mask(0.5), 4));
		let names: Vec<_> = variant.variables.iter().map(|variable| variable.name.as_str()).collect();
		assert_eq!(names, ["base_color", "opacity", "roughness", "normal"]);

		// Images named after the maps find the parameters, so dropping them on the variant replaces its textures.
		let images = ["Door_Normal.png", "Door_Albedo.png", "Door_Roughness.png"].map(std::path::PathBuf::from);
		let [normal, albedo, roughness] = images.clone();
		assert_eq!(
			crate::asset::import::fit_textures(&names, &images),
			[(0, albedo), (2, roughness), (3, normal)]
		);

		let scene = load(TEXTURED_MATERIAL_FBX, "textured_material.fbx");
		for (name, format, gamma) in [
			("Base", Formats::BC7SRGB, Gamma::SRGB),
			("Normal", Formats::BC5, Gamma::Linear),
			("Rough", Formats::BC7, Gamma::Linear),
			("Cutout", Formats::BC7, Gamma::Linear),
		] {
			let image: Image = stored_model(&asset_manager, &format!("textured_material.fbx#images/{}", texture_id(&scene, name)));
			assert_eq!((image.format, image.gamma), (format, gamma), "{name}");
		}
	}

	#[cfg(debug_assertions)]
	#[r#async::test]
	async fn asset_manager_associates_culled_geometry_info_with_the_baked_fbx_resource() {
		let mut asset_manager = fbx_asset_manager(&[
			("degenerate_quad.fbx", DEGENERATE_QUAD_FBX),
			("degenerate_quad.fbx.bead", br#"{ "asset": { "default": { "asset": "materials/test.variant" } } }"#),
		]);
		asset_manager.add_asset_handler(TestVariantAssetHandler);
		asset_manager.bake("degenerate_quad.fbx").await.unwrap();

		let items = asset_manager.resource_trace().items("degenerate_quad.fbx");
		assert_eq!(items.len(), 1);
		assert_eq!(items[0].level(), ResourceTraceLevel::Info);
		assert_eq!(
			items[0].message(),
			"Culled degenerate FBX geometry: 0 triangle(s), 1 quad(s), and 0 other polygon(s). The most likely cause is repeated or collinear vertex positions, which produce zero-area triangles and undefined normal data."
		);
		assert!(asset_manager.memory_storage().get_resource(ResourceId::new("degenerate_quad.fbx")).is_some());
	}

	#[cfg(debug_assertions)]
	#[r#async::test]
	async fn malformed_fbx_keeps_its_handler_error_without_creating_a_resource() {
		let asset_manager = fbx_asset_manager(&[("broken.fbx", b"not an FBX")]);
		assert!(asset_manager.bake("broken.fbx").await.is_err());
		assert!(asset_manager.memory_storage().get_resource(ResourceId::new("broken.fbx")).is_none());

		let items = asset_manager.resource_trace().items("broken.fbx");
		assert_eq!(items.len(), 1);
		assert_eq!(items[0].level(), ResourceTraceLevel::Error);
		assert!(items[0].message().starts_with("Failed to import FBX asset 'broken.fbx':"));
	}

	#[r#async::test]
	async fn asset_manager_bakes_unfragmented_animation_only_fbx_as_animation() {
		let asset_manager = fbx_asset_manager(&[("animation_only.fbx", ANIMATION_ONLY_FBX)]);
		asset_manager.bake("animation_only.fbx").await.unwrap();

		let resource = asset_manager.memory_storage().get_resource(ResourceId::new("animation_only.fbx")).unwrap();
		assert_eq!(resource.class, "Animation");
		let animation = crate::from_slice::<Animation>(&resource.resource).unwrap();
		assert_eq!(animation.skeleton.id().as_ref(), "animation_only.fbx#skeleton");
	}

	#[r#async::test]
	async fn sidecar_events_bake_into_the_clip_in_seconds_sorted_by_time() {
		let asset_manager = fbx_asset_manager(&[
			("animation_only.fbx", ANIMATION_ONLY_FBX),
			(
				"animation_only.fbx.bead",
				br#"{ events: [{ name: 'foot.right', frame: 15 }, { name: 'foot.left', frame: 0 }, { name: 'mid', seconds: 0.25 }] }"#,
			),
		]);
		asset_manager.bake("animation_only.fbx").await.unwrap();

		let animation: Animation = stored_model(&asset_manager, "animation_only.fbx");
		let rate = animation.frame_rate.unwrap();
		let events: Vec<_> = animation.events.iter().map(|e| (e.name.as_str(), e.time)).collect();
		assert_eq!(events, [("foot.left", 0.0), ("mid", 0.25), ("foot.right", 15.0 / rate)]);
	}

	#[r#async::test]
	async fn bead_can_make_a_single_clip_fbx_with_geometry_default_to_animation() {
		let asset_manager = fbx_asset_manager(&[
			("triangle_move.fbx", TRIANGLE_MOVE_FBX),
			("triangle_move.fbx.bead", br#"{ default_resource: 'animation', skeleton: 'triangle_move.fbx#skeleton' }"#),
		]);
		let animation: Link<Animation> = asset_manager.bake_if_not_exists("triangle_move.fbx").await.unwrap();
		assert_eq!(animation.class(), "Animation");
		let animation = stored_model::<Animation>(&asset_manager, &animation);
		assert_eq!(animation.skeleton.id().as_ref(), "triangle_move.fbx#skeleton");
	}

	#[r#async::test]
	async fn a_clip_on_a_shared_skeleton_measures_that_skeleton_root_bone() {
		let asset_manager = fbx_asset_manager(&[
			("rig.fbx", TRIANGLE_MOVE_FBX),
			("rig.fbx.bead", br#"{ root_bone: 'AnimatedTriangle' }"#),
			("triangle_move.fbx", TRIANGLE_MOVE_FBX),
			("triangle_move.fbx.bead", br#"{ default_resource: 'animation', skeleton: 'rig.fbx#skeleton' }"#),
		]);
		let animation: Link<Animation> = asset_manager.bake_if_not_exists("triangle_move.fbx").await.unwrap();
		let animation = stored_model::<Animation>(&asset_manager, &animation);
		let displacement = animation.root_displacement.unwrap();
		assert!(displacement.translation.to_array().iter().any(|v| v.abs() > 1.0e-3));
	}

	#[r#async::test]
	async fn asset_manager_bakes_base_fbx_with_retained_skeleton_and_primitive_node() {
		let asset_manager = fbx_asset_manager(&[("triangle_move.fbx", TRIANGLE_MOVE_FBX)]);
		let mesh: Link<MeshModel> = asset_manager.bake_if_not_exists("triangle_move.fbx").await.unwrap();
		let mesh = stored_model::<MeshModel>(&asset_manager, &mesh);

		assert_eq!(mesh.skeleton.as_ref().unwrap().id().as_ref(), "triangle_move.fbx#skeleton");
		assert!(mesh.skins.is_empty());
		assert_eq!(mesh.primitives.len(), 1);
		assert!(mesh.primitives[0].transform_node.is_some());
		assert_eq!(mesh.primitives[0].skin, None);
	}

	fn test_skeleton() -> Link<SkeletonModel> {
		Link::new("fixtures/model.fbx#skeleton")
	}

	fn test_material(name: &str) -> Link<VariantModel> {
		Link::new(format!("materials/{name}.variant"))
	}

	fn first_clockwise_triangle_area(scene: &ufbx::Scene) -> f32 {
		let processed = import_test_fbx_meshes(scene, None, &[], &Global).unwrap();
		let stored = primitive_stream(&processed, 0, Streams::Vertices(VertexSemantics::Position));
		let step = processed.mesh.position_step;
		let positions = stored
			.as_chunks()
			.0
			.iter()
			.map(|stored| decode_position(stored, step))
			.collect::<Vec<_>>();
		let indices = primitive_triangle_indices(&processed, 0);
		let (a, b, c) = (
			positions[indices[0] as usize],
			positions[indices[1] as usize],
			positions[indices[2] as usize],
		);
		(b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
	}

	fn primitive_stream(processed: &ProcessedMesh, primitive_index: usize, stream_type: Streams) -> Vec<u8> {
		let primitive = &processed.mesh.primitives[primitive_index];
		let bytes: Vec<_> = (0..primitive.lods.len() as u8)
			.rev()
			.filter_map(|level| {
				let range = primitive.stream(stream_type, level)?;
				let aggregate = processed
					.mesh
					.streams
					.iter()
					.find(|s| s.stream_type == stream_type && s.level == level)
					.unwrap();
				let begin = aggregate.offset + range.offset;
				Some(&processed.buffer[begin..begin + range.size])
			})
			.collect();
		assert!(!bytes.is_empty());
		bytes.concat()
	}

	fn primitive_f32_values<const N: usize>(processed: &ProcessedMesh, primitive_index: usize, semantic: VertexSemantics) -> Vec<[f32; N]> {
		primitive_stream(processed, primitive_index, Streams::Vertices(semantic))
			.chunks_exact(N * 4)
			.map(|bytes| std::array::from_fn(|i| f32::from_le_bytes(bytes.as_chunks::<4>().0[i])))
			.collect()
	}

	/// Returns the vertices one primitive's full-detail triangles name, for a mesh whose primitives have one level each.
	fn primitive_triangle_indices(processed: &ProcessedMesh, primitive_index: usize) -> Vec<u16> {
		let stream = |stream_type| primitive_stream(processed, primitive_index, stream_type);
		let mut indices = Vec::new();
		visit_triangles(
			&stream(Streams::Meshlets),
			&stream(Streams::Indices(IndexStreamTypes::VertexIndices)),
			&stream(Streams::Indices(IndexStreamTypes::MeshletTriangles)),
			0,
			|triangle| indices.extend(triangle),
		)
		.expect("a processed mesh's streams should agree");
		indices
	}

	fn material_values(material: &ImportedMaterial) -> ([f32; 4], f32, f32, [f32; 3]) {
		let (graph, surface) = (&material.graph, material.graph.surface());
		let Some(bemx::Node::Swizzle { value: base_color, .. }) = surface.base_color.map(|n| graph.node(n)) else {
			panic!("expected base color swizzle");
		};
		let bemx::Value::Float(metallic) = constant_value(graph, surface.metalness) else { panic!("expected float") };
		let bemx::Value::Float(roughness) = constant_value(graph, surface.roughness) else { panic!("expected float") };
		let bemx::Value::Vector3(emission) = constant_value(graph, surface.emission) else { panic!("expected vec3") };
		(base_color_factor(graph, *base_color), metallic, roughness, emission)
	}

	fn base_color_factor(graph: &bemx::Graph, node: bemx::NodeId) -> [f32; 4] {
		match graph.node(node) {
			bemx::Node::Constant(bemx::Value::Vector4(value)) => *value,
			bemx::Node::Binary { left, right, .. } => [left, right]
				.into_iter()
				.find_map(|n| match graph.node(*n) {
					bemx::Node::Constant(bemx::Value::Vector4(v)) => Some(*v),
					_ => None,
				})
				.unwrap(),
			_ => panic!("expected vec4 factor"),
		}
	}

	fn constant_value(graph: &bemx::Graph, node: Option<bemx::NodeId>) -> bemx::Value {
		match node.map(|n| graph.node(n)) {
			Some(bemx::Node::Constant(value)) => *value,
			_ => panic!("expected constant"),
		}
	}

	/// Returns an ASCII FBX that draws a triangle named `Wall` and holds a tetrahedron hull node named
	/// `hull.collision`, moved two units along x.
	fn generated_hull_fbx() -> Vec<u8> {
		// The fixture's header and settings, up to where its objects start.
		let objects = DEGENERATE_QUAD_FBX.windows(8).position(|window| window == b"Objects:").unwrap();
		let header = &DEGENERATE_QUAD_FBX[..objects];
		let model = |id: u32, name: &str, x: f32| {
			format!(
				r#"    Model: {id}, "Model::{name}", "Mesh" {{
        Version: 232
        Properties70:  {{
            P: "Lcl Translation", "Lcl Translation", "", "A",{x},0,0
        }}
    }}
"#
			)
		};
		let mut fbx = header.to_vec();
		fbx.extend_from_slice(
			format!(
				r#"Objects:  {{
    Geometry: 1001, "Geometry::Wall", "Mesh" {{
        Vertices: *9 {{
            a: 0,0,0,1,0,0,0,1,0
        }}
        PolygonVertexIndex: *3 {{
            a: 0,1,-3
        }}
    }}
    Geometry: 1003, "Geometry::Hull", "Mesh" {{
        Vertices: *12 {{
            a: 0,0,0,1,0,0,0,1,0,0,0,1
        }}
        PolygonVertexIndex: *12 {{
            a: 0,2,-2,0,1,-4,1,2,-4,2,0,-4
        }}
    }}
{}{}}}

Connections:  {{
    C: "OO",1001,1002
    C: "OO",1002,0
    C: "OO",1003,1004
    C: "OO",1004,0
}}
"#,
				model(1002, "Wall", 0.0),
				model(1004, "hull.collision", 2.0),
			)
			.as_bytes(),
		);
		fbx
	}

	#[r#async::test]
	async fn fbx_hull_nodes_bake_into_their_set_and_leave_the_mesh() {
		use crate::resources::geometry::hull::Hull;
		let fbx = generated_hull_fbx();
		let asset_manager = fbx_asset_manager(&[("wall.fbx", &fbx)]);

		asset_manager.bake("wall.fbx#hulls/collision").await.unwrap();
		let mesh: Link<MeshModel> = asset_manager.bake_if_not_exists("wall.fbx").await.unwrap();

		let hull = stored_model::<Hull>(&asset_manager, "wall.fbx#hulls/collision");
		let pieces: Vec<_> = hull.pieces().collect();
		assert_eq!(pieces.len(), 1);
		assert_eq!((pieces[0].vertices.len(), pieces[0].triangles.len()), (4, 4));
		// The node's translation places the piece, in the mesh's units: the file's centimetres as metres.
		let reach = pieces[0].bounding_box.min().x().abs().max(pieces[0].bounding_box.max().x().abs());
		assert_close([reach], [0.03]);
		let mesh = stored_model::<MeshModel>(&asset_manager, mesh.id().as_ref());
		assert_eq!(mesh.primitives.len(), 1);
		assert_eq!(mesh.primitives[0].vertex_count, 3);
		assert!(asset_manager.bake("wall.fbx#hulls/sound").await.is_err());
	}
}

use std::{alloc::Allocator, collections::HashSet, fmt};

use math::{AffineMatrix, Orientation, Point, Scale, UnitVector, Vector};
use serde_json::Value;
use utils::Extent;

use super::super::{
	ANIMATION_FRAGMENT_PREFIX, ContainerRequest, DEFAULT_ANIMATION_FRAGMENT, MATERIAL_FRAGMENT_PREFIX, ResourceId,
	SKELETON_FRAGMENT, commit_mesh, declare_clip_events, declare_root_bone, generated_skeleton_id,
	handler::{AssetHandler, BakeContext, LoadErrors},
	ignored_mesh_settings, mesh_settings, missing_generated_material, names_generated_material, sanitize_material_name, store_imported_image,
	store_model,
};
use super::super::{commit_model_mesh, impostor_settings};
use crate::asset::hull::{HullNode, bake_hull_set, hull_node_set};
use crate::asset::handler::implementations::shaders::bema::{
	GeneratedMaterial, MaterialBinding, MaterialSource, TemplateScope, material_binding, resolve_container_materials,
};
use crate::{
	ProcessedAsset, Link, asset,
	formats::bemx::{
		self,
		import::{ImportedGraphBuilder, ImportedMaterial},
	},
	processing::processors::{
		image::{ImageSource, Semantic, SourceChannels, SourceEncoding},
		mesh::{
			AuthoredLevel, MeshPrimitiveProcessingError, MeshPrimitiveSource, MeshProcessorSession, MeshSettings, VertexSkin,
		},
	},
	resources::{
		ModelSpace,
		geometry::animation::{Animation, Curve, NodeTrack},
		shading::material::VariantModel,
		geometry::skeleton::{LocalTransform, SkeletonModel, SkeletonNode, SkinBinding, SkinJoint, SkinPaletteEntry},
	},
	types::{AlphaMode, VertexComponent, VertexSemantics},
};
