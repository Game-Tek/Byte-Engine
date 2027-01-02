mod describe;
mod handler;
mod io;
mod material;
mod mesh;
mod part;
mod skeleton;

pub(crate) use describe::*;
pub use describe::{ModelMaterial, ModelMaterialBinding, ModelNode, ModelParameter, ModelSource};
pub use handler::GLTFAssetHandler;
pub use part::{MESH_FILE_ASSET_TYPE, PartProblem};
pub(crate) use handler::*;
pub(crate) use io::*;
pub(crate) use material::*;
pub(crate) use mesh::*;
pub(crate) use part::*;
pub(crate) use skeleton::*;
// Other tests embed the same PNG fixtures through this module.
#[cfg(test)]
pub(crate) use super::test_helpers::generated_rgba8_png;

#[cfg(test)]
mod tests {
	use std::borrow::Cow;

	use serde_json::{Value, json};

	use super::super::test_helpers::{
		assert_near, generated_rgba8_png, model_asset_manager, model_asset_manager_over, next_run_with, stored_model,
	};
	use super::{
		GLTFAssetHandler, ModelMaterialBinding, PartProblem, generated_gltf_material, gltf_image_semantics, gltf_vertex_skin, import_gltf_animation,
		import_gltf_node_graph, import_gltf_skin_binding, load_gltf_buffers, validate_gltf_skin_attribute_sets,
	};
	use crate::{
		Link,
		asset::{
			ResourceId, manager::AssetManager, settings::SettingChange,
			storage_backend::tests::TestStorageBackend as AssetTestStorageBackend,
		},
		r#async,
		formats::bemx::{self, import::ImportedMaterial},
		processing::processors::image::Semantic,
		resource::storage_backend::MemoryStorageBackend,
		resources::{
			geometry::{
				animation::{Animation, RotationCurve, TranslationCurve},
				hull::Hull,
				mesh::MeshModel,
				skeleton::{SkeletonModel, SkinJoint},
			},
			image::Image,
			shading::material::{MaterialModel, Shader, ValueModel, VariantModel},
		},
		types::{AlphaMode, Formats, Streams, VertexSemantics},
	};

	#[derive(Default)]
	struct GlbBuilder {
		binary: Vec<u8>,
		views: Vec<Value>,
		accessors: Vec<Value>,
	}

	impl GlbBuilder {
		fn push_view(&mut self, bytes: &[u8], target: Option<u32>) -> usize {
			while !self.binary.len().is_multiple_of(4) {
				self.binary.push(0);
			}
			let offset = self.binary.len();
			self.binary.extend_from_slice(bytes);
			let mut view = json!({ "buffer": 0, "byteOffset": offset, "byteLength": bytes.len() });
			if let Some(target) = target {
				view["target"] = target.into();
			}
			self.views.push(view);
			self.views.len() - 1
		}

		fn push_accessor(&mut self, bytes: &[u8], target: Option<u32>, component_type: u32, count: usize, kind: &str) -> usize {
			let view = self.push_view(bytes, target);
			self.accessors.push(json!({ "bufferView": view, "componentType": component_type, "count": count, "type": kind }));
			self.accessors.len() - 1
		}

		fn push_f32(&mut self, values: &[f32], target: Option<u32>, count: usize, kind: &str) -> usize {
			let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
			self.push_accessor(&bytes, target, 5126, count, kind)
		}

		fn push_triangle(&mut self) -> (usize, usize) {
			let pos = self.push_f32(&[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0], Some(34962), 3, "VEC3");
			self.accessors[pos]["min"] = json!([0.0, 0.0, 0.0]);
			self.accessors[pos]["max"] = json!([1.0, 1.0, 0.0]);
			(pos, self.push_accessor(&[0, 0, 1, 0, 2, 0], Some(34963), 5123, 3, "SCALAR"))
		}

		fn finish_doc(self, mut doc: Value) -> (Value, Vec<u8>) {
			doc["asset"] = json!({ "version": "2.0" });
			doc["buffers"] = json!([{ "byteLength": self.binary.len() }]);
			doc["bufferViews"] = Value::Array(self.views);
			if !self.accessors.is_empty() {
				doc["accessors"] = Value::Array(self.accessors);
			}
			(doc, self.binary)
		}

		fn finish_glb(self, doc: Value) -> Vec<u8> {
			let (doc, binary) = self.finish_doc(doc);
			package_fixture_glb(&doc, binary)
		}
	}

	fn package_fixture_glb(document: &Value, mut binary: Vec<u8>) -> Vec<u8> {
		let mut json = serde_json::to_vec(document).unwrap();
		while !json.len().is_multiple_of(4) { json.push(b' '); }
		while !binary.len().is_multiple_of(4) { binary.push(0); }
		let total = 12 + 8 + json.len() + 8 + binary.len();
		let mut glb = Vec::with_capacity(total);
		for chunk in [&b"glTF"[..], &2u32.to_le_bytes(), &(total as u32).to_le_bytes(), &(json.len() as u32).to_le_bytes(), b"JSON", &json, &(binary.len() as u32).to_le_bytes(), b"BIN\0", &binary] {
			glb.extend_from_slice(chunk);
		}
		glb
	}

	fn png_4x4(rgba: [u8; 4]) -> Vec<u8> {
		generated_rgba8_png(4, 4, &rgba.repeat(16))
	}

	fn gltf_asset_manager(files: &[(&'static str, &[u8])]) -> AssetManager {
		model_asset_manager(files, GLTFAssetHandler::default())
	}

	fn first_of_class(asset_manager: &AssetManager, class: &str) -> crate::ProcessedAsset {
		asset_manager.memory_storage().get_resources().into_iter().find(|r| r.class == class).unwrap()
	}

	fn generated_triangle_gltf() -> (Value, Vec<u8>) {
		let mut b = GlbBuilder::default();
		let (pos, idx) = b.push_triangle();
		b.finish_doc(json!({
			"scene": 0, "scenes": [{ "nodes": [0] }], "nodes": [{ "name": "Triangle", "mesh": 0 }],
			"meshes": [{ "primitives": [{ "attributes": { "POSITION": pos }, "indices": idx }] }],
		}))
	}

	fn generated_image_triangle_glb(node_name: &str, png: &[u8], image_name: &str, material: Value) -> Vec<u8> {
		let mut b = GlbBuilder::default();
		let (pos, idx) = b.push_triangle();
		let view = b.push_view(png, None);
		b.finish_glb(json!({
			"scene": 0, "scenes": [{ "nodes": [0] }], "nodes": [{ "name": node_name, "mesh": 0 }],
			"meshes": [{ "primitives": [{ "attributes": { "POSITION": pos }, "indices": idx, "material": 0 }] }],
			"images": [{ "name": image_name, "bufferView": view, "mimeType": "image/png" }],
			"textures": [{ "source": 0 }], "materials": [material],
		}))
	}

	fn generated_textured_triangle_glb_named(node_name: &str) -> Vec<u8> {
		generated_image_triangle_glb(
			node_name,
			&png_4x4([255, 64, 32, 255]),
			"Test Texture",
			json!({ "name": "Test Material", "pbrMetallicRoughness": { "baseColorTexture": { "index": 0 } } }),
		)
	}

	fn generated_two_material_textured_glb() -> Vec<u8> {
		let mut b = GlbBuilder::default();
		let (pos, idx) = b.push_triangle();
		let png = png_4x4([255, 64, 32, 255]);
		let (v0, v1) = (b.push_view(&png, None), b.push_view(&png, None));
		b.finish_glb(json!({
			"scene": 0, "scenes": [{ "nodes": [0] }], "nodes": [{ "name": "Triangle", "mesh": 0 }],
			"meshes": [{ "primitives": [
				{ "attributes": { "POSITION": pos }, "indices": idx, "material": 0 },
				{ "attributes": { "POSITION": pos }, "indices": idx, "material": 1 },
			] }],
			"images": [
				{ "name": "First", "bufferView": v0, "mimeType": "image/png" },
				{ "name": "Second", "bufferView": v1, "mimeType": "image/png" },
			],
			"textures": [{ "source": 0 }, { "source": 1 }],
			"materials": [
				{ "name": "First Material", "pbrMetallicRoughness": { "baseColorTexture": { "index": 0 } } },
				{ "name": "Second Material", "pbrMetallicRoughness": { "baseColorTexture": { "index": 1 } } },
			],
		}))
	}

	fn generated_skeletal_glb() -> Vec<u8> {
		let mut b = GlbBuilder::default();
		let (pos, idx) = b.push_triangle();
		let j0 = b.push_accessor(&[0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1], Some(34962), 5121, 3, "VEC4");
		let w0 = b.push_f32(&[0.1, 0.2, 0.3, 0.4, 1.0, 0.0, 0.0, 0.0, 0.25, 0.25, 0.25, 0.25], Some(34962), 3, "VEC4");
		let j1 = b.push_accessor(&[1, 0, 1, 0, 0, 1, 0, 1, 1, 0, 1, 0], Some(34962), 5121, 3, "VEC4");
		let w1 = b.push_f32(&[0.8, 0.7, 0.6, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], Some(34962), 3, "VEC4");
		let identity = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0];
		let ibms = b.push_f32(&[identity, identity].concat(), None, 2, "MAT4");
		let times = b.push_f32(&[0.0, 2.0], None, 2, "SCALAR");
		b.accessors[times]["min"] = json!([0.0]);
		b.accessors[times]["max"] = json!([2.0]);
		let trans = b.push_f32(&[0.0, 0.0, 2.0, 1.0, 2.0, 3.0], None, 2, "VEC3");
		let rots = b.push_f32(&[2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.0, 4.0, 0.0, 0.0, 0.0, 6.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.0, 0.0, 8.0, 0.0, 0.0, 0.0], None, 6, "VEC4");
		b.finish_glb(json!({
			"scene": 0, "scenes": [{ "nodes": [2] }],
			"nodes": [
				{ "name": "Joint", "translation": [0.0, 0.0, 2.0] },
				{ "name": "SkinnedMesh", "mesh": 0, "skin": 0, "translation": [3.0, 0.0, 0.0] },
				{ "name": "Root", "children": [0, 1, 3], "translation": [0.0, 0.0, 1.0] },
				{ "name": "RigidMesh", "mesh": 0, "translation": [-3.0, 0.0, 0.0] }
			],
			"meshes": [{ "primitives": [{ "attributes": { "POSITION": pos, "JOINTS_0": j0, "WEIGHTS_0": w0, "JOINTS_1": j1, "WEIGHTS_1": w1 }, "indices": idx, "material": 0 }] }],
			"materials": [{ "name": "TestMaterial" }],
			"skins": [{ "inverseBindMatrices": ibms, "joints": [0, 2], "skeleton": 2 }],
			"animations": [{
				"name": "Walk",
				"samplers": [{ "input": times, "output": trans, "interpolation": "LINEAR" }, { "input": times, "output": rots, "interpolation": "CUBICSPLINE" }],
				"channels": [{ "sampler": 0, "target": { "node": 0, "path": "translation" } }, { "sampler": 1, "target": { "node": 0, "path": "rotation" } }]
			}],
		}))
	}

	fn generated_animation_only_glb() -> Vec<u8> {
		let mut b = GlbBuilder::default();
		let times = b.push_f32(&[0.0, 1.0], None, 2, "SCALAR");
		b.accessors[times]["min"] = json!([0.0]);
		b.accessors[times]["max"] = json!([1.0]);
		let trans = b.push_f32(&[0.0, 0.0, 0.0, 2.0, 0.0, 0.0], None, 2, "VEC3");
		b.finish_glb(json!({
			"scene": 0, "scenes": [{ "nodes": [0] }], "nodes": [{ "name": "AnimatedRoot" }],
			"animations": [{ "name": "MoveX", "samplers": [{ "input": times, "output": trans, "interpolation": "LINEAR" }], "channels": [{ "sampler": 0, "target": { "node": 0, "path": "translation" } }] }],
		}))
	}

	fn parse_skeletal_fixture() -> (gltf::Gltf, Vec<Cow<'static, [u8]>>) {
		let gltf = gltf::Gltf::from_slice(&generated_skeletal_glb()).unwrap();
		let buffers = gltf::import_buffers(&gltf, None, gltf.blob.clone())
			.unwrap()
			.into_iter()
			.map(|data| Cow::Owned(data.0))
			.collect();
		(gltf, buffers)
	}

	#[test]
	fn imports_parent_before_child_skeleton_with_left_handed_rest_pose() {
		let (gltf, _) = parse_skeletal_fixture();
		let graph = import_gltf_node_graph(&gltf).unwrap();

		assert_eq!(graph.source_to_dense, vec![1, 2, 0, 3]);
		let hierarchy: Vec<_> = graph
			.skeleton
			.nodes
			.iter()
			.map(|node| (node.name.as_deref(), node.parent))
			.collect();
		assert_eq!(
			hierarchy,
			vec![
				(Some("Root"), None),
				(Some("Joint"), Some(0)),
				(Some("SkinnedMesh"), Some(0)),
				(Some("RigidMesh"), Some(0)),
			]
		);
		assert_eq!(graph.skeleton.nodes[0].rest_local.translation.to_array(), [0.0, 0.0, -1.0]);
		assert_eq!(graph.skeleton.nodes[1].rest_local.translation.to_array(), [0.0, 0.0, -2.0]);
	}

	#[test]
	fn imports_adjusted_binding_and_merges_strongest_influences_for_only_skinned_instances() {
		let (gltf, buffers) = parse_skeletal_fixture();
		let graph = import_gltf_node_graph(&gltf).unwrap();
		let skinned_node = gltf.nodes().find(|node| node.name() == Some("SkinnedMesh")).unwrap();
		let rigid_node = gltf.nodes().find(|node| node.name() == Some("RigidMesh")).unwrap();

		let binding = import_gltf_skin_binding(&skinned_node, &buffers, &graph).unwrap();
		assert_eq!(
			binding.entries.iter().map(|entry| entry.joint).collect::<Vec<_>>(),
			vec![SkinJoint::Node(1), SkinJoint::Node(0)]
		);
		for entry in &binding.entries {
			assert_near(entry.adjusted_inverse_bind_matrix.columns()[3], [-3.0, 0.0, 1.0]);
		}

		let primitive = gltf.meshes().next().unwrap().primitives().next().unwrap();
		validate_gltf_skin_attribute_sets(&primitive).unwrap();
		let reader = primitive.reader(|buffer| Some(&buffers[buffer.index()]));
		let skins = gltf_vertex_skin(&reader, 3, binding.entries.len())
			.unwrap()
			.collect::<Result<Vec<_>, _>>()
			.unwrap();

		assert_eq!(skins[0].joints, [1, 0, 1, 0]);
		assert_near(skins[0].weights, [8.0 / 26.0, 7.0 / 26.0, 6.0 / 26.0, 5.0 / 26.0]);
		assert!(skinned_node.skin().is_some());
		assert!(rigid_node.skin().is_none());
		assert_eq!(graph.source_to_dense[skinned_node.index()], 2);
		assert_eq!(graph.source_to_dense[rigid_node.index()], 3);
	}

	#[test]
	fn imports_pose_curves_with_dense_targets_and_preserved_cubic_derivatives() {
		let (gltf, buffers) = parse_skeletal_fixture();
		let graph = import_gltf_node_graph(&gltf).unwrap();
		let skeleton = Link::<SkeletonModel>::new("fixture.glb#skeleton");
		let animation = import_gltf_animation(&gltf, &buffers, "animations/Walk", &graph.source_to_dense, skeleton).unwrap();

		assert_eq!(animation.name.as_deref(), Some("Walk"));
		assert_eq!(animation.duration, 2.0);
		assert_eq!(animation.tracks.len(), 1);
		assert_eq!(animation.tracks[0].node, 1);

		let Some(TranslationCurve::Linear { times, values }) = animation.tracks[0].translation.as_ref() else {
			panic!("expected linear translation curve");
		};
		assert_eq!(times.as_ref(), &[0.0, 2.0]);
		assert_eq!(
			values.as_ref(),
			&[math::Vector::new(0.0, 0.0, -2.0), math::Vector::new(1.0, 2.0, -3.0)]
		);

		let Some(RotationCurve::CubicSpline {
			times,
			values,
			tangents,
		}) = animation.tracks[0].rotation.as_ref()
		else {
			panic!("expected cubic rotation curve");
		};
		assert_eq!(times.as_ref(), &[0.0, 2.0]);
		assert_eq!(
			values.iter().map(|value| value.to_array()).collect::<Vec<_>>(),
			[[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 1.0, 0.0]]
		);
		assert_eq!(tangents.in_tangents.as_ref(), &[[-2.0, 0.0, 0.0, 0.0], [-6.0, 0.0, 0.0, 0.0]]);
		assert_eq!(tangents.out_tangents.as_ref(), &[[-4.0, 0.0, 0.0, 0.0], [-8.0, 0.0, 0.0, 0.0]]);
	}

	async fn bake_animation_only_with_sidecar(sidecar: Option<&[u8]>) -> Option<(Animation, SkeletonModel)> {
		let glb = generated_animation_only_glb();
		let mut files: Vec<(&'static str, &[u8])> = vec![("animation_only.glb", &glb)];
		if let Some(sidecar) = sidecar {
			files.push(("animation_only.glb.bead", sidecar));
		}
		let asset_manager = gltf_asset_manager(&files);
		asset_manager.bake("animation_only.glb").await.ok()?;
		Some((
			stored_model(&asset_manager, "animation_only.glb"),
			stored_model(&asset_manager, "animation_only.glb#skeleton"),
		))
	}

	#[r#async::test]
	async fn an_animation_only_glb_bakes_a_clip_that_measures_its_declared_root_bone() {
		let (animation, skeleton) = bake_animation_only_with_sidecar(None).await.unwrap();
		assert_eq!(animation.name.as_deref(), Some("MoveX"));
		assert_eq!(animation.skeleton.id().as_ref(), "animation_only.glb#skeleton");
		assert_eq!((skeleton.root_bone, animation.root_displacement), (None, None));
		assert!(bake_animation_only_with_sidecar(Some(br#"{ root_bone: 'Missing' }"#)).await.is_none());

		let (animation, skeleton) = bake_animation_only_with_sidecar(Some(br#"{ root_bone: 'AnimatedRoot' }"#))
			.await
			.unwrap();
		assert_eq!(skeleton.root_bone, Some(0));
		let [x, y, z] = animation.root_displacement.unwrap().translation.to_array();
		assert!((x.abs() - 2.0).abs() < 1.0e-5 && y.abs() < 1.0e-5 && z.abs() < 1.0e-5);
	}

	#[r#async::test]
	async fn sidecar_events_must_name_a_time_inside_the_clip() {
		let (animation, _) = bake_animation_only_with_sidecar(Some(br#"{ events: [{ name: 'step', seconds: 0 }] }"#))
			.await
			.unwrap();
		assert_eq!(animation.events.len(), 1);
		assert_eq!((animation.events[0].name.as_str(), animation.events[0].time), ("step", 0.0));

		// glTF has no frame rate, so `frame` names no moment; the rest are malformed or out of range.
		for sidecar in [
			&br#"{ events: [{ name: 'step', frame: 1 }] }"#[..],
			br#"{ events: [{ name: 'step', seconds: 1000 }] }"#,
			br#"{ events: [{ name: 'step', seconds: -1 }] }"#,
			br#"{ events: [{ name: '', seconds: 0 }] }"#,
			br#"{ events: [{ name: 'step' }] }"#,
			br#"{ events: [{ name: 'step', seconds: 0, frame: 0 }] }"#,
			br#"{ events: { name: 'step', seconds: 0 } }"#,
		] {
			assert!(
				bake_animation_only_with_sidecar(Some(sidecar)).await.is_none(),
				"{} should fail",
				std::str::from_utf8(sidecar).unwrap()
			);
		}
	}

	#[r#async::test]
	async fn bead_can_make_a_single_clip_glb_with_geometry_default_to_animation() {
		let glb = generated_skeletal_glb();
		let asset_manager = gltf_asset_manager(&[
			("generated_skeletal.glb", &glb),
			("generated_skeletal.glb.bead", b"{ // JSON5 comment\ndefault_resource: 'animation', }"),
		]);
		let animation: Link<Animation> = asset_manager
			.bake_if_not_exists("generated_skeletal.glb")
			.await
			.unwrap();
		assert_eq!(animation.class(), "Animation");
	}

	#[r#async::test]
	async fn bakes_nested_gltf_animation_from_ordered_file_relative_buffers() {
		let glb_bytes = generated_skeletal_glb();
		let glb = gltf::Glb::from_slice(&glb_bytes).unwrap();
		let mut document: Value = serde_json::from_slice(&glb.json).unwrap();
		let binary = glb.bin.unwrap().into_owned();
		let times_offset = document["bufferViews"][7]["byteOffset"].as_u64().unwrap() as usize;
		let values_offset = document["bufferViews"][8]["byteOffset"].as_u64().unwrap() as usize;
		let (times, values) = (&binary[times_offset..values_offset], &binary[values_offset..]);

		// Buffer 0 is absent: skeletons load no binary data and selected clips load only their accessor buffers.
		document["buffers"] = json!([
			{ "byteLength": times_offset, "uri": "missing_geometry" },
			{ "byteLength": times.len(), "uri": "timeline" },
			{ "byteLength": values.len(), "uri": "animation%20values" }
		]);
		document["bufferViews"][7]["buffer"] = 1.into();
		document["bufferViews"][7]["byteOffset"] = 0.into();
		for view_index in 8..=9 {
			let source_offset = document["bufferViews"][view_index]["byteOffset"].as_u64().unwrap() as usize;
			document["bufferViews"][view_index]["buffer"] = 2.into();
			document["bufferViews"][view_index]["byteOffset"] = (source_offset - values_offset).into();
		}

		let document = serde_json::to_vec(&document).unwrap();
		let asset_manager = gltf_asset_manager(&[("characters/generated_skeletal.gltf", &document)]);

		let skeleton: Link<SkeletonModel> = asset_manager
			.bake_if_not_exists("characters/generated_skeletal.gltf#skeleton")
			.await
			.unwrap();
		assert_eq!(skeleton.id().as_ref(), "characters/generated_skeletal.gltf#skeleton");

		asset_manager.test_sources().add_file("characters/timeline", times);
		asset_manager.test_sources().add_file("characters/animation values", values);

		let animation: Link<Animation> = asset_manager
			.bake_if_not_exists("characters/generated_skeletal.gltf#animations/Walk")
			.await
			.unwrap();
		let animation = stored_model::<Animation>(&asset_manager, &animation);
		assert_eq!(animation.duration, 2.0);
		assert_eq!(animation.skeleton.id().as_ref(), "characters/generated_skeletal.gltf#skeleton");
	}

	/// Bakes `id`, which must fail, and returns its one trace message.
	#[cfg(debug_assertions)]
	async fn bake_error(files: &[(&'static str, &[u8])], id: &str) -> String {
		let asset_manager = gltf_asset_manager(files);
		assert!(asset_manager.bake(id).await.is_err());
		let items = asset_manager.resource_trace().items(id);
		assert_eq!(items.len(), 1, "{items:?}");
		items[0].message().to_string()
	}

	#[cfg(debug_assertions)]
	#[r#async::test]
	async fn a_gltf_the_parser_rejects_reports_what_it_rejects_and_where() {
		let missing = br#"{"asset":{"version":"2.0"},"meshes":[{"name":"door"}]}"#;
		let message = bake_error(&[("missing.gltf", missing)], "missing.gltf").await;
		assert!(message.contains("'missing.gltf'"), "{message}");
		assert!(message.contains("missing field `primitives`"), "{message}");
		assert!(message.contains(r#""name":"door""#), "{message}");

		let invalid = json!({"asset": {"version": "2.0"}, "scenes": [{"nodes": [7]}]});
		let message = bake_error(&[("invalid.glb", &package_fixture_glb(&invalid, Vec::new()))], "invalid.glb").await;
		assert!(message.contains("scenes[0].nodes[0]: Index out of bounds"), "{message}");

		// JSON5 is accepted, so the error is about the content and not the comment.
		let commented = b"{/* kit */ asset:{version:'2.0'}, meshes:[{name:'door'}]}";
		let message = bake_error(&[("commented.gltf", commented)], "commented.gltf").await;
		assert!(message.contains("missing field `primitives`"), "{message}");
	}

	#[cfg(debug_assertions)]
	#[r#async::test]
	async fn a_node_that_cannot_be_imported_is_named() {
		let (mut document, binary) = generated_triangle_gltf();
		document["nodes"][0]["name"] = json!("flat door");
		document["meshes"][0]["primitives"][0]["attributes"]["NORMAL"] =
			document["meshes"][0]["primitives"][0]["attributes"]["POSITION"].clone();
		// Each node has one problem: geometry that can't keep its normals, and a rotation that isn't one.
		for (key, value) in [("scale", json!([1.0, 0.0, 1.0])), ("rotation", json!([0.0, 0.0, 0.0, 0.0]))] {
			let mut document = document.clone();
			document["nodes"][0][key] = value;
			let glb = package_fixture_glb(&document, binary.clone());
			let message = bake_error(&[("kit.glb", &glb)], "kit.glb").await;
			assert!(message.contains("node 'flat door'"), "{key}: {message}");
		}
	}

	#[cfg(debug_assertions)]
	#[r#async::test]
	async fn an_image_that_cannot_be_decoded_is_named() {
		let glb = generated_image_triangle_glb("door", b"not a PNG", "door_albedo", json!({}));
		let message = bake_error(&[("door.glb", &glb)], "door.glb#images/0_door_albedo").await;
		assert!(message.contains("'door_albedo'"), "{message}");
	}

	#[r#async::test]
	async fn rejects_a_truncated_data_uri_before_adding_alignment_padding() {
		let gltf = gltf::Gltf::from_slice(
			br#"{"asset":{"version":"2.0"},"buffers":[{"byteLength":4,"uri":"data:application/octet-stream;base64,AQID"}]}"#,
		)
		.unwrap();
		let result = load_gltf_buffers(
			&AssetTestStorageBackend::new(),
			ResourceId::new("truncated.gltf"),
			&gltf,
			None,
			None,
			&std::alloc::Global,
		)
		.await;
		assert!(result.is_err());
	}

	#[r#async::test]
	async fn bakes_base_skeletal_mesh_with_primitive_node_and_skin_bindings() {
		let glb = generated_skeletal_glb();
		let asset_manager = gltf_asset_manager(&[("generated_skeletal.glb", &glb)]);
		let mesh: Link<MeshModel> = asset_manager.bake_if_not_exists("generated_skeletal.glb").await.unwrap();
		let mesh = stored_model::<MeshModel>(&asset_manager, &mesh);

		assert_eq!(mesh.skeleton.as_ref().unwrap().id().as_ref(), "generated_skeletal.glb#skeleton");
		assert_eq!(mesh.skins.len(), 1);
		assert_eq!(mesh.primitives.len(), 2);
		assert_eq!((mesh.primitives[0].transform_node, mesh.primitives[0].skin), (Some(2), Some(0)));
		assert_eq!((mesh.primitives[1].transform_node, mesh.primitives[1].skin), (Some(3), None));
	}

	#[r#async::test]
	async fn each_primitive_stores_the_attributes_it_has() {
		let mut builder = GlbBuilder::default();
		let (position, indices) = builder.push_triangle();
		let normal = builder.push_f32(&[0.0, 0.0, 1.0].repeat(3), Some(34962), 3, "VEC3");
		let tangent = builder.push_f32(&[1.0, 0.0, 0.0, 1.0].repeat(3), Some(34962), 3, "VEC4");
		let uv = builder.push_f32(&[0.0, 0.0, 1.0, 0.0, 0.0, 1.0], Some(34962), 3, "VEC2");
		let glb = builder.finish_glb(json!({
			"scene": 0, "scenes": [{ "nodes": [0] }], "nodes": [{ "name": "Triangle", "mesh": 0 }],
			"meshes": [{ "primitives": [
				{ "attributes": { "POSITION": position }, "indices": indices },
				{ "attributes": { "POSITION": position, "NORMAL": normal, "TANGENT": tangent, "TEXCOORD_0": uv }, "indices": indices },
				// glTF ignores tangents without normals.
				{ "attributes": { "POSITION": position, "TANGENT": tangent }, "indices": indices },
			] }],
		}));
		let asset_manager = gltf_asset_manager(&[("mixed.glb", &glb)]);
		let mesh: Link<MeshModel> = asset_manager
			.bake_if_not_exists("mixed.glb")
			.await
			.expect("primitives with different attributes should bake together");

		let mesh = stored_model::<MeshModel>(&asset_manager, &mesh);
		let optional = [VertexSemantics::Normal, VertexSemantics::Tangent, VertexSemantics::UV];
		let stored = mesh
			.primitives
			.iter()
			.map(|primitive| optional.map(|semantic| primitive.stream(Streams::Vertices(semantic), 0).is_some()));
		assert_eq!(
			stored.collect::<Vec<_>>(),
			[[false; 3], [true; 3], [false; 3]],
			"normals, tangents, and UVs of each primitive"
		);
	}

	/// Bakes a triangle whose vertices have `normal`, drawn by a node with the transform `node`, and returns its stored
	/// normals.
	async fn baked_normals(normal: [f32; 3], mut node: Value) -> Vec<u8> {
		let mut builder = GlbBuilder::default();
		let (position, indices) = builder.push_triangle();
		let normal = builder.push_f32(&normal.repeat(3), Some(34962), 3, "VEC3");
		node["mesh"] = json!(0);
		let glb = builder.finish_glb(json!({
			"scene": 0, "scenes": [{ "nodes": [0] }], "nodes": [node],
			"meshes": [{ "primitives": [{ "attributes": { "POSITION": position, "NORMAL": normal }, "indices": indices }] }],
		}));
		let asset_manager = gltf_asset_manager(&[("scaled.glb", &glb)]);
		let mesh: Link<MeshModel> = asset_manager.bake_if_not_exists("scaled.glb").await.unwrap();
		let mesh = stored_model::<MeshModel>(&asset_manager, &mesh);
		let payload = asset_manager.memory_storage().get_resource_data_by_name(ResourceId::new("scaled.glb")).unwrap();
		let normals = Streams::Vertices(VertexSemantics::Normal);
		// A primitive's range is within the mesh's stream.
		let start = mesh.streams.iter().find(|stream| stream.stream_type == normals && stream.level == 0).unwrap().offset;
		let range = mesh.primitives[0].stream(normals, 0).unwrap();
		payload[start + range.offset..][..range.size].to_vec()
	}

	#[r#async::test]
	async fn normals_stay_perpendicular_at_any_node_scale() {
		// A scale divides each component of a normal, so these proportions turn [0.36, 0.48, 0.8] to [0.36, 0.24, 0.2].
		// The quarter turn about Z then takes [x, y] to [-y, x].
		let quarter_turn = [0.0, 0.0, std::f32::consts::FRAC_1_SQRT_2, std::f32::consts::FRAC_1_SQRT_2];
		for size in [1.0f32, 0.002] {
			for (mirror, expected) in [(1.0, [-0.24, 0.36, 0.2]), (-1.0, [-0.24, -0.36, 0.2])] {
				let scale = [mirror * size, 2.0 * size, 4.0 * size];
				let scaled = baked_normals([0.36, 0.48, 0.8], json!({ "scale": scale, "rotation": quarter_turn })).await;
				assert_eq!(scaled, baked_normals(expected, json!({})).await, "scale {scale:?}");
			}
		}
	}

	#[r#async::test]
	async fn skinned_and_animated_meshes_may_be_small() {
		let (gltf, buffers) = parse_skeletal_fixture();
		let mut document = serde_json::to_value(gltf.document.into_json()).unwrap();
		let binary = buffers[0].to_vec();
		let mut bakes = async |scale: f32| {
			for node in [1, 3] {
				document["nodes"][node]["scale"] = json!([scale, scale, scale]);
			}
			let glb = package_fixture_glb(&document, binary.clone());
			gltf_asset_manager(&[("small.glb", &glb)]).bake("small.glb").await.is_ok()
		};
		assert!(bakes(0.002).await);
		assert!(!bakes(0.0).await, "a scale of zero has no inverse to bind with");
	}

	fn binding_graph(masked: bool) -> &'static str {
		if masked {
			r#"{ nodes: [
				{ name: "base", node: "image", texture: "base_color", type: "color3" },
				{ name: "mask", node: "image", texture: "opacity", type: "vector4" },
				{ name: "alpha", node: "swizzle", in: "mask", channels: "r" },
				{ name: "surface", node: "surface", base_color: "base", opacity: "alpha" },
			] }"#
		} else {
			r#"{ nodes: [
				{ name: "base", node: "image", texture: "base_color", type: "color3" },
				{ name: "surface", node: "surface", base_color: "base" },
			] }"#
		}
	}

	fn bound_collection() -> AssetTestStorageBackend {
		let assets = AssetTestStorageBackend::new();
		let png = png_4x4([200, 200, 200, 255]);
		assets.add_file("defaults/white.png", &png);
		for (name, masked) in [("surface", false), ("masked", true)] {
			let mut variables =
				vec![r#"{ "name": "base_color", "data_type": "Texture2D", "type": "Static", "value": "defaults/white.png" }"#];
			if masked {
				variables.push(
					r#"{ "name": "opacity", "data_type": "Texture2D", "type": "Static", "value": "defaults/white.png" }"#,
				);
			}
			let alpha = if masked { r#""alpha_mode": "Mask", "double_sided": true,"# } else { "" };
			assets.add_file(
				format!("materials/{name}.bema").leak(),
				format!(
					r#"{{ "domain": "World", "graph": "materials/{name}.bemx", {alpha} "variables": [{}] }}"#,
					variables.join(",")
				)
				.leak()
				.as_bytes(),
			);
			assets.add_file(format!("materials/{name}.bemx").leak(), binding_graph(masked).as_bytes());
		}
		assets.add_file(
			"quarry/.bead",
			br#"{ asset: { "*": {
				select: [
					{ requires: ["opacity"], parent: "materials/masked.bema", alpha_cutoff: 0.25 },
					{ parent: "materials/surface.bema" },
				],
				variables: {
					base_color: ["./{dir}_BaseColor.png", "./{dir}_Albedo.png"],
					opacity: "./{dir}_Opacity.png",
					roughness: "./{dir}_Roughness.png",
				},
			} } }"#,
		);
		assets.add_file("quarry/rock/rock_LOD0.glb", &generated_textured_triangle_glb_named("Rock"));
		assets.add_file("quarry/rock/rock_Albedo.png", &png);
		assets.add_file("quarry/fern/fern_LOD0.glb", &generated_textured_triangle_glb_named("Fern"));
		assets.add_file("quarry/fern/fern_BaseColor.png", &png);
		assets.add_file("quarry/fern/fern_Opacity.png", &png);
		assets
	}

	fn binding_asset_manager(assets: AssetTestStorageBackend) -> AssetManager {
		let mut asset_manager =
			model_asset_manager_over(AssetManager::new(assets, MemoryStorageBackend::new()), GLTFAssetHandler::default());
		asset_manager.add_asset_handler(crate::asset::handler::implementations::BEMAAssetHandler);
		asset_manager.add_asset_handler(crate::asset::handler::implementations::ImageAssetHandler);
		asset_manager
	}

	fn stored_binding(asset_manager: &AssetManager, id: &str) -> (VariantModel, String, Vec<(String, String)>) {
		let variant: VariantModel = stored_model(asset_manager, id);
		let parent = variant.material.id().as_ref().to_string();
		let images = variant
			.variables
			.iter()
			.filter_map(|variable| match &variable.value {
				ValueModel::Image(image) => Some((variable.name.clone(), image.id().as_ref().to_string())),
				_ => None,
			})
			.collect();
		(variant, parent, images)
	}

	#[r#async::test]
	async fn a_directory_bead_binds_every_model_to_files_next_to_it() {
		let asset_manager = binding_asset_manager(bound_collection());
		for id in ["quarry/rock/rock_LOD0.glb", "quarry/fern/fern_LOD0.glb"] {
			let _: Link<MeshModel> = asset_manager.bake_if_not_exists(id).await.unwrap();
		}

		let (rock, parent, images) = stored_binding(&asset_manager, "quarry/rock/rock_LOD0.glb#materials/Test_Material.variant");
		assert_eq!(parent, "materials/surface.bema");
		assert_eq!(images, [("base_color".into(), "quarry/rock/rock_Albedo.png".into())]);
		assert_eq!((rock.alpha_mode, rock.double_sided), (AlphaMode::Opaque, false));

		let (fern, parent, images) = stored_binding(&asset_manager, "quarry/fern/fern_LOD0.glb#materials/Test_Material.variant");
		assert_eq!(parent, "materials/masked.bema");
		assert_eq!(
			images,
			[
				("base_color".into(), "quarry/fern/fern_BaseColor.png".into()),
				("opacity".into(), "quarry/fern/fern_Opacity.png".into()),
			]
		);
		assert_eq!((fern.alpha_mode, fern.double_sided), (AlphaMode::Mask(0.25), true));
	}

	#[r#async::test]
	async fn an_earlier_candidate_appearing_makes_the_model_stale() {
		let asset_manager = binding_asset_manager(bound_collection());
		let _: Link<MeshModel> = asset_manager.bake_if_not_exists("quarry/rock/rock_LOD0.glb").await.unwrap();
		let stored = crate::resource::ReadStorageBackend::read_provenance(
			asset_manager.memory_storage(),
			ResourceId::new("quarry/rock/rock_LOD0.glb"),
		)
		.unwrap()
		.unwrap();
		assert!(crate::asset::manager::stale_sources(&stored, asset_manager.test_sources()).await.is_empty());

		asset_manager.test_sources().add_file("quarry/rock/rock_BaseColor.png", &png_4x4([9, 9, 9, 255]));
		assert_eq!(
			crate::asset::manager::stale_sources(&stored, asset_manager.test_sources()).await,
			["quarry/rock/rock_BaseColor.png"]
		);
	}

	#[r#async::test]
	async fn a_named_binding_replaces_the_wildcard() {
		let assets = bound_collection();
		assets.add_file(
			"quarry/fern/fern_LOD0.glb.bead",
			br#"{ asset: { "Test Material": { parent: "materials/surface.bema", variables: { base_color: "./{stem}.png" } } } }"#,
		);
		assets.add_file("quarry/fern/fern_LOD0.png", &png_4x4([1, 2, 3, 255]));
		let asset_manager = binding_asset_manager(assets);

		let _: Link<MeshModel> = asset_manager.bake_if_not_exists("quarry/fern/fern_LOD0.glb").await.unwrap();
		let (_, parent, images) = stored_binding(&asset_manager, "quarry/fern/fern_LOD0.glb#materials/Test_Material.variant");
		assert_eq!(parent, "materials/surface.bema");
		assert_eq!(images, [("base_color".into(), "quarry/fern/fern_LOD0.png".into())]);
	}

	#[r#async::test]
	async fn a_binding_without_a_matching_rule_fails_the_bake() {
		let assets = bound_collection();
		assets.add_file(
			"quarry/rock/rock_LOD0.glb.bead",
			br#"{ asset: { "*": { select: [{ requires: ["opacity"], parent: "materials/masked.bema" }], variables: { opacity: "./missing.png" } } } }"#,
		);
		let asset_manager = binding_asset_manager(assets);
		let mesh: Result<Link<MeshModel>, _> = asset_manager.bake_if_not_exists("quarry/rock/rock_LOD0.glb").await;
		assert!(mesh.is_err());
	}

	#[r#async::test]
	async fn inline_value_parameters_take_numbers_not_files() {
		for (tint, bakes) in [(r#""./rock_Albedo.png""#, false), ("[0.5, 0.5, 0.5, 1.0]", true)] {
			let assets = bound_collection();
			assets.add_file(
				"materials/tinted.bema",
				br#"{ "domain": "World", "graph": "materials/tinted.bemx", "variables": [{ "name": "tint", "data_type": "vec4f", "type": "Static", "value": "White" }] }"#,
			);
			assets.add_file(
				"materials/tinted.bemx",
				br#"{ nodes: [
					{ name: "tint", node: "parameter", parameter: "tint", type: "vector4" },
					{ name: "rgb", node: "swizzle", in: "tint", channels: "rgb" },
					{ name: "surface", node: "surface", base_color: "rgb" },
				] }"#,
			);
			assets.add_file(
				"quarry/rock/rock_LOD0.glb.bead",
				format!(
					r#"{{ asset: {{ "*": {{ select: null, parent: "materials/tinted.bema", variables: {{ base_color: null, opacity: null, roughness: null, tint: {tint} }} }} }} }}"#
				)
				.leak()
				.as_bytes(),
			);
			let asset_manager = binding_asset_manager(assets);
			let mesh: Result<Link<MeshModel>, _> =
				asset_manager.bake_if_not_exists("quarry/rock/rock_LOD0.glb").await;
			assert_eq!(mesh.is_ok(), bakes, "tint {tint}");
		}
	}

	#[r#async::test]
	async fn a_mistyped_bead_lods_key_fails_the_mesh_bake() {
		let (document, binary) = generated_triangle_gltf();
		let glb = package_fixture_glb(&document, binary);
		let asset_manager = gltf_asset_manager(&[("triangle.glb", &glb), ("triangle.glb.bead", b"{ lods: { levels: 2 } }")]);
		let mesh: Result<Link<MeshModel>, _> = asset_manager.bake_if_not_exists("triangle.glb").await;
		assert!(mesh.is_err());
	}

	fn gltf_with_materials(materials: &str) -> gltf::Gltf {
		gltf::Gltf::from_slice(
			format!(
				r#"{{"asset":{{"version":"2.0"}},"images":[{{"uri":"a.png"}},{{"uri":"b.png"}},{{"uri":"c.png"}}],"textures":[{{"source":0}},{{"source":1}},{{"source":2}}],"materials":[{materials}]}}"#
			)
			.as_bytes(),
		)
		.unwrap()
	}

	fn metalness_and_roughness_channels(material: &ImportedMaterial) -> (u8, u8) {
		let graph = &material.graph;
		let channel = |factor: Option<bemx::NodeId>| {
			let bemx::Node::Binary { right, .. } = graph.node(factor.unwrap()) else {
				panic!("expected factor * channel");
			};
			let bemx::Node::Extract { index, .. } = graph.node(*right) else {
				panic!("expected channel extract");
			};
			*index
		};
		(channel(graph.surface().metalness), channel(graph.surface().roughness))
	}

	#[test]
	fn an_image_also_read_as_occlusion_stays_unpacked_in_every_material() {
		let gltf = gltf_with_materials(
			r#"{"pbrMetallicRoughness":{"metallicRoughnessTexture":{"index":1}},"occlusionTexture":{"index":1}},
			{"pbrMetallicRoughness":{"metallicRoughnessTexture":{"index":1}}}"#,
		);
		let semantics = gltf_image_semantics(&gltf);
		assert_eq!(semantics, [None, Some(Semantic::AO), None]);
		for material in gltf.materials() {
			let material = generated_gltf_material(&material, &semantics).unwrap();
			assert_eq!(metalness_and_roughness_channels(&material), (2, 1));
		}
	}

	#[r#async::test]
	async fn baked_metallic_roughness_images_store_green_and_blue_as_rg8() {
		let png = generated_rgba8_png(2, 2, &[10, 20, 30, 255, 40, 50, 60, 255, 70, 80, 90, 255, 100, 110, 120, 255]);
		let material = json!({
			"name": "Packed Material",
			"pbrMetallicRoughness": { "metallicRoughnessTexture": { "index": 0 } }
		});
		let glb = generated_image_triangle_glb("Triangle", &png, "Metallic Roughness", material);
		let asset_manager = gltf_asset_manager(&[("packed.glb", &glb)]);
		asset_manager.bake("packed.glb").await.unwrap();

		let image_id = ResourceId::new("packed.glb#images/0_Metallic_Roughness");
		let image: Image = stored_model(&asset_manager, image_id.as_ref());
		assert_eq!((image.format, image.extent), (Formats::RG8, [2, 2, 0]));
		assert_eq!(
			&asset_manager.memory_storage().get_resource_data_by_name(image_id).unwrap()[..8],
			&[20, 30, 50, 60, 80, 90, 110, 120]
		);

		let variant: VariantModel = crate::from_slice(&first_of_class(&asset_manager, "Variant").resource).unwrap();
		let ValueModel::Image(bound) = &variant.variables[0].value else {
			panic!("expected image variable");
		};
		assert_eq!(bound.id(), image_id);
	}

	#[r#async::test]
	async fn bakes_named_image_fragment_with_the_models_image_settings() {
		let glb = generated_textured_triangle_glb_named("Triangle");
		for (bead, mip_count) in [(None, 3), (Some(&b"{ images: { mips: false } }"[..]), 1)] {
			let mut files: Vec<(&'static str, &[u8])> = vec![("named_image.glb", &glb)];
			if let Some(bead) = bead {
				files.push(("named_image.glb.bead", bead));
			}
			let asset_manager = gltf_asset_manager(&files);
			asset_manager.bake("named_image.glb#Test Texture").await.unwrap();

			let resource = asset_manager
				.memory_storage()
				.get_resource(ResourceId::new("named_image.glb#Test Texture"))
				.unwrap();
			let image: Image = crate::from_slice(&resource.resource).unwrap();
			assert_eq!((resource.class.as_str(), image.extent, image.mip_count), ("Image", [4, 4, 0], mip_count));
		}
	}

	#[r#async::test]
	async fn imported_materials_draw_with_separate_editable_texture_bindings() {
		let assets = binding_asset_manager(AssetTestStorageBackend::new());
		let file = std::env::temp_dir().join(format!("two_materials_{}.glb", std::process::id()));
		std::fs::write(&file, generated_two_material_textured_glb()).unwrap();
		let result = assets.import_file(&file, "models/", false).await;
		std::fs::remove_file(file).unwrap();
		let crate::asset::import::FileImport::Added { id, created, .. } = result.unwrap() else {
			panic!("the project was empty");
		};
		assets.bake(&id).await.unwrap();
		let mesh: MeshModel = stored_model(&assets, &id);
		assert_eq!(mesh.materials.len(), 2);
		for (material, image) in mesh.materials.iter().zip(["0_First", "1_Second"]) {
			let (_, _, images) = stored_binding(&assets, material.id().as_ref());
			assert_eq!(images, [("base_color".to_owned(), format!("{id}#images/{image}"))]);
		}
		assert_eq!(created, [id.clone(), format!("{id}.bead")]);

		// Another texture stays when something bakes the model's own material, which the variant specializes.
		let texture = ["asset", "First Material", "variables", "base_color"].map(str::to_owned);
		let edit = (texture.into(), Some(json!(format!("{id}#images/1_Second"))));
		assets.set_settings(&id, &[edit]).await.unwrap();
		assets.bake(&id).await.unwrap();
		assets.bake(&format!("{id}#materials/First_Material.material")).await.unwrap();
		let (_, _, images) = stored_binding(&assets, mesh.materials[0].id().as_ref());
		assert_eq!(images, [("base_color".to_owned(), format!("{id}#images/1_Second"))]);
	}

	#[r#async::test]
	async fn materials_with_matching_graphs_share_one_shader_and_bind_their_own_images() {
		let glb = generated_two_material_textured_glb();
		let asset_manager = gltf_asset_manager(&[("two_materials.glb", &glb)]);
		asset_manager.bake("two_materials.glb").await.unwrap();

		let resources = asset_manager.memory_storage().get_resources();
		let of_class = |class: &str| resources.iter().filter(|r| r.class == class).collect::<Vec<_>>();
		assert_eq!(of_class("Shader").len(), 1);

		let mut image_ids: Vec<_> = of_class("Image").iter().map(|r| r.id.clone()).collect();
		image_ids.sort();
		assert_eq!(image_ids, ["two_materials.glb#images/0_First", "two_materials.glb#images/1_Second"]);

		let mut bound_images: Vec<_> = of_class("Variant")
			.iter()
			.map(|resource| {
				let variant: VariantModel = crate::from_slice(&resource.resource).unwrap();
				assert_eq!(variant.variables.len(), 1);
				assert_eq!(variant.variables[0].name, "base_color");
				let ValueModel::Image(image) = &variant.variables[0].value else {
					panic!("expected image variable");
				};
				image.id().as_ref().to_string()
			})
			.collect();
		bound_images.sort();
		assert_eq!(bound_images, image_ids);

		let mesh: MeshModel = crate::from_slice(&of_class("Mesh")[0].resource).unwrap();
		assert_eq!(mesh.materials.len(), 2);
		assert_eq!(
			mesh.primitives
				.iter()
				.map(|p| mesh.materials[p.material as usize].id().as_ref().to_string())
				.collect::<Vec<_>>(),
			[
				"two_materials.glb#materials/First_Material.variant",
				"two_materials.glb#materials/Second_Material.variant"
			]
		);
	}

	#[r#async::test]
	async fn a_material_fragment_bakes_that_material_without_the_mesh() {
		let glb = generated_two_material_textured_glb();
		let asset_manager = gltf_asset_manager(&[("two_materials.glb", &glb)]);
		asset_manager.bake("two_materials.glb#materials/Second_Material.variant").await.unwrap();

		let mut stored: Vec<_> = asset_manager
			.memory_storage()
			.get_resources()
			.iter()
			.filter(|r| r.class != "Shader")
			.map(|r| r.id.clone())
			.collect();
		stored.sort();
		assert_eq!(
			stored,
			[
				"two_materials.glb#images/1_Second",
				"two_materials.glb#materials/Second_Material.material",
				"two_materials.glb#materials/Second_Material.variant",
			]
		);
		assert!(asset_manager.bake("two_materials.glb#materials/Second_Material").await.is_err());
	}

	async fn bake_textured_triangle_and_mark_its_shader(marker: &[u8]) -> (AssetManager, String) {
		use crate::resource::WriteStorageBackend as _;

		let glb = generated_textured_triangle_glb_named("Triangle");
		let asset_manager = gltf_asset_manager(&[("iterated.glb", &glb)]);
		asset_manager.bake_if_stale("iterated.glb").await.unwrap();

		let shader = first_of_class(&asset_manager, "Shader");
		let model: Shader = crate::from_slice(&shader.resource).unwrap();
		asset_manager
			.memory_storage()
			.store(crate::ProcessedAsset::new(ResourceId::new(&shader.id), model), marker)
			.await
			.unwrap();
		(asset_manager, shader.id)
	}

	#[r#async::test]
	async fn rebaking_an_edited_mesh_reuses_its_generated_shader_unless_forced() {
		let next_run = |am| next_run_with(am, GLTFAssetHandler::default());
		let (asset_manager, shader_id) = bake_textured_triangle_and_mark_its_shader(b"reused").await;

		asset_manager
			.test_sources()
			.add_file("iterated.glb", &generated_textured_triangle_glb_named("Edited Triangle"));

		let asset_manager = next_run(asset_manager);
		asset_manager.bake_if_stale("iterated.glb").await.unwrap();

		let variant: VariantModel = crate::from_slice(&first_of_class(&asset_manager, "Variant").resource).unwrap();
		let material: MaterialModel = stored_model(&asset_manager, &variant.material);
		assert_eq!(material.shaders[0].shader.as_str(), shader_id);
		assert_eq!(
			asset_manager.memory_storage().get_resource_data_by_name(ResourceId::new(&shader_id)).as_deref(),
			Some(&b"reused"[..])
		);

		let asset_manager = next_run(asset_manager);
		asset_manager.rebuild("iterated.glb").await.unwrap();
		assert_ne!(
			asset_manager.memory_storage().get_resource_data_by_name(ResourceId::new(&shader_id)).as_deref(),
			Some(&b"reused"[..])
		);
	}

	#[r#async::test]
	async fn primitives_that_share_a_material_share_one_mesh_material_entry() {
		let (mut document, binary) = generated_triangle_gltf();
		document["materials"] = json!([{ "name": "Shared" }]);
		document["meshes"][0]["primitives"][0]["material"] = 0.into();
		let primitive = document["meshes"][0]["primitives"][0].clone();
		document["meshes"][0]["primitives"].as_array_mut().unwrap().push(primitive);

		let glb = package_fixture_glb(&document, binary);
		let asset_manager = gltf_asset_manager(&[("shared.glb", &glb)]);
		asset_manager.bake("shared.glb").await.unwrap();

		let mesh: MeshModel = stored_model(&asset_manager, "shared.glb");
		assert_eq!(mesh.materials.len(), 1);
		assert_eq!(mesh.primitives.iter().map(|p| p.material).collect::<Vec<_>>(), [0, 0]);
	}

	/// Returns a GLB that draws a triangle and holds box hull nodes: two for the set `a`, a metre apart along x, and
	/// one for the set `b`. `mesh_positions` replaces the triangle's positions, for meshes with a volume.
	fn generated_hull_glb(mesh_positions: Option<&[[f32; 3]]>) -> Vec<u8> {
		let mut b = GlbBuilder::default();
		let (triangle, indices) = b.push_triangle();
		let drawn = match mesh_positions {
			Some(positions) => {
				let flat: Vec<f32> = positions.iter().flatten().copied().collect();
				let accessor = b.push_f32(&flat, Some(34962), positions.len(), "VEC3");
				// glTF requires the bounds of every position accessor.
				b.accessors[accessor]["min"] = json!([0, 1, 2].map(|axis| positions.iter().map(|p| p[axis]).fold(f32::MAX, f32::min)));
				b.accessors[accessor]["max"] = json!([0, 1, 2].map(|axis| positions.iter().map(|p| p[axis]).fold(f32::MIN, f32::max)));
				json!({ "attributes": { "POSITION": accessor }, "mode": 0 })
			}
			None => json!({ "attributes": { "POSITION": triangle }, "indices": indices }),
		};
		// The corners of a box from 0 to 0.5, with a point inside it that is no corner.
		let mut corners: Vec<f32> = (0..8u32)
			.flat_map(|corner| [0, 1, 2].map(|axis| if corner >> axis & 1 == 0 { 0.0 } else { 0.5 }))
			.collect();
		corners.extend([0.25, 0.25, 0.25]);
		let box_positions = b.push_f32(&corners, Some(34962), 9, "VEC3");
		b.accessors[box_positions]["min"] = json!([0.0, 0.0, 0.0]);
		b.accessors[box_positions]["max"] = json!([0.5, 0.5, 0.5]);
		b.finish_glb(json!({
			"scene": 0,
			"scenes": [{ "nodes": [0, 1, 2, 3, 4] }],
			"nodes": [
				{ "name": "Wall", "mesh": 0 },
				{ "name": "hull.a.0", "mesh": 1 },
				{ "name": "hull.a.1", "mesh": 1, "translation": [1.0, 0.0, 0.0] },
				{ "name": "hull.b", "mesh": 1 },
				{ "name": "hull.a.group" },
			],
			"meshes": [
				{ "primitives": [drawn] },
				{ "primitives": [{ "attributes": { "POSITION": box_positions }, "mode": 0 }] },
			],
		}))
	}

	#[r#async::test]
	async fn hull_nodes_bake_into_their_sets_and_leave_the_mesh() {
		let glb = generated_hull_glb(None);
		let asset_manager = gltf_asset_manager(&[("wall.glb", &glb)]);

		asset_manager.bake("wall.glb#hulls/a").await.unwrap();
		// A hull bakes without the mesh it stands in for.
		assert!(asset_manager.memory_storage().get_resources().iter().all(|resource| resource.class == "Hull"));
		asset_manager.bake("wall.glb#hulls/b").await.unwrap();
		let mesh: Link<MeshModel> = asset_manager.bake_if_not_exists("wall.glb").await.unwrap();

		let a = stored_model::<Hull>(&asset_manager, "wall.glb#hulls/a");
		let pieces: Vec<_> = a.pieces().collect();
		assert_eq!(pieces.len(), 2, "the node without geometry adds no piece");
		assert!(pieces.iter().all(|piece| piece.vertices.len() == 8 && piece.triangles.len() == 12));
		// Pieces keep the order of their nodes, each placed by its node.
		assert_eq!(pieces[0].bounding_box.min().x().abs().max(pieces[0].bounding_box.max().x().abs()), 0.5);
		assert_eq!(pieces[1].bounding_box.min().x().abs().max(pieces[1].bounding_box.max().x().abs()), 1.5);
		assert_eq!(stored_model::<Hull>(&asset_manager, "wall.glb#hulls/b").pieces().len(), 1);

		let mesh = stored_model::<MeshModel>(&asset_manager, mesh.id().as_ref());
		assert_eq!(mesh.primitives.len(), 1);
		assert_eq!(mesh.primitives[0].vertex_count, 3);
	}

	#[r#async::test]
	async fn a_hull_set_the_model_lacks_fails_to_bake() {
		let glb = generated_hull_glb(None);
		let asset_manager = gltf_asset_manager(&[("wall.glb", &glb)]);

		assert!(asset_manager.bake("wall.glb#hulls/collision").await.is_err());
	}

	#[r#async::test]
	async fn the_sidecar_generates_a_convex_set_from_the_mesh() {
		// An L-shaped cloud: the corner at the inside of the L is no corner of its convex hull.
		let positions = [
			[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [2.0, 1.0, 0.0], [1.0, 1.0, 0.0], [1.0, 2.0, 0.0], [0.0, 2.0, 0.0],
			[0.0, 0.0, 1.0], [2.0, 0.0, 1.0], [2.0, 1.0, 1.0], [1.0, 1.0, 1.0], [1.0, 2.0, 1.0], [0.0, 2.0, 1.0],
		];
		let glb = generated_hull_glb(Some(&positions));
		let asset_manager = gltf_asset_manager(&[("wall.glb", &glb), ("wall.glb.bead", b"{ hulls: { cover: 'convex' } }")]);

		asset_manager.bake("wall.glb#hulls/cover").await.unwrap();

		let cover = stored_model::<Hull>(&asset_manager, "wall.glb#hulls/cover");
		let pieces: Vec<_> = cover.pieces().collect();
		assert_eq!(pieces.len(), 1);
		assert_eq!(pieces[0].vertices.len(), 10, "the two inside corners of the L are left out");
		// Every corner is one of the mesh's positions, and the hull nodes add none.
		for corner in pieces[0].vertices {
			// The engine's handedness mirrors one axis, so compare distances from the origin along each.
			assert!(positions.iter().any(|position| position.map(f32::abs) == corner.map(f32::abs)));
		}
	}

	/// Returns a kit GLB: a `Chair` group three metres along x, turned a quarter about y and twice as large, over a
	/// `Seat` triangle and a box hull node for the set `collision`; a `Table` triangle; two nodes named `Copy`; and an
	/// empty node. Every triangle draws with the textured material `Wood`.
	fn generated_kit_glb() -> Vec<u8> {
		let mut b = GlbBuilder::default();
		let (pos, idx) = b.push_triangle();
		let corners: Vec<f32> = (0..8u32)
			.flat_map(|corner| [0, 1, 2].map(|axis| (corner >> axis & 1) as f32))
			.collect();
		let hull = b.push_f32(&corners, Some(34962), 8, "VEC3");
		b.accessors[hull]["min"] = json!([0.0, 0.0, 0.0]);
		b.accessors[hull]["max"] = json!([1.0, 1.0, 1.0]);
		let png = b.push_view(&png_4x4([120, 80, 40, 255]), None);
		b.finish_glb(json!({
			"scene": 0,
			"scenes": [{ "nodes": [0, 3, 4, 5, 6] }],
			"nodes": [
				{
					"name": "Chair", "children": [1, 2], "translation": [3.0, 0.0, 0.0],
					"rotation": [0.0, std::f32::consts::FRAC_1_SQRT_2, 0.0, std::f32::consts::FRAC_1_SQRT_2],
					"scale": [2.0, 2.0, 2.0],
				},
				{ "name": "Seat", "mesh": 0, "translation": [0.0, 1.0, 0.0] },
				{ "name": "hull.collision", "mesh": 1 },
				{ "name": "Table", "mesh": 0, "translation": [-5.0, 0.0, 0.0] },
				{ "name": "Copy", "mesh": 0 },
				{ "name": "Copy", "mesh": 0 },
				{ "name": "Empty" },
			],
			"meshes": [
				{ "primitives": [{ "attributes": { "POSITION": pos }, "indices": idx, "material": 0 }] },
				{ "primitives": [{ "attributes": { "POSITION": hull }, "mode": 0 }] },
			],
			"images": [{ "name": "Wood", "bufferView": png, "mimeType": "image/png" }],
			"textures": [{ "source": 0 }],
			"materials": [{ "name": "Wood", "pbrMetallicRoughness": { "baseColorTexture": { "index": 0 } } }],
		}))
	}

	fn kit_asset_manager(parts: &[(&'static str, &[u8])]) -> AssetManager {
		let glb = generated_kit_glb();
		let mut files: Vec<(&'static str, &[u8])> = vec![("props/kit.glb", &glb)];
		files.extend_from_slice(parts);
		gltf_asset_manager(&files)
	}

	const CHAIR: (&str, &[u8]) = ("props/Chair.mesh.bead", b"{ source: 'kit.glb', node: 'Chair' }");
	const TABLE: (&str, &[u8]) = ("props/Table.mesh.bead", b"{ source: './kit.glb', node: 'Table' }");

	#[r#async::test]
	async fn a_part_holds_its_nodes_subtree_around_the_nodes_origin() {
		let asset_manager = kit_asset_manager(&[CHAIR]);
		asset_manager.bake(CHAIR.0).await.unwrap();

		let chair: MeshModel = stored_model(&asset_manager, CHAIR.0);
		assert_eq!(chair.primitives.len(), 1, "only the seat draws");
		assert_eq!(chair.primitives[0].vertex_count, 3);
		assert!(chair.skeleton.is_none());

		// The seat spans x 0 to 1 and y 0 to 1, a metre above the chair's origin. The chair turns x into -z and doubles
		// everything, the engine mirrors z, and the three metres to the chair are dropped.
		let bounds = chair.primitives[0].bounding_box;
		assert_near(bounds.min().to_array(), [0.0, 2.0, 0.0]);
		assert_near(bounds.max().to_array(), [0.0, 4.0, 2.0]);
		assert!(asset_manager.memory_storage().get_resource(ResourceId::new("props/kit.glb")).is_none());
	}

	#[r#async::test]
	async fn parts_draw_with_their_models_own_materials() {
		let asset_manager = kit_asset_manager(&[CHAIR, TABLE]);
		for id in [CHAIR.0, TABLE.0, "props/kit.glb"] {
			asset_manager.bake(id).await.unwrap();
		}

		let materials = [CHAIR.0, TABLE.0, "props/kit.glb"].map(|id| {
			let mesh: MeshModel = stored_model(&asset_manager, id);
			mesh.materials.iter().map(|material| material.id().as_ref().to_string()).collect::<Vec<_>>()
		});
		assert_eq!(materials, [const { "props/kit.glb#materials/Wood.variant" }; 3].map(|id| vec![id.to_string()]));
	}

	#[r#async::test]
	async fn a_part_has_the_hulls_under_its_node() {
		let asset_manager = kit_asset_manager(&[CHAIR, TABLE]);

		asset_manager.bake("props/Chair.mesh.bead#hulls/collision").await.unwrap();
		let hull: Hull = stored_model(&asset_manager, "props/Chair.mesh.bead#hulls/collision");
		let piece = hull.pieces().next().unwrap();
		assert_near(piece.bounding_box.min().to_array(), [0.0, 0.0, 0.0]);
		assert_near(piece.bounding_box.max().to_array(), [2.0, 2.0, 2.0]);

		assert!(asset_manager.bake("props/Table.mesh.bead#hulls/collision").await.is_err());
		// The model's other resources stay the model's.
		assert!(asset_manager.bake("props/Chair.mesh.bead#skeleton").await.is_err());
	}

	#[r#async::test]
	async fn a_part_replaces_its_models_settings_with_its_own() {
		const GENERATED: (&str, &[u8]) = (
			"props/Table.mesh.bead",
			b"{ source: 'kit.glb', node: 'Table', lightmap_uvs: { resolution: 1 } }",
		);
		// The part's bad resolution fails only the part, and the model's only the other part.
		let asset_manager = kit_asset_manager(&[CHAIR, GENERATED]);
		assert!(asset_manager.bake(GENERATED.0).await.is_err());
		asset_manager.bake(CHAIR.0).await.unwrap();

		let asset_manager = kit_asset_manager(&[
			CHAIR,
			("props/kit.glb.bead", b"{ lightmap_uvs: { resolution: 1 } }"),
			("props/Table.mesh.bead", b"{ source: 'kit.glb', node: 'Table', lightmap_uvs: { resolution: 64 } }"),
		]);
		assert!(asset_manager.bake(CHAIR.0).await.is_err());
		asset_manager.bake(TABLE.0).await.unwrap();
	}

	#[r#async::test]
	async fn a_part_that_names_no_single_drawable_node_fails_to_bake() {
		for manifest in [
			"{ source: 'kit.glb', node: 'Sofa' }",
			"{ source: 'kit.glb', node: 'Copy' }",
			"{ source: 'kit.glb', node: 'Empty' }",
			"{ source: 'missing.glb', node: 'Chair' }",
			"{ source: 'kit.fbx', node: 'Chair' }",
			"{ source: 'kit.glb' }",
			"{ source: 'kit.glb', node: 'Chair', images: { mips: false } }",
		] {
			let asset_manager = kit_asset_manager(&[("props/bad.mesh.bead", manifest.as_bytes())]);
			assert!(asset_manager.bake("props/bad.mesh.bead").await.is_err(), "{manifest}");
		}

		let glb = generated_skeletal_glb();
		let skinned = gltf::Gltf::from_slice(&glb).unwrap();
		let node = skinned.nodes().find(|node| node.skin().is_some()).unwrap().name().unwrap().to_string();
		let manifest = format!("{{ source: 'rig.glb', node: '{node}' }}");
		let asset_manager = gltf_asset_manager(&[("rig.glb", &glb), ("body.mesh.bead", manifest.as_bytes())]);
		assert!(asset_manager.bake("body.mesh.bead").await.is_err());
	}

	#[r#async::test]
	async fn editing_the_model_or_its_sidecar_makes_a_part_stale() {
		let asset_manager = kit_asset_manager(&[CHAIR]);
		asset_manager.bake(CHAIR.0).await.unwrap();
		let stored =
			crate::resource::ReadStorageBackend::read_provenance(asset_manager.memory_storage(), ResourceId::new(CHAIR.0))
				.unwrap()
				.unwrap();
		let sources = asset_manager.test_sources();
		assert!(crate::asset::manager::stale_sources(&stored, sources).await.is_empty());

		sources.add_file("props/kit.glb.bead", b"{ lods: { enabled: false } }");
		sources.add_file("props/kit.glb", &generated_textured_triangle_glb_named("Chair"));
		let mut stale = crate::asset::manager::stale_sources(&stored, sources).await;
		stale.sort();
		assert_eq!(stale, ["props/kit.glb", "props/kit.glb.bead"]);
	}

	#[r#async::test]
	async fn a_model_lists_its_nodes_and_which_can_be_parts() {
		let asset_manager = kit_asset_manager(&[("props/kit.glb.bead", b"{ asset: { '*': { asset: 'oak.bema' } } }")]);
		let model = asset_manager.model("props/kit.glb", &[]).await.unwrap();

		let nodes = model
			.nodes
			.iter()
			.map(|node| (node.name.as_str(), node.depth, node.triangles, node.problem.clone()))
			.collect::<Vec<_>>();
		assert_eq!(
			nodes,
			[
				("Chair", 0, 1, None),
				("Seat", 1, 1, None),
				("Table", 0, 1, None),
				("Copy", 0, 1, Some(PartProblem::Repeated(2))),
				("Copy", 0, 1, Some(PartProblem::Repeated(2))),
				("Empty", 0, 0, Some(PartProblem::Empty)),
			]
		);
		assert_eq!(model.hulls, ["collision"]);
		assert_eq!(model.materials[0].name.as_deref(), Some("Wood"));
		assert_eq!(model.materials[0].binding, ModelMaterialBinding::Variant("oak.bema".to_string()));
		assert!(!model.skeletal);
		assert!(asset_manager.memory_storage().get_resources().is_empty(), "describing bakes nothing");

		let rig = gltf_asset_manager(&[("rig.glb", &generated_skeletal_glb())])
			.model("rig.glb", &[])
			.await
			.unwrap();
		assert!(rig.skeletal);
		assert!(rig.nodes.iter().any(|node| node.problem == Some(PartProblem::Skinned)));
	}

	fn change(path: &[&str], value: Option<Value>) -> SettingChange {
		(path.iter().map(|key| (*key).to_string()).collect(), value)
	}

	#[r#async::test]
	async fn changes_show_what_a_model_would_bake_with_before_they_are_written() {
		let asset_manager = kit_asset_manager(&[("props/kit.glb.bead", b"{ lods: { max_levels: 3 } }")]);
		let id = "props/kit.glb";
		let changes = [
			change(&["precision", "normals"], Some(json!("full"))),
			change(&["lods", "max_levels"], None),
		];

		let model = asset_manager.model(id, &changes).await.unwrap();
		assert_eq!(model.settings["precision"]["normals"], "full");
		assert_eq!(model.settings["lods"]["max_levels"], 8, "the default is back");
		assert!(
			asset_manager
				.model(id, &[change(&["lods", "max_levels"], Some(json!(99)))])
				.await
				.is_err()
		);
		assert_eq!(
			asset_manager.model(id, &[]).await.unwrap().settings["lods"]["max_levels"],
			3,
			"nothing is written"
		);

		asset_manager.set_settings(id, &changes).await.unwrap();
		assert_eq!(asset_manager.model(id, &[]).await.unwrap(), model);
	}

	#[r#async::test]
	async fn a_changed_setting_goes_to_the_sidecar_and_reads_back_over_what_it_inherits() {
		let asset_manager = kit_asset_manager(&[
			("props/.bead", b"{ lods: { max_levels: 3 } }"),
			("props/kit.glb.bead", b"{ precision: { normals: 'full' } }"),
		]);
		let id = "props/kit.glb";
		let set = async |path: &[&str], value: Option<Value>| asset_manager.set_settings(id, &[change(path, value)]).await;

		let model = asset_manager.model(id, &[]).await.unwrap();
		assert_eq!(model.settings["lods"]["max_levels"], 3);
		assert_eq!(model.settings["lods"]["max_error"], 0.25);
		assert_eq!(model.settings["precision"], json!({ "position_step": 0.0005, "normals": "full" }));
		assert_eq!(model.settings["impostor"], Value::Null);

		set(&["lods", "max_levels"], Some(json!(5))).await.unwrap();
		set(&["impostor", "frames"], Some(json!(8))).await.unwrap();
		let model = asset_manager.model(id, &[]).await.unwrap();
		assert_eq!(model.settings["lods"]["max_levels"], 5);
		assert_eq!(model.settings["impostor"]["resolution"], 2048);
		assert_eq!(model.own.unwrap()["precision"]["normals"], "full", "other keys stay");

		set(&["lods", "max_levels"], None).await.unwrap();
		assert_eq!(asset_manager.model(id, &[]).await.unwrap().settings["lods"]["max_levels"], 3);

		// What a bake would reject isn't written.
		let before = asset_manager.model(id, &[]).await.unwrap().own;
		for (path, value) in [
			(&["lods", "max_levels"][..], json!(9)),
			(&["lods", "levels"], json!(2)),
			(&["impostor", "resolution"], json!(64)),
			(&["hulls", "cover"], json!("concave")),
			(&["images", "coverage"], json!(2.0)),
			(&["asset", "Wood"], json!("oak.bema")),
			(&["root_bone"], json!(1)),
		] {
			assert!(set(path, Some(value)).await.is_err(), "{path:?}");
		}
		assert_eq!(asset_manager.model(id, &[]).await.unwrap().own, before);
	}

	#[r#async::test]
	async fn a_bake_without_lightmaps_ignores_lightmap_uvs_and_keeps_them_in_the_file() {
		let files: &[(&'static str, &[u8])] = &[
			("kit.glb", &generated_kit_glb()),
			("kit.glb.bead", b"{ lightmap_uvs: { resolution: 128 } }"),
			("Chair.mesh.bead", b"{ source: 'kit.glb', node: 'Chair' }"),
		];
		for lightmaps in [false, true] {
			let asset_manager = model_asset_manager(files, GLTFAssetHandler::default().with_lightmap_uvs(lightmaps));
			for id in ["kit.glb", "Chair.mesh.bead"] {
				let ignored = asset_manager.model(id, &[]).await.unwrap().ignored;
				assert_eq!(ignored.contains(&"lightmap_uvs"), !lightmaps, "{id}");
			}

			// A change to another setting leaves the ignored one as it was.
			asset_manager
				.set_settings("kit.glb", &[change(&["lods", "max_levels"], Some(json!(2)))])
				.await
				.unwrap();
			assert_eq!(
				asset_manager.model("kit.glb", &[]).await.unwrap().own.unwrap()["lightmap_uvs"]["resolution"],
				128
			);
		}
	}

	#[r#async::test]
	async fn a_parts_settings_go_to_its_own_file() {
		let asset_manager = kit_asset_manager(&[CHAIR, ("props/kit.glb.bead", b"{ lods: { max_levels: 3 } }")]);

		asset_manager
			.set_settings(CHAIR.0, &[change(&["lods", "max_error"], Some(json!(0.1)))])
			.await
			.unwrap();
		let part = asset_manager.model(CHAIR.0, &[]).await.unwrap();
		assert_eq!(part.part.as_deref(), Some("Chair"));
		assert_eq!(part.settings["lods"]["max_levels"], 3, "the model's setting still applies");
		assert_eq!(part.settings["lods"]["max_error"], 0.1);
		asset_manager.bake(CHAIR.0).await.unwrap();

		// The model's materials aren't the part's to change, and a part needs its node.
		assert!(
			asset_manager
				.set_settings(CHAIR.0, &[change(&["images", "mips"], Some(json!(false)))])
				.await
				.is_err()
		);
		assert!(asset_manager.set_settings(CHAIR.0, &[change(&["node"], None)]).await.is_err());
	}

	#[r#async::test]
	async fn a_set_both_authored_and_generated_fails_to_bake() {
		let glb = generated_hull_glb(None);
		let asset_manager = gltf_asset_manager(&[("wall.glb", &glb), ("wall.glb.bead", b"{ hulls: { a: 'convex' } }")]);

		assert!(asset_manager.bake("wall.glb#hulls/a").await.is_err());
		// The other authored set still bakes.
		asset_manager.bake("wall.glb#hulls/b").await.unwrap();
	}
}

use std::{borrow::Cow, collections::HashMap};

use math::{AffineMatrix, Orientation, Point, Scale, UnitVector, Vector};
use maths_rs::{
	mat::{MatDeterminant, MatInverse, MatScale, MatTranslate, MatTranspose},
	vec::Vec3,
};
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
	ProcessedAsset, Link,
	asset::{self},
	formats::bemx::{self, gltf::material_from_gltf, import::ImportedMaterial},
	processing::processors::{
		image::{
			ImageSource, METALLIC_ROUGHNESS_PACKING, Semantic, SourceChannels, SourceEncoding, channel_packing_for_semantic,
			guess_semantic_from_name,
		},
		mesh::{MeshPrimitiveSource, MeshProcessorSession, MeshSettings, VertexSkin},
	},
	resources::{
		ModelSpace,
		geometry::animation::{Animation, Curve, NodeTrack},
		shading::material::VariantModel,
		geometry::skeleton::{LocalTransform, SkeletonModel, SkeletonNode, SkinBinding, SkinJoint, SkinPaletteEntry},
	},
	types::{VertexComponent, VertexSemantics},
};
