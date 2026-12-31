use super::{AssembledArm, AssembledMaterial, MaterialParameter, ProgramGenerator, ProgramModules, Query};
use crate::formats::bemx;
use crate::shader::program::LinkingShaderCompiler;
use crate::types::{AlphaMode, ShaderTypes};
use crate::{
	Link,
	asset::{
		ResourceId, handler::implementations::shaders::bema::BEMAAssetHandler, manager::AssetManager,
		storage_backend::tests::TestStorageBackend as AssetTestStorageBackend,
	},
	r#async,
	resource::storage_backend::MemoryStorageBackend,
	resources::shading::material::{MaterialModel, Shader, ValueModel, VariantModel},
	shader::generator::ShaderGenerationSettings,
};

const SURFACE_GRAPH: &str = r#"{ nodes: [{ name: "surface", node: "surface" }] }"#;
const COLOR_GRAPH: &str = r#"{ nodes: [{ name: "color", node: "parameter", parameter: "color", type: "vector4" }, { name: "rgb", node: "swizzle", in: "color", channels: "rgb" }, { name: "surface", node: "surface", base_color: "rgb" }] }"#;
const COVERAGE_GRAPH: &str = r#"{ nodes: [{ name: "strength", node: "parameter", parameter: "strength", type: "float" }, { name: "surface", node: "surface", opacity: "strength" }] }"#;
const HIT_PROGRAM: &str =
	"SurfaceHit: struct { distance: f32 }\nmain: fn (payload: SurfaceHit) -> SurfaceHit { return payload; }";

fn empty_main<'a>() -> besl::parser::Node<'a> {
	besl::parser::Node::root_with_children(vec![besl::parser::Node::main_function(Vec::new())])
}

fn hash_static_key(material: &AssembledMaterial<'_>) -> u32 {
	material
		.static_values
		.iter()
		.flatten()
		.fold(material.identity as u32, |key, value| {
			key.rotate_left(5) ^ value.to_bits()
		})
}

fn bema_manager(files: &[(&'static str, &str)], generator: impl ProgramGenerator + 'static) -> AssetManager {
	let sources = AssetTestStorageBackend::new();
	for &(name, content) in files {
		sources.add_file(name, content.as_bytes());
	}
	let mut manager = AssetManager::new(sources, MemoryStorageBackend::new());
	manager.set_program_generator("World", generator);
	manager.set_shader_compiler(LinkingShaderCompiler);
	manager.add_asset_handler(BEMAAssetHandler);
	manager
}

fn stored_material(storage: &MemoryStorageBackend, id: &str) -> MaterialModel {
	crate::from_slice(&storage.get_resource(ResourceId::new(id)).expect(id).resource).expect(id)
}

fn stored_variant(storage: &MemoryStorageBackend, id: &str) -> VariantModel {
	crate::from_slice(&storage.get_resource(ResourceId::new(id)).expect(id).resource).expect(id)
}

fn stored_shader(storage: &MemoryStorageBackend, id: &str) -> Shader {
	crate::from_slice(&storage.get_resource(ResourceId::new(id)).expect(id).resource).expect(id)
}

fn stored_assembled(storage: &MemoryStorageBackend) -> super::AssembledShader {
	let assembled = storage.get_resource(ResourceId::new("shaders.uber")).expect("shaders.uber");
	assert_eq!(assembled.class, "AssembledShader");
	crate::from_slice(&assembled.resource).expect("AssembledShader")
}

/// Isolates importer tests from renderer-specific material shader contracts.
pub struct MinimalTestShaderGenerator;

impl ProgramGenerator for MinimalTestShaderGenerator {
	fn identity(&self) -> u64 {
		0
	}

	fn generate<'a>(
		&self,
		_: &'a bemx::Graph,
		_: &'a [MaterialParameter],
		_: &'a [AssembledArm<'a>],
		_: &'a ProgramModules,
		_: &mut dyn FnMut(&str),
	) -> Result<Option<(besl::parser::Node<'a>, ShaderGenerationSettings)>, String> {
		Ok(Some((empty_main(), ShaderGenerationSettings::compute(utils::Extent::line(128)))))
	}
}

struct HitTestShaderGenerator;

impl ProgramGenerator for HitTestShaderGenerator {
	fn identity(&self) -> u64 {
		0
	}

	fn generate<'a>(
		&self,
		graph: &'a bemx::Graph,
		parameters: &'a [MaterialParameter],
		_: &'a [AssembledArm<'a>],
		modules: &'a ProgramModules,
		read: &mut dyn FnMut(&str),
	) -> Result<Option<(besl::parser::Node<'a>, ShaderGenerationSettings)>, String> {
		MinimalTestShaderGenerator.generate(graph, parameters, &[], modules, read)
	}

	fn generate_hit<'a>(
		&self,
		_: &'a bemx::Graph,
		_: &'a [MaterialParameter],
		_: &'a ProgramModules,
		_: &mut dyn FnMut(&str),
	) -> Result<Option<besl::parser::Node<'a>>, String> {
		besl::parse(HIT_PROGRAM).map(Some).map_err(|error| format!("{error:?}"))
	}
}

struct FragmentTestGenerator;

impl ProgramGenerator for FragmentTestGenerator {
	fn identity(&self) -> u64 {
		1
	}

	fn generate<'a>(
		&self,
		_: &'a bemx::Graph,
		_: &'a [MaterialParameter],
		_: &'a [AssembledArm<'a>],
		_: &'a ProgramModules,
		_: &mut dyn FnMut(&str),
	) -> Result<Option<(besl::parser::Node<'a>, ShaderGenerationSettings)>, String> {
		Ok(Some((empty_main(), ShaderGenerationSettings::fragment())))
	}
}

struct EmbeddingTestGenerator;

impl ProgramGenerator for EmbeddingTestGenerator {
	fn identity(&self) -> u64 {
		2
	}

	fn embedded_domains(&self) -> &[&str] {
		&["Decal"]
	}

	fn embedded_key(&self, material: &AssembledMaterial<'_>) -> Result<Option<u32>, String> {
		Ok(Some(hash_static_key(material)))
	}

	fn generate<'a>(
		&self,
		_: &'a bemx::Graph,
		_: &'a [MaterialParameter],
		embedded: &'a [AssembledArm<'a>],
		_: &'a ProgramModules,
		_: &mut dyn FnMut(&str),
	) -> Result<Option<(besl::parser::Node<'a>, ShaderGenerationSettings)>, String> {
		Ok(Some((
			empty_main(),
			ShaderGenerationSettings::compute(utils::Extent::line(1 + embedded.len() as u32)),
		)))
	}
}

struct AssemblingTestGenerator {
	colliding: bool,
	masked_only: bool,
}

impl ProgramGenerator for AssemblingTestGenerator {
	fn identity(&self) -> u64 {
		0
	}

	fn generate<'a>(
		&self,
		_: &'a bemx::Graph,
		_: &'a [MaterialParameter],
		_: &'a [AssembledArm<'a>],
		_: &'a ProgramModules,
		_: &mut dyn FnMut(&str),
	) -> Result<Option<(besl::parser::Node<'a>, ShaderGenerationSettings)>, String> {
		Ok(None)
	}

	fn assembles(&self, id: &str) -> bool {
		id == "shaders.uber"
	}

	fn assembled_query(&self, _: &str, query: Query) -> Result<Query, String> {
		Ok(if self.masked_only {
			query.eq("alpha_mode", AlphaMode::Mask(0.0).query_value())
		} else {
			query
		})
	}

	fn assembled_key(&self, _: &str, material: &AssembledMaterial<'_>) -> Result<Option<u32>, String> {
		if self.masked_only && !matches!(material.alpha_mode, AlphaMode::Mask(_)) {
			return Err(format!("unexpected {:?} variant in masked-only shader", material.alpha_mode));
		}
		Ok(Some(if self.colliding { 7 } else { hash_static_key(material) }))
	}

	fn generate_assembled<'a>(
		&self,
		_: &str,
		arms: &'a [AssembledArm<'a>],
		_: &'a ProgramModules,
		_: &mut dyn FnMut(&str),
	) -> Result<(besl::parser::Node<'a>, ShaderGenerationSettings), String> {
		Ok((
			empty_main(),
			ShaderGenerationSettings::compute(utils::Extent::square(8)).name(format!("assembled_{}", arms.len())),
		))
	}
}

struct RecordingInterceptor {
	wants: fn(&str) -> bool,
	products: flume::Sender<(String, String)>,
}

impl crate::asset::intercept::BakeInterceptor for RecordingInterceptor {
	fn wants(&self, name: &str) -> bool {
		(self.wants)(name)
	}

	fn receive(&self, name: String, content: Vec<u8>) {
		let _ = self.products.send((name, String::from_utf8(content).expect("UTF-8")));
	}
}

async fn intercepted_material_products(wants: fn(&str) -> bool) -> Vec<(String, String)> {
	let (products, received) = flume::unbounded();
	let mut manager = bema_manager(
		&[
			("hit_material.bema", r#"{ "domain": "World", "graph": "hit.bemx", "variables": [] }"#),
			("hit.bemx", SURFACE_GRAPH),
		],
		HitTestShaderGenerator,
	);
	manager.set_interceptor(Box::new(RecordingInterceptor { wants, products }));
	let _: Link<MaterialModel> = manager.bake_if_not_exists("hit_material.bema").await.unwrap();
	let mut products = received.drain().collect::<Vec<_>>();
	products.sort();
	products
}

fn domain_asset_manager(domain: &str) -> AssetManager {
	let mat = format!(r#"{{ "domain": "{domain}", "graph": "domain.bemx", "variables": [] }}"#);
	let mut manager = bema_manager(&[("domain_material.bema", &mat), ("domain.bemx", SURFACE_GRAPH)], MinimalTestShaderGenerator);
	manager.set_program_generator("UI", FragmentTestGenerator);
	manager
}

fn assembling_asset_manager(colors: &[&str], colliding: bool) -> AssetManager {
	let manager = bema_manager(
		&[
			(
				"assembled_material.bema",
				r#"{ "domain": "World", "graph": "assembled.bemx", "variables": [{ "name": "color", "data_type": "vec4f", "type": "Static", "value": "White" }] }"#,
			),
			("assembled.bemx", COLOR_GRAPH),
		],
		AssemblingTestGenerator {
			colliding,
			masked_only: false,
		},
	);
	for (index, color) in colors.iter().enumerate() {
		manager.test_sources().add_file(
			format!("variant_{index}.bema").leak(),
			format!(r#"{{ "parent": "assembled_material.bema", "variables": [{{ "name": "color", "value": {color} }}] }}"#)
				.as_bytes(),
		);
	}
	manager
}

async fn bake_variants(manager: &AssetManager, count: usize) {
	for index in 0..count {
		let _: Link<VariantModel> = manager.bake_if_not_exists(&format!("variant_{index}.bema")).await.unwrap();
	}
}

fn coverage_asset_manager(graph: &str, material_fields: &str, variants: &[(&str, &str)]) -> AssetManager {
	let foliage = format!(
		r#"{{ "domain": "World", "graph": "foliage.bemx", {material_fields} "variables": [{{ "name": "strength", "data_type": "float", "type": "Static", "value": 1.0 }}] }}"#
	);
	let manager = bema_manager(
		&[("foliage.bema", &foliage), ("foliage.bemx", graph)],
		MinimalTestShaderGenerator,
	);
	for (name, fields) in variants {
		manager.test_sources().add_file(
			format!("{name}.bema").leak(),
			format!(r#"{{ "parent": "foliage.bema", "variables": [{{ "name": "strength", "value": 0.5 }}] {fields} }}"#)
				.as_bytes(),
		);
	}
	manager
}

#[r#async::test]
async fn dynamic_variables_bake_their_defaults() {
	let manager = bema_manager(
		&[
			(
				"dynamic_material.bema",
				r#"{
					"domain": "World", "graph": "dynamic.bemx",
					"variables": [
						{ "name": "tint", "data_type": "vec4f", "type": "Dynamic", "value": [0.5, 0.25, 1.0, 1.0] },
						{ "name": "glow", "data_type": "float", "type": "Dynamic", "value": 2 },
						{ "name": "roughness", "data_type": "float", "type": "Static", "value": 0.75 }
					]
				}"#,
			),
			(
				"dynamic.bemx",
				r#"{ nodes: [{ name: "tint", node: "parameter", parameter: "tint", type: "vector4" }, { name: "rgb", node: "swizzle", in: "tint", channels: "rgb" }, { name: "surface", node: "surface", base_color: "rgb" }] }"#,
			),
			(
				"dynamic_variant.bema",
				r#"{ "parent": "dynamic_material.bema", "variables": [{ "name": "tint", "value": "White" }, { "name": "roughness", "value": 0.25 }] }"#,
			),
		],
		MinimalTestShaderGenerator,
	);
	let _: Link<VariantModel> = manager.bake_if_not_exists("dynamic_variant.bema").await.unwrap();
	let storage = manager.memory_storage();

	let material = stored_material(&storage, "dynamic_material.bema");
	let params: Vec<_> = material
		.parameters
		.iter()
		.map(|p| (p.name.as_str(), p.dynamic, p.value.clone()))
		.collect();
	assert!(matches!(
		params.as_slice(),
		[
			("tint", true, ValueModel::Vector4([0.5, 0.25, 1.0, 1.0])),
			("glow", true, ValueModel::Scalar(2.0)),
			("roughness", false, ValueModel::Scalar(0.75)),
		]
	));

	let variant = stored_variant(&storage, "dynamic_variant.bema");
	let vars: Vec<_> = variant
		.variables
		.iter()
		.map(|v| (v.name.as_str(), v.dynamic, v.value.clone()))
		.collect();
	assert!(matches!(
		vars.as_slice(),
		[
			("tint", true, ValueModel::Vector4([1.0, 1.0, 1.0, 1.0])),
			("glow", true, ValueModel::Scalar(2.0)),
			("roughness", false, ValueModel::Scalar(0.25)),
		]
	));
}

#[r#async::test]
async fn materials_store_a_hit_shader_when_the_generator_builds_one() {
	let manager = bema_manager(
		&[
			("hit_material.bema", r#"{ "domain": "World", "graph": "hit.bemx", "variables": [] }"#),
			("hit.bemx", SURFACE_GRAPH),
		],
		HitTestShaderGenerator,
	);
	let _: Link<MaterialModel> = manager.bake_if_not_exists("hit_material.bema").await.unwrap();
	let storage = manager.memory_storage();

	let shaders: Vec<_> = stored_material(&storage, "hit_material.bema")
		.shaders
		.iter()
		.map(|s| s.shader.to_string())
		.collect();
	assert_eq!(shaders, ["hit_material.bema#shader", "hit_material.bema#hit-shader"]);
	assert_eq!(
		stored_shader(&storage, "hit_material.bema#hit-shader").stage,
		ShaderTypes::ClosestHit
	);
}

#[r#async::test]
async fn an_intercepted_bake_emits_the_sources_of_every_shader_it_compiles() {
	assert_eq!(intercepted_material_products(|_| false).await, Vec::new());

	let extension = crate::shader::besl::backends::platform::PlatformShaderLanguage::current_platform().extension();
	let products = intercepted_material_products(|name| {
		name.rsplit_once('.').map(|(_, ext)| ext)
			== Some(crate::shader::besl::backends::platform::PlatformShaderLanguage::current_platform().extension())
	})
	.await;
	let names: Vec<_> = products.iter().map(|(name, _)| name.as_str()).collect();
	assert_eq!(
		names,
		[
			format!("hit_material.bema#hit-shader.{extension}"),
			format!("hit_material.bema#shader.{extension}")
		]
	);
	assert!(products.iter().all(|(_, source)| !source.trim().is_empty()));

	let products = intercepted_material_products(|name| name.ends_with(".besl")).await;
	let hit = besl::write(&besl::parse(HIT_PROGRAM).unwrap());
	assert_eq!(
		products,
		[
			("hit_material.bema#hit-shader.besl".to_string(), hit),
			("hit_material.bema#shader.besl".to_string(), "main: fn () -> void {\n}\n".to_string()),
		]
	);
}

#[r#async::test]
async fn a_dynamic_texture_fails_to_bake() {
	let manager = bema_manager(
		&[
			(
				"dynamic_texture.bema",
				r#"{ "domain": "World", "graph": "dynamic_texture.bemx", "variables": [{ "name": "albedo", "data_type": "Texture2D", "type": "Dynamic", "value": "albedo.png" }] }"#,
			),
			("dynamic_texture.bemx", SURFACE_GRAPH),
		],
		MinimalTestShaderGenerator,
	);
	let baked: Result<Link<MaterialModel>, _> = manager.bake_if_not_exists("dynamic_texture.bema").await;
	assert!(baked.is_err());
}

#[r#async::test]
async fn a_material_bakes_through_the_generator_of_its_domain() {
	for (domain, stage) in [("World", ShaderTypes::Compute), ("UI", ShaderTypes::Fragment)] {
		let manager = domain_asset_manager(domain);
		let link: Link<MaterialModel> = manager.bake_if_not_exists("domain_material.bema").await.unwrap();
		let storage = manager.memory_storage();
		assert_eq!(stored_material(&storage, link.id().as_ref()).domain, domain);
		assert_eq!(stored_shader(&storage, "domain_material.bema#shader").stage, stage, "{domain}");
	}

	let baked: Result<Link<MaterialModel>, _> = domain_asset_manager("Hologram")
		.bake_if_not_exists("domain_material.bema")
		.await;
	assert!(baked.is_err());
}

#[r#async::test]
async fn a_material_embeds_every_variant_of_the_domains_its_generator_names() {
	let variant = |color: &str| format!(r#"{{ "parent": "mark.bema", "variables": [{{ "name": "color", "value": {color} }}] }}"#);
	let white = variant("\"White\"");
	let mut manager = bema_manager(
		&[
			("surface.bema", r#"{ "domain": "World", "graph": "surface.bemx", "variables": [] }"#),
			("surface.bemx", SURFACE_GRAPH),
			(
				"mark.bema",
				r#"{ "domain": "Decal", "graph": "mark.bemx", "variables": [{ "name": "color", "data_type": "vec4f", "type": "Static", "value": "White" }] }"#,
			),
			("mark.bemx", COLOR_GRAPH),
			("hole.bema", &white),
			("dent.bema", &white),
		],
		EmbeddingTestGenerator,
	);
	manager.set_program_generator(
		"Decal",
		AssemblingTestGenerator {
			colliding: false,
			masked_only: false,
		},
	);
	let stored = |id: &str| manager.memory_storage().get_resource(ResourceId::new(id));
	let shader = || stored("surface.bema#shader").unwrap().resource;

	manager.bake_if_stale("surface.bema").await.unwrap();
	assert!(stored("hole.bema").is_some() && stored("dent.bema").is_some());
	let one_arm = shader();

	manager.bake_if_stale("surface.bema").await.unwrap();
	assert_eq!(shader(), one_arm);

	manager.test_sources().add_file("scorch.bema", variant("[0.1, 0.1, 0.1, 1.0]").as_bytes());
	manager.bake_if_stale("surface.bema").await.unwrap();
	assert!(stored("scorch.bema").is_some());
	assert_ne!(shader(), one_arm);
}

#[r#async::test]
async fn assembled_shaders_hold_one_arm_per_distinct_material() {
	let colors = ["\"White\"", "[0.5, 0.25, 1.0, 1.0]", "\"White\"", "[0.0, 1.0, 0.0, 1.0]"];
	let manager = assembling_asset_manager(&colors, false);
	let storage = manager.memory_storage();

	bake_variants(&manager, 3).await;
	manager.bake("shaders.uber").await.unwrap();
	let keys = stored_assembled(&storage).keys;
	assert_eq!(keys.len(), 2, "keys: {keys:?}");
	assert!(keys.is_sorted(), "keys: {keys:?}");

	bake_variants(&manager, 4).await;
	manager.bake("shaders.uber").await.unwrap();
	let grown = stored_assembled(&storage).keys;
	assert_eq!(grown.len(), 3, "keys: {grown:?}");
	assert!(keys.iter().all(|key| grown.contains(key)));
}

#[r#async::test]
async fn a_replaced_assembled_shader_is_not_stored() {
	let manager = assembling_asset_manager(&["\"White\"", "[0.5, 0.25, 1.0, 1.0]"], false);
	let storage = manager.memory_storage();

	bake_variants(&manager, 1).await;
	manager.bake_if_stale("shaders.uber").await.unwrap();
	let replaced = stored_assembled(&storage).shader;

	bake_variants(&manager, 2).await;
	manager.bake_if_stale("shaders.uber").await.unwrap();
	assert_ne!(stored_assembled(&storage).shader, replaced);

	let result = manager.bake_if_stale(&replaced).await;
	assert!(
		matches!(
			result,
			Err(crate::asset::manager::LoadMessages::FailedToBake {
				error: crate::asset::handler::LoadErrors::RequestedNotStored,
				..
			})
		),
		"{result:?}"
	);
}

#[r#async::test]
async fn solved_variants_keep_their_static_values() {
	let manager = bema_manager(
		&[
			(
				"statics_material.bema",
				r#"{
					"domain": "World", "graph": "statics.bemx",
					"variables": [
						{ "name": "tint", "data_type": "vec4f", "type": "Dynamic", "value": [0.5, 0.25, 1.0, 1.0] },
						{ "name": "roughness", "data_type": "float", "type": "Static", "value": 0.75 },
						{ "name": "color", "data_type": "vec4f", "type": "Static", "value": "White" }
					]
				}"#,
			),
			("statics.bemx", COLOR_GRAPH),
			(
				"statics_variant.bema",
				r#"{ "parent": "statics_material.bema", "variables": [{ "name": "roughness", "value": 0.25 }, { "name": "color", "value": [0.0, 0.5, 1.0, 1.0] }] }"#,
			),
		],
		AssemblingTestGenerator {
			colliding: false,
			masked_only: false,
		},
	);
	let _: Link<VariantModel> = manager.bake_if_not_exists("statics_variant.bema").await.unwrap();

	let stored = stored_variant(&manager.memory_storage(), "statics_variant.bema");
	let solved: crate::Reference<crate::resources::shading::material::Variant> =
		crate::resource::resource_manager::ResourceManager::from_boxed(manager.into_storage().1)
			.request("statics_variant.bema")
			.await
			.unwrap();

	let stored: Vec<_> = stored.static_values().collect();
	assert_eq!(stored, [&[0.25][..], &[0.0, 0.5, 1.0, 1.0][..]]);
	assert_eq!(solved.resource().static_values().collect::<Vec<_>>(), stored);
}

#[r#async::test]
async fn variants_inherit_and_override_alpha_mode_and_sidedness() {
	let manager = coverage_asset_manager(
		COVERAGE_GRAPH,
		r#""alpha_mode": "Mask", "alpha_cutoff": 0.3, "double_sided": true,"#,
		&[
			("inherits", ""),
			("sharper", r#", "alpha_cutoff": 0.7"#),
			("solid", r#", "alpha_mode": "Opaque", "double_sided": false"#),
		],
	);
	let storage = manager.memory_storage();
	let link: Link<MaterialModel> = manager.bake_if_not_exists("foliage.bema").await.unwrap();
	let material = stored_material(&storage, link.id().as_ref());
	assert_eq!((material.alpha_mode, material.double_sided), (AlphaMode::Mask(0.3), true));

	for (name, alpha_mode, double_sided) in [
		("inherits", AlphaMode::Mask(0.3), true),
		("sharper", AlphaMode::Mask(0.7), true),
		("solid", AlphaMode::Opaque, false),
	] {
		let id = format!("{name}.bema");
		let _: Link<VariantModel> = manager.bake_if_not_exists(&id).await.unwrap();
		let variant = stored_variant(&storage, &id);
		assert_eq!((variant.alpha_mode, variant.double_sided), (alpha_mode, double_sided), "{name}");
	}
}

#[r#async::test]
async fn assembled_shaders_query_only_the_variants_their_generator_asks_for() {
	let mut manager = coverage_asset_manager(
		COVERAGE_GRAPH,
		r#""alpha_mode": "Mask","#,
		&[("masked", ""), ("solid", r#", "alpha_mode": "Opaque""#)],
	);
	manager.set_program_generator(
		"World",
		AssemblingTestGenerator {
			colliding: false,
			masked_only: true,
		},
	);
	let storage = manager.memory_storage();
	for id in ["masked.bema", "solid.bema"] {
		let _: Link<VariantModel> = manager.bake_if_not_exists(id).await.unwrap();
	}
	manager.bake("shaders.uber").await.unwrap();
	assert_eq!(stored_assembled(&storage).keys.len(), 1);
}

#[r#async::test]
async fn materials_default_to_opaque_one_sided_and_a_half_cutoff() {
	let manager = coverage_asset_manager(COVERAGE_GRAPH, "", &[("masked", r#", "alpha_mode": "Mask""#)]);
	let storage = manager.memory_storage();
	let _: Link<VariantModel> = manager.bake_if_not_exists("masked.bema").await.unwrap();
	let variant = stored_variant(&storage, "masked.bema");
	let material = stored_material(&storage, variant.material.id().as_ref());

	assert_eq!((material.alpha_mode, material.double_sided), (AlphaMode::Opaque, false));
	assert_eq!(variant.alpha_mode, AlphaMode::Mask(0.5));
}

#[r#async::test]
async fn invalid_alpha_mode_cutoff_or_sidedness_fails_to_bake() {
	for fields in [
		r#""alpha_mode": "Cutout","#,
		r#""alpha_mode": "Mask", "alpha_cutoff": 1.5,"#,
		r#""alpha_cutoff": "0.5","#,
		r#""double_sided": "true","#,
	] {
		let manager = coverage_asset_manager(COVERAGE_GRAPH, fields, &[]);
		let baked: Result<Link<MaterialModel>, _> = manager.bake_if_not_exists("foliage.bema").await;
		assert!(baked.is_err(), "{fields}");
	}
}

#[r#async::test]
async fn reading_the_backdrop_needs_a_blended_material() {
	const BACKDROP_GRAPH: &str = r#"{ nodes: [{ name: "strength", node: "parameter", parameter: "strength", type: "float" }, { name: "behind", node: "scenecolor" }, { name: "tinted", node: "multiply", in1: "behind", in2: "strength" }, { name: "surface", node: "surface", transmission: "tinted" }] }"#;

	let manager = coverage_asset_manager(
		BACKDROP_GRAPH,
		r#""alpha_mode": "Blend","#,
		&[("clear", ""), ("solid", r#", "alpha_mode": "Opaque""#)],
	);
	let _: Link<VariantModel> = manager.bake_if_not_exists("clear.bema").await.unwrap();
	let solid: Result<Link<VariantModel>, _> = manager.bake_if_not_exists("solid.bema").await;
	assert!(solid.is_err());

	for fields in ["", r#""alpha_mode": "Mask","#] {
		let manager = coverage_asset_manager(BACKDROP_GRAPH, fields, &[]);
		let baked: Result<Link<MaterialModel>, _> = manager.bake_if_not_exists("foliage.bema").await;
		assert!(baked.is_err(), "{fields:?}");
	}
}

#[r#async::test]
async fn displacement_needs_a_bound() {
	const SWAY_GRAPH: &str = r#"{ nodes: [{ name: "strength", node: "parameter", parameter: "strength", type: "float" }, { name: "normal", node: "normal" }, { name: "lift", node: "multiply", in1: "normal", in2: "strength" }, { name: "surface", node: "surface", displacement: "lift" }] }"#;

	let manager = coverage_asset_manager(
		SWAY_GRAPH,
		r#""displacement_bound": 0.25,"#,
		&[("kept", ""), ("wider", r#", "displacement_bound": 0.5"#)],
	);
	let storage = manager.memory_storage();
	for (id, bound) in [("kept.bema", 0.25), ("wider.bema", 0.5)] {
		let _: Link<VariantModel> = manager.bake_if_not_exists(id).await.unwrap();
		assert_eq!(stored_variant(&storage, id).displacement_bound, bound);
	}

	for (graph, fields) in [
		(SWAY_GRAPH, ""),
		(SWAY_GRAPH, r#""displacement_bound": -0.1,"#),
		(SWAY_GRAPH, r#""displacement_bound": "0.25","#),
		(COVERAGE_GRAPH, r#""displacement_bound": 0.25,"#),
	] {
		let manager = coverage_asset_manager(graph, fields, &[]);
		let baked: Result<Link<MaterialModel>, _> = manager.bake_if_not_exists("foliage.bema").await;
		assert!(baked.is_err(), "{fields:?}");
	}
}

#[test]
fn shader_variants_gather_one_set_per_distinct_set_of_values() {
	use crate::resources::shading::material::{SpecializationConstant, SpecializationValue};
	use ShaderTypes::{ClosestHit, Compute};

	let scale = |v: f32| SpecializationConstant { id: 1, value: SpecializationValue::F32(v.to_bits()) };
	let transparent = |b| SpecializationConstant { id: 0, value: SpecializationValue::Bool(b) };
	let wood = || vec![(Compute, "wood#shader"), (ClosestHit, "wood#hit-shader")];

	let gathered = super::gather_specializations([
		(wood(), vec![(Compute, vec![transparent(false), scale(0.5)]), (ClosestHit, vec![scale(0.5)])]),
		(wood(), vec![(Compute, vec![scale(0.5), transparent(false)]), (ClosestHit, vec![scale(0.5)])]),
		(wood(), vec![(Compute, vec![transparent(true), scale(0.5)]), (ClosestHit, vec![scale(0.5)])]),
		(vec![(Compute, "stone#shader")], vec![(Compute, Vec::new()), (ClosestHit, vec![scale(2.0)])]),
	]);

	assert_eq!(gathered.keys().copied().collect::<Vec<_>>(), ["wood#hit-shader", "wood#shader"]);
	assert_eq!(
		gathered["wood#shader"].sets.iter().cloned().collect::<Vec<_>>(),
		[vec![transparent(false), scale(0.5)], vec![transparent(true), scale(0.5)]]
	);
	assert_eq!(gathered["wood#hit-shader"].sets.iter().cloned().collect::<Vec<_>>(), [vec![scale(0.5)]]);
	assert_eq!((gathered["wood#hit-shader"].stage, gathered["wood#hit-shader"].variant), (ClosestHit, 0));
}

#[r#async::test]
async fn assembled_shaders_reject_colliding_keys() {
	let colors = ["\"White\"", "[0.5, 0.25, 1.0, 1.0]"];
	let manager = assembling_asset_manager(&colors, true);
	bake_variants(&manager, colors.len()).await;
	assert!(manager.bake("shaders.uber").await.is_err());
}

#[r#async::test]
async fn optional_images_share_programs_by_presence_and_leave_constants_when_omitted() {
	let manager = bema_manager(
		&[
			(
				"surface.bema",
				r#"{domain:"World",graph:"surface.bemx",variables:[{name:"map",data_type:"Texture2D",fallback:0.75}]}"#,
			),
			(
				"surface.bemx",
				r#"{nodes:[{name:"sample",node:"image",texture:"map",type:"float"},{name:"surface",node:"surface",roughness:"sample"}]}"#,
			),
			("a.bema", r#"{parent:"surface.bema",variables:[{name:"map",value:"a.png"}]}"#),
			("b.bema", r#"{parent:"surface.bema",variables:[{name:"map",value:"b.png"}]}"#),
			("plain.bema", r#"{parent:"surface.bema",variables:[]}"#),
		],
		MinimalTestShaderGenerator,
	);
	for id in ["a.bema", "b.bema", "plain.bema"] {
		let _: Link<VariantModel> = manager.bake_if_not_exists(id).await.unwrap();
	}
	let storage = manager.memory_storage();
	let a = stored_variant(&storage, "a.bema");
	let b = stored_variant(&storage, "b.bema");
	let plain = stored_variant(&storage, "plain.bema");
	assert_eq!(a.material.id(), b.material.id());
	assert_ne!(a.material.id(), plain.material.id());
	assert!(matches!(&a.variables[0].value,ValueModel::Image(image) if image.id().as_ref()=="a.png"));
	assert!(matches!(&b.variables[0].value,ValueModel::Image(image) if image.id().as_ref()=="b.png"));
	let textured = stored_material(&storage, a.material.id().as_ref());
	assert!(matches!(
		textured.program.graph().unwrap().nodes()[0],
		bemx::Node::Image { .. }
	));
	let solid = stored_material(&storage, plain.material.id().as_ref());
	assert!(plain.variables.is_empty());
	assert!(matches!(
		solid.program.graph().unwrap().nodes(),
		[bemx::Node::Constant(bemx::Value::Float(0.75)), bemx::Node::Surface(_)]
	));
}

#[r#async::test]
async fn a_bound_texture_still_requires_a_fallback_matching_the_sample_type() {
	let manager = bema_manager(
		&[
			("root.bema", r#"{domain:"World",graph:"color.bemx",variables:[{name:"map",data_type:"Texture2D",fallback:1}]}"#),
			("color.bemx", r#"{nodes:[{name:"rgb",node:"image",texture:"map",type:"vector3"},{name:"surface",node:"surface",base_color:"rgb"}]}"#),
			("variant.bema", r#"{parent:"root.bema",variables:[{name:"map",value:"color.png"}]}"#),
		],
		MinimalTestShaderGenerator,
	);
	assert!(manager.bake("variant.bema").await.is_err());
}
