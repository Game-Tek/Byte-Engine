
use super::{MaterialParameter, ProgramGenerator};
use crate::formats::bemx;
use crate::shader::program::LinkingShaderCompiler;
use crate::types::AlphaMode;
use crate::{
	Link,
	asset::{
		ResourceId, handler::AssetHandler, handler::implementations::shaders::bema::BEMAAssetHandler, manager::AssetManager,
		storage_backend::tests::TestStorageBackend as AssetTestStorageBackend,
	},
	r#async,
	resource::storage_backend::MemoryStorageBackend,
	resources::shading::material::{MaterialModel, Shader, ValueModel, VariantModel},
	shader::generator::ShaderGenerationSettings,
};

/// The `MinimalTestShaderGenerator` struct isolates importer tests from renderer-specific material shader contracts.
pub struct MinimalTestShaderGenerator;

impl ProgramGenerator for MinimalTestShaderGenerator {
	fn identity(&self) -> u64 {
		0
	}

	fn generate<'a>(
		&self,
		_: &'a bemx::Graph,
		_: &'a [MaterialParameter],
		_: &'a [crate::shader::program::AssembledArm<'a>],
		_modules: &'a super::ProgramModules,
		_: &mut dyn FnMut(&str),
	) -> Result<Option<(besl::parser::Node<'a>, crate::shader::ShaderGenerationSettings)>, String> {
		Ok(Some((
			besl::parser::Node::root_with_children(vec![besl::parser::Node::main_function(Vec::new())]),
			crate::shader::ShaderGenerationSettings::compute(utils::Extent::line(128)),
		)))
	}
}

/// A dynamic variable keeps its flag through the material and its variants, its value is the default, and a variant
/// that leaves it out inherits that default.
#[r#async::test]
async fn dynamic_variables_bake_their_defaults() {
	let asset_storage_backend = AssetTestStorageBackend::new();

	asset_storage_backend.add_file(
		"dynamic_material.bema",
		r#"{
			"domain": "World",
			"graph": "dynamic.bemx",
			"variables": [
				{ "name": "tint", "data_type": "vec4f", "type": "Dynamic", "value": [0.5, 0.25, 1.0, 1.0] },
				{ "name": "glow", "data_type": "float", "type": "Dynamic", "value": 2 },
				{ "name": "roughness", "data_type": "float", "type": "Static", "value": 0.75 }
			]
		}"#
		.as_bytes(),
	);
	asset_storage_backend.add_file(
		"dynamic.bemx",
		r#"{
			nodes: [
				{ name: "tint", node: "parameter", parameter: "tint", type: "vector4" },
				{ name: "rgb", node: "swizzle", in: "tint", channels: "rgb" },
				{ name: "surface", node: "surface", base_color: "rgb" },
			],
		}"#
		.as_bytes(),
	);
	asset_storage_backend.add_file(
		"dynamic_variant.bema",
		r#"{
			"parent": "dynamic_material.bema",
			"variables": [
				{ "name": "tint", "value": "White" },
				{ "name": "roughness", "value": 0.25 }
			]
		}"#
		.as_bytes(),
	);

	let resource_storage_backend = MemoryStorageBackend::new();
	let mut asset_manager = AssetManager::new(asset_storage_backend, resource_storage_backend);
	asset_manager.set_program_generator("World", MinimalTestShaderGenerator);
	asset_manager.set_shader_compiler(LinkingShaderCompiler);
	asset_manager.add_asset_handler(BEMAAssetHandler);

	let _: Link<VariantModel> = asset_manager
		.bake_if_not_exists("dynamic_variant.bema")
		.await
		.expect("Failed to bake a material with dynamic variables");

	let material = asset_manager
		.memory_storage()
		.get_resource(ResourceId::new("dynamic_material.bema"))
		.expect("Expected material");
	let material: MaterialModel = crate::from_slice(&material.resource).expect("Expected a material model");
	let parameters = material
		.parameters
		.iter()
		.map(|parameter| (parameter.name.as_str(), parameter.dynamic, parameter.value.clone()))
		.collect::<Vec<_>>();
	assert!(matches!(
		parameters.as_slice(),
		[
			("tint", true, ValueModel::Vector4([0.5, 0.25, 1.0, 1.0])),
			("glow", true, ValueModel::Scalar(2.0)),
			("roughness", false, ValueModel::Scalar(0.75)),
		]
	));

	let variant = asset_manager
		.memory_storage()
		.get_resource(ResourceId::new("dynamic_variant.bema"))
		.expect("Expected variant");
	let variant: VariantModel = crate::from_slice(&variant.resource).expect("Expected a variant model");
	let variables = variant
		.variables
		.iter()
		.map(|variable| (variable.name.as_str(), variable.dynamic, variable.value.clone()))
		.collect::<Vec<_>>();
	assert!(matches!(
		variables.as_slice(),
		[
			("tint", true, ValueModel::Vector4([1.0, 1.0, 1.0, 1.0])),
			("glow", true, ValueModel::Scalar(2.0)),
			("roughness", false, ValueModel::Scalar(0.25)),
		]
	));
}

/// The `HitTestShaderGenerator` struct builds a hit program beside every material program, as a renderer that
/// traces rays does.
struct HitTestShaderGenerator;

/// The smallest closest-hit program: it returns the payload it receives.
const HIT_PROGRAM: &str =
	"SurfaceHit: struct { distance: f32 }\nmain: fn (payload: SurfaceHit) -> SurfaceHit { return payload; }";

impl ProgramGenerator for HitTestShaderGenerator {
	fn identity(&self) -> u64 {
		0
	}

	fn generate<'a>(
		&self,
		graph: &'a bemx::Graph,
		parameters: &'a [MaterialParameter],
		_: &'a [crate::shader::program::AssembledArm<'a>],
		_modules: &'a super::ProgramModules,
		read: &mut dyn FnMut(&str),
	) -> Result<Option<(besl::parser::Node<'a>, crate::shader::ShaderGenerationSettings)>, String> {
		MinimalTestShaderGenerator.generate(graph, parameters, &[], _modules, read)
	}

	fn generate_hit<'a>(
		&self,
		_: &'a bemx::Graph,
		_: &'a [MaterialParameter],
		_modules: &'a super::ProgramModules,
		_: &mut dyn FnMut(&str),
	) -> Result<Option<besl::parser::Node<'a>>, String> {
		besl::parse(HIT_PROGRAM).map(Some).map_err(|error| format!("{error:?}"))
	}
}

/// A generator that builds hit programs gives each material a closest-hit shader after its compute shader, stored
/// under the material's ID with a `#hit-shader` fragment.
#[r#async::test]
async fn materials_store_a_hit_shader_when_the_generator_builds_one() {
	let asset_storage_backend = AssetTestStorageBackend::new();
	asset_storage_backend.add_file(
		"hit_material.bema",
		r#"{ "domain": "World", "graph": "hit.bemx", "variables": [] }"#.as_bytes(),
	);
	asset_storage_backend.add_file("hit.bemx", r#"{ nodes: [{ name: "surface", node: "surface" }] }"#.as_bytes());
	let resource_storage_backend = MemoryStorageBackend::new();
	let mut asset_manager = AssetManager::new(asset_storage_backend, resource_storage_backend);
	asset_manager.set_program_generator("World", HitTestShaderGenerator);
	asset_manager.set_shader_compiler(LinkingShaderCompiler);
	asset_manager.add_asset_handler(BEMAAssetHandler);

	let _: Link<MaterialModel> = asset_manager
		.bake_if_not_exists("hit_material.bema")
		.await
		.expect("Failed to bake a material with a hit shader");

	let material = asset_manager
		.memory_storage()
		.get_resource(ResourceId::new("hit_material.bema"))
		.expect("Expected material");
	let material: MaterialModel = crate::from_slice(&material.resource).expect("Expected a material model");
	let shaders = material
		.shaders
		.iter()
		.map(|shader| shader.shader.to_string())
		.collect::<Vec<_>>();
	assert_eq!(shaders, ["hit_material.bema#shader", "hit_material.bema#hit-shader"]);
	let hit_shader = asset_manager
		.memory_storage()
		.get_resource(ResourceId::new("hit_material.bema#hit-shader"))
		.expect("Expected the hit shader");
	let hit_shader: Shader = crate::from_slice(&hit_shader.resource).expect("Expected a shader model");
	assert_eq!(hit_shader.stage, crate::types::ShaderTypes::ClosestHit);
}

/// The `RecordingInterceptor` struct collects the bake products whose names `wants` accepts.
struct RecordingInterceptor {
	wants: fn(&str) -> bool,
	products: flume::Sender<(String, String)>,
}

impl crate::asset::intercept::BakeInterceptor for RecordingInterceptor {
	fn wants(&self, name: &str) -> bool {
		(self.wants)(name)
	}

	fn receive(&self, name: String, content: Vec<u8>) {
		let content = String::from_utf8(content).expect("BESL products are UTF-8 text.");
		let _ = self.products.send((name, content));
	}
}

/// Bakes `hit_material.bema` with a generator that builds hit programs, and returns the products the bake emitted
/// whose names `wants` accepts, sorted by name.
async fn intercepted_material_products(wants: fn(&str) -> bool) -> Vec<(String, String)> {
	let asset_storage_backend = AssetTestStorageBackend::new();
	asset_storage_backend.add_file(
		"hit_material.bema",
		r#"{ "domain": "World", "graph": "hit.bemx", "variables": [] }"#.as_bytes(),
	);
	asset_storage_backend.add_file("hit.bemx", r#"{ nodes: [{ name: "surface", node: "surface" }] }"#.as_bytes());
	let (products, received) = flume::unbounded();
	let mut asset_manager = AssetManager::new(asset_storage_backend, MemoryStorageBackend::new());
	asset_manager.set_program_generator("World", HitTestShaderGenerator);
	asset_manager.set_shader_compiler(LinkingShaderCompiler);
	asset_manager.set_interceptor(Box::new(RecordingInterceptor { wants, products }));
	asset_manager.add_asset_handler(BEMAAssetHandler);

	let _: Link<MaterialModel> = asset_manager
		.bake_if_not_exists("hit_material.bema")
		.await
		.expect("Failed to bake an intercepted material");

	let mut products = received.drain().collect::<Vec<_>>();
	products.sort();
	products
}

/// An intercepted bake emits the BESL source of each shader it compiles, named after the shader with `.besl`, as
/// the program generator built it, and the platform source each shader lowered to, named with the platform
/// language's extension, such as `.msl`. An interceptor receives only the products it wants.
#[r#async::test]
async fn an_intercepted_bake_emits_the_sources_of_every_shader_it_compiles() {
	assert_eq!(intercepted_material_products(|_| false).await, Vec::new());

	let extension = crate::shader::besl::backends::platform::PlatformShaderLanguage::current_platform().extension();
	let products = intercepted_material_products(|name| {
		name.rsplit_once('.').map(|(_, extension)| extension)
			== Some(crate::shader::besl::backends::platform::PlatformShaderLanguage::current_platform().extension())
	})
	.await;
	let names = products.iter().map(|(name, _)| name.as_str()).collect::<Vec<_>>();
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
			(
				"hit_material.bema#shader.besl".to_string(),
				"main: fn () -> void {\n}\n".to_string()
			),
		]
	);
}

/// A texture can't change at runtime, so a material that declares one dynamic fails to bake.
#[r#async::test]
async fn a_dynamic_texture_fails_to_bake() {
	let asset_storage_backend = AssetTestStorageBackend::new();
	asset_storage_backend.add_file(
		"dynamic_texture.bema",
		r#"{
			"domain": "World",
			"graph": "dynamic_texture.bemx",
			"variables": [
				{ "name": "albedo", "data_type": "Texture2D", "type": "Dynamic", "value": "albedo.png" }
			]
		}"#
		.as_bytes(),
	);
	asset_storage_backend.add_file(
		"dynamic_texture.bemx",
		r#"{ nodes: [{ name: "surface", node: "surface" }] }"#.as_bytes(),
	);
	let mut asset_manager = AssetManager::new(asset_storage_backend, MemoryStorageBackend::new());
	asset_manager.set_program_generator("World", MinimalTestShaderGenerator);
	asset_manager.set_shader_compiler(LinkingShaderCompiler);
	asset_manager.add_asset_handler(BEMAAssetHandler);

	let baked: Result<Link<MaterialModel>, _> = asset_manager.bake_if_not_exists("dynamic_texture.bema").await;

	assert!(baked.is_err(), "A dynamic texture variable should fail the bake.");
}

/// The `FragmentTestGenerator` struct stands in for a renderer whose materials evaluate in a fragment stage, such as
/// the UI's.
struct FragmentTestGenerator;

impl ProgramGenerator for FragmentTestGenerator {
	fn identity(&self) -> u64 {
		1
	}

	fn generate<'a>(
		&self,
		_: &'a bemx::Graph,
		_: &'a [MaterialParameter],
		_: &'a [crate::shader::program::AssembledArm<'a>],
		_: &'a super::ProgramModules,
		_: &mut dyn FnMut(&str),
	) -> Result<Option<(besl::parser::Node<'a>, ShaderGenerationSettings)>, String> {
		Ok(Some((
			besl::parser::Node::root_with_children(vec![besl::parser::Node::main_function(Vec::new())]),
			ShaderGenerationSettings::fragment(),
		)))
	}
}

/// Returns an asset manager holding `domain_material.bema` of `domain`, with a compute generator for `World` and a
/// fragment generator for `UI`.
fn domain_asset_manager(domain: &str) -> AssetManager {
	let asset_storage_backend = AssetTestStorageBackend::new();
	asset_storage_backend.add_file(
		"domain_material.bema",
		format!(r#"{{ "domain": "{domain}", "graph": "domain.bemx", "variables": [] }}"#)
			.leak()
			.as_bytes(),
	);
	asset_storage_backend.add_file(
		"domain.bemx",
		r#"{ nodes: [{ name: "surface", node: "surface" }] }"#.as_bytes(),
	);
	let mut asset_manager = AssetManager::new(asset_storage_backend, MemoryStorageBackend::new());
	asset_manager.set_program_generator("World", MinimalTestShaderGenerator);
	asset_manager.set_program_generator("UI", FragmentTestGenerator);
	asset_manager.set_shader_compiler(LinkingShaderCompiler);
	asset_manager.add_asset_handler(BEMAAssetHandler);
	asset_manager
}

/// A material bakes through the generator of the domain it names, in the stage that generator picks, and keeps its
/// domain.
#[r#async::test]
async fn a_material_bakes_through_the_generator_of_its_domain() {
	for (domain, stage) in [
		("World", crate::types::ShaderTypes::Compute),
		("UI", crate::types::ShaderTypes::Fragment),
	] {
		let asset_manager = domain_asset_manager(domain);
		let material: Link<MaterialModel> = asset_manager
			.bake_if_not_exists("domain_material.bema")
			.await
			.expect("A material of a domain with a generator should bake");
		let material = asset_manager
			.memory_storage()
			.get_resource(material.id())
			.expect("the baked material should be stored");
		let material: MaterialModel = crate::from_slice(&material.resource).unwrap();
		assert_eq!(material.domain, domain);

		let shader = asset_manager
			.memory_storage()
			.get_resource(ResourceId::new("domain_material.bema#shader"))
			.expect("Expected the material's shader");
		let shader: Shader = crate::from_slice(&shader.resource).unwrap();
		assert_eq!(shader.stage, stage, "{domain}");
	}

	// A material whose domain has no generator can't be drawn by any renderer, so it fails to bake.
	let baked: Result<Link<MaterialModel>, _> = domain_asset_manager("Hologram")
		.bake_if_not_exists("domain_material.bema")
		.await;
	assert!(baked.is_err(), "A material of an unknown domain should fail the bake.");
}

/// The `EmbeddingTestGenerator` struct bakes a shader per `World` material that embeds every `Decal` variant.
struct EmbeddingTestGenerator;

impl ProgramGenerator for EmbeddingTestGenerator {
	fn identity(&self) -> u64 {
		2
	}

	fn embedded_domains(&self) -> &[&str] {
		&["Decal"]
	}

	fn embedded_key(&self, material: &super::AssembledMaterial<'_>) -> Result<Option<u32>, String> {
		let statics = material.static_values.iter().flatten();
		Ok(Some(statics.fold(material.identity as u32, |key, value| {
			key.rotate_left(5) ^ value.to_bits()
		})))
	}

	fn generate<'a>(
		&self,
		_: &'a bemx::Graph,
		_: &'a [MaterialParameter],
		embedded: &'a [crate::shader::program::AssembledArm<'a>],
		_: &'a super::ProgramModules,
		_: &mut dyn FnMut(&str),
	) -> Result<Option<(besl::parser::Node<'a>, ShaderGenerationSettings)>, String> {
		// One workgroup lane per embedded arm past the first, so the stored shader tells how many arms it was built from.
		Ok(Some((
			besl::parser::Node::root_with_children(vec![besl::parser::Node::main_function(Vec::new())]),
			ShaderGenerationSettings::compute(utils::Extent::line(1 + embedded.len() as u32)),
		)))
	}
}

/// A material whose generator embeds another domain bakes every variant of that domain it finds among the assets,
/// builds its shader from one arm per distinct variant, and is stale once another variant appears.
#[r#async::test]
async fn a_material_embeds_every_variant_of_the_domains_its_generator_names() {
	let sources = AssetTestStorageBackend::new();
	sources.add_file(
		"surface.bema",
		r#"{ "domain": "World", "graph": "surface.bemx", "variables": [] }"#.as_bytes(),
	);
	sources.add_file("surface.bemx", r#"{ nodes: [{ name: "surface", node: "surface" }] }"#.as_bytes());
	sources.add_file(
		"mark.bema",
		r#"{
			"domain": "Decal",
			"graph": "mark.bemx",
			"variables": [{ "name": "color", "data_type": "vec4f", "type": "Static", "value": "White" }]
		}"#
		.as_bytes(),
	);
	sources.add_file(
		"mark.bemx",
		r#"{
			nodes: [
				{ name: "color", node: "parameter", parameter: "color", type: "vector4" },
				{ name: "rgb", node: "swizzle", in: "color", channels: "rgb" },
				{ name: "surface", node: "surface", base_color: "rgb" },
			],
		}"#
		.as_bytes(),
	);
	let variant = |color: &str| format!(r#"{{ "parent": "mark.bema", "variables": [{{ "name": "color", "value": {color} }}] }}"#);
	sources.add_file("hole.bema", variant("\"White\"").leak().as_bytes());
	// The same values as `hole.bema`, so the two share an arm.
	sources.add_file("dent.bema", variant("\"White\"").leak().as_bytes());
	let mut asset_manager = AssetManager::new(sources, MemoryStorageBackend::new());
	asset_manager.set_program_generator("World", EmbeddingTestGenerator);
	asset_manager.set_program_generator(
		"Decal",
		AssemblingTestGenerator {
			colliding: false,
			masked_only: false,
		},
	);
	asset_manager.set_shader_compiler(LinkingShaderCompiler);
	asset_manager.add_asset_handler(BEMAAssetHandler);
	let stored = |id: &str| asset_manager.memory_storage().get_resource(ResourceId::new(id));
	let shader = || stored("surface.bema#shader").expect("Expected the surface's shader").resource;

	asset_manager
		.bake_if_stale("surface.bema")
		.await
		.expect("Failed to bake the surface material");
	assert!(
		stored("hole.bema").is_some() && stored("dent.bema").is_some(),
		"the surface's bake bakes the decal variants no bake reached before"
	);
	let one_arm = shader();

	// Nothing changed, so the surface stays as it is.
	asset_manager.bake_if_stale("surface.bema").await.expect("Failed to check the surface");
	assert_eq!(shader(), one_arm);

	asset_manager
		.test_sources()
		.add_file("scorch.bema", variant("[0.1, 0.1, 0.1, 1.0]").leak().as_bytes());
	asset_manager
		.bake_if_stale("surface.bema")
		.await
		.expect("Failed to bake the surface material again");
	assert!(stored("scorch.bema").is_some(), "a new decal variant makes the surface stale");
	assert_ne!(shader(), one_arm, "the surface's shader holds the new variant's arm");
}

/// The `AssemblingTestGenerator` struct assembles one shader from every material in the store, keyed by each
/// material's program and static values, or by one key for all of them when `colliding` is set.
///
/// With `masked_only` set it queries masked variants only, as the coverage shaders do, and fails on any other, so a
/// test sees whether the bake's query left the others out.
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
		_: &'a [crate::shader::program::AssembledArm<'a>],
		_modules: &'a super::ProgramModules,
		_: &mut dyn FnMut(&str),
	) -> Result<Option<(besl::parser::Node<'a>, crate::shader::ShaderGenerationSettings)>, String> {
		Ok(None)
	}

	fn assembles(&self, id: &str) -> bool {
		id == "shaders.uber"
	}

	fn assembled_query(&self, _: &str, query: super::Query) -> Result<super::Query, String> {
		Ok(if self.masked_only {
			query.eq("alpha_mode", AlphaMode::Mask(0.0).query_value())
		} else {
			query
		})
	}

	fn assembled_key(&self, _: &str, material: &super::AssembledMaterial<'_>) -> Result<Option<u32>, String> {
		if self.masked_only && !matches!(material.alpha_mode, AlphaMode::Mask(_)) {
			return Err(format!(
				"The bake passed a {:?} variant to a masked-only shader.",
				material.alpha_mode
			));
		}
		if self.colliding {
			return Ok(Some(7));
		}
		let statics = material.static_values.iter().flatten();
		Ok(Some(statics.fold(material.identity as u32, |key, value| {
			key.rotate_left(5) ^ value.to_bits()
		})))
	}

	fn generate_assembled<'a>(
		&self,
		_: &str,
		arms: &'a [super::AssembledArm<'a>],
		_: &'a super::ProgramModules,
		_: &mut dyn FnMut(&str),
	) -> Result<(besl::parser::Node<'a>, ShaderGenerationSettings), String> {
		// The entry point is named for the arm count, so a shader with another set of arms compiles to another ID.
		Ok((
			besl::parser::Node::root_with_children(vec![besl::parser::Node::main_function(Vec::new())]),
			ShaderGenerationSettings::compute(utils::Extent::square(8)).name(format!("assembled_{}", arms.len())),
		))
	}
}

/// Returns an asset manager over a material with one static color, and a variant of it per entry of `colors`,
/// stored as `variant_<index>.bema`.
fn assembling_asset_manager(colors: &[&str], colliding: bool) -> AssetManager {
	let asset_storage_backend = AssetTestStorageBackend::new();
	asset_storage_backend.add_file(
		"assembled_material.bema",
		r#"{
			"domain": "World",
			"graph": "assembled.bemx",
			"variables": [{ "name": "color", "data_type": "vec4f", "type": "Static", "value": "White" }]
		}"#
		.as_bytes(),
	);
	asset_storage_backend.add_file(
		"assembled.bemx",
		r#"{
			nodes: [
				{ name: "color", node: "parameter", parameter: "color", type: "vector4" },
				{ name: "rgb", node: "swizzle", in: "color", channels: "rgb" },
				{ name: "surface", node: "surface", base_color: "rgb" },
			],
		}"#
		.as_bytes(),
	);
	for (index, color) in colors.iter().enumerate() {
		// The test storage keeps file names for as long as the test runs.
		asset_storage_backend.add_file(
			format!("variant_{index}.bema").leak(),
			format!(r#"{{ "parent": "assembled_material.bema", "variables": [{{ "name": "color", "value": {color} }}] }}"#)
				.as_bytes(),
		);
	}
	let resource_storage_backend = MemoryStorageBackend::new();
	let mut asset_manager = AssetManager::new(asset_storage_backend, resource_storage_backend);
	asset_manager.set_program_generator(
		"World",
		AssemblingTestGenerator {
			colliding,
			masked_only: false,
		},
	);
	asset_manager.set_shader_compiler(LinkingShaderCompiler);
	asset_manager.add_asset_handler(BEMAAssetHandler);
	asset_manager
}

/// Bakes the variants `asset_manager` holds, from `variant_0.bema` to `variant_<count - 1>.bema`.
async fn bake_variants(asset_manager: &AssetManager, count: usize) {
	for index in 0..count {
		let _: Link<VariantModel> = asset_manager
			.bake_if_not_exists(&format!("variant_{index}.bema"))
			.await
			.expect("Failed to bake a variant of the assembled material");
	}
}

/// Returns the arm keys of the assembled shader `shaders.uber` in `resource_storage_backend`.
fn assembled_keys(resource_storage_backend: &MemoryStorageBackend) -> Vec<u32> {
	let assembled = resource_storage_backend
		.get_resource(ResourceId::new("shaders.uber"))
		.expect("Expected the assembled shader");
	assert_eq!(assembled.class, "AssembledShader");
	crate::from_slice::<super::AssembledShader>(&assembled.resource)
		.expect("Expected an assembled shader model")
		.keys
}

/// An assembled shader holds one arm for every distinct material in the store, with no asset behind it, and a
/// material baked later joins it on the next bake.
#[r#async::test]
async fn assembled_shaders_hold_one_arm_per_distinct_material() {
	let colors = ["\"White\"", "[0.5, 0.25, 1.0, 1.0]", "\"White\"", "[0.0, 1.0, 0.0, 1.0]"];
	let asset_manager = assembling_asset_manager(&colors, false);
	let resource_storage_backend = asset_manager.memory_storage();

	bake_variants(&asset_manager, 3).await;
	asset_manager
		.bake("shaders.uber")
		.await
		.expect("Failed to bake the assembled shader");
	let keys = assembled_keys(&resource_storage_backend);
	assert_eq!(
		keys.len(),
		2,
		"two variants share their static values, so they share an arm: {keys:?}"
	);
	assert!(keys.is_sorted(), "keys: {keys:?}");

	bake_variants(&asset_manager, 4).await;
	asset_manager
		.bake("shaders.uber")
		.await
		.expect("Failed to bake the assembled shader again");
	let grown = assembled_keys(&resource_storage_backend);
	assert_eq!(grown.len(), 3, "keys: {grown:?}");
	assert!(keys.iter().all(|key| grown.contains(key)), "keys: {keys:?}, grown: {grown:?}");
}

/// A material stored after an assembled shader's bake replaces its compiled shader on the next bake, so a request
/// for the replaced shader, such as one the renderer made before that bake, fails as not stored.
#[r#async::test]
async fn a_replaced_assembled_shader_is_not_stored() {
	let colors = ["\"White\"", "[0.5, 0.25, 1.0, 1.0]"];
	let asset_manager = assembling_asset_manager(&colors, false);
	let resource_storage_backend = asset_manager.memory_storage();
	let shader_of = || {
		let assembled = resource_storage_backend
			.get_resource(ResourceId::new("shaders.uber"))
			.expect("Expected the assembled shader");
		crate::from_slice::<super::AssembledShader>(&assembled.resource)
			.expect("Expected an assembled shader model")
			.shader
	};

	bake_variants(&asset_manager, 1).await;
	asset_manager
		.bake_if_stale("shaders.uber")
		.await
		.expect("Failed to bake the assembled shader");
	let replaced = shader_of();

	bake_variants(&asset_manager, 2).await;
	asset_manager
		.bake_if_stale("shaders.uber")
		.await
		.expect("Failed to bake the assembled shader again");
	assert_ne!(shader_of(), replaced, "a new arm changes the compiled shader");

	let result = asset_manager.bake_if_stale(&replaced).await;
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

/// A renderer that assembles its evaluation shaders keys their arms by the stored variant's static values, and finds
/// a loaded material's arm by the solved variant's, so both list the same values in the same order.
#[r#async::test]
async fn solved_variants_keep_their_static_values() {
	let asset_storage_backend = AssetTestStorageBackend::new();
	asset_storage_backend.add_file(
		"statics_material.bema",
		r#"{
			"domain": "World",
			"graph": "statics.bemx",
			"variables": [
				{ "name": "tint", "data_type": "vec4f", "type": "Dynamic", "value": [0.5, 0.25, 1.0, 1.0] },
				{ "name": "roughness", "data_type": "float", "type": "Static", "value": 0.75 },
				{ "name": "color", "data_type": "vec4f", "type": "Static", "value": "White" }
			]
		}"#
		.as_bytes(),
	);
	asset_storage_backend.add_file(
		"statics.bemx",
		r#"{
			nodes: [
				{ name: "color", node: "parameter", parameter: "color", type: "vector4" },
				{ name: "rgb", node: "swizzle", in: "color", channels: "rgb" },
				{ name: "surface", node: "surface", base_color: "rgb" },
			],
		}"#
		.as_bytes(),
	);
	asset_storage_backend.add_file(
		"statics_variant.bema",
		r#"{
			"parent": "statics_material.bema",
			"variables": [{ "name": "roughness", "value": 0.25 }, { "name": "color", "value": [0.0, 0.5, 1.0, 1.0] }]
		}"#
		.as_bytes(),
	);
	let resource_storage_backend = MemoryStorageBackend::new();
	let mut asset_manager = AssetManager::new(asset_storage_backend, resource_storage_backend);
	asset_manager.set_program_generator(
		"World",
		AssemblingTestGenerator {
			colliding: false,
			masked_only: false,
		},
	);
	asset_manager.set_shader_compiler(LinkingShaderCompiler);
	asset_manager.add_asset_handler(BEMAAssetHandler);
	let _: Link<VariantModel> = asset_manager
		.bake_if_not_exists("statics_variant.bema")
		.await
		.expect("Failed to bake the variant");

	let stored = asset_manager
		.memory_storage()
		.get_resource(ResourceId::new("statics_variant.bema"))
		.expect("Expected the variant");
	let stored: VariantModel = crate::from_slice(&stored.resource).expect("Expected a variant model");
	let solved: crate::Reference<crate::resources::shading::material::Variant> =
		crate::resource::resource_manager::ResourceManager::from_boxed(asset_manager.into_storage().1)
			.request("statics_variant.bema")
			.await
			.expect("Failed to request the variant");

	let stored = stored.static_values().collect::<Vec<_>>();
	assert_eq!(stored, [&[0.25][..], &[0.0, 0.5, 1.0, 1.0][..]]);
	assert_eq!(solved.resource().static_values().collect::<Vec<_>>(), stored);
}

/// A foliage graph for [`coverage_asset_manager`]: an `opacity` read from its `strength` parameter.
const COVERAGE_GRAPH: &str = r#"{
	nodes: [
		{ name: "strength", node: "parameter", parameter: "strength", type: "float" },
		{ name: "surface", node: "surface", opacity: "strength" },
	],
}"#;

/// Returns an asset manager over a foliage material with `graph`, such as [`COVERAGE_GRAPH`], declared with
/// `material_fields`, and over each of `variants`, a name and the fields after its `parent` and `variables`.
fn coverage_asset_manager(graph: &'static str, material_fields: &str, variants: &[(&str, &str)]) -> AssetManager {
	let asset_storage_backend = AssetTestStorageBackend::new();
	asset_storage_backend.add_file(
		"foliage.bema",
		format!(
			r#"{{
				"domain": "World",
				"graph": "foliage.bemx",
				{material_fields}
				"variables": [{{ "name": "strength", "data_type": "float", "type": "Static", "value": 1.0 }}]
			}}"#
		)
		.leak()
		.as_bytes(),
	);
	asset_storage_backend.add_file("foliage.bemx", graph.as_bytes());
	for (name, fields) in variants {
		asset_storage_backend.add_file(
			format!("{name}.bema").leak(),
			format!(r#"{{ "parent": "foliage.bema", "variables": [{{ "name": "strength", "value": 0.5 }}] {fields} }}"#)
				.leak()
				.as_bytes(),
		);
	}
	let resource_storage_backend = MemoryStorageBackend::new();
	let mut asset_manager = AssetManager::new(asset_storage_backend, resource_storage_backend);
	asset_manager.set_program_generator("World", MinimalTestShaderGenerator);
	asset_manager.set_shader_compiler(LinkingShaderCompiler);
	asset_manager.add_asset_handler(BEMAAssetHandler);
	asset_manager
}

/// Reads the stored variant `id` from `resource_storage_backend`.
fn stored_variant(resource_storage_backend: &MemoryStorageBackend, id: &str) -> VariantModel {
	let stored = resource_storage_backend
		.get_resource(ResourceId::new(id))
		.expect("Expected the variant");
	crate::from_slice(&stored.resource).expect("Expected a variant model")
}

/// A material declares its alpha mode, cutoff, and sidedness, and a variant keeps each one it leaves out and
/// replaces each one it sets.
#[r#async::test]
async fn variants_inherit_and_override_alpha_mode_and_sidedness() {
	let asset_manager = coverage_asset_manager(
		COVERAGE_GRAPH,
		r#""alpha_mode": "Mask", "alpha_cutoff": 0.3, "double_sided": true,"#,
		&[
			("inherits", ""),
			("sharper", r#", "alpha_cutoff": 0.7"#),
			("solid", r#", "alpha_mode": "Opaque", "double_sided": false"#),
		],
	);
	let resource_storage_backend = asset_manager.memory_storage();

	let material: Link<MaterialModel> = asset_manager
		.bake_if_not_exists("foliage.bema")
		.await
		.expect("Failed to bake the material");
	let material: MaterialModel = crate::from_slice(
		&resource_storage_backend
			.get_resource(material.id())
			.expect("Expected the material")
			.resource,
	)
	.expect("Expected a material model");
	assert_eq!((material.alpha_mode, material.double_sided), (AlphaMode::Mask(0.3), true));

	for (name, alpha_mode, double_sided) in [
		("inherits", AlphaMode::Mask(0.3), true),
		("sharper", AlphaMode::Mask(0.7), true),
		("solid", AlphaMode::Opaque, false),
	] {
		let id = format!("{name}.bema");
		let _: Link<VariantModel> = asset_manager
			.bake_if_not_exists(&id)
			.await
			.unwrap_or_else(|error| panic!("Failed to bake variant {name}: {error:?}"));
		let variant = stored_variant(&resource_storage_backend, &id);
		assert_eq!(
			(variant.alpha_mode, variant.double_sided),
			(alpha_mode, double_sided),
			"variant {name}"
		);
	}
}

/// An assembled shader whose generator narrows the query by alpha mode depends only on the variants of that mode, so
/// an opaque variant never reaches a masked-only shader's bake.
#[r#async::test]
async fn assembled_shaders_query_only_the_variants_their_generator_asks_for() {
	let mut asset_manager = coverage_asset_manager(
		COVERAGE_GRAPH,
		r#""alpha_mode": "Mask","#,
		&[("masked", ""), ("solid", r#", "alpha_mode": "Opaque""#)],
	);
	asset_manager.set_program_generator(
		"World",
		AssemblingTestGenerator {
			colliding: false,
			masked_only: true,
		},
	);
	let resource_storage_backend = asset_manager.memory_storage();
	for id in ["masked.bema", "solid.bema"] {
		let _: Link<VariantModel> = asset_manager
			.bake_if_not_exists(id)
			.await
			.unwrap_or_else(|error| panic!("Failed to bake variant {id}: {error:?}"));
	}

	asset_manager
		.bake("shaders.uber")
		.await
		.expect("Failed to bake the masked-only shader; the query likely matched the opaque variant");
	assert_eq!(assembled_keys(&resource_storage_backend).len(), 1);
}

/// A root material without the fields is opaque and one-sided, and a masked one without a cutoff tests against 0.5.
#[r#async::test]
async fn materials_default_to_opaque_one_sided_and_a_half_cutoff() {
	let asset_manager = coverage_asset_manager(COVERAGE_GRAPH, "", &[("masked", r#", "alpha_mode": "Mask""#)]);
	let resource_storage_backend = asset_manager.memory_storage();

	let _: Link<VariantModel> = asset_manager
		.bake_if_not_exists("masked.bema")
		.await
		.expect("Failed to bake the variant");
	let material = stored_variant(&resource_storage_backend, "masked.bema").material;
	let material: MaterialModel = crate::from_slice(
		&resource_storage_backend
			.get_resource(material.id())
			.expect("Expected the material")
			.resource,
	)
	.expect("Expected a material model");

	assert_eq!((material.alpha_mode, material.double_sided), (AlphaMode::Opaque, false));
	assert_eq!(
		stored_variant(&resource_storage_backend, "masked.bema").alpha_mode,
		AlphaMode::Mask(0.5)
	);
}

/// An alpha mode, cutoff, or sidedness outside what `.bema` accepts fails the bake.
#[r#async::test]
async fn invalid_alpha_mode_cutoff_or_sidedness_fails_to_bake() {
	for fields in [
		r#""alpha_mode": "Cutout","#,
		r#""alpha_mode": "Mask", "alpha_cutoff": 1.5,"#,
		r#""alpha_cutoff": "0.5","#,
		r#""double_sided": "true","#,
	] {
		let asset_manager = coverage_asset_manager(COVERAGE_GRAPH, fields, &[]);
		let baked: Result<Link<MaterialModel>, _> = asset_manager.bake_if_not_exists("foliage.bema").await;
		assert!(baked.is_err(), "fields {fields} should fail the bake");
	}
}

/// Only a blended surface has the opaque scene drawn behind it, so a material that reads the backdrop bakes only
/// while it blends, whether its own `alpha_mode` or a variant's decides that.
#[r#async::test]
async fn reading_the_backdrop_needs_a_blended_material() {
	const BACKDROP_GRAPH: &str = r#"{
		nodes: [
			{ name: "strength", node: "parameter", parameter: "strength", type: "float" },
			{ name: "behind", node: "scenecolor" },
			{ name: "tinted", node: "multiply", in1: "behind", in2: "strength" },
			{ name: "surface", node: "surface", transmission: "tinted" },
		],
	}"#;

	let asset_manager = coverage_asset_manager(
		BACKDROP_GRAPH,
		r#""alpha_mode": "Blend","#,
		&[("clear", ""), ("solid", r#", "alpha_mode": "Opaque""#)],
	);
	let _: Link<VariantModel> = asset_manager
		.bake_if_not_exists("clear.bema")
		.await
		.expect("A variant that keeps its parent's blending should bake");
	let solid: Result<Link<VariantModel>, _> = asset_manager.bake_if_not_exists("solid.bema").await;
	assert!(
		solid.is_err(),
		"A variant that turns a blended parent opaque should fail the bake"
	);

	for fields in ["", r#""alpha_mode": "Mask","#] {
		let asset_manager = coverage_asset_manager(BACKDROP_GRAPH, fields, &[]);
		let baked: Result<Link<MaterialModel>, _> = asset_manager.bake_if_not_exists("foliage.bema").await;
		assert!(baked.is_err(), "fields {fields:?} should fail the bake");
	}
}

/// A material whose graph displaces its vertices bakes only with a `displacement_bound` of zero or more meters, which
/// its variants keep or replace, and a material whose graph doesn't displace them can't name one.
#[r#async::test]
async fn displacement_needs_a_bound() {
	const SWAY_GRAPH: &str = r#"{
		nodes: [
			{ name: "strength", node: "parameter", parameter: "strength", type: "float" },
			{ name: "normal", node: "normal" },
			{ name: "lift", node: "multiply", in1: "normal", in2: "strength" },
			{ name: "surface", node: "surface", displacement: "lift" },
		],
	}"#;

	let asset_manager = coverage_asset_manager(
		SWAY_GRAPH,
		r#""displacement_bound": 0.25,"#,
		&[("kept", ""), ("wider", r#", "displacement_bound": 0.5"#)],
	);
	let resource_storage_backend = asset_manager.memory_storage();
	for (id, bound) in [("kept.bema", 0.25), ("wider.bema", 0.5)] {
		let _: Link<VariantModel> = asset_manager
			.bake_if_not_exists(id)
			.await
			.unwrap_or_else(|error| panic!("Failed to bake variant {id}: {error:?}"));
		assert_eq!(stored_variant(&resource_storage_backend, id).displacement_bound, bound);
	}

	for fields in ["", r#""displacement_bound": -0.1,"#, r#""displacement_bound": "0.25","#] {
		let asset_manager = coverage_asset_manager(SWAY_GRAPH, fields, &[]);
		let baked: Result<Link<MaterialModel>, _> = asset_manager.bake_if_not_exists("foliage.bema").await;
		assert!(baked.is_err(), "fields {fields:?} should fail the bake");
	}
	let asset_manager = coverage_asset_manager(COVERAGE_GRAPH, r#""displacement_bound": 0.25,"#, &[]);
	let baked: Result<Link<MaterialModel>, _> = asset_manager.bake_if_not_exists("foliage.bema").await;
	assert!(baked.is_err(), "a bound on a graph that doesn't displace should fail the bake");
}

/// A DX12 bake compiles one variant of a shader per distinct set of constants the variants give it, so variants
/// with equal values, in any order, share one, and a stage whose material has no shader, or that takes no
/// constants, compiles none.
#[test]
fn shader_variants_gather_one_set_per_distinct_set_of_values() {
	use crate::resources::shading::material::{SpecializationConstant, SpecializationValue};
	use crate::types::ShaderTypes::{ClosestHit, Compute};

	let scale = |value: f32| SpecializationConstant {
		id: 1,
		value: SpecializationValue::F32(value.to_bits()),
	};
	let transparent = |blend| SpecializationConstant {
		id: 0,
		value: SpecializationValue::Bool(blend),
	};
	let wood = || vec![(Compute, "wood#shader"), (ClosestHit, "wood#hit-shader")];

	let gathered = super::gather_specializations([
		(
			wood(),
			vec![
				(Compute, vec![transparent(false), scale(0.5)]),
				(ClosestHit, vec![scale(0.5)]),
			],
		),
		(
			wood(),
			vec![
				(Compute, vec![scale(0.5), transparent(false)]),
				(ClosestHit, vec![scale(0.5)]),
			],
		),
		(
			wood(),
			vec![(Compute, vec![transparent(true), scale(0.5)]), (ClosestHit, vec![scale(0.5)])],
		),
		(
			vec![(Compute, "stone#shader")],
			vec![(Compute, Vec::new()), (ClosestHit, vec![scale(2.0)])],
		),
	]);

	assert_eq!(
		gathered.keys().copied().collect::<Vec<_>>(),
		["wood#hit-shader", "wood#shader"]
	);
	assert_eq!(
		gathered["wood#shader"].sets.iter().cloned().collect::<Vec<_>>(),
		[vec![transparent(false), scale(0.5)], vec![transparent(true), scale(0.5)]]
	);
	assert_eq!(
		gathered["wood#hit-shader"].sets.iter().cloned().collect::<Vec<_>>(),
		[vec![scale(0.5)]]
	);
	assert_eq!(
		(gathered["wood#hit-shader"].stage, gathered["wood#hit-shader"].variant),
		(ClosestHit, 0)
	);
}

/// Two different materials that hash to one key would run each other's code, so the bake fails instead.
#[r#async::test]
async fn assembled_shaders_reject_colliding_keys() {
	let colors = ["\"White\"", "[0.5, 0.25, 1.0, 1.0]"];
	let asset_manager = assembling_asset_manager(&colors, true);

	bake_variants(&asset_manager, colors.len()).await;

	assert!(asset_manager.bake("shaders.uber").await.is_err());
}
