//! Bakes `.particles` assets and runs their generated kernels in the BESL VM and the platform shader compiler.

use besl::vm::{Buffer, DescriptorBindings, ExecutableProgram, ExecutionConfig, Lane, Place, ResourceSlot, Texture, Value};

use super::{ParticleSystemAssetHandler, generator, schema::ParticleSystemSource};
use crate::asset::handler::implementations::images::flipbook::FlipbookAssetHandler;
use crate::{
	asset::{manager::AssetManager, storage_backend::tests::TestStorageBackend as AssetTestStorageBackend},
	r#async,
	resource::{resource_manager::ResourceManager, storage_backend::MemoryStorageBackend},
	resources::{
		shading::material::{Shader, ShaderArtifact, ShaderInterface},
		image::flipbook::Flipbook,
		shading::particle_system::ParticleSystem,
		shading::pipeline::{Format, Pipeline, PipelineKind},
	},
	shader::program::{PreparedBeslShader, ShaderCompiler},
};

/// Sparks that leave a point emitter inside a cone whose half angle has a cosine of 0.9, with no forces.
const SPARKS: &str = r#"{
	"capacity": 4096,
	"lifetime": [1.0, 1.0],
	"spawn": { "rate": 100 },
	"initialize": [{ "type": "cone", "angle": 0.45102681, "speed": [2.0, 4.0] }],
	"render": {
		"shape": { "type": "streak", "width": 0.01, "stretch": 0.02 },
		"shading": {
			"type": "emissive",
			"color": [{ "age": 0.0, "radiance": [100.0, 50.0, 10.0] }, { "age": 1.0, "radiance": [0.0, 0.0, 0.0] }]
		}
	}
}"#;

/// Smoke that uses every other module and the billboard shape.
const SMOKE: &str = r#"{
	"capacity": 1024,
	"lifetime": [2.0, 4.0],
	"initialize": [{ "type": "sphere", "radius": 0.5 }, { "type": "box", "size": [1.0, 0.0, 2.0] }, { "type": "cone", "angle": 3.14159, "speed": [0.0, 0.2] }],
	"update": [{ "type": "acceleration", "value": [0.5, 1.0, 0.0] }, { "type": "drag", "coefficient": 1.5 }],
	"render": {
		"shape": { "type": "billboard", "size": 0.4 },
		"shading": {
			"type": "emissive",
			"depth_offset": 0.2,
			"softness": 0.3,
			"color": [{ "age": 0.0, "radiance": [2.0, 2.0, 2.0] }, { "age": 0.5, "radiance": [1.0, 1.0, 1.0] }, { "age": 1.0, "radiance": [0.0, 0.0, 0.0] }]
		}
	}
}"#;

/// Debris: lit chips with no forces that bounce off the view's depth, keeping half their speed into a surface and three
/// quarters of their speed along it.
const DEBRIS: &str = r#"{
	"capacity": 4096,
	"lifetime": [1.0, 1.0],
	"spawn": { "burst": 24 },
	"initialize": [{ "type": "cone", "angle": 0.9, "speed": [2.0, 6.0] }],
	"update": [{ "type": "collide", "restitution": 0.5, "friction": 0.25, "thickness": 0.5 }],
	"render": {
		"shape": { "type": "chip", "size": [0.01, 0.03], "spin": [4.0, 20.0], "shrink": 0.2 },
		"shading": { "type": "lit", "albedo": [0.4, 0.38, 0.35] }
	}
}"#;

const FRAME_SLOT: ResourceSlot = ResourceSlot::new(0);
const PARTICLES_SLOT: ResourceSlot = ResourceSlot::new(1);
const DRAWS_SLOT: ResourceSlot = ResourceSlot::new(2);
const DEPTH_SLOT: ResourceSlot = ResourceSlot::new(3);
const INSTRUCTION_LIMIT: usize = 4_000_000;
const CAPACITY: usize = 4096;
/// Emitter slot 3 sits at (1, 2, 3) and fires along +Z.
const EMITTER_SLOT: usize = 3;
const EMITTER_POSITION: [f32; 3] = [1.0, 2.0, 3.0];

/// The `LinkingCompiler` struct stands in for the platform toolchain, so the tests only depend on generated BESL
/// linking and lowering, which the bake does before it compiles.
struct LinkingCompiler;

impl ShaderCompiler for LinkingCompiler {
	fn compile<'a>(
		&'a self,
		shader: PreparedBeslShader,
		id: &'a str,
	) -> crate::r#async::BoxedFuture<'a, Result<(Shader, Box<[u8]>), String>> {
		Box::pin(async move {
			Ok((
				Shader {
					id: id.to_string(),
					stage: shader.stage(),
					interface: ShaderInterface {
						varyings: Vec::new(),
						workgroup_size: None,
						sets: Vec::new(),
						ray_payload: None,
						tile: None,
					},
					artifact: ShaderArtifact::Spirv,
				},
				b"compiled-shader".to_vec().into_boxed_slice(),
			))
		})
	}
}

/// Pairs each named engine particle file with its asset-root path, which bakes read it from.
macro_rules! engine_particle_files {
	($($file:literal),* $(,)?) => {
		[$((
			concat!("byte_engine/rendering/particles/", $file, ".besl"),
			include_str!(concat!("../../../../../../../byte-engine/assets/rendering/particles/", $file, ".besl")),
		)),*]
	};
}

/// The engine's particle stage and module files. The tests use the real files, since what they check is how the stages
/// behave.
const ENGINE_PARTICLE_FILES: [(&str, &str); 18] = engine_particle_files!(
	"simulate",
	"emissive_vertex",
	"emissive_fragment",
	"flipbook_vertex",
	"flipbook_fragment",
	"lit_vertex",
	"lit_fragment",
	"lit_motion_vertex",
	"lit_motion_fragment",
	"layouts",
	"random",
	"initialize",
	"update",
	"draw",
	"shapes",
	"gradient",
	"flipbook",
	"chips",
);

fn asset_manager(assets: AssetTestStorageBackend, resources: MemoryStorageBackend) -> AssetManager {
	for (path, source) in ENGINE_PARTICLE_FILES {
		assets.add_file(path, source.as_bytes());
	}
	let mut asset_manager = AssetManager::new(assets, resources);
	asset_manager.set_shader_compiler(LinkingCompiler);
	asset_manager.add_asset_handler(ParticleSystemAssetHandler);
	asset_manager.add_asset_handler(FlipbookAssetHandler);
	asset_manager
}

/// Fire that animates its billboards with a flipbook, `PLAYBACK` replaced by the playback fields under test.
const FIRE: &str = r#"{
	"capacity": 256,
	"lifetime": [1.0, 2.0],
	"initialize": [{ "type": "sphere", "radius": 0.2 }],
	"render": {
		"shape": { "type": "billboard", "size": 0.5 },
		"shading": { "type": "emissive", "softness": 0.25, "color": [{ "age": 0.0, "radiance": [4.0, 2.0, 1.0] }] },
		"flipbook": { "asset": "fx/fire.flipbook", PLAYBACK }
	}
}"#;

/// Encodes a solid 4×4 RGBA8 PNG to stand in for one flipbook frame.
fn frame_png() -> Vec<u8> {
	crate::asset::handler::implementations::models::gltf::generated_rgba8_png(4, 4, &[255, 128, 0, 200].repeat(16))
}

/// Returns assets holding a three-frame `fx/fire.flipbook` and the fire system with `playback`.
fn fire_assets(playback: &str) -> AssetTestStorageBackend {
	let assets = AssetTestStorageBackend::new();
	for frame in ["fx/fire0.png", "fx/fire1.png", "fx/fire2.png"] {
		assets.add_file(frame, &frame_png());
	}
	assets.add_file(
		"fx/fire.flipbook",
		br#"{ "frames_per_second": 24, "images": ["fx/fire0.png", "fx/fire1.png", "fx/fire2.png"] }"#,
	);
	assets.add_file("effects/fire.particles", FIRE.replace("PLAYBACK", playback).as_bytes());
	assets
}

/// Verifies requesting one generated pipeline bakes the whole system, and that its pipelines name its shaders. The
/// smoke system bakes every other module and the billboard shape.
#[r#async::test]
async fn baking_a_system_stores_its_pipelines_and_shaders() {
	let assets = AssetTestStorageBackend::new();
	let resources = MemoryStorageBackend::new();
	assets.add_file("effects/sparks.particles", SPARKS.as_bytes());
	assets.add_file("effects/smoke.particles", SMOKE.as_bytes());
	assets.add_file("effects/debris.particles", DEBRIS.as_bytes());

	let manager = asset_manager(assets, resources);
	for id in [
		"effects/sparks.particles#draw",
		"effects/smoke.particles",
		"effects/debris.particles",
	] {
		manager
			.bake(id)
			.await
			.unwrap_or_else(|error| panic!("{id} should bake: {error:?}"));
	}

	let resource_manager = ResourceManager::from_boxed(manager.into_storage().1);
	let system = resource_manager
		.request::<ParticleSystem>("effects/sparks.particles")
		.await
		.expect("the baked particle system should be requested");
	assert_eq!(
		system.resource(),
		&ParticleSystem {
			capacity: 4096,
			longest_life: 1.0,
			rate: 100.0,
			burst: 0,
			lit: false,
			collides: false,
			simulate_pipeline: "effects/sparks.particles#simulate".to_string(),
			draw_pipeline: "effects/sparks.particles#draw".to_string(),
			motion_draw_pipeline: None,
			flipbook: None,
		}
	);

	let simulate = resource_manager
		.request::<Pipeline>(&system.resource().simulate_pipeline)
		.await
		.expect("the simulation pipeline should be stored");
	let PipelineKind::Compute { shader, .. } = &simulate.resource().kind else {
		panic!("the simulation pipeline should be a compute pipeline");
	};
	let draw = resource_manager
		.request::<Pipeline>(&system.resource().draw_pipeline)
		.await
		.expect("the draw pipeline should be stored");
	let PipelineKind::Raster { shaders, .. } = &draw.resource().kind else {
		panic!("the draw pipeline should be a raster pipeline");
	};
	for id in std::iter::once(shader).chain(shaders) {
		resource_manager
			.request::<Shader>(id)
			.await
			.unwrap_or_else(|error| panic!("pipeline shader '{id}' should be stored: {error:?}"));
	}

	let debris = resource_manager
		.request::<ParticleSystem>("effects/debris.particles")
		.await
		.expect("the baked debris system should be requested");
	assert!(debris.resource().lit && debris.resource().collides);
	let debris_draw = resource_manager
		.request::<Pipeline>(&debris.resource().draw_pipeline)
		.await
		.expect("the debris draw pipeline should be stored");
	let PipelineKind::Raster { depth_write, .. } = &debris_draw.resource().kind else {
		panic!("the debris draw pipeline should be a raster pipeline");
	};
	assert!(depth_write, "opaque chips should write depth");

	// Lit chips also draw their motion into the sink's `Velocity`, between color and depth.
	let motion_id = debris
		.resource()
		.motion_draw_pipeline
		.as_ref()
		.expect("a lit system should name a motion draw pipeline");
	let motion_draw = resource_manager
		.request::<Pipeline>(motion_id)
		.await
		.expect("the debris motion draw pipeline should be stored");
	let PipelineKind::Raster {
		shaders, attachments, ..
	} = &motion_draw.resource().kind
	else {
		panic!("the debris motion draw pipeline should be a raster pipeline");
	};
	assert!(matches!(
		attachments.iter().map(|attachment| attachment.format).collect::<Vec<_>>()[..],
		[Format::Rg11b10Float, Format::Rg16Float, Format::Depth32]
	));
	for id in shaders {
		resource_manager
			.request::<Shader>(id)
			.await
			.unwrap_or_else(|error| panic!("motion pipeline shader '{id}' should be stored: {error:?}"));
	}
}

/// Verifies a flipbook system bakes its flipbook first and names it, and that every playback generates draw stages
/// that link.
#[r#async::test]
async fn a_flipbook_system_bakes_its_flipbook_and_draw_stages_that_link() {
	for playback in [
		r#""playback": "life""#,
		r#""playback": "life", "blend": false"#,
		r#""playback": "rate", "random_start": true, "opacity": 1.0"#,
		r#""playback": "rate", "blend": false"#,
	] {
		let manager = asset_manager(fire_assets(playback), MemoryStorageBackend::new());
		manager
			.bake("effects/fire.particles")
			.await
			.unwrap_or_else(|error| panic!("fire with {playback} should bake: {error:?}"));
		let resources = ResourceManager::from_boxed(manager.into_storage().1);
		let system = resources
			.request::<ParticleSystem>("effects/fire.particles")
			.await
			.expect("the baked particle system should be requested");
		assert_eq!(system.resource().flipbook.as_deref(), Some("fx/fire.flipbook"));
		let flipbook = resources
			.request::<Flipbook>("fx/fire.flipbook")
			.await
			.expect("the system's flipbook should be baked");
		assert_eq!(flipbook.resource().image.resource().array_layers, 3);
	}
}

/// Verifies systems the kernels cannot run fail to bake instead of producing broken shaders.
#[r#async::test]
async fn systems_that_cannot_run_are_rejected() {
	for (name, source) in [
		("empty", SPARKS.replace("\"capacity\": 4096", "\"capacity\": 0")),
		("unknown module", SPARKS.replace("\"cone\"", "\"vortex\"")),
		("unsorted colors", SPARKS.replace("\"age\": 1.0", "\"age\": 0.0")),
		(
			"a chip that glows",
			DEBRIS.replace(
				r#"{ "type": "lit", "albedo": [0.4, 0.38, 0.35] }"#,
				r#"{ "type": "emissive", "color": [{ "age": 0.0, "radiance": [1.0, 1.0, 1.0] }] }"#,
			),
		),
		(
			"a lit streak",
			DEBRIS.replace(
				r#""type": "chip", "size": [0.01, 0.03], "spin": [4.0, 20.0], "shrink": 0.2"#,
				r#""type": "streak", "width": 0.01, "stretch": 0.02"#,
			),
		),
		(
			"a bounce that gains speed",
			DEBRIS.replace("\"restitution\": 0.5", "\"restitution\": 1.5"),
		),
		("chips that grow smaller", DEBRIS.replace("[0.01, 0.03]", "[0.03, 0.01]")),
		(
			"a flipbook on a streak",
			FIRE.replace(r#""type": "billboard", "size": 0.5"#, r#""type": "streak", "width": 0.01, "stretch": 0.02"#)
				.replace("PLAYBACK", r#""playback": "life""#),
		),
		("an opacity above 1", FIRE.replace("PLAYBACK", r#""opacity": 1.5"#)),
		(
			"a negative softness",
			SMOKE.replace("\"softness\": 0.3", "\"softness\": -0.3"),
		),
		(
			"a negative depth offset",
			SMOKE.replace("\"depth_offset\": 0.2", "\"depth_offset\": -0.2"),
		),
		(
			"a lit chip with a depth offset",
			DEBRIS.replace(r#""type": "lit","#, r#""type": "lit", "depth_offset": 0.1,"#),
		),
		("a missing flipbook", FIRE.replace("fx/fire.flipbook", "fx/none.flipbook").replace("PLAYBACK", r#""blend": true"#)),
	] {
		let assets = AssetTestStorageBackend::new();
		assets.add_file("bad.particles", source.as_bytes());
		let result = asset_manager(assets, MemoryStorageBackend::new()).bake("bad.particles").await;
		assert!(result.is_err(), "a system with {name} should not bake");
	}
}

/// The VM buffers one frame of a particle system reads and writes.
struct FrameBuffers {
	frame: Buffer,
	particles: Buffer,
	draws: Buffer,
}

impl FrameBuffers {
	/// Creates buffers for a frame that writes `side` with no time passing.
	fn new(simulate: &ExecutableProgram, side: u32) -> Self {
		let mut frame = simulate.buffer(FRAME_SLOT);
		frame.write("side", Value::U32(side)).expect("side");
		frame.write("capacity", Value::U32(CAPACITY as u32)).expect("capacity");
		frame
			.write(
				Place::from("emitters").at(EMITTER_SLOT).member("model"),
				// Identity rotation, translated to the emitter position.
				Value::Mat4x3F(bytemuck::cast([
					[1.0f32, 0.0, 0.0],
					[0.0, 1.0, 0.0],
					[0.0, 0.0, 1.0],
					EMITTER_POSITION,
				])),
			)
			.expect("emitter model");
		Self {
			frame,
			particles: simulate.array_buffer(PARTICLES_SLOT, CAPACITY * 2),
			draws: simulate.buffer(DRAWS_SLOT),
		}
	}

	/// Requests `count` new particles from the test emitter.
	fn spawn(&mut self, count: u32) {
		self.frame.write("spawn_total", Value::U32(count)).expect("spawn total");
		self.frame.write("spawn_count", Value::U32(1)).expect("spawn count");
		self.frame
			.write(Place::from("spawns").at(0).member("emitter"), Value::U32(EMITTER_SLOT as u32))
			.expect("spawn emitter");
	}

	/// Places live particles in the half the previous frame wrote and sets that half's draw count to match.
	fn keep(&mut self, previous: usize, lives: &[f32]) {
		for (index, life) in lives.iter().enumerate() {
			let element = previous * CAPACITY + index;
			for (member, value) in [
				("position", Value::Vec3F([index as f32, 0.0, 0.0])),
				("velocity", Value::Vec3F([0.0, 1.0, 0.0])),
				("life", Value::F32(*life)),
			] {
				self.particles
					.write(Place::from(element).member(member), value)
					.expect("particle member");
			}
			// Slot 3, losing one whole life per second.
			self.particles
				.write(
					Place::from(element).member("packed"),
					Value::U32(EMITTER_SLOT as u32 | (1024 << 16)),
				)
				.expect("particle packing");
		}
		self.draws
			.write(previous * 4, Value::U32(lives.len() as u32 * 6))
			.expect("previous draw count");
	}

	/// Runs the first simulation workgroup.
	fn simulate(&mut self, simulate: &ExecutableProgram) {
		self.simulate_with_depth(simulate, None);
	}

	/// Runs the first simulation workgroup, with `depth` as the view's depth for a system that collides.
	fn simulate_with_depth(&mut self, simulate: &ExecutableProgram, depth: Option<&mut Texture>) {
		let config = ExecutionConfig {
			instruction_limit: INSTRUCTION_LIMIT,
			call_depth_limit: 128,
			..ExecutionConfig::default()
		};
		let lanes: [Lane; generator::SIMULATION_WORKGROUP_SIZE as usize] = std::array::from_fn(|lane| Lane {
			thread_idx: lane as u32,
			thread_id: [lane as u32, 0],
			..Lane::default()
		});
		let mut descriptors = simulate.bindings();
		descriptors.bind_buffer(FRAME_SLOT, &mut self.frame);
		descriptors.bind_buffer(PARTICLES_SLOT, &mut self.particles);
		descriptors.bind_buffer(DRAWS_SLOT, &mut self.draws);
		if let Some(depth) = depth {
			descriptors.bind_texture(DEPTH_SLOT, depth);
		}
		simulate
			.run_workgroup(&mut descriptors, &config, &lanes)
			.expect("Failed to run the generated particle simulation in the BESL VM.");
	}

	/// Returns the packed slot, random byte, and aging rate of the particle at `index` in `side`'s half.
	fn packed(&self, side: usize, index: usize) -> u32 {
		match self
			.particles
			.read(Place::from(side * CAPACITY + index).member("packed"))
			.expect("particle packing")
		{
			Value::U32(packed) => packed,
			value => panic!("Unexpected packing value: {value:?}."),
		}
	}

	fn vertex_count(&self, side: usize) -> u32 {
		self.draws.read_as::<u32>(side * 4).expect("draw vertex count")
	}

	/// Returns the position, velocity, and life of the particle at `index` in `side`'s half.
	fn particle(&self, side: usize, index: usize) -> ([f32; 3], [f32; 3], f32) {
		let element = side * CAPACITY + index;
		let read = |member| {
			self.particles
				.read(Place::from(element).member(member))
				.expect("particle member")
		};
		match (read("position"), read("velocity"), read("life")) {
			(Value::Vec3F(position), Value::Vec3F(velocity), Value::F32(life)) => (position, velocity, life),
			values => panic!("Unexpected particle values: {values:?}."),
		}
	}
}

fn simulation(source: &str) -> ExecutableProgram {
	let builtins = besl::Builtins::new();
	with_stage_tree(source, None, "simulate", |tree, _| {
		let program = besl::lex(&builtins, tree).expect("the generated simulation should link");
		ExecutableProgram::compile(&program).expect("the generated simulation should run in the VM")
	})
}

/// Calls `use_tree` with the stage `name` of the system `source`, whose flipbook is `flipbook`, with its modules
/// attached and its hooks filled in, as the bake builds it before compiling. It also passes the stage's settings.
fn with_stage_tree<R>(
	source: &str,
	flipbook: Option<generator::FlipbookFrames>,
	name: &str,
	use_tree: impl FnOnce(besl::parser::Node<'_>, crate::shader::ShaderGenerationSettings) -> R,
) -> R {
	let system: ParticleSystemSource = serde_json::from_str(source).expect("the test system should parse");
	system.validate().expect("the test system should be valid");
	let stage = generator::stages(&system, flipbook)
		.into_iter()
		.find(|stage| stage.name == name)
		.unwrap_or_else(|| panic!("the system should have a {name} stage"));

	// Answer the stage's module queries from the engine files, as the bake does through its context.
	let file = |path: &str| {
		ENGINE_PARTICLE_FILES
			.iter()
			.find(|(file, _)| *file == path)
			.map(|(_, source)| *source)
	};
	let source = file(&stage.file).unwrap_or_else(|| panic!("'{}' should be an engine file", stage.file));
	let modules =
		besl::ModuleLoader::load(source, |path: &str| file(path).map(str::to_string)).expect("the stage's modules should load");
	let tree =
		super::super::besl::parse_standalone_program(source, &modules, None).expect("the stage should attach its modules");
	let tree = generator::fill_hooks(tree, &stage.file, stage.hooks).expect("the stage's hooks should fill in");
	use_tree(tree, stage.settings)
}

/// Verifies every test system's simulation compiles with this platform's shader toolchain, and that only a system with
/// a `collide` module reaches the collision view's depth. Every system declares it, and the renderer leaves it unbound
/// where it isn't reached.
#[r#async::test]
async fn simulations_compile_for_the_platform_and_reach_depth_only_to_collide() {
	let builtins = besl::Builtins::new();
	let toolchain = crate::shader::besl::backends::platform::PlatformToolchain::new();
	for (name, source, collides) in [("sparks", SPARKS, false), ("smoke", SMOKE, false), ("debris", DEBRIS, true)] {
		let (prepared, settings) = with_stage_tree(source, None, "simulate", |tree, settings| {
			let settings = settings.name(format!("{name}.particles#shaders/simulate"));
			let prepared = crate::shader::program::prepare_besl_shader(&builtins, tree, &settings)
				.unwrap_or_else(|error| panic!("the {name} simulation should link: {error}"));
			(prepared, settings)
		});
		let (shader, _) = prepared
			.compile(&toolchain, &settings.name)
			.await
			.unwrap_or_else(|error| panic!("the {name} simulation should compile for the platform: {error}"));
		// Bit `i` of a set's `used` marks whether the shader reaches `bindings[i]`.
		let reaches_depth = shader.interface.sets.iter().any(|set| {
			set.bindings
				.iter()
				.position(|binding| binding.name == "depth")
				.is_some_and(|index| set.used & (1 << index) != 0)
		});
		assert_eq!(reaches_depth, collides, "whether the {name} simulation reaches depth");
	}
}

/// Verifies every draw stage file compiles with this platform's shader toolchain once the bake fills it in, for each
/// shape, shading, depth offset, softness, and flipbook playback the test systems use.
#[r#async::test]
async fn draw_stages_compile_for_the_platform() {
	let builtins = besl::Builtins::new();
	let toolchain = crate::shader::besl::backends::platform::PlatformToolchain::new();
	let frames = generator::FlipbookFrames {
		frames: 3,
		frames_per_second: 24,
		aspect: 1.5,
	};
	let fire = |playback: &str| FIRE.replace("PLAYBACK", playback);
	let systems = [
		("sparks", SPARKS.to_string(), None),
		("smoke", SMOKE.to_string(), None),
		("debris", DEBRIS.to_string(), None),
		("fire by life", fire(r#""playback": "life""#), Some(frames)),
		(
			"fire by rate",
			fire(r#""playback": "rate", "random_start": true, "blend": false"#),
			Some(frames),
		),
	];
	for (name, source, flipbook) in &systems {
		let system: ParticleSystemSource = serde_json::from_str(source).expect("the test system should parse");
		for stage in generator::stages(&system, *flipbook)
			.iter()
			.filter(|stage| stage.name != "simulate")
		{
			let (prepared, settings) = with_stage_tree(source, *flipbook, stage.name, |tree, settings| {
				let settings = settings.name(format!("{name}.particles#shaders/{}", stage.name));
				let prepared = crate::shader::program::prepare_besl_shader(&builtins, tree, &settings)
					.unwrap_or_else(|error| panic!("the {name} {} stage should link: {error}", stage.name));
				(prepared, settings)
			});
			prepared
				.compile(&toolchain, &settings.name)
				.await
				.unwrap_or_else(|error| panic!("the {name} {} stage should compile for the platform: {error}", stage.name));
		}
	}
}

/// Verifies new particles start at the emitter inside its launch cone and speed range, and that the draw covers them.
#[test]
fn new_particles_leave_the_emitter_inside_its_cone() {
	let simulate = simulation(SPARKS);
	let mut buffers = FrameBuffers::new(&simulate, 0);
	buffers.frame.write("reset", Value::U32(1)).expect("reset");
	buffers.spawn(40);

	buffers.simulate(&simulate);

	assert_eq!(buffers.vertex_count(0), 40 * 6);
	for index in 0..40 {
		let (position, velocity, life) = buffers.particle(0, index);
		let speed = velocity.iter().map(|component| component * component).sum::<f32>().sqrt();
		assert_eq!(position, EMITTER_POSITION);
		assert_eq!(life, 1.0);
		assert!((2.0..=4.0).contains(&speed), "particle {index} launched at {speed} m/s");
		assert!(
			velocity[2] / speed >= 0.9 - 1e-5,
			"particle {index} left the cone: {velocity:?}"
		);
	}
}

/// Verifies new particles start spread across their emitter's box and never outside it.
#[test]
fn new_particles_start_inside_their_box() {
	let simulate = simulation(&SPARKS.replace(
		r#"[{ "type": "cone", "angle": 0.45102681, "speed": [2.0, 4.0] }]"#,
		r#"[{ "type": "box", "size": [4.0, 0.0, 2.0] }]"#,
	));
	let mut buffers = FrameBuffers::new(&simulate, 0);
	buffers.frame.write("reset", Value::U32(1)).expect("reset");
	buffers.spawn(64);

	buffers.simulate(&simulate);

	let mut lowest = [f32::INFINITY; 3];
	let mut highest = [f32::NEG_INFINITY; 3];
	for index in 0..64 {
		let (position, ..) = buffers.particle(0, index);
		for axis in 0..3 {
			lowest[axis] = lowest[axis].min(position[axis] - EMITTER_POSITION[axis]);
			highest[axis] = highest[axis].max(position[axis] - EMITTER_POSITION[axis]);
		}
	}
	// 64 uniform draws reach well past half of each half-extent, and a zero-sized side stays flat.
	for (axis, half_size) in [2.0f32, 0.0, 1.0].into_iter().enumerate() {
		assert!(
			lowest[axis] >= -half_size && highest[axis] <= half_size,
			"particles left the box on axis {axis}"
		);
		assert!(
			highest[axis] - lowest[axis] >= half_size,
			"particles bunched up on axis {axis}"
		);
	}
}

/// Verifies particles whose life runs out this frame are dropped and the rest move and pack into the other half.
#[test]
fn spent_particles_are_dropped_and_survivors_packed() {
	let simulate = simulation(SPARKS);
	let mut buffers = FrameBuffers::new(&simulate, 1);
	buffers.frame.write("delta_time", Value::F32(0.5)).expect("delta time");
	buffers.keep(0, &[0.8, 0.25, 0.9, 0.5, 0.6]);

	buffers.simulate(&simulate);

	assert_eq!(buffers.vertex_count(1), 3 * 6);
	let mut survivors: Vec<_> = (0..3).map(|index| buffers.particle(1, index)).collect();
	survivors.sort_by(|a, b| a.0[0].total_cmp(&b.0[0]));
	// Particles 0, 2, and 4 survive with half a life less, half a meter higher.
	for ((position, _, life), (x, expected_life)) in survivors.into_iter().zip([(0.0, 0.3), (2.0, 0.4), (4.0, 0.1)]) {
		assert_eq!(position, [x, 0.5, 0.0]);
		assert!((life - expected_life).abs() < 1e-5, "particle at {x} has {life} life left");
	}
}

/// Verifies every new particle keeps its emitter's slot and its aging rate beside a random byte, and that the random
/// bytes differ between particles, so chips spawned together don't share one size and tumble.
#[test]
fn new_particles_pack_their_slot_and_a_random_byte() {
	let simulate = simulation(SPARKS);
	let mut buffers = FrameBuffers::new(&simulate, 0);
	buffers.frame.write("reset", Value::U32(1)).expect("reset");
	buffers.spawn(64);

	buffers.simulate(&simulate);

	let mut bytes = std::collections::HashSet::new();
	for index in 0..64 {
		let packed = buffers.packed(0, index);
		assert_eq!(packed & 255, EMITTER_SLOT as u32, "particle {index} lost its emitter slot");
		// A one-second life loses all 1024 steps per second.
		assert_eq!(packed >> 16, 1024, "particle {index} lost its aging rate");
		bytes.insert((packed >> 8) & 255);
	}
	assert!(bytes.len() > 32, "64 particles drew only {} random bytes", bytes.len());
}

/// Verifies a particle just behind the visible surface lands on it and bounces off with the authored restitution and
/// friction, while particles in front of the surface or farther behind it than the thickness fly on.
///
/// The view looks down `-Z` from 10 meters up at a 4x4 image of the plane `z = 0`: each meter of `x` and `y` is one
/// pixel, and reverse-Z depth is `0.5 + z / 10`.
#[test]
fn colliding_particles_bounce_off_the_depth_surface() {
	let simulate = simulation(DEBRIS);
	let mut buffers = FrameBuffers::new(&simulate, 1);
	#[rustfmt::skip]
	let (world_to_pixel, pixel_to_world) = (
		[1.0f32, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.1, 0.0, 2.0, 2.0, 0.5, 1.0],
		[1.0f32, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 10.0, 0.0, -2.0, -2.0, -5.0, 1.0],
	);
	for (member, value) in [
		("world_to_pixel", Value::Mat4F(world_to_pixel)),
		("pixel_to_world", Value::Mat4F(pixel_to_world)),
		("camera_position", Value::Vec4F([0.0, 0.0, 10.0, 1.0])),
	] {
		buffers.frame.write(member, value).expect("collision frame member");
	}
	// Particles at x = -1, 0, and 1: in front of the plane, just behind it, and farther behind it than the thickness.
	for (index, z) in [0.3f32, -0.1, -1.0].into_iter().enumerate() {
		for (member, value) in [
			("position", Value::Vec3F([index as f32 - 1.0, 0.0, z])),
			("velocity", Value::Vec3F([1.0, 0.0, -2.0])),
			("life", Value::F32(1.0)),
			("packed", Value::U32(EMITTER_SLOT as u32 | (1024 << 16))),
		] {
			buffers
				.particles
				.write(Place::from(index).member(member), value)
				.expect("particle member");
		}
	}
	buffers.draws.write(0, Value::U32(3 * 6)).expect("previous draw count");
	let mut depth = Texture::from_texels(4, 4, &[[0.5, 0.0, 0.0, 0.0]; 16]);

	buffers.simulate_with_depth(&simulate, Some(&mut depth));

	let mut particles: Vec<_> = (0..3).map(|index| buffers.particle(1, index)).collect();
	particles.sort_by(|a, b| a.0[0].total_cmp(&b.0[0]));
	let close = |a: [f32; 3], b: [f32; 3]| a.iter().zip(b).all(|(a, b)| (a - b).abs() < 1e-4);
	let [(front, front_velocity, _), (hit, hit_velocity, _), (deep, deep_velocity, _)] = particles[..] else {
		panic!("three particles should survive");
	};
	assert!(
		close(front, [-1.0, 0.0, 0.3]) && close(front_velocity, [1.0, 0.0, -2.0]),
		"{front:?} {front_velocity:?}"
	);
	// Half of the 2 m/s into the plane comes back out, and a quarter of the speed along it is lost.
	assert!(
		close(hit, [0.0, 0.0, 0.0]),
		"the hit particle should rest on the plane: {hit:?}"
	);
	assert!(
		close(hit_velocity, [0.75, 0.0, 1.0]),
		"the hit particle bounced at {hit_velocity:?}"
	);
	assert!(
		close(deep, [1.0, 0.0, -1.0]) && close(deep_velocity, [1.0, 0.0, -2.0]),
		"{deep:?} {deep_velocity:?}"
	);
}
