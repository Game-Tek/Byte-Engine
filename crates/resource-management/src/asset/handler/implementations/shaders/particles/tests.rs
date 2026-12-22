//! Bakes `.particles` assets and runs their generated kernels in the BESL VM and platform shader compiler.

use besl::vm::{Buffer, DescriptorBindings, ExecutableProgram, ExecutionConfig, Lane, Place, ResourceSlot, Texture, Value};

use super::{ParticleSystemAssetHandler, generator, schema::ParticleSystemSource};
use crate::asset::handler::implementations::images::flipbook::FlipbookAssetHandler;
use crate::{
	asset::{manager::AssetManager, storage_backend::tests::TestStorageBackend as AssetTestStorageBackend},
	r#async,
	resource::{resource_manager::ResourceManager, storage_backend::MemoryStorageBackend},
	resources::{
		image::flipbook::Flipbook,
		shading::{
			material::Shader,
			particle_system::ParticleSystem,
			pipeline::{Format, Pipeline, PipelineKind},
		},
	},
	shader::{besl::backends::platform::PlatformToolchain, program::LinkingShaderCompiler},
};

/// Point-emitter sparks in a cone with cos(half-angle) = 0.9, no forces.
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

/// Smoke exercising sphere/box/cone initializers, acceleration/drag updates, and soft billboard shading.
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

/// Lit chips that bounce off view depth (restitution 0.5, friction 0.25, thickness 0.5).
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

/// Flipbook-animated fire template (`PLAYBACK` replaced per test).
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

const FRAME_SLOT: ResourceSlot = ResourceSlot::new(0);
const PARTICLES_SLOT: ResourceSlot = ResourceSlot::new(1);
const DRAWS_SLOT: ResourceSlot = ResourceSlot::new(2);
const DEPTH_SLOT: ResourceSlot = ResourceSlot::new(3);
const INSTRUCTION_LIMIT: usize = 4_000_000;
const CAPACITY: usize = 4096;
const EMITTER_SLOT: usize = 3;
const EMITTER_POSITION: [f32; 3] = [1.0, 2.0, 3.0];

macro_rules! engine_particle_files {
	($($file:literal),* $(,)?) => {
		[$((
			concat!("byte_engine/rendering/particles/", $file, ".besl"),
			include_str!(concat!("../../../../../../../byte-engine/assets/rendering/particles/", $file, ".besl")),
		)),*]
	};
}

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
	let mut manager = AssetManager::new(assets, resources);
	manager.set_shader_compiler(LinkingShaderCompiler);
	manager.add_asset_handler(ParticleSystemAssetHandler);
	manager.add_asset_handler(FlipbookAssetHandler);
	manager
}

fn fire_assets(playback: &str) -> AssetTestStorageBackend {
	let assets = AssetTestStorageBackend::new();
	let frame = crate::asset::handler::implementations::models::gltf::generated_rgba8_png(4, 4, &[255, 128, 0, 200].repeat(16));
	for path in ["fx/fire0.png", "fx/fire1.png", "fx/fire2.png"] {
		assets.add_file(path, &frame);
	}
	assets.add_file(
		"fx/fire.flipbook",
		br#"{ "frames_per_second": 24, "images": ["fx/fire0.png", "fx/fire1.png", "fx/fire2.png"] }"#,
	);
	assets.add_file("effects/fire.particles", FIRE.replace("PLAYBACK", playback).as_bytes());
	assets
}

async fn assert_shaders_stored<'a>(resources: &ResourceManager, ids: impl IntoIterator<Item = &'a crate::Link<Shader>>) {
	for id in ids {
		resources
			.request::<Shader>(id)
			.await
			.unwrap_or_else(|error| panic!("pipeline shader '{id}' should be stored: {error:?}"));
	}
}

/// Evaluates `use_tree` with the named stage's hook-filled AST and settings, mirroring the bake pipeline.
fn with_stage_tree<R>(
	source: &str,
	flipbook: Option<generator::FlipbookFrames>,
	name: &str,
	use_tree: impl FnOnce(besl::parser::Node<'_>, crate::shader::ShaderGenerationSettings) -> R,
) -> R {
	let system: ParticleSystemSource = serde_json::from_str(source).expect("test system should parse");
	system.validate().expect("test system should be valid");
	let stage = generator::stages(&system, flipbook)
		.into_iter()
		.find(|s| s.name == name)
		.unwrap_or_else(|| panic!("system should have a {name} stage"));

	let file = |path: &str| ENGINE_PARTICLE_FILES.iter().find(|(f, _)| *f == path).map(|(_, s)| *s);
	let stage_src = file(&stage.file).unwrap_or_else(|| panic!("'{}' should be an engine file", stage.file));
	let modules = besl::ModuleLoader::load(stage_src, |path: &str| file(path).map(str::to_string))
		.expect("stage modules should load");
	let tree = super::super::besl::parse_standalone_program(stage_src, &modules, |program| program)
		.expect("stage should attach its modules");
	let tree = generator::fill_hooks(tree, &stage.file, stage.hooks).expect("stage hooks should fill in");
	use_tree(tree, stage.settings)
}

async fn compile_stage(
	builtins: &besl::Builtins,
	toolchain: &PlatformToolchain,
	system_name: &str,
	source: &str,
	flipbook: Option<generator::FlipbookFrames>,
	stage_name: &str,
) -> Shader {
	let (prepared, settings) = with_stage_tree(source, flipbook, stage_name, |tree, settings| {
		let settings = settings.name(format!("{system_name}.particles#shaders/{stage_name}"));
		let prepared = crate::shader::program::prepare_besl_shader(builtins, tree, &settings)
			.unwrap_or_else(|error| panic!("the {system_name} {stage_name} stage should link: {error}"));
		(prepared, settings)
	});
	prepared
		.compile(toolchain, &settings.name)
		.await
		.unwrap_or_else(|error| panic!("the {system_name} {stage_name} stage should compile for the platform: {error}"))
		.0
}

fn simulation(source: &str) -> ExecutableProgram {
	let builtins = besl::Builtins::new();
	with_stage_tree(source, None, "simulate", |tree, _| {
		let program = besl::lex(&builtins, tree).expect("generated simulation should link");
		ExecutableProgram::compile(&program).expect("generated simulation should run in the VM")
	})
}

/// VM buffers read and written by one particle simulation frame.
struct FrameBuffers {
	frame: Buffer,
	particles: Buffer,
	draws: Buffer,
}

impl FrameBuffers {
	fn new(simulate: &ExecutableProgram, side: u32) -> Self {
		let mut frame = simulate.buffer(FRAME_SLOT);
		frame.write("side", Value::U32(side)).expect("side");
		frame.write("capacity", Value::U32(CAPACITY as u32)).expect("capacity");
		frame
			.write(
				Place::from("emitters").at(EMITTER_SLOT).member("model"),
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

	fn reset_and_spawn(simulate: &ExecutableProgram, count: u32) -> Self {
		let mut buffers = Self::new(simulate, 0);
		buffers.frame.write("reset", Value::U32(1)).expect("reset");
		buffers.frame.write("spawn_total", Value::U32(count)).expect("spawn total");
		buffers.frame.write("spawn_count", Value::U32(1)).expect("spawn count");
		buffers
			.frame
			.write(Place::from("spawns").at(0).member("emitter"), Value::U32(EMITTER_SLOT as u32))
			.expect("spawn emitter");
		buffers
	}

	fn write_particle(&mut self, element: usize, position: [f32; 3], velocity: [f32; 3], life: f32) {
		for (member, value) in [
			("position", Value::Vec3F(position)),
			("velocity", Value::Vec3F(velocity)),
			("life", Value::F32(life)),
			("packed", Value::U32(EMITTER_SLOT as u32 | (1024 << 16))),
		] {
			self.particles
				.write(Place::from(element).member(member), value)
				.expect("particle member");
		}
	}

	fn keep(&mut self, previous: usize, lives: &[f32]) {
		for (index, &life) in lives.iter().enumerate() {
			self.write_particle(previous * CAPACITY + index, [index as f32, 0.0, 0.0], [0.0, 1.0, 0.0], life);
		}
		self.draws
			.write(previous * 4, Value::U32(lives.len() as u32 * 6))
			.expect("previous draw count");
	}

	fn simulate(&mut self, simulate: &ExecutableProgram) {
		self.simulate_with_depth(simulate, None);
	}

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
			.expect("generated particle simulation should run in the BESL VM");
	}

	fn packed(&self, side: usize, index: usize) -> u32 {
		match self.particles.read(Place::from(side * CAPACITY + index).member("packed")).expect("packed") {
			Value::U32(packed) => packed,
			value => panic!("Unexpected packing value: {value:?}."),
		}
	}

	fn vertex_count(&self, side: usize) -> u32 {
		self.draws.read_as::<u32>(side * 4).expect("draw vertex count")
	}

	fn particle(&self, side: usize, index: usize) -> ([f32; 3], [f32; 3], f32) {
		let element = side * CAPACITY + index;
		let read = |member| self.particles.read(Place::from(element).member(member)).expect("particle member");
		match (read("position"), read("velocity"), read("life")) {
			(Value::Vec3F(pos), Value::Vec3F(vel), Value::F32(life)) => (pos, vel, life),
			values => panic!("Unexpected particle values: {values:?}."),
		}
	}
}

/// Requesting any generated pipeline bakes the whole system and stores its pipelines and shaders.
#[r#async::test]
async fn baking_stores_pipelines_and_shaders() {
	let assets = AssetTestStorageBackend::new();
	assets.add_file("effects/sparks.particles", SPARKS.as_bytes());
	assets.add_file("effects/smoke.particles", SMOKE.as_bytes());
	assets.add_file("effects/debris.particles", DEBRIS.as_bytes());

	let manager = asset_manager(assets, MemoryStorageBackend::new());
	for id in ["effects/sparks.particles#draw", "effects/smoke.particles", "effects/debris.particles"] {
		manager.bake(id).await.unwrap_or_else(|e| panic!("{id} should bake: {e:?}"));
	}

	let resources = ResourceManager::from_boxed(manager.into_storage().1);
	let sparks = resources.request::<ParticleSystem>("effects/sparks.particles").await.unwrap();
	assert_eq!(
		sparks.resource(),
		&ParticleSystem {
			capacity: 4096,
			longest_life: 1.0,
			rate: 100.0,
			burst: 0,
			lit: false,
			collides: false,
			simulate_pipeline: crate::Link::new("effects/sparks.particles#simulate"),
			draw_pipeline: crate::Link::new("effects/sparks.particles#draw"),
			motion_draw_pipeline: None,
			flipbook: None,
		}
	);

	let simulate = resources.request::<Pipeline>(&sparks.resource().simulate_pipeline).await.unwrap();
	let PipelineKind::Compute { shader, .. } = &simulate.resource().kind else {
		panic!("simulation pipeline should be compute");
	};
	let draw = resources.request::<Pipeline>(&sparks.resource().draw_pipeline).await.unwrap();
	let PipelineKind::Raster { shaders, .. } = &draw.resource().kind else {
		panic!("draw pipeline should be raster");
	};
	assert_shaders_stored(&resources, std::iter::once(shader).chain(shaders)).await;

	let debris = resources.request::<ParticleSystem>("effects/debris.particles").await.unwrap();
	assert!(debris.resource().lit && debris.resource().collides);
	let debris_draw = resources.request::<Pipeline>(&debris.resource().draw_pipeline).await.unwrap();
	let PipelineKind::Raster { depth_write, .. } = &debris_draw.resource().kind else {
		panic!("debris draw pipeline should be raster");
	};
	assert!(depth_write, "opaque chips should write depth");

	// Lit chips also emit a motion draw pipeline writing Rg11b10Float + Rg16Float velocity + Depth32.
	let motion_id = debris.resource().motion_draw_pipeline.as_ref().expect("lit system needs motion pipeline");
	let motion_draw = resources.request::<Pipeline>(motion_id).await.unwrap();
	let PipelineKind::Raster { shaders, attachments, .. } = &motion_draw.resource().kind else {
		panic!("debris motion draw pipeline should be raster");
	};
	assert!(matches!(
		attachments.iter().map(|a| a.format).collect::<Vec<_>>()[..],
		[Format::Rg11b10Float, Format::Rg16Float, Format::Depth32]
	));
	assert_shaders_stored(&resources, shaders).await;
}

#[r#async::test]
async fn flipbook_system_bakes_flipbook_and_all_playback_modes() {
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
			.unwrap_or_else(|e| panic!("fire with {playback} should bake: {e:?}"));
		let resources = ResourceManager::from_boxed(manager.into_storage().1);
		let system = resources.request::<ParticleSystem>("effects/fire.particles").await.unwrap();
		assert_eq!(system.resource().flipbook.as_deref(), Some("fx/fire.flipbook"));
		let flipbook = resources.request::<Flipbook>("fx/fire.flipbook").await.unwrap();
		assert_eq!(flipbook.resource().image.resource().array_layers, 3);
	}
}

#[r#async::test]
async fn invalid_systems_are_rejected() {
	for (name, source) in [
		("empty", SPARKS.replace("\"capacity\": 4096", "\"capacity\": 0")),
		("unknown module", SPARKS.replace("\"cone\"", "\"vortex\"")),
		("unsorted colors", SPARKS.replace("\"age\": 1.0", "\"age\": 0.0")),
		(
			"emissive chip",
			DEBRIS.replace(
				r#"{ "type": "lit", "albedo": [0.4, 0.38, 0.35] }"#,
				r#"{ "type": "emissive", "color": [{ "age": 0.0, "radiance": [1.0, 1.0, 1.0] }] }"#,
			),
		),
		(
			"lit streak",
			DEBRIS.replace(
				r#""type": "chip", "size": [0.01, 0.03], "spin": [4.0, 20.0], "shrink": 0.2"#,
				r#""type": "streak", "width": 0.01, "stretch": 0.02"#,
			),
		),
		("restitution > 1", DEBRIS.replace("\"restitution\": 0.5", "\"restitution\": 1.5")),
		("inverted chip size", DEBRIS.replace("[0.01, 0.03]", "[0.03, 0.01]")),
		(
			"flipbook on streak",
			FIRE.replace(r#""type": "billboard", "size": 0.5"#, r#""type": "streak", "width": 0.01, "stretch": 0.02"#)
				.replace("PLAYBACK", r#""playback": "life""#),
		),
		("opacity > 1", FIRE.replace("PLAYBACK", r#""opacity": 1.5"#)),
		("negative softness", SMOKE.replace("\"softness\": 0.3", "\"softness\": -0.3")),
		("negative depth offset", SMOKE.replace("\"depth_offset\": 0.2", "\"depth_offset\": -0.2")),
		("lit chip depth offset", DEBRIS.replace(r#""type": "lit","#, r#""type": "lit", "depth_offset": 0.1,"#)),
		("missing flipbook", FIRE.replace("fx/fire.flipbook", "fx/none.flipbook").replace("PLAYBACK", r#""blend": true"#)),
	] {
		let assets = AssetTestStorageBackend::new();
		assets.add_file("bad.particles", source.as_bytes());
		let result = asset_manager(assets, MemoryStorageBackend::new()).bake("bad.particles").await;
		assert!(result.is_err(), "a system with {name} should not bake");
	}
}

/// Only colliding simulations should mark the declared `depth` binding as used.
#[r#async::test]
async fn simulations_compile_and_reach_depth_only_when_colliding() {
	let builtins = besl::Builtins::new();
	let toolchain = PlatformToolchain::new();
	for (name, source, collides) in [("sparks", SPARKS, false), ("smoke", SMOKE, false), ("debris", DEBRIS, true)] {
		let shader = compile_stage(&builtins, &toolchain, name, source, None, "simulate").await;
		let reaches_depth = shader.interface.sets.iter().any(|set| {
			set.bindings
				.iter()
				.position(|b| b.name == "depth")
				.is_some_and(|i| set.used & (1 << i) != 0)
		});
		assert_eq!(reaches_depth, collides, "whether the {name} simulation reaches depth");
	}
}

#[r#async::test]
async fn draw_stages_compile_for_platform() {
	let builtins = besl::Builtins::new();
	let toolchain = PlatformToolchain::new();
	let frames = generator::FlipbookFrames {
		frames: 3,
		frames_per_second: 24,
		aspect: 1.5,
	};
	let systems = [
		("sparks", SPARKS.to_string(), None),
		("smoke", SMOKE.to_string(), None),
		("debris", DEBRIS.to_string(), None),
		("fire by life", FIRE.replace("PLAYBACK", r#""playback": "life""#), Some(frames)),
		(
			"fire by rate",
			FIRE.replace("PLAYBACK", r#""playback": "rate", "random_start": true, "blend": false"#),
			Some(frames),
		),
	];
	for (name, source, flipbook) in &systems {
		let system: ParticleSystemSource = serde_json::from_str(source).unwrap();
		for stage in generator::stages(&system, *flipbook).iter().filter(|s| s.name != "simulate") {
			compile_stage(&builtins, &toolchain, name, source, *flipbook, stage.name).await;
		}
	}
}

#[test]
fn new_particles_leave_emitter_inside_cone() {
	let simulate = simulation(SPARKS);
	let mut buffers = FrameBuffers::reset_and_spawn(&simulate, 40);
	buffers.simulate(&simulate);

	assert_eq!(buffers.vertex_count(0), 40 * 6);
	for index in 0..40 {
		let (position, velocity, life) = buffers.particle(0, index);
		let speed = velocity.iter().map(|c| c * c).sum::<f32>().sqrt();
		assert_eq!(position, EMITTER_POSITION);
		assert_eq!(life, 1.0);
		assert!((2.0..=4.0).contains(&speed), "particle {index} launched at {speed} m/s");
		assert!(velocity[2] / speed >= 0.9 - 1e-5, "particle {index} left the cone: {velocity:?}");
	}
}

#[test]
fn new_particles_start_inside_box() {
	let simulate = simulation(&SPARKS.replace(
		r#"[{ "type": "cone", "angle": 0.45102681, "speed": [2.0, 4.0] }]"#,
		r#"[{ "type": "box", "size": [4.0, 0.0, 2.0] }]"#,
	));
	let mut buffers = FrameBuffers::reset_and_spawn(&simulate, 64);
	buffers.simulate(&simulate);

	let (mut lowest, mut highest) = ([f32::INFINITY; 3], [f32::NEG_INFINITY; 3]);
	for index in 0..64 {
		let (position, ..) = buffers.particle(0, index);
		for axis in 0..3 {
			let rel = position[axis] - EMITTER_POSITION[axis];
			lowest[axis] = lowest[axis].min(rel);
			highest[axis] = highest[axis].max(rel);
		}
	}
	for (axis, half_size) in [2.0f32, 0.0, 1.0].into_iter().enumerate() {
		assert!(lowest[axis] >= -half_size && highest[axis] <= half_size, "particles left box on axis {axis}");
		assert!(highest[axis] - lowest[axis] >= half_size, "particles bunched up on axis {axis}");
	}
}

#[test]
fn spent_particles_are_dropped_and_survivors_packed() {
	let simulate = simulation(SPARKS);
	let mut buffers = FrameBuffers::new(&simulate, 1);
	buffers.frame.write("delta_time", Value::F32(0.5)).expect("delta time");
	buffers.keep(0, &[0.8, 0.25, 0.9, 0.5, 0.6]);
	buffers.simulate(&simulate);

	assert_eq!(buffers.vertex_count(1), 3 * 6);
	let mut survivors: Vec<_> = (0..3).map(|i| buffers.particle(1, i)).collect();
	survivors.sort_by(|a, b| a.0[0].total_cmp(&b.0[0]));
	for ((position, _, life), (x, expected_life)) in survivors.into_iter().zip([(0.0, 0.3), (2.0, 0.4), (4.0, 0.1)]) {
		assert_eq!(position, [x, 0.5, 0.0]);
		assert!((life - expected_life).abs() < 1e-5, "particle at {x} has {life} life left");
	}
}

#[test]
fn new_particles_pack_slot_aging_rate_and_random_byte() {
	let simulate = simulation(SPARKS);
	let mut buffers = FrameBuffers::reset_and_spawn(&simulate, 64);
	buffers.simulate(&simulate);

	let mut bytes = std::collections::HashSet::new();
	for index in 0..64 {
		let packed = buffers.packed(0, index);
		assert_eq!(packed & 255, EMITTER_SLOT as u32, "particle {index} lost emitter slot");
		assert_eq!(packed >> 16, 1024, "particle {index} lost aging rate");
		bytes.insert((packed >> 8) & 255);
	}
	assert!(bytes.len() > 32, "64 particles drew only {} random bytes", bytes.len());
}

/// View looks down -Z from z = 10 at z = 0 (reverse-Z depth = 0.5 + z/10); verifies front/hit/deep collision rules.
#[test]
fn colliding_particles_bounce_off_depth_surface() {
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
	// Particles at x = -1 (front), 0 (within thickness), and 1 (deeper than thickness).
	for (index, z) in [0.3f32, -0.1, -1.0].into_iter().enumerate() {
		buffers.write_particle(index, [index as f32 - 1.0, 0.0, z], [1.0, 0.0, -2.0], 1.0);
	}
	buffers.draws.write(0, Value::U32(3 * 6)).expect("previous draw count");
	let mut depth = Texture::from_texels(4, 4, &[[0.5, 0.0, 0.0, 0.0]; 16]);
	buffers.simulate_with_depth(&simulate, Some(&mut depth));

	let mut particles: Vec<_> = (0..3).map(|i| buffers.particle(1, i)).collect();
	particles.sort_by(|a, b| a.0[0].total_cmp(&b.0[0]));
	let close = |a: [f32; 3], b: [f32; 3]| a.iter().zip(b).all(|(a, b)| (a - b).abs() < 1e-4);
	let [(front, front_v, _), (hit, hit_v, _), (deep, deep_v, _)] = particles[..] else {
		panic!("three particles should survive");
	};
	assert!(close(front, [-1.0, 0.0, 0.3]) && close(front_v, [1.0, 0.0, -2.0]), "{front:?} {front_v:?}");
	assert!(close(hit, [0.0, 0.0, 0.0]), "hit particle should rest on plane: {hit:?}");
	assert!(close(hit_v, [0.75, 0.0, 1.0]), "hit particle bounced at {hit_v:?}");
	assert!(close(deep, [1.0, 0.0, -1.0]) && close(deep_v, [1.0, 0.0, -2.0]), "{deep:?} {deep_v:?}");
}
