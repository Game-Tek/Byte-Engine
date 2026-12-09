//! Fills the engine's particle stages in for one particle system.
//!
//! Every system shares one kernel shape: the renderer's prepare pass sizes the simulation, the simulation spawns,
//! moves, and packs the survivors into the other half of a ping-pong buffer, and an indirect draw expands each
//! particle into a quad. Each stage is a BESL file in the engine's `rendering/particles` assets. Its hooks are
//! functions whose body is one `return`, and [`stages`] picks each hook's expression from the system's modules, with
//! their values baked in as literals, so a system runs no code for modules it does not list. [`fill_hooks`] then puts
//! those expressions into the parsed file.
//!
//! The data the renderer writes is a contract: the files' `layouts.besl` and the bindings and push constant they
//! declare must match `rendering/particles/shader_data.rs` in the engine.

use besl::parser::{Node, Nodes};

use super::schema::{
	ColorStop, FlipbookPlayback, InitializeModule, ParticleSystemSource, Playback, Shading, Shape, UpdateModule,
};
use crate::{formats::bemx::besl::literal, shader::ShaderGenerationSettings};

/// Threads per simulation workgroup.
pub(crate) const SIMULATION_WORKGROUP_SIZE: u32 = 64;
/// The bytes of the draw pipelines' push constant: the index of the drawing sink's `ParticleView` in the `views` buffer.
pub(crate) const DRAW_PUSH_CONSTANT_SIZE: u32 = 4;
/// The steps per second a particle's aging rate is stored in, 16 bits of `packed`. It matches `layouts.besl`.
const DECAY_STEPS: f32 = 1024.0;

/// The engine directory every particle stage file and module lives in, from the asset root.
const STAGE_DIRECTORY: &str = "byte_engine/rendering/particles";

/// A stage's hooks, each with the expression the bake returns from it.
type Hooks = Vec<(&'static str, Node<'static>)>;

/// The `Stage` struct describes one shader a particle system's bake compiles, so the bake can read the stage's file,
/// fill it in with [`fill_hooks`], and compile it, without knowing which stages a system has.
pub(crate) struct Stage {
	/// The stage's name in the system's shader IDs: `#shaders/<name>`.
	pub(crate) name: &'static str,
	/// The engine file the stage compiles from, from the asset root.
	pub(crate) file: String,
	/// How the stage compiles.
	pub(crate) settings: ShaderGenerationSettings,
	/// The stage's hooks and what the system makes of them.
	pub(crate) hooks: Hooks,
}

/// The `FlipbookFrames` struct holds what the draw stages need to know about a system's baked flipbook.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct FlipbookFrames {
	/// The number of frames, which is the flipbook image's layer count. Never zero.
	pub(crate) frames: u32,
	/// The flipbook's playback rate. Never zero.
	pub(crate) frames_per_second: u32,
	/// A frame's height over its width, which sets a billboard's height from its width.
	pub(crate) aspect: f32,
}

/// Returns the longest a particle of a validated system can live, after the kernel rounds its aging rate down.
pub(crate) fn longest_life(system: &ParticleSystemSource) -> f32 {
	DECAY_STEPS / (DECAY_STEPS / system.lifetime[1]).floor()
}

/// Returns every stage a validated system compiles, each with its hooks filled for the system. `flipbook` describes
/// the system's baked flipbook, which a system with `render.flipbook` must pass.
///
/// Next, the bake reads each [`Stage::file`] with its modules, parses it, and calls [`fill_hooks`].
pub(crate) fn stages(system: &ParticleSystemSource, flipbook: Option<FlipbookFrames>) -> Vec<Stage> {
	let stage = |name, file: &str, settings, hooks| Stage {
		name,
		file: format!("{STAGE_DIRECTORY}/{file}.besl"),
		settings,
		hooks,
	};
	let mut stages = vec![stage(
		"simulate",
		"simulate",
		ShaderGenerationSettings::compute(utils::Extent::line(SIMULATION_WORKGROUP_SIZE)),
		simulate_hooks(system),
	)];
	match (&system.render.shading, &system.render.flipbook, flipbook) {
		(Shading::Lit { albedo }, ..) => {
			// Lit systems draw twice: without motion, and for sinks that write it. Both take the same chip.
			let Shape::Chip { size, spin, shrink } = system.render.shape else {
				unreachable!("Validation pairs lit shading with the chip shape only.");
			};
			let chip = || -> Hooks {
				vec![
					("chip_size", pair(size)),
					("chip_spin", pair(spin)),
					(
						"shrink",
						if shrink > 0.0 {
							Node::call("shrink_by", vec![name("life"), literal(1.0 / shrink)])
						} else {
							literal(1.0)
						},
					),
					("albedo", vector(*albedo)),
				]
			};
			stages.extend([
				stage("vertex", "lit_vertex", ShaderGenerationSettings::vertex(), chip()),
				stage("fragment", "lit_fragment", ShaderGenerationSettings::fragment(), Vec::new()),
				stage(
					"vertex-motion",
					"lit_motion_vertex",
					ShaderGenerationSettings::vertex(),
					chip(),
				),
				stage(
					"fragment-motion",
					"lit_motion_fragment",
					ShaderGenerationSettings::fragment(),
					Vec::new(),
				),
			]);
		}
		(
			Shading::Emissive {
				color,
				depth_offset,
				softness,
			},
			playback,
			frames,
		) => {
			let mut vertex = vec![
				("place", place(&system.render.shape, frames)),
				("radiance", gradient(color)),
				(
					"depth_position",
					if *depth_offset > 0.0 {
						Node::call(
							"toward_camera",
							vec![name("world_position"), name("to_camera"), literal(*depth_offset)],
						)
					} else {
						name("world_position")
					},
				),
			];
			let fade = if *softness > 0.0 {
				Node::call("soft_fade", vec![name("pixel"), name("view_depth"), literal(1.0 / softness)])
			} else {
				literal(1.0)
			};
			match (playback, frames) {
				(Some(playback), Some(frames)) => {
					vertex.push(("flipbook_frame", flipbook_frame(playback, frames)));
					let frame_color = if playback.blend {
						Node::call(
							"blended_frames",
							vec![name("uv"), name("first"), name("second"), name("blend")],
						)
					} else {
						Node::call("one_frame", vec![name("uv"), name("first")])
					};
					stages.extend([
						stage("vertex", "flipbook_vertex", ShaderGenerationSettings::vertex(), vertex),
						stage(
							"fragment",
							"flipbook_fragment",
							ShaderGenerationSettings::fragment(),
							vec![
								("frame_color", frame_color),
								("opacity", literal(playback.opacity)),
								("fade", fade),
							],
						),
					]);
				}
				_ => {
					let coverage = match system.render.shape {
						Shape::Streak { .. } => "streak_coverage",
						Shape::Billboard { .. } => "billboard_coverage",
						Shape::Chip { .. } => unreachable!("Validation pairs the chip shape with lit shading only."),
					};
					stages.extend([
						stage("vertex", "emissive_vertex", ShaderGenerationSettings::vertex(), vertex),
						stage(
							"fragment",
							"emissive_fragment",
							ShaderGenerationSettings::fragment(),
							vec![("coverage", Node::call(coverage, vec![name("uv")])), ("fade", fade)],
						),
					]);
				}
			}
		}
	}
	stages
}

/// Returns `stage`, the parsed `file` with its modules attached, with each of `hooks` returning its expression.
pub(crate) fn fill_hooks<'a>(mut stage: Node<'a>, file: &str, hooks: Hooks) -> Result<Node<'a>, String> {
	for (hook, value) in hooks {
		// A hook's whole body is one `return`, so its returned expression is all the bake replaces.
		match stage.get_mut(hook).map(Node::node_mut) {
			Some(Nodes::Function { statements, .. }) => *statements = vec![Node::return_value(value)],
			_ => {
				return Err(format!(
					"Missing particle hook `{hook}` in '{file}'. The most likely cause is a hook renamed or removed in the engine's particle stage files."
				));
			}
		}
	}
	Ok(stage)
}

/// Returns each `simulate.besl` hook with the expression it returns for `system`: calls to the module functions of
/// `initialize.besl`, `update.besl`, and `simulate.besl`, with the module's values as literals.
fn simulate_hooks(system: &ParticleSystemSource) -> Hooks {
	let seed = |module: usize| {
		// Initialize module `module` draws from its own block of 16 keys, after the kernel's keys 0 to 2.
		Node::operator("+", name("seed"), Node::literal_expression((16 * (module + 1)).to_string()))
	};

	// Offsets and launches add up, so each list starts from no offset and no speed.
	let mut offset = vector([0.0; 3]);
	let mut launch = vector([0.0; 3]);
	for (index, module) in system.initialize.iter().enumerate() {
		match module {
			InitializeModule::Sphere { radius } => {
				let sphere = Node::call("sphere_offset", vec![seed(index), literal(*radius)]);
				offset = Node::operator("+", offset, sphere);
			}
			InitializeModule::Box { size } => {
				let r#box = Node::call("box_offset", vec![seed(index), vector(*size)]);
				offset = Node::operator("+", offset, r#box);
			}
			InitializeModule::Cone { angle, speed } => {
				let cone = Node::call(
					"cone_launch",
					vec![
						seed(index),
						literal(angle.cos()),
						Node::call("vec2f", vec![literal(speed[0]), literal(speed[1])]),
					],
				);
				launch = Node::operator("+", launch, cone);
			}
		}
	}

	// Forces and collisions each take what the module before them left, so list order is nesting order.
	let mut forces = name("velocity");
	let mut collisions = name("motion");
	for module in &system.update {
		match module {
			UpdateModule::Acceleration { value } => {
				forces = Node::call("accelerate", vec![forces, vector(*value), name("step")]);
			}
			UpdateModule::Drag { coefficient } => {
				forces = Node::call("drag", vec![forces, literal(*coefficient), name("step")]);
			}
			UpdateModule::Collide {
				restitution,
				friction,
				thickness,
			} => {
				collisions = Node::call(
					"collide",
					vec![
						collisions,
						literal(*restitution),
						literal(1.0 - friction),
						literal(*thickness),
					],
				);
			}
		}
	}

	vec![
		("lifetime_range", pair(system.lifetime)),
		("birth_offset", offset),
		("birth_launch", launch),
		("forces", forces),
		("collisions", collisions),
	]
}

/// Returns the `place` hook of an emissive `shape`: the module function that puts a quad corner in the world.
fn place(shape: &Shape, flipbook: Option<FlipbookFrames>) -> Node<'static> {
	match *shape {
		Shape::Streak { width, stretch } => Node::call(
			"streak_corner",
			vec![
				name("corner"),
				name("center"),
				name("velocity"),
				name("to_camera"),
				literal(stretch),
				literal(width),
			],
		),
		// A flipbook frame keeps its aspect ratio, so the quad is as tall as the frame is for its width.
		Shape::Billboard { size } => Node::call(
			"billboard_corner",
			vec![
				name("corner"),
				name("center"),
				name("to_camera"),
				pair([size, flipbook.map_or(size, |frames| size * frames.aspect)]),
			],
		),
		Shape::Chip { .. } => unreachable!("Validation pairs the chip shape with lit shading only."),
	}
}

/// Returns the `radiance` hook of a `color` gradient: the first stop's color plus one `gradient_segment` per pair of
/// stops, as `gradient.besl` describes.
fn gradient(stops: &[ColorStop]) -> Node<'static> {
	stops.windows(2).fold(vector(stops[0].radiance), |color, pair| {
		let (from, to) = (&pair[0], &pair[1]);
		let change = std::array::from_fn(|component| to.radiance[component] - from.radiance[component]);
		let segment = Node::call(
			"gradient_segment",
			vec![
				name("age"),
				literal(from.age),
				literal(1.0 / (to.age - from.age)),
				vector(change),
			],
		);
		Node::operator("+", color, segment)
	})
}

/// Returns the `flipbook_frame` hook of `playback` over the baked `frames`.
fn flipbook_frame(playback: &FlipbookPlayback, frames: FlipbookFrames) -> Node<'static> {
	let count = Node::literal_expression(frames.frames.to_string());
	match playback.playback {
		Playback::Life => Node::call("life_frame", vec![name("age"), count]),
		Playback::Rate => {
			// The random byte offsets the start by up to one whole loop, in 256 steps.
			let start = if playback.random_start {
				Node::operator(
					"*",
					Node::call("f32", vec![name("random")]),
					literal(frames.frames as f32 / 256.0),
				)
			} else {
				literal(0.0)
			};
			Node::call(
				"rate_frame",
				vec![name("seconds"), start, count, literal(frames.frames_per_second as f32)],
			)
		}
	}
}

/// Writes a reference to the variable or parameter `name`.
fn name(name: &'static str) -> Node<'static> {
	Node::member_expression(name)
}

/// Writes a BESL `vec2f` constructor of literals.
fn pair([x, y]: [f32; 2]) -> Node<'static> {
	Node::call("vec2f", vec![literal(x), literal(y)])
}

/// Writes a BESL `vec3f` constructor of literals.
fn vector([x, y, z]: [f32; 3]) -> Node<'static> {
	Node::call("vec3f", vec![literal(x), literal(y), literal(z)])
}
