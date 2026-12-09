//! Turns a particle system's modules into BESL.
//!
//! Every system shares one kernel shape: the renderer's prepare pass sizes the simulation, the simulation spawns,
//! moves, and packs the survivors into the other half of a ping-pong buffer, and an indirect draw expands each
//! particle into a quad. Modules only fill in the spawn, update, shape, and color steps, with their values baked in
//! as constants, so a system runs no code for modules it does not list.
//!
//! The simulation is the engine's `simulate.besl`, whose hooks [`simulate_program`] fills in as parser nodes. The draw
//! stages are still written as text here.
//!
//! The data the renderer writes is a contract: `ParticleFrame`, the bindings, and the push constant here must match
//! `rendering/particles/shader_data.rs` in the engine and its `layouts.besl`.

use std::fmt::Write as _;

use besl::parser::{Node, Nodes};

use super::schema::{
	ColorStop, FlipbookPlayback, InitializeModule, ParticleSystemSource, Playback, RenderSource, Shading, Shape, UpdateModule,
};
use crate::formats::bemx::besl::literal as literal_node;

/// The engine's simulation kernel, which [`simulate_program`] fills in for each system.
pub(crate) const SIMULATE_SHADER: &str = "byte_engine/rendering/particles/simulate.besl";
/// Threads per simulation workgroup.
pub(crate) const SIMULATION_WORKGROUP_SIZE: u32 = 64;
/// The bytes of the draw pipelines' push constant: the index of the drawing sink's `ParticleView` in the `views` buffer.
pub(crate) const DRAW_PUSH_CONSTANT_SIZE: u32 = 4;
/// The steps per second a particle's aging rate is stored in, 16 bits of `packed`.
const DECAY_STEPS: f32 = 1024.0;

/// PCG hashing the chip vertex stage uses to expand a particle's random byte into its size and tumble. It matches the
/// engine's `random.besl`, which the simulation drew the byte with.
const HASH_FUNCTIONS: &str = "// Melissa O'Neill's PCG RXS-M-XS variant, used as a hash by Mark Jarzynski and Marc Olano:
// https://jcgt.org/published/0009/03/02/
// https://www.pcg-random.org/paper.html
hash: fn (value: u32) -> u32 {
	let state: u32 = value * 747796405 + 2891336453;
	let word: u32 = ((state >> ((state >> 28) + 4)) ^ state) * 277803737;
	return (word >> 22) ^ word;
}

// Maps a hash to [0, 1) using its 24 high bits, which a float holds exactly.
unit: fn (value: u32) -> f32 {
	return f32(value >> 8) / 16777216.0;
}
";

/// Declarations the draw stages share with the renderer. They copy the engine's `layouts.besl` until the draw stages
/// are built from engine files too.
const SHARED_DECLARATIONS: &str = "Spawn: struct {
	first: u32,
	emitter: u32,
}

Emitter: struct {
	model: mat4x3f,
}

ParticleFrame: struct {
	delta_time: f32,
	seed: u32,
	spawn_total: u32,
	spawn_count: u32,
	side: u32,
	reset: u32,
	capacity: u32,
	padding: u32,
	spawns: Spawn[256],
	emitters: Emitter[256],
	world_to_pixel: mat4f,
	pixel_to_world: mat4f,
	camera_position: vec4f,
}

Particle: struct {
	position: vec3f,
	life: f32,
	velocity: vec3f,
	packed: u32,
}
";

/// Returns the longest a particle of a validated system can live, after the kernel rounds its aging rate down.
pub(crate) fn longest_life(system: &ParticleSystemSource) -> f32 {
	DECAY_STEPS / (DECAY_STEPS / system.lifetime[1]).floor()
}

/// Returns the simulation kernel of a validated system: `kernel`, the parsed [`SIMULATE_SHADER`] with its modules
/// attached, with each hook returning what the system's modules make of it.
pub(crate) fn simulate_program<'a>(mut kernel: Node<'a>, system: &ParticleSystemSource) -> Result<Node<'a>, String> {
	for (hook, value) in simulate_hooks(system) {
		// A hook's whole body is one `return`, so its returned expression is all the bake replaces.
		match kernel.get_mut(hook).map(Node::node_mut) {
			Some(Nodes::Function { statements, .. }) => *statements = vec![Node::return_value(value)],
			_ => {
				return Err(format!(
					"Missing particle hook `{hook}` in '{SIMULATE_SHADER}'. The most likely cause is a hook renamed or removed in the engine's `simulate.besl`."
				));
			}
		}
	}
	Ok(kernel)
}

/// Returns each `simulate.besl` hook with the expression it returns for `system`: calls to the module functions of
/// `initialize.besl`, `update.besl`, and `simulate.besl`, with the module's values as literals.
fn simulate_hooks(system: &ParticleSystemSource) -> [(&'static str, Node<'static>); 5] {
	let seed = |module: usize| {
		// Initialize module `module` draws from its own block of 16 keys, after the kernel's keys 0 to 2.
		Node::operator(
			"+",
			Node::member_expression("seed"),
			Node::literal_expression((16 * (module + 1)).to_string()),
		)
	};

	// Offsets and launches add up, so each list starts from no offset and no speed.
	let mut offset = vector_node([0.0; 3]);
	let mut launch = vector_node([0.0; 3]);
	for (index, module) in system.initialize.iter().enumerate() {
		match module {
			InitializeModule::Sphere { radius } => {
				let sphere = Node::call("sphere_offset", vec![seed(index), literal_node(*radius)]);
				offset = Node::operator("+", offset, sphere);
			}
			InitializeModule::Box { size } => {
				let r#box = Node::call("box_offset", vec![seed(index), vector_node(*size)]);
				offset = Node::operator("+", offset, r#box);
			}
			InitializeModule::Cone { angle, speed } => {
				let cone = Node::call(
					"cone_launch",
					vec![
						seed(index),
						literal_node(angle.cos()),
						Node::call("vec2f", vec![literal_node(speed[0]), literal_node(speed[1])]),
					],
				);
				launch = Node::operator("+", launch, cone);
			}
		}
	}

	// Forces and collisions each take what the module before them left, so list order is nesting order.
	let mut forces = Node::member_expression("velocity");
	let mut collisions = Node::member_expression("motion");
	for module in &system.update {
		match module {
			UpdateModule::Acceleration { value } => {
				forces = Node::call(
					"accelerate",
					vec![forces, vector_node(*value), Node::member_expression("step")],
				);
			}
			UpdateModule::Drag { coefficient } => {
				forces = Node::call(
					"drag",
					vec![forces, literal_node(*coefficient), Node::member_expression("step")],
				);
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
						literal_node(*restitution),
						literal_node(1.0 - friction),
						literal_node(*thickness),
					],
				);
			}
		}
	}

	[
		(
			"lifetime_range",
			Node::call(
				"vec2f",
				vec![literal_node(system.lifetime[0]), literal_node(system.lifetime[1])],
			),
		),
		("birth_offset", offset),
		("birth_launch", launch),
		("forces", forces),
		("collisions", collisions),
	]
}

/// Writes a vector as a BESL `vec3f` constructor of literals.
fn vector_node([x, y, z]: [f32; 3]) -> Node<'static> {
	Node::call("vec3f", vec![literal_node(x), literal_node(y), literal_node(z)])
}

/// The draw binding of the drawing sink's scene depth, which emissive systems test their softness against. Lit
/// systems bind `irradiance` there instead.
const SCENE_DEPTH_BINDING: u32 = 3;
/// The draw binding of a system's flipbook image, after the scene depth. Only emissive systems have a flipbook.
pub(crate) const FLIPBOOK_BINDING: u32 = 4;

/// Declarations every draw stage shares with the renderer: one `ParticleView` per sink, which
/// `rendering/particles/shader_data.rs` writes as `ParticleViewData`, and the push constant that picks one.
///
/// `view_projection` is the sink's jittered world-to-clip transform and `previous_view_projection` the previous
/// frame's without jitter. `jitter` and `extent`, in render pixels, turn the two into motion the way the visibility
/// pipeline's `Velocity` writers do. `depth_unprojection` turns the sink's reversed depth `d` into positive view depth
/// as `x / (d + y)`.
const VIEW_DECLARATIONS: &str = "ParticleView: struct {
	view_projection: mat4f,
	previous_view_projection: mat4f,
	camera_position: vec3f,
	exposure: f32,
	sun_direction: vec4f,
	sun_illuminance: vec4f,
	jitter: vec2f,
	extent: vec2f,
	depth_unprojection: vec2f,
}

views: descriptor<{ type: ParticleView[], binding: 2, access: read }>;

push_constant: push_constant {
	view: u32,
}
";

/// Returns code that places the corner `corner` of a chip whose particle has `life` left, has lived `seconds`, and is
/// centered at `center`. It declares the chip's `right`, `up`, and `world_position`, each name led by `prefix`, so the
/// motion vertex program can place the chip again where it was a frame earlier.
fn chip_pose(prefix: &str, life: &str, seconds: &str, center: &str, [smallest, largest]: [f32; 2], shrink: f32) -> String {
	// Without a shrink the chip keeps its size until it dies.
	let shrink_scale = if shrink > 0.0 {
		format!("clamp({life} * {}, 0.0, 1.0)", literal(1.0 / shrink))
	} else {
		"1.0".to_string()
	};
	format!(
		"	let {prefix}edge: f32 = mix({smallest}, {largest}, unit(chip)) * {shrink_scale};
	let {prefix}turn: vec2f = sincos(start_angle + rate * {seconds});
	let {prefix}right: vec3f = rotate(vec3f(1.0, 0.0, 0.0), axis, {prefix}turn);
	let {prefix}up: vec3f = rotate(vec3f(0.0, 1.0, 0.0), axis, {prefix}turn);
	let {prefix}world_position: vec3f = {center} + {prefix}right * ({prefix}edge * (corner.x - 0.5)) + {prefix}up * ({prefix}edge * (corner.y - 0.5));
",
		smallest = literal(smallest),
		largest = literal(largest),
	)
}

/// The `FlipbookFrames` struct holds what the generated draw stages need to know about a system's baked flipbook.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct FlipbookFrames {
	/// The number of frames, which is the flipbook image's layer count. Never zero.
	pub(crate) frames: u32,
	/// The flipbook's playback rate. Never zero.
	pub(crate) frames_per_second: u32,
	/// A frame's height over its width, which sets a billboard's height from its width.
	pub(crate) aspect: f32,
}

/// Returns vertex code that picks the two flipbook layers a particle shows and how far it is from the first to the
/// second, as `first_layer`, `second_layer`, and `frame_blend`. It reads `age`, and `particle` for `rate` playback.
fn flipbook_frame(playback: &FlipbookPlayback, frames: FlipbookFrames) -> String {
	let count = literal(frames.frames as f32);
	let last = frames.frames - 1;
	let mut code = match playback.playback {
		// The whole flipbook spans the particle's life, and the last frame holds once it is reached.
		Playback::Life => format!(
			"	let frame_position: f32 = min(age * {count}, {last_position});
	let first_frame: f32 = floor(frame_position);
	let first_layer: u32 = u32(first_frame);
	let second_layer: u32 = min(first_layer + 1, {last});
",
			last_position = literal(last as f32),
		),
		Playback::Rate => {
			// The random byte offsets the start by up to one whole loop, in 256 steps.
			let start = if playback.random_start {
				format!(" + f32((particle.packed >> 8) & 255) * {}", literal(frames.frames as f32 / 256.0))
			} else {
				String::new()
			};
			format!(
				"	// Seconds lived are the life lost so far over the life lost per second.
	let frame_decay: f32 = f32(particle.packed >> 16) / {decay_steps};
	let looped: f32 = ((1.0 - particle.life) / frame_decay) * {fps}{start};
	let frame_position: f32 = looped - floor(looped / {count}) * {count};
	let first_frame: f32 = floor(frame_position);
	let first_layer: u32 = min(u32(first_frame), {last});
	let second_layer: u32 = (first_layer + 1) % {frames};
",
				decay_steps = literal(DECAY_STEPS),
				fps = literal(frames.frames_per_second as f32),
				frames = frames.frames,
			)
		}
	};
	code.push_str(if playback.blend {
		"	let frame_blend: f32 = frame_position - first_frame;
"
	} else {
		"	let frame_blend: f32 = 0.0;
"
	});
	code
}

/// Generates the vertex program of a validated system, which expands each particle into a quad of its shape and
/// gives the quad its color. With `motion`, the program also returns each corner's motion since the previous frame,
/// in render pixels; only lit chips draw with motion.
pub(crate) fn vertex_program(system: &ParticleSystemSource, flipbook: Option<FlipbookFrames>, motion: bool) -> String {
	let shape = match system.render.shape {
		Shape::Streak { width, stretch } => format!(
			"	// The streak covers the distance the particle travels in its stretch time, so faster particles draw longer.
	let trail: vec3f = velocity * {stretch};
	let trail_length: f32 = length(trail);
	let axis: vec3f = vec3f(0.0, 1.0, 0.0);
	when trail_length > 0.00001 {{
		true => {{
			axis = trail / trail_length;
		}}
		false => {{}}
	}}
	// A particle moving straight at the camera has no screen-space direction, so any perpendicular will do.
	let across: vec3f = cross(axis, to_camera);
	when dot(across, across) < 0.00000001 {{
		true => {{
			across = cross(axis, vec3f(1.0, 0.0, 0.0));
		}}
		false => {{}}
	}}
	across = normalize(across);
	// Half a width of cap on each end keeps slow particles round instead of collapsing to a line.
	let head: vec3f = center + axis * {half_width};
	let tail: vec3f = center - trail - axis * {half_width};
	let world_position: vec3f = tail + (head - tail) * corner.x + across * ({width} * (corner.y - 0.5));
",
			stretch = literal(stretch),
			half_width = literal(width * 0.5),
			width = literal(width),
		),
		Shape::Billboard { size } => format!(
			"	// Any up direction works for a round sprite; fall back when looking straight along the first choice.
	let right: vec3f = cross(to_camera, vec3f(0.0, 1.0, 0.0));
	when dot(right, right) < 0.00000001 {{
		true => {{
			right = cross(to_camera, vec3f(1.0, 0.0, 0.0));
		}}
		false => {{}}
	}}
	right = normalize(right);
	let up: vec3f = normalize(cross(right, to_camera));
	let world_position: vec3f = center + right * ({size} * (corner.x - 0.5)) + up * ({height} * (corner.y - 0.5));
",
			size = literal(size),
			// A flipbook frame keeps its aspect ratio, so the quad is as tall as the frame is for its width.
			height = literal(flipbook.map_or(size, |frames| size * frames.aspect)),
		),
		Shape::Chip {
			size,
			spin: [slowest, fastest],
			shrink,
		} => {
			let mut code = format!(
				"	// The particle's random byte picks the chip's size, tumble axis, rate, and starting angle, which then hold
	// for its whole life, however the simulation repacks it.
	let chip: u32 = hash((particle.packed >> 8) & 255);
	let rate: f32 = mix({slowest}, {fastest}, unit(hash(chip + 1)));
	let axis_z: f32 = 1.0 - 2.0 * unit(hash(chip + 2));
	let axis_around: vec2f = sincos(6.2831853 * unit(hash(chip + 3)));
	let axis_ring: f32 = sqrt(max(1.0 - axis_z * axis_z, 0.0));
	let axis: vec3f = vec3f(axis_ring * axis_around.y, axis_ring * axis_around.x, axis_z);
	let start_angle: f32 = 6.2831853 * unit(hash(chip + 4));
	// Seconds lived are the life lost so far over the life lost per second.
	let decay: f32 = f32(particle.packed >> 16) / DECAY_STEPS;
	let seconds: f32 = (1.0 - particle.life) / decay;
{pose}",
				slowest = literal(slowest),
				fastest = literal(fastest),
				pose = chip_pose("", "particle.life", "seconds", "center", size, shrink),
			);
			if motion {
				let _ = write!(
					code,
					"	// A frame earlier the particle stood one simulated step back along its velocity and was that much younger.
	let previous_center: vec3f = center - velocity * frame.delta_time;
	let previous_life: f32 = min(particle.life + decay * frame.delta_time, 1.0);
	let previous_seconds: f32 = max(seconds - frame.delta_time, 0.0);
{}",
					chip_pose("previous_", "previous_life", "previous_seconds", "previous_center", size, shrink)
				);
			}
			code
		}
	};

	let (declarations, color) = match &system.render.shading {
		// A pipeline merges its stages' descriptor sets only when they declare the same bindings, so the vertex stage
		// declares the scene depth and flipbook the fragment samples, though it never reads them.
		Shading::Emissive { color, .. } => (emissive_declarations(flipbook.is_some()), color_gradient(color)),
		Shading::Lit { albedo } => (
			format!(
				"irradiance: descriptor<{{ type: TextureCube, binding: 3, access: read }}>;

DECAY_STEPS: const f32 = {decay_steps};

{HASH_FUNCTIONS}
// Turns `value` about the unit `axis` by the angle whose sine and cosine `turn` holds, by Rodrigues' formula.
rotate: fn (value: vec3f, axis: vec3f, turn: vec2f) -> vec3f {{
	return value * turn.y + cross(axis, value) * turn.x + axis * (dot(axis, value) * (1.0 - turn.y));
}}
",
				decay_steps = literal(DECAY_STEPS),
			),
			format!(
				"	// A chip is flat, so one normal lights all of it. Both faces are lit as the face the camera sees.
	let normal: vec3f = normalize(cross(right, up));
	when dot(normal, to_camera) < 0.0 {{
		true => {{
			normal = vec3f(0.0, 0.0, 0.0) - normal;
		}}
		false => {{}}
	}}
	// Lambertian reflection of the sun, unshadowed, and of the environment, whose cube holds irradiance over pi.
	let sun_direction: vec3f = vec3f(view.sun_direction.x, view.sun_direction.y, view.sun_direction.z);
	let sun: vec3f = vec3f(view.sun_illuminance.x, view.sun_illuminance.y, view.sun_illuminance.z)
		* (max(dot(normal, sun_direction), 0.0) * 0.3183099);
	let environment: vec4f = texture_lod(irradiance, normal, 0.0);
	let color: vec3f = {albedo} * (sun + vec3f(environment.x, environment.y, environment.z));
",
				albedo = vector(*albedo),
			),
		),
	};

	// The motion is the corner's place this frame, less the jitter, less its place a frame earlier, as the visibility
	// pipeline's `Velocity` writers compute it.
	let (motion_declarations, motion_output, motion_code, motion_value) = if motion {
		(
			"
// Returns where clip position `clip` lands on an image of `extent` pixels, x right and y down.
clip_to_pixel: fn (clip: vec4f, extent: vec2f) -> vec2f {
	let ndc: vec2f = vec2f(clip.x, clip.y) / clip.w;
	return vec2f((ndc.x * 0.5 + 0.5) * extent.x, (0.5 - ndc.y * 0.5) * extent.y);
}
",
			", motion: vec2f",
			"	let previous_clip: vec4f = view.previous_view_projection * vec4f(previous_world_position.x, previous_world_position.y, previous_world_position.z, 1.0);
	let motion: vec2f = clip_to_pixel(position, view.extent) - view.jitter - clip_to_pixel(previous_clip, view.extent);
",
			", motion",
		)
	} else {
		("", "", "", "")
	};

	// Emissive particles pass the view depth the scene's depth hides them at, which their fragment fades against. A
	// depth offset moves that depth toward the camera without moving the corner on screen.
	let (depth_output, depth_code, depth_value) = match system.render.shading {
		Shading::Emissive { depth_offset, .. } if depth_offset > 0.0 => (
			", view_depth: f32",
			format!(
				"	// The offset stops short of the camera, so a particle right in front of it keeps a positive depth.
	let toward_camera: vec3f = normalize(to_camera) * min({offset}, length(to_camera) * 0.9);
	let offset_world: vec3f = world_position + toward_camera;
	let offset_clip: vec4f = view.view_projection * vec4f(offset_world.x, offset_world.y, offset_world.z, 1.0);
	position = vec4f(position.x, position.y, offset_clip.z / offset_clip.w * position.w, position.w);
	// A perspective clip position's w is its view depth.
	let view_depth: f32 = offset_clip.w;
",
				offset = literal(depth_offset),
			),
			", view_depth",
		),
		Shading::Emissive { .. } => (
			", view_depth: f32",
			"	let view_depth: f32 = position.w;\n".to_string(),
			", view_depth",
		),
		Shading::Lit { .. } => ("", String::new(), ""),
	};

	// A flipbook passes the two layers the fragment mixes. Every vertex of a quad computes the same values.
	let (flipbook_output, flipbook_code, flipbook_value) = match (&system.render.flipbook, flipbook) {
		(Some(playback), Some(frames)) => (
			", first_layer: u32, second_layer: u32, frame_blend: f32",
			flipbook_frame(playback, frames),
			", first_layer, second_layer, frame_blend",
		),
		_ => ("", String::new(), ""),
	};

	format!(
		"// Generated from a `.particles` asset. Draws each live particle as a quad. No vertex buffer is bound: six vertices
// pull one particle from the half of the particle buffer the simulation just filled.

{SHARED_DECLARATIONS}
frame: descriptor<{{ type: ParticleFrame, binding: 0, access: read }}>;
particles: descriptor<{{ type: Particle[], binding: 1, access: read }}>;
// Every system declares the same views and push constant, which all of them share; emissive systems ignore the sun.
{VIEW_DECLARATIONS}
{declarations}{motion_declarations}
main: fn (input: StageInput) -> interface {{ position: vec4f, radiance: vec3f, uv: vec2f{motion_output}{depth_output}{flipbook_output} }} {{
	let view: ParticleView = views[push_constant.view];
	let particle: Particle = particles[frame.side * frame.capacity + input.vertex_index / 6];
	// Two triangles: x runs from the tail to the head and y across the quad.
	let corner_index: u32 = input.vertex_index % 6;
	let corner: vec2f = vec2f(f32((14 >> corner_index) & 1), f32((28 >> corner_index) & 1));

	let center: vec3f = particle.position;
	let velocity: vec3f = particle.velocity;
	let to_camera: vec3f = view.camera_position - center;
{shape}	let position: vec4f = view.view_projection * vec4f(world_position.x, world_position.y, world_position.z, 1.0);
{motion_code}{depth_code}
	let age: f32 = 1.0 - clamp(particle.life, 0.0, 1.0);
{color}{flipbook_code}
	return {{ position, radiance: color * view.exposure, uv: vec2f(corner.x * 2.0 - 1.0, corner.y * 2.0 - 1.0){motion_value}{depth_value}{flipbook_value} }};
}}
",
	)
}

/// Builds the color stops into a chain of linear segments. Each later segment overrides the earlier ones once the
/// age passes its start, so the last stop's color holds after it and the first stop's before it.
fn color_gradient(stops: &[ColorStop]) -> String {
	let mut code = format!("	let color: vec3f = {};\n", vector(stops[0].radiance));
	for pair in stops.windows(2) {
		let (from, to) = (&pair[0], &pair[1]);
		let change = std::array::from_fn(|component| to.radiance[component] - from.radiance[component]);
		let _ = write!(
			code,
			"	when age > {start} {{
		true => {{
			color = {from} + {change} * clamp((age - {start}) * {inverse_span}, 0.0, 1.0);
		}}
		false => {{}}
	}}
",
			start = literal(from.age),
			from = vector(from.radiance),
			change = vector(change),
			inverse_span = literal(1.0 / (to.age - from.age)),
		);
	}
	code
}

/// Generates the fragment program that shades one particle quad of `render`. With `motion`, it also writes the motion
/// the vertex stage computed into the second color attachment.
pub(crate) fn fragment_program(render: &RenderSource, motion: bool) -> String {
	if motion {
		return "// Generated from a `.particles` asset. Lit particles are opaque, and the vertex stage already lit the whole flat
// quad and placed it a frame earlier, so the fragment only writes that light and that motion.
main: fn (pipeline_input: interface { radiance: vec3f, uv: vec2f, motion: vec2f }) -> output { color_attachment: vec4f, motion: vec2f } {
	let radiance: vec3f = pipeline_input.radiance;
	return { color_attachment: vec4f(radiance.x, radiance.y, radiance.z, 1.0), motion: pipeline_input.motion };
}
"
		.to_string();
	}
	if let Shading::Lit { .. } = render.shading {
		return "// Generated from a `.particles` asset. Lit particles are opaque, and the vertex stage already lit the whole flat
// quad, so the fragment only writes that light.
main: fn (pipeline_input: interface { radiance: vec3f, uv: vec2f }) -> output { color_attachment: vec4f } {
	let radiance: vec3f = pipeline_input.radiance;
	return { color_attachment: vec4f(radiance.x, radiance.y, radiance.z, 1.0) };
}
"
		.to_string();
	}
	let Shading::Emissive { softness, .. } = render.shading else {
		unreachable!("Lit shading returned above.");
	};
	// The emissive output is premultiplied: color is the light a particle adds, and alpha how much it hides.
	let (flipbook_input, shade) = match &render.flipbook {
		Some(playback) => {
			let mix = if playback.blend {
				"mix(sample(flipbook[pipeline_input.first_layer], uv), sample(flipbook[pipeline_input.second_layer], uv), pipeline_input.frame_blend)"
			} else {
				"sample(flipbook[pipeline_input.first_layer], uv)"
			};
			(
				", first_layer: u32, second_layer: u32, frame_blend: f32",
				format!(
					"	// The flipbook frame is premultiplied, so its color times the particle's light adds to the scene, and its
	// alpha times the opacity hides what is behind the particle. The quad's corners run from -1 to 1 with y up; the
	// frame's rows run down.
	let uv: vec2f = vec2f(pipeline_input.uv.x * 0.5 + 0.5, 0.5 - pipeline_input.uv.y * 0.5);
	let frame: vec4f = {mix};
	let radiance: vec3f = pipeline_input.radiance * vec3f(frame.x, frame.y, frame.z);
	let color: vec4f = vec4f(radiance.x, radiance.y, radiance.z, frame.w * {opacity});
",
					opacity = literal(playback.opacity),
				),
			)
		}
		None => {
			let coverage = match render.shape {
				// Soft across the streak and solid along it.
				Shape::Streak { .. } => "1.0 - pipeline_input.uv.y * pipeline_input.uv.y",
				// A round sprite that fades to its edge.
				Shape::Billboard { .. } => "max(1.0 - dot(pipeline_input.uv, pipeline_input.uv), 0.0)",
				Shape::Chip { .. } => unreachable!("Validation pairs the chip shape with lit shading only."),
			};
			(
				"",
				format!(
					"	// Zero alpha: the particle adds its light without hiding what is behind it, so particles need no sorting.
	let radiance: vec3f = pipeline_input.radiance * ({coverage});
	let color: vec4f = vec4f(radiance.x, radiance.y, radiance.z, 0.0);
"
				),
			)
		}
	};
	// Soft particles (Lorach, "Soft Particles", NVIDIA 2007): the particle fades out as the scene surface behind the
	// pixel comes within `softness` of it, instead of the depth test cutting it along a line.
	let fade = if softness > 0.0 {
		format!(
			"	let view: ParticleView = views[push_constant.view];
	let scene_depth: f32 = view.depth_unprojection.x / (fetch(depth, input.pixel).x + view.depth_unprojection.y);
	let fade: f32 = clamp((scene_depth - pipeline_input.view_depth) * {inverse_softness}, 0.0, 1.0);
	return {{ color_attachment: color * fade }};
",
			inverse_softness = literal(1.0 / softness),
		)
	} else {
		"	return { color_attachment: color };\n".to_string()
	};
	format!(
		"// Generated from a `.particles` asset. Emissive particles test the scene's depth without writing it.

// A stage numbers its bindings from 0, so the fragment declares the draw's shared bindings before its own.
{SHARED_DECLARATIONS}
frame: descriptor<{{ type: ParticleFrame, binding: 0, access: read }}>;
particles: descriptor<{{ type: Particle[], binding: 1, access: read }}>;
{VIEW_DECLARATIONS}
{declarations}
main: fn (input: StageInput, pipeline_input: interface {{ radiance: vec3f, uv: vec2f, view_depth: f32{flipbook_input} }}) -> output {{ color_attachment: vec4f }} {{
{shade}{fade}}}
",
		declarations = emissive_declarations(render.flipbook.is_some()),
	)
}

/// Returns the draw bindings emissive systems declare after the shared ones: the drawing sink's scene depth, and the
/// flipbook when the system has one.
fn emissive_declarations(flipbook: bool) -> String {
	let mut declarations = format!("depth: descriptor<{{ type: Texture2D, binding: {SCENE_DEPTH_BINDING}, access: read }}>;\n");
	if flipbook {
		let _ = writeln!(
			declarations,
			"flipbook: descriptor<{{ type: Texture2DArray, binding: {FLIPBOOK_BINDING}, access: read }}>;"
		);
	}
	declarations
}

/// Writes a float as a BESL literal, which needs a decimal point, no exponent, and no unary minus.
fn literal(value: f32) -> String {
	if value < 0.0 {
		format!("(0.0 - {:.7})", -value)
	} else {
		format!("{value:.7}")
	}
}

fn vector([x, y, z]: [f32; 3]) -> String {
	format!("vec3f({}, {}, {})", literal(x), literal(y), literal(z))
}
