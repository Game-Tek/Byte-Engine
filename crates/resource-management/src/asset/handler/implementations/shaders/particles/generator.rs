//! Turns a particle system's modules into BESL.
//!
//! Every system shares one kernel shape: the renderer's prepare pass sizes the simulation, the simulation spawns,
//! moves, and packs the survivors into the other half of a ping-pong buffer, and an indirect draw expands each
//! particle into a quad. Modules only fill in the spawn, update, shape, and color steps, with their values baked in
//! as constants, so a system runs no code for modules it does not list.
//!
//! The data the renderer writes is a contract: `ParticleFrame`, the bindings, and the push constant here must match
//! `rendering/particles/shader_data.rs` in the engine and its `prepare.besl`.

use std::fmt::Write as _;

use super::schema::{
	ColorStop, FlipbookPlayback, InitializeModule, ParticleSystemSource, Playback, RenderSource, Shading, Shape, UpdateModule,
};

/// Threads per simulation workgroup.
pub(crate) const SIMULATION_WORKGROUP_SIZE: u32 = 64;
/// The bytes of the draw pipelines' push constant: the index of the drawing sink's `ParticleView` in the `views` buffer.
pub(crate) const DRAW_PUSH_CONSTANT_SIZE: u32 = 4;
/// The steps per second a particle's aging rate is stored in, 16 bits of `packed`.
const DECAY_STEPS: f32 = 1024.0;

/// Declarations the simulation and vertex stages share with the renderer.
///
/// A particle takes 32 bytes on every backend. `packed` holds the emitter slot in its low 8 bits, a random byte that
/// stays with the particle in the next 8, and the life lost per second, in [`DECAY_STEPS`] steps, in its high 16 bits.
///
/// The frame ends with what collision needs from the first view: `world_to_pixel` takes a world position to that
/// view's pixel coordinate and reverse-Z depth before the division by w, `pixel_to_world` undoes it, and
/// `camera_position` is the view's eye.
/// PCG hashing shared by the simulation, which draws new particles' random values, and the chip vertex stage, which
/// expands a particle's random byte into its size and tumble.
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

/// Declarations and functions a `collide` module adds to the simulation: the first view's depth and the surface it
/// shows around a texel.
///
/// The surface's normal comes from the neighbor on each axis whose surface lies closest, so a particle at the edge of
/// an object takes the object's normal instead of a slope across the gap behind it. This is the screen-space particle
/// collision of Chris Tchou, \"Halo Reach Effects Tech\", GDC 2011.
const COLLISION_DECLARATIONS: &str = "depth: descriptor<{ type: Texture2D, binding: 3, access: read }>;

// Returns the world position the first view shows at `texel`, whose reverse-Z depth is `surface_depth`.
collision_point: fn (texel: vec2u, surface_depth: f32) -> vec3f {
	let world: vec4f = frame.pixel_to_world * vec4f(f32(texel.x), f32(texel.y), surface_depth, 1.0);
	return vec3f(world.x, world.y, world.z) * (1.0 / world.w);
}

// Returns the surface step from `surface` across one texel, toward whichever of the neighbors `before` and `after`
// lies closer. A neighbor that shows the sky, or that is the texel itself at the image's edge, is never chosen over a
// surface.
collision_edge: fn (surface: vec3f, before: vec2u, after: vec2u) -> vec3f {
	let before_depth: f32 = fetch(depth, before).x;
	let after_depth: f32 = fetch(depth, after).x;
	let from_before: vec3f = surface - collision_point(before, max(before_depth, 0.000001));
	let toward_after: vec3f = collision_point(after, max(after_depth, 0.000001)) - surface;
	let before_length: f32 = dot(from_before, from_before);
	let after_length: f32 = dot(toward_after, toward_after);
	when before_depth <= 0.0 || before_length < 0.0000000001 {
		true => {
			before_length = 1000000000000000000000000.0;
		}
		false => {}
	}
	when after_depth <= 0.0 || after_length < 0.0000000001 {
		true => {
			after_length = 1000000000000000000000000.0;
		}
		false => {}
	}
	when after_length < before_length {
		true => {
			return toward_after;
		}
		false => {}
	}
	return from_before;
}

// Returns the unit normal, facing `camera`, of the surface the first view shows at `texel` of an image of `extent`,
// where it shows the point `surface`. A texel with no usable neighbor faces the camera.
collision_normal: fn (texel: vec2u, extent: vec2u, surface: vec3f, camera: vec3f) -> vec3f {
	let last: vec2u = extent - vec2u(1, 1);
	let left: vec2u = vec2u(max(texel.x, 1) - 1, texel.y);
	let right: vec2u = vec2u(min(texel.x + 1, last.x), texel.y);
	let up: vec2u = vec2u(texel.x, max(texel.y, 1) - 1);
	let down: vec2u = vec2u(texel.x, min(texel.y + 1, last.y));
	let normal: vec3f = cross(collision_edge(surface, left, right), collision_edge(surface, up, down));
	when dot(normal, normal) < 0.000000000001 {
		true => {
			normal = camera - surface;
		}
		false => {}
	}
	normal = normalize(normal);
	when dot(normal, camera - surface) < 0.0 {
		true => {
			normal = vec3f(0.0, 0.0, 0.0) - normal;
		}
		false => {}
	}
	return normal;
}
";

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

/// Generates the simulation kernel of a validated system, which spawns, moves, and packs its particles.
pub(crate) fn simulate_program(system: &ParticleSystemSource) -> String {
	// Random draws 0 and 1 belong to the lifetime and the birth moment; modules take theirs after them.
	let mut next_random = 2u32;
	let mut initialize = String::new();
	for (index, module) in system.initialize.iter().enumerate() {
		let mut random = || {
			let key = next_random;
			next_random += 1;
			format!("unit(hash(seed + {key}))")
		};
		let _ = match module {
			InitializeModule::Sphere { radius } => write!(
				initialize,
				"		let m{index}_z: f32 = 1.0 - 2.0 * {};
		let m{index}_around: vec2f = sincos(6.2831853 * {});
		let m{index}_ring: f32 = sqrt(max(1.0 - m{index}_z * m{index}_z, 0.0));
		let m{index}_distance: f32 = {} * pow({}, 0.3333333);
		offset = offset + vec3f(m{index}_ring * m{index}_around.y, m{index}_ring * m{index}_around.x, m{index}_z) * m{index}_distance;
",
				random(),
				random(),
				literal(*radius),
				random(),
			),
			InitializeModule::Box {
				size: [width, height, depth],
			} => writeln!(
				initialize,
				"		offset = offset + vec3f(({} - 0.5) * {}, ({} - 0.5) * {}, ({} - 0.5) * {});",
				random(),
				literal(*width),
				random(),
				literal(*height),
				random(),
				literal(*depth),
			),
			InitializeModule::Cone { angle, speed } => write!(
				initialize,
				"		let m{index}_cos: f32 = mix(1.0, {}, {});
		let m{index}_sin: f32 = sqrt(max(1.0 - m{index}_cos * m{index}_cos, 0.0));
		let m{index}_around: vec2f = sincos(6.2831853 * {});
		let m{index}_speed: f32 = mix({}, {}, {});
		launch = launch + vec3f(m{index}_sin * m{index}_around.y, m{index}_sin * m{index}_around.x, m{index}_cos) * m{index}_speed;
",
				literal(angle.cos()),
				random(),
				random(),
				literal(speed[0]),
				literal(speed[1]),
				random(),
			),
		};
	}

	// The particle's own random byte, which the chip shape expands into its size and tumble.
	let random_byte = next_random;

	// Forces change the velocity before the particle moves; collisions fix up where the move took it.
	let mut update = String::new();
	let mut collide = String::new();
	for (index, module) in system.update.iter().enumerate() {
		let _ = match module {
			UpdateModule::Acceleration { value } => writeln!(update, "		velocity = velocity + {} * step;", vector(*value)),
			UpdateModule::Drag { coefficient } => {
				writeln!(update, "		velocity = velocity / (1.0 + {} * step);", literal(*coefficient))
			}
			UpdateModule::Collide {
				restitution,
				friction,
				thickness,
			} => write!(
				collide,
				"		// A particle just behind the surface the first view shows at its pixel touches that surface.
		let c{index}_pixel: vec4f = frame.world_to_pixel * vec4f(position.x, position.y, position.z, 1.0);
		let c{index}_extent: vec2u = texture_size(depth);
		// The renderer clears the camera's w on frames whose depth belongs to another view.
		when c{index}_pixel.w > 0.0 && frame.camera_position.w > 0.0 {{
			true => {{
				// Pixel centers sit on whole coordinates, so rounding picks the texel the particle covers.
				let c{index}_x: f32 = c{index}_pixel.x / c{index}_pixel.w + 0.5;
				let c{index}_y: f32 = c{index}_pixel.y / c{index}_pixel.w + 0.5;
				when c{index}_x >= 0.0 && c{index}_y >= 0.0 && c{index}_x < f32(c{index}_extent.x) && c{index}_y < f32(c{index}_extent.y) {{
					true => {{
						let c{index}_texel: vec2u = vec2u(u32(c{index}_x), u32(c{index}_y));
						let c{index}_depth: f32 = fetch(depth, c{index}_texel).x;
						// Reverse Z leaves the sky at depth 0: there is nothing to hit.
						when c{index}_depth > 0.0 {{
							true => {{
								let c{index}_surface: vec3f = collision_point(c{index}_texel, c{index}_depth);
								let c{index}_camera: vec3f = vec3f(frame.camera_position.x, frame.camera_position.y, frame.camera_position.z);
								let c{index}_distance: f32 = length(position - c{index}_camera);
								let c{index}_surface_distance: f32 = length(c{index}_surface - c{index}_camera);
								let c{index}_behind: f32 = c{index}_distance - c{index}_surface_distance;
								when c{index}_behind > 0.0 && c{index}_behind < {thickness} {{
									true => {{
										let c{index}_normal: vec3f = collision_normal(c{index}_texel, c{index}_extent, c{index}_surface, c{index}_camera);
										// Back onto the surface along the view ray, then out of it.
										position = c{index}_camera + (position - c{index}_camera) * (c{index}_surface_distance / c{index}_distance);
										let c{index}_into: f32 = dot(velocity, c{index}_normal);
										when c{index}_into < 0.0 {{
											true => {{
												let c{index}_normal_velocity: vec3f = c{index}_normal * c{index}_into;
												velocity = (velocity - c{index}_normal_velocity) * {keep_along} - c{index}_normal_velocity * {restitution};
											}}
											false => {{}}
										}}
									}}
									false => {{}}
								}}
							}}
							false => {{}}
						}}
					}}
					false => {{}}
				}}
			}}
			false => {{}}
		}}
",
				thickness = literal(*thickness),
				keep_along = literal(1.0 - friction),
				restitution = literal(*restitution),
			),
		};
	}
	let collision_declarations = if system.collides() { COLLISION_DECLARATIONS } else { "" };

	format!(
		"// Generated from a `.particles` asset. Spawns this frame's new particles, advances every live particle, and
// packs the survivors into the other half of the particle buffer. Each workgroup reserves its survivors' slots with
// one atomic on the draw record, so the draw's vertex count is also the next frame's live count.

{SHARED_DECLARATIONS}
ParticleDraws: struct {{
	values: atomicu32[8],
}}

frame: descriptor<{{ type: ParticleFrame, binding: 0, access: read }}>;
particles: descriptor<{{ type: Particle[], binding: 1, access: read_write }}>;
draws: descriptor<{{ type: ParticleDraws, binding: 2, access: read_write }}>;
{collision_declarations}
group_count: workgroup<atomicu32>;
group_base: workgroup<atomicu32>;

DECAY_STEPS: const f32 = {decay_steps};

{HASH_FUNCTIONS}
main: fn (input: StageInput) -> void {{
	let index: u32 = input.thread_id.x;
	let previous: u32 = (frame.side + 1) % 2;
	let alive: u32 = 0;
	when frame.reset == 0 {{
		true => {{
			alive = atomic_load(draws.values[previous * 4]) / 6;
		}}
		false => {{}}
	}}
	// The same clamp as the prepare pass, so both agree on how many particles this dispatch covers.
	let emitted: u32 = min(frame.spawn_total, frame.capacity - alive);

	when input.thread_idx == 0 {{
		true => {{
			atomic_store(group_count, 0);
		}}
		false => {{}}
	}}
	workgroup_barrier();

	let position: vec3f = vec3f(0.0, 0.0, 0.0);
	let velocity: vec3f = vec3f(0.0, 0.0, 0.0);
	let life: f32 = 0.0;
	let packed: u32 = 0;
	let step: f32 = frame.delta_time;

	when index < alive {{
		true => {{
			let particle: Particle = particles[previous * frame.capacity + index];
			position = particle.position;
			velocity = particle.velocity;
			life = particle.life;
			packed = particle.packed;
		}}
		false => when index < alive + emitted {{
			true => {{
				let spawn_index: u32 = index - alive;

				// The last spawn run that starts at or before this particle owns it. 256 runs need at most 8 halvings.
				let low: u32 = 0;
				let high: u32 = frame.spawn_count;
				for (let halving: u32 = 0; halving < 8; halving = halving + 1) {{
					when high - low > 1 {{
						true => {{
							let middle: u32 = (low + high) / 2;
							when frame.spawns[middle].first <= spawn_index {{
								true => {{
									low = middle;
								}}
								false => {{
									high = middle;
								}}
							}}
						}}
						false => {{}}
					}}
				}}
				let slot: u32 = frame.spawns[low].emitter;
				let seed: u32 = hash(spawn_index ^ hash(frame.seed));

				// Modules work in the emitter's space; its transform moves, turns, and scales the result.
				let offset: vec3f = vec3f(0.0, 0.0, 0.0);
				let launch: vec3f = vec3f(0.0, 0.0, 0.0);
		{initialize}
				let lifetime: f32 = mix({lifetime_min}, {lifetime_max}, unit(hash(seed)));
				// Validated lifetimes keep this between 1 and what 16 bits hold, so no particle lives forever.
				let decay_steps: u32 = u32(DECAY_STEPS / lifetime);

				position = frame.emitters[slot].model * vec4f(offset.x, offset.y, offset.z, 1.0);
				velocity = frame.emitters[slot].model * vec4f(launch.x, launch.y, launch.z, 0.0);
				life = 1.0;
				packed = slot | ((hash(seed + {random_byte}) & 255) << 8) | (decay_steps << 16);
				// Each particle was born at a random moment of the frame, so a steady stream does not leave in clumps.
				step = frame.delta_time * unit(hash(seed + 1));
			}}
			false => {{}}
		}}
	}}

	let keep: bool = false;
	when life > 0.0 {{
		true => {{
	{update}		position = position + velocity * step;
	{collide}		life = life - f32(packed >> 16) / DECAY_STEPS * step;
			keep = life > 0.0;
		}}
		false => {{}}
	}}

	let local_index: u32 = 0;
	when keep {{
		true => {{
			local_index = atomic_add(group_count, 1);
		}}
		false => {{}}
	}}
	workgroup_barrier();

	// One global atomic per workgroup reserves the group's survivors and grows the draw at the same time.
	when input.thread_idx == 0 {{
		true => {{
			let count: u32 = atomic_load(group_count);
			when count > 0 {{
				true => {{
					atomic_store(group_base, atomic_add(draws.values[frame.side * 4], count * 6) / 6);
				}}
				false => {{}}
			}}
		}}
		false => {{}}
	}}
	workgroup_barrier();

	when keep {{
		true => {{
			let destination: u32 = frame.side * frame.capacity + atomic_load(group_base) + local_index;
			particles[destination] = Particle(position, life, velocity, packed);
		}}
		false => {{}}
	}}
}}
",
		lifetime_min = literal(system.lifetime[0]),
		lifetime_max = literal(system.lifetime[1]),
		decay_steps = literal(DECAY_STEPS),
	)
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
