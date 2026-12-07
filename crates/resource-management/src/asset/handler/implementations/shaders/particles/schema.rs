//! The authored form of a `.particles` asset.
//!
//! A system is a list of data modules: initialize modules place and launch new particles, update modules change
//! them every frame, and the render section chooses a shape and a color over life. The generator turns the modules
//! into one simulation kernel and one draw pipeline, so a system pays only for the modules it lists.

/// The most particles one system can keep alive.
pub(crate) const MAX_CAPACITY: u32 = 1 << 20;
/// The shortest particle life, in seconds. Shorter lives would age faster than 16 bits of aging rate hold.
const SHORTEST_LIFETIME: f32 = 0.016;
/// The longest particle life, in seconds. Longer lives would round their aging rate to zero.
const LONGEST_LIFETIME: f32 = 1024.0;

/// The `ParticleSystemSource` struct is a `.particles` file as authored.
#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct ParticleSystemSource {
	/// Lets editors find the schema; baking ignores it.
	#[serde(rename = "$schema", default)]
	_schema: serde::de::IgnoredAny,
	pub(crate) capacity: u32,
	/// The shortest and longest life of a particle, in seconds.
	pub(crate) lifetime: [f32; 2],
	#[serde(default)]
	pub(crate) spawn: SpawnSource,
	#[serde(default)]
	pub(crate) initialize: Vec<InitializeModule>,
	#[serde(default)]
	pub(crate) update: Vec<UpdateModule>,
	pub(crate) render: RenderSource,
}

/// The `SpawnSource` struct sets how much an emitter spawns when it does not choose for itself.
#[derive(Default, serde::Deserialize)]
#[serde(default, deny_unknown_fields)]
pub(crate) struct SpawnSource {
	/// Particles per second.
	pub(crate) rate: f32,
	/// Particles spawned once, when an emitter is published.
	pub(crate) burst: u32,
}

/// The `InitializeModule` enum is one step that places or launches a new particle in its emitter's space.
///
/// Modules run in the listed order and add up: two velocity modules add their velocities.
#[derive(serde::Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
pub(crate) enum InitializeModule {
	/// Starts particles at a uniformly random point inside a sphere around the emitter.
	Sphere { radius: f32 },
	/// Starts particles at a uniformly random point inside a box centered on the emitter, such as a rain cloud.
	Box {
		/// The box's width, height, and depth along the emitter's local axes, in meters.
		size: [f32; 3],
	},
	/// Launches particles in a uniformly random direction inside a cone around the emitter's local `+Z` axis.
	Cone {
		/// The cone's half angle, in radians.
		angle: f32,
		/// The slowest and fastest launch speed, in meters per second.
		speed: [f32; 2],
	},
}

/// The `UpdateModule` enum is one step that changes every live particle each frame.
#[derive(serde::Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
pub(crate) enum UpdateModule {
	/// Accelerates particles by a world-space vector in meters per second squared, such as gravity or wind.
	Acceleration { value: [f32; 3] },
	/// Slows particles by `coefficient`, the fraction of speed they lose per second at low speed.
	Drag { coefficient: f32 },
	/// Bounces particles off the surfaces the first view sees, through that view's depth, such as debris landing on a
	/// floor.
	Collide {
		/// The fraction of speed into a surface a particle keeps as it bounces off, from 0 to 1.
		restitution: f32,
		/// The fraction of speed along a surface a particle loses at each contact, from 0 to 1.
		friction: f32,
		/// How far behind a visible surface, in meters, a particle still counts as touching it.
		thickness: f32,
	},
}

/// The `RenderSource` struct sets how a particle looks.
#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct RenderSource {
	pub(crate) shape: Shape,
	pub(crate) shading: Shading,
	/// A flipbook whose frames animate each particle's sprite, or `None` for the shape's analytic coverage.
	#[serde(default)]
	pub(crate) flipbook: Option<FlipbookPlayback>,
}

/// The `FlipbookPlayback` struct chooses which flipbook a particle shows and how its frames advance over the particle's
/// life.
#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct FlipbookPlayback {
	/// The asset ID of the flipbook: a `.flipbook`, `.mov`, or `.mp4` file.
	pub(crate) asset: String,
	#[serde(default)]
	pub(crate) playback: Playback,
	/// With [`Playback::Rate`], starts each particle at one of 256 evenly spaced points in the flipbook.
	#[serde(default)]
	pub(crate) random_start: bool,
	/// Cross-fades from each frame to the next instead of switching at once.
	#[serde(default = "default_blend")]
	pub(crate) blend: bool,
	/// How much a frame's alpha hides what is behind the particle, from 0, which only adds light, to 1.
	#[serde(default)]
	pub(crate) opacity: f32,
}

fn default_blend() -> bool {
	true
}

/// The `Playback` enum chooses what drives a particle's flipbook frame.
#[derive(serde::Deserialize, Default, Clone, Copy, PartialEq, Eq, Debug)]
#[serde(rename_all = "snake_case")]
pub(crate) enum Playback {
	/// Plays the whole flipbook once over the particle's life.
	#[default]
	Life,
	/// Plays at the flipbook's frame rate and loops.
	Rate,
}

/// The `Shading` enum chooses where a particle's color comes from: light it emits, which glows over the scene, or
/// light it reflects, which lets particles such as debris look solid.
#[derive(serde::Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
pub(crate) enum Shading {
	/// Adds light to the scene without hiding it.
	Emissive {
		/// The light a particle emits over its life, as stops interpolated linearly by age.
		color: Vec<ColorStop>,
		/// How much closer to the camera, in meters, the particle is when the scene's depth hides it, so a sprite
		/// sitting on a surface isn't cut where it meets it.
		#[serde(default)]
		depth_offset: f32,
		/// The distance, in meters, over which the particle fades out as the scene surface behind it comes nearer.
		/// Zero hides it at once.
		#[serde(default)]
		softness: f32,
	},
	/// Opaque on both faces, lit by the scene's sun and environment.
	Lit {
		/// The fraction of red, green, and blue light the particle reflects.
		albedo: [f32; 3],
	},
}

/// The `Shape` enum chooses the quad each particle draws as.
#[derive(serde::Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
pub(crate) enum Shape {
	/// A streak along the particle's velocity, for fast particles such as sparks.
	Streak {
		/// The streak's width, in meters.
		width: f32,
		/// How many seconds of travel the streak shows behind the particle.
		stretch: f32,
	},
	/// A round sprite of `size` meters across.
	Billboard { size: f32 },
	/// A square that tumbles about a random axis, for solid fragments such as debris. Each chip keeps its own size,
	/// axis, and tumble rate for its whole life.
	Chip {
		/// The smallest and largest edge, in meters.
		size: [f32; 2],
		/// The slowest and fastest tumble, in radians per second.
		spin: [f32; 2],
		/// The fraction of its life over which a chip shrinks to nothing before it dies, so it never pops out.
		shrink: f32,
	},
}

/// The `ColorStop` struct is the emitted light at one point of a particle's life.
#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct ColorStop {
	/// The fraction of its life the particle has lived, from `0` at birth to `1` at death.
	pub(crate) age: f32,
	/// Linear sRGB luminance in nits. Particles add this light to the scene.
	pub(crate) radiance: [f32; 3],
}

impl ParticleSystemSource {
	/// Rejects values the kernels cannot run, returning a message that names the field.
	pub(crate) fn validate(&self) -> Result<(), String> {
		if self.capacity == 0 || self.capacity > MAX_CAPACITY {
			return Err(format!(
				"`capacity` must be between 1 and {MAX_CAPACITY}, but it is {}.",
				self.capacity
			));
		}
		let [shortest, longest] = self.lifetime;
		if !(SHORTEST_LIFETIME..=LONGEST_LIFETIME).contains(&shortest) || !(shortest..=LONGEST_LIFETIME).contains(&longest) {
			return Err(format!(
				"`lifetime` must be two increasing values between {SHORTEST_LIFETIME} and {LONGEST_LIFETIME} seconds."
			));
		}
		non_negative("`spawn.rate`", self.spawn.rate)?;
		for module in &self.initialize {
			match module {
				InitializeModule::Sphere { radius } => non_negative("sphere `radius`", *radius)?,
				InitializeModule::Box { size } => size.iter().try_for_each(|&side| non_negative("box `size`", side))?,
				InitializeModule::Cone { angle, speed } => {
					if !(0.0..=std::f32::consts::PI).contains(angle) {
						return Err("cone `angle` must be between 0 and π radians.".to_string());
					}
					speed.iter().try_for_each(|&value| non_negative("cone `speed`", value))?;
					if speed[0] > speed[1] {
						return Err("cone `speed` must list its smaller value first.".to_string());
					}
				}
			}
		}
		for module in &self.update {
			match module {
				UpdateModule::Acceleration { value } => {
					if !value.iter().all(|component| component.is_finite()) {
						return Err("acceleration `value` must be finite.".to_string());
					}
				}
				UpdateModule::Drag { coefficient } => non_negative("drag `coefficient`", *coefficient)?,
				UpdateModule::Collide {
					restitution,
					friction,
					thickness,
				} => {
					fraction("collide `restitution`", *restitution)?;
					fraction("collide `friction`", *friction)?;
					positive("collide `thickness`", *thickness)?;
				}
			}
		}
		match self.render.shape {
			Shape::Streak { width, stretch } => {
				positive("streak `width`", width)?;
				non_negative("streak `stretch`", stretch)?;
			}
			Shape::Billboard { size } => positive("billboard `size`", size)?,
			Shape::Chip { size, spin, shrink } => {
				size.iter().try_for_each(|&edge| positive("chip `size`", edge))?;
				increasing("chip `size`", size)?;
				spin.iter().try_for_each(|&rate| non_negative("chip `spin`", rate))?;
				increasing("chip `spin`", spin)?;
				fraction("chip `shrink`", shrink)?;
			}
		}
		match (&self.render.shape, &self.render.shading) {
			(
				Shape::Streak { .. } | Shape::Billboard { .. },
				Shading::Emissive {
					color,
					depth_offset,
					softness,
				},
			) => {
				non_negative("emissive `depth_offset`", *depth_offset)?;
				non_negative("emissive `softness`", *softness)?;
				validate_color(color)
			}
			(Shape::Chip { .. }, Shading::Lit { albedo }) => albedo.iter().try_for_each(|&part| fraction("lit `albedo`", part)),
			(Shape::Chip { .. }, Shading::Emissive { .. }) => {
				Err("a `chip` shape needs `lit` shading, because chips are opaque.".to_string())
			}
			(Shape::Streak { .. } | Shape::Billboard { .. }, Shading::Lit { .. }) => {
				Err("`lit` shading needs the `chip` shape, because streaks and billboards fade at their edges.".to_string())
			}
		}?;
		if let Some(flipbook) = &self.render.flipbook {
			if !matches!((&self.render.shape, &self.render.shading), (Shape::Billboard { .. }, Shading::Emissive { .. })) {
				return Err("`render.flipbook` needs the `billboard` shape and `emissive` shading.".to_string());
			}
			if flipbook.asset.is_empty() {
				return Err("`render.flipbook.asset` must name a flipbook.".to_string());
			}
			fraction("flipbook `opacity`", flipbook.opacity)?;
		}
		Ok(())
	}

	/// Whether any update module bounces particles off the scene's depth, so the simulation reads it.
	pub(crate) fn collides(&self) -> bool {
		self.update
			.iter()
			.any(|module| matches!(module, UpdateModule::Collide { .. }))
	}
}

/// Rejects emissive color stops that are empty, out of order, or negative.
fn validate_color(stops: &[ColorStop]) -> Result<(), String> {
	if stops.is_empty() {
		return Err("`render.shading.color` needs at least one stop.".to_string());
	}
	let mut previous_age = f32::NEG_INFINITY;
	for stop in stops {
		if !(0.0..=1.0).contains(&stop.age) || stop.age <= previous_age {
			return Err("`render.shading.color` stop ages must increase strictly from 0 to 1.".to_string());
		}
		previous_age = stop.age;
		for component in stop.radiance {
			non_negative("color stop `radiance`", component)?;
		}
	}
	Ok(())
}

fn non_negative(name: &str, value: f32) -> Result<(), String> {
	if value.is_finite() && value >= 0.0 {
		Ok(())
	} else {
		Err(format!("{name} must be a finite value of at least zero."))
	}
}

fn positive(name: &str, value: f32) -> Result<(), String> {
	if value.is_finite() && value > 0.0 {
		Ok(())
	} else {
		Err(format!("{name} must be a finite value above zero."))
	}
}

fn fraction(name: &str, value: f32) -> Result<(), String> {
	if (0.0..=1.0).contains(&value) {
		Ok(())
	} else {
		Err(format!("{name} must be between 0 and 1."))
	}
}

fn increasing(name: &str, [low, high]: [f32; 2]) -> Result<(), String> {
	if low <= high {
		Ok(())
	} else {
		Err(format!("{name} must list its smaller value first."))
	}
}
