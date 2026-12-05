//! CPU mirrors of the particle shaders' data. Field order and sizes match `ParticleFrame` in
//! `assets/rendering/particles/prepare.besl` and in the kernels resource management generates from `.particles`
//! assets.

use ghi::pod::{Mat4f, Mat4x3f, Vec3f, Vec4f};

/// How many emitters of one system can be alive, or have particles in flight, at once.
pub(crate) const MAX_EMITTERS: usize = 256;

/// The `ShaderSpawn` struct names the emitter that owns a run of this frame's new particles.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct ShaderSpawn {
	/// The index of the run's first particle among this frame's new particles.
	pub(crate) first: u32,
	/// The emitter slot the run spawns from.
	pub(crate) emitter: u32,
}

/// The `ParticleFrameData` struct is everything one system's kernels need from the CPU for one frame.
#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct ParticleFrameData {
	pub(crate) delta_time: f32,
	/// Varies every frame so new particles get new random values.
	pub(crate) seed: u32,
	/// How many particles the emitters ask for this frame. The GPU spawns fewer when the buffer is nearly full.
	pub(crate) spawn_total: u32,
	/// How many entries of `spawns` are used.
	pub(crate) spawn_count: u32,
	/// The buffer half and draw record this frame writes. The previous frame wrote the other one.
	pub(crate) side: u32,
	/// `1` when the other half holds nothing usable, such as on the first frame or after an idle stretch.
	pub(crate) reset: u32,
	/// How many particles fit in one half of the particle buffer.
	pub(crate) capacity: u32,
	pub(crate) padding: u32,
	pub(crate) spawns: [ShaderSpawn; MAX_EMITTERS],
	/// Each emitter slot's transform.
	pub(crate) emitters: [Mat4x3f; MAX_EMITTERS],
	/// Takes a world position to the collision view's pixel coordinate and reverse-Z depth, before the division by w.
	pub(crate) world_to_pixel: Mat4f,
	/// Takes a pixel coordinate and reverse-Z depth of the collision view back to a world position, before the
	/// division by w.
	pub(crate) pixel_to_world: Mat4f,
	/// The collision view's eye in `xyz`, and in `w` `1` when the simulation can read that view's depth this frame,
	/// `0` when particles must not collide.
	pub(crate) camera_position: Vec4f,
}

/// The `ShaderParticle` struct sizes one particle in the GPU-only particle buffer; the CPU never reads it.
///
/// `packed` holds the emitter slot in its low 8 bits, a random byte that stays with the particle in the next 8, and the
/// life lost per second, in 1/1024 steps, in its high 16 bits.
#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct ShaderParticle {
	pub(crate) position: Vec3f,
	pub(crate) life: f32,
	pub(crate) velocity: Vec3f,
	pub(crate) packed: u32,
}

/// The `ParticlePushConstants` struct places one camera's particle draw.
#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct ParticlePushConstants {
	pub(crate) view_projection: Mat4f,
	pub(crate) camera_position: Vec3f,
	/// The camera exposure as a linear factor.
	pub(crate) exposure: f32,
	/// The direction toward the sun in `xyz`, for lit particles.
	pub(crate) sun_direction: Vec4f,
	/// The sun's RGB illuminance in lux in `xyz`, or zero without a sun.
	pub(crate) sun_illuminance: Vec4f,
}

const _: () = assert!(std::mem::offset_of!(ParticleFrameData, spawns) == 32);
const _: () = assert!(std::mem::offset_of!(ParticleFrameData, emitters) == 32 + 8 * MAX_EMITTERS);
const _: () = assert!(size_of::<ShaderParticle>() == 32);
const _: () = assert!(std::mem::offset_of!(ParticleFrameData, world_to_pixel) == 32 + 8 * MAX_EMITTERS + 48 * MAX_EMITTERS);
const _: () = assert!(size_of::<ParticlePushConstants>() == 112);
