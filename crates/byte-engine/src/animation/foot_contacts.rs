//! Baking the frames where a clip's feet land into clip events.
//!
//! The [animation reference](/docs/reference/animation#foot-contacts) specifies the detection.

use resource_management::{
	BakeContext, PostProcess, ResourceId,
	asset::handler::LoadErrors,
	r#async::BoxedFuture,
	resources::geometry::{
		animation::{Animation, ClipEvent},
		skeleton::{LocalTransform, SkeletonNode},
	},
};

use super::skeletal::sample_tracks;

/// The frame rate a clip without an authored one is sampled at.
const FALLBACK_FRAME_RATE: f32 = 30.0;

/// The `FootContacts` struct lets an application derive foot-landing events for every animation clip it bakes, instead
/// of authoring each clip's landing frames by hand.
///
/// Install it in the application's baking configuration with
/// [`AssetManager::add_post_process`](resource_management::asset::manager::AssetManager::add_post_process). The
/// landings then fire as [events](crate::animation::event) and serve as sync points for graph routes.
#[derive(Clone, Debug)]
pub struct FootContacts {
	feet: Vec<Foot>,
	/// How far above its lowest point a foot may be and still touch the ground, in object-space units.
	height: f32,
	/// How fast a foot may move and still be planted, in object-space units per second.
	speed: f32,
	/// How much looser the thresholds are for a planted foot to stay planted than for a foot to land.
	release: f32,
	/// How many frames in a row a foot must touch the ground for its first one to count as a landing.
	min_frames: u32,
}

/// The `Foot` struct names one foot a [`FootContacts`] post-process looks for: the bone that carries it and the event
/// its landings fire.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Foot {
	pub bone: String,
	pub event: String,
}

impl FootContacts {
	/// Creates the post-process for `feet`, each a bone name and the event name its landings get, such as
	/// `("LeftFoot", "foot.left")`, with the reference's default thresholds.
	pub fn new<B: Into<String>, E: Into<String>>(feet: impl IntoIterator<Item = (B, E)>) -> Self {
		Self {
			feet: feet
				.into_iter()
				.map(|(bone, event)| Foot {
					bone: bone.into(),
					event: event.into(),
				})
				.collect(),
			height: 0.03,
			speed: 0.9,
			release: 1.5,
			min_frames: 1,
		}
	}

	/// Sets how far above its lowest point a foot may be, and how fast it may move, while it touches the ground.
	pub fn with_thresholds(mut self, height: f32, speed: f32) -> Self {
		self.height = height;
		self.speed = speed;
		self
	}

	/// Sets how much looser the thresholds are for a planted foot to stay planted, as a factor of at least 1, so a foot
	/// that slides or lifts a little while planted doesn't land again.
	pub fn with_release(mut self, release: f32) -> Self {
		self.release = release.max(1.0);
		self
	}

	/// Sets how many frames in a row a foot must touch the ground for its first one to count as a landing.
	pub fn with_min_frames(mut self, min_frames: u32) -> Self {
		self.min_frames = min_frames;
		self
	}
}

impl PostProcess for FootContacts {
	type Model = Animation;

	fn identity(&self) -> u64 {
		use std::hash::{Hash as _, Hasher as _};

		// Bump the seed whenever the detection itself changes, so every clip bakes again.
		let mut hasher = utils::hash::FxHasher::with_seed(0x66_6f_6f_74_01);
		self.feet.hash(&mut hasher);
		self.height.to_bits().hash(&mut hasher);
		self.speed.to_bits().hash(&mut hasher);
		self.release.to_bits().hash(&mut hasher);
		self.min_frames.hash(&mut hasher);
		hasher.finish()
	}

	fn process<'a, 'c: 'a>(
		&'a self,
		context: &'a BakeContext<'c>,
		id: ResourceId<'a>,
		model: &'a mut Animation,
	) -> BoxedFuture<'a, Result<(), LoadErrors>> {
		Box::pin(self.bake_events(context, id, model))
	}
}

impl FootContacts {
	/// Reads the clip's skeleton, finds where each configured foot lands, and adds one event per landing to `model`.
	async fn bake_events(
		&self,
		context: &BakeContext<'_>,
		id: ResourceId<'_>,
		model: &mut Animation,
	) -> Result<(), LoadErrors> {
		// The clip stores its skeleton's ID only. Reading it here records the skeleton as an input of the clip's bake.
		let skeleton = context.model(&model.skeleton).await.inspect_err(|_| {
			context.error(format_args!(
				"Foot contacts could not be found for clip '{}'. The most likely cause is that its skeleton '{}' isn't stored. Bake the clip's source file again.",
				id.as_ref(),
				model.skeleton
			));
		})?;
		let feet: Vec<(usize, &Foot)> = self
			.feet
			.iter()
			.filter_map(|foot| {
				let bone = skeleton
					.nodes
					.iter()
					.position(|node| node.name.as_deref() == Some(foot.bone.as_str()));
				if bone.is_none() {
					context.debug(format_args!(
						"Clip '{}' gets no '{}' events: its skeleton has no bone '{}'.",
						id.as_ref(),
						foot.event,
						foot.bone
					));
				}
				Some((bone?, foot))
			})
			.collect();
		if feet.is_empty() {
			return Ok(());
		}

		let frame_rate = model.frame_rate.unwrap_or(FALLBACK_FRAME_RATE);
		let bones: Vec<usize> = feet.iter().map(|&(bone, _)| bone).collect();
		let positions = foot_positions(&skeleton.nodes, model, frame_rate, &bones);
		let frames = positions.len() / bones.len();

		let first_baked = model.events.len();
		for (index, (_, foot)) in feet.iter().enumerate() {
			// One foot's positions are every `bones.len()`th entry, starting at its index.
			let track = |frame: usize| positions[frame * bones.len() + index];
			let thresholds = Thresholds {
				height: self.height,
				speed: self.speed,
				release: self.release,
				min_frames: self.min_frames,
			};
			landings(track, frames, frame_rate, thresholds, |frame| {
				model.events.push(ClipEvent {
					name: foot.event.clone(),
					time: (frame as f32 / frame_rate).min(model.duration),
				});
			});
		}
		context.debug(format_args!(
			"Clip '{}' got {} foot landing events.",
			id.as_ref(),
			model.events.len() - first_baked
		));
		// A stable sort keeps authored events ahead of baked ones at the same time, and each foot's landings in order.
		model.events.sort_by(|left, right| left.time.total_cmp(&right.time));
		Ok(())
	}
}

/// Samples the clip at every frame and returns the object-space position of each of `bones` at each, frame by frame:
/// the positions of frame `f` are at `f * bones.len()..`.
fn foot_positions(nodes: &[SkeletonNode], model: &Animation, frame_rate: f32, bones: &[usize]) -> Vec<[f32; 3]> {
	// A small tolerance keeps the last frame of a clip whose duration is a whole number of frames.
	let frames = (model.duration * frame_rate + 1e-3).floor() as usize + 1;
	let mut positions = Vec::with_capacity(frames * bones.len());
	// Both buffers are reused across frames, so sampling allocates once per clip.
	let mut local = Vec::with_capacity(nodes.len());
	let mut object = Vec::with_capacity(nodes.len());
	for frame in 0..frames {
		let time = (frame as f32 / frame_rate).min(model.duration);
		sample_tracks(nodes, &model.tracks, time, &mut local);
		object_space_pose(nodes, &local, &mut object);
		positions.extend(bones.iter().map(|&bone| object[bone].translation.to_array()));
	}
	positions
}

/// Composes each node of the local pose `local` with its ancestors into `output`. Skeletons list parents before their
/// children, so each parent is already composed when its child is.
fn object_space_pose(nodes: &[SkeletonNode], local: &[LocalTransform], output: &mut Vec<LocalTransform>) {
	output.clear();
	for (node, &transform) in nodes.iter().zip(local) {
		let composed = match node.parent {
			Some(parent) => output[parent as usize].compose(transform),
			None => transform,
		};
		output.push(composed);
	}
}

/// Calls `land` with each frame where a foot lands, in order, given its position at each of `frames` frames through
/// `position`.
///
/// A foot comes into contact at a frame where it is at most `thresholds.height` above its lowest point over the frames
/// and moves at most `thresholds.speed`. It stays in contact until both thresholds, scaled by `thresholds.release`, no
/// longer hold, so a planted foot that slides or lifts a little doesn't land twice. A landing is the frame where a foot
/// comes into contact, when the contact lasts at least `thresholds.min_frames` frames. A foot in contact at the first
/// frame doesn't land there.
fn landings(
	position: impl Fn(usize) -> [f32; 3],
	frames: usize,
	frame_rate: f32,
	thresholds: Thresholds,
	mut land: impl FnMut(usize),
) {
	let ground = (0..frames).map(|frame| position(frame)[1]).fold(f32::INFINITY, f32::min);
	// Whether the foot is within the thresholds scaled by `scale` at `frame`.
	let within = |frame: usize, scale: f32| {
		if position(frame)[1] - ground > thresholds.height * scale {
			return false;
		}
		// A central difference, or a one-sided one at either end.
		let (before, after) = (frame.saturating_sub(1), (frame + 1).min(frames - 1));
		if before == after {
			return true;
		}
		let [ax, ay, az] = position(before);
		let [bx, by, bz] = position(after);
		let distance = ((bx - ax).powi(2) + (by - ay).powi(2) + (bz - az).powi(2)).sqrt();
		distance * frame_rate / (after - before) as f32 <= thresholds.speed * scale
	};
	let min_frames = thresholds.min_frames.max(1) as usize;
	let mut planted = frames > 0 && within(0, 1.0);
	// The frame the foot came into contact at, while its contact is still shorter than `min_frames`.
	let mut pending: Option<usize> = None;
	let mut length = 0;
	for frame in 1..frames {
		if planted {
			planted = within(frame, thresholds.release);
		} else if within(frame, 1.0) {
			planted = true;
			pending = Some(frame);
			length = 0;
		}
		if !planted {
			pending = None;
			continue;
		}
		length += 1;
		if let Some(start) = pending
			&& length >= min_frames
		{
			land(start);
			pending = None;
		}
	}
}

/// The `Thresholds` struct carries a [`FootContacts`]'s detection settings to [`landings`].
#[derive(Clone, Copy, Debug)]
struct Thresholds {
	height: f32,
	speed: f32,
	release: f32,
	min_frames: u32,
}

#[cfg(test)]
mod tests {
	use super::*;

	/// Returns positions for a foot that is in the air at `airborne` frames and planted at the origin otherwise.
	fn track(frames: usize, airborne: impl Fn(usize) -> bool) -> impl Fn(usize) -> [f32; 3] {
		let airborne: Vec<bool> = (0..frames).map(airborne).collect();
		// An airborne foot sits high and moves fast, so neither threshold holds.
		move |frame| {
			if airborne[frame] {
				[frame as f32, 0.5, 0.0]
			} else {
				[0.0, 0.0, 0.0]
			}
		}
	}

	fn collect(position: impl Fn(usize) -> [f32; 3], frames: usize, min_frames: u32) -> Vec<usize> {
		collect_releasing(position, frames, min_frames, 1.0)
	}

	fn collect_releasing(position: impl Fn(usize) -> [f32; 3], frames: usize, min_frames: u32, release: f32) -> Vec<usize> {
		let thresholds = Thresholds {
			height: 0.05,
			speed: 0.5,
			release,
			min_frames,
		};
		let mut frames_landed = Vec::new();
		landings(position, frames, 30.0, thresholds, |frame| frames_landed.push(frame));
		frames_landed
	}

	#[test]
	fn a_foot_lands_at_the_first_frame_it_is_low_and_still_after_being_in_the_air() {
		// In the air for frames 0–9, planted from 10 to 19, in the air from 20, planted again from 26.
		let position = track(30, |frame| frame < 10 || (20..26).contains(&frame));

		// Frame 10's backward neighbour is still in the air, so the central difference keeps it moving.
		assert_eq!(collect(position, 30, 3), [11, 27]);
	}

	#[test]
	fn a_clip_that_starts_with_the_foot_planted_has_no_landing_at_its_start() {
		let position = track(20, |frame| (8..12).contains(&frame));

		assert_eq!(collect(position, 20, 3), [13]);
	}

	#[test]
	fn a_contact_shorter_than_the_minimum_is_no_landing() {
		// Planted for frames 10–12 only: the central difference leaves frame 11 alone in contact.
		let position = track(30, |frame| !(10..13).contains(&frame));

		assert!(collect(&position, 30, 3).is_empty());
		assert_eq!(collect(&position, 30, 1), [11]);
	}

	#[test]
	fn a_planted_foot_that_lifts_a_little_lands_once_with_a_loose_release() {
		// Planted from frame 10, lifting 6 cm at frame 15: above the height threshold, and moving 0.9 units per second
		// at frames 14 and 16 by the central difference.
		let airborne = track(30, |frame| frame < 10);
		let position = |frame: usize| if frame == 15 { [0.0, 0.06, 0.0] } else { airborne(frame) };

		assert_eq!(
			collect_releasing(position, 30, 1, 1.0),
			[11, 17],
			"a strict release lands again after the lift"
		);
		assert_eq!(
			collect_releasing(position, 30, 1, 2.0),
			[11],
			"a loose release keeps the foot planted"
		);
	}

	#[test]
	fn a_foot_that_never_lands_gets_no_events() {
		let position = track(30, |_| true);

		assert!(collect(position, 30, 1).is_empty());
	}
}
