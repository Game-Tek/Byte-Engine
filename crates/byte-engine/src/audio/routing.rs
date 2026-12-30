//! Audio routing on the main thread: which channel each playback joins, whether it's positioned, and where it is in
//! its scene's microphone space, handed to the audio worker as commands.
//!
//! Deciding "spawned with a transform this tick" needs every message of the tick and the shown transforms, which only
//! the main thread has, so the worker never reads world routes. The worker answers with the voices that finished.

use std::borrow::Cow;

use math::{Orientation, Point, Vector};
use smallvec::SmallVec;
use utils::{
	StableVec, StableVecHandle,
	hash::{HashMap, HashSet},
};

use crate::{
	audio::{
		channel::{AudioChannel, CHANNEL_CAPACITY, MASTER, MASTER_CHANNEL},
		graph::{AudioGraphAsset, AudioGraphFactory, CompiledAudioGraph},
		microphone::Microphone,
		output::AudioOutput,
		sample_loader::AudioLoadSource,
		sound_volume::SoundVolume,
		spatial::{Front, Placement},
		speaker::Speaker,
		voice::{VOICE_CAPACITY, Voice},
	},
	configuration::constants::right,
	core::{
		factory::CreateMessage,
		handle::Handle,
		messaging::{
			listener::{DefaultListener, Listener},
			message::DeleteMessage,
			message_bus::MessageScope,
		},
	},
	rendering::scene::shown_transforms::ShownTransforms,
	simulation::space::transform::Transform,
};

/// How many commands can wait for the audio worker before the router waits for it; a tick sends at most one start
/// and one placement per voice, plus volumes and stops.
const COMMAND_CAPACITY: usize = VOICE_CAPACITY * 8;

/// The `AudioCommand` enum is one instruction from the router to the audio worker, in the order the router decided
/// them.
#[derive(Debug)]
pub(crate) enum AudioCommand {
	/// Starts `voice` with `source` on channel index `channel`, heard from `placement`.
	Play {
		voice: Voice,
		source: AudioLoadSource,
		channel: u8,
		placement: Placement,
	},
	Stop(Voice),
	/// Moves a positioned voice: to a position in its microphone's space, or silent when its scene has none.
	Place {
		voice: Voice,
		placement: Placement,
	},
	ChannelVolume {
		channel: u8,
		volume: f32,
	},
	/// Plays on the output device with this identifier, or follows the system default output when `None`.
	OutputDevice(Option<String>),
	/// Pauses or resumes audio mixing so world-time pauses freeze playback without underruns.
	SetPaused(bool),
}

/// The `AudioWorkerLink` struct is the audio worker's end of its routes to the router: commands in, finished voices
/// out.
pub(crate) struct AudioWorkerLink {
	pub(crate) commands: kanal::Receiver<AudioCommand>,
	pub(crate) finished: kanal::Sender<Voice>,
}

/// The `Ear` enum is where a scene's microphone listens from this tick.
#[derive(Clone, Copy)]
enum Ear {
	/// The scene has no microphone, so its positioned playbacks are silent.
	Deaf,
	/// A microphone at `position`, with the inverse of its orientation to bring directions into its space, and its
	/// front. One without a transform listens from the world origin, facing +Z.
	At {
		inverse: Orientation,
		position: Point,
		front: Front,
	},
}

impl Ear {
	/// Returns where a point source at `emitter` is heard from.
	fn hears(self, emitter: Point) -> Placement {
		match self {
			Self::Deaf => Placement::Silent,
			Self::At {
				inverse,
				position,
				front,
			} => Placement::at(inverse.rotate_vector(emitter - position).to_array(), front),
		}
	}

	/// Returns how a cuboid sound volume, the cube of 1 m edges that `transform` centers, scales, and turns, is
	/// heard: at full gain inside, fading linearly to silence `volume`'s fade distance past its surface, its left
	/// channel arriving from its own −X side.
	fn hears_volume(self, transform: &Transform, volume: SoundVolume) -> Placement {
		let Self::At { inverse, position, .. } = self else {
			// Silent, but around, so the playback keeps both of its channels for when a microphone appears.
			return Placement::Around {
				gain: 0.0,
				left: [-1.0, 0.0],
			};
		};
		let orientation = transform.get_orientation();
		// The microphone in the cuboid's own axes, where its faces are half its scale from the center on each axis.
		let local = orientation
			.inverse()
			.rotate_vector(position - transform.get_position())
			.to_array();
		let half = (transform.scale() * 0.5).to_array();
		let outside = std::array::from_fn::<f32, 3, _>(|axis| (local[axis].abs() - half[axis]).max(0.0));
		let distance = <Vector>::from_array(outside).length();
		// Linear from 1 at the surface to 0 at the fade distance; a zero fade cuts the sound at the surface.
		let gain = if !distance.is_finite() {
			0.0
		} else if distance == 0.0 {
			1.0
		} else if !volume.fade.is_finite() || volume.fade <= 0.0 {
			0.0
		} else {
			(1.0 - distance / volume.fade).clamp(0.0, 1.0)
		};
		let [x, _, z] = inverse
			.rotate_vector(orientation.rotate_vector(-<Vector>::from(right())))
			.to_array();
		let horizontal = x.hypot(z);
		// A side axis along the microphone's vertical axis is heard to its left and right.
		let left = if !horizontal.is_finite() || horizontal < 1e-4 {
			[-1.0, 0.0]
		} else {
			[x / horizontal, z / horizontal]
		};
		Placement::Around { gain, left }
	}
}

/// The `SceneAudio` struct follows one scene's playbacks, microphones, and deletions.
struct SceneAudio {
	graphs: DefaultListener<CreateMessage<CompiledAudioGraph>>,
	assets: DefaultListener<CreateMessage<AudioGraphAsset>>,
	microphones: DefaultListener<CreateMessage<Microphone>>,
	volumes: DefaultListener<CreateMessage<SoundVolume>>,
	speaker_creations: DefaultListener<CreateMessage<Speaker>>,
	deletions: DefaultListener<DeleteMessage>,
	/// The newest microphone's handle and settings.
	microphone: Option<(Handle, Microphone)>,
	/// Where the microphone listens from, worked out once per tick.
	ear: Ear,
	/// The sound volumes published under live handles, which playbacks spawned under them fill.
	sound_volumes: HashMap<Handle, SoundVolume>,
	/// The live handles that hold a speaker, which playbacks can play through.
	speakers: HashSet<Handle>,
}

impl SceneAudio {
	fn new(scope: &MessageScope) -> Self {
		Self {
			graphs: AudioGraphFactory::from_factory(scope.factory()).listener(),
			assets: scope.factory::<AudioGraphAsset>().listener(),
			microphones: scope.factory::<Microphone>().listener(),
			volumes: scope.factory::<SoundVolume>().listener(),
			speaker_creations: scope.factory::<Speaker>().listener(),
			deletions: scope.channel::<DeleteMessage>().listener(),
			microphone: None,
			ear: Ear::Deaf,
			sound_volumes: HashMap::default(),
			speakers: HashSet::default(),
		}
	}

	/// Works out where the scene's microphone listens from this tick.
	fn listen(&mut self, transforms: &ShownTransforms) {
		self.ear = match self.microphone {
			None => Ear::Deaf,
			Some((handle, microphone)) => {
				let (inverse, position) = transforms
					.get(handle)
					.map_or((Orientation::default(), Point::origin()), |pose| {
						(pose.get_orientation().inverse(), pose.get_position())
					});
				Ear::At {
					inverse,
					position,
					front: microphone.front,
				}
			}
		};
	}
}

/// The `Playback` struct is what the router remembers of one playback it started.
struct Playback {
	voice: Voice,
	handle: Handle,
	/// The handle whose transform the playback is heard from: its speaker's, or its own.
	emitter: Handle,
	scene: usize,
	/// The placement last sent, for a positioned playback, so one at rest sends nothing.
	positioned: Option<Placement>,
	/// The region a sound volume fills, or `None` for a point source.
	volume: Option<SoundVolume>,
}

/// The `ChannelRoute` struct is what the router knows of one channel name.
struct ChannelRoute {
	/// The channel's index, or `None` past the channel limit, whose playbacks play on `master`.
	index: Option<u8>,
	/// The volume last sent.
	volume: f32,
}

/// The `AudioRouter` struct decides, once per tick, what each new playback joins and where every positioned playback
/// is heard from, so the audio worker mixes without reading the world.
///
/// The application creates it in `setup_default_audio`, gives it every scene `create_scene` adds, and steps it after
/// the tick's transforms are adopted.
pub(crate) struct AudioRouter {
	scenes: SmallVec<[SceneAudio; 2]>,
	channels: DefaultListener<CreateMessage<AudioChannel>>,
	outputs: DefaultListener<CreateMessage<AudioOutput>>,
	/// Every channel name used so far; `master` is index 0.
	channel_routes: HashMap<Cow<'static, str>, ChannelRoute>,
	/// How many channel indices are handed out, `master`'s included.
	channel_count: u8,
	/// Live playbacks by voice slot: a slot's generation names each playback it held.
	playbacks: StableVec<Playback>,
	/// Each live playback's slot, by the handle it plays for.
	slots: HashMap<Handle, StableVecHandle>,
	commands: kanal::Sender<AudioCommand>,
	finished: kanal::Receiver<Voice>,
	/// Last pause state forwarded to the audio worker so redundant commands aren't sent.
	paused: bool,
}

impl AudioRouter {
	/// Creates a router that follows `world`'s playbacks and channels, and the worker's end of its routes.
	pub(crate) fn new(world: &MessageScope) -> (Self, AudioWorkerLink) {
		let (commands, command_receiver) = kanal::bounded(COMMAND_CAPACITY);
		// Every voice finishes at most once before its slot is handed out again, so this never fills.
		let (finished_sender, finished) = kanal::bounded(VOICE_CAPACITY);
		let mut channel_routes = HashMap::default();
		channel_routes.insert(
			Cow::Borrowed(MASTER),
			ChannelRoute {
				index: Some(MASTER_CHANNEL),
				volume: 1.0,
			},
		);
		let mut scenes = SmallVec::new();
		scenes.push(SceneAudio::new(world));
		(
			Self {
				scenes,
				channels: world.factory::<AudioChannel>().listener(),
				outputs: world.factory::<AudioOutput>().listener(),
				channel_routes,
				channel_count: 1,
				playbacks: StableVec::with_capacity(VOICE_CAPACITY),
				slots: HashMap::with_capacity_and_hasher(VOICE_CAPACITY, Default::default()),
				commands,
				finished,
				paused: false,
			},
			AudioWorkerLink {
				commands: command_receiver,
				finished: finished_sender,
			},
		)
	}

	/// Follows the playbacks, microphones, and deletions of another scene, such as one `create_scene` returned.
	pub(crate) fn follow(&mut self, scene: &MessageScope) {
		self.scenes.push(SceneAudio::new(scene));
	}

	/// Routes the tick's new playbacks, channel volumes, output device choices, and deletions, then places every
	/// positioned playback that moved.
	///
	/// Call it once per tick, after `transforms` adopted the tick's transforms, so a playback spawned with one is
	/// positioned.
	pub(crate) fn step(&mut self, transforms: &ShownTransforms) {
		self.collect_finished();

		while let Some(message) = self.channels.read() {
			let channel = message.into_data();
			let route = self.channel_route(Some(channel.name));
			// A republished volume that didn't change sends nothing.
			let changed = route.index.filter(|_| route.volume != channel.volume);
			route.volume = channel.volume;
			if let Some(index) = changed {
				let _ = self.commands.send(AudioCommand::ChannelVolume {
					channel: index,
					volume: channel.volume,
				});
			}
		}

		// Only the latest choice matters; the worker switches devices once.
		let mut output = None;
		while let Some(message) = self.outputs.read() {
			output = Some(message.into_data().device);
		}
		if let Some(device) = output {
			let _ = self.commands.send(AudioCommand::OutputDevice(device));
		}

		for scene in 0..self.scenes.len() {
			while let Some(message) = self.scenes[scene].microphones.read() {
				self.scenes[scene].microphone = Some((message.handle(), message.into_data()));
			}
			self.scenes[scene].listen(transforms);
			while let Some(message) = self.scenes[scene].volumes.read() {
				let handle = message.handle();
				self.scenes[scene].sound_volumes.insert(handle, message.into_data());
			}
			while let Some(message) = self.scenes[scene].speaker_creations.read() {
				self.scenes[scene].speakers.insert(message.handle());
			}
			while let Some(message) = self.scenes[scene].graphs.read() {
				let handle = message.handle();
				let mut graph = message.into_data();
				let channel = self.channel_route(graph.channel.take()).index.unwrap_or(MASTER_CHANNEL);
				let source = AudioLoadSource::Compiled(Box::new(graph));
				self.spawn(handle, None, scene, source, channel, transforms);
			}
			while let Some(message) = self.scenes[scene].assets.read() {
				let handle = message.handle();
				let asset = message.into_data();
				let channel = self.channel_route(asset.channel).index.unwrap_or(MASTER_CHANNEL);
				self.spawn(
					handle,
					asset.speaker,
					scene,
					AudioLoadSource::Asset(asset.id),
					channel,
					transforms,
				);
			}
			// Deletions come after spawns, so a playback spawned and deleted in one tick stops.
			while let Some(message) = self.scenes[scene].deletions.read() {
				let handle = message.into_handle();
				if self.scenes[scene]
					.microphone
					.is_some_and(|(microphone, _)| microphone == handle)
				{
					self.scenes[scene].microphone = None;
					self.scenes[scene].ear = Ear::Deaf;
				}
				self.scenes[scene].sound_volumes.remove(&handle);
				self.scenes[scene].speakers.remove(&handle);
				if let Some(voice) = self.release(handle) {
					let _ = self.commands.send(AudioCommand::Stop(voice));
				}
			}
		}

		self.place(transforms);
	}

	/// Frees the slots of voices the worker reported finished, unless the slot already holds a newer playback.
	fn collect_finished(&mut self) {
		while let Ok(Some(voice)) = self.finished.try_recv() {
			if let Some(playback) = self.playbacks.get_slot(voice.slot())
				&& playback.voice == voice
			{
				self.release(playback.handle);
			}
		}
	}

	/// Forgets the playback of `handle` and frees its slot, returning its voice.
	fn release(&mut self, handle: Handle) -> Option<Voice> {
		let slot = self.slots.remove(&handle)?;
		self.playbacks.remove(slot).map(|playback| playback.voice)
	}

	/// Starts the playback published under `handle`, heard from `speaker` when it names one of the scene's speakers, and
	/// positioned when its emitter has a transform.
	fn spawn(
		&mut self,
		handle: Handle,
		speaker: Option<Handle>,
		scene: usize,
		source: AudioLoadSource,
		channel: u8,
		transforms: &ShownTransforms,
	) {
		// Publishing again on a live handle replaces its playback; the freed slot is the one reused.
		self.release(handle);
		if self.playbacks.len() >= VOICE_CAPACITY {
			log::warn!(
				"Audio playback was not started. The most likely cause is that {VOICE_CAPACITY} playbacks are already playing or loading. Delete finished loops before spawning more."
			);
			return;
		}
		let scene_audio = &self.scenes[scene];
		// A sound through a speaker is a point source at the speaker; its own handle's transform and volume don't apply.
		let (emitter, volume) = match speaker {
			Some(speaker) if scene_audio.speakers.contains(&speaker) => (speaker, None),
			unknown => {
				if unknown.is_some() {
					log::warn!(
						"Audio playback was not played through a speaker. The most likely cause is that no Speaker was published under the handle it names in its scene. Publish `Speaker::new()` under the entity's handle before playing through it."
					);
				}
				(handle, scene_audio.sound_volumes.get(&handle).copied())
			}
		};
		let placement = match (transforms.get(emitter), volume) {
			(Some(emitter), Some(volume)) => scene_audio.ear.hears_volume(emitter, volume),
			(Some(emitter), None) => scene_audio.ear.hears(emitter.get_position()),
			(None, _) => Placement::NonDiegetic,
		};
		let slot = self.playbacks.push(Playback {
			voice: Voice::new(0, 0),
			handle,
			emitter,
			scene,
			positioned: placement.is_positioned().then_some(placement),
			volume: volume.filter(|_| placement.is_positioned()),
		});
		let voice = Voice::new(
			u8::try_from(slot.index()).expect("Voice slots stay below the voice capacity."),
			slot.generation(),
		);
		self.playbacks.get_mut(slot).expect("The slot was just filled.").voice = voice;
		self.slots.insert(handle, slot);
		let _ = self.commands.send(AudioCommand::Play {
			voice,
			source,
			channel,
			placement,
		});
	}

	/// Sends the placement of every positioned playback whose placement changed since it was last sent.
	fn place(&mut self, transforms: &ShownTransforms) {
		let Self {
			scenes,
			playbacks,
			commands,
			..
		} = self;
		for playback in playbacks.iter_mut() {
			let Some(sent) = &mut playback.positioned else {
				continue;
			};
			let ear = scenes[playback.scene].ear;
			let placement = match (transforms.get(playback.emitter), playback.volume) {
				(Some(emitter), Some(volume)) => ear.hears_volume(emitter, volume),
				(Some(emitter), None) => ear.hears(emitter.get_position()),
				// A playback whose transform went away stays where it was last heard.
				(None, _) => continue,
			};
			if *sent != placement {
				*sent = placement;
				let _ = commands.send(AudioCommand::Place {
					voice: playback.voice,
					placement,
				});
			}
		}
	}

	/// Returns the route of channel `name`, giving a new name the next free index while there is one. No name is
	/// `master`. The log names each channel past the limit once.
	fn channel_route(&mut self, name: Option<Cow<'static, str>>) -> &mut ChannelRoute {
		let name = name.unwrap_or(Cow::Borrowed(MASTER));
		if !self.channel_routes.contains_key(name.as_ref()) {
			let index = (usize::from(self.channel_count) < CHANNEL_CAPACITY).then_some(self.channel_count);
			match index {
				Some(_) => self.channel_count += 1,
				None => log::warn!(
					"Audio channel '{name}' was not created, so its playbacks play on '{MASTER}'. The most likely cause is that {CHANNEL_CAPACITY} channels are already in use. Reuse channel names."
				),
			}
			self.channel_routes.insert(name.clone(), ChannelRoute { index, volume: 1.0 });
		}
		self.channel_routes
			.get_mut(name.as_ref())
			.expect("The route was just inserted.")
	}

	/// Sends a pause/resume command to the audio worker when `paused` changes.
	pub(crate) fn set_paused(&mut self, paused: bool) {
		if self.paused != paused {
			self.paused = paused;
			let _ = self.commands.send(AudioCommand::SetPaused(paused));
		}
	}
}

impl crate::simulation::time::TimeSink for AudioRouter {
	fn on_time_state(&mut self, state: crate::simulation::time::TimeState) {
		self.set_paused(state.paused);
	}
}

#[cfg(test)]
mod tests {
	use math::{Orientation, Point, Radians, Scale, assert_float_eq};

	use super::{AudioCommand, AudioRouter, AudioWorkerLink};
	use crate::{
		audio::{
			channel::{AudioChannel, CHANNEL_CAPACITY, MASTER_CHANNEL},
			graph::AudioGraphAsset,
			microphone::Microphone,
			output::AudioOutput,
			sound_volume::SoundVolume,
			spatial::Placement,
			speaker::Speaker,
		},
		core::{
			factory::Creator,
			messaging::{channel::Channel as _, message::DeleteMessage, message_bus::MessageScope},
		},
		rendering::scene::shown_transforms::ShownTransforms,
		simulation::space::transform::{Transform, TransformationUpdate},
	};

	/// A world, the shown transforms the router reads, the router, and the worker's end of its routes.
	struct Rig {
		world: MessageScope,
		shown: ShownTransforms,
		router: AudioRouter,
		link: AudioWorkerLink,
	}

	impl Rig {
		fn new() -> Self {
			let world = MessageScope::standalone("audio routing");
			let shown = ShownTransforms::new(&world);
			let (router, link) = AudioRouter::new(&world);
			Self {
				world,
				shown,
				router,
				link,
			}
		}

		/// Ends a tick that renders a frame: adopts its transforms, shows them, routes it, and returns the commands it
		/// sent.
		fn tick(&mut self) -> Vec<AudioCommand> {
			self.shown.adopt();
			self.shown.resolve(crate::simulation::time::MediaTime::ZERO);
			self.router.step(&self.shown);
			std::iter::from_fn(|| self.link.commands.try_recv().ok().flatten()).collect()
		}
	}

	fn at(x: f32, y: f32, z: f32) -> Transform {
		Transform::from_position(Point::new(x, y, z))
	}

	/// The placements `commands` start or move playbacks with, in order.
	fn placements(commands: &[AudioCommand]) -> Vec<Placement> {
		commands
			.iter()
			.filter_map(|command| match command {
				AudioCommand::Play { placement, .. } | AudioCommand::Place { placement, .. } => Some(*placement),
				_ => None,
			})
			.collect()
	}

	#[test]
	fn playbacks_spawned_with_a_transform_are_positioned_and_the_rest_are_not() {
		let mut rig = Rig::new();
		rig.world
			.create(AudioGraphAsset::new("sfx/step.audiograph"))
			.with(at(1.0, 0.0, 0.0));
		rig.world
			.create(AudioGraphAsset::new("music/theme.audiograph").channel("music"));

		let commands = rig.tick();
		let played: Vec<_> = commands
			.iter()
			.filter_map(|command| match command {
				AudioCommand::Play { placement, channel, .. } => Some((*placement, *channel)),
				_ => None,
			})
			.collect();

		// No microphone yet, so the positioned playback starts silent.
		assert_eq!(played, [(Placement::Silent, MASTER_CHANNEL), (Placement::NonDiegetic, 1)]);
	}

	#[test]
	fn the_newest_microphone_hears_positions_in_its_own_space() {
		let mut rig = Rig::new();
		let quarter_turn = Orientation::try_from_axis_angle(
			crate::configuration::constants::up(),
			Radians::new(std::f32::consts::FRAC_PI_2),
		)
		.unwrap();
		rig.world.create(Microphone::binaural()).with(at(0.0, 0.0, -5.0));
		rig.world.create(Microphone::binaural()).with(Transform::new(
			Point::new(0.0, 0.0, 0.0),
			Scale::identity(),
			quarter_turn,
		));
		rig.world
			.create(AudioGraphAsset::new("sfx/hum.audiograph"))
			.with(at(2.0, 0.0, 0.0));

		let [Placement::At { distance, direction }] = placements(&rig.tick())[..] else {
			panic!("expected one positioned start");
		};

		// A quarter turn about +Y faces the microphone along +X, so a source on +X is straight ahead.
		assert_float_eq!(distance, 2.0);
		assert_float_eq!(direction[0], 0.0, "{direction:?}");
		assert_float_eq!(direction[1], 1.0, "{direction:?}");
		// Nothing moved, so the next tick places nothing.
		assert!(placements(&rig.tick()).is_empty());
	}

	#[test]
	fn positioned_emitters_keep_their_side_in_front_of_a_turned_microphone() {
		for (world_z, expected_x) in [(21.0, -0.5), (19.0, 0.5)] {
			let mut rig = Rig::new();
			rig.world.create(Microphone::binaural()).with(Transform::new(
				Point::new(10.0, 0.0, 20.0),
				Scale::identity(),
				turn(std::f32::consts::FRAC_PI_2),
			));
			// Facing +X, world +Z is left. These two emitters sit 30 degrees either side of forward.
			rig.world
				.create(AudioGraphAsset::new("sfx/hum.audiograph"))
				.with(at(10.0 + 3.0_f32.sqrt(), 0.0, world_z));
			let [Placement::At { direction, .. }] = placements(&rig.tick())[..] else {
				panic!("expected one positioned start");
			};
			assert_float_eq!(direction[0], expected_x);
			assert_float_eq!(direction[1], 3.0_f32.sqrt() / 2.0);
		}
	}

	#[test]
	fn a_sound_through_a_speaker_follows_the_speaker() {
		let mut rig = Rig::new();
		rig.world.create(Microphone::binaural()).with(at(0.0, 0.0, 0.0));
		let character = rig.world.create(Speaker::new()).with(at(0.0, 0.0, 3.0)).handle();
		rig.world
			.create(AudioGraphAsset::new("sfx/step.audiograph").through(character));

		// It starts where the speaker stands, with no transform of its own.
		let [Placement::At { distance: start, .. }] = placements(&rig.tick())[..] else {
			panic!("expected one positioned start");
		};
		assert_float_eq!(start, 3.0);

		// The speaker walks on, and the sound goes with it.
		rig.world
			.channel::<TransformationUpdate>()
			.send(TransformationUpdate::new(character, at(0.0, 0.0, 5.0)));
		let [Placement::At { distance: moved, .. }] = placements(&rig.tick())[..] else {
			panic!("expected the playback to follow its speaker");
		};
		assert_float_eq!(moved, 5.0);
	}

	#[test]
	fn a_microphone_front_centers_sources_in_view_without_changing_their_distance() {
		let mut rig = Rig::new();
		rig.world
			.create(Microphone::binaural().with_front(math::Degrees::new(90.0)))
			.with(at(0.0, 0.0, 0.0));
		// 45° to the right, on the edge of a 90° front.
		rig.world
			.create(AudioGraphAsset::new("sfx/hum.audiograph"))
			.with(at(3.0, 0.0, 3.0));

		let [Placement::At { distance, direction }] = placements(&rig.tick())[..] else {
			panic!("expected one positioned start");
		};
		assert_float_eq!(distance, 18.0_f32.sqrt());
		assert_float_eq!(direction[0], 0.0, "{direction:?}");
	}

	#[test]
	fn a_sound_through_a_handle_without_a_speaker_plays_from_its_own_handle() {
		let mut rig = Rig::new();
		rig.world.create(Microphone::binaural()).with(at(0.0, 0.0, 0.0));
		let not_a_speaker = rig.world.create(Microphone::binaural()).with(at(0.0, 0.0, 3.0)).handle();
		rig.world
			.create(AudioGraphAsset::new("sfx/step.audiograph").through(not_a_speaker));

		assert_eq!(placements(&rig.tick()), [Placement::NonDiegetic]);
	}

	/// A half or quarter turn about +Y.
	fn turn(radians: f32) -> Orientation {
		Orientation::try_from_axis_angle(crate::configuration::constants::up(), Radians::new(radians)).unwrap()
	}

	/// The gain and left direction of the one volume placement `commands` hold.
	fn around(commands: &[AudioCommand]) -> (f32, [f32; 2]) {
		match placements(commands)[..] {
			[Placement::Around { gain, left }] => (gain, left),
			ref other => panic!("expected one volume placement, got {other:?}"),
		}
	}

	#[test]
	fn a_sound_volume_plays_around_inside_and_fades_past_its_surface() {
		let mut rig = Rig::new();
		let microphone = rig.world.create(Microphone::binaural()).with(at(0.0, 0.0, 0.0)).handle();
		rig.world
			.create(AudioGraphAsset::new("sfx/forest.audiograph"))
			.with(Transform::new(
				Point::new(0.0, 0.0, 0.0),
				Scale::new(10.0, 10.0, 10.0),
				Orientation::default(),
			))
			.with(SoundVolume::cuboid().fade(4.0));

		// Inside, facing the volume's +Z, its left side is the microphone's left.
		let (gain, left) = around(&rig.tick());
		assert_float_eq!(gain, 1.0);
		assert_float_eq!(left[0], -1.0);

		// Two meters past the +Z face, turned around: half the gain, the volume's left now to the microphone's right.
		rig.world.channel::<TransformationUpdate>().send(TransformationUpdate::new(
			microphone,
			Transform::new(Point::new(0.0, 0.0, 7.0), Scale::identity(), turn(std::f32::consts::PI)),
		));
		let (gain, left) = around(&rig.tick());
		assert_float_eq!(gain, 0.5);
		assert_float_eq!(left[0], 1.0);
	}

	#[test]
	fn a_turned_sound_volume_takes_its_bounds_from_its_orientation() {
		let mut rig = Rig::new();
		rig.world.create(Microphone::binaural()).with(at(8.0, 0.0, 0.0));
		// Long along its own Z, turned a quarter so that axis lies along the world's X.
		rig.world
			.create(AudioGraphAsset::new("sfx/street.audiograph"))
			.with(Transform::new(
				Point::new(0.0, 0.0, 0.0),
				Scale::new(2.0, 2.0, 20.0),
				turn(std::f32::consts::FRAC_PI_2),
			))
			.with(SoundVolume::cuboid().fade(0.0));

		assert_float_eq!(around(&rig.tick()).0, 1.0);
	}

	#[test]
	fn deleting_the_microphone_silences_positioned_playbacks() {
		let mut rig = Rig::new();
		let microphone = rig.world.create(Microphone::binaural()).with(at(0.0, 0.0, 0.0)).handle();
		rig.world
			.create(AudioGraphAsset::new("sfx/hum.audiograph"))
			.with(at(0.0, 0.0, 3.0));

		assert_eq!(
			placements(&rig.tick()),
			[Placement::At {
				distance: 3.0,
				direction: [0.0, 1.0]
			}]
		);

		rig.world.channel::<DeleteMessage>().send(DeleteMessage::new(microphone));

		assert_eq!(placements(&rig.tick()), [Placement::Silent]);
	}

	/// The output device choices among `commands`.
	fn output_choices(commands: Vec<AudioCommand>) -> Vec<Option<String>> {
		commands
			.into_iter()
			.filter_map(|command| match command {
				AudioCommand::OutputDevice(device) => Some(device),
				_ => None,
			})
			.collect()
	}

	#[test]
	fn only_the_latest_output_choice_of_a_tick_reaches_the_worker() {
		let mut rig = Rig::new();
		rig.world.create(AudioOutput::device("speakers"));
		rig.world.create(AudioOutput::system_default());

		assert_eq!(output_choices(rig.tick()), [None]);
		assert!(output_choices(rig.tick()).is_empty());

		rig.world.create(AudioOutput::device("headphones"));
		assert_eq!(output_choices(rig.tick()), [Some("headphones".to_string())]);
	}

	#[test]
	fn channels_past_the_limit_play_on_master() {
		let mut rig = Rig::new();
		for index in 1..CHANNEL_CAPACITY {
			rig.world.create(AudioChannel::new(format!("channel {index}")).volume(0.5));
		}
		rig.world
			.create(AudioGraphAsset::new("ui/click.audiograph").channel("one too many"));
		rig.world
			.create(AudioGraphAsset::new("ui/click.audiograph").channel("channel 31"));

		let commands = rig.tick();
		let volumes = commands
			.iter()
			.filter(|command| matches!(command, AudioCommand::ChannelVolume { volume, .. } if *volume == 0.5))
			.count();
		let channels: Vec<_> = commands
			.iter()
			.filter_map(|command| match command {
				AudioCommand::Play { channel, .. } => Some(*channel),
				_ => None,
			})
			.collect();

		assert_eq!(volumes, CHANNEL_CAPACITY - 1);
		assert_eq!(channels, [MASTER_CHANNEL, 31]);
	}

	#[test]
	fn a_finished_voice_frees_its_slot_and_a_replaced_one_does_not() {
		let mut rig = Rig::new();
		let handle = rig.world.create(AudioGraphAsset::new("sfx/a.audiograph")).handle();
		let first = match &rig.tick()[..] {
			[AudioCommand::Play { voice, .. }] => *voice,
			commands => panic!("expected one play, got {commands:?}"),
		};
		rig.world
			.factory::<AudioGraphAsset>()
			.derive(handle, AudioGraphAsset::new("sfx/b.audiograph"));
		let second = match &rig.tick()[..] {
			[AudioCommand::Play { voice, .. }] => *voice,
			commands => panic!("expected one play, got {commands:?}"),
		};

		assert_eq!(first.index, second.index);
		assert_ne!(first.generation, second.generation);

		// The replaced voice's late finish leaves the new one playing, so deleting the handle still stops it.
		rig.link.finished.send(first).unwrap();
		rig.tick();
		rig.world.channel::<DeleteMessage>().send(DeleteMessage::new(handle));

		assert!(matches!(&rig.tick()[..], [AudioCommand::Stop(voice)] if *voice == second));
	}

	#[test]
	fn nan_transforms_and_volumes_stay_finite_and_do_not_spam_place_commands() {
		let mut rig = Rig::new();
		rig.world.create(Microphone::binaural()).with(at(0.0, 0.0, 0.0));
		rig.world
			.create(AudioGraphAsset::new("sfx/nan_point.audiograph"))
			.with(at(f32::NAN, 0.0, 1.0));
		rig.world
			.create(AudioGraphAsset::new("sfx/nan_vol.audiograph"))
			.with(SoundVolume::cuboid())
			.with(at(f32::NAN, 0.0, 0.0));

		let first = placements(&rig.tick());
		assert_eq!(first.len(), 2);
		for placement in first {
			match placement {
				Placement::Silent | Placement::NonDiegetic => {}
				Placement::At { distance, direction } => {
					assert!(distance.is_finite() && direction[0].is_finite() && direction[1].is_finite());
				}
				Placement::Around { gain, left } => {
					assert!(gain.is_finite() && left[0].is_finite() && left[1].is_finite());
				}
			}
		}
		// Static NaN entities must not compare unequal to themselves and spam Place commands on subsequent ticks.
		assert!(placements(&rig.tick()).is_empty());
		assert!(placements(&rig.tick()).is_empty());
	}

	#[test]
	fn time_sink_pauses_and_resumes_audio_without_redundant_commands() {
		use crate::simulation::time::{TimeSink as _, TimeState};

		let mut rig = Rig::new();
		rig.router.on_time_state(TimeState { paused: false, scale: 1.0 });
		assert!(rig.tick().is_empty(), "default running state emits no command");

		rig.router.on_time_state(TimeState { paused: true, scale: 1.0 });
		assert!(matches!(&rig.tick()[..], [AudioCommand::SetPaused(true)]));

		// Repeated paused notifications do not spam the audio worker.
		rig.router.on_time_state(TimeState { paused: true, scale: 0.5 });
		assert!(rig.tick().is_empty());

		rig.router.on_time_state(TimeState { paused: false, scale: 1.0 });
		assert!(matches!(&rig.tick()[..], [AudioCommand::SetPaused(false)]));
	}
}
