//! Audio routing on the main thread: which channel each playback joins, whether it's positioned, and where it is in
//! its scene's microphone space, handed to the audio worker as commands.
//!
//! Deciding "spawned with a transform this tick" needs every message of the tick and the shown transforms, which only
//! the main thread has, so the worker never reads world routes. The worker answers with the voices that finished.

use std::borrow::Cow;

use math::{Orientation, Point};
use smallvec::SmallVec;
use utils::{StableVec, StableVecHandle, hash::HashMap};

use crate::{
	audio::{
		channel::{AudioChannel, CHANNEL_CAPACITY, MASTER, MASTER_CHANNEL},
		graph::{AudioGraphAsset, AudioGraphFactory, CompiledAudioGraph},
		microphone::Microphone,
		sample_loader::AudioLoadSource,
		spatial::Placement,
		voice::{VOICE_CAPACITY, Voice},
	},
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
	Place { voice: Voice, placement: Placement },
	ChannelVolume { channel: u8, volume: f32 },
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
	/// A microphone without a transform listens from the world origin, facing +Z.
	Origin,
	/// A microphone at `position`, with the inverse of its orientation to bring offsets into its space.
	At { inverse: Orientation, position: Point },
}

impl Ear {
	/// Returns where a playback at `emitter` is heard from.
	fn hears(self, emitter: Point) -> Placement {
		match self {
			Self::Deaf => Placement::Silent,
			Self::Origin => Placement::At(emitter.to_array()),
			Self::At { inverse, position } => Placement::At(inverse.rotate_vector(emitter - position).to_array()),
		}
	}
}

/// The `SceneAudio` struct follows one scene's playbacks, microphones, and deletions.
struct SceneAudio {
	graphs: DefaultListener<CreateMessage<CompiledAudioGraph>>,
	assets: DefaultListener<CreateMessage<AudioGraphAsset>>,
	microphones: DefaultListener<CreateMessage<Microphone>>,
	deletions: DefaultListener<DeleteMessage>,
	/// The newest microphone's handle.
	microphone: Option<Handle>,
	/// Where the microphone listens from, worked out once per tick.
	ear: Ear,
}

impl SceneAudio {
	fn new(scope: &MessageScope) -> Self {
		Self {
			graphs: AudioGraphFactory::from_factory(scope.factory()).listener(),
			assets: scope.factory::<AudioGraphAsset>().listener(),
			microphones: scope.factory::<Microphone>().listener(),
			deletions: scope.channel::<DeleteMessage>().listener(),
			microphone: None,
			ear: Ear::Deaf,
		}
	}

	/// Works out where the scene's microphone listens from this tick.
	fn listen(&mut self, transforms: &ShownTransforms) {
		self.ear = match self.microphone {
			None => Ear::Deaf,
			Some(microphone) => match transforms.get(microphone) {
				Some(pose) => Ear::At {
					inverse: pose.get_orientation().inverse(),
					position: pose.get_position(),
				},
				None => Ear::Origin,
			},
		};
	}
}

/// The `Playback` struct is what the router remembers of one playback it started.
struct Playback {
	voice: Voice,
	handle: Handle,
	scene: usize,
	/// The placement last sent, for a positioned playback, so one at rest sends nothing.
	positioned: Option<Placement>,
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
				channel_routes,
				channel_count: 1,
				playbacks: StableVec::with_capacity(VOICE_CAPACITY),
				slots: HashMap::with_capacity_and_hasher(VOICE_CAPACITY, Default::default()),
				commands,
				finished,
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

	/// Routes the tick's new playbacks, channel volumes, and deletions, then places every positioned playback that
	/// moved.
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

		for scene in 0..self.scenes.len() {
			while let Some(message) = self.scenes[scene].microphones.read() {
				self.scenes[scene].microphone = Some(message.handle());
			}
			self.scenes[scene].listen(transforms);
			while let Some(message) = self.scenes[scene].graphs.read() {
				let handle = message.handle();
				let mut graph = message.into_data();
				let channel = self.channel_route(graph.channel.take()).index.unwrap_or(MASTER_CHANNEL);
				self.spawn(handle, scene, AudioLoadSource::Compiled(Box::new(graph)), channel, transforms);
			}
			while let Some(message) = self.scenes[scene].assets.read() {
				let handle = message.handle();
				let asset = message.into_data();
				let channel = self.channel_route(asset.channel).index.unwrap_or(MASTER_CHANNEL);
				self.spawn(handle, scene, AudioLoadSource::Asset(asset.id), channel, transforms);
			}
			// Deletions come after spawns, so a playback spawned and deleted in one tick stops.
			while let Some(message) = self.scenes[scene].deletions.read() {
				let handle = message.into_handle();
				if self.scenes[scene].microphone == Some(handle) {
					self.scenes[scene].microphone = None;
					self.scenes[scene].ear = Ear::Deaf;
				}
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

	/// Starts the playback published under `handle`, positioned when a transform was published under it.
	fn spawn(&mut self, handle: Handle, scene: usize, source: AudioLoadSource, channel: u8, transforms: &ShownTransforms) {
		// Publishing again on a live handle replaces its playback; the freed slot is the one reused.
		self.release(handle);
		if self.playbacks.len() >= VOICE_CAPACITY {
			log::warn!(
				"Audio playback was not started. The most likely cause is that {VOICE_CAPACITY} playbacks are already playing or loading. Delete finished loops before spawning more."
			);
			return;
		}
		let placement = match transforms.get(handle) {
			Some(emitter) => self.scenes[scene].ear.hears(emitter.get_position()),
			None => Placement::NonDiegetic,
		};
		let slot = self.playbacks.push(Playback {
			voice: Voice::new(0, 0),
			handle,
			scene,
			positioned: placement.is_positioned().then_some(placement),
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
			let placement = match scenes[playback.scene].ear {
				Ear::Deaf => Placement::Silent,
				ear => match transforms.get(playback.handle) {
					Some(emitter) => ear.hears(emitter.get_position()),
					// A playback whose transform went away stays where it was last heard.
					None => continue,
				},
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
		self.channel_routes.get_mut(name.as_ref()).expect("The route was just inserted.")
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
			spatial::Placement,
		},
		core::{
			factory::Creator,
			messaging::{channel::Channel as _, message::DeleteMessage, message_bus::MessageScope},
		},
		rendering::scene::shown_transforms::ShownTransforms,
		simulation::space::transform::Transform,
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

		/// Ends a tick: adopts its transforms, routes it, and returns the commands it sent.
		fn tick(&mut self) -> Vec<AudioCommand> {
			self.shown.adopt();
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

		let [Placement::At(position)] = placements(&rig.tick())[..] else {
			panic!("expected one positioned start");
		};

		// A quarter turn about +Y faces the microphone along +X, so a source on +X is straight ahead.
		for (actual, expected) in position.into_iter().zip([0.0, 0.0, 2.0]) {
			assert_float_eq!(actual, expected, "{position:?}");
		}
		// Nothing moved, so the next tick places nothing.
		assert!(placements(&rig.tick()).is_empty());
	}

	#[test]
	fn deleting_the_microphone_silences_positioned_playbacks() {
		let mut rig = Rig::new();
		let microphone = rig.world.create(Microphone::binaural()).with(at(0.0, 0.0, 0.0)).handle();
		rig.world
			.create(AudioGraphAsset::new("sfx/hum.audiograph"))
			.with(at(0.0, 0.0, 3.0));

		assert_eq!(placements(&rig.tick()), [Placement::At([0.0, 0.0, 3.0])]);

		rig.world.channel::<DeleteMessage>().send(DeleteMessage::new(microphone));

		assert_eq!(placements(&rig.tick()), [Placement::Silent]);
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
}
