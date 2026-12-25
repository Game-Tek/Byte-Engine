//! The sequence system an application steps with its simulation: it adopts players, moves their clocks, cuts shots,
//! activates setups, evaluates tracks, and posts what happened, as the sequences reference specifies.

use smallvec::SmallVec;

use super::{
	LoadedSequence, SequenceControl, SequenceHeld, SequenceId, SequenceMarker, SequenceMarkerId, SequencePlayer, SequenceRef,
	SequenceShot, SequenceStarted, SequenceStopped, StopReason, clock,
	kinds::{Decoding, Evaluation, Form, Latest, Motion, Track, TrackKinds},
};
use crate::{
	MediaTime,
	core::{
		execution::alley::Alley,
		factory::{CreateMessage, Creator as _},
		handle::Handle,
		messaging::{
			channel::{Channel as _, DefaultChannel},
			listener::{DefaultListener, Listener as _},
			message::DeleteMessage,
			message_bus::MessageScope,
			publisher::Publisher,
			targeted_message::TargetedMessagePublisher,
		},
	},
	gameplay::{
		Scene, SceneNode, Spawner,
		level::{Placement, level_entity_handle_from_root},
	},
	simulation::{
		space::{Driven, PlaceTransformation, Transform, TransformationUpdate, transform::SerializableTransform},
		time::Time,
	},
};

/// The slot a sequence with shots cuts the window of.
const WINDOW: &str = "window";

/// The `SequenceSystem` struct plays the sequence players of a world scope, so cutscenes drive the world's entities
/// on the simulation's clock.
///
/// Create it with [`Self::new`] before the players and the entities they bind, and spawn its
/// [`SequenceLoadWorker`] on the loading thread. [Register](Self::register) sequences built or loaded in code; a player
/// that names a sequence by resource ID, such as a level's `sequence` kind, loads it through the worker. Then call
/// [`Self::step`] once per simulation step: after gameplay tasks poll, so a task that creates a player starts it that
/// step, and before animation and physics step, so they read what it published.
pub struct SequenceSystem {
	world: MessageScope,
	/// The application's scope, which carries window camera changes.
	app: MessageScope,
	kinds: TrackKinds,
	sequences: Vec<Registered>,
	created: DefaultListener<CreateMessage<SequencePlayer>>,
	controls: DefaultListener<CreateMessage<SequenceControl>>,
	deletions: DefaultListener<DeleteMessage>,
	latest: Latest,
	transforms: DefaultChannel<TransformationUpdate>,
	placements: DefaultChannel<PlaceTransformation>,
	started: DefaultChannel<SequenceStarted>,
	shots: DefaultChannel<SequenceShot>,
	markers: DefaultChannel<SequenceMarker>,
	held: DefaultChannel<SequenceHeld>,
	stopped: DefaultChannel<SequenceStopped>,
	/// Carries the deletions of what players spawned.
	deletes: DefaultChannel<DeleteMessage>,
	/// Every player, loading or adopted.
	players: Vec<Entry>,
	/// The resource IDs of the sequences loading, and whether each request reached the worker.
	loads: Vec<(String, bool)>,
	commands: kanal::Sender<String>,
	completions: kanal::Receiver<LoadCompletion>,
	/// The window an unbound `window` slot binds.
	window: Option<Handle>,
	/// Scratch for the setups a time needs active, kept so steps allocate nothing.
	wanted: Vec<bool>,
}

/// A loaded sequence, or why it couldn't load, by the resource ID it was requested by.
type LoadCompletion = (String, Result<LoadedSequence, String>);

/// How many sequence loads can wait for the worker at once; more wait in the system until there's room.
const LOAD_QUEUE_CAPACITY: usize = 16;

/// The `Registered` struct is a registered sequence beside what the system derives from it once, so steps and
/// adoptions read it without parsing.
struct Registered {
	loaded: LoadedSequence,
	timing: Timing,
	/// The payload of each track players decode, in track order, or why it doesn't parse.
	payloads: Vec<Result<serde_json::Value, String>>,
	/// Each setup's override payloads, in the setup's override order.
	overrides: Vec<Vec<Result<serde_json::Value, String>>>,
	/// Each setup's prefab parameter values; an empty object for values that don't parse.
	parameters: Vec<serde_json::Value>,
	/// Each shot's camera, or `None` when its reference names nothing.
	shot_cameras: Vec<Option<Target>>,
	/// The index of the `window` slot, when the sequence has one.
	window: Option<usize>,
}

/// The `Entry` enum is one sequence player the system knows of, so every lookup by handle searches one list.
enum Entry {
	/// Created before the sequence it names was loaded.
	Loading {
		handle: Handle,
		request: SequencePlayer,
		/// Controls sent while it waits, applied once it plays.
		pending: SmallVec<[SequenceControl; 2]>,
	},
	Adopted(Player),
}

impl Entry {
	fn handle(&self) -> Handle {
		match self {
			Entry::Loading { handle, .. } => *handle,
			Entry::Adopted(player) => player.handle,
		}
	}

	/// The controls the player received before its next step.
	fn pending(&mut self) -> &mut SmallVec<[SequenceControl; 2]> {
		match self {
			Entry::Loading { pending, .. } => pending,
			Entry::Adopted(player) => &mut player.pending,
		}
	}
}

/// The `SequenceLoadWorker` struct loads the sequences players name by resource ID, away from the simulation thread.
///
/// [`SequenceSystem::new`] returns it; spawn [`Self::run`] on the async runtime that serves resource requests, as
/// `GraphicsApplication::setup_sequence_system` does.
pub struct SequenceLoadWorker {
	resources: crate::core::EntityHandle<resource_management::ResourceManager>,
	commands: kanal::AsyncReceiver<String>,
	completions: kanal::AsyncSender<LoadCompletion>,
}

impl SequenceLoadWorker {
	/// Loads requested sequences, with their setups, prefabs, and clips, until the system is dropped.
	pub async fn run(self) {
		while let Ok(id) = self.commands.recv().await {
			let loaded = LoadedSequence::load(&self.resources, &id).await;
			if self.completions.send((id, loaded)).await.is_err() {
				break;
			}
		}
	}
}

/// The `Player` struct is one adopted [`SequencePlayer`] and everything it decoded and spawned.
struct Player {
	handle: Handle,
	sequence: SequenceId,
	/// The entity bound to each of the sequence's slots, in its order.
	bindings: Vec<Handle>,
	state: State,
	time: MediaTime,
	rate: f32,
	/// The rate the last pause remembered.
	paused_rate: f32,
	/// Which holds gameplay released, in the sequence's hold order.
	released: Vec<bool>,
	/// The hold the player last posted it waits at.
	waiting: Option<usize>,
	tracks: Vec<Bound>,
	/// The camera spawned for each of the sequence's cameras, once started.
	cameras: Vec<Handle>,
	/// Each setup's decoded overrides and, while active, the root of what it spawned.
	setups: Vec<SetupState>,
	shot: Option<usize>,
	/// Controls received before the player's next step, in the order sent.
	pending: SmallVec<[SequenceControl; 2]>,
}

/// The `State` enum is where a player is in its life.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum State {
	/// Adopted; starts at its next step.
	Ready,
	Playing,
	/// Finished, skipped, or failed: it holds what it published until the world deletes it.
	Stopped,
}

/// The `Bound` struct is one decoded track and the reference its target resolves through.
struct Bound {
	track: Box<dyn Track>,
	target: Target,
}

/// The `Target` enum is a resolved `slot` reference, looked up at each evaluation since setups come and go.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Target {
	None,
	Slot(usize),
	Camera(usize),
	/// An entity of a setup's prefab, by setup and spawn index.
	SetupEntity(usize, u32),
}

/// The `SetupState` struct is one setup of one player.
struct SetupState {
	overrides: Vec<Bound>,
	/// The root of the active spawn, or `None` while inactive.
	root: Option<Handle>,
}

impl SequenceSystem {
	/// Creates the system for the players created on `world` from now on, and the worker that loads the sequences they
	/// name by resource ID from `resources`.
	///
	/// `app` is the application's message scope, which carries window camera changes; `kinds` decodes tracks, usually
	/// [`TrackKinds::with_engine_kinds`] plus the application's. Next, spawn [`SequenceLoadWorker::run`] on the loading
	/// thread.
	pub fn new(
		world: &MessageScope,
		app: &MessageScope,
		kinds: TrackKinds,
		resources: crate::core::EntityHandle<resource_management::ResourceManager>,
	) -> (Self, SequenceLoadWorker) {
		let (system, commands, completions) = Self::with_load_queues(world, app, kinds);
		(
			system,
			SequenceLoadWorker {
				resources,
				commands,
				completions,
			},
		)
	}

	/// Creates a system with no load worker, for tests that register every sequence they play. A player naming an
	/// unregistered sequence fails.
	#[cfg(test)]
	pub(crate) fn detached(world: &MessageScope, app: &MessageScope, kinds: TrackKinds) -> Self {
		Self::with_load_queues(world, app, kinds).0
	}

	/// Creates the system with the worker ends of its load queues.
	fn with_load_queues(
		world: &MessageScope,
		app: &MessageScope,
		kinds: TrackKinds,
	) -> (Self, kanal::AsyncReceiver<String>, kanal::AsyncSender<LoadCompletion>) {
		let (commands, command_receiver) = kanal::bounded_async(LOAD_QUEUE_CAPACITY);
		let (completion_sender, completions) = kanal::bounded_async(LOAD_QUEUE_CAPACITY);
		let system = Self {
			world: world.clone(),
			app: app.clone(),
			kinds,
			sequences: Vec::new(),
			created: world.factory().listener(),
			controls: world.factory().listener(),
			deletions: world.channel::<DeleteMessage>().listener(),
			latest: Latest::new(world),
			transforms: world.channel(),
			placements: world.channel(),
			started: world.channel(),
			shots: world.channel(),
			markers: world.channel(),
			held: world.channel(),
			stopped: world.channel(),
			deletes: world.channel(),
			players: Vec::new(),
			loads: Vec::new(),
			commands: commands.to_sync(),
			completions: completions.to_sync(),
			window: None,
			wanted: Vec::new(),
		};
		(system, command_receiver, completion_sender)
	}

	/// Makes players that leave the `window` slot unbound cut `window`, the handle a window was created with, such as
	/// the application's main window for cutscenes a level plays.
	pub fn set_window(&mut self, window: Handle) {
		self.window = Some(window);
	}

	/// Takes `sequence` for the players that name it and returns its ID for [`SequencePlayer::new`]. A sequence loaded
	/// by resource ID is also found by [`SequencePlayer::named`]; registering that ID again replaces it for new
	/// players.
	pub fn register(&mut self, sequence: LoadedSequence) -> SequenceId {
		let parse = |payload: &str| {
			serde_json::from_str(payload)
				.map_err(|error| format!("The most likely cause is a corrupt bake ({error}). Bake the sequence again."))
		};
		let source = &sequence.sequence;
		let registered = Registered {
			timing: Timing::of(source),
			payloads: source.tracks.iter().map(|track| parse(&track.payload)).collect(),
			overrides: sequence
				.setups
				.iter()
				.map(|setup| setup.overrides.iter().map(|track| parse(&track.payload)).collect())
				.collect(),
			parameters: sequence
				.setups
				.iter()
				.map(|setup| serde_json::from_str(&setup.parameters).unwrap_or(serde_json::Value::Object(Default::default())))
				.collect(),
			shot_cameras: source.shots.iter().map(|shot| target(&sequence, &shot.camera).ok()).collect(),
			window: source.slots.iter().position(|slot| slot == WINDOW),
			loaded: sequence,
		};
		let id = SequenceId(self.sequences.len() as u32);
		self.sequences.push(registered);
		id
	}

	/// Moves every player by the step and publishes what changed before returning. `spawner` spawns the prefabs of
	/// the setups the step activates; pass the one the application spawns its levels with. Their components decode on
	/// `alley`; pass [`GraphicsApplication::alley_mut`](crate::application::graphics::GraphicsApplication::alley_mut).
	///
	/// Deleted players stop and created ones join first; then each player applies its controls, starts or advances,
	/// and evaluates.
	pub fn step(&mut self, time: Time, spawner: &Spawner, alley: &mut Alley) {
		self.latest.update();
		self.retire_deleted();
		self.receive_loads();
		self.adopt_created();
		self.request_loads();
		self.queue_controls();
		for index in 0..self.players.len() {
			if matches!(self.players[index], Entry::Adopted(_)) {
				self.step_player(index, time.delta(), spawner, alley);
			}
		}
	}

	/// The adopted player at `index`; only adopted players step.
	fn player(&self, index: usize) -> &Player {
		match &self.players[index] {
			Entry::Adopted(player) => player,
			Entry::Loading { .. } => unreachable!("only adopted players step"),
		}
	}

	/// The adopted player at `index`, to change; only adopted players step.
	fn player_mut(&mut self, index: usize) -> &mut Player {
		match &mut self.players[index] {
			Entry::Adopted(player) => player,
			Entry::Loading { .. } => unreachable!("only adopted players step"),
		}
	}

	/// The registered sequence `player` plays.
	fn registered(&self, player: &Player) -> &Registered {
		&self.sequences[player.sequence.0 as usize]
	}

	/// Stops the players of deleted entities: their tracks release, and what they spawned is deleted.
	fn retire_deleted(&mut self) {
		while let Some(deletion) = self.deletions.read() {
			let deleted = *deletion.handle();
			let Some(index) = self.players.iter().position(|entry| entry.handle() == deleted) else {
				continue;
			};
			let mut player = match self.players.swap_remove(index) {
				Entry::Adopted(player) => player,
				Entry::Loading { .. } => {
					self.stopped.send(SequenceStopped {
						player: deleted,
						reason: StopReason::Stopped,
					});
					continue;
				}
			};
			{
				let evaluation = self.evaluation(&player, None, Motion::Jump, false);
				for bound in player.tracks.iter_mut() {
					bound.track.release(&evaluation);
				}
			}
			for setup in &mut player.setups {
				if let Some(root) = setup.root.take() {
					self.deletes.send(DeleteMessage::new(root));
				}
			}
			for camera in player.cameras.drain(..) {
				self.deletes.send(DeleteMessage::new(camera));
			}
			if player.state != State::Stopped {
				self.release_possession(&player);
				self.stopped.send(SequenceStopped {
					player: player.handle,
					reason: StopReason::Stopped,
				});
			}
		}
	}

	/// Adopts the players created since the last step, decoding their tracks; one that can't play stops as failed.
	fn adopt_created(&mut self) {
		while let Some(created) = self.created.read() {
			let handle = created.handle();
			let request = created.into_data();
			// The player is the scene its cameras and setups spawn under, so a scene graph deletes them with it.
			self.world.factory::<Scene>().derive(handle, Scene);
			// One created again on a handle replaces the previous one.
			self.players.retain(|known| known.handle() != handle);
			// A sequence named by resource ID and not registered yet loads first.
			if let SequenceRef::Resource(id) = &request.sequence
				&& self.resolve_sequence(&request.sequence).is_none()
			{
				if !self.loads.iter().any(|(loading, _)| loading == id) {
					self.loads.push((id.to_string(), false));
				}
				self.players.push(Entry::Loading {
					handle,
					request,
					pending: SmallVec::new(),
				});
				continue;
			}
			match self.adopt(handle, &request) {
				Ok(player) => self.players.push(Entry::Adopted(player)),
				Err(cause) => self.fail(handle, &cause),
			}
		}
	}

	/// Stops a player that couldn't start, logging why.
	fn fail(&self, handle: Handle, cause: &str) {
		log::error!("Sequence player could not start. {cause}");
		self.stopped.send(SequenceStopped {
			player: handle,
			reason: StopReason::Failed,
		});
	}

	/// Hands the worker the loads it hasn't received; one that finds the queue full waits for the next step.
	fn request_loads(&mut self) {
		let mut index = 0;
		while index < self.loads.len() {
			if self.loads[index].1 {
				index += 1;
				continue;
			}
			match self.commands.try_send(self.loads[index].0.clone()) {
				Ok(true) => {
					self.loads[index].1 = true;
					index += 1;
				}
				Ok(false) => break,
				// The worker is gone, so the players waiting for this sequence can't start; finishing removes the load.
				Err(_) => {
					let id = self.loads[index].0.clone();
					self.finish_load(
						&id,
						Err("The most likely cause is that the sequence load worker isn't running. Spawn `SequenceLoadWorker::run`, or register the sequence with `SequenceSystem::register` before creating players of it.".to_string()),
					);
				}
			}
		}
	}

	/// Registers the sequences the worker loaded and starts the players waiting for them.
	fn receive_loads(&mut self) {
		while let Ok(Some((id, loaded))) = self.completions.try_recv() {
			self.finish_load(&id, loaded);
		}
	}

	/// Ends the load of `id`: registers the sequence and adopts its loading players in place, or fails them.
	fn finish_load(&mut self, id: &str, loaded: Result<LoadedSequence, String>) {
		self.loads.retain(|(loading, _)| loading != id);
		let loaded = loaded.map(|loaded| self.register(loaded));
		let mut index = 0;
		while index < self.players.len() {
			let Entry::Loading { handle, request, .. } = &self.players[index] else {
				index += 1;
				continue;
			};
			if !matches!(&request.sequence, SequenceRef::Resource(named) if named == id) {
				index += 1;
				continue;
			}
			let handle = *handle;
			let adopted = match &loaded {
				Ok(_) => self.adopt(handle, request),
				Err(cause) => Err(cause.clone()),
			};
			match adopted {
				Ok(mut player) => {
					player.pending = std::mem::take(self.players[index].pending());
					self.players[index] = Entry::Adopted(player);
					index += 1;
				}
				Err(cause) => {
					self.players.remove(index);
					self.fail(handle, &cause);
				}
			}
		}
	}

	/// Resolves a player's sequence, bindings, and track targets, and decodes its tracks and overrides.
	fn adopt(&self, handle: Handle, request: &SequencePlayer) -> Result<Player, String> {
		let sequence = self.resolve_sequence(&request.sequence).ok_or_else(|| {
			"The most likely cause is that its sequence isn't registered. Load the sequence and register it with `SequenceSystem::register` before creating players of it.".to_string()
		})?;
		let registered = &self.sequences[sequence.0 as usize];
		let loaded = &registered.loaded;
		let source = &loaded.sequence;

		let mut bindings = Vec::with_capacity(source.slots.len());
		for slot in &source.slots {
			let bound = request
				.bindings
				.iter()
				.rev()
				.find(|(name, _)| name == slot)
				.map(|(_, entity)| *entity)
				.or(self.window.filter(|_| slot == WINDOW));
			bindings.push(bound.ok_or_else(|| {
				format!("The most likely cause is that slot '{slot}' isn't bound. Bind it with `SequencePlayer::bind`.")
			})?);
		}

		let decoding = |form| Decoding {
			form,
			animations: &loaded.animations,
			skeletons: &loaded.skeletons,
			world: &self.world,
		};
		let decode = |track: &resource_management::resources::sequence::Track,
		              payload: &Result<serde_json::Value, String>,
		              form|
		 -> Result<Bound, String> {
			let payload = payload.as_ref().map_err(Clone::clone)?;
			let target = match &track.slot {
				Some(reference) => target(loaded, reference)?,
				None => Target::None,
			};
			let track = self
				.kinds
				.decode(&track.kind, payload, &decoding(form))
				.map_err(|cause| format!("A `{}` track doesn't fit its kind. {cause}", track.kind))?;
			Ok(Bound { track, target })
		};

		let tracks = source
			.tracks
			.iter()
			.zip(&registered.payloads)
			.map(|(track, payload)| decode(track, payload, Form::Track))
			.collect::<Result<Vec<_>, _>>()?;
		let setups = loaded
			.setups
			.iter()
			.zip(&registered.overrides)
			.map(|(setup, payloads)| {
				Ok(SetupState {
					overrides: setup
						.overrides
						.iter()
						.zip(payloads)
						.map(|(track, payload)| decode(track, payload, Form::Override))
						.collect::<Result<_, String>>()?,
					root: None,
				})
			})
			.collect::<Result<Vec<_>, String>>()?;

		Ok(Player {
			handle,
			sequence,
			bindings,
			state: State::Ready,
			time: MediaTime::ZERO,
			rate: if request.paused { 0.0 } else { 1.0 },
			paused_rate: 1.0,
			released: vec![false; source.holds.len()],
			waiting: None,
			tracks,
			cameras: Vec::new(),
			setups,
			shot: None,
			pending: SmallVec::new(),
		})
	}

	/// Returns the registered sequence `reference` names, or `None` for an unregistered one; a resource ID names the
	/// latest registered under it.
	fn resolve_sequence(&self, reference: &SequenceRef) -> Option<SequenceId> {
		match reference {
			SequenceRef::Id(id) => ((id.0 as usize) < self.sequences.len()).then_some(*id),
			SequenceRef::Resource(id) => self
				.sequences
				.iter()
				.rposition(|registered| registered.loaded.id.as_deref() == Some(id))
				.map(|index| SequenceId(index as u32)),
		}
	}

	/// Hands every control sent since the last step to its player.
	fn queue_controls(&mut self) {
		while let Some(message) = self.controls.read() {
			let target = message.handle();
			match self.players.iter_mut().find(|entry| entry.handle() == target) {
				Some(entry) => entry.pending().push(message.into_data()),
				None => log::warn!(
					"A sequence control was ignored. The most likely cause is that it was sent to an entity that isn't a playing sequence player."
				),
			}
		}
	}

	/// Starts or advances one player, applying its controls first.
	fn step_player(&mut self, index: usize, delta: MediaTime, spawner: &Spawner, alley: &mut Alley) {
		if self.player(index).state == State::Ready {
			self.start(index, spawner, alley);
		}
		if self.player(index).state != State::Playing {
			self.player_mut(index).pending.clear();
			return;
		}

		let mut moved = None;
		let pending = std::mem::take(&mut self.player_mut(index).pending);
		for control in pending {
			let duration = self.timing(index).duration;
			// The holds borrow `sequences` and the player `players`, so a control reads both while it changes the player.
			let holds = &self.sequences[self.player(index).sequence.0 as usize].loaded.sequence.holds;
			let player = match &mut self.players[index] {
				Entry::Adopted(player) => player,
				Entry::Loading { .. } => unreachable!("only adopted players step"),
			};
			match control {
				SequenceControl::Pause => {
					if player.rate != 0.0 {
						player.paused_rate = player.rate;
					}
					player.rate = 0.0;
				}
				SequenceControl::Resume => player.rate = player.paused_rate,
				SequenceControl::Rate(rate) if rate.is_finite() => player.rate = rate,
				SequenceControl::Rate(_) => {
					log::warn!("A sequence rate was ignored. The most likely cause is a NaN or infinite rate.")
				}
				SequenceControl::Seek(time) => {
					moved = Some((player.time, Motion::Jump));
					player.time = time.clamp(MediaTime::ZERO, duration.max(MediaTime::ZERO));
					player.waiting = None;
				}
				SequenceControl::Release(name) => match holds.iter().position(|hold| hold.name == name) {
					Some(hold) => {
						player.released[hold] = true;
						if player.waiting == Some(hold) {
							player.waiting = None;
						}
					}
					None => log::warn!(
						"Hold '{name}' could not be released. The most likely cause is that the sequence has no hold of that name."
					),
				},
				SequenceControl::Skip => {
					self.skip(index, spawner, alley);
					return;
				}
			}
		}

		// A seek evaluates where it landed; an advance after it moves on from there in the same step.
		if let Some((from, motion)) = moved {
			self.evaluate(index, from, motion, spawner, alley);
		}
		let player = self.player(index);
		let timing = self.timing(index);
		let duration = timing.duration;
		let delta = clock::scaled(delta, player.rate);
		let advanced = clock::advance(player.time, delta, duration, &timing.holds, &player.released);
		let from = player.time;
		self.player_mut(index).time = advanced.time;
		if advanced.time != from {
			self.evaluate(index, from, Motion::Advance, spawner, alley);
			self.fire_markers(index, from, advanced.time);
		}
		if let Some(hold) = advanced.held
			&& self.player(index).waiting != Some(hold)
		{
			self.player_mut(index).waiting = Some(hold);
			let player = self.player(index);
			let name = self.registered(player).loaded.sequence.holds[hold].name.as_str();
			self.held.send(SequenceHeld {
				player: player.handle,
				hold: name.into(),
			});
		}
		if advanced.time == duration && delta > MediaTime::ZERO {
			self.stop(index, StopReason::Finished);
		}
	}

	/// The times of a player's sequence, in ticks.
	fn timing(&self, index: usize) -> &Timing {
		&self.registered(self.player(index)).timing
	}

	/// Spawns a player's cameras, possesses its bound entities, and evaluates time 0.
	fn start(&mut self, index: usize, spawner: &Spawner, alley: &mut Alley) {
		let sequence = &self.registered(self.player(index)).loaded.sequence;
		let player = self.player(index).handle;
		let mut cameras = Vec::with_capacity(sequence.cameras.len());
		for camera in &sequence.cameras {
			let transform = transform_of(&camera.transform);
			#[cfg(feature = "headed")]
			let handle = {
				let mut lens = crate::rendering::Camera::new()
					.with_fov(math::Degrees::new(camera.fov))
					.with_clip_planes(camera.near, camera.far)
					.with_focus_distance(camera.focus_distance)
					.with_sensor_height(camera.sensor_height)
					.with_exposure(camera.exposure);
				if let Some(f_number) = camera.f_number {
					lens.set_f_number(f_number);
				}
				self.world
					.create(lens)
					.with(transform)
					.with(SceneNode::under(player))
					.handle()
			};
			// Headless builds keep the camera's place, so tracks and anchors that follow it still work.
			#[cfg(not(feature = "headed"))]
			let handle = self.world.create(transform).with(SceneNode::under(player)).handle();
			cameras.push(handle);
		}
		self.player_mut(index).cameras = cameras;

		let possessed = self.possessed_by(self.player(index));
		for entity in possessed {
			self.world.factory::<Driven>().derive(entity, Driven::by(player));
		}
		self.player_mut(index).state = State::Playing;
		self.started.send(SequenceStarted {
			player,
			sequence: self.player(index).sequence,
		});
		self.evaluate(index, MediaTime::ZERO, Motion::Start, spawner, alley);
		self.fire_markers(index, MediaTime::from_ticks(-1), MediaTime::ZERO);
	}

	/// The entities `player` possesses: every bound slot but the window, which isn't an entity of the world.
	fn possessed_by(&self, player: &Player) -> SmallVec<[Handle; 8]> {
		let window = self.registered(player).window;
		player
			.bindings
			.iter()
			.enumerate()
			.filter(|(slot, _)| Some(*slot) != window)
			.map(|(_, entity)| *entity)
			.collect()
	}

	/// Publishes the released mark on every entity a player possessed that no other playing player possesses; one
	/// another player still drives is marked as that player's.
	fn release_possession(&self, player: &Player) {
		for entity in self.possessed_by(player) {
			let still = self.players.iter().find_map(|other| match other {
				Entry::Adopted(other)
					if other.handle != player.handle
						&& other.state == State::Playing
						&& self.possessed_by(other).contains(&entity) =>
				{
					Some(other)
				}
				_ => None,
			});
			let mark = still.map_or_else(Driven::released, |other| Driven::by(other.handle));
			self.world.factory::<Driven>().derive(entity, mark);
		}
	}

	/// Fires the required markers ahead, evaluates the duration, and stops as skipped.
	fn skip(&mut self, index: usize, spawner: &Spawner, alley: &mut Alley) {
		let player = self.player(index);
		let from = player.time;
		let registered = self.registered(player);
		for (marker, (time, id)) in registered.loaded.sequence.markers.iter().zip(&registered.timing.markers) {
			if marker.required && *time > from {
				self.markers.send(SequenceMarker {
					player: player.handle,
					marker: *id,
				});
			}
		}
		self.player_mut(index).time = self.timing(index).duration;
		self.evaluate(index, from, Motion::Jump, spawner, alley);
		self.stop(index, StopReason::Skipped);
	}

	/// Stops a player, releasing what it possessed; it keeps what it spawned until the world deletes it.
	fn stop(&mut self, index: usize, reason: StopReason) {
		self.player_mut(index).state = State::Stopped;
		self.release_possession(self.player(index));
		self.stopped.send(SequenceStopped {
			player: self.player(index).handle,
			reason,
		});
	}

	/// Fires the markers a move from `from` to `to` crosses.
	fn fire_markers(&self, index: usize, from: MediaTime, to: MediaTime) {
		let player = self.player(index).handle;
		let markers = &self.timing(index).markers;
		for marker in clock::crossed(markers, from, to) {
			self.markers.send(SequenceMarker {
				player,
				marker: markers[marker].1,
			});
		}
	}

	/// Brings a player's shot and setups in line with its time, cuts the window when the shot changed, then evaluates
	/// every track.
	fn evaluate(&mut self, index: usize, previous: MediaTime, motion: Motion, spawner: &Spawner, alley: &mut Alley) {
		let cut = self.update_shot(index);
		// The shot's setups activate before the cut, so a camera that is a setup's entity exists.
		self.update_setups(index, spawner, alley);
		let shot_camera = cut.and_then(|camera| self.cut(index, camera));

		// The tracks leave the player while they evaluate, so they can read it and the system beside them.
		let mut tracks = std::mem::take(&mut self.player_mut(index).tracks);
		let player = self.player(index);
		for bound in tracks.iter_mut() {
			let target = self.resolve(player, bound.target);
			// A jump shows everything where it lands, and a cut the camera it cuts to.
			let place = motion != Motion::Advance || (target.is_some() && target == shot_camera);
			let mut evaluation = self.evaluation(player, target, motion, place);
			evaluation.previous = previous;
			bound.track.evaluate(&evaluation);
		}
		self.player_mut(index).tracks = tracks;
	}

	/// Picks the shot at the player's time, and returns the target of its camera when the shot changed.
	fn update_shot(&mut self, index: usize) -> Option<Target> {
		let player = self.player(index);
		let registered = self.registered(player);
		let seconds = player.time.as_seconds_f64();
		let current = registered
			.loaded
			.sequence
			.shots
			.iter()
			.rposition(|shot| shot.start <= seconds);
		if current == player.shot {
			return None;
		}
		let camera = registered.shot_cameras[current?]?;
		self.player_mut(index).shot = current;
		Some(camera)
	}

	/// Points the player's window at the camera of the shot it cut to and posts the cut; returns that camera.
	fn cut(&self, index: usize, camera: Target) -> Option<Handle> {
		let player = self.player(index);
		let registered = self.registered(player);
		let shot = player.shot?;
		let window = registered.window.map(|slot| player.bindings[slot]);
		let camera = self.resolve(player, camera);
		#[cfg(feature = "headed")]
		if let (Some(window), Some(camera)) = (window, camera) {
			self.app
				.channel::<crate::rendering::SetWindowCamera>()
				.send(crate::rendering::SetWindowCamera::new(window, camera));
		}
		#[cfg(not(feature = "headed"))]
		let _ = (window, &self.app);
		self.shots.send(SequenceShot {
			player: player.handle,
			index: shot as u32,
			name: registered.loaded.sequence.shots[shot].name.as_str().into(),
		});
		camera
	}

	/// Activates the setups a player's time needs and deactivates the rest, deactivations first.
	fn update_setups(&mut self, index: usize, spawner: &Spawner, alley: &mut Alley) {
		// The scratch leaves the system while it's filled, so it can be written beside the player it reads.
		let mut wanted = std::mem::take(&mut self.wanted);
		let player = self.player(index);
		let registered = self.registered(player);
		let seconds = player.time.as_seconds_f64();
		wanted.clear();
		wanted.resize(registered.loaded.setups.len(), false);
		if let Some(shot) = player.shot
			&& let Some(shot) = registered.loaded.sequence.shots.get(shot)
		{
			for setup in &shot.setups {
				if let Some(slot) = wanted.get_mut(*setup as usize) {
					*slot = true;
				}
			}
		}
		for &(setup, start, end) in &registered.timing.setup_sections {
			if seconds >= start && seconds < end
				&& let Some(slot) = wanted.get_mut(setup)
			{
				*slot = true;
			}
		}

		for (setup, wanted) in wanted.iter().enumerate() {
			if !wanted && let Some(root) = self.player_mut(index).setups[setup].root.take() {
				self.deletes.send(DeleteMessage::new(root));
			}
		}
		for (setup, wanted) in wanted.iter().enumerate() {
			if *wanted && self.player(index).setups[setup].root.is_none() {
				self.activate(index, setup, spawner, alley);
			}
		}
		self.wanted = wanted;
	}

	/// Spawns a setup's prefab under its player and applies its overrides.
	fn activate(&mut self, index: usize, setup: usize, spawner: &Spawner, alley: &mut Alley) {
		let player = self.player(index).handle;
		let registered = self.registered(self.player(index));
		let loaded = &registered.loaded;
		let source = &loaded.setups[setup];
		let root = match source.prefab.as_ref().and_then(|prefab| loaded.prefabs.get(prefab.as_str())) {
			Some(prefab) => {
				let placement = Placement::at(transform_of(&source.transform))
					.under(player)
					.with_parameters(&registered.parameters[setup])
					.and_then(|placement| spawner.spawn(&self.world, prefab, placement, alley));
				match placement {
					Ok(root) => root,
					Err(cause) => {
						log::error!("A setup could not be activated, so the shot plays without it. {cause}");
						// An empty root keeps the setup active, so it isn't spawned again every step.
						self.world.create(SceneNode::under(player)).handle()
					}
				}
			}
			None => self.world.create(SceneNode::under(player)).handle(),
		};
		self.player_mut(index).setups[setup].root = Some(root);

		let mut overrides = std::mem::take(&mut self.player_mut(index).setups[setup].overrides);
		let player = self.player(index);
		for bound in overrides.iter_mut() {
			let evaluation = self.evaluation(player, self.resolve(player, bound.target), Motion::Start, false);
			bound.track.evaluate(&evaluation);
		}
		self.player_mut(index).setups[setup].overrides = overrides;
	}

	/// Returns the entity `target` names for `player` now, or `None` for an inactive setup's entity or no target.
	fn resolve(&self, player: &Player, target: Target) -> Option<Handle> {
		match target {
			Target::None => None,
			Target::Slot(slot) => player.bindings.get(slot).copied(),
			Target::Camera(camera) => player.cameras.get(camera).copied(),
			Target::SetupEntity(setup, entity) => player
				.setups
				.get(setup)
				.and_then(|state| state.root)
				.map(|root| level_entity_handle_from_root(root, entity)),
		}
	}

	/// Builds what a track reads to evaluate at `player`'s time, on the `target` entity it resolved.
	fn evaluation<'a>(&'a self, player: &Player, target: Option<Handle>, motion: Motion, place: bool) -> Evaluation<'a> {
		Evaluation {
			time: player.time,
			previous: player.time,
			motion,
			target,
			player: player.handle,
			place,
			world: &self.world,
			animations: &self.registered(player).loaded.animations,
			skeletons: &self.registered(player).loaded.skeletons,
			latest: &self.latest,
			transforms: &self.transforms,
			placements: &self.placements,
		}
	}
}

/// Resolves a track's `slot` reference in `loaded`: a slot, a sequence camera, or `setup/id`.
fn target(loaded: &LoadedSequence, reference: &str) -> Result<Target, String> {
	let source = &loaded.sequence;
	if let Some((setup, id)) = reference.split_once('/') {
		let index = source
			.setups
			.iter()
			.position(|named| named.name == setup)
			.ok_or_else(|| format!("The most likely cause is that '{reference}' names no setup. Fix the reference."))?;
		let prefab = loaded.setups[index]
			.prefab
			.as_ref()
			.and_then(|prefab| loaded.prefabs.get(prefab.as_str()))
			.ok_or_else(|| {
				format!(
					"The most likely cause is that setup '{setup}' spawns no prefab, so '{reference}' names nothing. Give the setup a prefab."
				)
			})?;
		let entity = prefab.entity_index(id).ok_or_else(|| {
			format!(
				"The most likely cause is that setup '{setup}''s prefab has no entity with the id '{id}'. Fix the reference or the prefab."
			)
		})?;
		return Ok(Target::SetupEntity(index, entity));
	}
	if let Some(slot) = source.slots.iter().position(|slot| slot == reference) {
		return Ok(Target::Slot(slot));
	}
	source
		.cameras
		.iter()
		.position(|camera| camera.name == reference)
		.map(Target::Camera)
		.ok_or_else(|| {
			format!("The most likely cause is that '{reference}' names no slot, camera, or setup. Fix the reference.")
		})
}

/// The `Timing` struct holds a registered sequence's times in ticks and its setup sections resolved, computed once
/// so steps read them without parsing or allocating.
struct Timing {
	duration: MediaTime,
	/// Hold times, ascending.
	holds: Vec<MediaTime>,
	/// Marker times, ascending, beside the markers' identifiers.
	markers: Vec<(MediaTime, SequenceMarkerId)>,
	/// Each `setup` track section as the setup's index, its start, and its end, in seconds.
	setup_sections: Vec<(usize, f64, f64)>,
}

impl Timing {
	fn of(sequence: &resource_management::resources::sequence::Sequence) -> Self {
		let markers: Vec<_> = sequence
			.markers
			.iter()
			.map(|marker| {
				(
					non_negative_media_time(marker.time),
					SequenceMarkerId::named(&marker.name),
				)
			})
			.collect();
		let setup_sections = sequence
			.setup_sections
			.iter()
			.map(|section| (section.setup as usize, section.start, section.end))
			.collect();
		Self {
			duration: non_negative_media_time(sequence.duration),
			holds: sequence
				.holds
				.iter()
				.map(|hold| non_negative_media_time(hold.time))
				.collect(),
			markers,
			setup_sections,
		}
	}
}

/// Converts a sequence timestamp in seconds into a non-negative [`MediaTime`], clamping NaN, negative, and overflowing
/// values safely instead of panicking.
fn non_negative_media_time(seconds: f64) -> MediaTime {
	if !seconds.is_finite() || seconds <= 0.0 {
		return MediaTime::ZERO;
	}
	let ticks = (seconds * MediaTime::TICKS_PER_SECOND as f64).round();
	if ticks >= i64::MAX as f64 {
		MediaTime::MAX
	} else {
		MediaTime::from_ticks(ticks as i64)
	}
}

/// Turns a baked transform into the engine's through the checks a level's transform passes, the identity for one
/// that doesn't fit.
fn transform_of(source: &resource_management::resources::sequence::SequenceTransform) -> Transform {
	Transform::try_from(SerializableTransform {
		position: source.position,
		scale: source.scale,
		orientation: source.orientation,
	})
	.unwrap_or_else(|_| Transform::identity())
}

// Controls travel as targeted messages on the scope, so `world.set(control).on(player)` addresses a player.
impl Publisher<CreateMessage<SequenceControl>> for MessageScope {
	fn publish(&self, message: CreateMessage<SequenceControl>) {
		self.channel().send(message);
	}
}

impl TargetedMessagePublisher<SequenceControl> for MessageScope {
	type Message = CreateMessage<SequenceControl>;
}

#[cfg(test)]
mod tests {
	use super::non_negative_media_time;
	use crate::MediaTime;

	#[test]
	fn non_negative_media_time_sanitizes_negative_nan_and_overflowing_durations() {
		assert_eq!(non_negative_media_time(-5.0), MediaTime::ZERO);
		assert_eq!(non_negative_media_time(f64::NAN), MediaTime::ZERO);
		assert_eq!(non_negative_media_time(f64::INFINITY), MediaTime::ZERO);
		assert_eq!(non_negative_media_time(f64::NEG_INFINITY), MediaTime::ZERO);
		assert_eq!(non_negative_media_time(1e30), MediaTime::MAX);
		assert_eq!(non_negative_media_time(2.0), MediaTime::from_seconds(2));
	}
}
