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
		space::{Driven, PlaceTransformation, Transform, TransformationUpdate},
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
	sequences: Vec<LoadedSequence>,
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
	players: Vec<Player>,
	/// Players whose sequence is loading, in creation order.
	waiting: Vec<Waiting>,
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

/// The `Waiting` struct is a player created before the sequence it names was loaded.
struct Waiting {
	handle: Handle,
	request: SequencePlayer,
	/// Controls sent while it waited, applied once it plays.
	pending: SmallVec<[SequenceControl; 2]>,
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
			players: Vec::new(),
			waiting: Vec::new(),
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
	pub fn register(&mut self, mut sequence: LoadedSequence) -> SequenceId {
		sequence.timing = Timing::of(&sequence.sequence);
		let id = SequenceId(self.sequences.len() as u32);
		self.sequences.push(sequence);
		id
	}

	/// Moves every player by the step and publishes what changed before returning. `spawner` spawns the prefabs of
	/// the setups the step activates; pass the one the application spawns its levels with.
	///
	/// Deleted players stop and created ones join first; then each player applies its controls, starts or advances,
	/// and evaluates.
	pub fn step(&mut self, time: Time, spawner: &Spawner) {
		self.latest.update();
		self.retire_deleted();
		self.receive_loads();
		self.adopt_created();
		self.request_loads();
		self.queue_controls();
		for index in 0..self.players.len() {
			self.step_player(index, time.delta(), spawner);
		}
	}

	/// Stops the players of deleted entities: their tracks release, and what they spawned is deleted.
	fn retire_deleted(&mut self) {
		while let Some(deletion) = self.deletions.read() {
			let deleted = *deletion.handle();
			if let Some(waiting) = self.waiting.iter().position(|waiting| waiting.handle == deleted) {
				self.waiting.remove(waiting);
				self.stopped.send(SequenceStopped {
					player: deleted,
					reason: StopReason::Stopped,
				});
				continue;
			}
			let Some(index) = self.players.iter().position(|player| player.handle == deleted) else {
				continue;
			};
			let mut player = self.players.swap_remove(index);
			let deletes = self.world.channel::<DeleteMessage>();
			{
				let evaluation = self.evaluation(&player, Target::None, Motion::Jump, false);
				for bound in player.tracks.iter_mut() {
					bound.track.release(&evaluation);
				}
			}
			for setup in &mut player.setups {
				if let Some(root) = setup.root.take() {
					deletes.send(DeleteMessage::new(root));
				}
			}
			for camera in player.cameras.drain(..) {
				deletes.send(DeleteMessage::new(camera));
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
			self.players.retain(|known| known.handle != handle);
			self.waiting.retain(|known| known.handle != handle);
			// A sequence named by resource ID and not registered yet loads first.
			if let SequenceRef::Resource(id) = &request.sequence
				&& self.resolve_sequence(&request.sequence).is_none()
			{
				if !self.loads.iter().any(|(loading, _)| loading == id) {
					self.loads.push((id.to_string(), false));
				}
				self.waiting.push(Waiting {
					handle,
					request,
					pending: SmallVec::new(),
				});
				continue;
			}
			self.join(handle, &request, SmallVec::new());
		}
	}

	/// Adopts a player whose sequence is registered, or stops it as failed with the cause logged.
	fn join(&mut self, handle: Handle, request: &SequencePlayer, pending: SmallVec<[SequenceControl; 2]>) {
		match self.adopt(handle, request) {
			Ok(mut player) => {
				player.pending = pending;
				self.players.push(player);
			}
			Err(cause) => self.fail(handle, &cause),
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

	/// Ends the load of `id`: registers the sequence and adopts its waiting players, or fails them.
	fn finish_load(&mut self, id: &str, loaded: Result<LoadedSequence, String>) {
		self.loads.retain(|(loading, _)| loading != id);
		let loaded = loaded.map(|loaded| self.register(loaded));
		let mut index = 0;
		while index < self.waiting.len() {
			if !matches!(&self.waiting[index].request.sequence, SequenceRef::Resource(named) if named == id) {
				index += 1;
				continue;
			}
			let waiting = self.waiting.remove(index);
			match &loaded {
				Ok(_) => self.join(waiting.handle, &waiting.request, waiting.pending),
				Err(cause) => self.fail(waiting.handle, cause),
			}
		}
	}

	/// Resolves a player's sequence, bindings, and track targets, and decodes its tracks and overrides.
	fn adopt(&self, handle: Handle, request: &SequencePlayer) -> Result<Player, String> {
		let sequence = match &request.sequence {
			SequenceRef::Id(id) => (id.0 as usize) < self.sequences.len(),
			SequenceRef::Resource(_) => true,
		}
		.then(|| self.resolve_sequence(&request.sequence))
		.flatten()
		.ok_or_else(|| {
			"The most likely cause is that its sequence isn't registered. Load the sequence and register it with `SequenceSystem::register` before creating players of it.".to_string()
		})?;
		let loaded = &self.sequences[sequence.0 as usize];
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
		};
		let decode = |track: &resource_management::resources::sequence::Track, form| -> Result<Bound, String> {
			let payload: serde_json::Value = serde_json::from_str(&track.payload)
				.map_err(|error| format!("The most likely cause is a corrupt bake ({error}). Bake the sequence again."))?;
			let target = match &track.slot {
				Some(reference) => self.target(loaded, reference)?,
				None => Target::None,
			};
			let track = self
				.kinds
				.decode(&track.kind, &payload, &decoding(form))
				.map_err(|cause| format!("A `{}` track doesn't fit its kind. {cause}", track.kind))?;
			Ok(Bound { track, target })
		};

		// The `setup` kind is the format's own: the system activates setups itself.
		let tracks = source
			.tracks
			.iter()
			.filter(|track| track.kind != "setup")
			.map(|track| decode(track, Form::Track))
			.collect::<Result<Vec<_>, _>>()?;
		let setups = loaded
			.setups
			.iter()
			.map(|setup| {
				Ok(SetupState {
					overrides: setup
						.overrides
						.iter()
						.map(|track| decode(track, Form::Override))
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

	/// Returns the registered sequence `reference` names; a resource ID names the latest registered under it.
	fn resolve_sequence(&self, reference: &SequenceRef) -> Option<SequenceId> {
		match reference {
			SequenceRef::Id(id) => Some(*id),
			SequenceRef::Resource(id) => self
				.sequences
				.iter()
				.rposition(|loaded| loaded.id.as_deref() == Some(id))
				.map(|index| SequenceId(index as u32)),
		}
	}

	/// Resolves a track's `slot` reference: a slot, a sequence camera, or `setup/id`.
	fn target(&self, loaded: &LoadedSequence, reference: &str) -> Result<Target, String> {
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
				.and_then(|prefab| loaded.prefabs.get(prefab))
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

	/// Hands every control sent since the last step to its player.
	fn queue_controls(&mut self) {
		while let Some(message) = self.controls.read() {
			let target = message.handle();
			if let Some(player) = self.players.iter_mut().find(|player| player.handle == target) {
				player.pending.push(message.into_data());
				continue;
			}
			match self.waiting.iter_mut().find(|waiting| waiting.handle == target) {
				Some(waiting) => waiting.pending.push(message.into_data()),
				None => log::warn!(
					"A sequence control was ignored. The most likely cause is that it was sent to an entity that isn't a playing sequence player."
				),
			}
		}
	}

	/// Starts or advances one player, applying its controls first.
	fn step_player(&mut self, index: usize, delta: MediaTime, spawner: &Spawner) {
		if self.players[index].state == State::Ready {
			self.start(index, spawner);
		}
		if self.players[index].state != State::Playing {
			self.players[index].pending.clear();
			return;
		}

		let mut moved = None;
		let pending = std::mem::take(&mut self.players[index].pending);
		for control in pending {
			let player = &mut self.players[index];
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
					let duration = self.duration(index);
					let player = &mut self.players[index];
					moved = Some((player.time, Motion::Jump));
					player.time = time.clamp(MediaTime::ZERO, duration);
					player.waiting = None;
				}
				SequenceControl::Release(name) => {
					let holds = &self.sequences[player.sequence.0 as usize].sequence.holds;
					match holds.iter().position(|hold| hold.name == name) {
						Some(hold) => {
							player.released[hold] = true;
							if player.waiting == Some(hold) {
								player.waiting = None;
							}
						}
						None => log::warn!(
							"Hold '{name}' could not be released. The most likely cause is that the sequence has no hold of that name."
						),
					}
				}
				SequenceControl::Skip => {
					self.skip(index, spawner);
					return;
				}
			}
		}

		// A seek evaluates where it landed; an advance after it moves on from there in the same step.
		if let Some((from, motion)) = moved {
			self.evaluate(index, from, motion, spawner);
		}
		let player = &self.players[index];
		let timing = self.timing(index);
		let duration = timing.duration;
		let delta = clock::scaled(delta, player.rate);
		let advanced = clock::advance(player.time, delta, duration, &timing.holds, &player.released);
		let from = player.time;
		self.players[index].time = advanced.time;
		if advanced.time != from {
			self.evaluate(index, from, Motion::Advance, spawner);
			self.fire_markers(index, from, advanced.time);
		}
		if let Some(hold) = advanced.held
			&& self.players[index].waiting != Some(hold)
		{
			self.players[index].waiting = Some(hold);
			let name = self.sequences[self.players[index].sequence.0 as usize].sequence.holds[hold]
				.name
				.as_str();
			self.held.send(SequenceHeld {
				player: self.players[index].handle,
				hold: name.into(),
			});
		}
		if advanced.time == duration && delta > MediaTime::ZERO {
			self.stop(index, StopReason::Finished);
		}
	}

	/// The times of a player's sequence, in ticks.
	fn timing(&self, index: usize) -> &Timing {
		&self.sequences[self.players[index].sequence.0 as usize].timing
	}

	/// The sequence's duration in ticks.
	fn duration(&self, index: usize) -> MediaTime {
		self.timing(index).duration
	}

	/// Spawns a player's cameras, possesses its bound entities, and evaluates time 0.
	fn start(&mut self, index: usize, spawner: &Spawner) {
		let sequence = &self.sequences[self.players[index].sequence.0 as usize].sequence;
		let player = self.players[index].handle;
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
		self.players[index].cameras = cameras;

		let possessed = self.possessed_by(&self.players[index]);
		for entity in possessed {
			self.world.factory::<Driven>().derive(entity, Driven::by(player));
		}
		self.players[index].state = State::Playing;
		self.started.send(SequenceStarted {
			player,
			sequence: self.players[index].sequence,
		});
		self.evaluate(index, MediaTime::ZERO, Motion::Start, spawner);
		self.fire_markers(index, MediaTime::from_ticks(-1), MediaTime::ZERO);
	}

	/// The entities `player` possesses: every bound slot but the window, which isn't an entity of the world.
	fn possessed_by(&self, player: &Player) -> SmallVec<[Handle; 8]> {
		let slots = &self.sequences[player.sequence.0 as usize].sequence.slots;
		slots
			.iter()
			.zip(&player.bindings)
			.filter(|(slot, _)| *slot != WINDOW)
			.map(|(_, entity)| *entity)
			.collect()
	}

	/// Publishes the released mark on every entity a player possessed that no other playing player possesses; one
	/// another player still drives is marked as that player's.
	fn release_possession(&self, player: &Player) {
		for entity in self.possessed_by(player) {
			let still = self.players.iter().find(|other| {
				other.handle != player.handle && other.state == State::Playing && self.possessed_by(other).contains(&entity)
			});
			let mark = still.map_or_else(Driven::released, |other| Driven::by(other.handle));
			self.world.factory::<Driven>().derive(entity, mark);
		}
	}

	/// Fires the required markers ahead, evaluates the duration, and stops as skipped.
	fn skip(&mut self, index: usize, spawner: &Spawner) {
		let duration = self.duration(index);
		let from = self.players[index].time;
		let player = self.players[index].handle;
		let loaded = &self.sequences[self.players[index].sequence.0 as usize];
		for (marker, (time, id)) in loaded.sequence.markers.iter().zip(&loaded.timing.markers) {
			if marker.required && *time > from {
				self.markers.send(SequenceMarker { player, marker: *id });
			}
		}
		self.players[index].time = duration;
		self.evaluate(index, from, Motion::Jump, spawner);
		self.stop(index, StopReason::Skipped);
	}

	/// Stops a player, releasing what it possessed; it keeps what it spawned until the world deletes it.
	fn stop(&mut self, index: usize, reason: StopReason) {
		self.players[index].state = State::Stopped;
		self.release_possession(&self.players[index]);
		self.stopped.send(SequenceStopped {
			player: self.players[index].handle,
			reason,
		});
	}

	/// Fires the markers a move from `from` to `to` crosses.
	fn fire_markers(&self, index: usize, from: MediaTime, to: MediaTime) {
		let player = &self.players[index];
		let timing = self.timing(index);
		for marker in clock::crossed(&timing.marker_times, from, to) {
			self.markers.send(SequenceMarker {
				player: player.handle,
				marker: timing.markers[marker].1,
			});
		}
	}

	/// Brings a player's shot and setups in line with its time, then evaluates every track.
	fn evaluate(&mut self, index: usize, previous: MediaTime, motion: Motion, spawner: &Spawner) {
		let cut = self.update_shot(index, spawner);
		self.update_setups(index, spawner);

		// The tracks leave the player while they evaluate, so they can read it and the system beside them.
		let mut tracks = std::mem::take(&mut self.players[index].tracks);
		let player = &self.players[index];
		let shot_camera = cut.and_then(|camera| self.resolve(player, camera));
		for bound in tracks.iter_mut() {
			let target = self.resolve(player, bound.target);
			// A jump shows everything where it lands, and a cut the camera it cuts to.
			let place = motion != Motion::Advance || (target.is_some() && target == shot_camera);
			let mut evaluation = self.evaluation(player, bound.target, motion, place);
			evaluation.previous = previous;
			bound.track.evaluate(&evaluation);
		}
		self.players[index].tracks = tracks;
	}

	/// Cuts to the shot at the player's time when it changed, and returns the target of the camera it cut to.
	fn update_shot(&mut self, index: usize, spawner: &Spawner) -> Option<Target> {
		let player = &self.players[index];
		let loaded = &self.sequences[player.sequence.0 as usize];
		let shots = &loaded.sequence.shots;
		let seconds = player.time.as_seconds_f64();
		let current = shots.iter().rposition(|shot| shot.start <= seconds);
		if current == player.shot {
			return None;
		}
		let shot = &shots[current?];
		let camera = self.target(loaded, &shot.camera).ok()?;
		let window = loaded
			.sequence
			.slots
			.iter()
			.position(|slot| slot == WINDOW)
			.map(|slot| player.bindings[slot]);
		let shot_message = SequenceShot {
			player: player.handle,
			index: current? as u32,
			name: shot.name.as_str().into(),
		};
		self.players[index].shot = current;
		// The shot's setups activate before the cut, so a camera that is a setup's entity exists.
		self.update_setups(index, spawner);
		let camera_handle = self.resolve(&self.players[index], camera);
		#[cfg(feature = "headed")]
		if let (Some(window), Some(camera)) = (window, camera_handle) {
			self.app
				.channel::<crate::rendering::SetWindowCamera>()
				.send(crate::rendering::SetWindowCamera::new(window, camera));
		}
		#[cfg(not(feature = "headed"))]
		let _ = (window, camera_handle, &self.app);
		self.shots.send(shot_message);
		Some(camera)
	}

	/// Activates the setups a player's time needs and deactivates the rest, deactivations first.
	fn update_setups(&mut self, index: usize, spawner: &Spawner) {
		let player = &self.players[index];
		let loaded = &self.sequences[player.sequence.0 as usize];
		let seconds = player.time.as_seconds_f64();
		self.wanted.clear();
		self.wanted.resize(loaded.setups.len(), false);
		if let Some(shot) = player.shot {
			for setup in &loaded.sequence.shots[shot].setups {
				self.wanted[*setup as usize] = true;
			}
		}
		for (setup, start, end) in &loaded.timing.setup_sections {
			if seconds >= *start && seconds < *end {
				self.wanted[*setup] = true;
			}
		}

		let deletes = self.world.channel::<DeleteMessage>();
		for (setup, wanted) in self.wanted.iter().enumerate() {
			let state = &mut self.players[index].setups[setup];
			if !wanted && let Some(root) = state.root.take() {
				deletes.send(DeleteMessage::new(root));
			}
		}
		for setup in 0..self.wanted.len() {
			if self.wanted[setup] && self.players[index].setups[setup].root.is_none() {
				self.activate(index, setup, spawner);
			}
		}
	}

	/// Spawns a setup's prefab under its player and applies its overrides.
	fn activate(&mut self, index: usize, setup: usize, spawner: &Spawner) {
		let player = self.players[index].handle;
		let loaded = &self.sequences[self.players[index].sequence.0 as usize];
		let source = &loaded.setups[setup];
		let root = match source.prefab.as_ref().and_then(|prefab| loaded.prefabs.get(prefab)) {
			Some(prefab) => {
				let parameters: serde_json::Value =
					serde_json::from_str(&source.parameters).unwrap_or(serde_json::Value::Object(Default::default()));
				let placement = Placement::at(transform_of(&source.transform))
					.under(player)
					.with_parameters(&parameters)
					.and_then(|placement| spawner.spawn(&self.world, prefab, placement));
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
		self.players[index].setups[setup].root = Some(root);

		let mut overrides = std::mem::take(&mut self.players[index].setups[setup].overrides);
		for bound in overrides.iter_mut() {
			let evaluation = self.evaluation(&self.players[index], bound.target, Motion::Start, false);
			bound.track.evaluate(&evaluation);
		}
		self.players[index].setups[setup].overrides = overrides;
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

	/// Builds what a track reads to evaluate at `player`'s time.
	fn evaluation<'a>(&'a self, player: &Player, target: Target, motion: Motion, place: bool) -> Evaluation<'a> {
		Evaluation {
			time: player.time,
			previous: player.time,
			motion,
			target: self.resolve(player, target),
			player: player.handle,
			place,
			world: &self.world,
			animations: &self.sequences[player.sequence.0 as usize].animations,
			latest: &self.latest,
			transforms: &self.transforms,
			placements: &self.placements,
		}
	}
}

/// The `Timing` struct holds a registered sequence's times in ticks and its setup sections resolved, computed once
/// so steps read them without parsing or allocating.
#[derive(Default)]
pub(crate) struct Timing {
	duration: MediaTime,
	/// Hold times, ascending.
	holds: Vec<MediaTime>,
	/// Marker times, ascending, beside the markers' identifiers.
	marker_times: Vec<MediaTime>,
	markers: Vec<(MediaTime, SequenceMarkerId)>,
	/// Each `setup` track section as the setup's index, its start, and its end, in seconds.
	setup_sections: Vec<(usize, f64, f64)>,
}

impl Timing {
	fn of(sequence: &resource_management::resources::sequence::Sequence) -> Self {
		#[derive(serde::Deserialize)]
		struct Sections {
			sections: Vec<Section>,
		}
		#[derive(serde::Deserialize)]
		struct Section {
			setup: String,
			start: f64,
			end: f64,
		}
		let markers: Vec<_> = sequence
			.markers
			.iter()
			.map(|marker| {
				(
					MediaTime::from_seconds_f64(marker.time),
					SequenceMarkerId::named(&marker.name),
				)
			})
			.collect();
		// Baking checked every section, so one that doesn't read is from a sequence built some other way; skip it.
		let setup_sections = sequence
			.tracks
			.iter()
			.filter(|track| track.kind == "setup")
			.filter_map(|track| serde_json::from_str::<Sections>(&track.payload).ok())
			.flat_map(|sections| sections.sections)
			.filter_map(|section| {
				let index = sequence.setups.iter().position(|named| named.name == section.setup)?;
				Some((index, section.start, section.end))
			})
			.collect();
		Self {
			duration: MediaTime::from_seconds_f64(sequence.duration),
			holds: sequence
				.holds
				.iter()
				.map(|hold| MediaTime::from_seconds_f64(hold.time))
				.collect(),
			marker_times: markers.iter().map(|(time, _)| *time).collect(),
			markers,
			setup_sections,
		}
	}
}

/// Turns a baked transform into the engine's, the identity for one that doesn't fit.
fn transform_of(source: &resource_management::resources::sequence::SequenceTransform) -> Transform {
	let [x, y, z] = source.position;
	let [sx, sy, sz] = source.scale;
	let [qx, qy, qz, qw] = source.orientation;
	let orientation = math::Orientation::try_from_maths(math::Quaternion::new(qx, qy, qz, qw))
		.unwrap_or_else(|_| Transform::identity().get_orientation());
	Transform::new(math::Point::new(x, y, z), math::Scale::new(sx, sy, sz), orientation)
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
