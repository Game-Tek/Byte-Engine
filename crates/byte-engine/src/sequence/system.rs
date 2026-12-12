//! The sequence system an application steps with its simulation: it adopts players, moves their clocks, cuts shots,
//! activates setups, evaluates tracks, and posts what happened, as the sequences reference specifies.

use smallvec::SmallVec;

use super::{
	LoadedSequence, SequenceControl, SequenceHeld, SequenceId, SequenceMarker, SequenceMarkerId, SequencePlayer, SequenceRef,
	SequenceShot, SequenceStarted, SequenceStopped, Sequenced, StopReason, clock,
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
		SceneNode, Spawner,
		level::{Placement, level_entity_handle_from_root},
	},
	simulation::{
		space::{PlaceTransformation, Transform, TransformationUpdate},
		time::Time,
	},
};

/// The slot a sequence with shots cuts the window of.
const WINDOW: &str = "window";

/// The `SequenceSystem` struct plays the sequence players of a world scope, so cutscenes drive the world's entities
/// on the simulation's clock.
///
/// Create it with [`Self::new`] before the players and the entities they bind, [register](Self::register) the
/// sequences to play, then call [`Self::step`] once per simulation step: after gameplay tasks poll, so a task that
/// creates a player starts it that step, and before animation and physics step, so they read what it published.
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
	/// Scratch for the setups a time needs active, kept so steps allocate nothing.
	wanted: Vec<bool>,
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
	/// Creates the system for the players created on `world` from now on.
	///
	/// `app` is the application's message scope, which carries window camera changes; `kinds` decodes tracks, usually
	/// [`TrackKinds::with_engine_kinds`] plus the application's.
	pub fn new(world: &MessageScope, app: &MessageScope, kinds: TrackKinds) -> Self {
		Self {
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
			wanted: Vec::new(),
		}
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
		self.adopt_created();
		self.queue_controls();
		for index in 0..self.players.len() {
			self.step_player(index, time.delta(), spawner);
		}
	}

	/// Stops the players of deleted entities: their tracks release, and what they spawned is deleted.
	fn retire_deleted(&mut self) {
		while let Some(deletion) = self.deletions.read() {
			let deleted = *deletion.handle();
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
			match self.adopt(handle, &request) {
				Ok(player) => {
					// One created again on a handle replaces the previous one.
					self.players.retain(|known| known.handle != handle);
					self.players.push(player);
				}
				Err(cause) => {
					log::error!("Sequence player could not start. {cause}");
					self.stopped.send(SequenceStopped {
						player: handle,
						reason: StopReason::Failed,
					});
				}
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
				.map(|(_, entity)| *entity);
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
			match self.players.iter_mut().find(|player| player.handle == target) {
				Some(player) => player.pending.push(message.into_data()),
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

		let possessed = self.possessed(index);
		for entity in possessed {
			self.world.factory::<Sequenced>().derive(entity, Sequenced::by(player));
		}
		self.players[index].state = State::Playing;
		self.started.send(SequenceStarted {
			player,
			sequence: self.players[index].sequence,
		});
		self.evaluate(index, MediaTime::ZERO, Motion::Start, spawner);
		self.fire_markers(index, MediaTime::from_ticks(-1), MediaTime::ZERO);
	}

	/// The entities a player possesses: every bound slot but the window, which isn't an entity of the world.
	fn possessed(&self, index: usize) -> SmallVec<[Handle; 8]> {
		let player = &self.players[index];
		let slots = &self.sequences[player.sequence.0 as usize].sequence.slots;
		slots
			.iter()
			.zip(&player.bindings)
			.filter(|(slot, _)| *slot != WINDOW)
			.map(|(_, entity)| *entity)
			.collect()
	}

	/// Publishes the released mark on every entity a player possessed.
	fn release_possession(&self, player: &Player) {
		let slots = &self.sequences[player.sequence.0 as usize].sequence.slots;
		for (slot, entity) in slots.iter().zip(&player.bindings) {
			if slot != WINDOW {
				self.world.factory::<Sequenced>().derive(*entity, Sequenced::released());
			}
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
