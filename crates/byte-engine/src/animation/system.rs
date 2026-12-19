//! The animation system an application steps on its world scope: it plays every animator's graph and posts each
//! one's pose and root motion, as the animation reference's Animators section specifies.

#![cfg_attr(
	test,
	expect(
		clippy::disallowed_types,
		reason = "Not given one owner yet; see \"Give the remaining shared state one owner\" in todo.md"
	)
)]

#[cfg(feature = "headed")]
use crate::rendering::UpdatePose;
use crate::{
	animation::{
		AnimationEventId, AnimationSequence, RootMotionDelta,
		graph::{
			AnimationGraph, AnimationGraphPlayer, AnimationLayerRequest, AnimationPool, AnimationRequest, AnimationStateId,
			RootMotionSettings,
		},
		sequenced::SequencedPose,
	},
	core::{
		execution::alley::Alley,
		factory::CreateMessage,
		handle::Handle,
		messaging::channel::{Channel, DefaultChannel},
		messaging::listener::{DefaultListener, Listener},
		messaging::message::{DeleteMessage, Message},
		messaging::message_bus::MessageScope,
		messaging::publisher::Publisher,
		messaging::targeted_message::TargetedMessagePublisher,
	},
	gameplay::Anchor,
	simulation::{
		space::{ParentedTransformationUpdate, Transform, UnparentTransformation},
		time::Time,
	},
};

/// The `Animator` struct is the request to play one graph on one entity, created through the world under the handle
/// of the entity it poses, usually a skinned renderable.
///
/// Build it with [`Self::new`] and the ID [`AnimationSystem::register`] returned for its graph, then create it with
/// the entity, as in `world.create(mesh).with(Animator::new(graph))`. Next, send the states to play with
/// `world.set(request).on(handle)` and read the root motion the system posts.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Animator {
	graph: std::num::NonZeroU64,
	root_motion: Option<RootMotionSettings<'static>>,
}

impl Animator {
	/// Plays the graph the system registered under `graph`.
	pub fn new(graph: AnimationGraphId) -> Self {
		Self {
			graph: graph.0,
			root_motion: None,
		}
	}

	/// Extracts root motion from the pose as `settings` say; see [`RootMotionSettings`].
	pub const fn with_root_motion(mut self, settings: RootMotionSettings<'static>) -> Self {
		self.root_motion = Some(settings);
		self
	}
}

/// The `AnimationGraphId` struct names a graph an [`AnimationSystem`] owns, so animators and the application refer to
/// it without holding it.
///
/// Get one from [`AnimationSystem::register`], then pass it to [`Animator::new`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(transparent)]
pub struct AnimationGraphId(std::num::NonZeroU64);

const _: () = assert!(size_of::<Option<AnimationGraphId>>() == size_of::<u64>());

/// The `Bone` struct is the source side of an [`Anchor`] that follows a node of an animated entity's skeleton, like a
/// weapon held in a hand.
///
/// Create the anchor on the world scope with `world.create(Anchor::new(Bone::new(character, "RightHand"), weapon))`.
/// The [`AnimationSystem`] adopts it and keeps the weapon on the node as the character's animator poses it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Bone {
	owner: Handle,
	name: &'static str,
}

impl Bone {
	/// Names the node `name` of the skeleton the animator on `owner` poses.
	pub const fn new(owner: Handle, name: &'static str) -> Self {
		Self { owner, name }
	}

	/// Returns the animated entity.
	pub const fn owner(&self) -> Handle {
		self.owner
	}

	/// Returns the node's name.
	pub const fn name(&self) -> &'static str {
		self.name
	}
}

/// The `BoneAnchorError` enum says why a bone anchor was rejected, so the report names the anchor's node.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BoneAnchorError {
	/// No node of the canonical skeleton has the name.
	BoneAnchorNodeNotFound { name: &'static str },
	/// Several nodes of the canonical skeleton have the name.
	DuplicateBoneAnchorNodeName { name: &'static str },
}

impl std::fmt::Display for BoneAnchorError {
	fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
		match self {
			Self::BoneAnchorNodeNotFound { name } => write!(
				formatter,
				"Bone anchor node `{name}` was not found. The most likely cause is a node name that differs from the one in the animator's canonical skeleton, the skeleton of its graph's initial clip."
			),
			Self::DuplicateBoneAnchorNodeName { name } => write!(
				formatter,
				"Bone anchor node `{name}` is ambiguous. The most likely cause is a canonical skeleton with several nodes of that name, which the source file should rename."
			),
		}
	}
}

impl std::error::Error for BoneAnchorError {}

impl BoneAnchorError {
	/// Names why `name` found no single node.
	fn from_lookup(lookup: crate::animation::math::NodeLookup, name: &'static str) -> Self {
		match lookup {
			crate::animation::math::NodeLookup::Missing => Self::BoneAnchorNodeNotFound { name },
			crate::animation::math::NodeLookup::Duplicate => Self::DuplicateBoneAnchorNodeName { name },
		}
	}
}

/// The `BoneAnchorSlot` struct keeps one adopted bone anchor and the node its name resolved to.
struct BoneAnchorSlot {
	anchor: Anchor<Bone, Handle>,
	/// The node the name resolved to in the canonical skeleton of the graph it names, or `None` when the name was
	/// rejected there. A different graph, after the owner's animator is replaced, resolves it again.
	node: Option<(std::num::NonZeroU64, Option<u32>)>,
}

/// The `RootMotionUpdate` struct carries the root motion a step extracted for one animator, for the code that owns
/// the entity to move it by. The system never moves an entity itself.
///
/// Listen on the scope's `channel::<RootMotionUpdate>()` and read the updates right
/// after [`AnimationSystem::step`], so the transform you write matches the pose that frame draws.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RootMotionUpdate {
	handle: Handle,
	delta: RootMotionDelta,
	state: Option<AnimationStateId>,
	waiting_for: Option<AnimationStateId>,
}

impl RootMotionUpdate {
	/// Returns the entity the animator poses.
	pub const fn handle(&self) -> Handle {
		self.handle
	}

	/// Returns the step's root motion delta, in the entity's object space; the identity for an animator without root
	/// motion settings.
	pub const fn delta(&self) -> RootMotionDelta {
		self.delta
	}

	/// Returns the state playing after the step, so a route taken this step, like a turn clip handing over, can be
	/// acted on with the pose it produced.
	pub const fn state(&self) -> Option<AnimationStateId> {
		self.state
	}

	/// Returns the requested state whose route waits for a moment of the playing clip, such as a frame, or `None`
	/// when no route waits.
	pub const fn waiting_for(&self) -> Option<AnimationStateId> {
		self.waiting_for
	}
}

impl Message for RootMotionUpdate {}

/// The `AnimationEvent` struct tells gameplay that an animator's playback passed a named moment of its clip, such as
/// a foot landing, so it can play a footstep or spawn dust at that moment.
///
/// Name the moments in the clip's sidecar with the [`events` setting](/docs/reference/assets#clip-events). Listen on
/// the scope's `channel::<AnimationEvent>()` and read the events right after [`AnimationSystem::step`], next to the
/// [`RootMotionUpdate`] of the same animator; compare [`Self::event`] with an [`AnimationEventId`] built from the
/// name. Which clip fires during blends and transitions is in the
/// [animation reference](/docs/reference/animation/animators#events).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AnimationEvent {
	handle: Handle,
	event: AnimationEventId,
	state: AnimationStateId,
	weight: f32,
}

impl AnimationEvent {
	/// Returns the entity the animator poses.
	pub const fn handle(&self) -> Handle {
		self.handle
	}

	/// Returns which event fired.
	pub const fn event(&self) -> AnimationEventId {
		self.event
	}

	/// Returns the state whose clip fired the event.
	pub const fn state(&self) -> AnimationStateId {
		self.state
	}

	/// Returns how much the clip that fired contributes to the pose, from 0 to 1, for scaling an effect like a
	/// footstep's loudness.
	pub const fn weight(&self) -> f32 {
		self.weight
	}
}

impl Message for AnimationEvent {}

// Requests and look targets travel as targeted messages on the scope, so `world.set(request).on(handle)` addresses
// an animator.
impl Publisher<CreateMessage<AnimationRequest>> for MessageScope {
	fn publish(&self, message: CreateMessage<AnimationRequest>) {
		self.channel().send(message);
	}
}

impl TargetedMessagePublisher<AnimationRequest> for MessageScope {
	type Message = CreateMessage<AnimationRequest>;
}

impl Publisher<CreateMessage<AnimationLayerRequest>> for MessageScope {
	fn publish(&self, message: CreateMessage<AnimationLayerRequest>) {
		self.channel().send(message);
	}
}

impl TargetedMessagePublisher<AnimationLayerRequest> for MessageScope {
	type Message = CreateMessage<AnimationLayerRequest>;
}

/// The `AnimationSystem` struct plays the animators of a world scope: each step it adopts new ones, applies the
/// latest request and pose-layer updates sent to each, advances them together, and posts every pose, root motion, and
/// clip event.
///
/// Create it with [`Self::new`] before the animators it must play and [register](Self::register) their graphs, then
/// call [`Self::step`] once per frame after your requests for that frame and before the systems that read
/// transforms, such as [`Physics::step`](crate::simulation::physics::Physics::step). Read what each animator plays, and the root
/// motion to move it by, from the [`RootMotionUpdate`] each step posts. Attach entities to an animator's nodes with an
/// [`Anchor`] whose source is a [`Bone`]; the system keeps them on the node as it poses it.
pub struct AnimationSystem {
	pool: AnimationPool,
	/// The graphs the system plays, which it lends its players every step.
	graphs: Vec<AnimationGraph>,
	animators: DefaultListener<CreateMessage<Animator>>,
	stream_creations: DefaultListener<CreateMessage<crate::inspector::DebugDataStreamWriter>>,
	/// DDS subscriptions outlive animator replacement and can arrive before an animator.
	streams: Vec<(Handle, crate::inspector::DebugDataStreamWriter)>,
	requests: DefaultListener<CreateMessage<AnimationRequest>>,
	layers: DefaultListener<CreateMessage<AnimationLayerRequest>>,
	sequence_requests: DefaultListener<CreateMessage<crate::animation::AnimationSequence>>,
	/// The animators a sequence poses, by entity.
	sequenced: utils::hash::HashMap<Handle, crate::animation::sequenced::SequencedPose>,
	drivers: DefaultListener<CreateMessage<crate::simulation::space::Driven>>,
	/// The entities an outside driver places, whose animators post no root motion. Kept apart from the players because
	/// driving can start before an entity's animator exists and outlives its replacement.
	driven: utils::hash::HashSet<Handle>,
	deletions: DefaultListener<DeleteMessage>,
	#[cfg(feature = "headed")]
	poses: DefaultChannel<crate::rendering::UpdatePose>,
	root_motion: DefaultChannel<RootMotionUpdate>,
	events: DefaultChannel<AnimationEvent>,
	/// The playing animators' entities and the index of their graph in `graphs`, in the order of `players`.
	animated: Vec<(Handle, usize)>,
	players: Vec<AnimationGraphPlayer>,
	/// Each animator's entity to its index in `animated` and `players`.
	player_indices: std::collections::HashMap<Handle, usize>,
	/// Each DDS writer's owner to its index in `streams`.
	stream_indices: std::collections::HashMap<Handle, usize>,
	bone_anchor_creations: DefaultListener<CreateMessage<Anchor<Bone, Handle>>>,
	parented: DefaultChannel<ParentedTransformationUpdate>,
	unparented: DefaultChannel<UnparentTransformation>,
	/// Each bone anchor, by its handle.
	bone_anchors: utils::hash::HashMap<Handle, BoneAnchorSlot>,
}

impl AnimationSystem {
	/// Creates the system and its clip-loading worker before any animators are created in `scope`.
	///
	/// Pass the application's `animation` parameter scope. `pool-bytes` sets the decoded clip budget in bytes
	/// and must be nonzero; it defaults to 32 MiB. Invalid values stop startup.
	/// Spawn the returned worker on the loading runtime, then [register](Self::register) the graphs to play.
	pub fn new(
		scope: &MessageScope,
		resources: crate::core::EntityHandle<resource_management::resource::resource_manager::ResourceManager>,
		parameters: impl resource_management::parameters::Parameters,
	) -> (Self, crate::animation::graph::AnimationLoadWorker) {
		let budget = parameters
			.get_parameter("pool-bytes")
			.map(|parameter| parameter.parse().unwrap_or_else(|error| panic!("{error}")))
			.unwrap_or(std::num::NonZeroUsize::new(32 * 1024 * 1024).unwrap());
		// Playback stays on the caller's thread; resource loading belongs to the returned worker.
		let (pool, worker) = AnimationPool::new(resources, budget);
		(Self::with_pool(scope, pool), worker)
	}

	/// Creates the system for the animators created in `scope` from now on, playing clips from `pool`.
	fn with_pool(scope: &MessageScope, pool: AnimationPool) -> Self {
		Self {
			pool,
			graphs: Vec::new(),
			animators: scope.factory().listener(),
			stream_creations: scope.factory().listener(),
			streams: Vec::new(),
			requests: scope.factory().listener(),
			layers: scope.factory().listener(),
			sequence_requests: scope.factory().listener(),
			sequenced: utils::hash::HashMap::default(),
			drivers: scope.factory().listener(),
			driven: utils::hash::HashSet::default(),
			deletions: scope.channel::<DeleteMessage>().listener(),
			#[cfg(feature = "headed")]
			poses: scope.channel::<UpdatePose>(),
			root_motion: scope.channel::<RootMotionUpdate>(),
			events: scope.channel::<AnimationEvent>(),
			animated: Vec::new(),
			players: Vec::new(),
			player_indices: std::collections::HashMap::new(),
			stream_indices: std::collections::HashMap::new(),
			bone_anchor_creations: scope.factory().listener(),
			parented: scope.channel::<ParentedTransformationUpdate>(),
			unparented: scope.channel::<UnparentTransformation>(),
			bone_anchors: utils::hash::HashMap::default(),
		}
	}

	/// Takes `graph` for the animators that name it, and returns its ID for [`Animator::new`]. Register a graph
	/// before creating its animators; an animator whose graph is unknown is reported and never plays.
	///
	/// The system keeps the graph for as long as it lives, and its players share it, so nothing outside needs to. Graphs
	/// are never removed, so an animator keeps its graph's index in `graphs`.
	pub fn register(&mut self, graph: AnimationGraph) -> AnimationGraphId {
		let id = AnimationGraphId(graph.id());
		if !self.graphs.iter().any(|known| known.id() == id.0) {
			self.graphs.push(graph);
		}
		id
	}

	/// Advances every animator by the frame and posts its pose and root motion before returning.
	///
	/// Deleted animators leave and created ones join first; then the latest request and layer updates sent to each
	/// apply; then the players advance together on `alley`'s lanes. No other dispatch of `alley` may be running.
	pub fn step(&mut self, time: Time, alley: &mut Alley) {
		self.adopt_streams();
		self.retire_deleted();
		self.adopt_created();
		self.adopt_bone_anchors();
		self.apply_requests();
		self.apply_sequences();
		self.apply_drivers();
		// Submit queued clip loads and admit completed animations once for this step.
		self.pool.update();
		if let Err(error) = self
			.pool
			.advance_players(&mut self.players, &mut self.graphs, time.delta(), alley)
		{
			log::error!("An animator was rejected and posts nothing: {error}");
		}
		for ((handle, graph), player) in self.animated.iter().zip(&self.players) {
			let Some(pose) = player.pose() else {
				continue;
			};
			// A sequenced animator posts the clip blended over its graph's pose; its root motion stays the graph's.
			let sequenced = self.sequenced.get_mut(handle).is_some_and(|sequenced| {
				let graph = &self.graphs[*graph];
				sequenced.weight > 0.0
					&& sequenced.pose(&mut self.pool, graph.id(), graph.canonical_skeleton(), pose.local_pose)
			});
			#[cfg(feature = "headed")]
			{
				let global_pose = match sequenced {
					true => &self.sequenced[handle].global,
					false => pose.global_pose,
				};
				self.poses
					.send(crate::rendering::UpdatePose::new(*handle, global_pose.to_vec()));
			}
			self.root_motion.send(RootMotionUpdate {
				handle: *handle,
				// The driver places a driven entity, so its animator's root motion would move it twice.
				delta: if self.driven.contains(handle) {
					RootMotionDelta::IDENTITY
				} else {
					pose.root_motion
				},
				state: pose.state,
				waiting_for: player.waiting_for(),
			});
			for fired in player.events() {
				self.events.send(AnimationEvent {
					handle: *handle,
					event: fired.event,
					state: fired.state,
					weight: fired.weight,
				});
			}
		}
		self.post_bone_anchors();
	}

	/// Posts where each bone anchor's target sits relative to its owner, from the pose the owner's animator posted
	/// this step. Anchors resolve their node the first time their owner's canonical skeleton is resident.
	fn post_bone_anchors(&mut self) {
		for slot in self.bone_anchors.values_mut() {
			let bone = *slot.anchor.source();
			let Some(&index) = self.player_indices.get(&bone.owner) else {
				continue;
			};
			let Some(pose) = self.players[index].pose() else {
				continue;
			};
			let graph = &self.graphs[self.animated[index].1];
			let node = match slot.node {
				Some((resolved, node)) if resolved == graph.id() => node,
				_ => {
					let skeleton = graph.canonical_skeleton();
					let node = crate::animation::math::unique_node(skeleton, bone.name)
						.map(|node| node as u32)
						.map_err(|lookup| BoneAnchorError::from_lookup(lookup, bone.name))
						.inspect_err(|error| log::error!("A bone anchor was rejected and posts nothing: {error}"))
						.ok();
					slot.node = Some((graph.id(), node));
					node
				}
			};
			let Some(node) = node else {
				continue;
			};
			let Some((scale, rotation, translation)) =
				pose.global_pose[node as usize].to_scale_rotation_translation::<math::WorldSpace>()
			else {
				// A node scaled to nothing has no orientation to follow; the target keeps its last placement.
				continue;
			};
			let bone_transform = Transform::new(math::Point::origin() + translation, scale, rotation);
			self.parented.send(ParentedTransformationUpdate::new(
				*slot.anchor.target(),
				bone.owner,
				bone_transform.compose(slot.anchor.offset()),
			));
		}
	}

	/// Adopts the bone anchors created since the last step; one created again under its handle replaces the
	/// previous one.
	fn adopt_bone_anchors(&mut self) {
		while let Some(created) = self.bone_anchor_creations.read() {
			let handle = created.handle();
			let slot = BoneAnchorSlot {
				anchor: created.into_data(),
				node: None,
			};
			self.bone_anchors.insert(handle, slot);
		}
	}

	fn index_of(&self, handle: Handle) -> Option<usize> {
		self.player_indices.get(&handle).copied()
	}

	/// Points `stream_indices` at the stream that `swap_remove` moved into `index`.
	fn reindex_stream(&mut self, index: usize) {
		let moved = self.streams.get(index).map(|(owner, _)| *owner);
		if let Some(owner) = moved {
			self.stream_indices.insert(owner, index);
		}
	}

	/// Takes the latest sequenced clip sent to each animator; a release hands it back to its graph.
	fn apply_sequences(&mut self) {
		while let Some(message) = self.sequence_requests.read() {
			let handle = message.handle();
			match (message.data(), self.sequenced.get_mut(&handle)) {
				(AnimationSequence::Play { clip, time, weight }, Some(sequenced)) => {
					sequenced.play(clip);
					sequenced.at(*time, *weight);
				}
				(AnimationSequence::Play { clip, time, weight }, None) => {
					self.sequenced.insert(handle, SequencedPose::new(clip, *time, *weight));
				}
				(AnimationSequence::At { time, weight }, Some(sequenced)) => sequenced.at(*time, *weight),
				(AnimationSequence::At { .. }, None) => {}
				(AnimationSequence::Release, _) => {
					self.sequenced.remove(&handle);
				}
			}
		}
	}

	/// Takes the latest driven component of each entity; one naming a driver suppresses its animator's root motion.
	fn apply_drivers(&mut self) {
		while let Some(message) = self.drivers.read() {
			if message.data().driver().is_some() {
				self.driven.insert(message.handle());
			} else {
				self.driven.remove(&message.handle());
			}
		}
	}

	/// Removes the animators of deleted entities.
	fn retire_deleted(&mut self) {
		while let Some(deletion) = self.deletions.read() {
			let deleted = *deletion.handle();
			self.sequenced.remove(&deleted);
			self.driven.remove(&deleted);
			let sides = |slot: &BoneAnchorSlot| (slot.anchor.source().owner, *slot.anchor.target());
			if let Some(target) = crate::gameplay::anchor::retire_anchors(&mut self.bone_anchors, deleted, sides) {
				self.unparented.send(UnparentTransformation::new(target));
			}
			if let Some(index) = self.index_of(deleted) {
				self.animated.swap_remove(index);
				self.players.swap_remove(index);
				self.player_indices.remove(&deleted);
				if let Some(&(moved, _)) = self.animated.get(index) {
					self.player_indices.insert(moved, index);
				}
			}
			// A DDS has its own entity lifetime; deleting it detaches its writer even when its target remains alive.
			let mut index = 0;
			while index < self.streams.len() {
				let removed_here = {
					let (owner, stream) = &self.streams[index];
					*owner == deleted || stream.entity() == deleted
				};
				if removed_here {
					let (owner, removed) = self.streams.swap_remove(index);
					self.stream_indices.remove(&owner);
					self.reindex_stream(index);
					if let Some(player) = self.index_of(removed.entity()) {
						let replacement = self
							.streams
							.iter()
							.rev()
							.find(|(_, stream)| stream.entity() == removed.entity())
							.map(|(_, stream)| stream.clone());
						self.players[player].set_stream(replacement);
					}
				} else {
					index += 1;
				}
			}
		}
	}

	/// Adopts DDS writers independently of animator arrival, attaching them to players already present.
	fn adopt_streams(&mut self) {
		while let Some(created) = self.stream_creations.read() {
			let owner = created.handle();
			let stream = created.data().clone();
			if let Some(index) = self.stream_indices.remove(&owner) {
				let previous = self.streams.swap_remove(index).1;
				self.reindex_stream(index);
				if previous.entity() != stream.entity()
					&& let Some(player) = self.index_of(previous.entity())
				{
					self.players[player].set_stream(None);
				}
			}
			if let Some(index) = self.index_of(stream.entity()) {
				self.players[index].set_stream(Some(stream.clone()));
			}
			self.stream_indices.insert(owner, self.streams.len());
			self.streams.push((owner, stream));
		}
	}

	/// Creates a player for every animator created since the last step; one created again on a handle replaces the
	/// previous one.
	fn adopt_created(&mut self) {
		while let Some(created) = self.animators.read() {
			let animator = *created.data();
			let Some(graph_index) = self.graphs.iter().position(|graph| graph.id() == animator.graph) else {
				log::error!(
					"An animator names a graph the animation system does not know. The most likely cause is creating the animator before registering its graph with AnimationSystem::register."
				);
				continue;
			};
			let mut player = self.pool.create_player(&self.graphs[graph_index], animator.root_motion);
			if let Some((_, stream)) = self
				.streams
				.iter()
				.rev()
				.find(|(_, stream)| stream.entity() == created.handle())
			{
				player.set_stream(Some(stream.clone()));
			}
			let animated = (created.handle(), graph_index);
			match self.index_of(created.handle()) {
				Some(index) => {
					self.animated[index] = animated;
					self.players[index] = player;
				}
				None => {
					self.player_indices.insert(created.handle(), self.animated.len());
					self.animated.push(animated);
					self.players.push(player);
				}
			}
		}
	}

	/// Applies the state and pose-layer requests sent since the last step; the last per animator (and per layer) wins.
	fn apply_requests(&mut self) {
		while let Some(request) = self.requests.read() {
			if let Some(index) = self.index_of(request.handle())
				&& let Err(error) = self.players[index].request(*request.data())
			{
				log::warn!("An animation request was discarded: {error}");
			}
		}
		while let Some(layer) = self.layers.read() {
			if let Some(index) = self.index_of(layer.handle())
				&& let Err(error) = self.players[index].set_layer(*layer.data())
			{
				log::warn!("An animation pose layer request was discarded: {error}");
			}
		}
	}
}

#[cfg(test)]
mod tests {
	use resource_management::{
		Link,
		resources::{
			geometry::animation::{Animation, ClipEvent, NodeTrack, TranslationCurve},
			geometry::skeleton::{LocalTransform, Skeleton},
		},
	};

	use super::*;
	use crate::{
		MediaTime,
		animation::{
			graph::{AnimationBlend, AnimationClip, AnimationPool, RootMotionSettings},
			packed::PackedAnimationData,
			test_node,
		},
		core::{Creator as _, messaging::message_bus::MessageBus, messaging::targeted_message::MessageTargeter as _},
		math,
	};

	/// Packs a one-node clip that moves its root along x at `speed` for a second.
	fn moving_clip(name: &str, speed: f32) -> PackedAnimationData {
		clip_with_events(name, speed, &[])
	}

	/// Packs [`moving_clip`] with `events`, each a name and a time in seconds.
	fn clip_with_events(name: &str, speed: f32, events: &[(&str, f32)]) -> PackedAnimationData {
		let skeleton = Skeleton {
			nodes: vec![test_node(Some("root"), None, LocalTransform::identity())],
			root_bone: None,
		};
		let animation = Animation {
			name: Some(name.into()),
			skeleton: Link::new("test.skeleton"),
			duration: 1.0,
			frame_rate: Some(10.0),
			tracks: vec![NodeTrack {
				node: 0,
				translation: Some(TranslationCurve::Linear {
					times: vec![0.0, 1.0],
					values: vec![math::Vector::new(0.0, 0.0, 0.0), math::Vector::new(speed, 0.0, 0.0)],
				}),
				rotation: None,
				scale: None,
			}],
			root_displacement: None,
			events: events
				.iter()
				.map(|&(name, time)| ClipEvent { name: name.into(), time })
				.collect(),
		};
		PackedAnimationData::from_resource(animation, Some(skeleton))
	}

	/// Steps a system that plays one animator of `graph` from `pool`, and returns the event names it fires.
	struct EventRig {
		scope: MessageScope,
		system: AnimationSystem,
		entity: Handle,
		events: DefaultListener<AnimationEvent>,
		alley: Alley,
		now: MediaTime,
	}

	impl EventRig {
		fn new(pool: AnimationPool, graph: AnimationGraph) -> Self {
			let scope = MessageScope::standalone("animation events");
			let mut system = AnimationSystem::with_pool(&scope, pool);
			let graph = system.register(graph);
			let events = scope.channel::<AnimationEvent>().listener();
			let entity = scope.create(Animator::new(graph)).handle();
			Self {
				scope,
				system,
				entity,
				events,
				alley: Alley::new(),
				now: MediaTime::ZERO,
			}
		}

		/// Steps by `seconds` and returns the events the step posted.
		fn step(&mut self, seconds: f32) -> Vec<AnimationEvent> {
			let delta = MediaTime::from_seconds_f32(seconds);
			self.now += delta;
			self.system.step(Time::new(self.now, delta), &mut self.alley);
			self.events.to_vec()
		}
	}

	/// Returns which of `names` each event is.
	fn names<'a>(events: &[AnimationEvent], names: &[&'a str]) -> Vec<&'a str> {
		events
			.iter()
			.map(|fired| {
				*names
					.iter()
					.find(|name| AnimationEventId::named(name) == fired.event())
					.expect("every event fired is one of the clip's")
			})
			.collect()
	}

	/// Returns a pool holding `clips`, each under its resource ID.
	fn pool_of(clips: Vec<(&str, PackedAnimationData)>) -> AnimationPool {
		let bytes = clips.iter().map(|(_, clip)| clip.resident_bytes()).sum();
		let mut pool = AnimationPool::detached(bytes);
		for (id, clip) in clips {
			pool.admit(id.into(), clip);
		}
		pool
	}

	#[test]
	fn a_looping_clip_fires_its_events_as_playback_passes_them() {
		let steps = ["start", "left", "right"];
		let clip = clip_with_events("walk", 1.0, &[("right", 0.75), ("start", 0.0), ("left", 0.25)]);
		let builder = AnimationGraph::builder();
		let walk = builder.state("walk").with(AnimationClip::looping("walk.animation"));
		let mut rig = EventRig::new(pool_of(vec![("walk.animation", clip)]), builder.build(walk).unwrap());

		// The first advance fires the event at the start; later ones fire what they pass, in order, across the wrap.
		let mut fired = Vec::new();
		for _ in 0..13 {
			fired.extend(rig.step(0.1));
		}
		assert_eq!(names(&fired, &steps)[..5], ["start", "left", "right", "start", "left"]);
		assert!(
			fired
				.iter()
				.all(|event| event.handle() == rig.entity && event.state() == walk.id())
		);
		assert!(fired.iter().all(|event| event.weight() == 1.0));

		// One step across two whole cycles fires each event twice, and one across three stops at the step's limit.
		assert_eq!(
			names(&rig.step(2.0), &steps),
			["right", "start", "left", "right", "start", "left"]
		);
		assert_eq!(rig.step(3.0).len(), crate::animation::event::EVENTS_PER_STEP);
	}

	#[test]
	fn a_one_shot_fires_its_end_once() {
		let clip = clip_with_events("jump", 1.0, &[("land", 1.0)]);
		let builder = AnimationGraph::builder();
		let jump = builder.state("jump").with(AnimationClip::once("jump.animation"));
		let mut rig = EventRig::new(pool_of(vec![("jump.animation", clip)]), builder.build(jump).unwrap());

		let fired: Vec<_> = (0..20).flat_map(|_| rig.step(0.1)).collect();
		assert_eq!(names(&fired, &["land"]), ["land"]);
	}

	#[test]
	fn only_the_heaviest_clip_of_a_blend_fires() {
		let clips = vec![
			("walk.animation", clip_with_events("walk", 1.0, &[("walk", 0.5)])),
			("run.animation", clip_with_events("run", 2.0, &[("run", 0.5)])),
		];
		let builder = AnimationGraph::builder();
		let speed = builder.state("speed").linear(
			AnimationBlend::new()
				.sample(0.0, AnimationClip::looping("walk.animation"))
				.sample(1.0, AnimationClip::looping("run.animation")),
		);
		let mut rig = EventRig::new(pool_of(clips), builder.build(speed).unwrap());

		let walking: Vec<_> = (0..12).flat_map(|_| rig.step(0.1)).collect();
		assert_eq!(names(&walking, &["walk", "run"]), ["walk"]);

		rig.scope.set(speed.id().at(0.75)).on(rig.entity);
		let running: Vec<_> = (0..20).flat_map(|_| rig.step(0.1)).collect();
		assert!(!running.is_empty());
		assert!(names(&running, &["walk", "run"]).iter().all(|name| *name == "run"));
		assert!(running.iter().all(|event| event.weight() == 0.75));
	}

	#[test]
	fn a_transition_fires_its_source_for_the_first_half_then_its_destination() {
		// Each clip fires every tenth of a second, so every step of a tenth fires exactly one event.
		let ticks = |name| (0..10).map(move |tick| (name, tick as f32 / 10.0 + 0.05)).collect::<Vec<_>>();
		let clips = vec![
			("idle.animation", clip_with_events("idle", 1.0, &ticks("idle"))),
			("walk.animation", clip_with_events("walk", 1.0, &ticks("walk"))),
		];
		let builder = AnimationGraph::builder();
		let idle = builder.state("idle").with(AnimationClip::looping("idle.animation"));
		let walk = builder.state("walk").with(AnimationClip::looping("walk.animation"));
		idle.to(walk).anytime(MediaTime::from_seconds_f32(1.0));
		let mut rig = EventRig::new(pool_of(clips), builder.build(idle).unwrap());
		rig.step(0.1);
		rig.step(0.1);

		rig.scope.set(AnimationRequest::from(walk.id())).on(rig.entity);
		let fired: Vec<_> = (0..15).flat_map(|_| rig.step(0.1)).collect();
		let sides = names(&fired, &["idle", "walk"]);
		let switch = sides.iter().position(|name| *name == "walk").expect("the destination fires");
		assert!(switch > 0, "the source fires first: {sides:?}");
		assert!(sides[switch..].iter().all(|name| *name == "walk"), "only once: {sides:?}");
		assert!(fired[..switch].iter().all(|event| event.weight() > 0.5));
		assert!(fired[switch..].iter().all(|event| event.weight() >= 0.5));
	}

	fn frame(n: u32) -> Time {
		Time::new(MediaTime::from_millis(100 * i64::from(n)), MediaTime::from_millis(100))
	}

	#[test]
	fn one_jump_request_waits_for_takeoff_plays_the_clip_and_lands() {
		let scope = MessageScope::standalone("one jump request");
		let walking_clip = moving_clip("walking", 1.0);
		let jump_clip = moving_clip("jumping", 2.0);
		let mut pool = AnimationPool::detached(walking_clip.resident_bytes() + jump_clip.resident_bytes());
		pool.admit("walking.animation".into(), walking_clip);
		pool.admit("jumping.animation".into(), jump_clip);
		let builder = AnimationGraph::builder();
		let walking = builder.state("walking").with(AnimationClip::looping("walking.animation"));
		let landed = builder.state("landed").with(AnimationClip::looping("walking.animation"));
		let jumping = walking
			.to(landed)
			.at_frame(5)
			.with(AnimationClip::once("jumping.animation"))
			.when(MediaTime::ZERO)
			.id();
		let mut system = AnimationSystem::with_pool(&scope, pool);
		let graph = system.register(builder.build(walking).unwrap());
		let entity = scope.create(Animator::new(graph)).handle();
		let mut motion = scope.channel::<RootMotionUpdate>().listener();
		let mut alley = Alley::new();
		system.step(frame(1), &mut alley);
		system.step(frame(2), &mut alley);
		motion.to_vec();

		// Request once. Subsequent steps receive no requests from gameplay.
		scope.set(AnimationRequest::from(landed.id())).on(entity);
		system.step(frame(3), &mut alley);
		let waiting = motion.to_vec().pop().unwrap();
		assert_eq!(waiting.state(), Some(walking.id()));
		assert_eq!(waiting.waiting_for(), Some(landed.id()));
		let mut saw_jump = false;
		let mut last = waiting;
		for tick in 4..25 {
			system.step(frame(tick), &mut alley);
			for update in motion.to_vec() {
				saw_jump |= update.state() == Some(jumping);
				last = update;
			}
		}
		assert!(saw_jump);
		assert_eq!(last.state(), Some(landed.id()));
		assert_eq!(last.waiting_for(), None);
	}

	#[test]
	fn world_streams_attach_before_or_after_animators_and_follow_their_lifetime() {
		use std::{sync::Arc, time::Instant};

		use crate::inspector::{DebugDataStream, DebugDataStreams, StreamOutput};

		// A DDS may precede its animator by a step, accompany it, or join an already playing animator.
		for arrival in 0..3 {
			let scope = MessageScope::standalone("animation streams");
			let clip = moving_clip("idle", 1.0);
			let mut pool = AnimationPool::detached(clip.resident_bytes());
			pool.admit("idle.animation".into(), clip);
			let builder = AnimationGraph::builder();
			let idle = builder.state("idle").with(AnimationClip::looping("idle.animation"));
			let mut system = AnimationSystem::with_pool(&scope, pool);
			let graph = system.register(builder.build(idle).expect("graph builds"));
			let entity = Handle::new();
			let path = std::env::temp_dir().join(format!("animation-dds-{}-{}.ndjson", std::process::id(), entity.id()));
			let output = Arc::new(StreamOutput::open(path.to_str(), false, Instant::now(), Arc::default()).unwrap());
			let mut debug = DebugDataStreams::new(&scope, Some(output));
			let mut alley = Alley::new();
			let mut publish_stream = || {
				let created = scope.create(DebugDataStream::new(entity, "Character"));
				debug.update();
				created.handle()
			};
			if arrival == 0 {
				publish_stream();
				system.step(frame(0), &mut alley);
				assert!(std::fs::read_to_string(&path).unwrap().is_empty());
			}
			scope.factory::<Animator>().derive(entity, Animator::new(graph));
			if arrival == 2 {
				system.step(frame(0), &mut alley);
				assert!(std::fs::read_to_string(&path).unwrap().is_empty());
			}
			if arrival != 0 {
				publish_stream();
			}
			system.step(frame(1), &mut alley);
			let records = std::fs::read_to_string(&path).unwrap();
			let record: serde_json::Value = serde_json::from_str(records.trim()).unwrap();
			assert_eq!(record["entity"], entity.id());
			assert_eq!(record["name"], "Character");
			assert_eq!(record["stream"], "animation");

			// Replacing the animator keeps the DDS; deleting the entity ends the subscription.
			scope.factory::<Animator>().derive(entity, Animator::new(graph));
			system.step(frame(2), &mut alley);
			assert_eq!(std::fs::read_to_string(&path).unwrap().lines().count(), 2);
			scope.channel::<DeleteMessage>().send(DeleteMessage::new(entity));
			system.step(frame(3), &mut alley);
			scope.factory::<Animator>().derive(entity, Animator::new(graph));
			system.step(frame(4), &mut alley);
			assert_eq!(std::fs::read_to_string(&path).unwrap().lines().count(), 2);
			// A fresh DDS can be removed independently of the still-playing animator.
			let active = scope.create(DebugDataStream::new(entity, "Replacement")).handle();
			debug.update();
			system.step(frame(5), &mut alley);
			assert_eq!(std::fs::read_to_string(&path).unwrap().lines().count(), 3);
			scope.channel::<DeleteMessage>().send(DeleteMessage::new(active));
			system.step(frame(6), &mut alley);
			assert_eq!(std::fs::read_to_string(&path).unwrap().lines().count(), 3);
			// A DDS created and deleted before output adoption must never begin reporting.
			let cancelled = scope.create(DebugDataStream::new(entity, "Cancelled")).handle();
			scope.channel::<DeleteMessage>().send(DeleteMessage::new(cancelled));
			debug.update();
			system.step(frame(7), &mut alley);
			assert_eq!(std::fs::read_to_string(&path).unwrap().lines().count(), 3);
			std::fs::remove_file(path).unwrap();
		}
	}

	#[test]
	fn system_plays_animators_created_after_it_and_posts_their_root_motion() {
		let bus = MessageBus::default();
		let scope = bus.new_scope("world");
		let idle_clip = moving_clip("idle", 1.0);
		let walk_clip = moving_clip("walk", 2.0);
		let mut pool = AnimationPool::detached(idle_clip.resident_bytes() + walk_clip.resident_bytes());
		pool.admit("idle.animation".into(), idle_clip);
		pool.admit("walk.animation".into(), walk_clip);
		let builder = AnimationGraph::builder();
		let idle = builder.state("idle").with(AnimationClip::looping("idle.animation"));
		let walk = builder.state("walk").with(AnimationClip::looping("walk.animation"));
		idle.to(walk).anytime(MediaTime::ZERO);
		walk.to(idle).anytime(MediaTime::ZERO);
		let graph = builder.build(idle).expect("graph should build");
		let mut alley = Alley::new();

		let mut system = AnimationSystem::with_pool(&scope, pool);
		let graph = system.register(graph);
		let mut root_motion = scope.channel::<RootMotionUpdate>().listener();
		let entity = scope
			.create(Animator::new(graph).with_root_motion(RootMotionSettings::full("root")))
			.handle();

		// The first step adopts the animator and starts its initial clip; the next posts a frame of root motion.
		system.step(frame(1), &mut alley);
		system.step(frame(2), &mut alley);
		let update = root_motion.to_vec();
		let last = update.last().expect("the step posts root motion");
		assert_eq!(last.handle(), entity);
		assert_eq!(last.state(), Some(idle.id()));
		math::assert_float_eq!(last.delta().translation.x(), 0.1);

		// A request sent to the handle is applied by the next step, and the root motion follows the new clip.
		scope.set(AnimationRequest::from(walk.id())).on(entity);
		system.step(frame(3), &mut alley);
		system.step(frame(4), &mut alley);
		let last = root_motion.to_vec().pop().expect("the step posts root motion");
		assert_eq!(last.state(), Some(walk.id()));
		math::assert_float_eq!(last.delta().translation.x(), 0.2);

		// An animator created again on the handle starts over; a deleted entity leaves and posts nothing more.
		scope.factory::<Animator>().derive(entity, Animator::new(graph));
		system.step(frame(5), &mut alley);
		system.step(frame(6), &mut alley);
		assert_eq!(root_motion.to_vec().last().and_then(|update| update.state()), Some(idle.id()));
		scope.channel::<DeleteMessage>().send(DeleteMessage::new(entity));
		system.step(frame(7), &mut alley);
		assert!(root_motion.to_vec().iter().all(|update| update.handle() != entity));
	}

	/// Packs a clip over a skeleton of a moving root, a `hand` one unit above it, and two nodes named `twin`.
	fn armed_clip() -> PackedAnimationData {
		let hand = LocalTransform {
			translation: math::Vector::new(0.0, 1.0, 0.0),
			..LocalTransform::identity()
		};
		let skeleton = Skeleton {
			nodes: vec![
				test_node(Some("root"), None, LocalTransform::identity()),
				test_node(Some("hand"), Some(0), hand),
				test_node(Some("twin"), Some(0), LocalTransform::identity()),
				test_node(Some("twin"), Some(0), LocalTransform::identity()),
			],
			root_bone: None,
		};
		let animation = Animation {
			name: Some("armed".into()),
			skeleton: Link::new("armed.skeleton"),
			duration: 1.0,
			frame_rate: Some(10.0),
			tracks: vec![NodeTrack {
				node: 0,
				translation: Some(TranslationCurve::Linear {
					times: vec![0.0, 1.0],
					values: vec![math::Vector::new(0.0, 0.0, 0.0), math::Vector::new(1.0, 0.0, 0.0)],
				}),
				rotation: None,
				scale: None,
			}],
			root_displacement: None,
			events: Vec::new(),
		};
		PackedAnimationData::from_resource(animation, Some(skeleton))
	}

	/// A system playing [`armed_clip`] on one animator, and the routes bone anchors post on.
	struct AnchorRig {
		scope: MessageScope,
		system: AnimationSystem,
		owner: Handle,
		parented: DefaultListener<ParentedTransformationUpdate>,
		unparented: DefaultListener<UnparentTransformation>,
		alley: Alley,
		tick: u32,
	}

	impl AnchorRig {
		fn new() -> Self {
			let scope = MessageScope::standalone("bone anchors");
			let clip = armed_clip();
			let mut pool = AnimationPool::detached(clip.resident_bytes());
			pool.admit("armed.animation".into(), clip);
			let builder = AnimationGraph::builder();
			let armed = builder.state("armed").with(AnimationClip::looping("armed.animation"));
			let mut system = AnimationSystem::with_pool(&scope, pool);
			let graph = system.register(builder.build(armed).expect("graph builds"));
			let owner = scope.create(Animator::new(graph)).handle();
			Self {
				parented: scope.channel::<ParentedTransformationUpdate>().listener(),
				unparented: scope.channel::<UnparentTransformation>().listener(),
				scope,
				system,
				owner,
				alley: Alley::new(),
				tick: 0,
			}
		}

		fn step(&mut self) -> Vec<ParentedTransformationUpdate> {
			self.tick += 1;
			self.system.step(frame(self.tick), &mut self.alley);
			self.parented.to_vec()
		}
	}

	#[test]
	fn a_bone_anchor_posts_its_node_composed_with_its_offset_relative_to_the_owner() {
		let mut rig = AnchorRig::new();
		let weapon = Handle::new();
		let offset = Transform::from_position(math::Point::new(0.0, 0.0, 2.0));
		let anchor = rig
			.scope
			.create(Anchor::new(Bone::new(rig.owner, "hand"), weapon).with_offset(offset))
			.handle();
		// An entity anchor is the anchor system's, not the animation system's.
		rig.scope.create(Anchor::new(rig.owner, Handle::new()));
		rig.step();
		let posted = rig.step();
		let [update] = posted.as_slice() else {
			panic!("one update per bone anchor: {posted:?}");
		};
		assert_eq!((update.handle(), update.parent()), (weapon, rig.owner));
		let position = update.local().get_position();
		// The root moves one unit per second along x, and two steps of a tenth have played.
		math::assert_float_eq!(position.x(), 0.2);
		math::assert_float_eq!(position.y(), 1.0);
		math::assert_float_eq!(position.z(), 2.0);

		// Deleting the anchor unparents its target; deleting the owner of another one stops it quietly.
		rig.scope.channel::<DeleteMessage>().send(DeleteMessage::new(anchor));
		assert!(rig.step().is_empty());
		assert_eq!(rig.unparented.to_vec(), [UnparentTransformation::new(weapon)]);
		rig.scope.create(Anchor::new(Bone::new(rig.owner, "root"), weapon));
		assert_eq!(rig.step().len(), 1);
		rig.scope.channel::<DeleteMessage>().send(DeleteMessage::new(rig.owner));
		assert!(rig.step().is_empty());
		assert!(rig.unparented.to_vec().is_empty());
	}

	#[test]
	fn a_bone_anchor_naming_a_missing_or_ambiguous_node_posts_nothing() {
		let mut rig = AnchorRig::new();
		rig.scope.create(Anchor::new(Bone::new(rig.owner, "tail"), Handle::new()));
		rig.scope.create(Anchor::new(Bone::new(rig.owner, "twin"), Handle::new()));
		rig.step();
		assert!(rig.step().is_empty());
		assert!(rig.step().is_empty());
	}

	#[cfg(feature = "headed")]
	#[test]
	fn a_sequenced_clip_poses_the_animator_at_the_senders_time_over_its_graph_until_released() {
		// The graph stands still; the sequenced clip moves the root two units along x per second.
		let clips = vec![
			("idle.animation", moving_clip("idle", 0.0)),
			("bow.animation", moving_clip("bow", 2.0)),
		];
		let builder = AnimationGraph::builder();
		let idle = builder.state("idle").with(AnimationClip::looping("idle.animation"));
		let mut rig = EventRig::new(pool_of(clips), builder.build(idle).unwrap());
		let mut poses = rig.scope.channel::<UpdatePose>().listener();
		// The root's x in the last pose posted.
		let mut root_x = |rig: &mut EventRig, seconds: f32| {
			rig.step(seconds);
			let pose = poses.to_vec().pop().expect("the animator posts a pose");
			let (_, _, translation) = pose.global_matrices()[0]
				.to_scale_rotation_translation::<math::WorldSpace>()
				.expect("a pose of rigid transforms");
			translation.x()
		};

		let bow = AnimationSequence::Play {
			clip: "bow.animation".into(),
			time: 0.5,
			weight: 1.0,
		};
		rig.scope.set(bow).on(rig.entity);
		math::assert_float_eq!(root_x(&mut rig, 0.1), 1.0);

		// The sender owns the time, so it can go backward, and the weight blends over the graph.
		rig.scope
			.set(AnimationSequence::At { time: 0.25, weight: 0.5 })
			.on(rig.entity);
		math::assert_float_eq!(root_x(&mut rig, 0.1), 0.25);

		rig.scope.set(AnimationSequence::Release).on(rig.entity);
		math::assert_float_eq!(root_x(&mut rig, 0.1), 0.0);
	}

	#[test]
	fn a_driven_animator_posts_no_root_motion_until_released_and_a_sequenced_pose_keeps_the_graphs() {
		use crate::simulation::space::Driven;

		// The graph walks the root one unit along x per second; the sequenced clip would move it two.
		let clips = vec![
			("walk.animation", moving_clip("walk", 1.0)),
			("bow.animation", moving_clip("bow", 2.0)),
		];
		let builder = AnimationGraph::builder();
		let walk = builder.state("walk").with(AnimationClip::looping("walk.animation"));
		let scope = MessageScope::standalone("driven animator");
		let mut system = AnimationSystem::with_pool(&scope, pool_of(clips));
		let graph = system.register(builder.build(walk).unwrap());
		let mut root_motion = scope.channel::<RootMotionUpdate>().listener();
		let entity = scope
			.create(Animator::new(graph).with_root_motion(RootMotionSettings::full("root")))
			.handle();
		let mut alley = Alley::new();
		let mut tick = 0;
		// The root motion along x of the last update the next step posts.
		let mut step = |system: &mut AnimationSystem| {
			tick += 1;
			system.step(frame(tick), &mut alley);
			let update = root_motion.to_vec().pop().expect("the animator posts root motion");
			assert_eq!(update.handle(), entity);
			update.delta().translation.x()
		};
		step(&mut system);
		math::assert_float_eq!(step(&mut system), 0.1);

		// A sequenced pose on an undriven animator only blends the pose: the graph's root motion still moves it.
		let bow = AnimationSequence::Play {
			clip: "bow.animation".into(),
			time: 0.5,
			weight: 1.0,
		};
		scope.set(bow).on(entity);
		math::assert_float_eq!(step(&mut system), 0.1);

		// The driver places a driven entity, so its animator posts no root motion until it's released.
		scope.factory::<Driven>().derive(entity, Driven::by(Handle::new()));
		math::assert_float_eq!(step(&mut system), 0.0);
		scope.set(AnimationSequence::Release).on(entity);
		math::assert_float_eq!(step(&mut system), 0.0);
		scope.factory::<Driven>().derive(entity, Driven::released());
		math::assert_float_eq!(step(&mut system), 0.1);
	}
}
