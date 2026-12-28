//! Code-authored skeletal animation state machines (clips, blends, spaces, motion-matched states) and async clip pooling.
//! Build an [`AnimationGraph`], spawn [`AnimationLoadWorker`] from [`AnimationPool::new`], and advance [`AnimationGraphPlayer`]s each tick after [`AnimationPool::update`].

#![expect(
	clippy::disallowed_types,
	reason = "Not given one owner yet; see \"Give the remaining shared state one owner\" in todo.md"
)]

/// Bounds asynchronous animation load requests independently from the clip byte budget.
pub const ANIMATION_LOAD_QUEUE_CAPACITY: usize = 64;

/// Bounds retained load outcomes so diagnostics cannot outgrow the clip pool.
pub const ANIMATION_POOL_EVENT_CAPACITY: usize = ANIMATION_LOAD_QUEUE_CAPACITY;

/// The `AnimationStateId` struct identifies one client-requestable state inside its originating [`AnimationGraph`].
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct AnimationStateId {
	graph: std::num::NonZeroU64,
	index: usize,
}

const _: () = assert!(size_of::<Option<AnimationStateId>>() == size_of::<AnimationStateId>());

/// The `AnimationPlayback` enum selects whether a state clip repeats or stops at its final pose.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum AnimationPlayback {
	/// Restarts the clip from its first sample after it reaches its duration.
	Loop,
	/// Holds the clip's final sample after it reaches its duration.
	Once,
}

/// Clip resource ID (keyed stably across [`AnimationPool`] evictions) and playback mode.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct AnimationClip {
	/// Shared, so the players that list the clip as missing hold it without copying the ID.
	resource_id: Arc<str>,
	playback: AnimationPlayback,
}

impl AnimationClip {
	/// Creates a clip that restarts from its first sample after reaching its duration.
	pub fn looping(resource_id: impl Into<Arc<str>>) -> Self {
		Self {
			resource_id: resource_id.into(),
			playback: AnimationPlayback::Loop,
		}
	}

	/// Creates a clip that holds its final sample after reaching its duration.
	pub fn once(resource_id: impl Into<Arc<str>>) -> Self {
		Self {
			resource_id: resource_id.into(),
			playback: AnimationPlayback::Once,
		}
	}

	/// Returns the resource ID requested by an [`AnimationPool`].
	pub fn resource_id(&self) -> &str {
		&self.resource_id
	}

	/// Returns the resource ID as the graph shares it, for players that keep it past an evaluation.
	pub(crate) fn shared_resource_id(&self) -> &Arc<str> {
		&self.resource_id
	}

	/// Returns the playback behavior used after the clip reaches its duration.
	pub const fn playback(&self) -> AnimationPlayback {
		self.playback
	}
}

struct StateTransition {
	/// Competes with other matching routes by wait time; every fitted, contributing source clip must have frames.
	matching: bool,
	// `target` may be an internal one-shot state while `destination` is the client-requested state.
	target: AnimationStateId,
	destination: AnimationStateId,
	/// The critically damped inertialization duration. [`MediaTime::ZERO`] switches immediately.
	duration: MediaTime,
	// Only `.anytime` routes cut short a playing one-shot clip or a blend in progress.
	can_interrupt_transition: bool,
	/// Moments of the source's playback the route waits for before it starts; empty starts it at once.
	wait: Box<[ClipPoint]>,
	/// Where in its clips the target starts; empty starts it at its beginning.
	entry: Box<[ClipPoint]>,
}

/// The `SelectedRoute` struct is a route the player takes: where to, how long to blend, when, and where to start.
#[derive(Clone, Copy, Debug, PartialEq)]
struct SelectedRoute<'graph> {
	target: AnimationStateId,
	duration: MediaTime,
	wait: &'graph [ClipPoint],
	entry: &'graph [ClipPoint],
	/// Where the graph keeps `wait` and `entry`, for a player that keeps the route past this selection.
	wait_points: RoutePoints,
	entry_points: RoutePoints,
	origin: RouteOrigin,
}

/// Compact index handle to wait/entry points stored on [`AnimationGraph`] (resolved via [`AnimationGraph::points`]) so players don't borrow the graph.
#[derive(Clone, Copy, Debug, PartialEq)]
enum RoutePoints {
	None,
	/// The wait points of route `route` among the routes of the state or space `origin` names.
	Wait {
		origin: RouteOrigin,
		route: u32,
	},
	/// The entry points of route `route` among the routes of the state or space `origin` names.
	Entry {
		origin: RouteOrigin,
		route: u32,
	},
	/// The points the completion of the one-shot state at this index starts its completion state at.
	CompletionEntry(u32),
}

/// Diagnostic origin of a transition or blend for the player's data stream.
#[derive(Clone, Copy, Debug, PartialEq)]
enum RouteOrigin {
	/// A route of the state at this index.
	State(usize),
	/// A route of the space at this index.
	Space(usize),
	AnyState,
	/// The completion of the one-shot state at this index.
	Completion(usize),
	/// A position change of the playing blend, which takes no route.
	Position,
	/// The start of the initial state.
	Initial,
}

impl SelectedRoute<'_> {
	#[cfg(test)]
	fn pair(self) -> (AnimationStateId, MediaTime) {
		(self.target, self.duration)
	}
}

/// The `InPlaceTurn` struct is a turn a one-shot makes in its pose, which its route's
/// [`AnimationGraphTransitionConditionBuilder::turning`] names.
struct InPlaceTurn {
	/// The node whose yaw paces the turn.
	node: String,
	/// Radians about +Y.
	yaw: f32,
}

struct AnimationGraphStateData {
	name: String,
	motion: StateMotion,
	/// The space whose position the state's blend weighs its clips at, and whose routes the state takes after its own.
	space: Option<usize>,
	/// Set only for one-shot transition states: the state entered after the clip finishes.
	completion: Option<AnimationStateId>,
	/// Whether a one-shot can be cut short by its completion state's `.anytime` routes (any-state routes always interrupt).
	interruptible: bool,
	/// How long a finished one-shot inertializes into its completion state; zero cuts straight to it.
	completion_blend: MediaTime,
	/// Where in its clips the completion state starts after the one-shot.
	completion_entry: Box<[ClipPoint]>,
	/// How far a one-shot turns the body in its pose, which the entity takes over while it plays.
	turn: Option<InPlaceTurn>,
	transitions: Vec<StateTransition>,
}

/// Group of states sharing one blend position and space-wide fallback routes.
struct AnimationSpaceData {
	name: String,
	kind: SpaceKind,
	/// Routes every state of the space takes after its own, added with [`AnimationGraphSpace::any_state_to`].
	transitions: Vec<StateTransition>,
}

/// Selects the first transition matching `requested` (requiring `.anytime` when `interrupting`).
fn select_route(
	transitions: &[StateTransition],
	origin: RouteOrigin,
	requested: AnimationStateId,
	interrupting: bool,
) -> Option<SelectedRoute<'_>> {
	transitions
		.iter()
		.enumerate()
		.find(|(_, transition)| (!interrupting || transition.can_interrupt_transition) && transition.destination == requested)
		.map(|(index, transition)| {
			let route = u32::try_from(index).expect("a state has fewer routes than `u32::MAX`");
			SelectedRoute {
				target: transition.target,
				duration: transition.duration,
				wait: &transition.wait,
				entry: &transition.entry,
				wait_points: if transition.wait.is_empty() {
					RoutePoints::None
				} else {
					RoutePoints::Wait { origin, route }
				},
				entry_points: if transition.entry.is_empty() {
					RoutePoints::None
				} else {
					RoutePoints::Entry { origin, route }
				},
				origin,
			}
		})
}

/// Immutable state-reconciliation graph shared across [`AnimationGraphPlayer`]s, plus cached canonical-skeleton clip bindings.
/// Built via [`AnimationGraphBuilder`] and lent mutably to `advance` / `advance_players` to bind newly resident clips.
pub struct AnimationGraph {
	id: std::num::NonZeroU64,
	states: Vec<AnimationGraphStateData>,
	spaces: Box<[AnimationSpaceData]>,
	layers: Box<[AnimationLayerData]>,
	/// Targets every state can route to after its own routes, with how long each blends in.
	any_state_routes: Box<[(AnimationStateId, MediaTime)]>,
	initial: AnimationStateId,
	/// How many round-robin states the graph has, which sizes each player's [`RoundRobinTurns`].
	round_robins: usize,
	/// The name of every event a route point names, which the data stream reports the point by.
	event_names: Box<[(AnimationEventId, Box<str>)]>,
	/// Shared canonical-skeleton clip bindings; `None` until the initial clip is resident.
	binding: Option<runtime::GraphBinding>,
	/// The pool admission count [`Self::bind`] last bound against.
	bound_at: u64,
}

impl AnimationGraph {
	/// Unique graph ID embedded in state/layer IDs to catch cross-graph mismatches.
	pub const fn id(&self) -> std::num::NonZeroU64 {
		self.id
	}

	/// Starts a builder for an animation reconciliation graph.
	pub fn builder() -> AnimationGraphBuilder {
		use std::hash::BuildHasher as _;

		// Fresh `RandomState` gives a unique 64-bit ID without a global counter (only guards against cross-graph IDs).
		let graph =
			std::num::NonZeroU64::new(std::hash::RandomState::new().hash_one(0u64)).unwrap_or(std::num::NonZeroU64::MIN);
		AnimationGraphBuilder {
			graph,
			data: RefCell::new(Some(AnimationGraphBuilderData {
				states: Vec::new(),
				spaces: Vec::new(),
				layers: Vec::new(),
				transitions: Vec::new(),
				any_state_routes: Vec::new(),
				round_robins: 0,
				event_names: Vec::new(),
				errors: Vec::new(),
			})),
		}
	}

	/// Returns the graph's initial state.
	pub const fn initial_state(&self) -> AnimationStateId {
		self.initial
	}

	/// Returns the number of authored states.
	pub fn state_count(&self) -> usize {
		self.states.len()
	}

	/// Returns whether a layer aims or reaches at something in the world, which needs the entity's transform.
	pub(crate) fn targets_world(&self) -> bool {
		self.layers.iter().any(|layer| layer.target != LayerTarget::Transforms)
	}

	/// Returns the number of authored pose layers.
	pub fn layer_count(&self) -> usize {
		self.layers.len()
	}

	fn state(&self, id: AnimationStateId) -> &AnimationGraphStateData {
		debug_assert_eq!(id.graph, self.id, "animation state must belong to this graph");
		// Builder validation keeps every runtime state ID in range.
		&self.states[id.index]
	}

	/// Returns the routes of the space `id` belongs to, which it takes after its own; empty outside every space.
	fn space_routes(&self, id: AnimationStateId) -> &[StateTransition] {
		self.state(id).space.map_or(&[], |space| &self.spaces[space].transitions)
	}

	/// Selects the first route toward `requested` among `id`'s own routes, then its space's.
	fn select_state_route(
		&self,
		id: AnimationStateId,
		requested: AnimationStateId,
		interrupting: bool,
	) -> Option<SelectedRoute<'_>> {
		let state = self.state(id);
		select_route(&state.transitions, RouteOrigin::State(id.index), requested, interrupting).or_else(|| {
			let space = state.space?;
			select_route(
				&self.spaces[space].transitions,
				RouteOrigin::Space(space),
				requested,
				interrupting,
			)
		})
	}

	/// Selects a route toward the requested persistent state or completes a one-shot state.
	fn select_transition(
		&self,
		source: AnimationStateId,
		requested: AnimationStateId,
		source_finished: bool,
	) -> Option<SelectedRoute<'_>> {
		let source_state = self.state(source);
		let Some(completion) = source_state.completion else {
			return if source == requested {
				None
			} else {
				self.select_state_route(source, requested, false)
					.or_else(|| self.select_any_state_route(requested))
			};
		};

		// One-shots check own routes, then completion's `.anytime` routes if interruptible, then any-state routes.
		if let Some(transition) = select_route(&source_state.transitions, RouteOrigin::State(source.index), requested, false) {
			return Some(transition);
		}
		if requested != completion {
			if source_state.interruptible
				&& let Some(transition) = self.select_state_route(completion, requested, true)
			{
				// Its wait points name moments of the completion state, which is not playing yet.
				return Some(SelectedRoute {
					wait: &[],
					wait_points: RoutePoints::None,
					..transition
				});
			}
			if let Some(transition) = self.select_any_state_route(requested) {
				return Some(transition);
			}
		}

		source_finished.then_some(SelectedRoute {
			target: completion,
			duration: source_state.completion_blend,
			wait: &[],
			entry: &source_state.completion_entry,
			wait_points: RoutePoints::None,
			entry_points: if source_state.completion_entry.is_empty() {
				RoutePoints::None
			} else {
				RoutePoints::CompletionEntry(u32::try_from(source.index).expect("a graph has fewer states than `u32::MAX`"))
			},
			origin: RouteOrigin::Completion(source.index),
		})
	}

	/// Selects an `.anytime` route interrupting a blend into `destination` (one-shot destinations wait until solo playback).
	fn select_interruption(&self, destination: AnimationStateId, requested: AnimationStateId) -> Option<SelectedRoute<'_>> {
		let state = self.state(destination);
		if destination == requested || state.completion.is_some() {
			return None;
		}
		self.select_state_route(destination, requested, true)
			.or_else(|| self.select_any_state_route(requested))
	}

	/// Selects a graph-wide route registered via [`AnimationGraphBuilder::any_state_to`].
	fn select_any_state_route(&self, requested: AnimationStateId) -> Option<SelectedRoute<'_>> {
		self.any_state_routes
			.iter()
			.find(|&&(target, _)| target == requested)
			.map(|&(target, duration)| SelectedRoute {
				target,
				duration,
				wait: &[],
				entry: &[],
				wait_points: RoutePoints::None,
				entry_points: RoutePoints::None,
				origin: RouteOrigin::AnyState,
			})
	}

	/// Returns the points `points` names, which a player kept from a route it selected.
	fn points(&self, points: RoutePoints) -> &[ClipPoint] {
		let routes = |origin| match origin {
			RouteOrigin::State(index) => &self.states[index].transitions,
			RouteOrigin::Space(index) => &self.spaces[index].transitions,
			_ => unreachable!("only state and space routes name points"),
		};
		match points {
			RoutePoints::None => &[],
			RoutePoints::Wait { origin, route } => &routes(origin)[route as usize].wait,
			RoutePoints::Entry { origin, route } => &routes(origin)[route as usize].entry,
			RoutePoints::CompletionEntry(state) => &self.states[state as usize].completion_entry,
		}
	}
}

/// Builder for assembling named states, spaces, layers, and ordered routes; start via [`AnimationGraph::builder`].
pub struct AnimationGraphBuilder {
	graph: std::num::NonZeroU64,
	data: RefCell<Option<AnimationGraphBuilderData>>,
}

struct AnimationGraphBuilderData {
	states: Vec<AnimationGraphStateData>,
	spaces: Vec<AnimationSpaceData>,
	layers: Vec<AnimationLayerData>,
	/// Routes beside their source state, which [`AnimationGraphBuilder::build`] validates before attaching them.
	transitions: Vec<(AnimationStateId, StateTransition)>,
	/// Targets every state can route to, added with [`AnimationGraphBuilder::any_state_to`].
	any_state_routes: Vec<(AnimationStateId, MediaTime)>,
	/// How many round-robin states were built, which numbers their slots.
	round_robins: usize,
	/// The name of every event a route point names, which the data stream reports the point by.
	event_names: Vec<(AnimationEventId, Box<str>)>,
	/// Deferred authoring errors reported first-error-first by [`AnimationGraphBuilder::build`].
	errors: Vec<AnimationGraphBuildError>,
}

impl AnimationGraphBuilderData {
	/// Resolves a point on `state`'s `clip` (or sole clip if `None`), recording a build error on mismatch.
	fn clip_point(&mut self, state: AnimationStateId, clip: Option<&str>, time: ClipTime) -> Option<ClipPoint> {
		if matches!(self.states[state.index].motion, StateMotion::Matched { .. }) {
			self.errors
				.push(AnimationGraphBuildError::RoutePointOnMatchedState { state: state.index });
			return None;
		}
		let clips = self.states[state.index].motion.clips();
		let index = match clip {
			Some(clip) => clips.iter().position(|candidate| candidate.resource_id() == clip),
			None if clips.len() == 1 => Some(0),
			None => {
				self.errors
					.push(AnimationGraphBuildError::RoutePointNeedsClip { state: state.index });
				return None;
			}
		};
		if index.is_none() {
			self.errors.push(AnimationGraphBuildError::RoutePointClipMissing {
				state: state.index,
				clip: clip.unwrap_or_default().to_string(),
			});
		}
		index.map(|clip| ClipPoint { clip, time })
	}
}

impl AnimationGraphBuilderData {
	/// Places `time` on every clip of `state`, recording a build error if `state` is motion-matched.
	fn every_clip_point(&mut self, state: AnimationStateId, time: ClipTime) -> impl Iterator<Item = ClipPoint> + use<> {
		let clips = if matches!(self.states[state.index].motion, StateMotion::Matched { .. }) {
			self.errors
				.push(AnimationGraphBuildError::RoutePointOnMatchedState { state: state.index });
			0
		} else {
			self.states[state.index].motion.clips().len()
		};
		(0..clips).map(move |clip| ClipPoint { clip, time })
	}

	/// Returns the event called `name`, remembering its name for the data stream.
	fn event(&mut self, name: &str) -> AnimationEventId {
		let event = AnimationEventId::named(name);
		if !self.event_names.iter().any(|(known, _)| *known == event) {
			self.event_names.push((event, name.into()));
		}
		event
	}
}

impl AnimationGraphBuilderData {
	/// Appends a state with no routes and returns its ID in `graph`.
	fn push_state(
		&mut self,
		graph: std::num::NonZeroU64,
		name: String,
		motion: StateMotion,
		space: Option<usize>,
		completion: Option<AnimationStateId>,
		completion_blend: MediaTime,
	) -> AnimationStateId {
		self.states.push(AnimationGraphStateData {
			name,
			motion,
			space,
			completion,
			interruptible: true,
			completion_blend,
			completion_entry: Box::default(),
			turn: None,
			transitions: Vec::new(),
		});
		AnimationStateId {
			graph,
			index: self.states.len() - 1,
		}
	}

	/// Appends a space with no routes and returns its index.
	fn push_space(&mut self, name: String, kind: SpaceKind) -> usize {
		self.spaces.push(AnimationSpaceData {
			name,
			kind,
			transitions: Vec::new(),
		});
		self.spaces.len() - 1
	}

	/// Unwraps `motion`, recording a build error and returning a placeholder clip if blend validation failed.
	fn motion(&mut self, motion: AnimationMotion) -> StateMotion {
		motion.0.unwrap_or_else(|error| {
			self.errors.push(AnimationGraphBuildError::InvalidBlend {
				state: self.states.len(),
				error,
			});
			// A placeholder keeps state IDs stable until the build fails.
			StateMotion::Clip(AnimationClip::looping("invalid-blend"))
		})
	}
}

/// The `AnimationGraphStateBuilder` struct assigns a clip to a named graph state.
pub struct AnimationGraphStateBuilder<'builder> {
	graph: std::num::NonZeroU64,
	data: &'builder RefCell<Option<AnimationGraphBuilderData>>,
	name: String,
	/// The space the state joins, set when it was named through [`AnimationGraphSpace::state`].
	space: Option<usize>,
}

/// Groups states sharing a blend position (via [`AnimationGraphBuilder::planar_space`]/[`AnimationGraphBuilder::linear_space`]) and space-wide routes.
#[derive(Clone, Copy)]
pub struct AnimationGraphSpace<'builder> {
	graph: std::num::NonZeroU64,
	data: &'builder RefCell<Option<AnimationGraphBuilderData>>,
	index: usize,
}

/// Configures one pose layer's mask, blend mode, and space on an [`AnimationGraphBuilder`].
pub struct AnimationLayerBuilder<'builder> {
	data: &'builder RefCell<Option<AnimationGraphBuilderData>>,
	id: AnimationLayerId,
}

impl AnimationLayerBuilder<'_> {
	/// Restricts the layer to the nodes and per-node weights in `mask`. Defaults to [`BoneMask::all`].
	pub fn mask(self, mask: BoneMask) -> Self {
		let mut data = self.data.borrow_mut();
		let data = data.as_mut().expect("the animation graph has already been built");
		data.layers[self.id.index].mask = mask;
		self
	}

	/// Sets how the layer combines with the pose beneath it. Defaults to [`LayerBlend::Additive`].
	pub fn blend(self, blend: LayerBlend) -> Self {
		let mut data = self.data.borrow_mut();
		let data = data.as_mut().expect("the animation graph has already been built");
		data.layers[self.id.index].blend = blend;
		self
	}

	/// Composes this layer additively on top of the pose beneath it.
	pub fn additive(self) -> Self {
		self.blend(LayerBlend::Additive)
	}

	/// Blends the pose beneath it toward this layer's transforms.
	pub fn overriding(self) -> Self {
		self.blend(LayerBlend::Override)
	}

	/// Sets the coordinate space in which this layer's transforms are interpreted. Defaults to [`PoseSpace::Local`].
	pub fn space(self, space: PoseSpace) -> Self {
		let mut data = self.data.borrow_mut();
		let data = data.as_mut().expect("the animation graph has already been built");
		data.layers[self.id.index].space = space;
		self
	}

	/// Interprets this layer's transforms in each node's parent-bone space.
	pub fn in_local_space(self) -> Self {
		self.space(PoseSpace::Local)
	}

	/// Interprets this layer's transforms in the skeleton's object (model) space.
	pub fn in_object_space(self) -> Self {
		self.space(PoseSpace::Object)
	}

	/// Returns the durable [`AnimationLayerId`] for sending updates to this layer.
	pub const fn id(&self) -> AnimationLayerId {
		self.id
	}
}

impl From<AnimationLayerBuilder<'_>> for AnimationLayerId {
	fn from(builder: AnimationLayerBuilder<'_>) -> Self {
		builder.id
	}
}

/// The `AnimationGraphState` struct connects a state to other states during graph authoring.
#[derive(Clone, Copy)]
pub struct AnimationGraphState<'builder> {
	data: &'builder RefCell<Option<AnimationGraphBuilderData>>,
	id: AnimationStateId,
}

/// The `AnimationGraphTransitionBuilder` struct assigns a clip to a route between two states.
pub struct AnimationGraphTransitionBuilder<'builder> {
	matching: bool,
	source: AnimationGraphState<'builder>,
	target: AnimationGraphState<'builder>,
	wait: Vec<ClipPoint>,
	entry: Vec<ClipPoint>,
}

/// The `AnimationGraphTransitionConditionBuilder` struct holds unfinished one-shot route authoring so callers can choose its interruption policy.
pub struct AnimationGraphTransitionConditionBuilder<'builder> {
	matching: bool,
	/// Whether the one-shot starts in sync with the route's source instead of at its beginning.
	synced: bool,
	source: AnimationGraphState<'builder>,
	target: AnimationGraphState<'builder>,
	motion: AnimationMotion,
	completion_blend: MediaTime,
	turn: Option<InPlaceTurn>,
	wait: Vec<ClipPoint>,
	entry: Vec<ClipPoint>,
}

impl<'builder> AnimationGraphStateBuilder<'builder> {
	/// Assigns the clip played while this state is active.
	pub fn with(self, clip: AnimationClip) -> AnimationGraphState<'builder> {
		let mut builder = self.data.borrow_mut();
		let builder = builder.as_mut().expect("the animation graph has already been built");
		let id = builder.push_state(
			self.graph,
			self.name,
			StateMotion::Clip(clip),
			self.space,
			None,
			MediaTime::ZERO,
		);
		AnimationGraphState { data: self.data, id }
	}

	/// Cycles through `clips` per player on each entry (all clips must share `Loop` or `Once` playback).
	pub fn round_robin(self, clips: impl IntoIterator<Item = AnimationClip>) -> AnimationGraphState<'builder> {
		let mut builder = self.data.borrow_mut();
		let builder = builder.as_mut().expect("the animation graph has already been built");
		// Slots number the round robins in the order they were built.
		let slot = builder.round_robins;
		builder.round_robins += 1;
		let motion = StateMotion::RoundRobin {
			clips: clips.into_iter().collect(),
			slot,
		};
		let id = builder.push_state(self.graph, self.name, motion, self.space, None, MediaTime::ZERO);
		AnimationGraphState { data: self.data, id }
	}

	/// Motion-matched state backed by a `.motion.bead` `database`; request via [`MatchedStateId::toward`] (cannot join a space or use route points).
	pub fn matched(self, database: impl Into<Arc<str>>) -> MatchedGraphState<'builder> {
		let mut builder = self.data.borrow_mut();
		let builder = builder.as_mut().expect("the animation graph has already been built");
		if self.space.is_some() {
			builder.errors.push(AnimationGraphBuildError::MatchedStateInSpace {
				state: builder.states.len(),
			});
		}
		let motion = StateMotion::Matched {
			database: AnimationClip::once(database),
		};
		let id = builder.push_state(self.graph, self.name, motion, None, None, MediaTime::ZERO);
		MatchedGraphState(AnimationGraphState { data: self.data, id })
	}

	/// 1D blend state requested via [`LinearStateId::at`]; uses its linear space or creates its own.
	pub fn linear(self, blend: AnimationBlend<f32>) -> LinearGraphState<'builder> {
		LinearGraphState(self.with_blend(blend.into()))
	}

	/// 2D blend state requested via [`PlanarStateId::at`]; uses its planar space or creates its own.
	pub fn planar(self, blend: AnimationBlend<[f32; 2]>) -> PlanarGraphState<'builder> {
		PlanarGraphState(self.with_blend(blend.into()))
	}

	/// Registers a blend state in its space (or a new one), deferring validation errors to [`AnimationGraphBuilder::build`].
	fn with_blend(self, motion: AnimationMotion) -> AnimationGraphState<'builder> {
		let mut builder = self.data.borrow_mut();
		let builder = builder.as_mut().expect("the animation graph has already been built");
		let motion = builder.motion(motion);
		// Only a rejected blend, which fails the build anyway, has no kind.
		let kind = motion.kind().unwrap_or(SpaceKind::Linear);
		let space = match self.space {
			Some(space) => {
				if builder.spaces[space].kind != kind {
					builder.errors.push(AnimationGraphBuildError::SpaceKindMismatch {
						state: builder.states.len(),
					});
				}
				space
			}
			None => builder.push_space(self.name.clone(), kind),
		};
		let id = builder.push_state(self.graph, self.name, motion, Some(space), None, MediaTime::ZERO);
		AnimationGraphState { data: self.data, id }
	}
}

impl<'builder> AnimationGraphSpace<'builder> {
	/// Names a state in this space; finish with `with`, `linear`, or `planar`.
	pub fn state(self, name: impl Into<String>) -> AnimationGraphStateBuilder<'builder> {
		AnimationGraphStateBuilder {
			graph: self.graph,
			data: self.data,
			name: name.into(),
			space: Some(self.index),
		}
	}

	/// Adds an interruptible fallback route from every state in this space to `target` (checked after state routes, before graph any-state routes).
	pub fn any_state_to(self, target: impl Into<AnimationGraphState<'builder>>, inertialization: MediaTime) {
		let target = target.into();
		assert!(
			std::ptr::eq(self.data, target.data),
			"the target animation state must use this space's builder"
		);
		let mut data = self.data.borrow_mut();
		let data = data.as_mut().expect("the animation graph has already been built");
		data.spaces[self.index].transitions.push(StateTransition {
			matching: false,
			target: target.id,
			destination: target.id,
			duration: inertialization,
			can_interrupt_transition: true,
			wait: Box::default(),
			entry: Box::default(),
		});
	}
}

impl<'builder> AnimationGraphState<'builder> {
	/// Returns the durable state ID that client code can request after the graph is built.
	pub const fn id(self) -> AnimationStateId {
		self.id
	}

	/// Starts an authored route that reconciles toward `target`, which may be any kind of state.
	pub fn to(self, target: impl Into<Self>) -> AnimationGraphTransitionBuilder<'builder> {
		let target = target.into();
		assert!(
			std::ptr::eq(self.data, target.data),
			"animation graph states must use the same builder"
		);
		AnimationGraphTransitionBuilder {
			matching: false,
			source: self,
			target,
			wait: Vec::new(),
			entry: Vec::new(),
		}
	}

	/// Resolves a moment of this state's clip `clip`, or of its only clip, for a route point.
	fn point(self, clip: Option<&str>, time: ClipTime) -> Option<ClipPoint> {
		let mut builder = self.data.borrow_mut();
		let builder = builder.as_mut().expect("the animation graph has already been built");
		builder.clip_point(self.id, clip, time)
	}

	/// Places a moment on every clip of this state for a route point, with the event called `event` when given.
	fn every_clip_point(self, event: Option<&str>) -> Vec<ClipPoint> {
		let mut builder = self.data.borrow_mut();
		let builder = builder.as_mut().expect("the animation graph has already been built");
		let time = match event {
			Some(name) => ClipTime::Event(builder.event(name)),
			None => ClipTime::Synced,
		};
		builder.every_clip_point(self.id, time).collect()
	}
}

impl<'builder> AnimationGraphTransitionBuilder<'builder> {
	/// Marks this route as a fitted alternative competing by earliest wait point among alternatives covering the active clips.
	pub fn matching(mut self) -> Self {
		self.matching = true;
		self
	}

	/// Waits for `frame` of a single-clip source before transitioning (canceled if another state is requested; use [`Self::at_frames`] for blends).
	pub fn at_frame(mut self, frame: u32) -> Self {
		self.wait.extend(self.source.point(None, ClipTime::Frame(frame)));
		self
	}

	/// Waits for any of `frames` on `clip` (in blends, follows the heaviest named clip).
	pub fn at_frames(mut self, clip: &str, frames: impl IntoIterator<Item = u32>) -> Self {
		for frame in frames {
			self.wait.extend(self.source.point(Some(clip), ClipTime::Frame(frame)));
		}
		self
	}

	/// Waits for the next occurrence of [event](crate::animation::event) `event` on the heaviest clip that has it.
	pub fn at_event(mut self, event: &str) -> Self {
		self.wait.extend(self.source.every_clip_point(Some(event)));
		self
	}

	/// Waits for `time` on a single-clip source (for clips without an authored frame rate).
	pub fn at_time(mut self, time: MediaTime) -> Self {
		self.wait
			.extend(self.source.point(None, ClipTime::Seconds(time.as_seconds_f32())));
		self
	}

	/// Starts the target (or completion target after a one-shot) at `frame` of `clip` (heaviest named clip wins in blends).
	pub fn entering_at_frame(mut self, clip: &str, frame: u32) -> Self {
		self.entry.extend(self.target.point(Some(clip), ClipTime::Frame(frame)));
		self
	}

	/// Starts the target in sync with the source's event phase (falls back to [`Self::entering_at_frame`] or start).
	pub fn entering_synced(mut self) -> Self {
		self.entry.extend(self.target.every_clip_point(None));
		self
	}

	/// Direct route taken only once settled, inertializing over `inertialization` (`ZERO` cuts immediately; see [`Self::anytime`]).
	pub fn when(self, inertialization: MediaTime) -> AnimationGraphState<'builder> {
		self.add(inertialization, false)
	}

	/// Direct route that can also interrupt an active blend or lead-in one-shot from the displayed pose.
	pub fn anytime(self, inertialization: MediaTime) -> AnimationGraphState<'builder> {
		self.add(inertialization, true)
	}

	/// Adds the direct route with the selected interruption policy.
	fn add(self, inertialization: MediaTime, can_interrupt_transition: bool) -> AnimationGraphState<'builder> {
		let mut builder = self.source.data.borrow_mut();
		let builder = builder.as_mut().expect("the animation graph has already been built");
		builder.transitions.push((
			self.source.id,
			StateTransition {
				matching: self.matching,
				target: self.target.id,
				destination: self.target.id,
				duration: inertialization,
				can_interrupt_transition,
				wait: self.wait.into(),
				entry: self.entry.into(),
			},
		));
		self.target
	}

	/// Assigns a one-shot clip or blend played between source and target (a blend inherits target's or source's matching space).
	pub fn with(self, motion: impl Into<AnimationMotion>) -> AnimationGraphTransitionConditionBuilder<'builder> {
		AnimationGraphTransitionConditionBuilder {
			matching: self.matching,
			synced: false,
			source: self.source,
			target: self.target,
			motion: motion.into(),
			completion_blend: MediaTime::ZERO,
			turn: None,
			wait: self.wait,
			entry: self.entry,
		}
	}
}

impl<'builder> AnimationGraphTransitionConditionBuilder<'builder> {
	/// Inertializes from the one-shot's final pose into the target over `inertialization` (default cuts immediately).
	pub fn exit(mut self, inertialization: MediaTime) -> Self {
		self.completion_blend = inertialization;
		self
	}

	/// Starts the one-shot in sync with the source's event phase (falls back to start if events don't match).
	pub fn playing_synced(mut self) -> Self {
		self.synced = true;
		self
	}

	/// Hands a turn the one-shot makes in place to the entity as root motion while it plays, `yaw` radians about +Y by its end.
	///
	/// The entity turns as the clip yaws `node`, such as the hips, and the pose turns back by as much, so the body moves as
	/// authored. Has no effect with [`RootMotionRotation::Full`], which already extracts the turn.
	pub fn turning(mut self, node: impl Into<String>, yaw: f32) -> Self {
		self.turn = Some(InPlaceTurn { node: node.into(), yaw });
		self
	}

	/// One-shot route that must finish before other requests reconcile (only any-state routes interrupt it).
	pub fn when(self, inertialization: MediaTime) -> AnimationGraphState<'builder> {
		self.add(inertialization, false)
	}

	/// One-shot route that may be interrupted by its completion state's `.anytime` routes.
	pub fn anytime(self, inertialization: MediaTime) -> AnimationGraphState<'builder> {
		self.add(inertialization, true)
	}

	/// Adds the internal one-shot state and its source route with the selected interruption policy.
	fn add(self, inertialization: MediaTime, can_interrupt_transition: bool) -> AnimationGraphState<'builder> {
		let mut builder = self.source.data.borrow_mut();
		let builder = builder.as_mut().expect("the animation graph has already been built");
		let (source, target) = (
			&builder.states[self.source.id.index].name,
			&builder.states[self.target.id.index].name,
		);
		// The second and later one-shots between the same pair take a number, so every name stays unique.
		let earlier = builder
			.transitions
			.iter()
			.filter(|(from, route)| {
				*from == self.source.id && route.destination == self.target.id && route.target != route.destination
			})
			.count();
		let name = match earlier {
			0 => format!("{source} -> {target}"),
			earlier => format!("{source} -> {target} {}", earlier + 1),
		};
		let motion = builder.motion(self.motion);
		// A blend takes its position from the target's space, or the source's when only that one is of its kind.
		let space = motion.kind().and_then(|kind| {
			let space = [self.target.id, self.source.id]
				.into_iter()
				.filter_map(|state| builder.states[state.index].space)
				.find(|&space| builder.spaces[space].kind == kind);
			if space.is_none() {
				builder.errors.push(AnimationGraphBuildError::BlendOutsideSpace {
					state: builder.states.len(),
				});
			}
			space
		});
		let id = builder.push_state(
			self.source.id.graph,
			name,
			motion,
			space,
			Some(self.target.id),
			self.completion_blend,
		);
		builder.states[id.index].completion_entry = self.entry.into();
		let entry = if self.synced {
			builder.every_clip_point(id, ClipTime::Synced).collect()
		} else {
			Box::default()
		};
		builder.states[id.index].turn = self.turn;
		builder.states[id.index].interruptible = can_interrupt_transition;
		builder.transitions.push((
			self.source.id,
			StateTransition {
				matching: self.matching,
				target: id,
				destination: self.target.id,
				duration: inertialization,
				can_interrupt_transition,
				wait: self.wait.into(),
				entry,
			},
		));
		AnimationGraphState {
			data: self.source.data,
			id,
		}
	}
}

impl AnimationGraphBuilder {
	/// Names a state. Call [`AnimationGraphStateBuilder::with`] next to assign its clip.
	pub fn state(&self, name: impl Into<String>) -> AnimationGraphStateBuilder<'_> {
		AnimationGraphStateBuilder {
			graph: self.graph,
			data: &self.data,
			name: name.into(),
			space: None,
		}
	}

	/// Creates a 2D blend space sharing one planar position; add states via [`AnimationGraphSpace::state`].
	pub fn planar_space(&self, name: impl Into<String>) -> AnimationGraphSpace<'_> {
		self.space(name.into(), SpaceKind::Planar)
	}

	/// Creates a 1D blend space sharing one scalar position; add states via [`AnimationGraphSpace::state`].
	pub fn linear_space(&self, name: impl Into<String>) -> AnimationGraphSpace<'_> {
		self.space(name.into(), SpaceKind::Linear)
	}

	fn space(&self, name: String, kind: SpaceKind) -> AnimationGraphSpace<'_> {
		let mut data = self.data.borrow_mut();
		let data = data.as_mut().expect("the animation graph has already been built");
		AnimationGraphSpace {
			graph: self.graph,
			data: &self.data,
			index: data.push_space(name, kind),
		}
	}

	/// Adds a layer that points the last node of `chain` along world directions, like a head that looks at something; keep
	/// its [`AimLayerId`] to send them with [`AimLayerId::toward`].
	///
	/// List the nodes from the base to the tip, such as spine, neck, and head, each with its share of the turn. It applies
	/// in creation order with the graph's other [layers](Self::layer).
	pub fn aim<'a>(&self, name: impl Into<String>, chain: impl IntoIterator<Item = (&'a str, f32)>) -> AimLayerId {
		AimLayerId(self.targeted_layer(name.into(), BoneMask::weighted(chain), LayerTarget::Direction))
	}

	/// Adds a layer that puts the last node of a limb on points in the world, like a hand that takes a door knob; keep its
	/// [`ReachLayerId`] to send them with [`ReachLayerId::toward`].
	///
	/// List the node the limb swings from, the node it folds at, and the node that reaches, such as an upper arm, a
	/// forearm, and a hand or a knuckle. `axis` is the one the middle node folds the limb about, in that node's own space:
	/// a positive turn about it folds the limb further. It applies in creation order with the graph's other
	/// [layers](Self::layer), so add it after an [aim](Self::aim) that moves the limb.
	pub fn reach(&self, name: impl Into<String>, limb: [&str; 3], axis: UnitVector<ParentSpace>) -> ReachLayerId {
		let mask = BoneMask::weighted(limb.map(|node| (node, 1.0)));
		ReachLayerId(self.targeted_layer(name.into(), mask, LayerTarget::Point { axis }))
	}

	fn targeted_layer(&self, name: String, mask: BoneMask, target: LayerTarget) -> AnimationLayerId {
		let layer = self.layer(name).mask(mask).id();
		let mut data = self.data.borrow_mut();
		let data = data.as_mut().expect("the animation graph has already been built");
		data.layers[layer.index].target = target;
		layer
	}

	/// Adds a pose layer applied after graph evaluation in creation order; keep its [`AnimationLayerId`] for updates.
	pub fn layer(&self, name: impl Into<String>) -> AnimationLayerBuilder<'_> {
		let mut data = self.data.borrow_mut();
		let data = data.as_mut().expect("the animation graph has already been built");
		let index = data.layers.len();
		data.layers.push(AnimationLayerData {
			name: name.into(),
			mask: BoneMask::all(),
			blend: LayerBlend::Additive,
			space: PoseSpace::Local,
			target: LayerTarget::Transforms,
		});
		AnimationLayerBuilder {
			data: &self.data,
			id: AnimationLayerId {
				graph: self.graph,
				index,
			},
		}
	}

	/// Adds an interruptible fallback route from every state to `target` (lowest priority after state and space routes).
	pub fn any_state_to<'builder>(
		&'builder self,
		target: impl Into<AnimationGraphState<'builder>>,
		inertialization: MediaTime,
	) {
		let target = target.into();
		assert!(
			std::ptr::eq(&self.data, target.data),
			"the target animation state must use this builder"
		);
		let mut data = self.data.borrow_mut();
		let data = data.as_mut().expect("the animation graph has already been built");
		data.any_state_routes.push((target.id, inertialization));
	}

	/// Validates the graph and selects the initial state.
	pub fn build<'builder>(
		&'builder self,
		initial: impl Into<AnimationGraphState<'builder>>,
	) -> Result<AnimationGraph, AnimationGraphBuildError> {
		let initial = initial.into();
		assert!(
			std::ptr::eq(&self.data, initial.data),
			"the initial animation state must use this builder"
		);
		let mut data = self
			.data
			.borrow_mut()
			.take()
			.expect("the animation graph has already been built");
		let initial = initial.id;
		if let Some(error) = data.errors.first() {
			return Err(error.clone());
		}

		for (state_index, state) in data.states.iter().enumerate() {
			if state.name.trim().is_empty() {
				return Err(AnimationGraphBuildError::EmptyStateName { state: state_index });
			}
			// Checked before playback, which reads a state's first clip.
			if state.motion.clips().is_empty() {
				return Err(AnimationGraphBuildError::EmptyRoundRobin { state: state_index });
			}
			if state.motion.clips().iter().any(|clip| clip.resource_id().trim().is_empty()) {
				return Err(AnimationGraphBuildError::EmptyResourceId { state: state_index });
			}
			if state
				.motion
				.clips()
				.iter()
				.any(|clip| clip.playback() != state.motion.playback())
			{
				return Err(AnimationGraphBuildError::MixedBlendPlayback { state: state_index });
			}
			if data.states[..state_index].iter().any(|other| other.name == state.name) {
				return Err(AnimationGraphBuildError::DuplicateStateName {
					name: state.name.clone(),
				});
			}
			if state.completion.is_some() && state.motion.playback() != AnimationPlayback::Once {
				return Err(AnimationGraphBuildError::TransitionStateMustPlayOnce { state: state_index });
			}
		}

		for (space_index, space) in data.spaces.iter().enumerate() {
			if space.name.trim().is_empty() {
				return Err(AnimationGraphBuildError::EmptySpaceName { space: space_index });
			}
			if data.spaces[..space_index].iter().any(|other| other.name == space.name) {
				return Err(AnimationGraphBuildError::DuplicateSpaceName {
					name: space.name.clone(),
				});
			}
			if space
				.transitions
				.iter()
				.any(|transition| transition.duration < MediaTime::ZERO)
			{
				return Err(AnimationGraphBuildError::NegativeTransitionDuration);
			}
		}

		for (layer_index, layer) in data.layers.iter().enumerate() {
			if layer.name.trim().is_empty() {
				return Err(AnimationGraphBuildError::EmptyLayerName { layer: layer_index });
			}
			if data.layers[..layer_index].iter().any(|other| other.name == layer.name) {
				return Err(AnimationGraphBuildError::DuplicateLayerName {
					name: layer.name.clone(),
				});
			}
			if !layer.mask.is_valid() {
				return Err(AnimationGraphBuildError::InvalidLayerMask { layer: layer_index });
			}
		}

		for (source, transition) in data.transitions {
			if transition.duration < MediaTime::ZERO {
				return Err(AnimationGraphBuildError::NegativeTransitionDuration);
			}
			data.states[source.index].transitions.push(transition);
		}
		if data.any_state_routes.iter().any(|&(_, duration)| duration < MediaTime::ZERO) {
			return Err(AnimationGraphBuildError::NegativeTransitionDuration);
		}

		Ok(AnimationGraph {
			id: self.graph,
			round_robins: data.round_robins,
			event_names: data.event_names.into(),
			binding: None,
			bound_at: 0,
			states: data.states,
			spaces: data.spaces.into(),
			layers: data.layers.into(),
			any_state_routes: data.any_state_routes.into(),
			initial,
		})
	}
}

/// The `AnimationGraphBuildError` enum reports invalid graph authoring input.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum AnimationGraphBuildError {
	/// A state cannot be identified because its name is empty.
	EmptyStateName {
		/// The index of the unnamed state.
		state: usize,
	},
	/// A state cannot load its clip because its resource ID is empty.
	EmptyResourceId {
		/// The index of the state with no resource ID.
		state: usize,
	},
	/// A state name cannot identify one state because another state uses it.
	DuplicateStateName {
		/// The name shared by multiple states.
		name: String,
	},
	/// A space cannot be identified because its name is empty.
	EmptySpaceName {
		/// The index of the unnamed space, in the order spaces were created.
		space: usize,
	},
	/// A space name cannot identify one space because another space uses it.
	DuplicateSpaceName {
		/// The name shared by multiple spaces.
		name: String,
	},
	/// A blend state cannot weigh its clips at its space's position because the two are of different kinds.
	SpaceKindMismatch {
		/// The index of the blend state.
		state: usize,
	},
	/// One-shot blend has neither endpoint in a space of its kind.
	BlendOutsideSpace {
		/// The index of the one-shot blend's state.
		state: usize,
	},
	/// A transition state cannot complete because its clip uses looping playback.
	TransitionStateMustPlayOnce {
		/// The index of the transition state with looping playback.
		state: usize,
	},
	/// A transition cannot be built with a duration before [`MediaTime::ZERO`].
	NegativeTransitionDuration,
	/// A blend state cannot weigh its clips because their positions are invalid.
	InvalidBlend {
		/// The index of the blend state.
		state: usize,
		/// Why the positions were rejected.
		error: BlendSpaceError,
	},
	/// A blend or round-robin state cannot keep its clips in step because some loop and others play once.
	MixedBlendPlayback {
		/// The index of the blend or round-robin state.
		state: usize,
	},
	/// A round-robin state has no clip to play.
	EmptyRoundRobin {
		/// The index of the round-robin state.
		state: usize,
	},
	/// A route point names a clip that its state does not play.
	RoutePointClipMissing {
		/// The index of the state the point was looked up in: the route's source for a wait, its target for an entry.
		state: usize,
		/// The clip resource ID the point named.
		clip: String,
	},
	/// A route point does not say which clip it counts frames of, but its state plays several.
	RoutePointNeedsClip {
		/// The index of the blend state.
		state: usize,
	},
	/// A matched state was built in a space, which it can't share a position with.
	MatchedStateInSpace {
		/// The index of the matched state.
		state: usize,
	},
	/// A route names a wait or entry point on a matched state, whose clips are known only once it plays.
	RoutePointOnMatchedState {
		/// The index of the matched state the point was looked up in.
		state: usize,
	},
	/// A pose layer cannot be identified because its name is empty.
	EmptyLayerName {
		/// The index of the unnamed layer.
		layer: usize,
	},
	/// A pose layer name cannot identify one layer because another layer uses it.
	DuplicateLayerName {
		/// The name shared by multiple layers.
		name: String,
	},
	/// A pose layer's bone mask is empty or has a weight outside `0.0..=1.0`.
	InvalidLayerMask {
		/// The index of the layer with the invalid mask.
		layer: usize,
	},
}

impl fmt::Display for AnimationGraphBuildError {
	fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
		match self {
			Self::EmptyStateName { state } => write!(
				formatter,
				"Animation graph state has no name. The most likely cause is state {state} being created with an empty label."
			),
			Self::EmptyResourceId { state } => write!(
				formatter,
				"Animation graph state has no resource ID. The most likely cause is state {state} being created without an animation asset."
			),
			Self::DuplicateStateName { name } => write!(
				formatter,
				"Animation graph state name is duplicated. The most likely cause is multiple states named '{name}'."
			),
			Self::EmptySpaceName { space } => write!(
				formatter,
				"Animation graph space has no name. The most likely cause is space {space} being created with an empty label."
			),
			Self::DuplicateSpaceName { name } => write!(
				formatter,
				"Animation graph space name is duplicated. The most likely cause is multiple spaces named '{name}', or a blend state built outside a space, which forms a space named after itself, sharing a space's name."
			),
			Self::SpaceKindMismatch { state } => write!(
				formatter,
				"Animation blend state is of a different kind than its space. The most likely cause is state {state} being a linear blend in a planar space, or a planar blend in a linear one."
			),
			Self::BlendOutsideSpace { state } => write!(
				formatter,
				"Animation one-shot blend has no space to take its position from. The most likely cause is the route of state {state} joining two states that belong to no space of the blend's kind."
			),
			Self::TransitionStateMustPlayOnce { state } => write!(
				formatter,
				"Animation transition state does not play once. The most likely cause is state {state} using a looping clip."
			),
			Self::NegativeTransitionDuration => write!(
				formatter,
				"Animation transition duration is negative. The most likely cause is using a timeline offset instead of a non-negative duration."
			),
			Self::InvalidBlend { state, error } => write!(
				formatter,
				"Animation blend state cannot weigh its clips ({error:?}). The most likely cause is state {state} placing two clips at the same position, or a planar blend whose clips do not form a ring and needs explicit triangles."
			),
			Self::RoutePointClipMissing { state, clip } => write!(
				formatter,
				"Animation route point names a clip its state does not play. The most likely cause is state {state} not having '{clip}' among its clips."
			),
			Self::RoutePointNeedsClip { state } => write!(
				formatter,
				"Animation route point does not say which clip it counts frames of. The most likely cause is calling `at_frame` or `at_time` on a route from blend state {state}; use `at_frames` with one of its clips."
			),
			Self::MatchedStateInSpace { state } => write!(
				formatter,
				"Animation matched state {state} is in a space. The most likely cause is building it through `AnimationGraphSpace::state`; build it with `AnimationGraphBuilder::state` instead."
			),
			Self::RoutePointOnMatchedState { state } => write!(
				formatter,
				"Animation route names a wait or entry point on matched state {state}. The most likely cause is an `at_frame`, `at_frames`, `at_time`, or `entering_at_frame` call on a route from or into it; remove the point, since routes from a matched state start at once and a search picks where it starts."
			),
			Self::MixedBlendPlayback { state } => write!(
				formatter,
				"Animation blend or round-robin state mixes looping and one-shot clips. The most likely cause is state {state} using `AnimationClip::once` for some clips and `AnimationClip::looping` for others."
			),
			Self::EmptyRoundRobin { state } => write!(
				formatter,
				"Animation round-robin state has no clips. The most likely cause is state {state} being built with `round_robin` from an empty list."
			),
			Self::EmptyLayerName { layer } => write!(
				formatter,
				"Animation graph pose layer has no name. The most likely cause is layer {layer} being created with an empty label."
			),
			Self::DuplicateLayerName { name } => write!(
				formatter,
				"Animation graph pose layer name is duplicated. The most likely cause is multiple layers named '{name}'."
			),
			Self::InvalidLayerMask { layer } => write!(
				formatter,
				"Animation graph pose layer {layer} has an invalid bone mask. The most likely cause is a mask without a positive weight, an empty node name, or a node weight that is non-finite or outside `0.0..=1.0`."
			),
		}
	}
}

impl std::error::Error for AnimationGraphBuildError {}

mod layer;
mod motion;
mod reach;
mod runtime;

use std::{
	cell::RefCell,
	collections::VecDeque,
	fmt,
	num::NonZeroUsize,
	sync::{
		Arc,
		atomic::{AtomicBool, AtomicU64, Ordering},
	},
};

pub use layer::{AimLayerId, AnimationLayerId, AnimationLayerRequest, BoneMask, LayerBlend, PoseSpace, ReachLayerId};
use layer::{
	AnimationLayerData, LayerPose, LayerTarget, ResolvedPoseLayer, apply_aim_layer, apply_pose_layer, apply_reach_layer,
	resolve_pose_layer,
};
use math::{AffineMatrix, UnitVector, Vector};
pub use motion::{
	AnimationBlend, AnimationMotion, AnimationRequest, LinearGraphState, LinearStateId, MatchedGraphState, MatchedStateId,
	PlanarGraphState, PlanarStateId,
};
use motion::{BlendPositions, BlendValue, ClipPoint, ClipTime, RoundRobinTurns, SpaceKind, StateMotion};
use resource_management::{
	resource::resource_manager::ResourceManager,
	resources::{
		ParentSpace,
		geometry::animation::Animation,
		geometry::motion_database::MotionDatabase,
		geometry::skeleton::{LocalTransform, Skeleton},
	},
};
pub use runtime::{
	AnimationGraphPlayer, AnimationGraphPlayerError, AnimationGraphPose, AnimationLoadWorker, AnimationPool,
	AnimationPoolEvent, AnimationPoolRequest, RootMotionRotation, RootMotionSettings, RootMotionTranslation,
};

use super::{
	AnimationEventId, RootMotionDelta,
	blend::{BlendSpaceError, BlendWeights, blend_local_poses},
	inertialization::PoseInertializer,
	matching::search::{Found, PackedDatabase, Playing, search},
	math::{NodeLookup, unique_node, yaw_rotation},
	packed::{PackedAnimation, PackedAnimationData, PackedContents, TrackTargets},
	skeletal::write_global_pose,
};
use crate::{
	MediaTime,
	core::{EntityHandle, execution::async_runtime},
};

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn builder_preserves_transition_order_and_rejects_invalid_graphs() {
		let builder = AnimationGraph::builder();
		let idle = builder.state("idle").with(AnimationClip::looping("idle.animation"));
		let walk = builder.state("walk").with(AnimationClip::looping("walk.animation"));
		idle.to(walk).when(MediaTime::ZERO);
		idle.to(idle)
			.with(AnimationClip::once("restart.animation"))
			.when(MediaTime::from_millis(100));
		let graph = builder.build(idle).expect("expected graph value");

		assert_eq!(graph.state_count(), 3);
		assert_eq!(graph.state(idle.id).transitions.len(), 2);
		assert_eq!(
			graph.select_transition(idle.id(), idle.id(), false),
			None,
			"requesting the active persistent state must not restart a self-route"
		);

		let invalid = AnimationGraph::builder();
		let state = invalid.state("").with(AnimationClip::once("clip.animation"));

		assert!(matches!(
			invalid.build(state),
			Err(AnimationGraphBuildError::EmptyStateName { state: 0 })
		));
	}

	#[test]
	fn anytime_transition_states_interrupt_toward_their_completion_state() {
		let builder = AnimationGraph::builder();
		let idle = builder.state("idle").with(AnimationClip::looping("idle.animation"));
		let walk = builder.state("walk").with(AnimationClip::looping("walk.animation"));
		let start_walk = idle
			.to(walk)
			.with(AnimationClip::once("start.animation"))
			.anytime(MediaTime::ZERO);
		let stop_walk = walk
			.to(idle)
			.with(AnimationClip::once("stop.animation"))
			.anytime(MediaTime::ZERO);
		let graph = builder.build(idle).expect("transition state should be valid");

		assert_eq!(
			graph
				.select_transition(start_walk.id, idle.id, false)
				.map(SelectedRoute::pair),
			Some((stop_walk.id, MediaTime::ZERO)),
			"a matching any-time transition must interrupt an active transition clip"
		);
		assert_eq!(
			graph.select_transition(start_walk.id, walk.id, false),
			None,
			"the active any-time transition must not restart itself"
		);
		assert_eq!(
			graph.select_transition(start_walk.id, walk.id, true).map(SelectedRoute::pair),
			Some((walk.id, MediaTime::ZERO)),
			"an uninterrupted transition state must fall through to its completion"
		);
		assert_eq!(
			graph.select_transition(start_walk.id, idle.id, true).map(SelectedRoute::pair),
			Some((stop_walk.id, MediaTime::ZERO)),
			"a matching any-time transition must take priority over completion"
		);

		let looping_state = AnimationGraph::builder();
		let idle = looping_state.state("idle").with(AnimationClip::looping("idle.animation"));
		idle.to(idle)
			.with(AnimationClip::looping("invalid.animation"))
			.when(MediaTime::ZERO);

		assert!(matches!(
			looping_state.build(idle),
			Err(AnimationGraphBuildError::TransitionStateMustPlayOnce { state: 1 })
		));

		// An authored exit from a transition state takes priority over its completion.
		let builder = AnimationGraph::builder();
		let idle = builder.state("idle").with(AnimationClip::looping("idle.animation"));
		let walk = builder.state("walk").with(AnimationClip::looping("walk.animation"));
		let start_walk = idle
			.to(walk)
			.with(AnimationClip::once("start.animation"))
			.when(MediaTime::ZERO);
		start_walk.to(idle).when(MediaTime::ZERO);
		let graph = builder.build(idle).expect("transition state should be valid");
		assert_eq!(
			graph.select_transition(start_walk.id, idle.id, true).map(SelectedRoute::pair),
			Some((idle.id, MediaTime::ZERO))
		);
		assert_eq!(
			graph.select_transition(start_walk.id, walk.id, true).map(SelectedRoute::pair),
			Some((walk.id, MediaTime::ZERO)),
			"a transition state without a matching exit must complete normally"
		);
	}

	#[test]
	fn space_routes_lead_from_every_state_of_the_space_between_its_own_and_any_state_routes() {
		let builder = AnimationGraph::builder();
		let standing = builder.planar_space("standing");
		let idle = standing.state("idle").with(AnimationClip::looping("idle.animation"));
		let walk = standing.state("walk").with(AnimationClip::looping("walk.animation"));
		let crouch = builder.state("crouch").with(AnimationClip::looping("crouch.animation"));
		let dead = builder.state("dead").with(AnimationClip::once("death.animation"));
		let start_walk = idle
			.to(walk)
			.with(AnimationClip::once("start.animation"))
			.anytime(MediaTime::ZERO);
		walk.to(dead).when(MediaTime::from_millis(100));
		standing.any_state_to(dead, MediaTime::from_millis(200));
		builder.any_state_to(dead, MediaTime::from_millis(300));
		let graph = builder.build(idle).expect("graph should build");
		let route = |source: AnimationStateId| graph.select_transition(source, dead.id(), false).map(SelectedRoute::pair);

		assert_eq!(route(idle.id()), Some((dead.id(), MediaTime::from_millis(200))));
		assert_eq!(
			route(walk.id()),
			Some((dead.id(), MediaTime::from_millis(100))),
			"a state's own route comes first"
		);
		assert_eq!(
			route(start_walk.id()),
			Some((dead.id(), MediaTime::from_millis(200))),
			"the space of a one-shot's completion cuts the one-shot short"
		);
		assert_eq!(
			route(crouch.id()),
			Some((dead.id(), MediaTime::from_millis(300))),
			"a state outside the space takes the graph's any-state route"
		);
		assert_eq!(route(dead.id()), None, "the target does not route to itself");
	}

	#[test]
	fn spaces_reject_blends_without_a_position_of_their_kind() {
		let line = || {
			AnimationBlend::new()
				.sample(0.0, AnimationClip::looping("slow.animation"))
				.sample(1.0, AnimationClip::looping("fast.animation"))
		};

		let builder = AnimationGraph::builder();
		let standing = builder.planar_space("standing");
		let idle = standing.state("idle").with(AnimationClip::looping("idle.animation"));
		standing.state("speed").linear(line());
		assert!(matches!(
			builder.build(idle),
			Err(AnimationGraphBuildError::SpaceKindMismatch { state: 1 })
		));

		let builder = AnimationGraph::builder();
		let idle = builder.state("idle").with(AnimationClip::looping("idle.animation"));
		let walk = builder.state("walk").with(AnimationClip::looping("walk.animation"));
		idle.to(walk)
			.with(
				AnimationBlend::new()
					.sample(0.0, AnimationClip::once("start-slow.animation"))
					.sample(1.0, AnimationClip::once("start-fast.animation")),
			)
			.anytime(MediaTime::ZERO);
		assert!(matches!(
			builder.build(idle),
			Err(AnimationGraphBuildError::BlendOutsideSpace { state: 2 })
		));

		let builder = AnimationGraph::builder();
		let speed = builder.state("speed").linear(line());
		builder.linear_space("speed");
		assert!(matches!(
			builder.build(speed),
			Err(AnimationGraphBuildError::DuplicateSpaceName { name }) if name == "speed"
		));

		// Route points must name a clip of their state.
		let builder = AnimationGraph::builder();
		let idle = builder.state("idle").with(AnimationClip::looping("idle.animation"));
		let walk = builder.state("walk").with(AnimationClip::looping("walk.animation"));
		idle.to(walk).at_frames("walk.animation", [3]).anytime(MediaTime::ZERO);

		assert!(matches!(
			builder.build(idle),
			Err(AnimationGraphBuildError::RoutePointClipMissing { state: 0, clip }) if clip == "walk.animation"
		));

		let builder = AnimationGraph::builder();
		let idle = builder.state("idle").with(AnimationClip::looping("idle.animation"));
		let blend = builder.state("move").linear(
			AnimationBlend::new()
				.sample(0.0, AnimationClip::looping("walk.animation"))
				.sample(1.0, AnimationClip::looping("run.animation")),
		);
		blend.to(idle).at_frame(3).anytime(MediaTime::ZERO);

		assert!(matches!(
			builder.build(idle),
			Err(AnimationGraphBuildError::RoutePointNeedsClip { state: 1 })
		));
	}
}
