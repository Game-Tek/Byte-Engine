//! World segments: parts of the world that draw one proxy mesh from afar and spawn a level in its place up close.
//!
//! Place a [`Segment`] with a transform, usually through a level's `segment` kind, and step a [`SegmentSystem`] with
//! where the world is viewed from. A segment's level can hold segments of its own, so a world refines in steps. The
//! rules are specified under [Segments](/docs/reference/assets/levels#segments).

use math::{Orientation, Point};
use resource_management::ResourceManager;
use utils::{
	r#async::{StreamExt as _, stream},
	hash::HashMap,
};

#[cfg(feature = "headed")]
use crate::{
	core::factory::Creator as _,
	gameplay::SceneNode,
	rendering::{DrawReady, DrawReadyQuery, RenderableMesh},
};
use crate::{
	core::{
		EntityHandle,
		execution::alley::Alley,
		factory::CreateMessage,
		handle::Handle,
		messaging::{
			channel::{Channel as _, DefaultChannel},
			listener::{DefaultListener, Listener as _},
			message::DeleteMessage,
			message_bus::MessageScope,
		},
	},
	gameplay::{Loaded, Placement, Scene, Spawner},
	simulation::{physics::LocalSpace, space::Transform},
};

/// How far a viewpoint goes before a level leaves, as a multiple of the distance that brings it.
const LEAVE_RATIO: f32 = 1.25;

/// How many level loads can wait for the worker, and how many loaded levels for the system.
const LOAD_QUEUE_CAPACITY: usize = 16;

/// How many levels the worker loads at once, so one that has to bake first doesn't hold back the others.
const LOADS_AT_ONCE: usize = 4;

/// The `Segment` struct lets a world too large to keep loaded stand in for a part of itself with one mesh.
///
/// Levels place it with the `segment` kind. In code, create it together with the
/// [`Transform`](crate::simulation::space::Transform) that places it. Next, step a [`SegmentSystem`], which draws the
/// proxy or spawns the level as viewpoints move.
#[derive(Clone, Debug, PartialEq)]
pub struct Segment {
	proxy: String,
	level: String,
	bounds: [Point<LocalSpace>; 2],
	distance: f32,
}

impl Segment {
	/// Draws the mesh resource `proxy` until a viewpoint is nearer than `distance` meters to `bounds`, and spawns the
	/// level resource `level` from then on.
	///
	/// `bounds` are the lowest and highest corners, in the entity's space, of a box around everything the level draws.
	pub fn new(proxy: impl Into<String>, level: impl Into<String>, bounds: [Point<LocalSpace>; 2], distance: f32) -> Self {
		Self {
			proxy: proxy.into(),
			level: level.into(),
			bounds,
			distance,
		}
	}
}

/// The `SegmentSystem` struct keeps each [`Segment`] of a world as its proxy or its level, whichever the viewpoints
/// need.
///
/// Create it with [`Self::new`] before the segments, or with `GraphicsApplication::setup_segment_system`, and spawn its
/// [`SegmentLoadWorker`] on the loading thread. Then call [`Self::step`] once per tick, before
/// [`SceneGraph::cascade`](crate::gameplay::SceneGraph::cascade), which the system needs: it deletes a level by its root.
pub struct SegmentSystem {
	world: MessageScope,
	created: DefaultListener<CreateMessage<Segment>>,
	transforms: DefaultListener<CreateMessage<Transform>>,
	deletions: DefaultListener<DeleteMessage>,
	deletes: DefaultChannel<DeleteMessage>,
	/// The renderer's answers about the levels and proxies that replace each other.
	#[cfg(feature = "headed")]
	drawn: DefaultListener<CreateMessage<DrawReady>>,
	segments: HashMap<Handle, Tracked>,
	/// The segments adopted in one call, kept so calls reuse the room.
	adopted: Vec<Handle>,
	loads: kanal::Sender<LoadRequest>,
	completions: kanal::Receiver<LoadCompletion>,
}

/// The segment whose level to load, and the level's resource ID.
type LoadRequest = (Handle, String);

/// What was requested, and the loaded level or why it couldn't load.
type LoadCompletion = (Handle, String, Result<Loaded, String>);

/// The `Tracked` struct is one segment of the world and what currently stands for it.
struct Tracked {
	segment: Segment,
	transform: Transform,
	volume: Volume,
	/// Whether the level should be there, as the last step found.
	wanted: bool,
	/// The entity that draws the proxy, while there is one.
	proxy: Option<Handle>,
	state: State,
}

/// The `State` enum is where a segment is between its proxy and its level.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum State {
	/// The proxy alone.
	Far,
	/// The proxy, while the worker loads the level.
	Loading,
	/// The proxy and the spawned level `root`, until the renderer answers `query` about the level.
	#[cfg(feature = "headed")]
	Arriving { root: Handle, query: Handle },
	/// The level `root` alone.
	Near { root: Handle },
	/// The level `root` and a new proxy, until the renderer answers `query` about the proxy.
	#[cfg(feature = "headed")]
	Leaving { root: Handle, query: Handle },
	/// The proxy alone, since the level failed. It's tried again once it was unwanted in between.
	Failed,
}

/// The `Volume` struct is a segment's placed bounds, kept in the form a distance is measured in.
struct Volume {
	origin: Point,
	/// Turns a world direction into the entity's axes.
	into_local: Orientation,
	/// The corners along the entity's axes, scaled to meters.
	low: [f32; 3],
	high: [f32; 3],
}

impl Volume {
	fn new(bounds: &[Point<LocalSpace>; 2], transform: &Transform) -> Self {
		let scale = transform.scale().to_array();
		let [first, second] = bounds.each_ref().map(|corner| [corner.x(), corner.y(), corner.z()]);
		// A negative scale swaps which corner is lower.
		let corners =
			|pick: fn(f32, f32) -> f32| std::array::from_fn(|axis| pick(first[axis] * scale[axis], second[axis] * scale[axis]));
		Self {
			origin: transform.get_position(),
			into_local: transform.get_orientation().inverse(),
			low: corners(f32::min),
			high: corners(f32::max),
		}
	}

	/// Returns the distance in meters from `point` to the nearest point of the volume; zero inside it.
	fn distance(&self, point: Point) -> f32 {
		let local = self.into_local.rotate_vector(point - self.origin);
		[local.x(), local.y(), local.z()]
			.into_iter()
			.enumerate()
			.map(|(axis, value)| value - value.clamp(self.low[axis], self.high[axis]))
			.map(|outside| outside * outside)
			.sum::<f32>()
			.sqrt()
	}
}

/// The `SegmentLoadWorker` struct loads segments' levels away from the simulation thread.
///
/// [`SegmentSystem::new`] returns it; spawn [`Self::run`] on the async runtime that serves resource requests, as
/// `GraphicsApplication::setup_segment_system` does.
pub struct SegmentLoadWorker {
	resources: EntityHandle<ResourceManager>,
	loads: kanal::AsyncReceiver<LoadRequest>,
	completions: kanal::AsyncSender<LoadCompletion>,
}

impl SegmentLoadWorker {
	/// Loads requested levels, with their prefabs, until the system is dropped.
	pub async fn run(self) {
		let Self {
			resources,
			loads,
			completions,
		} = self;
		let resources = &resources;
		// Not kanal's own `stream`, which hands out an item twice once it had to wait for one.
		let loads = stream::unfold(
			&loads,
			|loads| async move { loads.recv().await.ok().map(|load| (load, loads)) },
		)
		.map(|(segment, level)| async move {
			let loaded = Loaded::load(resources, &level).await;
			(segment, level, loaded)
		})
		.buffer_unordered(LOADS_AT_ONCE);
		let mut loads = std::pin::pin!(loads);
		while let Some(completion) = loads.next().await {
			if completions.send(completion).await.is_err() {
				break;
			}
		}
	}
}

impl SegmentSystem {
	/// Creates the system for the segments created on `world` from now on, and the worker that loads their levels from
	/// `resources`.
	///
	/// Next, spawn [`SegmentLoadWorker::run`] on the loading thread.
	pub fn new(world: &MessageScope, resources: EntityHandle<ResourceManager>) -> (Self, SegmentLoadWorker) {
		let (system, loads, completions) = Self::with_load_queues(world);
		(
			system,
			SegmentLoadWorker {
				resources,
				loads,
				completions,
			},
		)
	}

	/// Creates the system with the worker ends of its load queues.
	fn with_load_queues(world: &MessageScope) -> (Self, kanal::AsyncReceiver<LoadRequest>, kanal::AsyncSender<LoadCompletion>) {
		let (loads, load_receiver) = kanal::bounded_async(LOAD_QUEUE_CAPACITY);
		let (completion_sender, completions) = kanal::bounded_async(LOAD_QUEUE_CAPACITY);
		let system = Self {
			created: world.factory().listener(),
			transforms: world.factory().listener(),
			deletions: world.channel::<DeleteMessage>().listener(),
			deletes: world.channel(),
			#[cfg(feature = "headed")]
			drawn: world.factory().listener(),
			world: world.clone(),
			segments: HashMap::default(),
			adopted: Vec::new(),
			loads: loads.to_sync(),
			completions: completions.to_sync(),
		};
		(system, load_receiver, completion_sender)
	}

	/// Moves every segment toward its proxy or its level, as `viewpoints`, such as the main camera's position, need.
	///
	/// The nearest viewpoint decides, so pass one for each view of the world. `spawner` spawns the levels; pass the one
	/// the application spawns its own levels with. Their components decode on `alley`; pass
	/// [`GraphicsApplication::alley_mut`](crate::application::graphics::GraphicsApplication::alley_mut). A step spawns at
	/// most one level, so levels that arrive together don't add up in one tick.
	///
	/// A build without rendering wants every level at all times and ignores `viewpoints`.
	pub fn step(&mut self, viewpoints: &[Point], spawner: &Spawner, alley: &mut Alley) {
		self.adopt_created();
		self.measure(viewpoints);
		#[cfg(feature = "headed")]
		self.replace_drawn();
		self.follow_wants();
		self.receive_loads(spawner, alley);
	}

	/// Tracks the segments created since the last call and forgets the deleted ones, then draws the new ones' proxies and
	/// returns the last proxy, if any.
	fn adopt_created(&mut self) -> Option<Handle> {
		let mut adopted = std::mem::take(&mut self.adopted);
		while let Some(created) = self.created.read() {
			let handle = created.handle();
			let segment = created.into_data();
			// The segment is the scene its proxy and level spawn under, so a scene graph deletes them with it.
			self.world.factory::<Scene>().derive(handle, Scene);
			let transform = Transform::identity();
			let tracked = Tracked {
				volume: Volume::new(&segment.bounds, &transform),
				segment,
				transform,
				wanted: false,
				proxy: None,
				state: State::Far,
			};
			// One created again on a handle replaces the previous one and what stood for it.
			if let Some(replaced) = self.segments.insert(handle, tracked) {
				for entity in [replaced.proxy, replaced.state.root()].into_iter().flatten() {
					self.deletes.send(DeleteMessage::new(entity));
				}
			}
			adopted.push(handle);
		}
		// Every entity's transform arrives here; only those of segments without a proxy yet place something.
		while let Some(created) = self.transforms.read() {
			if let Some(tracked) = self.segments.get_mut(&created.handle())
				&& tracked.proxy.is_none()
				&& tracked.state == State::Far
			{
				tracked.transform = created.into_data();
				tracked.volume = Volume::new(&tracked.segment.bounds, &tracked.transform);
			}
		}
		// Deletions come after the creations and before the proxies, so a segment created and deleted since the last call
		// leaves nothing behind. A segment's proxy and level are members of it, which the scene graph deletes.
		while let Some(deletion) = self.deletions.read() {
			self.segments.remove(deletion.handle());
		}
		let mut last = None;
		for handle in adopted.drain(..) {
			// A handle created twice since the last call is listed twice, and a deleted one is gone.
			if let Some(tracked) = self.segments.get_mut(&handle)
				&& tracked.proxy.is_none()
			{
				tracked.proxy = draw_proxy(&self.world, handle, tracked);
				last = tracked.proxy.or(last);
			}
		}
		self.adopted = adopted;
		last
	}

	/// Finds which levels the viewpoints want.
	fn measure(&mut self, viewpoints: &[Point]) {
		for tracked in self.segments.values_mut() {
			if cfg!(not(feature = "headed")) {
				tracked.wanted = true;
				continue;
			}
			let distance = viewpoints
				.iter()
				.map(|&viewpoint| tracked.volume.distance(viewpoint))
				.fold(f32::INFINITY, f32::min);
			// Between the two distances a segment stays as it is, so a viewpoint lingering at either doesn't flip it.
			let reach = tracked.segment.distance * if tracked.wanted { LEAVE_RATIO } else { 1.0 };
			tracked.wanted = if tracked.wanted { distance <= reach } else { distance < reach };
		}
	}

	/// Deletes the proxies and levels whose replacement the renderer now draws.
	#[cfg(feature = "headed")]
	fn replace_drawn(&mut self) {
		while let Some(answer) = self.drawn.read() {
			let answered = answer.data().query();
			for tracked in self.segments.values_mut() {
				match tracked.state {
					State::Arriving { root, query } if query == answered => {
						tracked.state = State::Near { root };
						if let Some(proxy) = tracked.proxy.take() {
							self.deletes.send(DeleteMessage::new(proxy));
						}
					}
					State::Leaving { root, query } if query == answered => {
						tracked.state = State::Far;
						self.deletes.send(DeleteMessage::new(root));
					}
					_ => {}
				}
			}
		}
	}

	/// Starts what each segment needs to become what it's wanted to be.
	fn follow_wants(&mut self) {
		for (&handle, tracked) in &mut self.segments {
			match (tracked.state, tracked.wanted) {
				(State::Far, true) => match self.loads.try_send((handle, tracked.segment.level.clone())) {
					Ok(true) => tracked.state = State::Loading,
					// The queue is full, so the next step tries again.
					Ok(false) => {}
					Err(_) => {
						tracked.state = State::Failed;
						log::error!(
							"Segment level '{}' could not be loaded, so its proxy stays. The most likely cause is that the segment load worker isn't running. Spawn `SegmentLoadWorker::run` on the loading thread.",
							tracked.segment.level
						);
					}
				},
				(State::Failed, false) => tracked.state = State::Far,
				// The proxy is still drawn, so the level can go at once.
				#[cfg(feature = "headed")]
				(State::Arriving { root, .. }, false) => {
					tracked.state = State::Far;
					self.deletes.send(DeleteMessage::new(root));
				}
				#[cfg(feature = "headed")]
				(State::Near { root }, false) => {
					if let Some(proxy) = draw_proxy(&self.world, handle, tracked) {
						tracked.proxy = Some(proxy);
						let query = self.world.create(DrawReadyQuery::new(proxy, 1)).handle();
						tracked.state = State::Leaving { root, query };
					}
				}
				#[cfg(feature = "headed")]
				(State::Leaving { root, .. }, true) => {
					tracked.state = State::Near { root };
					if let Some(proxy) = tracked.proxy.take() {
						self.deletes.send(DeleteMessage::new(proxy));
					}
				}
				_ => {}
			}
		}
	}

	/// Spawns the next loaded level that's still wanted, and drops the ones before it that aren't.
	fn receive_loads(&mut self, spawner: &Spawner, alley: &mut Alley) {
		while let Ok(Some((handle, level, loaded))) = self.completions.try_recv() {
			// The segment may be gone by now, or replaced by one with another level.
			let Some(tracked) = self.segments.get_mut(&handle) else {
				continue;
			};
			if tracked.state != State::Loading || tracked.segment.level != level {
				continue;
			}
			if !tracked.wanted {
				tracked.state = State::Far;
				continue;
			}
			let placement = Placement::at(tracked.transform.clone()).under(handle);
			let spawned = loaded.and_then(|loaded| {
				let root = spawner.spawn(&self.world, &loaded, placement, alley)?;
				Ok((root, loaded.handle_count().unwrap_or(1)))
			});
			match spawned {
				Ok((root, count)) => {
					let state = self.arrive(root, count);
					if let Some(tracked) = self.segments.get_mut(&handle) {
						tracked.state = state;
					}
					return;
				}
				Err(cause) => {
					tracked.state = State::Failed;
					log::error!("Segment level '{level}' is not shown, so its proxy stays. {cause}");
				}
			}
		}
	}

	/// Asks the renderer when the level just spawned as `root`, with `count` handles, draws, and returns the segment's
	/// state until the answer.
	#[cfg(feature = "headed")]
	fn arrive(&mut self, root: Handle, count: u32) -> State {
		// The level's own segments draw their proxies now, so the query can wait for those too. They were created after
		// the level, so one run of handles covers both; any other entity created in between only counts as ready or
		// holds the answer back until it draws.
		let last = self.adopt_created().map_or(0, Handle::id).max(root.id() + count - 1);
		let query = DrawReadyQuery::new(root, last - root.id() + 1);
		State::Arriving {
			root,
			query: self.world.create(query).handle(),
		}
	}

	/// Returns the state of a segment whose level spawned as `root` in a build without rendering, where nothing waits
	/// to draw.
	#[cfg(not(feature = "headed"))]
	fn arrive(&mut self, root: Handle, _count: u32) -> State {
		State::Near { root }
	}
}

impl State {
	/// The root of the segment's spawned level, if there is one.
	fn root(self) -> Option<Handle> {
		match self {
			State::Far | State::Loading | State::Failed => None,
			State::Near { root } => Some(root),
			#[cfg(feature = "headed")]
			State::Arriving { root, .. } | State::Leaving { root, .. } => Some(root),
		}
	}
}

/// Creates the entity that draws the proxy of `tracked`, the segment `handle`, as a member of it.
#[cfg(feature = "headed")]
fn draw_proxy(world: &MessageScope, handle: Handle, tracked: &Tracked) -> Option<Handle> {
	let proxy = world
		.create(SceneNode::under(handle))
		.with(tracked.transform.clone())
		.with(RenderableMesh::resource(tracked.segment.proxy.as_str()))
		.handle();
	Some(proxy)
}

/// A build without rendering has no proxies.
#[cfg(not(feature = "headed"))]
fn draw_proxy(_: &MessageScope, _: Handle, _: &Tracked) -> Option<Handle> {
	None
}

#[cfg(all(test, not(feature = "headed")))]
mod headless_tests;
#[cfg(all(test, feature = "headed"))]
mod tests;
