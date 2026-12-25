//! The world's navigation areas and agents, and the system that builds a navigation mesh from the areas and steers
//! the agents on it.

/// The `NavigationArea` enum declares where agents may walk and where they may not, as world components.
///
/// Create one on the world scope with a [`Transform`] under the same handle, usually beside the floor or wall it
/// describes. The rectangle lies in the area's local XZ plane, centered on its origin; the transform's position and
/// orientation place it and its X and Z scale stretch it. [`Navigation`] combines every area into its mesh.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum NavigationArea {
	/// A rectangle agents may walk on.
	Walkable { half_extents: [f32; 2] },
	/// A rectangle cut out of every walkable area it overlaps, at any height.
	Obstacle { half_extents: [f32; 2] },
}

impl NavigationArea {
	/// Creates a walkable rectangle reaching `half_x` meters along local X and `half_z` along local Z from its center.
	pub fn walkable(half_x: f32, half_z: f32) -> Self {
		Self::Walkable {
			half_extents: checked_half_extents(half_x, half_z),
		}
	}

	/// Creates an obstacle rectangle reaching `half_x` meters along local X and `half_z` along local Z from its center.
	///
	/// Agents are points to the mesh, so include the clearance they need in the extents.
	pub fn obstacle(half_x: f32, half_z: f32) -> Self {
		Self::Obstacle {
			half_extents: checked_half_extents(half_x, half_z),
		}
	}

	/// Returns the rectangle's corners in the world, as `transform` places and stretches them, or `None` when the
	/// transform flattens the rectangle to nothing or produces non-finite coordinates.
	fn corners(self, transform: &Transform) -> Option<[Point; 4]> {
		let (Self::Walkable { half_extents: [x, z] } | Self::Obstacle { half_extents: [x, z] }) = self;
		// A negative scale mirrors the rectangle onto itself, so only its magnitude counts, which also keeps the
		// corners' winding the same for every transform.
		let scale = transform.scale();
		let (x, z) = (x * scale.x().abs(), z * scale.z().abs());
		if !(x.is_finite() && x > 0.0 && z.is_finite() && z > 0.0) {
			return None;
		}
		let position = transform.get_position();
		if !math::is_finite(position) {
			return None;
		}
		let orientation = transform.get_orientation();
		let corners =
			[[-x, -z], [x, -z], [x, z], [-x, z]].map(|[x, z]| position + orientation.rotate_vector(Vector::new(x, 0.0, z)));
		corners.into_iter().all(math::is_finite).then_some(corners)
	}
}

fn checked_half_extents(half_x: f32, half_z: f32) -> [f32; 2] {
	assert!(
		half_x.is_finite() && half_x > 0.0 && half_z.is_finite() && half_z > 0.0,
		"Invalid navigation area half extents. The most likely cause is a size that is zero, negative, or not finite."
	);
	[half_x, half_z]
}

/// The `NavigationAgent` struct declares something that moves on the navigation mesh and that other agents steer
/// around, as a world component.
///
/// Create one on the world scope with a [`Transform`] under the same handle, usually beside a character's body, and
/// give it the character's radius. Then call [`Navigation::steer`] each tick to pick the velocity the character
/// moves at. Publish it again under the same handle to change its precedence as the character settles or sets off.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NavigationAgent {
	radius: f32,
	precedence: f32,
}

impl NavigationAgent {
	/// Creates an agent that occupies a circle of `radius` meters on XZ.
	pub fn new(radius: f32) -> Self {
		assert!(
			radius.is_finite() && radius > 0.0,
			"Invalid navigation agent radius. The most likely cause is a radius that is zero, negative, or not finite."
		);
		Self { radius, precedence: 0.0 }
	}

	/// Ranks the agent among those it meets: it steps aside only for agents of equal or greater `precedence`, and
	/// agents of less precedence step aside for it.
	///
	/// Use it so a character that has settled holds its spot against one still arriving, and a player holds its
	/// course against every NPC. Any number does, infinities included.
	pub fn with_precedence(mut self, precedence: f32) -> Self {
		assert!(
			!precedence.is_nan(),
			"Invalid navigation agent precedence. The most likely cause is a value computed from a NaN."
		);
		self.precedence = precedence;
		self
	}
}

/// The `NavigationSteering` struct lets a character select a passing direction and a gait that leaves headway.
///
/// Use [`Self::velocity`] for the desired motion. A clip-driven controller can use [`Self::following_speed`] to
/// require enough headway for a complete start and stop before it resumes following a leader.
///
/// Choose the gait from the distance to the route's endpoint, and lower it only by [`Self::following_speed`] or
/// [`Self::queued`]. Don't choose it or infer queueing from [`Self::velocity`]'s length: path corners lie on the mesh
/// boundary, and the boundary constraint can shorten the velocity to near zero near a corner however far the endpoint
/// is and even with no other agents around.
pub struct NavigationSteering {
	/// The desired velocity after passing, following, and boundary constraints. Its length drops near the mesh
	/// boundary, so take the direction from it, not the gait or queued state.
	pub velocity: Vector,
	/// The leader's forward speed plus available contact clearance over two seconds, or infinity without a leader.
	/// This ceiling is independent of the requested speed, so a standing follower can check room before setting off.
	pub following_speed: f32,
	/// Whether other agents closed the forward passing range, requiring the agent to yield and wait.
	pub queued: bool,
}

/// The `PlacedAgent` struct joins an agent with where its transforms put it and how fast that moved it.
struct PlacedAgent {
	agent: NavigationAgent,
	position: Option<Point>,
	/// The displacement per second, averaged over about [`VELOCITY_AVERAGE_SECONDS`].
	velocity: Vector,
	/// How far the agent's transforms moved it in this update, until it joins the average.
	displacement: Vector,
	/// The endpoint agent and clockwise side of the current pass, retained while that agent is ahead.
	passing: Option<(u32, bool)>,
}

/// The `Navigation` struct keeps the navigation mesh of a world's areas for the path searches that run on it, and
/// the world's agents for finding their paths and steering them around each other.
///
/// Create it with [`Self::new`] before the areas and agents it reads, then call [`Self::update`] once per tick before
/// the searches that should see that tick's changes. Find each agent's path with [`Self::find_path`], then pass the
/// velocity toward a point along it to [`Self::steer`].
///
/// # Configuration
/// Read from the parameters the caller routes to it, usually `app.parameters().scope("navigation")`:
/// - `debug`, `debug.boundary`, `debug.agents`, `debug.paths`: When `true`, draws the mesh's boundary, each agent's
///   radius, and each agent's latest path in the world as debug meshes, which the application shows by registering
///   `GraphicsApplication::setup_debug_mesh_render_pass` first. Connect [`Self::with_configuration`] with
///   `app.configure(Navigation::DEBUG_CONFIGURATION)` to toggle them live from the editor palette (`Cmd+.` / `Cmd+K`),
///   console, or HTTP inspector.
pub struct Navigation {
	areas: DefaultListener<CreateMessage<NavigationArea>>,
	agents: DefaultListener<CreateMessage<NavigationAgent>>,
	transforms: DefaultListener<TransformationUpdate>,
	deletions: DefaultListener<DeleteMessage>,
	/// Each area with its transform, which arrives as a separate message. Handle ids count up as entities are
	/// created, so keying by them iterates in creation order, which decides who keeps overlaps.
	areas_by_id: BTreeMap<u32, (NavigationArea, Option<Transform>)>,
	/// Dense agent storage paired with `agent_indices` for O(1) lookup and contiguous iteration during steering.
	agents_storage: Vec<(u32, PlacedAgent)>,
	agent_indices: utils::hash::HashMap<u32, usize>,
	drivers: DefaultListener<CreateMessage<crate::simulation::space::Driven>>,
	/// Handle ids of entities placed by an outside driver (whose steering holds still); tracked separately so driving can precede agent creation.
	driven: utils::hash::HashSet<u32>,
	mesh: NavigationMesh,
	/// Reusable A* working storage for [`Self::find_path`].
	search: PathSearch<Point>,
	/// Reusable polygon corridor buffer for [`Self::find_path`].
	polygon_path: Vec<NodeHandle>,
	/// World scope kept to construct [`Drawing`] lazily when runtime debug settings turn on.
	#[cfg(feature = "headed")]
	scope: MessageScope,
	/// Active navigation debug drawing toggles, updated from startup parameters and [`Self::configuration`].
	#[cfg(feature = "headed")]
	debug_settings: NavigationDebugSettings,
	/// Runtime configuration port for `navigation.debug*`, when attached via [`Self::with_configuration`].
	#[cfg(feature = "headed")]
	configuration: Option<ConfigurationPort>,
	#[cfg(feature = "headed")]
	drawing: Option<Drawing>,
}

/// Runtime toggles selecting which navigation elements emit debug wireframes.
#[cfg(feature = "headed")]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct NavigationDebugSettings {
	/// Master toggle (`navigation.debug`): enables mesh boundary, agent radii, and paths together.
	all: bool,
	/// Draw the navigation mesh boundary (`navigation.debug.boundary`).
	boundary: bool,
	/// Draw each agent's radius circle (`navigation.debug.agents`).
	agents: bool,
	/// Draw each agent's latest route (`navigation.debug.paths`).
	paths: bool,
}

#[cfg(feature = "headed")]
impl NavigationDebugSettings {
	/// Declarative runtime settings exposed under [`Navigation::DEBUG_CONFIGURATION`].
	const SETTINGS: &'static [Setting<Self>] = &[
		Setting {
			name: "",
			accepts: Accepts::Bool,
			apply: |mut s, v| {
				s.all = v.bool();
				Ok(s)
			},
			value: |s| Read::Bool(s.all),
		},
		Setting {
			name: ".boundary",
			accepts: Accepts::Bool,
			apply: |mut s, v| {
				s.boundary = v.bool();
				Ok(s)
			},
			value: |s| Read::Bool(s.boundary),
		},
		Setting {
			name: ".agents",
			accepts: Accepts::Bool,
			apply: |mut s, v| {
				s.agents = v.bool();
				Ok(s)
			},
			value: |s| Read::Bool(s.agents),
		},
		Setting {
			name: ".paths",
			accepts: Accepts::Bool,
			apply: |mut s, v| {
				s.paths = v.bool();
				Ok(s)
			},
			value: |s| Read::Bool(s.paths),
		},
	];

	fn from_parameters(parameters: &impl Parameters) -> Self {
		let flag = |name| parameters.get_parameter(name).is_some_and(|p| p.as_bool_simple());
		Self {
			all: flag("debug"),
			boundary: flag("debug.boundary"),
			agents: flag("debug.agents"),
			paths: flag("debug.paths"),
		}
	}

	const fn show_boundary(self) -> bool {
		self.all || self.boundary
	}

	const fn show_agents(self) -> bool {
		self.all || self.agents
	}

	const fn show_paths(self) -> bool {
		self.all || self.paths
	}

	const fn any(self) -> bool {
		self.all || self.boundary || self.agents || self.paths
	}
}

/// The `Drawing` struct keeps the debug meshes that show the mesh's boundary, the agents' radii, and their paths, so
/// each redraw replaces them under the same handles instead of piling up.
///
/// Only a headed build renders debug meshes, so only it draws.
#[cfg(feature = "headed")]
struct Drawing {
	debug: DebugDrawing,
	boundary: Vec<Handle>,
	boundary_drawn: bool,
	radii: BTreeMap<u32, Vec<Handle>>,
	paths: BTreeMap<u32, Vec<Handle>>,
}

#[cfg(feature = "headed")]
impl Drawing {
	fn new(world: &MessageScope) -> Self {
		Self {
			debug: DebugDrawing::new(world),
			boundary: Vec::new(),
			boundary_drawn: false,
			radii: BTreeMap::new(),
			paths: BTreeMap::new(),
		}
	}

	/// Shows `meshes` under the handles kept for `id` in `kept`, the agent's radius or its path.
	fn show_for(
		&mut self,
		kept: fn(&mut Self) -> &mut BTreeMap<u32, Vec<Handle>>,
		id: u32,
		meshes: impl Iterator<Item = DebugMesh>,
	) {
		let mut handles = kept(self).remove(&id).unwrap_or_default();
		self.debug.show(&mut handles, meshes);
		if !handles.is_empty() {
			kept(self).insert(id, handles);
		}
	}

	/// Deletes every active debug mesh in `kept` (`radii` or `paths`).
	fn clear_map(&mut self, kept: fn(&mut Self) -> &mut BTreeMap<u32, Vec<Handle>>) {
		let removed = std::mem::take(kept(self));
		for (_, mut handles) in removed {
			self.debug.show(&mut handles, std::iter::empty());
		}
	}

	/// Deletes every active navigation debug mesh so turning drawing off leaves nothing behind.
	fn clear(&mut self) {
		if self.boundary_drawn || !self.boundary.is_empty() {
			self.debug.show(&mut self.boundary, std::iter::empty());
			self.boundary_drawn = false;
		}
		self.clear_map(|drawing| &mut drawing.radii);
		self.clear_map(|drawing| &mut drawing.paths);
	}
}

/// Returns a debug line from `start` to `end` in `color`, just above the surface so the floor doesn't hide it.
#[cfg(feature = "headed")]
fn line(start: Point, end: Point, color: RGBA) -> DebugMesh {
	let lift = Vector::new(0.0, LINE_HEIGHT, 0.0);
	DebugMesh::new(
		DebugShape::Segment {
			start: start + lift,
			end: end + lift,
		},
		color,
	)
}

impl Navigation {
	/// Configuration prefix to pass to `GraphicsApplication::configure` for [`Self::with_configuration`].
	#[cfg(feature = "headed")]
	pub const DEBUG_CONFIGURATION: &'static str = "navigation.debug";

	/// Creates a system that builds from the navigation areas published in `world` from now on, set up from
	/// `parameters`, the navigation subtree of the application's.
	#[cfg_attr(not(feature = "headed"), allow(unused_variables))]
	pub fn new(world: &MessageScope, parameters: impl Parameters) -> Self {
		#[cfg(feature = "headed")]
		let debug_settings = NavigationDebugSettings::from_parameters(&parameters);
		Self {
			areas: world.factory::<NavigationArea>().listener(),
			agents: world.factory::<NavigationAgent>().listener(),
			transforms: world.channel::<TransformationUpdate>().listener(),
			deletions: world.channel::<DeleteMessage>().listener(),
			areas_by_id: BTreeMap::new(),
			agents_storage: Vec::new(),
			agent_indices: utils::hash::HashMap::default(),
			drivers: world.factory().listener(),
			driven: utils::hash::HashSet::default(),
			mesh: NavigationMesh::new(Vec::new(), Vec::new()).expect("an empty mesh is valid"),
			search: PathSearch::default(),
			polygon_path: Vec::new(),
			#[cfg(feature = "headed")]
			scope: world.clone(),
			#[cfg(feature = "headed")]
			debug_settings,
			#[cfg(feature = "headed")]
			configuration: None,
			#[cfg(feature = "headed")]
			drawing: debug_settings.any().then(|| Drawing::new(world)),
		}
	}

	/// Connects a runtime [`ConfigurationPort`] (typically `app.configure(Navigation::DEBUG_CONFIGURATION)`) so
	/// `navigation.debug`, `navigation.debug.boundary`, `navigation.debug.agents`, and `navigation.debug.paths` appear
	/// in the editor palette, console, and HTTP inspector and take effect live on the next update.
	#[cfg(feature = "headed")]
	pub fn with_configuration(mut self, port: ConfigurationPort) -> Self {
		port.declare(
			NavigationDebugSettings::SETTINGS
				.iter()
				.map(|setting| setting.parameter(self.debug_settings)),
		);
		self.configuration = Some(port);
		self.drain_configuration();
		self
	}

	/// Drains queued runtime configuration updates for `navigation.debug*` into [`Self::debug_settings`].
	#[cfg(feature = "headed")]
	fn drain_configuration(&mut self) {
		if let Some(port) = &self.configuration {
			port.drain(&mut self.debug_settings, NavigationDebugSettings::SETTINGS);
		}
	}

	/// Adopts the area and agent changes published since the last update, `delta` ago, and rebuilds the mesh when any
	/// area changed.
	///
	/// When the rebuild fails, the previous mesh stays and the error says which polygon was invalid.
	pub fn update(&mut self, delta: MediaTime) -> Result<(), NavigationMeshBuildError> {
		#[cfg(feature = "headed")]
		self.drain_configuration();
		let mut changed = false;
		let seconds = delta.as_seconds_f32();

		// Areas and agents first, so the transforms published beside them in the same tick find them.
		while let Some(message) = self.areas.read() {
			let area = *message.data();
			self.areas_by_id.entry(message.handle().id()).or_insert((area, None)).0 = area;
			changed = true;
		}
		while let Some(message) = self.agents.read() {
			let agent = *message.data();
			let id = message.handle().id();
			if let Some(&index) = self.agent_indices.get(&id) {
				self.agents_storage[index].1.agent = agent;
			} else {
				let index = self.agents_storage.len();
				self.agents_storage.push((
					id,
					PlacedAgent {
						agent,
						position: None,
						velocity: Vector::new(0.0, 0.0, 0.0),
						displacement: Vector::new(0.0, 0.0, 0.0),
						passing: None,
					},
				));
				self.agent_indices.insert(id, index);
			}
		}
		while let Some(message) = self.drivers.read() {
			let id = message.handle().id();
			if message.data().driver().is_some() {
				self.driven.insert(id);
			} else {
				self.driven.remove(&id);
			}
		}
		// The route carries every entity's transforms, so only the areas' own count as changes.
		while let Some(message) = self.transforms.read() {
			let transform = message.transform();
			let position = transform.get_position();
			let scale = transform.scale();
			if !math::is_finite(position) || !scale.x().is_finite() || !scale.y().is_finite() || !scale.z().is_finite() {
				continue;
			}
			let id = message.handle().id();
			if !self.areas_by_id.is_empty()
				&& let Some((_, area_transform)) = self.areas_by_id.get_mut(&id)
			{
				*area_transform = Some(transform.clone());
				changed = true;
			}
			if let Some(&index) = self.agent_indices.get(&id) {
				let agent = &mut self.agents_storage[index].1;
				if let Some(previous) = agent.position {
					let step = position - previous;
					if is_finite_vector(step) {
						agent.displacement += step;
					}
				}
				agent.position = Some(position);
			}
		}
		self.update_agent_velocities(seconds);
		while let Some(message) = self.deletions.read() {
			let id = message.handle().id();
			self.driven.remove(&id);
			changed |= self.areas_by_id.remove(&id).is_some();
			let agent_removed = if let Some(index) = self.agent_indices.remove(&id) {
				self.agents_storage.swap_remove(index);
				if let Some(&(moved_id, _)) = self.agents_storage.get(index) {
					self.agent_indices.insert(moved_id, index);
				}
				true
			} else {
				false
			};
			#[cfg(feature = "headed")]
			if agent_removed && let Some(drawing) = &mut self.drawing {
				drawing.show_for(|drawing| &mut drawing.radii, id, std::iter::empty());
				drawing.show_for(|drawing| &mut drawing.paths, id, std::iter::empty());
			}
			#[cfg(not(feature = "headed"))]
			let _ = agent_removed;
		}

		if changed {
			self.mesh = self.build()?;
		}
		#[cfg(feature = "headed")]
		self.sync_debug_drawing(changed);
		Ok(())
	}

	/// Synchronizes navigation debug meshes with [`Self::debug_settings`], clearing any disabled category cleanly.
	#[cfg(feature = "headed")]
	fn sync_debug_drawing(&mut self, mesh_changed: bool) {
		if !self.debug_settings.any() {
			if let Some(mut drawing) = self.drawing.take() {
				drawing.clear();
			}
			return;
		}
		let drawing = self.drawing.get_or_insert_with(|| Drawing::new(&self.scope));
		if self.debug_settings.show_boundary() {
			if mesh_changed || !drawing.boundary_drawn {
				let edges = self.mesh.boundary().map(|(from, to)| line(from, to, BOUNDARY_COLOR));
				drawing.debug.show(&mut drawing.boundary, edges);
				drawing.boundary_drawn = true;
			}
		} else if drawing.boundary_drawn || !drawing.boundary.is_empty() {
			drawing.debug.show(&mut drawing.boundary, std::iter::empty());
			drawing.boundary_drawn = false;
		}
		if self.debug_settings.show_agents() {
			for (id, agent) in &self.agents_storage {
				if let Some(position) = agent.position
					&& !drawing.radii.contains_key(id)
				{
					let circle = DebugShape::Circle {
						center: position + Vector::new(0.0, LINE_HEIGHT, 0.0),
						radius: agent.agent.radius,
						normal: UnitVector::y_axis(),
					};
					drawing.show_for(
						|drawing| &mut drawing.radii,
						*id,
						std::iter::once(DebugMesh::new(circle, RADIUS_COLOR)),
					);
				}
			}
		} else if !drawing.radii.is_empty() {
			drawing.clear_map(|drawing| &mut drawing.radii);
		}
		if !self.debug_settings.show_paths() && !drawing.paths.is_empty() {
			drawing.clear_map(|drawing| &mut drawing.paths);
		}
	}

	/// Finds the route from where `agent` stands to `target`, moving both ends onto the mesh first.
	///
	/// The route describes the walkable surface, so its length measures progress and arrival independently of moving
	/// crowds. Pass a velocity toward a point along it to [`Self::steer`] to go around other agents. Keep `path` between
	/// searches to reuse its storage. With debug drawing on, the route stays visible until the next search.
	pub fn find_path<'path>(
		&mut self,
		agent: Handle,
		target: Point,
		path: &'path mut Vec<Point>,
	) -> Result<&'path [Point], NavigationPathError> {
		let id = agent.id();
		let position = self
			.agent_indices
			.get(&id)
			.and_then(|&index| self.agents_storage[index].1.position);
		let start = position
			.and_then(|position| self.mesh.closest_point(position))
			.ok_or(NavigationPathError::StartOutsideMesh)?;
		let target = self
			.mesh
			.closest_point(target)
			.ok_or(NavigationPathError::TargetOutsideMesh)?;
		self.mesh
			.find_path_into_with_scratch(start, target, &mut self.search, &mut self.polygon_path, path)?;
		#[cfg(feature = "headed")]
		if self.debug_settings.show_paths() {
			let drawing = self.drawing.get_or_insert_with(|| Drawing::new(&self.scope));
			let legs = path.windows(2).map(|pair| line(pair[0], pair[1], PATH_COLOR));
			drawing.show_for(|drawing| &mut drawing.paths, id, legs);
		}
		Ok(path)
	}

	/// Returns the mesh built at the latest update that changed an area.
	pub fn mesh(&self) -> &NavigationMesh {
		&self.mesh
	}

	/// Returns the velocity for `agent` to follow its route while passing crowds and staying on the mesh.
	///
	/// Call after [`Self::update`] with the velocity toward the next route point at the character's gait speed, or zero
	/// to stand. Moving agents retain their passing side and yield speed to a slower leader or a blocked forward
	/// range. Standing agents get a separation velocity only when crowded. Mesh boundaries can also reduce speed.
	/// With root-motion clips, choose the gait from the route's length to its endpoint, capped by
	/// [`NavigationSteering::following_speed`], turn toward the result's direction at the character's bounded rate,
	/// then publish the root-motion transform. Don't choose the gait from the result's speed: near each path corner
	/// the boundary lowers it below a walk.
	pub fn steer(&mut self, agent: Handle, velocity: Vector) -> NavigationSteering {
		let id = agent.id();
		// A driven agent's driver moves it, so its steering holds still.
		if self.driven.contains(&id) {
			return NavigationSteering {
				velocity: Vector::new(0.0, 0.0, 0.0),
				following_speed: f32::INFINITY,
				queued: false,
			};
		}
		let Some(&index) = self.agent_indices.get(&id) else {
			return NavigationSteering {
				velocity,
				following_speed: f32::INFINITY,
				queued: false,
			};
		};
		let placed = &self.agents_storage[index].1;
		let Some(position) = placed.position else {
			return NavigationSteering {
				velocity,
				following_speed: f32::INFINITY,
				queued: false,
			};
		};
		let NavigationAgent { radius, precedence } = placed.agent;
		let mut passing = placed.passing;
		let (velocity, following_speed, queued) = steering::steer(
			&self.mesh,
			(position, placed.velocity, radius, precedence),
			velocity,
			&mut passing,
			self.others(id),
		);
		self.agents_storage[index].1.passing = passing;
		NavigationSteering {
			velocity,
			following_speed,
			queued,
		}
	}

	/// Returns the identity, position, velocity, radius, and precedence of every other placed agent.
	fn others(&self, id: u32) -> impl Iterator<Item = (u32, Point, Vector, f32, f32)> + '_ {
		self.agents_storage
			.iter()
			.filter(move |(other_id, _)| *other_id != id)
			.filter_map(|(other_id, other)| {
				let NavigationAgent { radius, precedence } = other.agent;
				Some((*other_id, other.position?, other.velocity, radius, precedence))
			})
	}

	/// Averages each agent's tick displacement into its smoothed velocity and clears per-tick displacement.
	fn update_agent_velocities(&mut self, seconds: f32) {
		if !seconds.is_finite() || seconds <= 0.0 {
			for (_, agent) in &mut self.agents_storage {
				agent.displacement = Vector::zero();
			}
			return;
		}
		// Root-motion strides speed up and slow down within each step, so velocities average this update's displacement
		// into the last quarter of a second's instead of taking it alone.
		let follow = 1.0 - (-seconds / VELOCITY_AVERAGE_SECONDS).exp();
		#[cfg(feature = "headed")]
		let draw_agents = self.debug_settings.show_agents();
		#[cfg(feature = "headed")]
		let mut drawing = if draw_agents {
			Some(self.drawing.get_or_insert_with(|| Drawing::new(&self.scope)))
		} else {
			None
		};
		for (id, agent) in &mut self.agents_storage {
			let id = *id;
			if !is_finite_vector(agent.velocity) {
				agent.velocity = Vector::zero();
			}
			let next_velocity = agent.velocity + (agent.displacement / seconds - agent.velocity) * follow;
			agent.velocity = if is_finite_vector(next_velocity) {
				next_velocity
			} else {
				Vector::zero()
			};
			#[cfg(not(feature = "headed"))]
			let _ = id;
			// An agent's radius is drawn where it stands, and again wherever it moves.
			#[cfg(feature = "headed")]
			if let (Some(drawing), Some(position)) = (drawing.as_deref_mut(), agent.position)
				&& (agent.displacement.length() > 0.0 || !drawing.radii.contains_key(&id))
			{
				let circle = DebugShape::Circle {
					center: position + Vector::new(0.0, LINE_HEIGHT, 0.0),
					radius: agent.agent.radius,
					normal: UnitVector::y_axis(),
				};
				let mesh = DebugMesh::new(circle, RADIUS_COLOR);
				drawing.show_for(|drawing| &mut drawing.radii, id, std::iter::once(mesh));
			}
			agent.displacement = Vector::zero();
		}
	}

	/// Builds a mesh from every placed area, in creation order.
	fn build(&self) -> Result<NavigationMesh, NavigationMeshBuildError> {
		let mut walkable = Vec::new();
		let mut obstacles = Vec::new();
		for (area, transform) in self.areas_by_id.values() {
			let Some(corners) = transform.as_ref().and_then(|transform| area.corners(transform)) else {
				continue;
			};
			match area {
				NavigationArea::Walkable { .. } => walkable.push(corners),
				NavigationArea::Obstacle { .. } => obstacles.push(corners),
			}
		}
		NavigationMesh::from_areas(&walkable, &obstacles)
	}
}

/// Returns whether every component of `vector` is finite.
fn is_finite_vector(vector: Vector) -> bool {
	vector.x().is_finite() && vector.y().is_finite() && vector.z().is_finite()
}

/// How long, in seconds, agent velocities average displacements over.
const VELOCITY_AVERAGE_SECONDS: f32 = 0.25;

/// How far above the surface, in meters, debug lines are drawn.
#[cfg(feature = "headed")]
const LINE_HEIGHT: f32 = 0.05;

#[cfg(feature = "headed")]
const BOUNDARY_COLOR: RGBA = RGBA::new(0.2, 0.9, 1.0, 1.0);
#[cfg(feature = "headed")]
const RADIUS_COLOR: RGBA = RGBA::new(0.7, 0.3, 1.0, 1.0);
#[cfg(feature = "headed")]
const PATH_COLOR: RGBA = RGBA::new(1.0, 0.8, 0.1, 1.0);

#[cfg(test)]
mod tests {
	use math::{Orientation, Scale, distance_xz};
	use resource_management::parameters::Parameter;

	use super::*;
	use crate::core::{
		factory::Creator as _,
		messaging::{
			channel::Channel as _,
			message_bus::{MessageBus, MessageBusConfig},
		},
	};

	const WALK_TICKS: usize = 60;
	const WALK: f32 = 1.4;

	fn tick() -> MediaTime {
		MediaTime::from_seconds_f32(1.0 / 60.0)
	}

	fn east() -> Vector {
		Vector::new(1.0, 0.0, 0.0)
	}

	fn wrap(angle: f32) -> f32 {
		let pi = std::f32::consts::PI;
		(angle + pi).rem_euclid(2.0 * pi) - pi
	}

	struct NavRig {
		bus: MessageBus,
		world: MessageScope,
		navigation: Navigation,
	}

	impl NavRig {
		fn with_params(params: &[Parameter]) -> Self {
			let bus = MessageBus::new(MessageBusConfig::new(1 << 20)).expect("valid bus");
			let world = bus.new_scope("world");
			let navigation = Navigation::new(&world, params);
			Self { bus, world, navigation }
		}

		fn empty() -> Self {
			Self::with_params(&[])
		}

		/// World with an adopted 10 m square walkable floor.
		fn floor() -> Self {
			let mut rig = Self::empty();
			rig.bus.begin_tick();
			rig.place(NavigationArea::walkable(5.0, 5.0), Transform::identity());
			rig.update();
			rig
		}

		fn place(&self, area: NavigationArea, transform: Transform) -> Handle {
			self.world.create(area).with(transform).handle()
		}

		fn agent(&self, x: f32, z: f32) -> Handle {
			self.agent_with(NavigationAgent::new(0.35), x, z)
		}

		fn agent_with(&self, agent: NavigationAgent, x: f32, z: f32) -> Handle {
			self.world
				.create(agent)
				.with(Transform::from_position(Point::new(x, 0.0, z)))
				.handle()
		}

		fn set_transform(&self, handle: Handle, transform: Transform) {
			self.world
				.channel::<TransformationUpdate>()
				.send(TransformationUpdate::new(handle, transform));
		}

		fn move_to(&self, handle: Handle, x: f32, z: f32) {
			self.set_transform(handle, Transform::from_position(Point::new(x, 0.0, z)));
		}

		fn delete(&self, handle: Handle) {
			self.world.channel::<DeleteMessage>().send(DeleteMessage::new(handle));
		}

		fn update(&mut self) {
			self.navigation.update(tick()).expect("navigation update");
		}

		fn steer(&mut self, agent: Handle, velocity: Vector) -> NavigationSteering {
			self.navigation.steer(agent, velocity)
		}

		/// Walks each agent at its velocity for 1 second ending at `[x, z]` so velocity averaging settles.
		fn walk(&mut self, walks: &[(Handle, [f32; 2], Vector)]) {
			for step in (0..WALK_TICKS).rev() {
				self.bus.begin_tick();
				for &(agent, [x, z], velocity) in walks {
					let behind = velocity * (step as f32 / WALK_TICKS as f32);
					self.move_to(agent, x - behind.x(), z - behind.z());
				}
				self.update();
			}
		}
	}

	#[test]
	fn driven_agent_holds_still_until_released_while_others_steer_around_it() {
		let mut rig = NavRig::floor();
		let driven = rig.agent(0.0, 0.0);
		let walker = rig.agent(-1.0, 0.0);
		rig.bus.begin_tick();
		rig.world
			.factory::<crate::simulation::space::Driven>()
			.derive(driven, crate::simulation::space::Driven::by(walker));
		rig.update();

		let held = rig.steer(driven, east() * WALK);
		assert_eq!(held.velocity, Vector::zero());
		assert!(!held.queued);
		assert!(rig.steer(walker, east() * WALK).velocity.z().abs() > 0.0);

		rig.bus.begin_tick();
		rig.world
			.factory::<crate::simulation::space::Driven>()
			.derive(driven, crate::simulation::space::Driven::released());
		rig.update();
		assert_eq!(rig.steer(driven, east() * WALK).velocity, east() * WALK);
	}

	#[test]
	fn mesh_tracks_area_creation_movement_and_deletion() {
		let mut rig = NavRig::empty();

		rig.bus.begin_tick();
		rig.place(NavigationArea::walkable(5.0, 5.0), Transform::identity());
		let wall = rig.place(
			NavigationArea::obstacle(0.5, 6.0),
			Transform::from_position(Point::new(2.0, 0.0, 0.0)),
		);
		rig.update();

		let mesh = rig.navigation.mesh();
		assert_eq!(mesh.locate_polygon(Point::new(2.0, 0.0, 0.0)), None);
		assert!(mesh.locate_polygon(Point::new(-2.0, 0.0, 0.0)).is_some());
		assert!(mesh.find_path(Point::new(0.0, 0.0, 0.0), Point::new(4.0, 0.0, 0.0)).is_err());

		rig.bus.begin_tick();
		rig.move_to(wall, -2.0, 0.0);
		rig.update();
		let mesh = rig.navigation.mesh();
		assert!(mesh.locate_polygon(Point::new(2.0, 0.0, 0.0)).is_some());
		assert_eq!(mesh.locate_polygon(Point::new(-2.0, 0.0, 0.0)), None);

		rig.bus.begin_tick();
		rig.delete(wall);
		rig.update();
		assert!(rig.navigation.mesh().locate_polygon(Point::new(-2.0, 0.0, 0.0)).is_some());
	}

	#[test]
	fn area_respects_transform_position_and_orientation() {
		let mut rig = NavRig::empty();
		let quarter_turn = Orientation::try_from_axis_angle(
			crate::configuration::constants::up(),
			math::Radians::new(std::f32::consts::FRAC_PI_2),
		)
		.unwrap();

		rig.bus.begin_tick();
		rig.place(
			NavigationArea::walkable(4.0, 1.0),
			Transform::new(Point::new(10.0, 2.0, 0.0), Scale::identity(), quarter_turn),
		);
		// Areas without a transform are excluded from the mesh.
		rig.world.create(NavigationArea::walkable(1.0, 1.0));
		rig.update();

		let mesh = rig.navigation.mesh();
		assert!(mesh.locate_polygon(Point::new(10.0, 2.0, 3.5)).is_some());
		assert_eq!(mesh.locate_polygon(Point::new(13.5, 2.0, 0.0)), None);
		assert_eq!(mesh.locate_polygon(Point::new(0.0, 0.0, 0.0)), None);
		assert_eq!(mesh.project_point(Point::new(10.0, 2.0, -3.5)).map(|p| p.y()), Some(2.0));
	}

	#[test]
	fn area_respects_dynamic_transform_scale_including_zero() {
		let mut rig = NavRig::empty();

		rig.bus.begin_tick();
		let floor = rig.place(
			NavigationArea::walkable(2.0, 1.0),
			Transform::new(Point::origin(), Scale::new(2.0, 1.0, -1.0), Orientation::identity()),
		);
		rig.update();
		let mesh = rig.navigation.mesh();
		assert!(mesh.locate_polygon(Point::new(3.5, 0.0, 0.5)).is_some());
		assert_eq!(mesh.locate_polygon(Point::new(4.5, 0.0, 0.0)), None);
		assert_eq!(mesh.locate_polygon(Point::new(0.0, 0.0, 1.5)), None);

		rig.bus.begin_tick();
		rig.set_transform(
			floor,
			Transform::new(Point::origin(), Scale::new(0.5, 1.0, 3.0), Orientation::identity()),
		);
		rig.update();
		let mesh = rig.navigation.mesh();
		assert_eq!(mesh.locate_polygon(Point::new(3.5, 0.0, 0.0)), None);
		assert!(mesh.locate_polygon(Point::new(0.5, 0.0, 2.5)).is_some());

		rig.bus.begin_tick();
		rig.set_transform(
			floor,
			Transform::new(Point::origin(), Scale::new(0.0, 1.0, 1.0), Orientation::identity()),
		);
		rig.update();
		assert_eq!(rig.navigation.mesh().locate_polygon(Point::origin()), None);
	}

	#[test]
	fn open_ground_and_sideways_neighbors_preserve_velocity() {
		let mut rig = NavRig::floor();
		rig.bus.begin_tick();
		let open = rig.agent(0.0, 0.0);
		rig.agent(0.0, 3.0);
		rig.update();
		assert_eq!(rig.steer(open, east() * WALK).velocity, east() * WALK);
		assert_eq!(rig.steer(open, Vector::zero()).velocity, Vector::zero());

		let mut rig = NavRig::floor();
		rig.bus.begin_tick();
		let flanked = rig.agent(0.0, 0.0);
		rig.agent(0.0, 0.7);
		rig.agent(0.0, -0.7);
		rig.update();
		assert_eq!(rig.steer(flanked, east() * WALK).velocity, east() * WALK);
	}

	#[test]
	fn agent_sidesteps_standing_blocker_at_gait_speed_toward_existing_offset() {
		let mut rig = NavRig::floor();
		rig.bus.begin_tick();
		let center = rig.agent(0.0, 0.0);
		rig.agent(1.5, 0.0);
		rig.update();
		let steered = rig.steer(center, east() * WALK).velocity;
		assert!(steered.z().abs() > 0.0);
		assert!((steered.length() - WALK).abs() < 0.001);

		let mut rig = NavRig::floor();
		rig.bus.begin_tick();
		let left = rig.agent(0.0, 0.1);
		let right = rig.agent(0.0, -0.1);
		rig.agent(1.5, 0.0);
		rig.update();
		assert!(rig.steer(left, east() * WALK).velocity.z() > 0.0);
		assert!(rig.steer(right, east() * WALK).velocity.z() < 0.0);
	}

	#[test]
	fn agent_avoids_crossing_neighbor_but_ignores_one_that_has_passed() {
		let mut rig = NavRig::floor();
		rig.bus.begin_tick();
		let walker = rig.agent(0.0, 0.0);
		let crosser = rig.agent(2.0, -2.0 - WALK);
		let passed = rig.agent(-1.0, -1.0 - WALK);
		let north = Vector::new(0.0, 0.0, WALK);
		rig.walk(&[(crosser, [2.0, -2.0], north), (passed, [-1.0, -1.0], north)]);

		assert_ne!(rig.steer(walker, east() * WALK).velocity, east() * WALK);
		rig.delete(crosser);
		rig.bus.begin_tick();
		rig.update();
		assert_eq!(rig.steer(walker, east() * WALK).velocity, east() * WALK);
	}

	#[test]
	fn agent_swerves_around_shoulder_to_shoulder_pair() {
		let mut rig = NavRig::floor();
		rig.bus.begin_tick();
		let walker = rig.agent(0.0, 0.0);
		rig.agent(1.5, 0.35);
		rig.agent(1.5, -0.35);
		rig.update();
		assert!(rig.steer(walker, east() * WALK).velocity.z().abs() > 0.3);
	}

	#[test]
	fn fixed_speed_crowd_passing_preserves_route_distance_clearance_and_direction() {
		let mut rig = NavRig::floor();
		rig.bus.begin_tick();
		let walker = rig.agent(-3.0, 0.0);
		rig.agent(0.0, 0.35);
		rig.agent(0.0, -0.35);
		rig.update();

		let target = Point::new(3.0, 0.0, 0.0);
		let mut position = Point::new(-3.0, 0.0, 0.0);
		let mut heading = std::f32::consts::FRAC_PI_2;
		let mut planned = east();
		let mut path = Vec::new();
		let mut last_plan = None::<f32>;
		let mut previous_turn = 0.0_f32;
		let mut reversals = 0;
		let mut closest = f32::INFINITY;

		for frame in 0..360 {
			rig.bus.begin_tick();
			rig.move_to(walker, position.x(), position.z());
			rig.update();
			if distance_xz(position, target) < 0.3 {
				break;
			}
			if frame % 6 == 0 {
				let found = rig.navigation.find_path(walker, target, &mut path).expect("route");
				let remaining: f32 = found.windows(2).map(|p| distance_xz(p[0], p[1])).sum();
				assert!((remaining - distance_xz(position, target)).abs() < 0.001);
				let toward = (target - position).normalized().unwrap().into_vector() * WALK;
				planned = rig.steer(walker, toward).velocity;
				assert!((planned.length() - WALK).abs() < 0.001);
				let angle = planned.x().atan2(planned.z());
				if let Some(last) = last_plan {
					let turn = wrap(angle - last);
					if turn.abs() > 0.15 && previous_turn.abs() > 0.15 && turn * previous_turn < 0.0 {
						reversals += 1;
					}
					previous_turn = turn;
				}
				last_plan = Some(angle);
			}
			// Root-motion controller: fixed walking speed and bounded turn rate.
			let turn = wrap(planned.x().atan2(planned.z()) - heading).clamp(-2.6 / 60.0, 2.6 / 60.0);
			heading += turn;
			position += Vector::new(heading.sin(), 0.0, heading.cos()) * (WALK / 60.0);
			for z in [-0.35, 0.35] {
				closest = closest.min(distance_xz(position, Point::new(0.0, 0.0, z)));
			}
		}
		assert!(distance_xz(position, target) < 0.3);
		assert!(closest >= 0.7, "closest: {closest}");
		assert_eq!(reversals, 0);
	}

	#[test]
	fn follower_yields_to_moving_leader_and_passes_after_it_stops() {
		let mut rig = NavRig::floor();
		rig.bus.begin_tick();
		let follower = rig.agent(-2.0, 0.0);
		let leader = rig.agent(-WALK, 0.0);
		rig.walk(&[(leader, [0.0, 0.0], east() * WALK)]);

		let following = rig.steer(follower, east() * 6.5).velocity;
		assert!(following.x() >= WALK && following.x() < 6.5);
		assert!(following.z().abs() < 0.001);

		for _ in 0..120 {
			rig.bus.begin_tick();
			rig.update();
		}
		let passing = rig.steer(follower, east() * WALK).velocity;
		assert!((passing.length() - WALK).abs() < 0.001);
		assert!(passing.z().abs() > 0.1);
	}

	#[test]
	fn closed_forward_range_queues_until_gap_opens_and_ignores_trailing_neighbor() {
		let mut rig = NavRig::floor();
		rig.bus.begin_tick();
		let walker = rig.agent(0.0, 0.0);
		let left = rig.agent(0.3, 0.2);
		let right = rig.agent(0.3, -0.2);
		rig.update();

		let blocked = rig.steer(walker, east() * WALK);
		assert!(blocked.queued);
		assert_eq!(blocked.velocity, Vector::zero());

		rig.bus.begin_tick();
		rig.move_to(left, 2.0, 0.2);
		rig.move_to(right, 2.0, -0.2);
		rig.update();
		let passing = rig.steer(walker, east() * WALK);
		assert!(!passing.queued);
		assert!(passing.velocity.x() > 0.0);

		// A neighbor behind the leader must not queue it.
		let mut rig = NavRig::floor();
		rig.bus.begin_tick();
		let leader = rig.agent(0.0, 0.0);
		rig.agent(-0.3, 0.15);
		rig.update();
		let steered = rig.steer(leader, east() * WALK);
		assert!(!steered.queued);
		assert_eq!(steered.velocity, east() * WALK);
	}

	#[test]
	fn standing_agents_separate_when_crowded_and_respect_precedence() {
		let mut rig = NavRig::floor();
		rig.bus.begin_tick();
		let alone = rig.agent(-3.0, 0.0);
		let crowded = rig.agent(2.0, 0.0);
		rig.agent(2.5, 0.0);
		rig.update();

		assert_eq!(rig.steer(alone, Vector::zero()).velocity, Vector::zero());
		let step = rig.steer(crowded, Vector::zero()).velocity;
		assert!(step.x() < 0.0 && step.length() <= 2.0);

		let mut rig = NavRig::floor();
		rig.bus.begin_tick();
		let settled = rig.agent_with(NavigationAgent::new(0.35).with_precedence(1.0), 2.0, 0.0);
		let late = rig.agent(2.5, 0.0);
		rig.update();
		assert_eq!(rig.steer(settled, Vector::zero()).velocity, Vector::zero());
		assert!(rig.steer(late, Vector::zero()).velocity.x() > 0.0);
	}

	#[test]
	fn mesh_boundary_slides_inward_approaches_and_allows_reentry_from_outside() {
		let mut rig = NavRig::floor();
		rig.bus.begin_tick();
		let walker = rig.agent(4.9, 0.0);
		rig.update();
		let north = Vector::new(0.0, 0.0, WALK);

		let into = rig.steer(walker, east() * WALK).velocity;
		assert!(into.x() < 0.25 * WALK && into.x() >= 0.0);
		assert_eq!(rig.steer(walker, north).velocity, north);
		let along = WALK / 2f32.sqrt();
		let slant = rig.steer(walker, Vector::new(along, 0.0, along)).velocity;
		assert_eq!(slant.z(), along);
		assert!(slant.x() < 0.25 * WALK);

		rig.bus.begin_tick();
		let outside = rig.agent(5.5, 3.0);
		rig.update();
		assert_eq!(rig.steer(outside, -east() * WALK).velocity, -east() * WALK);
		assert_eq!(rig.steer(outside, (east() + north) * WALK).velocity, north * WALK);
	}

	#[cfg(feature = "headed")]
	#[test]
	fn pathfinding_clamps_target_rejects_unplaced_and_emits_debug_meshes() {
		let mut rig = NavRig::with_params(&[Parameter::new("debug", "true")]);
		let mut meshes = rig.world.factory::<DebugMesh>().listener();
		rig.bus.begin_tick();
		rig.place(NavigationArea::walkable(5.0, 5.0), Transform::identity());
		let walker = rig.agent(-3.0, 0.0);
		let unplaced: Handle = rig.world.create(NavigationAgent::new(0.35)).handle();
		rig.update();
		let mut path = Vec::new();

		let found = rig.navigation.find_path(walker, Point::new(7.0, 0.0, 0.0), &mut path).unwrap();
		assert_eq!(found, [Point::new(-3.0, 0.0, 0.0), Point::new(5.0, 0.0, 0.0)]);
		assert_eq!(
			rig.navigation.find_path(unplaced, Point::origin(), &mut path),
			Err(NavigationPathError::StartOutsideMesh)
		);

		// 4 boundary edges + 1 agent radius + 1 path segment.
		let mut drawn = 0;
		while meshes.read().is_some() {
			drawn += 1;
		}
		assert_eq!(drawn, 6);
	}

	#[cfg(feature = "headed")]
	#[test]
	fn debug_drawing_toggles_live_via_runtime_configuration_and_clears_disabled_categories() {
		use crate::configuration::{Configuration, ConfigurationUpdateState, ConfigurationValue};

		let bus = MessageBus::new(MessageBusConfig::new(1 << 20)).expect("a valid bus");
		let world = bus.new_scope("world");
		let configuration = Configuration::new();
		let port = configuration.register(Navigation::DEBUG_CONFIGURATION);
		let navigation = Navigation::new(&world, &[][..] as &[Parameter]).with_configuration(port);

		let params: Vec<(String, ConfigurationValue)> = configuration
			.parameters()
			.into_iter()
			.map(|p| (p.name, p.value))
			.collect();
		assert_eq!(
			params,
			vec![
				("navigation.debug".into(), ConfigurationValue::Bool(false)),
				("navigation.debug.agents".into(), ConfigurationValue::Bool(false)),
				("navigation.debug.boundary".into(), ConfigurationValue::Bool(false)),
				("navigation.debug.paths".into(), ConfigurationValue::Bool(false)),
			]
		);

		let mut created = world.factory::<DebugMesh>().listener();
		let mut deleted = world.channel::<DeleteMessage>().listener();
		let mut rig = NavRig { bus, world, navigation };
		let mut shown = BTreeMap::<u32, DebugShape>::new();
		let sync_shown = |created: &mut DefaultListener<CreateMessage<DebugMesh>>,
		                  deleted: &mut DefaultListener<DeleteMessage>,
		                  shown: &mut BTreeMap<u32, DebugShape>| {
			while let Some(message) = created.read() {
				shown.insert(message.handle().id(), message.data().shape().clone());
			}
			while let Some(message) = deleted.read() {
				shown.remove(&message.handle().id());
			}
		};

		rig.bus.begin_tick();
		rig.place(NavigationArea::walkable(5.0, 5.0), Transform::identity());
		let walker = rig.agent(-3.0, 0.0);
		rig.update();
		let mut path = Vec::new();
		rig.navigation.find_path(walker, Point::new(4.0, 0.0, 0.0), &mut path).unwrap();
		sync_shown(&mut created, &mut deleted, &mut shown);
		assert!(shown.is_empty(), "off by default draws nothing");

		// Turn on boundary alone after mesh is already built: boundary draws immediately without area changes.
		let id = configuration.update("navigation.debug.boundary", ConfigurationValue::Bool(true));
		rig.bus.begin_tick();
		rig.update();
		sync_shown(&mut created, &mut deleted, &mut shown);
		assert!(matches!(
			configuration.event(id).unwrap().state(),
			ConfigurationUpdateState::Set {
				value: ConfigurationValue::Bool(true)
			}
		));
		assert_eq!(shown.len(), 4, "4 boundary segments draw without agent circles or paths");

		// Master toggle enables agents and paths as well.
		configuration.update("navigation.debug.boundary", ConfigurationValue::Bool(false));
		configuration.update("navigation.debug", ConfigurationValue::Bool(true));
		rig.bus.begin_tick();
		rig.update();
		rig.navigation.find_path(walker, Point::new(4.0, 0.0, 0.0), &mut path).unwrap();
		sync_shown(&mut created, &mut deleted, &mut shown);
		assert_eq!(shown.len(), 6, "4 boundary edges + 1 agent circle + 1 path segment");

		// Disabling master toggle clears every navigation debug mesh cleanly.
		configuration.update("navigation.debug", ConfigurationValue::Bool(false));
		rig.bus.begin_tick();
		rig.update();
		sync_shown(&mut created, &mut deleted, &mut shown);
		assert!(shown.is_empty(), "all navigation debug meshes clear when disabled");

		// Re-enabling agents alone draws stationary agent circles again.
		configuration.update("navigation.debug.agents", ConfigurationValue::Bool(true));
		rig.bus.begin_tick();
		rig.update();
		sync_shown(&mut created, &mut deleted, &mut shown);
		assert_eq!(shown.len(), 1, "stationary agent radius re-appears cleanly");
	}

	#[test]
	fn unknown_agent_keeps_requested_velocity() {
		let mut rig = NavRig::floor();
		let unplaced: Handle = rig.world.create(NavigationAgent::new(0.35)).handle();
		assert_eq!(rig.steer(unplaced, east() * 2.0).velocity, east() * 2.0);
	}

	#[test]
	fn non_finite_transforms_and_overflowing_area_scales_do_not_corrupt_navigation() {
		let mut rig = NavRig::empty();
		rig.bus.begin_tick();
		rig.place(NavigationArea::walkable(5.0, 5.0), Transform::identity());
		// Infinite scale and finite scale that overflows `half_extents * scale` must be skipped cleanly.
		rig.place(
			NavigationArea::walkable(5.0, 5.0),
			Transform::new(Point::origin(), Scale::new(f32::INFINITY, 1.0, 1.0), Orientation::identity()),
		);
		rig.place(
			NavigationArea::obstacle(5.0, 5.0),
			Transform::new(Point::origin(), Scale::new(1.0e38, 1.0, 1.0), Orientation::identity()),
		);
		let walker = rig.agent(0.0, 0.0);
		let blocker = rig.agent(1.5, 0.0);
		rig.update();

		// Valid walkable floor still built despite the bad areas.
		assert!(rig.navigation.mesh().locate_polygon(Point::origin()).is_some());

		// Send NaN transform and zero/negative delta ticks; agent velocity must remain finite and steering functional.
		rig.bus.begin_tick();
		rig.set_transform(walker, Transform::from_position(Point::new(f32::NAN, 0.0, 0.0)));
		rig.set_transform(blocker, Transform::from_position(Point::new(f32::INFINITY, 0.0, 0.0)));
		rig.update();

		rig.bus.begin_tick();
		rig.navigation.update(MediaTime::ZERO).expect("zero dt");
		rig.bus.begin_tick();
		rig.navigation.update(MediaTime::from_seconds_f32(-1.0 / 60.0)).expect("negative dt");

		rig.bus.begin_tick();
		rig.move_to(walker, 0.1, 0.0);
		rig.update();
		let steered = rig.steer(walker, east() * WALK);
		assert!(
			steered.velocity.x().is_finite()
				&& steered.velocity.y().is_finite()
				&& steered.velocity.z().is_finite(),
			"steered={:?}",
			steered.velocity
		);
		assert!(steered.velocity.z().abs() > 0.0);
	}
}

use std::collections::BTreeMap;

use math::{Point, Vector};
use resource_management::parameters::Parameters;
#[cfg(feature = "headed")]
use {
	crate::{
		configuration::{Accepts, ConfigurationPort, Read, Setting},
		rendering::debug::{DebugDrawing, DebugMesh, DebugShape},
	},
	math::UnitVector,
	utils::RGBA,
};

use super::{NavigationMesh, NavigationMeshBuildError, NavigationPathError, NodeHandle, PathSearch, steering};
use crate::{
	MediaTime,
	core::{
		factory::CreateMessage,
		handle::Handle,
		messaging::listener::{DefaultListener, Listener as _},
		messaging::message::DeleteMessage,
		messaging::message_bus::MessageScope,
	},
	simulation::space::{Transform, TransformationUpdate},
};
