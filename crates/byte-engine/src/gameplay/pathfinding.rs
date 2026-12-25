//! Graph search, navigation meshes, and XZ-plane path finding.
//!
//! Declare where agents walk with [`NavigationArea`] components on the world and let a [`Navigation`] system build
//! their [`NavigationMesh`]; then call [`NavigationMesh::find_path`] on it for a string-pulled world-space path, and
//! [`Navigation::steer`] to keep each [`NavigationAgent`] moving along it clear of the others.
//! Build a mesh directly with [`NavigationMesh::from_areas`] or [`NavigationMesh::new`] when the polygons don't come
//! from the world. Use [`a_star`] for one search on an arbitrary graph, and [`a_star_batch`] or a retained
//! [`PathSearch`] when several searches share one graph, so they also share their working storage.

mod area_mesh;
mod navigation;
mod navigation_mesh;
mod steering;

pub use navigation::{Navigation, NavigationAgent, NavigationArea, NavigationSteering};
pub use navigation_mesh::{
	NAVIGATION_TOLERANCE, NavigationMesh, NavigationMeshBuildError, NavigationPathError, NavigationPortal,
	NavigationVertexHandle, StringPullError, string_pull, string_pull_into,
};

/// Finds the lowest-cost path from `start` to `target`.
///
/// `distance` must return a non-negative, finite edge cost for adjacent nodes and
/// an admissible cost estimate for other node pairs. The returned path includes
/// both endpoints, or is empty when the target is unreachable.
pub fn a_star<T>(
	start: NodeHandle,
	target: NodeHandle,
	graph: &impl Graph<T>,
	distance: impl Fn(NodeHandle, NodeHandle) -> f32,
) -> Vec<NodeHandle> {
	let mut path = Vec::new();
	PathSearch::new().find_into(start, target, graph, distance, &mut path);
	path
}

/// Finds a lowest-cost path for every `(start, target)` request on one graph.
///
/// The requests share one [`PathSearch`], so the batch allocates its working
/// storage once instead of once per request. `resolve` receives each request's
/// index and its path in request order; the path is empty when the target is
/// unreachable. Build the graph once before calling this so the batch also
/// shares that cost.
pub fn a_star_batch<T>(
	requests: impl IntoIterator<Item = (NodeHandle, NodeHandle)>,
	graph: &impl Graph<T>,
	distance: impl Fn(NodeHandle, NodeHandle) -> f32,
	mut resolve: impl FnMut(usize, &[NodeHandle]),
) {
	let mut search = PathSearch::new();
	let mut path = Vec::new();
	for (index, (start, target)) in requests.into_iter().enumerate() {
		search.find_into(start, target, graph, &distance, &mut path);
		resolve(index, &path);
	}
}

/// The `PathSearch` struct retains A* working storage so repeated searches do not allocate.
///
/// Keep one per system that searches every tick, or let [`a_star_batch`] own one
/// for a batch. A search may run on any graph; storage grows to the largest
/// graph seen. `P` is what a search carries along its route, such as the point a
/// navigation mesh path enters each polygon at; a plain graph search carries
/// nothing.
pub struct PathSearch<P = ()> {
	frontier: BinaryHeap<FrontierEntry>,
	paths: Vec<PathState<P>>,
	/// Monotonic stamp identifying entries written during the active search so resets are O(1).
	generation: u32,
}

impl<P> Default for PathSearch<P> {
	fn default() -> Self {
		Self {
			frontier: BinaryHeap::new(),
			paths: Vec::new(),
			generation: 0,
		}
	}
}

impl PathSearch {
	pub fn new() -> Self {
		Self::default()
	}

	/// Finds the lowest-cost path from `start` to `target` and writes it into `path`.
	///
	/// `path` is replaced. It includes both endpoints, or is left empty when the
	/// target is unreachable; the return value reports reachability. See
	/// [`a_star`] for the `distance` contract.
	pub fn find_into<T>(
		&mut self,
		start: NodeHandle,
		target: NodeHandle,
		graph: &impl Graph<T>,
		distance: impl Fn(NodeHandle, NodeHandle) -> f32,
		path: &mut Vec<NodeHandle>,
	) -> bool {
		self.find_with(
			start,
			(),
			target,
			graph,
			|from, (), to| (distance(from, to), ()),
			|node, ()| distance(node, target),
			path,
		)
	}
}

impl<P: Copy> PathSearch<P> {
	/// Finds the lowest-cost path from `start`, carrying `payload`, to `target` and writes it into `path`.
	///
	/// `step` gives the cost of going from a node, with what the route carries there, to a neighbor, and what the
	/// route carries into the neighbor; `heuristic` estimates the cost left from a node with what it carries, and
	/// must not overestimate it for the path to be the cheapest. Use it when a step's cost depends on how the route
	/// arrived, such as where it crosses into a polygon. `path` is replaced as in [`Self::find_into`].
	pub fn find_with<T>(
		&mut self,
		start: NodeHandle,
		payload: P,
		target: NodeHandle,
		graph: &impl Graph<T>,
		step: impl Fn(NodeHandle, P, NodeHandle) -> (f32, P),
		heuristic: impl Fn(NodeHandle, P) -> f32,
		path: &mut Vec<NodeHandle>,
	) -> bool {
		path.clear();
		let node_count = graph.node_count();
		if start as usize >= node_count || target as usize >= node_count {
			return false;
		}
		self.generation = self.generation.wrapping_add(1);
		if self.generation == 0 {
			// Wrapped around u32::MAX; clear stale stamps once so generation 1 starts fresh.
			for state in &mut self.paths {
				state.generation = 0;
			}
			self.generation = 1;
		}
		let generation = self.generation;
		let Self { frontier, paths, .. } = self;
		frontier.clear();
		frontier.push(FrontierEntry {
			priority: 0f32,
			cost: 0f32,
			node: start,
		});
		debug_assert!(
			node_count <= NO_PREDECESSOR as usize,
			"graph node count exceeds reserved sentinel handle"
		);
		if paths.len() < node_count {
			paths.resize(
				node_count,
				PathState {
					generation: 0,
					cost: 0f32,
					predecessor: NO_PREDECESSOR,
					payload,
				},
			);
		}
		paths[start as usize] = PathState {
			generation,
			cost: 0f32,
			predecessor: NO_PREDECESSOR,
			payload,
		};

		while let Some(FrontierEntry { cost, node, .. }) = frontier.pop() {
			let current_path = paths[node as usize];
			if current_path.generation != generation {
				continue;
			}

			// Cheaper routes leave their previous entries in the heap.
			if cost > current_path.cost {
				continue;
			}

			if node == target {
				break;
			}

			for next in graph.neighbors(node) {
				if next as usize >= node_count {
					continue;
				}
				let (step_cost, payload) = step(node, current_path.payload, next);
				if !is_valid_cost(step_cost) {
					continue;
				}
				let new_cost = current_path.cost + step_cost;
				let h = heuristic(next, payload);
				let priority = new_cost + h;
				if !is_valid_cost(h) || !priority.is_finite() {
					continue;
				}
				let next_path = &mut paths[next as usize];
				if next_path.generation != generation || new_cost < next_path.cost {
					*next_path = PathState {
						generation,
						cost: new_cost,
						predecessor: node,
						payload,
					};
					frontier.push(FrontierEntry {
						priority,
						cost: new_cost,
						node: next,
					});
				}
			}
		}

		if paths[target as usize].generation != generation {
			return false;
		}
		reconstruct_path(paths, generation, start, target, node_count, path)
	}
}

/// Returns whether a step cost or heuristic estimate is finite and non-negative.
fn is_valid_cost(value: f32) -> bool {
	value.is_finite() && value >= 0.0
}

/// Rebuilds the node path from `target` back to `start`, bounded by `node_count` so cycles can never hang or OOM.
fn reconstruct_path<P: Copy>(
	paths: &[PathState<P>],
	generation: u32,
	start: NodeHandle,
	target: NodeHandle,
	node_count: usize,
	path: &mut Vec<NodeHandle>,
) -> bool {
	let mut current = target;
	for _ in 0..node_count {
		path.push(current);
		if current == start {
			path.reverse();
			return true;
		}
		let state = paths[current as usize];
		if state.generation != generation
			|| state.predecessor == NO_PREDECESSOR
			|| state.predecessor as usize >= node_count
		{
			path.clear();
			return false;
		}
		current = state.predecessor;
	}
	path.clear();
	false
}

/// The `FrontierEntry` struct prioritizes a pending node and detects outdated routes.
struct FrontierEntry {
	priority: f32,
	cost: f32,
	node: NodeHandle,
}

/// Sentinel stored in [`PathState::predecessor`] for the start node, avoiding an `Option` discriminant.
const NO_PREDECESSOR: NodeHandle = NodeHandle::MAX;

/// The `PathState` struct stores the best-known route to a visited node, with what the route carries there.
struct PathState<P> {
	generation: u32,
	cost: f32,
	predecessor: NodeHandle,
	payload: P,
}

impl<P: Copy> Clone for PathState<P> {
	fn clone(&self) -> Self {
		*self
	}
}

impl<P: Copy> Copy for PathState<P> {}

impl Eq for FrontierEntry {}

impl PartialEq for FrontierEntry {
	fn eq(&self, other: &Self) -> bool {
		self.priority.total_cmp(&other.priority).is_eq()
	}
}

impl PartialOrd for FrontierEntry {
	fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
		Some(self.cmp(other))
	}
}

impl Ord for FrontierEntry {
	fn cmp(&self, other: &Self) -> std::cmp::Ordering {
		// BinaryHeap is a max-heap, so reverse the comparison to pop the lowest cost.
		other.priority.total_cmp(&self.priority)
	}
}

pub type NodeHandle = u32;

/// The `Graph` trait provides indexed nodes for path searches.
pub trait Graph<N> {
	fn node_count(&self) -> usize;
	fn neighbors(&self, node: NodeHandle) -> impl Iterator<Item = NodeHandle> + '_;
}

/// The `TrivialGraph` struct provides simple edge-list storage for small or reference graphs.
pub struct TrivialGraph<N> {
	nodes: Vec<N>,
	edges: Vec<NodeEdge>,
}

impl<N> Graph<N> for TrivialGraph<N> {
	fn node_count(&self) -> usize {
		self.nodes.len()
	}

	fn neighbors(&self, node: NodeHandle) -> impl Iterator<Item = NodeHandle> + '_ {
		self.edges
			.iter()
			.filter_map(move |&(a, b)| (a == node).then_some(b).or((b == node).then_some(a)))
	}
}

impl<N> TrivialGraph<N> {
	pub fn new() -> Self {
		Self {
			nodes: Vec::with_capacity(64),
			edges: Vec::with_capacity(64),
		}
	}

	pub fn push(&mut self, value: N) -> NodeHandle {
		let i = self.nodes.len();
		self.nodes.push(value);
		i as _
	}

	pub fn push_connected(&mut self, x: NodeHandle, value: N) -> NodeHandle {
		let i = self.push(value);
		self.edges.push((x, i));
		i as _
	}

	pub fn connect(&mut self, x: NodeEdge) {
		if self.edges.iter().any(|&y| Self::do_edges_match(x, y)) {
			return;
		}

		self.edges.push(x);
	}

	pub fn get(&self, node: NodeHandle) -> &N {
		&self.nodes[node as usize]
	}

	pub fn node_iterator<'a>(&'a self, node: NodeHandle) -> impl NodeIterator<N> + 'a {
		struct GrahNodeIterator<'a, T> {
			graph: &'a TrivialGraph<T>,
			node: NodeHandle,
		}

		impl<'a, T> GrahNodeIterator<'a, T> {
			fn new(graph: &'a TrivialGraph<T>, node: NodeHandle) -> Self {
				Self { graph, node }
			}
		}

		impl<'a, T> NodeIterator<T> for GrahNodeIterator<'a, T> {
			fn cost(&self) -> f32 {
				0f32
			}

			fn handle(&self) -> NodeHandle {
				self.node
			}

			fn value(&self) -> &T {
				self.graph.get(self.node)
			}

			fn neighbors(&self) -> impl Iterator<Item = Self> {
				self.graph.neighbors(self.node).map(|e| Self::new(self.graph, e))
			}
		}

		impl<'a, T> PartialEq for GrahNodeIterator<'a, T> {
			fn eq(&self, other: &Self) -> bool {
				self.node == other.node
			}
		}

		impl<'a, T> Eq for GrahNodeIterator<'a, T> {}

		GrahNodeIterator::new(self, node)
	}

	fn do_edges_match((a, b): NodeEdge, (x, y): NodeEdge) -> bool {
		(a == x && b == y) || (b == x && a == y)
	}
}

/// The `BitMatrixGraph` struct provides dense graph storage with contiguous bit-packed rows.
///
/// Use [`BitMatrixGraph::with_capacity`] when you know the maximum node count. The fixed
/// capacity keeps rows stable as nodes are added and lets [`Graph::neighbors`] scan each
/// row without pointer indirection.
pub struct BitMatrixGraph<N> {
	nodes: Vec<N>,
	adjacency: Vec<u64>,
	capacity: usize,
	words_per_row: usize,
}

impl<N> BitMatrixGraph<N> {
	/// Creates a graph that can hold up to `capacity` nodes.
	pub fn with_capacity(capacity: usize) -> Self {
		let words_per_row = capacity.div_ceil(u64::BITS as usize);
		Self {
			nodes: Vec::with_capacity(capacity),
			adjacency: vec![0; capacity * words_per_row],
			capacity,
			words_per_row,
		}
	}

	/// Adds an unconnected node and returns its handle.
	pub fn push(&mut self, value: N) -> NodeHandle {
		assert!(
			self.nodes.len() < self.capacity,
			"bit matrix graph capacity exceeded. The graph has reached its fixed node capacity"
		);

		let handle = self.nodes.len() as NodeHandle;
		self.nodes.push(value);
		handle
	}

	/// Adds a node connected to `node` and returns its handle.
	pub fn push_connected(&mut self, node: NodeHandle, value: N) -> NodeHandle {
		let added = self.push(value);
		self.connect((node, added));
		added
	}

	/// Connects both endpoints of an undirected edge.
	pub fn connect(&mut self, (a, b): NodeEdge) {
		assert!(
			(a as usize) < self.nodes.len() && (b as usize) < self.nodes.len(),
			"invalid graph edge. One or both node handles are outside the graph"
		);

		self.set_adjacent(a, b);
		self.set_adjacent(b, a);
	}

	fn set_adjacent(&mut self, from: NodeHandle, to: NodeHandle) {
		let bit = to as usize;
		let word = from as usize * self.words_per_row + bit / u64::BITS as usize;
		self.adjacency[word] |= 1 << (bit % u64::BITS as usize);
	}
}

impl<N> Graph<N> for BitMatrixGraph<N> {
	fn node_count(&self) -> usize {
		self.nodes.len()
	}

	fn neighbors(&self, node: NodeHandle) -> impl Iterator<Item = NodeHandle> + '_ {
		let row_start = node as usize * self.words_per_row;
		let row = &self.adjacency[row_start..row_start + self.words_per_row];

		// Extract set bits a word at a time instead of testing every possible edge.
		row.iter().copied().enumerate().flat_map(|(word_index, mut word)| {
			std::iter::from_fn(move || {
				if word == 0 {
					return None;
				}

				let bit = word.trailing_zeros() as usize;
				word &= word - 1;
				Some((word_index * u64::BITS as usize + bit) as NodeHandle)
			})
		})
	}
}

pub type NodeEdge = (NodeHandle, NodeHandle);

pub trait NodeIterator<T>: Eq {
	fn handle(&self) -> NodeHandle;
	fn cost(&self) -> f32;
	fn value(&self) -> &T;
	fn neighbors(&self) -> impl Iterator<Item = Self>;
}

#[cfg(test)]
mod tests {
	use super::*;

	/// The `TestGraph` trait gives each graph implementation the same test setup API.
	trait TestGraph<N>: Graph<N> {
		fn push(&mut self, value: N) -> NodeHandle;
		fn connect(&mut self, edge: NodeEdge);

		fn push_connected(&mut self, node: NodeHandle, value: N) -> NodeHandle {
			let added = self.push(value);
			self.connect((node, added));
			added
		}
	}

	impl<N> TestGraph<N> for TrivialGraph<N> {
		fn push(&mut self, value: N) -> NodeHandle {
			TrivialGraph::push(self, value)
		}

		fn connect(&mut self, edge: NodeEdge) {
			TrivialGraph::connect(self, edge);
		}
	}

	impl<N> TestGraph<N> for BitMatrixGraph<N> {
		fn push(&mut self, value: N) -> NodeHandle {
			BitMatrixGraph::push(self, value)
		}

		fn connect(&mut self, edge: NodeEdge) {
			BitMatrixGraph::connect(self, edge);
		}
	}

	fn assert_chooses_the_lower_cost_path(mut graph: impl TestGraph<u8>) {
		let start = graph.push(0);
		let middle = graph.push_connected(start, 1);
		let end = graph.push_connected(middle, 2);
		graph.connect((start, end));

		let path = a_star(start, end, &graph, |from, to| {
			if (from == start && to == end) || (from == end && to == start) {
				10f32
			} else if from == to {
				0f32
			} else {
				1f32
			}
		});

		assert_eq!(path.as_slice(), [start, middle, end]);
	}

	#[test]
	fn chooses_the_lower_cost_path() {
		assert_chooses_the_lower_cost_path(TrivialGraph::new());
		assert_chooses_the_lower_cost_path(BitMatrixGraph::with_capacity(3));
	}

	#[test]
	fn retained_search_reuses_storage_across_graphs_and_reports_reachability() {
		let mut small = TrivialGraph::new();
		let start = small.push(0);
		let end = small.push_connected(start, 1);
		let mut large = BitMatrixGraph::with_capacity(8);
		let far_start = large.push(0);
		let mut previous = far_start;
		for value in 1..8 {
			previous = large.push_connected(previous, value);
		}
		let island = small.push(2);

		let mut search = PathSearch::new();
		let mut path = vec![99];
		assert!(search.find_into(start, end, &small, |_, _| 1f32, &mut path));
		assert_eq!(path.as_slice(), [start, end]);
		assert!(search.find_into(far_start, previous, &large, |_, _| 1f32, &mut path));
		assert_eq!(path.len(), 8);
		assert!(!search.find_into(start, island, &small, |_, _| 1f32, &mut path));
		assert!(path.is_empty());
		assert!(
			search.paths.capacity() >= large.node_count(),
			"storage keeps the largest graph seen"
		);
	}

	#[test]
	fn batch_resolves_every_request_in_order_on_one_graph() {
		let mut graph = TrivialGraph::new();
		let a = graph.push(0);
		let b = graph.push_connected(a, 1);
		let c = graph.push_connected(b, 2);
		let island = graph.push(3);

		let mut resolved = Vec::new();
		a_star_batch(
			[(a, c), (c, a), (a, island), (b, b)],
			&graph,
			|_, _| 1f32,
			|index, path| {
				resolved.push((index, path.to_vec()));
			},
		);

		assert_eq!(
			resolved,
			[(0, vec![a, b, c]), (1, vec![c, b, a]), (2, Vec::new()), (3, vec![b])]
		);
	}

	#[test]
	fn bit_matrix_graph_reports_each_neighbor_once() {
		let mut graph = BitMatrixGraph::with_capacity(130);
		let start = graph.push(0);
		let neighbors: Vec<_> = (1..=65).map(|value| graph.push_connected(start, value)).collect();

		assert_eq!(graph.neighbors(start).collect::<Vec<_>>(), neighbors);
	}

	#[test]
	fn out_of_bounds_endpoints_and_neighbors_return_safely_without_panicking() {
		struct OutOfBoundsNeighborGraph;
		impl Graph<()> for OutOfBoundsNeighborGraph {
			fn node_count(&self) -> usize {
				2
			}
			fn neighbors(&self, node: NodeHandle) -> impl Iterator<Item = NodeHandle> + '_ {
				let list: &[NodeHandle] = match node {
					0 => &[99, 1],
					1 => &[0, u32::MAX],
					_ => &[],
				};
				list.iter().copied()
			}
		}

		let empty = TrivialGraph::<u8>::new();
		assert!(a_star(0, 0, &empty, |_, _| 1.0).is_empty());

		let mut search = PathSearch::new();
		let mut path = vec![7];
		assert!(!search.find_into(5, 0, &OutOfBoundsNeighborGraph, |_, _| 1.0, &mut path));
		assert!(path.is_empty());
		assert!(!search.find_into(0, 5, &OutOfBoundsNeighborGraph, |_, _| 1.0, &mut path));
		assert!(path.is_empty());

		assert!(search.find_into(0, 1, &OutOfBoundsNeighborGraph, |_, _| 1.0, &mut path));
		assert_eq!(path, [0, 1]);
	}

	#[test]
	fn negative_nan_and_infinite_costs_or_heuristics_are_rejected_without_looping() {
		let mut graph = TrivialGraph::new();
		let a = graph.push(0);
		let b = graph.push_connected(a, 1);
		let c = graph.push_connected(b, 2);
		graph.connect((a, c));

		// Negative edge (a, c) must be ignored in favor of valid path a -> b -> c.
		let mut search = PathSearch::new();
		let mut path = Vec::new();
		assert!(search.find_with(
			a,
			(),
			c,
			&graph,
			|from, (), to| {
				if (from, to) == (a, c) {
					(-5.0, ())
				} else {
					(1.0, ())
				}
			},
			|_, ()| 0.0,
			&mut path,
		));
		assert_eq!(path, [a, b, c]);

		// NaN / Inf edge costs and negative / NaN / Inf heuristics produce no path rather than looping or panicking.
		for bad_cost in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -1.0] {
			assert!(!search.find_with(a, (), c, &graph, |_, (), _| (bad_cost, ()), |_, ()| 0.0, &mut path));
			assert!(path.is_empty());
		}
		for bad_h in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -1.0] {
			assert!(!search.find_with(a, (), c, &graph, |_, (), _| (1.0, ()), |_, ()| bad_h, &mut path));
			assert!(path.is_empty());
		}
	}
}

use std::collections::BinaryHeap;
