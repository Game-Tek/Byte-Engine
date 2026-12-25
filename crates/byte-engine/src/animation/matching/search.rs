//! The runtime half of motion matching: a motion database packed into the clip pool's arena, the query a matched
//! state builds from its pose and requested motion, and the exact search over the database's frames.

#![expect(
	clippy::disallowed_types,
	reason = "Not given one owner yet; see \"Give the remaining shared state one owner\" in todo.md"
)]

use std::sync::Arc;

use resource_management::resources::geometry::motion_database::{MotionDatabase, MotionSearch};

use super::{Cycle, GroundRoot, Loop, MAX_DIMENSIONS, PredictedVelocity, direction, ground_at};

/// Frames in a small bounding block, which a search skips at once when the block can't hold a better frame.
const SMALL_BLOCK: usize = 16;
/// Frames in a large bounding block, which holds four small ones.
const LARGE_BLOCK: usize = 64;

/// The `DatabaseClip` struct places one clip in a resident database: its ID and where its frames are.
#[derive(Debug)]
pub(crate) struct DatabaseClip {
	pub(crate) id: Arc<str>,
	/// The clip's first frame among the database's frames.
	pub(crate) first: usize,
	pub(crate) frames: usize,
	pub(crate) pickable: usize,
	/// What continues a looping clip past its ends; `None` for a clip that plays once.
	pub(crate) looping: Option<Loop>,
}

/// The `DatabaseInfo` struct keeps the small part of a resident motion database outside the pool's arena: its clips
/// and its [`MotionSearch`]. The arena keeps the per-frame data.
#[derive(Debug)]
pub(crate) struct DatabaseInfo {
	pub(crate) clips: Box<[DatabaseClip]>,
	pub(crate) search: MotionSearch,
	pub(crate) node_dimensions: usize,
	pub(crate) frames: usize,
}

impl DatabaseInfo {
	pub(crate) fn dimensions(&self) -> usize {
		self.search.dimensions().min(MAX_DIMENSIONS)
	}
}

/// Packs a baked database for the pool: the small part into a [`DatabaseInfo`], and every frame's features, ground
/// root, and the bounds of each block of frames into arena words.
///
/// Words hold the features, then the ground roots, then the small blocks' bounds, then the large blocks'; a block's
/// bounds are each dimension's minimum, then each one's maximum.
pub(crate) fn pack_database(database: MotionDatabase) -> (DatabaseInfo, Box<[u32]>) {
	let frames = database.frame_count();
	let MotionDatabase {
		clips,
		features,
		ground,
		search,
	} = database;
	let dimensions = search.dimensions().min(MAX_DIMENSIONS);
	let expected_features = frames.saturating_mul(dimensions);
	let mut words = Vec::with_capacity(packed_words(frames, dimensions));
	for index in 0..expected_features {
		let value = features.get(index).copied().unwrap_or(0.0);
		let sanitized = if value.is_finite() { value } else { 0.0 };
		words.push(sanitized.to_bits());
	}
	for index in 0..frames {
		let entry = ground.get(index).copied().unwrap_or([0.0; 3]);
		words.extend(entry.map(|value| (if value.is_finite() { value } else { 0.0 }).to_bits()));
	}
	if dimensions > 0 {
		// Read from the sanitized feature words we just wrote so trailing partial rows and NaNs cannot poison bounds.
		let feature_words_len = expected_features;
		for block in [SMALL_BLOCK, LARGE_BLOCK] {
			let block_count = frames.div_ceil(block);
			for block_index in 0..block_count {
				let start_frame = block_index * block;
				let end_frame = (start_frame + block).min(frames);
				let mut minimum = [f32::INFINITY; MAX_DIMENSIONS];
				let mut maximum = [f32::NEG_INFINITY; MAX_DIMENSIONS];
				for frame in start_frame..end_frame {
					let row_start = frame * dimensions;
					if row_start + dimensions > feature_words_len {
						break;
					}
					for dimension in 0..dimensions {
						let value = f32::from_bits(words[row_start + dimension]);
						if value.is_finite() {
							minimum[dimension] = minimum[dimension].min(value);
							maximum[dimension] = maximum[dimension].max(value);
						}
					}
				}
				for dimension in 0..dimensions {
					if !minimum[dimension].is_finite() || !maximum[dimension].is_finite() || minimum[dimension] > maximum[dimension] {
						minimum[dimension] = 0.0;
						maximum[dimension] = 0.0;
					}
				}
				words.extend(
					minimum[..dimensions]
						.iter()
						.chain(&maximum[..dimensions])
						.map(|value| value.to_bits()),
				);
			}
		}
	}
	debug_assert_eq!(words.len(), packed_words(frames, dimensions));

	let mut first = 0;
	let clips = clips
		.into_iter()
		.map(|clip| {
			let placed = DatabaseClip {
				id: clip.id.as_str().into(),
				first,
				frames: clip.frames as usize,
				pickable: clip.pickable as usize,
				looping: clip.cycle.map(|cycle| Loop {
					duration: clip.duration,
					cycle: Cycle::from_array(cycle),
				}),
			};
			first += placed.frames;
			placed
		})
		.collect();
	let info = DatabaseInfo {
		clips,
		node_dimensions: search.node_dimensions(),
		search,
		frames,
	};
	(info, words.into_boxed_slice())
}

/// Returns how many arena words a database of `frames` frames and `dimensions` dimensions packs into.
fn packed_words(frames: usize, dimensions: usize) -> usize {
	let bounds = |block: usize| frames.div_ceil(block) * dimensions * 2;
	frames * dimensions + frames * 3 + bounds(SMALL_BLOCK) + bounds(LARGE_BLOCK)
}

/// The `PackedDatabase` struct reads a resident motion database: its [`DatabaseInfo`] and its arena words.
///
/// The pool lends one for as long as players read it, so no admission or eviction moves the words meanwhile.
#[derive(Clone, Copy)]
pub(crate) struct PackedDatabase<'a> {
	pub(crate) info: &'a DatabaseInfo,
	words: &'a [u32],
}

impl<'a> PackedDatabase<'a> {
	pub(crate) fn new(info: &'a DatabaseInfo, words: &'a [u32]) -> Self {
		debug_assert_eq!(words.len(), packed_words(info.frames, info.dimensions()));
		Self { info, words }
	}

	/// Returns `frame`'s normalized feature vector, as the arena's words.
	fn features(self, frame: usize) -> &'a [u32] {
		let dimensions = self.info.dimensions();
		&self.words[frame * dimensions..][..dimensions]
	}

	/// Returns `frame`'s smoothed ground root.
	pub(crate) fn ground(self, frame: usize) -> GroundRoot {
		let at = self.info.frames * self.info.dimensions() + frame * 3;
		let value = |offset: usize| f32::from_bits(self.words[at + offset]);
		GroundRoot::from_array([value(0), value(1), value(2)])
	}

	/// Returns the ground root of clip `clip` at `time` seconds, between its frames as the reference specifies, and
	/// continued past a looping clip's ends.
	pub(crate) fn ground_at(self, clip: usize, time: f32) -> GroundRoot {
		let clip = &self.info.clips[clip];
		ground_at(self.info.search.sample_rate, clip.frames, clip.looping, time, |frame| {
			self.ground(clip.first + frame)
		})
	}

	/// Returns the bounds of block `block` of `size` frames: each dimension's minimum, then each one's maximum.
	fn bounds(self, size: usize, block: usize) -> &'a [u32] {
		let dimensions = self.info.dimensions();
		let frames = self.info.frames;
		let mut at = frames * dimensions + frames * 3;
		if size == LARGE_BLOCK {
			at += frames.div_ceil(SMALL_BLOCK) * dimensions * 2;
		}
		&self.words[at + block * dimensions * 2..][..dimensions * 2]
	}
}

/// The `RequestedMotion` struct is what a matched state's query predicts the trajectory from: the velocity and facing
/// the application requests, the predicted velocity the trajectory starts from, and how the entity turned in the last
/// step.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct RequestedMotion {
	/// The held velocity, X and Z, in object-space units per second.
	pub(crate) velocity: [f32; 2],
	/// The held facing, a yaw about +Y in radians.
	pub(crate) facing: f32,
	/// The predicted velocity and acceleration, in the object space after the step.
	pub(crate) predicted: PredictedVelocity,
	/// The last step's root motion yaw over its delta, in radians per second.
	pub(crate) start_turn_rate: f32,
}

/// The `TrajectorySample` struct is one predicted trajectory point of a query, in the entity's object space.
#[derive(Clone, Copy, Debug, Default, PartialEq, serde::Serialize)]
pub(crate) struct TrajectorySample {
	pub(crate) time: f32,
	pub(crate) position: [f32; 2],
	pub(crate) direction: [f32; 2],
}

/// The `Query` struct is a normalized feature vector to search a database with, and the trajectory it predicts.
pub(crate) struct Query {
	pub(crate) features: [f32; MAX_DIMENSIONS],
	/// The first dimension the cost compares: the trajectory's, until the animator has produced two poses.
	pub(crate) first_dimension: usize,
	pub(crate) trajectory: [TrajectorySample; MAX_DIMENSIONS / 4],
	pub(crate) trajectory_len: usize,
}

/// Builds the query a matched state searches with.
///
/// `nodes` holds each feature node's position in the latest pose and its position in the pose before, with the last
/// step's root motion undone, and the seconds between them; without it the cost leaves out the node features. The
/// trajectory is predicted by critically damped springs from `motion`'s predicted velocity and starting turn rate
/// toward its held velocity and facing.
pub(crate) fn build_query(
	info: &DatabaseInfo,
	nodes: Option<(&[[f32; 3]], &[[f32; 3]], f32)>,
	motion: RequestedMotion,
) -> Query {
	let search = &info.search;
	let mut query = Query {
		features: [0.0; MAX_DIMENSIONS],
		first_dimension: info.node_dimensions,
		trajectory: [TrajectorySample::default(); MAX_DIMENSIONS / 4],
		trajectory_len: search.trajectory_times.len(),
	};
	let mut values = query.features.iter_mut();
	let mut write = |components: &[f32]| {
		for component in components {
			*values.next().expect("a database has at most MAX_DIMENSIONS dimensions") = *component;
		}
	};
	match nodes {
		Some((current, previous, delta)) => {
			query.first_dimension = 0;
			for (node, (current, previous)) in search.nodes.iter().zip(current.iter().zip(previous)) {
				if node.position {
					write(current);
				}
				if node.velocity {
					write(&std::array::from_fn::<f32, 3, _>(|axis| {
						(current[axis] - previous[axis]) / delta
					}));
				}
			}
		}
		// Without poses the node dimensions stay at their mean, which the cost leaves out anyway.
		None => write(&search.mean[..info.node_dimensions]),
	}

	let (velocity_damping, facing_damping) = (damping(search.velocity_halflife), damping(search.facing_halflife));
	for (sample, &time) in query.trajectory.iter_mut().zip(search.trajectory_times.iter()) {
		let decay = (-facing_damping * time).exp();
		let yaw = motion.facing + decay * (motion.start_turn_rate * time - motion.facing * (1.0 + facing_damping * time));
		*sample = TrajectorySample {
			time,
			position: motion.predicted.travel(motion.velocity, velocity_damping, time),
			direction: direction(yaw),
		};
	}
	let trajectory = &query.trajectory[..query.trajectory_len];
	if search.trajectory_position {
		for sample in trajectory {
			write(&sample.position);
		}
	}
	if search.trajectory_direction {
		for sample in trajectory {
			write(&sample.direction);
		}
	}

	for ((value, mean), scale) in query.features.iter_mut().zip(&search.mean).zip(&search.scale) {
		*value = (*value - mean) * scale;
	}
	query
}

/// Returns the damping of a spring of `halflife` seconds, 2 × ln 2 over the halflife, which the predicted velocity and
/// the query's trajectory springs share.
pub(crate) fn damping(halflife: f32) -> f32 {
	2.0 * std::f32::consts::LN_2 / halflife
}

/// The `Playing` struct is the clip a matched state plays when it searches, which sets the search's bar and the frames
/// it excludes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Playing {
	pub(crate) clip: usize,
	pub(crate) time: f32,
}

/// The `Found` struct is the frame a search found and its cost.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Found {
	pub(crate) clip: usize,
	/// The frame's time in its clip.
	pub(crate) time: f32,
	pub(crate) cost: f32,
}

/// The `SearchResult` struct is what one search measured: the bar candidates had to beat, and the frame that beat it.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct SearchResult {
	pub(crate) bar: Option<f32>,
	pub(crate) found: Option<Found>,
}

/// Searches `database` for the candidate frame of least cost against `query`, below the playing frame's cost.
///
/// Candidates are the pickable frames of the clips `resident` accepts, except the playing clip's frames within the
/// database's exclusion time of the playing time. Of equal costs, the lowest frame wins. Blocks of frames whose bounds
/// can't beat the best cost so far are skipped, which finds the same frame as comparing every candidate.
pub(crate) fn search(
	database: PackedDatabase<'_>,
	query: &Query,
	playing: Option<Playing>,
	mut resident: impl FnMut(usize) -> bool,
) -> SearchResult {
	let info = database.info;
	let rate = info.search.sample_rate;
	let dimensions = info.dimensions();
	if dimensions == 0
		|| dimensions > query.features.len()
		|| query.first_dimension >= dimensions
		|| !(rate.is_finite() && rate > 0.0)
	{
		return SearchResult::default();
	}
	let range = query.first_dimension..dimensions;
	let query_features = &query.features[range.clone()];
	let bar = playing.and_then(|playing| {
		let clip = info.clips.get(playing.clip)?;
		if clip.frames == 0 || !playing.time.is_finite() {
			return None;
		}
		// The nearest frame, the earlier of two equally near ones; past a looping clip's last frame, its first counts
		// as standing at its duration.
		let last = (clip.frames - 1) as f32 / rate;
		let frame = match clip.looping {
			Some(looping) if playing.time - last > looping.duration - playing.time => 0,
			_ => ((playing.time * rate - 0.5).ceil().max(0.0) as usize).min(clip.frames - 1),
		};
		let database_frame = clip.first.checked_add(frame)?;
		if frame >= clip.pickable || database_frame >= info.frames {
			return None;
		}
		let score = cost(
			&database.features(database_frame)[range.clone()],
			query_features,
			f32::INFINITY,
		);
		score.is_finite().then_some(score)
	});

	let mut best = bar.unwrap_or(f32::INFINITY);
	let mut found = None;
	for (index, clip) in info.clips.iter().enumerate() {
		let end = clip.first.saturating_add(clip.pickable).min(info.frames);
		if clip.frames == 0 || clip.pickable == 0 || clip.first >= end || !resident(index) {
			continue;
		}
		// Around a looping clip, the distance runs the shorter way past its duration.
		let excluded = playing.filter(|playing| playing.clip == index).map(|playing| {
			move |time: f32| {
				let distance = (time - playing.time).abs();
				let distance = clip
					.looping
					.map_or(distance, |looping| distance.min(looping.duration - distance));
				distance < info.search.exclusion
			}
		});
		let mut frame = clip.first;
		while frame < end {
			let large_end = end.min((frame / LARGE_BLOCK + 1) * LARGE_BLOCK);
			if bound_cost(database.bounds(LARGE_BLOCK, frame / LARGE_BLOCK), &range, query_features) >= best {
				frame = large_end;
				continue;
			}
			while frame < large_end {
				let small_end = large_end.min((frame / SMALL_BLOCK + 1) * SMALL_BLOCK);
				if bound_cost(database.bounds(SMALL_BLOCK, frame / SMALL_BLOCK), &range, query_features) < best {
					for candidate in frame..small_end {
						// Only the playing clip and a better frame need the candidate's time.
						let time = || (candidate - clip.first) as f32 / rate;
						if excluded.as_ref().is_some_and(|excluded| excluded(time())) {
							continue;
						}
						let cost = cost(&database.features(candidate)[range.clone()], query_features, best);
						if cost < best {
							best = cost;
							found = Some(Found {
								clip: index,
								time: time(),
								cost,
							});
						}
					}
				}
				frame = small_end;
			}
		}
	}
	SearchResult { bar, found }
}

/// Sums the squared differences between a frame's features and the query's, stopping once the sum reaches `limit`.
///
/// It checks the limit after every eight dimensions rather than every one, and sums each fixed-size block of eight with
/// algebraic operations, so the compiler adds the squares in vector lanes. The sum can differ from a left-to-right sum
/// in its last bits; a sum that stops is at or above the limit either way.
fn cost(frame: &[u32], query: &[f32], limit: f32) -> f32 {
	let (blocks, frame_rest) = frame.as_chunks::<8>();
	let (query_blocks, query_rest) = query.as_chunks::<8>();
	let squared = |sum: f32, (value, query): (&u32, &f32)| {
		let difference = f32::from_bits(*value) - query;
		sum.algebraic_add(difference.algebraic_mul(difference))
	};
	let mut sum = 0.0_f32;
	for (values, queries) in blocks.iter().zip(query_blocks) {
		sum = sum.algebraic_add(values.iter().zip(queries).fold(0.0, squared));
		if sum >= limit {
			return sum;
		}
	}
	frame_rest.iter().zip(query_rest).fold(sum, squared)
}

/// Returns the least cost any frame within `bounds` can have against the query: the squared distance from the query
/// to the bounding box, which never exceeds a frame's own cost by more than the rounding of the two sums.
fn bound_cost(bounds: &[u32], range: &std::ops::Range<usize>, query: &[f32]) -> f32 {
	let dimensions = bounds.len() / 2;
	let (minimum, maximum) = bounds.split_at(dimensions);
	let mut sum = 0.0;
	for ((minimum, maximum), &query) in minimum[range.clone()].iter().zip(&maximum[range.clone()]).zip(query) {
		let min = f32::from_bits(*minimum);
		let max = f32::from_bits(*maximum);
		if !min.is_finite() || !max.is_finite() || !query.is_finite() || min > max {
			continue;
		}
		let nearest = query.max(min).min(max);
		let difference = nearest - query;
		sum += difference * difference;
	}
	sum
}

#[cfg(test)]
mod tests {
	use resource_management::{
		Link,
		resources::geometry::motion_database::{MotionClip, MotionDatabase, MotionSearch},
	};

	use super::{MAX_DIMENSIONS, PackedDatabase, Playing, Query, TrajectorySample, bound_cost, pack_database, search};

	fn empty_search(dimensions: usize) -> MotionSearch {
		MotionSearch {
			sample_rate: 30.0,
			root: "Root".to_string(),
			nodes: Vec::new(),
			trajectory_times: Vec::new(),
			trajectory_position: false,
			trajectory_direction: false,
			mean: vec![0.0; dimensions],
			scale: vec![1.0; dimensions],
			interval: 0.1,
			exclusion: 0.2,
			blend: 0.1,
			velocity_halflife: 0.2,
			facing_halflife: 0.2,
		}
	}

	fn query_zeros() -> Query {
		Query {
			features: [0.0; MAX_DIMENSIONS],
			first_dimension: 0,
			trajectory: [TrajectorySample::default(); MAX_DIMENSIONS / 4],
			trajectory_len: 0,
		}
	}

	#[test]
	fn pack_and_search_handle_zero_dimensions_nan_features_partial_rows_and_empty_clips() {
		// Zero dimensions must not panic in chunks_exact(0) or search.
		let zero_dim = MotionDatabase {
			clips: vec![MotionClip {
				id: Link::new("a.animation"),
				frames: 0,
				pickable: 0,
				duration: 0.0,
				cycle: None,
			}],
			features: Vec::new(),
			ground: Vec::new(),
			search: empty_search(0),
		};
		let (info, words) = pack_database(zero_dim);
		let result = search(
			PackedDatabase::new(&info, &words),
			&query_zeros(),
			Some(Playing { clip: 0, time: 0.0 }),
			|_| true,
		);
		assert_eq!(result.found, None);

		// NaN features, trailing partial row, and zero-frame clip must not panic.
		let malformed = MotionDatabase {
			clips: vec![
				MotionClip {
					id: Link::new("empty.animation"),
					frames: 0,
					pickable: 0,
					duration: 0.0,
					cycle: None,
				},
				MotionClip {
					id: Link::new("nan.animation"),
					frames: 2,
					pickable: 2,
					duration: 0.1,
					cycle: None,
				},
			],
			// 2 frames * 3 dims = 6 expected, give 4 with NaNs (trailing partial row).
			features: vec![f32::NAN, f32::INFINITY, 1.0, f32::NAN],
			ground: vec![[0.0; 3], [0.0; 3]],
			search: empty_search(3),
		};
		let (info, words) = pack_database(malformed);
		let db = PackedDatabase::new(&info, &words);
		let res = search(db, &query_zeros(), Some(Playing { clip: 0, time: 0.0 }), |_| true);
		assert!(res.found.is_some());
		// Out-of-bounds playing clip index does not panic.
		let _ = search(db, &query_zeros(), Some(Playing { clip: 99, time: 0.0 }), |_| true);

		// Inverted or NaN bounds in bound_cost must not panic.
		let inverted = [f32::INFINITY.to_bits(), f32::NEG_INFINITY.to_bits()];
		assert_eq!(bound_cost(&inverted, &(0..1), &[0.5]), 0.0);
		let nan_bounds = [f32::NAN.to_bits(), 1.0f32.to_bits()];
		assert_eq!(bound_cost(&nan_bounds, &(0..1), &[0.5]), 0.0);
	}
}
