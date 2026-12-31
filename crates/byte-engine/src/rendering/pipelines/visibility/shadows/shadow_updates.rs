//! Chooses which shadow maps draw each frame within the update budget, and remembers what each map was drawn with.
//!
//! The shadow map updates of the visibility pipeline's Reference page specify these rules. [`ShadowMapStates`] keeps,
//! for every map, the view it was drawn with and how many frames ago. Each frame, [`ShadowMapStates::plan`] matches
//! the maps to this frame's [`ShadowLightSelection`] without mutating or cloning the state, ranks them with
//! [`schedule_updates`], and returns a [`ShadowUpdatePlan`] alongside the [`ShadowDraw`]s to record. Next, write the
//! views it keeps into the views buffer, draw the returned [`ShadowDraw`]s with
//! [`super::super::render_pass::ShadowMaps::prepare`], and call [`ShadowMapStates::commit`] once the frame records
//! those draws.

#[cfg(debug_assertions)]
mod diagnostics;
#[cfg(debug_assertions)]
pub(crate) use diagnostics::Probes;
use smallvec::SmallVec;

use super::super::layout::shader_data::ShaderViewData;
use super::super::layout::{
	CONE_SHADOW_VIEW_OFFSET, MAX_CONE_SHADOW_COUNT, MAX_DIRECTIONAL_SHADOW_COUNT, MAX_POINT_SHADOW_COUNT,
	POINT_SHADOW_FACE_COUNT, POINT_SHADOW_VIEW_OFFSET, SHADOW_CASCADE_COUNT, local_shadow_map_resolution,
};
use super::shadow_selection::{
	LightShadow, LocalShadowKind, ShadowLayout, ShadowLightSelection, ShadowSlot, slot_of, sun_cascade_view,
};

/// Near cascades reserved first when the frame budget covers the full set: cascade 0 draws every frame while
/// cascades 1, 2, and 3 stagger through the remaining texel budget.
pub(crate) const RESERVED_CASCADES: usize = 1;
/// The texels a frame draws unless the application sets `render.shadow-maps.update-texels`: one and three-quarters
/// cascades of one sun at 2,048 texels per side. Cascade 0 takes one cascade every frame, leaving 0.75 cascades/frame
/// for cascades 1, 2, and 3: cascade 1 keeps full importance (redrawing roughly every second frame) while far cascades
/// 2 and 3 carry a quarter weight (redrawing roughly every sixth to eighth frame).
///
/// The far cascades are most of the shadow work: their slices reach far, so they hold many more casters than the near
/// ones. A still scene under a still camera looks identical, since a map that doesn't draw keeps what it holds; a
/// moving caster's shadow in a far cascade follows it less often.
pub(crate) const DEFAULT_SHADOW_UPDATE_TEXELS: u64 = 7_340_032;
/// Relative importance weight applied to far cascades (2 and 3) when competing against cascade 1 for the update budget.
const FAR_CASCADE_IMPORTANCE_WEIGHT: f32 = 0.25;
/// Rolling window of completed frames used to estimate peak non-shadow GPU time.
const GPU_HISTORY_WINDOW: usize = 8;
/// Ring buffer capacity mapping recently submitted frame indices to the shadow maps they drew.
const SUBMITTED_RING_LEN: usize = 8;
/// Fixed safety margin (ms) reserved below the frame budget for Metal pass overlap, OS compositing, and DVFS jitter.
const SHADOW_SAFETY_MARGIN_MS: f32 = 0.50;
/// Multiplicative safety pad applied to predicted shadow redraw durations.
const SHADOW_COST_PAD: f32 = 1.15;
/// Maximum upward non-shadow GPU trend padding (ms) added to absorb 2–3 frames of pipeline feedback latency.
const MAX_TREND_PAD_MS: f32 = 0.50;
/// Target redraw cadence (frames) for moving (`ViewChanged`) directional cascades 0..3 under time-budgeted scheduling.
const MOVING_CASCADE_PERIODS: [f32; SHADOW_CASCADE_COUNT] = [1.0, 2.0, 4.0, 6.0];
/// Target redraw cadence (frames) for stationary (`Current`) directional cascades 0..3 when dynamic casters exist.
const STATIC_CASCADE_PERIODS: [f32; SHADOW_CASCADE_COUNT] = [4.0, 8.0, 12.0, 16.0];
/// Hard maximum frames a moving directional cascade may wait before forcing one refresh so shadows never appear frozen.
const MAX_MOVING_CASCADE_AGE: [u32; SHADOW_CASCADE_COUNT] = [2, 5, 12, 18];
/// Initial conservative cost estimates (ms) per directional cascade before the first measured redraws complete.
const INITIAL_CASCADE_COSTS_MS: [f32; SHADOW_CASCADE_COUNT] = [0.5, 1.3, 1.8, 1.5];
/// Initial conservative cost estimate (ms) per local shadow map (cone or point face).
const INITIAL_LOCAL_COST_MS: f32 = 0.35;
/// The most maps that compete for one frame's budget: all cascades per sun, every cone map, and every point cube face.
pub(crate) const MAX_UPDATE_CANDIDATES: usize = SHADOW_CASCADE_COUNT * MAX_DIRECTIONAL_SHADOW_COUNT
	+ MAX_CONE_SHADOW_COUNT
	+ MAX_POINT_SHADOW_COUNT * POINT_SHADOW_FACE_COUNT;
/// The inline capacity of a frame's candidates and draws: the smallest size `SmallVec` supports that holds every
/// cascade, cone map, and point cube face.
const SHADOW_MAPS_INLINE: usize = 128;
const _: () = assert!(MAX_UPDATE_CANDIDATES <= SHADOW_MAPS_INLINE);

/// The `UpdateTier` enum ranks a map's need to draw before its age and importance do. Earlier tiers draw first.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum UpdateTier {
	/// The map holds nothing yet, so its light has no shadow from it.
	NotDrawn,
	/// The map's view moved since it was drawn.
	ViewChanged,
	Current,
}

/// The `UpdateCandidate` struct is one map competing for this frame's update budget.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct UpdateCandidate {
	pub(crate) tier: UpdateTier,
	/// Frames since the map was drawn, or since it was placed when it was never drawn.
	pub(crate) age: u32,
	/// The most sink pixels the map's light covers in any sink.
	pub(crate) importance: f32,
	/// The texels drawing the map costs.
	pub(crate) texels: u64,
}

/// Returns which candidates draw and the unspent texels available for carryover.
///
/// Candidates are taken by tier, then by age times importance, highest first; equal ones keep their order. Each one
/// draws only if it fits. No candidate can borrow from future frames.
fn schedule_updates(candidates: &[UpdateCandidate], budget: u64) -> (SmallVec<[bool; SHADOW_MAPS_INLINE]>, u64) {
	let mut drawn = SmallVec::from_elem(false, candidates.len());
	let priority = |candidate: &UpdateCandidate| candidate.age as f32 * candidate.importance;
	let mut order = (0..candidates.len()).collect::<SmallVec<[usize; SHADOW_MAPS_INLINE]>>();
	// A stable sort keeps equal candidates in their given order.
	order.sort_by(|&a, &b| {
		let (a, b) = (&candidates[a], &candidates[b]);
		a.tier.cmp(&b.tier).then(priority(b).total_cmp(&priority(a)))
	});
	let mut remaining = budget;
	for &index in &order {
		if candidates[index].texels <= remaining {
			remaining -= candidates[index].texels;
			drawn[index] = true;
		}
	}
	(drawn, remaining)
}

/// The `ShadowImage` enum names the image one shadow map lives in.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum ShadowImage {
	Directional,
	/// The cone image of a size class.
	Cone(usize),
	/// The point image of a size class.
	Point(usize),
}

/// The `ShadowDraw` struct is one map to draw this frame: the layer of its image and the view to draw it from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ShadowDraw {
	pub(crate) image: ShadowImage,
	pub(crate) layer: u32,
	pub(crate) view: u32,
}

/// The maps one frame draws, ordered by image and then layer.
pub(crate) type ShadowDraws = SmallVec<[ShadowDraw; SHADOW_MAPS_INLINE]>;

/// The `ShadowViews` struct holds the view every selected map would be drawn from this frame, in the order of the
/// [`ShadowLightSelection`] it was made for.
#[derive(Default)]
pub(crate) struct ShadowViews {
	#[cfg(debug_assertions)]
	pub(crate) probes: Probes,
	/// Each shadowed sun's cascades as the CPU fitted them, by sun slot.
	pub(crate) cascades: Vec<[ShaderViewData; SHADOW_CASCADE_COUNT]>,
	pub(crate) cones: Vec<ShaderViewData>,
	pub(crate) points: Vec<[ShaderViewData; POINT_SHADOW_FACE_COUNT]>,
}

impl ShadowViews {
	/// Clears all per-frame views while retaining heap capacity for reuse on the next frame.
	pub(crate) fn clear(&mut self) {
		#[cfg(debug_assertions)]
		{
			self.probes = Probes::default();
		}
		self.cascades.clear();
		self.cones.clear();
		self.points.clear();
	}
}

/// Returns `current` with a projection that places every receiver outside the cascade, for a cascade that holds no
/// drawn map. Receivers then use a coarser cascade, or get no shadow from the sun. `current` keeps its split distance.
pub(crate) fn undrawn_cascade_view(current: &ShaderViewData) -> ShaderViewData {
	// Row-major: clip x is twice clip w, and w is one, for every position.
	let mut outside = math::Matrix::zero();
	outside[3] = 2.0;
	outside[15] = 1.0;
	ShaderViewData {
		view_projection: outside.into(),
		..*current
	}
}

/// Returns `drawn`, the view a cascade was drawn from, with this frame's split distance `far`, which picks the cascade
/// for a receiver.
pub(crate) fn drawn_cascade_view(drawn: &ShaderViewData, far: f32) -> ShaderViewData {
	ShaderViewData { far, ..*drawn }
}

/// The `MapState` struct is what one map was last drawn with.
#[derive(Clone, Copy, Default)]
struct MapState {
	#[cfg(debug_assertions)]
	history: diagnostics::History,
	/// The view the map was drawn from, or `None` when it holds nothing.
	drawn: Option<ShaderViewData>,
	/// Frames since the map was drawn, or since it was placed when it was never drawn.
	age: u32,
}

impl MapState {
	/// Returns the view the map was drawn from, or `None` when it holds nothing.
	fn view(&self) -> Option<ShaderViewData> {
		self.drawn
	}

	/// Whether the map holds a drawn view.
	fn is_drawn(&self) -> bool {
		self.drawn.is_some()
	}

	/// Returns the map as a candidate for drawing from `current`.
	fn candidate(&self, current: &ShaderViewData, importance: f32, texels: u64) -> UpdateCandidate {
		let tier = match &self.drawn {
			None => UpdateTier::NotDrawn,
			Some(drawn) if bytemuck::bytes_of(drawn) != bytemuck::bytes_of(current) => UpdateTier::ViewChanged,
			Some(_) => UpdateTier::Current,
		};
		UpdateCandidate {
			tier,
			age: self.age,
			importance,
			texels,
		}
	}

	/// Records whether the map draws from `current` this frame.
	fn commit(&mut self, current: &ShaderViewData, drawn: bool) {
		if drawn {
			self.drawn = Some(*current);
			self.age = 0;
		} else {
			self.age = self.age.saturating_add(1);
		}
	}
}

/// The `SunState` struct is what one sun slot's cascades were last drawn with.
#[derive(Clone, Copy, Default)]
struct SunState {
	/// The scene light index of the sun in the slot.
	index: Option<usize>,
	cascades: [MapState; SHADOW_CASCADE_COUNT],
}

/// The `Unit` enum names one map of this frame's selection.
#[derive(Clone, Copy)]
enum Unit {
	Cascade {
		slot: usize,
		cascade: usize,
	},
	/// A cone by its position in the selection.
	Cone(usize),
	/// A point cube face by its light's position in the selection.
	PointFace {
		position: usize,
		face: usize,
	},
}

impl Unit {
	/// Returns the view the map would be drawn from this frame.
	fn view(self, views: &ShadowViews) -> &ShaderViewData {
		match self {
			Unit::Cascade { slot, cascade } => &views.cascades[slot][cascade],
			Unit::Cone(position) => &views.cones[position],
			Unit::PointFace { position, face } => &views.points[position][face],
		}
	}

	/// Returns where the map draws: its image, its layer there, and its view.
	fn draw(self, selection: &ShadowLightSelection<'_>) -> ShadowDraw {
		match self {
			Unit::Cascade { slot, cascade } => ShadowDraw {
				image: ShadowImage::Directional,
				layer: (slot * SHADOW_CASCADE_COUNT + cascade) as u32,
				view: (sun_cascade_view(slot) + cascade) as u32,
			},
			Unit::Cone(position) => {
				let cone = &selection.cones[position];
				ShadowDraw {
					image: ShadowImage::Cone(cone.size_class),
					layer: cone.layer,
					view: (CONE_SHADOW_VIEW_OFFSET + position) as u32,
				}
			}
			Unit::PointFace { position, face } => {
				let point = &selection.points[position];
				ShadowDraw {
					image: ShadowImage::Point(point.size_class),
					layer: point.layer * POINT_SHADOW_FACE_COUNT as u32 + face as u32,
					view: (POINT_SHADOW_VIEW_OFFSET + position * POINT_SHADOW_FACE_COUNT + face) as u32,
				}
			}
		}
	}
}

/// Sentinel indicating a cone or point slot has no matching previous entry in [`ShadowMapStates`].
const NO_MATCH: u8 = u8::MAX;

/// The `ShadowUpdatePlan` struct holds one frame's shadow draw decisions without mutating [`ShadowMapStates`].
///
/// Build it with [`ShadowMapStates::plan`], query effective views and drawn masks while preparing the frame, and apply
/// it in place with [`ShadowMapStates::commit`] only once the frame actually records its shadow draws.
pub(crate) struct ShadowUpdatePlan {
	layout: ShadowLayout,
	carried_texels: u64,
	cascade_suns: u8,
	/// Sun light index per slot in this frame's selection (`None` for empty slots).
	sun_indices: [Option<usize>; MAX_DIRECTIONAL_SHADOW_COUNT],
	/// Bit `s` set when sun slot `s` kept its previous cascades (same index and same directional layout).
	suns_kept: u8,
	/// Bit `4 * s + c` set when cascade `c` of sun `s` draws this frame.
	drawn_cascades: u16,
	/// Slots of cones in this frame's selection, paired with their previous index in `ShadowMapStates::cones` (`NO_MATCH` if new/invalidated).
	cones: SmallVec<[(ShadowSlot, u8); MAX_CONE_SHADOW_COUNT]>,
	/// Bit `i` set when cone `i` draws this frame.
	drawn_cones: u16,
	/// Slots of points in this frame's selection, paired with their previous index in `ShadowMapStates::points` (`NO_MATCH` if new/invalidated).
	points: SmallVec<[(ShadowSlot, u8); MAX_POINT_SHADOW_COUNT]>,
	/// Bit `face` of `drawn_point_faces[i]` set when face `face` of point `i` draws this frame.
	drawn_point_faces: [u8; MAX_POINT_SHADOW_COUNT],
	#[cfg(debug_assertions)]
	starvation: diagnostics::PlannedStarvation,
}

impl ShadowUpdatePlan {
	fn cascade_drawn(&self, slot: usize, cascade: usize) -> bool {
		(self.drawn_cascades & (1u16 << (slot * SHADOW_CASCADE_COUNT + cascade))) != 0
	}

	fn sun_kept(&self, slot: usize) -> bool {
		(self.suns_kept & (1u8 << slot)) != 0
	}

	fn cone_drawn(&self, position: usize) -> bool {
		(self.drawn_cones & (1u16 << position)) != 0
	}

	fn point_face_drawn(&self, position: usize, face: usize) -> bool {
		(self.drawn_point_faces[position] & (1u8 << face)) != 0
	}

	/// Returns the effective view cascade `cascade` of sun slot `slot` holds for this frame, or `None` when undrawn.
	pub(crate) fn cascade_view(
		&self,
		states: &ShadowMapStates,
		views: &ShadowViews,
		slot: usize,
		cascade: usize,
	) -> Option<ShaderViewData> {
		if self.cascade_drawn(slot, cascade) {
			Some(views.cascades[slot][cascade])
		} else if self.sun_kept(slot) {
			states.suns.get(slot).and_then(|sun| sun.cascades[cascade].view())
		} else {
			None
		}
	}

	/// Returns the effective view the cone at `position` holds for this frame, or `None` when undrawn.
	pub(crate) fn cone_view(&self, states: &ShadowMapStates, views: &ShadowViews, position: usize) -> Option<ShaderViewData> {
		if self.cone_drawn(position) {
			Some(views.cones[position])
		} else {
			let prev = self.cones[position].1;
			(prev != NO_MATCH).then(|| states.cones[prev as usize].1.view()).flatten()
		}
	}

	/// Returns the effective view face `face` of the point at `position` holds for this frame, or `None` when undrawn.
	pub(crate) fn point_face_view(
		&self,
		states: &ShadowMapStates,
		views: &ShadowViews,
		position: usize,
		face: usize,
	) -> Option<ShaderViewData> {
		if self.point_face_drawn(position, face) {
			Some(views.points[position][face])
		} else {
			let prev = self.points[position].1;
			(prev != NO_MATCH)
				.then(|| states.points[prev as usize].1[face].view())
				.flatten()
		}
	}

	/// Returns `selection`'s shadow for the scene light at `index`, or none for a local light whose map holds nothing
	/// yet: a cone's map, or every face of a point's cube.
	pub(crate) fn shadow_for(
		&self,
		states: &ShadowMapStates,
		selection: &ShadowLightSelection<'_>,
		index: usize,
	) -> LightShadow {
		let shadow = selection.shadow_for(index);
		let drawn = match shadow {
			LightShadow::Cone { view_index, .. } => {
				let position = view_index as usize - CONE_SHADOW_VIEW_OFFSET;
				self.cone_drawn(position) || {
					let prev = self.cones[position].1;
					prev != NO_MATCH && states.cones[prev as usize].1.is_drawn()
				}
			}
			LightShadow::Point { view_index, .. } => {
				let position = (view_index as usize - POINT_SHADOW_VIEW_OFFSET) / POINT_SHADOW_FACE_COUNT;
				let prev = self.points[position].1;
				(0..POINT_SHADOW_FACE_COUNT).all(|face| {
					self.point_face_drawn(position, face)
						|| (prev != NO_MATCH && states.points[prev as usize].1[face].is_drawn())
				})
			}
			LightShadow::None | LightShadow::Directional { .. } | LightShadow::Virtual => true,
		};
		if drawn { shadow } else { LightShadow::None }
	}

	/// Returns one bit per cascade of `sun_count` suns, bit `4s + c` for cascade `c` of sun slot `s`, set for the
	/// cascades that hold a drawn map this frame.
	pub(crate) fn drawn_cascades(&self, states: &ShadowMapStates, sun_count: usize) -> u32 {
		let mut mask = 0u32;
		for slot in 0..sun_count.min(MAX_DIRECTIONAL_SHADOW_COUNT) {
			let kept = self.sun_kept(slot);
			let previous = kept.then(|| states.suns.get(slot)).flatten();
			for cascade in 0..SHADOW_CASCADE_COUNT {
				let is_drawn = self.cascade_drawn(slot, cascade) || previous.is_some_and(|sun| sun.cascades[cascade].is_drawn());
				if is_drawn {
					mask |= 1u32 << (slot * SHADOW_CASCADE_COUNT + cascade);
				}
			}
		}
		mask
	}
}

/// Records which shadow maps one submitted GPU frame drew so completed GPU timings can be attributed back to them.
#[derive(Clone, Copy, Default)]
struct SubmittedShadowFrame {
	frame: u64,
	cascades: u16,
	local_maps: u16,
	valid: bool,
}

/// The `ShadowTimeBudget` struct tracks completed GPU frame and shadow timings to bound shadow redraws within the active
/// frame refresh budget without starving far cascades.
#[derive(Clone, Copy)]
struct ShadowTimeBudget {
	non_shadow_ms: [f32; GPU_HISTORY_WINDOW],
	non_shadow_count: usize,
	non_shadow_cursor: usize,
	cascade_cost_ms: [f32; SHADOW_CASCADE_COUNT],
	local_cost_ms: f32,
	frame_budget_ms: Option<f32>,
	submitted: [SubmittedShadowFrame; SUBMITTED_RING_LEN],
	submitted_cursor: usize,
}

impl Default for ShadowTimeBudget {
	fn default() -> Self {
		Self {
			non_shadow_ms: [0.0; GPU_HISTORY_WINDOW],
			non_shadow_count: 0,
			non_shadow_cursor: 0,
			cascade_cost_ms: INITIAL_CASCADE_COSTS_MS,
			local_cost_ms: INITIAL_LOCAL_COST_MS,
			frame_budget_ms: None,
			submitted: [SubmittedShadowFrame::default(); SUBMITTED_RING_LEN],
			submitted_cursor: 0,
		}
	}
}

impl ShadowTimeBudget {
	/// Remembers the shadow maps submitted in `frame` so completed GPU counters can update per-map cost estimates.
	fn record_submission(&mut self, frame: u64, cascades: u16, local_maps: u16) {
		self.submitted[self.submitted_cursor] = SubmittedShadowFrame {
			frame,
			cascades,
			local_maps,
			valid: true,
		};
		self.submitted_cursor = (self.submitted_cursor + 1) % SUBMITTED_RING_LEN;
	}

	/// Ingests one completed frame's GPU duration and shadow stage duration, updating the non-shadow peak window and
	/// per-cascade cost estimators.
	fn observe_completed(
		&mut self,
		frame: u64,
		gpu_frame: std::time::Duration,
		shadow_gpu: std::time::Duration,
		frame_budget: Option<std::time::Duration>,
	) {
		self.frame_budget_ms = frame_budget
			.map(|d| d.as_secs_f32() * 1000.0)
			.filter(|ms| ms.is_finite() && *ms > 0.0);
		let gpu_ms = gpu_frame.as_secs_f32() * 1000.0;
		let shadow_ms = shadow_gpu.as_secs_f32() * 1000.0;
		if !gpu_ms.is_finite() || gpu_ms <= 0.0 {
			return;
		}
		let non_shadow = (gpu_ms - shadow_ms.max(0.0)).max(0.0);
		self.non_shadow_ms[self.non_shadow_cursor] = non_shadow;
		self.non_shadow_cursor = (self.non_shadow_cursor + 1) % GPU_HISTORY_WINDOW;
		self.non_shadow_count = (self.non_shadow_count + 1).min(GPU_HISTORY_WINDOW);

		if !shadow_ms.is_finite() || shadow_ms <= 0.0 {
			return;
		}
		let Some(submitted) = self
			.submitted
			.iter()
			.find(|entry| entry.valid && entry.frame == frame)
			.copied()
		else {
			return;
		};
		let cascade_bits = submitted.cascades;
		let cascade_count = cascade_bits.count_ones();
		let local_count = submitted.local_maps;
		if cascade_count == 1 && local_count == 0 {
			let layer = cascade_bits.trailing_zeros() as usize;
			let cascade = layer % SHADOW_CASCADE_COUNT;
			let prev = self.cascade_cost_ms[cascade];
			// Fast-attack / slow-release EMA respects sudden cost climbs immediately while relaxing smoothly.
			let alpha = if shadow_ms > prev { 0.45 } else { 0.20 };
			self.cascade_cost_ms[cascade] = (prev + alpha * (shadow_ms - prev)).clamp(0.05, 10.0);
		} else if cascade_count == 0 && local_count > 0 {
			let per_map = shadow_ms / f32::from(local_count);
			let prev = self.local_cost_ms;
			let alpha = if per_map > prev { 0.40 } else { 0.20 };
			self.local_cost_ms = (prev + alpha * (per_map - prev)).clamp(0.05, 10.0);
		} else if cascade_count > 0 || local_count > 0 {
			// Multiple maps drew together: scale each participating map's estimate gently toward the measured sum.
			let mut expected = f32::from(local_count) * self.local_cost_ms;
			let mut bits = cascade_bits;
			while bits != 0 {
				let layer = bits.trailing_zeros() as usize;
				bits &= bits - 1;
				expected += self.cascade_cost_ms[layer % SHADOW_CASCADE_COUNT];
			}
			let ratio = (shadow_ms / expected.max(0.1)).clamp(0.5, 2.0);
			let mut bits = cascade_bits;
			while bits != 0 {
				let layer = bits.trailing_zeros() as usize;
				bits &= bits - 1;
				let c = layer % SHADOW_CASCADE_COUNT;
				let target = (self.cascade_cost_ms[c] * ratio).clamp(0.05, 10.0);
				self.cascade_cost_ms[c] += 0.25 * (target - self.cascade_cost_ms[c]);
			}
			if local_count > 0 {
				let target = (self.local_cost_ms * ratio).clamp(0.05, 10.0);
				self.local_cost_ms += 0.25 * (target - self.local_cost_ms);
			}
		}
	}

	/// Returns the GPU time (ms) available for shadow redraws this frame, or `None` when no budget/history exists yet.
	fn available_shadow_ms(&self) -> Option<f32> {
		let refresh = self.frame_budget_ms?;
		if self.non_shadow_count == 0 {
			return None;
		}
		let latest = self.non_shadow_ms[(self.non_shadow_cursor + GPU_HISTORY_WINDOW - 1) % GPU_HISTORY_WINDOW];
		// Use the second-highest non-shadow time across the window (once at least 4 samples exist) maxed with the
		// latest frame so a single-frame OS/warmup spike recovers in one frame while sustained heavy stretches and
		// upward climbs stay guarded.
		let mut highest = 0.0f32;
		let mut second = 0.0f32;
		for &sample in &self.non_shadow_ms[..self.non_shadow_count] {
			if sample >= highest {
				second = highest;
				highest = sample;
			} else if sample > second {
				second = sample;
			}
		}
		let base_non_shadow = if self.non_shadow_count >= 4 {
			second.max(latest)
		} else {
			highest
		};
		// When non-shadow work already exceeds one display refresh (e.g. a 120 Hz panel running at 60 Hz pacing),
		// budget against the next integer multiple of the refresh interval so shadows never deadlock at 0 ms.
		let effective_budget = if base_non_shadow > refresh {
			(base_non_shadow / refresh).ceil() * refresh
		} else {
			refresh
		};
		// Positive trend over the last 3 completed frames pads against the 2–3 frame GPU pipeline latency blind spot.
		let trend = if self.non_shadow_count >= 3 {
			let two_ago = self.non_shadow_ms[(self.non_shadow_cursor + GPU_HISTORY_WINDOW - 3) % GPU_HISTORY_WINDOW];
			(latest - two_ago).clamp(0.0, MAX_TREND_PAD_MS)
		} else {
			0.0
		};
		Some((effective_budget - base_non_shadow - trend - SHADOW_SAFETY_MARGIN_MS).max(0.0))
	}

	/// Predicts the GPU cost (ms) of redrawing `unit` given its `age`, applying a 15% safety pad that relaxes toward
	/// `1.0x` (never below the measured cost) after extended skips so a stale margin never locks out a cascade.
	fn predicted_cost_ms(&self, unit: Unit, age: u32) -> f32 {
		let base = match unit {
			Unit::Cascade { cascade, .. } => self.cascade_cost_ms[cascade],
			Unit::Cone(_) | Unit::PointFace { .. } => self.local_cost_ms,
		};
		let decay = if age > 16 {
			((age - 16) as f32 / 64.0).min(1.0)
		} else {
			0.0
		};
		let pad = SHADOW_COST_PAD - (SHADOW_COST_PAD - 1.0) * decay;
		(base * pad).max(0.20)
	}
}

/// Time-budgeted candidate for [`schedule_updates_timed`].
#[derive(Clone, Copy)]
struct TimedCandidate {
	unit: Unit,
	tier: UpdateTier,
	age: u32,
	importance: f32,
	texels: u64,
	cost_ms: f32,
}

/// Schedules shadow updates within both `available_ms` (real GPU frame headroom) and `available_texels`, ranking
/// `NotDrawn` first, then `ViewChanged` by overdue ratio (`(age + 1) / target_period`), then `Current` (only when
/// dynamic casters exist and the cascade reached its stationary cadence). Caps non-cascade-0 directional redraws to at
/// most one per frame to spread cost evenly.
fn schedule_updates_timed(
	candidates: &[TimedCandidate],
	available_ms: f32,
	available_texels: u64,
	has_dynamic_casters: bool,
) -> (SmallVec<[bool; SHADOW_MAPS_INLINE]>, u64) {
	let mut drawn = SmallVec::from_elem(false, candidates.len());
	let target_period = |c: &TimedCandidate| match (c.unit, c.tier) {
		(Unit::Cascade { cascade, .. }, UpdateTier::ViewChanged) => MOVING_CASCADE_PERIODS[cascade],
		(Unit::Cascade { cascade, .. }, UpdateTier::Current) => STATIC_CASCADE_PERIODS[cascade],
		(_, UpdateTier::ViewChanged) => 4.0,
		(_, UpdateTier::Current) => 16.0,
		(_, UpdateTier::NotDrawn) => 1.0,
	};
	let eligible = |c: &TimedCandidate| match c.tier {
		UpdateTier::NotDrawn => true,
		UpdateTier::ViewChanged => (c.age + 1) as f32 >= target_period(c),
		UpdateTier::Current => has_dynamic_casters && (c.age + 1) as f32 >= target_period(c),
	};
	let urgency = |c: &TimedCandidate| match c.tier {
		UpdateTier::NotDrawn => c.importance.max(1.0) + c.age as f32,
		UpdateTier::ViewChanged | UpdateTier::Current => {
			let overdue = (c.age + 1) as f32 / target_period(c);
			// Tie-break equal overdue ratios toward nearer cascades / higher pixel coverage.
			let near_bias = match c.unit {
				Unit::Cascade { cascade, .. } => (SHADOW_CASCADE_COUNT - cascade) as f32 * 1e-3,
				Unit::Cone(_) | Unit::PointFace { .. } => c.importance * 1e-9,
			};
			overdue + near_bias
		}
	};

	let mut order: SmallVec<[usize; SHADOW_MAPS_INLINE]> = (0..candidates.len())
		.filter(|&i| eligible(&candidates[i]))
		.collect();
	order.sort_by(|&a, &b| {
		let (a, b) = (&candidates[a], &candidates[b]);
		a.tier.cmp(&b.tier).then(urgency(b).total_cmp(&urgency(a)))
	});

	let mut remaining_ms = available_ms;
	let mut remaining_texels = available_texels;
	let mut drew_any_cascade = false;
	let mut drew_heavy_cascade = false;
	let mut drew_non_reserved_cascade = false;
	let mut forced_stale = false;
	for &index in &order {
		let c = &candidates[index];
		let is_cascade = matches!(c.unit, Unit::Cascade { .. });
		let is_non_reserved = matches!(c.unit, Unit::Cascade { cascade, .. } if cascade >= RESERVED_CASCADES);
		// Heavy far cascades (2 and 3) draw alone so shadow cost stays even across frames and avoids two separate
		// render passes; near cascades (0 and 1) can still merge in one pass when both fit.
		let is_heavy = matches!(c.unit, Unit::Cascade { cascade, .. } if cascade >= 2);
		if is_cascade && drew_heavy_cascade {
			continue;
		}
		if is_heavy && drew_any_cascade {
			continue;
		}
		if is_non_reserved && drew_non_reserved_cascade {
			continue;
		}
		if c.texels > remaining_texels {
			continue;
		}
		let past_max_age = match (c.unit, c.tier) {
			(Unit::Cascade { cascade, .. }, UpdateTier::ViewChanged) => c.age >= MAX_MOVING_CASCADE_AGE[cascade],
			_ => false,
		};
		if c.cost_ms > remaining_ms {
			// Enforce hard staleness cap: at most one overdue cascade per frame may bypass a tight headroom window so
			// moving shadows never freeze for seconds.
			if !(past_max_age && !forced_stale && !drew_any_cascade) {
				continue;
			}
			forced_stale = true;
		}
		remaining_ms = (remaining_ms - c.cost_ms).max(0.0);
		remaining_texels -= c.texels;
		drawn[index] = true;
		if is_cascade {
			drew_any_cascade = true;
		}
		if is_heavy {
			drew_heavy_cascade = true;
		}
		if is_non_reserved {
			drew_non_reserved_cascade = true;
		}
	}
	(drawn, remaining_texels)
}

/// The `ShadowMapStates` struct remembers what every shadow map was drawn with, so a map that doesn't draw this frame
/// keeps its view and its contents.
///
/// The visibility pipeline manager owns one. Each frame it calls [`Self::plan`] without mutating or cloning the state,
/// and applies the plan in place with [`Self::commit`] only once the frame records the draws.
#[derive(Default)]
pub(crate) struct ShadowMapStates {
	#[cfg(debug_assertions)]
	warning: diagnostics::Warning,
	/// Active sun slots (empty when virtual shadow maps handle directional lights).
	suns: Vec<SunState>,
	/// The cones of the last selection, in its order.
	cones: Vec<(ShadowSlot, MapState)>,
	/// The points of the last selection, in its order.
	points: Vec<(ShadowSlot, [MapState; POINT_SHADOW_FACE_COUNT])>,
	/// The layout of the images the maps were drawn into.
	layout: ShadowLayout,
	/// The budget earlier frames left unspent, which this frame may spend. It never exceeds the largest map that
	/// competed, so a budget smaller than one map still draws that map every few frames, and an idle stretch can't save
	/// up a burst of draws.
	carried_texels: u64,
	/// Completed-frame GPU timing history and per-map cost estimates for frame-time-budgeted scheduling.
	time_budget: ShadowTimeBudget,
}

impl ShadowMapStates {
	/// Feeds one completed GPU frame's total and shadow durations into the time-budgeted shadow scheduler.
	pub(crate) fn observe_frame_gpu(
		&mut self,
		frame: u64,
		gpu_frame: std::time::Duration,
		shadow_gpu: std::time::Duration,
		frame_budget: Option<std::time::Duration>,
	) {
		self.time_budget
			.observe_completed(frame, gpu_frame, shadow_gpu, frame_budget);
	}

	/// Matches the maps to `selection`, chooses the ones that draw this frame within `budget` texels (and within real
	/// GPU frame headroom whenever GPU timings and a display/target refresh budget are available), and returns a
	/// [`ShadowUpdatePlan`] plus the maps to draw without mutating `self`.
	///
	/// Apply the returned plan with [`Self::commit`] once the frame records the draws.
	///
	/// Texels the competing maps leave unspent carry over to the next frame, up to the largest of them, so a budget
	/// that holds half a map draws that map every other frame.
	///
	/// `layout` is the layout the images take this frame; an image whose size changes loses its maps. `views` holds
	/// every map's view this frame. A sun's cascades count the pixels of `sink_pixels`, the largest sink, as their
	/// importance, and cost `cascade_resolution` squared texels each.
	#[allow(clippy::too_many_arguments)]
	pub(crate) fn plan(
		&self,
		selection: &ShadowLightSelection<'_>,
		layout: ShadowLayout,
		views: &ShadowViews,
		sink_pixels: f32,
		cascade_resolution: u32,
		budget: u64,
		has_dynamic_casters: bool,
	) -> (ShadowUpdatePlan, ShadowDraws) {
		let directional_kept = self.layout.suns == layout.suns;
		let mut sun_indices = [None; MAX_DIRECTIONAL_SHADOW_COUNT];
		let mut suns_kept = 0u8;
		for slot in 0..MAX_DIRECTIONAL_SHADOW_COUNT {
			let index = selection.suns.get(slot).map(|sun| sun.index);
			sun_indices[slot] = index;
			if directional_kept && index.is_some() && self.suns.get(slot).is_some_and(|state| state.index == index) {
				suns_kept |= 1u8 << slot;
			}
		}

		let cone_kept = |size_class: usize| self.layout.cones[size_class] == layout.cones[size_class];
		let cones: SmallVec<[(ShadowSlot, u8); MAX_CONE_SHADOW_COUNT]> = selection
			.cones
			.iter()
			.map(|cone| {
				let slot = slot_of(cone, LocalShadowKind::Cone);
				let prev = if cone_kept(slot.size_class) {
					self.cones
						.iter()
						.position(|(kept, _)| *kept == slot)
						.map_or(NO_MATCH, |i| i as u8)
				} else {
					NO_MATCH
				};
				(slot, prev)
			})
			.collect();

		let point_kept = |size_class: usize| self.layout.points[size_class] == layout.points[size_class];
		let points: SmallVec<[(ShadowSlot, u8); MAX_POINT_SHADOW_COUNT]> = selection
			.points
			.iter()
			.map(|point| {
				let slot = slot_of(point, LocalShadowKind::Point);
				let prev = if point_kept(slot.size_class) {
					self.points
						.iter()
						.position(|(kept, _)| *kept == slot)
						.map_or(NO_MATCH, |i| i as u8)
				} else {
					NO_MATCH
				};
				(slot, prev)
			})
			.collect();

		let empty_state = MapState::default();
		let previous_state = |unit: Unit| -> &MapState {
			match unit {
				Unit::Cascade { slot, cascade } => {
					if (suns_kept & (1u8 << slot)) != 0 {
						self.suns.get(slot).map_or(&empty_state, |sun| &sun.cascades[cascade])
					} else {
						&empty_state
					}
				}
				Unit::Cone(position) => {
					let prev = cones[position].1;
					if prev != NO_MATCH {
						&self.cones[prev as usize].1
					} else {
						&empty_state
					}
				}
				Unit::PointFace { position, face } => {
					let prev = points[position].1;
					if prev != NO_MATCH {
						&self.points[prev as usize].1[face]
					} else {
						&empty_state
					}
				}
			}
		};

		let cascade_texels = u64::from(cascade_resolution).pow(2);
		let class_texels = |size_class: usize| u64::from(local_shadow_map_resolution(size_class)).pow(2);
		let cascade = |slot, cascade| Unit::Cascade { slot, cascade };
		// Only suns whose shadows are cascades have maps here; a virtual shadow map keeps its own pages. The count comes
		// from the selection, which `views` matches, and not from `layout`: the images keep room for suns that are gone,
		// such as every sun on a frame without sinks, while a window is hidden.
		let cascade_suns = if selection.virtual_suns { 0 } else { selection.suns.len() };
		debug_assert!(
			cascade_suns <= layout.suns,
			"The shadow images hold fewer suns than the selection."
		);
		let (always_drawn, competing, drawn, carried_texels, frame_share) =
			if let Some(available_ms) = self.time_budget.available_shadow_ms() {
				// Time-budgeted mode: every map (including cascade 0) competes against real GPU frame headroom so an
				// overdue far cascade can claim the frame's headroom instead of starving behind cascade 0.
				let all_units: SmallVec<[(Unit, f32, u64); SHADOW_MAPS_INLINE]> = (0..cascade_suns)
					.flat_map(|slot| (0..SHADOW_CASCADE_COUNT).map(move |index| (slot, index)))
					.map(|(slot, index)| {
						let weight = if index >= 2 { FAR_CASCADE_IMPORTANCE_WEIGHT } else { 1.0 };
						(cascade(slot, index), sink_pixels * weight, cascade_texels)
					})
					.chain(
						selection
							.cones
							.iter()
							.enumerate()
							.map(|(position, cone)| (Unit::Cone(position), cone.importance, class_texels(cone.size_class))),
					)
					.chain(selection.points.iter().enumerate().flat_map(|(position, point)| {
						let texels = class_texels(point.size_class);
						(0..POINT_SHADOW_FACE_COUNT)
							.map(move |face| (Unit::PointFace { position, face }, point.importance, texels))
					}))
					.collect();
				let timed_candidates: SmallVec<[TimedCandidate; SHADOW_MAPS_INLINE]> = all_units
					.iter()
					.map(|&(unit, importance, texels)| {
						let base = previous_state(unit).candidate(unit.view(views), importance, texels);
						TimedCandidate {
							unit,
							tier: base.tier,
							age: base.age,
							importance,
							texels,
							cost_ms: self.time_budget.predicted_cost_ms(unit, base.age),
						}
					})
					.collect();
				let available_texels = budget.saturating_add(self.carried_texels);
				let (drawn, remaining) =
					schedule_updates_timed(&timed_candidates, available_ms, available_texels, has_dynamic_casters);
				let largest = timed_candidates.iter().map(|c| c.texels).max().unwrap_or(0);
				let carried_texels = remaining.min(largest);
				(
					SmallVec::<[Unit; SHADOW_MAPS_INLINE]>::new(),
					all_units,
					drawn,
					carried_texels,
					budget,
				)
			} else {
				// Texel-budget fallback when GPU counters or a frame refresh budget are unavailable.
				let reserved = if cascade_texels * (cascade_suns * RESERVED_CASCADES) as u64 <= budget {
					RESERVED_CASCADES
				} else {
					0
				};
				let always_drawn = (0..cascade_suns)
					.flat_map(|slot| (0..reserved).map(move |index| cascade(slot, index)))
					.collect::<SmallVec<[Unit; SHADOW_MAPS_INLINE]>>();
				let competing = (0..cascade_suns)
					.flat_map(|slot| (reserved..SHADOW_CASCADE_COUNT).map(move |index| (slot, index)))
					.map(|(slot, index)| {
						let weight = if index >= 2 { FAR_CASCADE_IMPORTANCE_WEIGHT } else { 1.0 };
						(cascade(slot, index), sink_pixels * weight, cascade_texels)
					})
					.chain(
						selection
							.cones
							.iter()
							.enumerate()
							.map(|(position, cone)| (Unit::Cone(position), cone.importance, class_texels(cone.size_class))),
					)
					.chain(selection.points.iter().enumerate().flat_map(|(position, point)| {
						let texels = class_texels(point.size_class);
						(0..POINT_SHADOW_FACE_COUNT)
							.map(move |face| (Unit::PointFace { position, face }, point.importance, texels))
					}))
					.collect::<SmallVec<[_; SHADOW_MAPS_INLINE]>>();
				let candidates = competing
					.iter()
					.map(|&(unit, importance, texels)| previous_state(unit).candidate(unit.view(views), importance, texels))
					.collect::<SmallVec<[_; SHADOW_MAPS_INLINE]>>();
				let always_drawn_texels = cascade_texels * always_drawn.len() as u64;
				let frame_share = budget.saturating_sub(always_drawn_texels);
				let available = frame_share.saturating_add(self.carried_texels);
				let (drawn, remaining) = schedule_updates(&candidates, available);
				let largest = candidates.iter().map(|candidate| candidate.texels).max().unwrap_or(0);
				let carried_texels = remaining.min(largest);
				(always_drawn, competing, drawn, carried_texels, frame_share)
			};

		#[cfg(debug_assertions)]
		let starvation = diagnostics::PlannedStarvation::collect(selection, &competing, &drawn, frame_share);

		let mut drawn_cascades = 0u16;
		let mut drawn_cones = 0u16;
		let mut drawn_point_faces = [0u8; MAX_POINT_SHADOW_COUNT];
		let mut draws = ShadowDraws::new();
		for (unit, will_draw) in always_drawn
			.iter()
			.map(|unit| (*unit, true))
			.chain(competing.iter().map(|(unit, ..)| *unit).zip(drawn))
		{
			if will_draw {
				match unit {
					Unit::Cascade { slot, cascade } => drawn_cascades |= 1u16 << (slot * SHADOW_CASCADE_COUNT + cascade),
					Unit::Cone(position) => drawn_cones |= 1u16 << position,
					Unit::PointFace { position, face } => drawn_point_faces[position] |= 1u8 << face,
				}
				draws.push(unit.draw(selection));
			}
		}
		draws.sort_unstable_by_key(|draw| (draw.image, draw.layer));

		let plan = ShadowUpdatePlan {
			layout,
			carried_texels,
			cascade_suns: cascade_suns as u8,
			sun_indices,
			suns_kept,
			drawn_cascades,
			cones,
			drawn_cones,
			points,
			drawn_point_faces,
			#[cfg(debug_assertions)]
			starvation,
		};
		(plan, draws)
	}

	/// Applies a previously planned frame in place once its shadow draws have been recorded.
	pub(crate) fn commit(
		&mut self,
		frame_index: u64,
		plan: ShadowUpdatePlan,
		views: &ShadowViews,
		#[cfg(debug_assertions)] budget: u64,
	) {
		let drawn_locals = plan.drawn_cones.count_ones() as u16
			+ plan
				.drawn_point_faces
				.iter()
				.map(|mask| mask.count_ones() as u16)
				.sum::<u16>();
		self.time_budget
			.record_submission(frame_index, plan.drawn_cascades, drawn_locals);
		self.layout = plan.layout;
		self.carried_texels = plan.carried_texels;

		// Update sun states in place; keep `suns` empty when virtual shadow maps handle all directional lights.
		let cascade_suns = plan.cascade_suns as usize;
		self.suns.resize_with(cascade_suns, SunState::default);
		for slot in 0..cascade_suns {
			if !plan.sun_kept(slot) {
				self.suns[slot] = SunState {
					index: plan.sun_indices[slot],
					..SunState::default()
				};
			}
		}

		// Update cone states: mutate in place when slots did not reorder, otherwise rebuild into a fresh Vec.
		let cones_in_place = plan.cones.len() == self.cones.len()
			&& plan
				.cones
				.iter()
				.enumerate()
				.all(|(i, &(_, prev))| prev as usize == i);
		if !cones_in_place {
			self.cones = plan
				.cones
				.iter()
				.map(|&(slot, prev)| {
					let state = if prev != NO_MATCH {
						self.cones[prev as usize].1
					} else {
						MapState::default()
					};
					(slot, state)
				})
				.collect();
		}

		// Update point states: mutate in place when slots did not reorder, otherwise rebuild into a fresh Vec.
		let points_in_place = plan.points.len() == self.points.len()
			&& plan
				.points
				.iter()
				.enumerate()
				.all(|(i, &(_, prev))| prev as usize == i);
		if !points_in_place {
			self.points = plan
				.points
				.iter()
				.map(|&(slot, prev)| {
					let faces = if prev != NO_MATCH {
						self.points[prev as usize].1
					} else {
						Default::default()
					};
					(slot, faces)
				})
				.collect();
		}

		#[cfg(debug_assertions)]
		self.check_starvation(&plan.starvation, views);

		// Commit drawn views and increment ages for skipped maps.
		for slot in 0..cascade_suns {
			for cascade in 0..SHADOW_CASCADE_COUNT {
				let drawn = plan.cascade_drawn(slot, cascade);
				let state = &mut self.suns[slot].cascades[cascade];
				#[cfg(debug_assertions)]
				if drawn {
					state.history.capture(&views.probes);
				}
				state.commit(&views.cascades[slot][cascade], drawn);
			}
		}
		for position in 0..self.cones.len() {
			let drawn = plan.cone_drawn(position);
			let state = &mut self.cones[position].1;
			#[cfg(debug_assertions)]
			if drawn {
				state.history.capture(&views.probes);
			}
			state.commit(&views.cones[position], drawn);
		}
		for position in 0..self.points.len() {
			for face in 0..POINT_SHADOW_FACE_COUNT {
				let drawn = plan.point_face_drawn(position, face);
				let state = &mut self.points[position].1[face];
				#[cfg(debug_assertions)]
				if drawn {
					state.history.capture(&views.probes);
				}
				state.commit(&views.points[position][face], drawn);
			}
		}

		#[cfg(debug_assertions)]
		self.warn_if_starved(budget);
	}

	#[cfg(debug_assertions)]
	fn state_mut(&mut self, unit: Unit) -> &mut MapState {
		match unit {
			Unit::Cascade { slot, cascade } => &mut self.suns[slot].cascades[cascade],
			Unit::Cone(position) => &mut self.cones[position].1,
			Unit::PointFace { position, face } => &mut self.points[position].1[face],
		}
	}

	/// Test helper: plans and immediately commits one frame's shadow updates.
	#[cfg(test)]
	fn update(
		&mut self,
		selection: &ShadowLightSelection<'_>,
		layout: ShadowLayout,
		views: &ShadowViews,
		sink_pixels: f32,
		cascade_resolution: u32,
		budget: u64,
	) -> ShadowDraws {
		let (plan, draws) = self.plan(selection, layout, views, sink_pixels, cascade_resolution, budget, false);
		self.commit(
			0,
			plan,
			views,
			#[cfg(debug_assertions)]
			budget,
		);
		draws
	}

	/// Returns the view the cone at `position` of the last selection was drawn from, or `None` when it holds nothing.
	#[cfg(test)]
	pub(crate) fn cone_view(&self, position: usize) -> Option<ShaderViewData> {
		self.cones[position].1.view()
	}

	/// Returns one bit per cascade of `sun_count` suns, bit `4s + c` for cascade `c` of sun slot `s`, set for the
	/// cascades that hold a drawn map.
	#[cfg(test)]
	pub(crate) fn drawn_cascades(&self, sun_count: usize) -> u32 {
		self.suns[..sun_count.min(self.suns.len())]
			.iter()
			.flat_map(|sun| &sun.cascades)
			.enumerate()
			.filter(|(_, state)| state.is_drawn())
			.fold(0, |mask, (bit, _)| mask | 1 << bit)
	}
}

#[cfg(test)]
mod tests {
	use super::*;

	fn candidate(tier: UpdateTier, age: u32, importance: f32, texels: u64) -> UpdateCandidate {
		UpdateCandidate {
			tier,
			age,
			importance,
			texels,
		}
	}

	fn schedule(candidates: &[UpdateCandidate], budget: u64) -> Vec<bool> {
		schedule_updates(candidates, budget).0.to_vec()
	}

	use crate::rendering::lighting::lights::{ConeLight, LightColor, PhotometricIntensity};
	use crate::rendering::pipelines::visibility::shadows::shadow_selection::{LocalShadow, SunShadow};
	use crate::simulation::space::Transform;

	fn cone() -> ConeLight {
		ConeLight::new(
			LightColor::Kelvin(4_500.0),
			PhotometricIntensity::LuminousIntensity {
				candela: 100.0,
				reference_distance_m: 1.0,
			},
			math::Degrees::new(15.0).to_radians(),
			math::Degrees::new(30.0).to_radians(),
		)
		.expect("physical cone light")
	}

	/// Returns a view that differs from every other view of a test by `id`.
	fn view(id: f32) -> ShaderViewData {
		ShaderViewData {
			far: id,
			..bytemuck::Zeroable::zeroed()
		}
	}

	/// Returns a selection of `cones` cones of size class `size_class`, one per layer, and `suns` suns.
	fn selection<'a>(
		light: &'a ConeLight,
		transform: &'a Transform,
		cones: usize,
		size_class: usize,
		suns: usize,
	) -> ShadowLightSelection<'a> {
		let mut selection = ShadowLightSelection::default();
		for index in 0..cones {
			selection.cones.push(LocalShadow {
				index,
				light,
				transform,
				size_class,
				layer: index as u32,
				importance: 100.0,
			});
		}
		for index in 0..suns {
			selection.suns.push(SunShadow {
				index: cones + index,
				direction: math::UnitVector::y_axis(),
				angular_radius_tangent: 0.0,
			});
		}
		selection
	}

	fn layout_of(selection: &ShadowLightSelection<'_>) -> ShadowLayout {
		let mut layout = ShadowLayout {
			suns: selection.suns.len(),
			..ShadowLayout::default()
		};
		for cone in &selection.cones {
			layout.cones[cone.size_class] += 1;
		}
		layout
	}

	fn views(cones: &[f32], suns: usize) -> ShadowViews {
		ShadowViews {
			#[cfg(debug_assertions)]
			probes: Default::default(),
			cascades: (0..suns)
				.map(|_| std::array::from_fn(|cascade| view(100.0 + cascade as f32)))
				.collect(),
			cones: cones.iter().map(|id| view(*id)).collect(),
			points: Vec::new(),
		}
	}

	fn cone_draws(draws: &ShadowDraws) -> Vec<u32> {
		draws
			.iter()
			.filter(|draw| matches!(draw.image, ShadowImage::Cone(_)))
			.map(|draw| draw.layer)
			.collect()
	}

	/// The texels of one map of the smallest size class.
	const SMALLEST: u64 = 128 * 128;

	#[test]
	fn a_budget_of_one_map_per_frame_draws_every_map_in_turn_and_keeps_their_views() {
		let (light, transform) = (cone(), Transform::default());
		let selection = selection(&light, &transform, 3, 0, 0);
		let mut states = ShadowMapStates::default();

		let mut drawn = Vec::new();
		for _ in 0..3 {
			drawn.extend(cone_draws(&states.update(
				&selection,
				layout_of(&selection),
				&views(&[1.0, 2.0, 3.0], 0),
				1.0,
				2048,
				SMALLEST,
			)));
		}
		drawn.sort_unstable();
		assert_eq!(drawn, [0, 1, 2], "Every map should draw once before any draws again.");
		assert!((0..3).all(|position| states.cone_view(position).is_some()));

		// A moved light ranks above the others and draws next; the rest keep the views they were drawn with.
		let draws = states.update(
			&selection,
			layout_of(&selection),
			&views(&[1.0, 9.0, 3.0], 0),
			1.0,
			2048,
			SMALLEST,
		);
		assert_eq!(cone_draws(&draws), [1]);
		assert_eq!(states.cone_view(1).map(|view| view.far), Some(9.0));
		assert_eq!(states.cone_view(0).map(|view| view.far), Some(1.0));
	}

	#[test]
	fn maps_that_were_never_drawn_hold_no_view_until_they_draw() {
		let (light, transform) = (cone(), Transform::default());
		let selection = selection(&light, &transform, 2, 0, 0);
		let mut states = ShadowMapStates::default();

		states.update(&selection, layout_of(&selection), &views(&[1.0, 2.0], 0), 1.0, 2048, SMALLEST);

		assert_eq!(
			[states.cone_view(0).is_some(), states.cone_view(1).is_some()],
			[true, false],
			"Only one map fits the budget, so the other has nothing to sample yet."
		);
	}

	/// Draws two maps of size class `size_class`, then updates with `next` and no budget. Returns how many of `next`'s maps hold a drawn view.
	fn drawn_after(next: &ShadowLightSelection<'_>, size_class: usize) -> usize {
		let (light, transform) = (cone(), Transform::default());
		let first = selection(&light, &transform, 2, size_class, 0);
		let mut states = ShadowMapStates::default();
		states.update(&first, layout_of(&first), &views(&[1.0, 2.0], 0), 1.0, 2048, 2 * SMALLEST);
		let ids = (0..next.cones.len()).map(|id| id as f32 + 1.0).collect::<Vec<_>>();
		states.update(next, layout_of(next), &views(&ids, 0), 1.0, 2048, 0);
		(0..next.cones.len())
			.filter(|position| states.cone_view(*position).is_some())
			.count()
	}

	#[test]
	fn maps_keep_their_contents_until_their_class_or_image_size_changes() {
		let (light, transform) = (cone(), Transform::default());

		assert_eq!(
			drawn_after(&selection(&light, &transform, 2, 0, 0), 0),
			2,
			"Unchanged maps keep their contents."
		);
		assert_eq!(
			drawn_after(&selection(&light, &transform, 2, 1, 0), 0),
			0,
			"Maps in a new size class start over."
		);
		assert_eq!(
			drawn_after(&selection(&light, &transform, 3, 0, 0), 0),
			0,
			"The image grew to three layers, so every map in it starts over."
		);
	}

	/// A frame without sinks, as while every window is hidden, selects no lights, but the images keep room for the sun
	/// that cast shadows before. Nothing draws, and the sun's cascades start over when it returns.
	#[test]
	fn a_frame_that_selects_no_sun_draws_no_cascades_while_the_images_keep_room_for_one() {
		let (light, transform) = (cone(), Transform::default());
		let with_sun = selection(&light, &transform, 0, 0, 1);
		let mut states = ShadowMapStates::default();
		states.update(&with_sun, layout_of(&with_sun), &views(&[], 1), 1.0, 64, u64::MAX);

		let draws = states.update(
			&ShadowLightSelection::default(),
			layout_of(&with_sun),
			&views(&[], 0),
			1.0,
			64,
			u64::MAX,
		);

		assert!(draws.is_empty(), "No sun is selected, so no cascade should draw.");
		assert_eq!(
			states.drawn_cascades(1),
			0,
			"The sun left its slot, so its cascades hold nothing."
		);
	}

	#[test]
	fn the_first_cascade_draws_every_frame_and_counts_first() {
		let (light, transform) = (cone(), Transform::default());
		let selection = selection(&light, &transform, 1, 0, 1);
		let mut states = ShadowMapStates::default();

		// The budget holds exactly the one always-drawn cascade of 64 by 64 texels.
		let draws = states.update(&selection, layout_of(&selection), &views(&[1.0], 1), 1.0, 64, 64 * 64);
		let cascades = draws
			.iter()
			.filter(|draw| draw.image == ShadowImage::Directional)
			.map(|draw| draw.layer)
			.collect::<Vec<_>>();

		assert_eq!(cascades, [0]);
		assert_eq!(draws.len(), 1);
	}

	#[test]
	fn an_unaffordable_near_set_shares_the_budget_without_overdrawing() {
		let (light, transform) = (cone(), Transform::default());
		let selection = selection(&light, &transform, 0, 0, 1);
		let mut states = ShadowMapStates::default();
		// Half a cascade per frame cannot reserve cascade 0, so every cascade draws in turn every other frame.
		let mut drawn = Vec::new();
		for _ in 0..8 {
			let draws = states.update(&selection, layout_of(&selection), &views(&[], 1), 1.0, 64, 64 * 64 / 2);
			assert!(draws.len() <= 1);
			drawn.extend(draws.iter().map(|draw| draw.layer));
		}
		assert_eq!(drawn, [0, 1, 2, 3]);
	}

	#[test]
	fn unspent_budget_carries_over_and_staggers_cascade_one_more_often_than_far_cascades() {
		let (light, transform) = (cone(), Transform::default());
		let selection = selection(&light, &transform, 0, 0, 1);
		let mut states = ShadowMapStates::default();
		let competing = |draws: &ShadowDraws| {
			draws
				.iter()
				.filter(|draw| draw.image == ShadowImage::Directional && draw.layer >= 1)
				.map(|draw| draw.layer)
				.collect::<Vec<_>>()
		};

		// Warm up all four cascades so every competing cascade enters steady-state staggering (`UpdateTier::Current`).
		states.update(&selection, layout_of(&selection), &views(&[], 1), 1.0, 64, 4 * 64 * 64);

		// One and three-quarters cascades per frame: cascade 0 every frame, and 0.75 cascades/frame for {1, 2, 3}.
		let budget = 7 * 64 * 64 / 4;
		let mut counts = [0u32; SHADOW_CASCADE_COUNT];
		for _ in 0..16 {
			let draws = states.update(&selection, layout_of(&selection), &views(&[], 1), 1.0, 64, budget);
			assert!(
				draws.iter().any(|draw| draw.layer == 0),
				"Cascade 0 should draw every frame."
			);
			assert!(
				competing(&draws).len() <= 1,
				"At most one competing cascade should draw alongside cascade 0."
			);
			for draw in &draws {
				counts[draw.layer as usize] += 1;
			}
		}

		assert_eq!(counts[0], 16, "Cascade 0 should draw every frame: {counts:?}");
		assert!(
			counts[1] > counts[2] && counts[1] > counts[3],
			"Cascade 1 should refresh more often than far cascades 2 and 3: {counts:?}"
		);
		assert!(
			counts[2] > 0 && counts[3] > 0,
			"Far cascades 2 and 3 should still refresh periodically: {counts:?}"
		);
	}

	/// Verifies the update order: earlier tiers draw before older or more important maps, age times importance orders the
	/// maps within a tier, a map that does not fit is skipped while smaller ones after it still draw, and nothing draws
	/// when no map fits.
	#[test]
	fn maps_draw_by_tier_then_age_times_importance_within_the_budget() {
		use UpdateTier::{Current, NotDrawn, ViewChanged};

		let cases: [(&[UpdateCandidate], u64, &[bool]); 6] = [
			(
				&[
					candidate(Current, 100, 1000.0, 4),
					candidate(ViewChanged, 1, 1.0, 4),
					candidate(NotDrawn, 0, 1.0, 4),
				],
				8,
				&[false, true, true],
			),
			(
				&[
					candidate(Current, 2, 10.0, 4),
					candidate(Current, 30, 1.0, 4),
					candidate(Current, 1, 25.0, 4),
				],
				4,
				&[false, true, false],
			),
			(
				&[
					candidate(Current, 2, 10.0, 4),
					candidate(Current, 30, 1.0, 4),
					candidate(Current, 1, 25.0, 4),
				],
				8,
				&[false, true, true],
			),
			(
				&[candidate(NotDrawn, 0, 1.0, 16), candidate(Current, 5, 1.0, 4)],
				8,
				&[false, true],
			),
			(
				&[candidate(Current, 1, 1.0, 16), candidate(NotDrawn, 0, 1.0, 32)],
				0,
				&[false, false],
			),
			(&[], 0, &[]),
		];
		for (candidates, budget, drawn) in cases {
			assert_eq!(schedule(candidates, budget), drawn, "{budget} texels");
		}

		assert_eq!(schedule(&[candidate(Current, 1, 1.0, 16)], 8), [false]);
		assert_eq!(schedule(&[candidate(NotDrawn, 0, 1.0, 16)], 8), [false]);
	}

	fn ms(milliseconds: f32) -> std::time::Duration {
		std::time::Duration::from_secs_f32(milliseconds / 1000.0)
	}

	fn sun_views(offset: f32) -> ShadowViews {
		ShadowViews {
			#[cfg(debug_assertions)]
			probes: Default::default(),
			cascades: vec![std::array::from_fn(|cascade| view(offset + cascade as f32))],
			cones: Vec::new(),
			points: Vec::new(),
		}
	}

	fn cascade_layers(draws: &ShadowDraws) -> Vec<u32> {
		draws
			.iter()
			.filter(|draw| draw.image == ShadowImage::Directional)
			.map(|draw| draw.layer)
			.collect()
	}

	#[test]
	fn timed_scheduler_skips_cascades_that_exceed_remaining_frame_headroom() {
		let (light, transform) = (cone(), Transform::default());
		let selection = selection(&light, &transform, 0, 0, 1);
		let layout = layout_of(&selection);
		let mut states = ShadowMapStates::default();

		// Warm up all four cascades without GPU timings so every cascade is drawn.
		states.update(&selection, layout, &sun_views(0.0), 1.0, 64, u64::MAX);

		// Feed tight 60 Hz headroom: non-shadow = 15.2 ms -> available = 16.67 - 15.2 - 0.50 = 0.97 ms.
		// Initial C0 cost is 0.5 * 1.15 = 0.575 ms (fits), while C1 is 1.3 * 1.15 = 1.495 ms (does not fit).
		for frame in 1..=4 {
			states.observe_frame_gpu(frame, ms(15.2), ms(0.0), Some(ms(16.67)));
		}

		let (plan, draws) = states.plan(&selection, layout, &sun_views(10.0), 1.0, 64, u64::MAX, false);
		assert_eq!(
			cascade_layers(&draws),
			[0],
			"Only cascade 0 fits inside 0.92 ms of headroom."
		);
		states.commit(
			5,
			plan,
			&sun_views(10.0),
			#[cfg(debug_assertions)]
			u64::MAX,
		);
	}

	#[test]
	fn timed_scheduler_recovers_from_isolated_spike_and_guards_upward_trend() {
		let mut budget = ShadowTimeBudget::default();
		// Isolated 25 ms warmup/OS hiccup followed by three 12.0 ms frames: second-highest is 12.0 ms, so headroom
		// recovers immediately instead of freezing shadows for 8 frames.
		budget.observe_completed(1, ms(25.0), ms(0.0), Some(ms(16.67)));
		budget.observe_completed(2, ms(12.0), ms(0.0), Some(ms(16.67)));
		budget.observe_completed(3, ms(12.0), ms(0.0), Some(ms(16.67)));
		budget.observe_completed(4, ms(12.0), ms(0.0), Some(ms(16.67)));
		let recovered = budget.available_shadow_ms().expect("available headroom");
		assert!(
			(recovered - (16.67 - 12.0 - SHADOW_SAFETY_MARGIN_MS)).abs() < 0.05,
			"Expected full recovery after isolated spike, got {recovered:.3} ms."
		);

		// Rising non-shadow load (12.0 -> 13.0 -> 14.0 ms) adds a positive trend pad against GPU pipeline latency.
		budget.observe_completed(5, ms(13.0), ms(0.0), Some(ms(16.67)));
		budget.observe_completed(6, ms(14.0), ms(0.0), Some(ms(16.67)));
		let trending = budget.available_shadow_ms().expect("available headroom");
		let expected_flat = 16.67 - 14.0 - SHADOW_SAFETY_MARGIN_MS;
		assert!(
			trending < expected_flat - 0.25,
			"Upward trend should tighten headroom below flat {expected_flat:.3} ms, got {trending:.3} ms."
		);

		// Multi-vblank pacing: on a 120 Hz display (8.33 ms refresh) when non-shadow takes 13.0 ms, budget snaps to
		// the next refresh multiple (16.67 ms) so shadows never deadlock at 0 ms.
		let mut high_hz = ShadowTimeBudget::default();
		for frame in 1..=4 {
			high_hz.observe_completed(frame, ms(13.0), ms(0.0), Some(ms(8.333)));
		}
		let high_hz_avail = high_hz.available_shadow_ms().expect("multi-vblank headroom");
		assert!(
			high_hz_avail > 2.5,
			"120 Hz display running at 13 ms should budget against 16.67 ms, got {high_hz_avail:.3} ms."
		);
	}

	#[test]
	fn timed_scheduler_draws_overdue_far_cascade_alone_and_enforces_moving_period() {
		let (light, transform) = (cone(), Transform::default());
		let selection = selection(&light, &transform, 0, 0, 1);
		let layout = layout_of(&selection);
		let mut states = ShadowMapStates::default();

		states.update(&selection, layout, &sun_views(0.0), 1.0, 64, u64::MAX);
		// Give 2.6 ms of headroom: enough for C2 (1.8 * 1.15 = 2.07 ms) and C0 (0.575 ms) combined if pairing were
		// allowed, so this verifies heavy far cascades draw alone rather than pairing with C0.
		for frame in 1..=4 {
			states.observe_frame_gpu(frame, ms(13.5), ms(0.0), Some(ms(16.67)));
		}
		// Advance ages by 6 moving frames with zero headroom so C2/C3 become overdue.
		for step in 1..=6 {
			let v = sun_views(step as f32);
			let (plan, _) = states.plan(&selection, layout, &v, 1.0, 64, 0, false);
			states.commit(
				10 + step,
				plan,
				&v,
				#[cfg(debug_assertions)]
				0,
			);
		}

		// Now restore budget: C0 has overdue = 7/1 = 7.0, C1 has 7/2 = 3.5, C2 has 7/6 = 1.17.
		// Draw once with tight headroom that fits C0+C1 (ages reset to 0), then C2 should win and draw alone.
		let v7 = sun_views(7.0);
		let (plan, draws) = states.plan(&selection, layout, &v7, 1.0, 64, u64::MAX, false);
		assert_eq!(
			cascade_layers(&draws),
			[0, 1],
			"Near cascades 0 and 1 can share one contiguous pass when both fit."
		);
		states.commit(
			17,
			plan,
			&v7,
			#[cfg(debug_assertions)]
			u64::MAX,
		);

		// Next frame: C2 has age=7 (overdue 8/6 = 1.33) > C0 age=0 (overdue 1/1 = 1.0), so C2 preempts C0 and draws alone.
		let v8 = sun_views(8.0);
		let (plan, draws) = states.plan(&selection, layout, &v8, 1.0, 64, u64::MAX, false);
		assert_eq!(
			cascade_layers(&draws),
			[2],
			"Overdue far cascade 2 should preempt C0 and draw alone."
		);
		states.commit(
			18,
			plan,
			&v8,
			#[cfg(debug_assertions)]
			u64::MAX,
		);

		// Immediately following frame: C2 has age=0 (< period 6), so even if C3 draws or nothing fits, C2 must not redraw.
		let v9 = sun_views(9.0);
		let (_, draws) = states.plan(&selection, layout, &v9, 1.0, 64, u64::MAX, false);
		assert!(
			!cascade_layers(&draws).contains(&2),
			"Cascade 2 just drew and must wait its moving period before redrawing: {draws:?}"
		);
	}

	#[test]
	fn timed_scheduler_skips_stationary_static_redraws_and_respects_low_texel_budget() {
		let (light, transform) = (cone(), Transform::default());
		let selection = selection(&light, &transform, 0, 0, 1);
		let layout = layout_of(&selection);
		let mut states = ShadowMapStates::default();
		let still = sun_views(0.0);

		states.update(&selection, layout, &still, 1.0, 64, u64::MAX);
		for frame in 1..=4 {
			states.observe_frame_gpu(frame, ms(8.0), ms(0.0), Some(ms(16.67)));
		}

		// Stationary camera + static scene (`has_dynamic_casters = false`): zero redundant shadow redraws.
		for frame in 5..25 {
			let (plan, draws) = states.plan(&selection, layout, &still, 1.0, 64, u64::MAX, false);
			assert!(
				draws.is_empty(),
				"Static stationary scene should not redraw current cascades on frame {frame}: {draws:?}"
			);
			states.commit(
				frame,
				plan,
				&still,
				#[cfg(debug_assertions)]
				u64::MAX,
			);
		}

		// With dynamic casters enabled, current cascades refresh on their stationary cadence.
		let (_, draws) = states.plan(&selection, layout, &still, 1.0, 64, u64::MAX, true);
		assert!(
			!draws.is_empty(),
			"Dynamic casters should refresh stationary cascades once past their stationary period."
		);

		// Explicit 1-texel budget (with fresh carryover) suppresses redraws even with ample GPU time headroom.
		let mut capped = ShadowMapStates::default();
		for frame in 1..=4 {
			capped.observe_frame_gpu(frame, ms(8.0), ms(0.0), Some(ms(16.67)));
		}
		let (_, draws) = capped.plan(&selection, layout, &sun_views(99.0), 1.0, 64, 1, true);
		assert!(
			draws.is_empty(),
			"Low explicit texel budget must still cap shadow draws: {draws:?}"
		);
	}

	#[test]
	fn timed_scheduler_enforces_max_age_freshness_cap_under_zero_headroom() {
		let (light, transform) = (cone(), Transform::default());
		let selection = selection(&light, &transform, 0, 0, 1);
		let layout = layout_of(&selection);
		let mut states = ShadowMapStates::default();

		states.update(&selection, layout, &sun_views(0.0), 1.0, 64, u64::MAX);
		// Sustained tight frames leaving 0 ms headroom at 60 Hz.
		for frame in 1..=4 {
			states.observe_frame_gpu(frame, ms(16.4), ms(0.0), Some(ms(16.67)));
		}

		// Moving for 20 frames with 0 ms headroom must still refresh every cascade once it hits MAX_MOVING_CASCADE_AGE,
		// drawing at most one forced cascade per frame.
		let mut counts = [0u32; SHADOW_CASCADE_COUNT];
		for step in 1..=20 {
			let v = sun_views(step as f32);
			let (plan, draws) = states.plan(&selection, layout, &v, 1.0, 64, u64::MAX, false);
			let layers = cascade_layers(&draws);
			assert!(
				layers.len() <= 1,
				"At most one overdue cascade should force-draw per tight frame: {layers:?}"
			);
			for layer in layers {
				counts[layer as usize] += 1;
			}
			states.commit(
				10 + step,
				plan,
				&v,
				#[cfg(debug_assertions)]
				u64::MAX,
			);
		}
		assert!(
			counts[0] > 0 && counts[1] > 0 && counts[2] > 0 && counts[3] > 0,
			"Every cascade should refresh within MAX_MOVING_CASCADE_AGE instead of freezing: {counts:?}"
		);
	}
}
