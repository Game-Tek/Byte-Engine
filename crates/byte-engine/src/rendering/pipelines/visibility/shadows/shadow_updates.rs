//! Chooses which shadow maps draw each frame within the update budget, and remembers what each map was drawn with.
//!
//! The shadow map updates of the visibility pipeline's Reference page specify these rules. [`ShadowMapStates`] keeps,
//! for every map, the view it was drawn with and how many frames ago. Each frame, [`ShadowMapStates::update`] matches
//! the maps to this frame's [`ShadowLightSelection`], ranks them with [`schedule_updates`], and records the ones that
//! draw. Next, write the views it keeps into the views buffer and draw the returned [`ShadowDraw`]s with
//! [`super::super::render_pass::ShadowMaps::prepare`].

use smallvec::SmallVec;

use super::super::layout::{
	CONE_SHADOW_VIEW_OFFSET, MAX_CONE_SHADOW_COUNT, MAX_DIRECTIONAL_SHADOW_COUNT, MAX_POINT_SHADOW_COUNT,
	POINT_SHADOW_FACE_COUNT, POINT_SHADOW_VIEW_OFFSET, SHADOW_CASCADE_COUNT, local_shadow_map_resolution,
};
use super::super::layout::shader_data::ShaderViewData;
use super::shadow_selection::{
	LightShadow, LocalShadowKind, ShadowLayout, ShadowLightSelection, ShadowSlot, slot_of, sun_cascade_view,
};

/// The cascades of every shadowed sun that draw every frame, counted against the budget first.
pub(crate) const ALWAYS_DRAWN_CASCADES: usize = 2;
/// The texels a frame draws unless the application sets `render.shadow-maps.update-texels`: two and a half cascades of
/// one sun at 2,048 texels per side. Cascades 0 and 1 take two of them every frame, so cascades 2 and 3 share the half
/// that's left: one of them draws every other frame, and each one every fourth frame.
///
/// The far cascades are most of the shadow work: their slices reach far, so they hold many more casters than the near
/// ones. On the model viewer's slate quarry they took about 90 % of the shadow maps' time, and redrawing them every
/// fourth frame took 13 % to 19 % off the frame. A still scene under a still camera looks the same, since a map that
/// doesn't draw keeps what it holds; a moving caster's shadow in a far cascade follows it four times less often.
pub(crate) const DEFAULT_SHADOW_UPDATE_TEXELS: u64 = 10_485_760;
/// The most maps that compete for one frame's budget: two cascades per sun, every cone map, and every point cube face.
pub(crate) const MAX_UPDATE_CANDIDATES: usize = (SHADOW_CASCADE_COUNT - ALWAYS_DRAWN_CASCADES) * MAX_DIRECTIONAL_SHADOW_COUNT
	+ MAX_CONE_SHADOW_COUNT
	+ MAX_POINT_SHADOW_COUNT * POINT_SHADOW_FACE_COUNT;
/// The inline capacity of a frame's candidates and draws: the smallest size `SmallVec` supports that holds every
/// cascade, cone map, and point cube face.
const SHADOW_MAPS_INLINE: usize = 128;
const _: () = assert!(MAX_UPDATE_CANDIDATES + ALWAYS_DRAWN_CASCADES * MAX_DIRECTIONAL_SHADOW_COUNT <= SHADOW_MAPS_INLINE);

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

/// Returns, one entry per candidate, whether it draws this frame within `budget` texels.
///
/// Candidates are taken by tier, then by age times importance, highest first; equal ones keep their order. Each one
/// draws while its texels fit what's left of the budget, and one that doesn't fit is skipped. When none fits, the first
/// draws anyway if it has never been drawn, or if `budget_grows` is false: no later frame would have more to spend on
/// it, so only drawing past the budget gets every map drawn eventually.
pub(crate) fn schedule_updates(
	candidates: &[UpdateCandidate],
	budget: u64,
	budget_grows: bool,
) -> SmallVec<[bool; SHADOW_MAPS_INLINE]> {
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
	if let Some(&first) = order.first()
		&& !drawn.contains(&true)
		&& (!budget_grows || candidates[first].tier == UpdateTier::NotDrawn)
	{
		drawn[first] = true;
	}
	drawn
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
	/// Each shadowed sun's cascades as the CPU fitted them, by sun slot.
	pub(crate) cascades: SmallVec<[[ShaderViewData; SHADOW_CASCADE_COUNT]; MAX_DIRECTIONAL_SHADOW_COUNT]>,
	pub(crate) cones: SmallVec<[ShaderViewData; MAX_CONE_SHADOW_COUNT]>,
	pub(crate) points: SmallVec<[[ShaderViewData; POINT_SHADOW_FACE_COUNT]; MAX_POINT_SHADOW_COUNT]>,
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

/// The `ShadowMapStates` struct remembers what every shadow map was drawn with, so a map that doesn't draw this frame
/// keeps its view and its contents.
///
/// The visibility pipeline manager owns one. Each frame it calls [`Self::update`] on a copy and keeps the copy only once
/// the frame records the draws, so a frame that doesn't record leaves every map as it was.
#[derive(Clone, Default)]
pub(crate) struct ShadowMapStates {
	suns: [SunState; MAX_DIRECTIONAL_SHADOW_COUNT],
	/// The cones of the last selection, in its order.
	cones: SmallVec<[(ShadowSlot, MapState); MAX_CONE_SHADOW_COUNT]>,
	/// The points of the last selection, in its order.
	points: SmallVec<[(ShadowSlot, [MapState; POINT_SHADOW_FACE_COUNT]); MAX_POINT_SHADOW_COUNT]>,
	/// The layout of the images the maps were drawn into.
	layout: ShadowLayout,
	/// The budget earlier frames left unspent, which this frame may spend. It never exceeds the largest map that
	/// competed, so a budget smaller than one map still draws that map every few frames, and an idle stretch can't save
	/// up a burst of draws.
	carried_texels: u64,
}

impl ShadowMapStates {
	/// Matches the maps to `selection`, chooses the ones that draw this frame within `budget` texels, and records them.
	/// Returns the maps to draw.
	///
	/// Texels the competing maps leave unspent carry over to the next frame, up to the largest of them, so a budget
	/// that holds half a map draws that map every other frame.
	///
	/// `layout` is the layout the images take this frame; an image whose size changes loses its maps. `views` holds
	/// every map's view this frame. A sun's cascades count the pixels of `sink_pixels`, the largest sink, as their
	/// importance, and cost `cascade_resolution` squared texels each.
	pub(crate) fn update(
		&mut self,
		selection: &ShadowLightSelection<'_>,
		layout: ShadowLayout,
		views: &ShadowViews,
		sink_pixels: f32,
		cascade_resolution: u32,
		budget: u64,
	) -> ShadowDraws {
		self.match_selection(selection, layout);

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
		let always_drawn = (0..cascade_suns)
			.flat_map(|slot| (0..ALWAYS_DRAWN_CASCADES).map(move |index| cascade(slot, index)))
			.collect::<SmallVec<[Unit; SHADOW_MAPS_INLINE]>>();
		// Every competing map with its importance and texels.
		let competing = (0..cascade_suns)
			.flat_map(|slot| (ALWAYS_DRAWN_CASCADES..SHADOW_CASCADE_COUNT).map(move |index| cascade(slot, index)))
			.map(|unit| (unit, sink_pixels, cascade_texels))
			.chain(
				selection
					.cones
					.iter()
					.enumerate()
					.map(|(position, cone)| (Unit::Cone(position), cone.importance, class_texels(cone.size_class))),
			)
			.chain(selection.points.iter().enumerate().flat_map(|(position, point)| {
				let texels = class_texels(point.size_class);
				(0..POINT_SHADOW_FACE_COUNT).map(move |face| (Unit::PointFace { position, face }, point.importance, texels))
			}))
			.collect::<SmallVec<[_; SHADOW_MAPS_INLINE]>>();
		let candidates = competing
			.iter()
			.map(|&(unit, importance, texels)| self.state(unit).candidate(unit.view(views), importance, texels))
			.collect::<SmallVec<[_; SHADOW_MAPS_INLINE]>>();
		let always_drawn_texels = cascade_texels * always_drawn.len() as u64;
		let frame_share = budget.saturating_sub(always_drawn_texels);
		let available = frame_share.saturating_add(self.carried_texels);
		let drawn = schedule_updates(&candidates, available, frame_share > 0);
		// A candidate drawn past the budget spends everything, so nothing carries over from that frame.
		let spent = candidates
			.iter()
			.zip(&drawn)
			.filter(|(_, drawn)| **drawn)
			.map(|(candidate, _)| candidate.texels)
			.sum::<u64>();
		let largest = candidates.iter().map(|candidate| candidate.texels).max().unwrap_or(0);
		self.carried_texels = available.saturating_sub(spent).min(largest);

		let mut draws = ShadowDraws::new();
		let competing = competing.iter().map(|(unit, ..)| *unit).zip(drawn);
		for (unit, drawn) in always_drawn.iter().map(|unit| (*unit, true)).chain(competing) {
			self.state_mut(unit).commit(unit.view(views), drawn);
			if drawn {
				draws.push(unit.draw(selection));
			}
		}
		draws.sort_unstable_by_key(|draw| (draw.image, draw.layer));
		draws
	}

	fn state(&self, unit: Unit) -> &MapState {
		match unit {
			Unit::Cascade { slot, cascade } => &self.suns[slot].cascades[cascade],
			Unit::Cone(position) => &self.cones[position].1,
			Unit::PointFace { position, face } => &self.points[position].1[face],
		}
	}

	fn state_mut(&mut self, unit: Unit) -> &mut MapState {
		match unit {
			Unit::Cascade { slot, cascade } => &mut self.suns[slot].cascades[cascade],
			Unit::Cone(position) => &mut self.cones[position].1,
			Unit::PointFace { position, face } => &mut self.points[position].1[face],
		}
	}

	/// Keeps the state of every map that keeps its place, and starts every other map as never drawn: a new map, a map
	/// in another slot or size class, and every map of an image that changes size.
	fn match_selection(&mut self, selection: &ShadowLightSelection<'_>, layout: ShadowLayout) {
		let previous = std::mem::replace(&mut self.layout, layout);
		let directional_kept = previous.suns == layout.suns;
		for (slot, state) in self.suns.iter_mut().enumerate() {
			let index = selection.suns.get(slot).map(|sun| sun.index);
			if index.is_none() || state.index != index || !directional_kept {
				*state = SunState {
					index,
					..SunState::default()
				};
			}
		}
		let cone_kept = |size_class: usize| previous.cones[size_class] == layout.cones[size_class];
		self.cones = selection
			.cones
			.iter()
			.map(|cone| {
				let slot = slot_of(cone, LocalShadowKind::Cone);
				let state = self
					.cones
					.iter()
					.find(|(kept, _)| *kept == slot && cone_kept(slot.size_class))
					.map_or_else(MapState::default, |(_, state)| *state);
				(slot, state)
			})
			.collect();
		let point_kept = |size_class: usize| previous.points[size_class] == layout.points[size_class];
		self.points = selection
			.points
			.iter()
			.map(|point| {
				let slot = slot_of(point, LocalShadowKind::Point);
				let faces = self
					.points
					.iter()
					.find(|(kept, _)| *kept == slot && point_kept(slot.size_class))
					.map_or_else(Default::default, |(_, faces)| *faces);
				(slot, faces)
			})
			.collect();
	}

	/// Returns the view cascade `cascade` of sun slot `slot` was drawn from, or `None` when it holds nothing.
	pub(crate) fn cascade_view(&self, slot: usize, cascade: usize) -> Option<ShaderViewData> {
		self.suns[slot].cascades[cascade].view()
	}

	/// Returns the view the cone at `position` of the last selection was drawn from, or `None` when it holds nothing.
	pub(crate) fn cone_view(&self, position: usize) -> Option<ShaderViewData> {
		self.cones[position].1.view()
	}

	/// Returns the view face `face` of the point at `position` of the last selection was drawn from, or `None` when it
	/// holds nothing.
	pub(crate) fn point_face_view(&self, position: usize, face: usize) -> Option<ShaderViewData> {
		self.points[position].1[face].view()
	}

	/// Returns `selection`'s shadow for the scene light at `index`, or none for a local light whose map holds nothing
	/// yet: a cone's map, or every face of a point's cube.
	pub(crate) fn shadow_for(&self, selection: &ShadowLightSelection<'_>, index: usize) -> LightShadow {
		let shadow = selection.shadow_for(index);
		let drawn = match shadow {
			LightShadow::Cone { view_index, .. } => self.cone_view(view_index as usize - CONE_SHADOW_VIEW_OFFSET).is_some(),
			LightShadow::Point { view_index, .. } => {
				let position = (view_index as usize - POINT_SHADOW_VIEW_OFFSET) / POINT_SHADOW_FACE_COUNT;
				self.points[position].1.iter().all(MapState::is_drawn)
			}
			LightShadow::None | LightShadow::Directional { .. } | LightShadow::Virtual => true,
		};
		if drawn { shadow } else { LightShadow::None }
	}

	/// Returns one bit per cascade of `sun_count` suns, bit `4s + c` for cascade `c` of sun slot `s`, set for the
	/// cascades that hold a drawn map.
	pub(crate) fn drawn_cascades(&self, sun_count: usize) -> u32 {
		self.suns[..sun_count]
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
		schedule_updates(candidates, budget, false).to_vec()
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
			cascades: (0..suns)
				.map(|_| std::array::from_fn(|cascade| view(100.0 + cascade as f32)))
				.collect(),
			cones: cones.iter().map(|id| view(*id)).collect(),
			points: SmallVec::new(),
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

	/// Draws two maps of size class `size_class`, then updates with `next` and no budget, so only its first candidate
	/// draws. Returns how many of `next`'s maps hold a drawn view.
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
			1,
			"Maps in a new size class start over, so only the one that drew holds a view."
		);
		assert_eq!(
			drawn_after(&selection(&light, &transform, 3, 0, 0), 0),
			1,
			"The image grew to three layers, so every map in it starts over and only the one that drew holds a view."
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
	fn the_first_two_cascades_draw_every_frame_and_count_first() {
		let (light, transform) = (cone(), Transform::default());
		let selection = selection(&light, &transform, 1, 0, 1);
		let mut states = ShadowMapStates::default();

		// The budget holds exactly the two always-drawn cascades of 64 by 64 texels.
		let draws = states.update(&selection, layout_of(&selection), &views(&[1.0], 1), 1.0, 64, 2 * 64 * 64);
		let cascades = draws
			.iter()
			.filter(|draw| draw.image == ShadowImage::Directional)
			.map(|draw| draw.layer)
			.collect::<Vec<_>>();

		assert_eq!(cascades[..2], [0, 1]);
		// Nothing is left, so only the first candidate draws past the budget: one cascade or the cone.
		assert_eq!(draws.len(), 3);
	}

	#[test]
	fn unspent_budget_carries_over_so_the_far_cascades_take_turns_every_other_frame() {
		let (light, transform) = (cone(), Transform::default());
		let selection = selection(&light, &transform, 0, 0, 1);
		let mut states = ShadowMapStates::default();
		let far_cascades = |draws: &ShadowDraws| {
			draws
				.iter()
				.filter(|draw| draw.image == ShadowImage::Directional && draw.layer >= 2)
				.map(|draw| draw.layer)
				.collect::<Vec<_>>()
		};

		// Two and a half cascades of 64 by 64 texels: the first two, and half of one of the others.
		let budget = 5 * 64 * 64 / 2;
		let mut frames = Vec::new();
		for _ in 0..10 {
			frames.push(far_cascades(&states.update(
				&selection,
				layout_of(&selection),
				&views(&[], 1),
				1.0,
				64,
				budget,
			)));
		}

		// Neither far cascade holds a map at first, so each draws at once; from then on one draws every other frame,
		// and each every fourth.
		assert_eq!(frames[..2], [vec![2], vec![3]]);
		let steady = &frames[2..];
		assert!(
			steady.iter().step_by(2).all(Vec::is_empty) && steady.iter().skip(1).step_by(2).all(|far| far.len() == 1),
			"The half cascade left each frame should add up to one far cascade every other frame: {steady:?}"
		);
		let drawn_once_each = steady.iter().skip(1).step_by(2).flatten().copied().collect::<Vec<_>>();
		assert_eq!(drawn_once_each, [2, 3, 2, 3]);
	}

	/// Verifies the update order: earlier tiers draw before older or more important maps, age times importance orders the
	/// maps within a tier, a map that does not fit is skipped while smaller ones after it still draw, and the first map
	/// draws when nothing fits. A drawn map waits for a growing budget, but a new map draws at once.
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
				&[false, true],
			),
			(&[], 0, &[]),
		];
		for (candidates, budget, drawn) in cases {
			assert_eq!(schedule(candidates, budget), drawn, "{budget} texels");
		}

		assert_eq!(schedule_updates(&[candidate(Current, 1, 1.0, 16)], 8, true).to_vec(), [false]);
		assert_eq!(schedule_updates(&[candidate(NotDrawn, 0, 1.0, 16)], 8, true).to_vec(), [true]);
	}
}
