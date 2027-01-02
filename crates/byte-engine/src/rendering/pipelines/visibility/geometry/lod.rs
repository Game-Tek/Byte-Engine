//! Detail-level selection: picks each instance's wanted LOD from the camera it shows largest to via [`LodViews`] and maps it to a resident level via [`ResidentLods`].
//! Shadow views walk coarser resident [`super::super::layout::ShaderPrimitiveLod`] links in the task shader using [`LodSettings::shadow_level_error`], never waiting on loads.

/// Fraction of the viewport's shorter side a level's error may span at the default bias before a finer one is drawn.
const LOD_SCREEN_ERROR: f32 = 1e-3;

/// Error, in texels of a shadow view, a level may show at the default bias before a finer one is drawn.
const LOD_SHADOW_TEXEL_ERROR: f32 = 2.0;

/// Record index and bounds for one primitive LOD; [`Self::level`] is mesh-relative until [`super::super::geometry::GeometryBuffers::append_mesh`] places it.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct ResidentLod {
	/// The level's [`super::super::layout::ShaderPrimitiveLod`] record, which names its meshlets and vertices.
	pub(crate) level: u32,
	pub(crate) meshlet_count: u32,
	/// The level's first vertex, which a newly deformed instance copies its rest UVs from.
	pub(crate) vertex_base: u32,
	/// How many vertices the level has, which a deformed instance's own range holds.
	pub(crate) vertex_count: u32,
	/// Estimated largest distance, in model-space units, between this level's surface and full detail.
	pub(crate) error: f32,
}

const _: () = assert!(MAX_PRIMITIVE_LODS <= u8::BITS as usize);

/// Fixed-size, copyable table of a primitive's LODs (finest first), avoiding per-instance heap allocation.
/// Handles mutually exclusive LOD handoff: [`Self::replaced_at`] hides a primitive once a [takeover](Self::takes_over) primitive (e.g. billboard) appears at the same error.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct ResidentLods {
	levels: [ResidentLod; MAX_PRIMITIVE_LODS],
	count: u8,
	/// Bitmask of resident levels (`1 << index`), matching `levels[..count]`.
	resident_mask: u8,
	/// The error from which other primitives of the mesh take this one's place, or infinity when none does.
	replaced_at: f32,
}

impl Default for ResidentLods {
	fn default() -> Self {
		Self::single(0, 0)
	}
}

impl ResidentLods {
	/// Table for a full-detail-only primitive with `meshlet_count` meshlets and `vertex_count` vertices.
	pub(crate) fn single(meshlet_count: u32, vertex_count: u32) -> Self {
		Self::new(&[ResidentLod {
			meshlet_count,
			vertex_count,
			..ResidentLod::default()
		}])
	}

	/// Collects a primitive's levels finest-first with all levels marked resident; levels may be non-contiguous since each names its own record.
	pub(crate) fn new(lods: &[ResidentLod]) -> Self {
		Self::with_resident(lods, u8::MAX)
	}

	/// Collects a primitive's levels finest-first with residency specified by `resident_mask` (`1 << index`).
	pub(crate) fn with_resident(lods: &[ResidentLod], resident_mask: u8) -> Self {
		assert!(
			(1..=MAX_PRIMITIVE_LODS).contains(&lods.len()),
			"Mesh primitive has an unsupported number of detail levels. The most likely cause is a mesh resource that was not validated when it was solved."
		);
		let mut levels = [ResidentLod::default(); MAX_PRIMITIVE_LODS];
		levels[..lods.len()].copy_from_slice(lods);
		let valid_bits = ((1u16 << lods.len()) - 1) as u8;
		Self {
			levels,
			count: lods.len() as u8,
			resident_mask: resident_mask & valid_bits,
			replaced_at: f32::INFINITY,
		}
	}

	/// Sets the error threshold at which other primitives replace this one (`None` = never).
	pub(crate) fn replaced_at(mut self, error: Option<f32>) -> Self {
		self.replaced_at = error.unwrap_or(f32::INFINITY);
		self
	}

	/// True when the finest level has non-zero error, meaning this primitive only draws once that error is allowed.
	pub(crate) fn takes_over(&self) -> bool {
		self.levels[0].error > 0.0
	}

	pub(crate) fn levels(&self) -> &[ResidentLod] {
		&self.levels[..self.count as usize]
	}

	/// Returns whether detail level `index` is currently resident in the geometry buffers.
	#[inline]
	pub(crate) fn is_resident(&self, index: usize) -> bool {
		index < self.count as usize && (self.resident_mask & (1u8 << index)) != 0
	}

	/// Iterates over resident levels finest-first.
	pub(crate) fn resident_levels(&self) -> impl Iterator<Item = &ResidentLod> {
		let mask = self.resident_mask;
		self.levels()
			.iter()
			.enumerate()
			.filter(move |(index, _)| (mask & (1u8 << index)) != 0)
			.map(|(_, level)| level)
	}

	/// Iterates mutably over resident levels finest-first.
	pub(crate) fn resident_levels_mut(&mut self) -> impl Iterator<Item = &mut ResidentLod> {
		let mask = self.resident_mask;
		self.levels[..self.count as usize]
			.iter_mut()
			.enumerate()
			.filter(move |(index, _)| (mask & (1u8 << index)) != 0)
			.map(|(_, level)| level)
	}

	/// Marks detail level `index` resident or non-resident.
	#[cfg(test)]
	pub(crate) fn set_resident(&mut self, index: usize, resident: bool) {
		debug_assert!(index < self.count as usize);
		if resident {
			self.resident_mask |= 1u8 << index;
		} else {
			self.resident_mask &= !(1u8 << index);
		}
	}

	/// Returns `wanted` if resident, else finest coarser resident level, else coarsest finer; `None` only if none is resident.
	pub(crate) fn drawn(&self, wanted: usize) -> Option<ResidentLod> {
		let levels = self.levels();
		let wanted = wanted.min(levels.len() - 1);
		(wanted..levels.len())
			.find(|&index| self.is_resident(index))
			.or_else(|| (0..wanted).rev().find(|&index| self.is_resident(index)))
			.map(|index| levels[index])
	}

	/// Overlays every resident level of `other`, a block holding other levels of the same primitive, onto this table.
	pub(crate) fn overlay(&mut self, other: &ResidentLods) {
		let len = self.count.min(other.count) as usize;
		for index in 0..len {
			if other.is_resident(index) {
				self.levels[index] = other.levels[index];
				self.resident_mask |= 1u8 << index;
			}
		}
	}

	/// Picks the coarsest level with `error <= allowed_error` (monotonic), or `None` if replaced/not taken over; NaN falls back to 0 or hides takeovers.
	fn select(&self, allowed_error: f32) -> Option<usize> {
		if self.replaced_at <= allowed_error {
			return None;
		}
		match self.levels().iter().rposition(|level| level.error <= allowed_error) {
			None if self.takes_over() => None,
			level => Some(level.unwrap_or(0)),
		}
	}

	/// Half-open `[min, max)` allowed-error interval over which [`Self::select`] keeps returning the same result.
	fn held_errors(&self, allowed_error: f32) -> [f32; 2] {
		if self.replaced_at <= allowed_error {
			return [self.replaced_at, f32::INFINITY];
		}
		let levels = self.levels();
		let next = |level: usize| {
			levels
				.get(level + 1)
				.map_or(f32::INFINITY, |level| level.error)
				.min(self.replaced_at)
		};
		match levels.iter().rposition(|level| level.error <= allowed_error) {
			// Not taken over yet.
			None if self.takes_over() => [f32::NEG_INFINITY, levels[0].error],
			None => [f32::NEG_INFINITY, next(0)],
			Some(0) if !self.takes_over() => [f32::NEG_INFINITY, next(0)],
			Some(level) => [levels[level].error, next(level)],
		}
	}
}

/// Cached LOD pick and validity error range so camera motion/zoom re-checks in one distance test while [`LodView::scales_alike`] holds.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Held {
	/// What [`LodView::select`] returned (fits in `u8` since `MAX_PRIMITIVE_LODS <= 8`).
	pub(crate) wanted: Option<u8>,
	/// The world-space center of the instance's bounding sphere.
	center: [f32; 3],
	/// The world-space radius of the bounding sphere, which the allowed error's distance starts from.
	reach: f32,
	/// World-space error bounds `[min, max)` where `wanted` stays valid; storing errors (not distances) survives FOV and resize changes.
	range: [f32; 2],
	/// Which of the frame's [`LodViews`] the pick follows, or [`Self::ANY_VIEW`] when it doesn't depend on a camera.
	view: u8,
}

impl Held {
	const ANY_VIEW: u8 = u8::MAX;

	/// Returns a pick of `wanted` that never holds, so its instance is picked again every time it's followed.
	pub(crate) const fn never(wanted: Option<u8>) -> Self {
		Self {
			wanted,
			center: [0.0; 3],
			reach: 0.0,
			range: [f32::INFINITY, 0.0],
			view: Self::ANY_VIEW,
		}
	}

	/// Returns a pick of `wanted` that holds from anywhere.
	pub(crate) const fn always(wanted: Option<u8>) -> Self {
		Self {
			wanted,
			center: [0.0; 3],
			reach: 0.0,
			range: [f32::NEG_INFINITY, f32::INFINITY],
			view: Self::ANY_VIEW,
		}
	}

	/// True while `wanted` remains valid from `view` (which must satisfy [`LodView::scales_alike`]).
	pub(crate) fn holds(&self, view: &LodView) -> bool {
		let [x, y, z] = self.center;
		let offset = Vec3f::new(x, y, z) - view.eye;
		let squared = dot(offset, offset);
		// The distances at which this view's allowed error crosses each end of the range. Infinite ends stay infinite.
		let [near, far] = self.range.map(|error| error / view.error_per_distance + self.reach);
		let near = near.max(0.0);
		squared >= near * near && squared < far * far
	}
}

/// The `LodSettings` struct holds the runtime controls for detail level selection.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct LodSettings {
	/// Multiplies the on-screen error a level may show. Above one draws coarser levels sooner; zero allows no error.
	pub(crate) bias: f32,
	/// Forces this LOD for all instances (clamped to coarsest); hides takeover primitives.
	pub(crate) force: Option<u32>,
	/// Viewport-fraction radius where allowed error doubles via `1 + small_radius / screen_radius` (0 disables).
	pub(crate) small_radius: f32,
	/// Logs task-stage surviving meshlets per view; slows the task stage so keep off when profiling.
	pub(crate) count_meshlets: bool,
}

impl Default for LodSettings {
	/// Viewport-relative defaults keep LOD consistent across resolutions while smoothly simplifying tiny distant scatter.
	fn default() -> Self {
		Self {
			bias: 1.0,
			force: None,
			small_radius: 0.015,
			count_meshlets: false,
		}
	}
}

impl LodSettings {
	/// Shadow-view texel error allowance, or 0 (matching camera LODs) when `sink_level` or `self.force` pins a level.
	pub(crate) fn shadow_level_error(&self, sink_level: Option<DetailLevel>) -> f32 {
		if sink_level.is_some() || self.force.is_some() {
			0.0
		} else {
			LOD_SHADOW_TEXEL_ERROR * self.bias
		}
	}

	/// The runtime settings, named inside the `render.lod.` port.
	pub(crate) const SETTINGS: &'static [Setting<Self>] = &[
		field_setting!("bias", f32 >= 0.0, bias),
		Setting::new(
			"force",
			Accepts::WholeOr { word: "off" },
			// `off` reads as the word, and draws by distance again.
			|s| s.force.map_or(Read::Word, Read::Whole),
			|s, r| match r {
				Read::Word => Ok(Self { force: None, ..s }),
				level => Ok(Self {
					force: Some(level.whole()),
					..s
				}),
			},
		),
		field_setting!("small-radius", f32 >= 0.0, small_radius),
		field_setting!("count-meshlets", bool, count_meshlets),
	];
}

/// Precomputed per-frame camera terms and forced-LOD state for [`Self::select`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct LodView {
	/// World-space camera position.
	eye: Vec3f,
	/// World-space error allowed per unit of distance from the camera. Zero for an orthographic view.
	error_per_distance: f32,
	/// World-space error allowed at any distance. Zero for a perspective view.
	constant_error: f32,
	/// Inverse world-space error-per-radius scaling `1 + error * inv_small_error_per_reach / reach` (0 when disabled).
	inv_small_error_per_reach: f32,
	force: Option<DetailLevel>,
}

impl LodView {
	/// Works out how much world-space error stays within the allowed viewport fraction for `sink`'s camera.
	pub(crate) fn new(sink: &Sink, settings: LodSettings) -> Self {
		let view = sink.view();
		let projection = view.projection();
		// NDC spans [-1, 1], so half the larger projection axis measures viewport-shorter-side fraction independent of resolution.
		let screen_per_unit = projection[0].abs().max(projection[5].abs()) * 0.5;
		let error = LOD_SCREEN_ERROR * settings.bias / screen_per_unit;
		let perspective = view.y_fov() > math::Degrees::new(0.0);
		Self {
			eye: view.eye(),
			error_per_distance: if perspective { error } else { 0.0 },
			constant_error: if perspective { 0.0 } else { error },
			// Smoothly scales allowed error by `1 + small_radius / screen_radius = 1 + error * (small_radius / (LOD_SCREEN_ERROR * bias)) / reach`.
			inv_small_error_per_reach: if settings.small_radius > 0.0 && settings.bias > 0.0 {
				settings.small_radius / (LOD_SCREEN_ERROR * settings.bias)
			} else {
				0.0
			},
			// A camera that draws one level overrides the runtime setting.
			force: sink.detail_level().or(settings.force.map(DetailLevel::Level)),
		}
	}

	/// Returns the wanted LOD for `sphere`, or `None` if hidden by replacement/takeover; map via [`ResidentLods::drawn`].
	pub(crate) fn select(&self, lods: &ResidentLods, sphere: WorldSphere) -> Option<usize> {
		let coarsest = lods.levels().len() - 1;
		match self.force {
			Some(DetailLevel::Level(level)) => (!lods.takes_over()).then_some((level as usize).min(coarsest)),
			// An infinite threshold is a primitive nothing replaces, which stays beside the ones that take over.
			Some(DetailLevel::Takeover) => lods.replaced_at.is_infinite().then_some(coarsest),
			None => lods.select(self.allowed_error(sphere)),
		}
	}

	/// Returns this view from a camera at `eye`, for tests that move the camera.
	#[cfg(test)]
	pub(crate) fn moved_to(self, eye: Vec3f) -> Self {
		Self { eye, ..self }
	}

	/// Test helper: perspective view at origin with `error_per_distance` per unit distance.
	#[cfg(test)]
	pub(crate) fn for_test(error_per_distance: f32) -> Self {
		Self {
			eye: Vec3f::new(0.0, 0.0, 0.0),
			error_per_distance,
			constant_error: 0.0,
			inv_small_error_per_reach: 0.0,
			force: None,
		}
	}

	/// True when a [`Held`] pick from `other` can be tested against `self` (perspective FOV/resize/motion still match; ortho/force/small-radius changes invalidate).
	pub(crate) fn scales_alike(&self, other: &Self) -> bool {
		(self.error_per_distance > 0.0) == (other.error_per_distance > 0.0)
			&& self.constant_error == other.constant_error
			// A pick's range is worked out with this, so it means nothing under another.
			&& self.inv_small_error_per_reach == other.inv_small_error_per_reach
			&& self.force == other.force
	}

	/// World-space error the view allows a sphere at `center` of radius `reach`, before the small-instance allowance.
	/// The smaller it is, the larger the camera shows the sphere.
	fn error_at(&self, center: Vec3f, reach: f32) -> f32 {
		self.error_per_distance * (dist(center, self.eye) - reach).max(0.0) + self.constant_error
	}

	/// Picks the wanted LOD and the distance-error range over which it stays valid (always valid if forced or orthographic).
	pub(crate) fn held(&self, lods: &ResidentLods, sphere: WorldSphere) -> Held {
		let wanted = self.select(lods, sphere).map(|level| level as u8);
		let WorldSphere {
			center,
			radius: reach,
			scale,
		} = sphere;
		let center = [center.x, center.y, center.z];
		// Non-distance picks (forced, ortho, or degenerate sphere/scale) hold wherever this camera goes.
		let follows_distance = self.force.is_none()
			&& self.error_per_distance > 0.0
			&& scale > 0.0
			&& scale.is_finite()
			&& reach.is_finite()
			&& center.iter().all(|component| component.is_finite());
		if !follows_distance {
			return Held {
				center,
				reach,
				..Held::always(wanted)
			};
		}
		let [low, high] = lods.held_errors(self.allowed_error(sphere));
		// Invert `allowed_error` with a small inward margin so rounding near boundaries re-picks instead of disagreeing.
		const MARGIN: f32 = 1e-4;
		let near = if low * scale <= 0.0 {
			f32::NEG_INFINITY
		} else {
			self.error_reaching(low * scale, reach) * (1.0 + MARGIN)
		};
		let far = if high == f32::INFINITY {
			f32::INFINITY
		} else {
			self.error_reaching(high * scale, reach) * (1.0 - MARGIN)
		};
		Held {
			wanted,
			center,
			reach,
			range: [near, far],
			view: Held::ANY_VIEW,
		}
	}

	/// Transforms error allowance into `model` space to test many boxes cheaply via [`LodSpace::allowed_error`]; singular models allow 0.
	pub(crate) fn in_space(&self, model: &Mat4x3f) -> LodSpace {
		let [x_axis, y_axis, z_axis, translation] = <[[f32; 3]; 4]>::from(*model).map(|[x, y, z]| Vec3f::new(x, y, z));
		let scales = [x_axis, y_axis, z_axis].map(|axis| dot(axis, axis).sqrt());
		let (smallest, largest) = (
			scales.into_iter().fold(f32::INFINITY, f32::min),
			scales.into_iter().fold(0.0, f32::max),
		);
		// The eye in model space solves `axes × eye = eye − translation` by Cramer's rule.
		let determinant = dot(x_axis, cross(y_axis, z_axis));
		let relative = self.eye - translation;
		let eye = [cross(y_axis, z_axis), cross(z_axis, x_axis), cross(x_axis, y_axis)]
			.map(|normal| dot(relative, normal) / determinant);
		// Written so that a NaN in any term also allows no error.
		if !(determinant.abs() > 0.0 && largest.is_finite() && smallest > 0.0) {
			return LodSpace::new([0.0; 3], 0.0, 0.0);
		}
		// Scale conservatively (min axis for distance, max axis for error) so model-space bounds never exceed screen error.
		LodSpace::new(
			eye,
			self.error_per_distance * smallest / largest,
			self.constant_error / largest,
		)
	}

	/// Largest model-space error allowed for `sphere`; uses straight-line surface distance so camera rotation never flips LODs.
	fn allowed_error(&self, sphere: WorldSphere) -> f32 {
		let WorldSphere { center, radius, scale } = sphere;
		let distance = dist(center, self.eye) - radius;
		// Written so that a NaN in any term also allows no error.
		if !(distance > 0.0 && scale > 0.0 && scale.is_finite()) {
			return 0.0;
		}
		self.allowed_world_error(self.error_per_distance * distance + self.constant_error, radius) / scale
	}

	/// Smooth inverse-size weight `k = inv_small_error_per_reach / reach`, or 0 when disabled or `reach <= 0`.
	fn small_weight(&self, reach: f32) -> f32 {
		if self.inv_small_error_per_reach > 0.0 && reach > 0.0 {
			self.inv_small_error_per_reach / reach
		} else {
			0.0
		}
	}

	/// Smooth (`C^inf`) world-space error `error * (1 + k * error)` for small-instance scaling with no threshold kink.
	fn allowed_world_error(&self, error: f32, reach: f32) -> f32 {
		let k = self.small_weight(reach);
		error * (1.0 + k * error)
	}

	/// Exact inverse of [`Self::allowed_world_error`] via rationalized quadratic root.
	fn error_reaching(&self, allowed: f32, reach: f32) -> f32 {
		let k = self.small_weight(reach);
		(2.0 * allowed) / (1.0 + (1.0 + 4.0 * k * allowed).sqrt())
	}
}

/// The `LodViews` struct gives every camera of a frame its say in detail levels, one [`LodView`] per sink.
///
/// Each instance follows the camera that shows it largest, so a second window on a scene, or an editor preview beside
/// another, sees its surroundings as finely as the first. Keep the last frame's to tell with [`Self::scales_alike`]
/// whether its picks can be followed.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct LodViews(SmallVec<[LodView; 4]>);

impl LodViews {
	/// Collects the views of a frame's cameras, in sink order.
	pub(crate) fn new(views: impl IntoIterator<Item = LodView>) -> Self {
		Self(views.into_iter().collect())
	}

	/// Returns whether no camera looks at the scene this frame.
	pub(crate) fn is_empty(&self) -> bool {
		self.0.is_empty()
	}

	/// True when picks made from `other` can be tested against these views; see [`LodView::scales_alike`].
	pub(crate) fn scales_alike(&self, other: &Self) -> bool {
		self.0.len() == other.0.len() && self.0.iter().zip(&other.0).all(|(view, other)| view.scales_alike(other))
	}

	/// Returns the index of the view that shows a sphere largest: the first one of those that do equally.
	fn nearest(&self, center: Vec3f, reach: f32) -> usize {
		// Most frames have one camera, which needs no distance to win.
		if self.0.len() < 2 {
			return 0;
		}
		let error = |index: usize| self.0[index].error_at(center, reach);
		(1..self.0.len()).fold(0, |best, index| if error(index) < error(best) { index } else { best })
	}

	/// Picks the wanted LOD from the view that shows `sphere` largest, or `None` without a view.
	pub(crate) fn held(&self, lods: &ResidentLods, sphere: WorldSphere) -> Option<Held> {
		let index = self.nearest(sphere.center, sphere.radius);
		let held = self.0.get(index)?.held(lods, sphere);
		Some(Held {
			view: index as u8,
			..held
		})
	}

	/// True while `held` remains what [`Self::held`] would pick, for views that [scale alike](Self::scales_alike).
	pub(crate) fn hold(&self, held: &Held) -> bool {
		if held.view == Held::ANY_VIEW {
			return held.range[0] < held.range[1];
		}
		let [x, y, z] = held.center;
		let index = self.nearest(Vec3f::new(x, y, z), held.reach);
		index == held.view as usize && held.holds(&self.0[index])
	}

	/// Transforms every view into `model` space; see [`LodView::in_space`].
	pub(crate) fn in_space(&self, model: &Mat4x3f) -> SmallVec<[LodSpace; 4]> {
		self.0.iter().map(|view| view.in_space(model)).collect()
	}
}

/// Pre-transformed world-space bounding sphere so repeated LOD tests avoid decomposing the model matrix.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct WorldSphere {
	/// The sphere's world-space center.
	center: Vec3f,
	/// The sphere's world-space radius.
	radius: f32,
	/// Largest axis scale so model-space lengths convert to world space without underestimating.
	scale: f32,
}

impl WorldSphere {
	/// Places the object-space bounding `sphere`, as xyz center and w radius, with `model`.
	pub(crate) fn new(model: &Mat4x3f, sphere: [f32; 4]) -> Self {
		let [x_axis, y_axis, z_axis, translation] = <[[f32; 3]; 4]>::from(*model).map(|[x, y, z]| Vec3f::new(x, y, z));
		let scale = dot(x_axis, x_axis).max(dot(y_axis, y_axis)).max(dot(z_axis, z_axis)).sqrt();
		Self {
			center: x_axis * sphere[0] + y_axis * sphere[1] + z_axis * sphere[2] + translation,
			radius: sphere[3] * scale,
			scale,
		}
	}

	/// Returns the sphere's world-space center.
	pub(crate) fn center(&self) -> [f32; 3] {
		[self.center.x, self.center.y, self.center.z]
	}

	/// Returns the sphere's world-space radius.
	pub(crate) fn radius(&self) -> f32 {
		self.radius
	}

	/// Grows world-space radius by `bound` meters, matching `grown_sphere` in `scene_records.besl`.
	pub(crate) fn grown(self, bound: f32) -> Self {
		Self {
			radius: self.radius + bound,
			..self
		}
	}
}

/// [`LodView`] transformed into one model's space for testing many local boxes (e.g. terrain nodes).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct LodSpace {
	/// The camera position in model space.
	eye: Vec3f,
	/// Model-space error allowed per unit of model-space distance from the camera.
	error_per_distance: f32,
	/// Model-space error allowed at any distance.
	constant_error: f32,
}

impl LodSpace {
	/// Creates model-space LOD allowance (typically via [`LodView::in_space`]).
	pub(crate) fn new(eye: [f32; 3], error_per_distance: f32, constant_error: f32) -> Self {
		Self {
			eye: Vec3f::new(eye[0], eye[1], eye[2]),
			error_per_distance,
			constant_error,
		}
	}

	/// Largest model-space error for `[min, max]` from its nearest point to the camera (boxes containing it get `constant_error`).
	pub(crate) fn allowed_error(&self, min: [f32; 3], max: [f32; 3]) -> f32 {
		let nearest = Vec3f::new(
			self.eye.x.clamp(min[0], max[0]),
			self.eye.y.clamp(min[1], max[1]),
			self.eye.z.clamp(min[2], max[2]),
		);
		self.error_per_distance * dist(nearest, self.eye) + self.constant_error
	}
}

#[cfg(test)]
mod tests {
	use math::{Degrees, Point, UnitVector};
	use maths_rs::Vec3f;
	use utils::Extent;

	use super::{Held, LodSettings, LodView, LodViews, ResidentLod, ResidentLods, WorldSphere};
	use crate::configuration::{ConfigurationValue, apply_setting};
	use crate::rendering::{DetailLevel, Sink, targets::view::View};

	const SPHERE: [f32; 4] = [0.0, 0.0, 0.0, 1.0];

	/// Three levels of 8, 4 and 2 meshlets in records 0, 1 and 2, with errors 0, 0.1 and 1.
	fn three_levels() -> ResidentLods {
		ResidentLods::new(
			&[(0, 8, 0.0), (1, 4, 0.1), (2, 2, 1.0)].map(|(level, meshlet_count, error)| ResidentLod {
				level,
				meshlet_count,
				error,
				..ResidentLod::default()
			}),
		)
	}

	/// Verifies shadow texel error scales by bias unless a sink or runtime setting forces a level.
	#[test]
	fn shadow_views_are_allowed_the_bias_unless_a_level_is_forced() {
		let settings = LodSettings {
			bias: 2.5,
			..LodSettings::default()
		};

		assert_eq!(settings.shadow_level_error(None), 2.5 * super::LOD_SHADOW_TEXEL_ERROR);
		assert_eq!(settings.shadow_level_error(Some(DetailLevel::Level(1))), 0.0);
		let forced = LodSettings {
			force: Some(0),
			..settings
		};
		assert_eq!(forced.shadow_level_error(None), 0.0);
	}

	/// Settings under which no instance is small, so every instance is allowed the same error on screen.
	const NO_SMALL_INSTANCES: LodSettings = LodSettings {
		bias: 1.0,
		force: None,
		small_radius: 0.0,
		count_meshlets: false,
	};

	/// A uniformly scaled instance at `z` along the camera's view direction.
	fn instance(x: f32, z: f32, scale: f32) -> ghi::pod::Mat4x3f {
		[[scale, 0.0, 0.0], [0.0, scale, 0.0], [0.0, 0.0, scale], [x, 0.0, z]].into()
	}

	/// Perspective view at origin (+Z, 90 deg).
	fn near_view() -> View {
		View::new_perspective(
			Degrees::new(90.0),
			1.0,
			0.1,
			100.0,
			Point::new(0.0, 0.0, 0.0),
			UnitVector::z_axis(),
		)
	}

	/// [`near_view`] in 1000px square: 1 unit at unit depth spans 500px.
	fn perspective(settings: LodSettings) -> LodView {
		LodView::new(&Sink::new(near_view(), Extent::square(1000), 0), settings)
	}

	#[test]
	fn instances_draw_the_coarsest_level_whose_error_stays_within_a_pixel() {
		let (lods, view) = (three_levels(), perspective(NO_SMALL_INSTANCES));
		let meshlets = |model| {
			lods.drawn(view.select(&lods, WorldSphere::new(&model, SPHERE)).unwrap())
				.unwrap()
				.meshlet_count
		};

		// 51 units away with a unit radius leaves 50 units to the nearest point, where a pixel spans 0.1 units.
		assert_eq!(meshlets(instance(0.0, 50.0, 1.0)), 8);
		assert_eq!(meshlets(instance(0.0, 51.5, 1.0)), 4);
		assert_eq!(meshlets(instance(0.0, 600.0, 1.0)), 2);
		// The same distance to the side draws the same level, so turning the camera never switches levels.
		assert_eq!(meshlets(instance(51.5, 0.0, 1.0)), 4);
		// Doubling the instance doubles its error on screen.
		assert_eq!(meshlets(instance(0.0, 53.0, 2.0)), 8);
		// An instance around the camera, a collapsed one, and a broken matrix all stay at full detail.
		assert_eq!(meshlets(instance(0.0, 0.5, 1.0)), 8);
		assert_eq!(meshlets(instance(0.0, 600.0, 0.0)), 8);
		assert_eq!(meshlets(instance(f32::NAN, 600.0, 1.0)), 8);
	}

	#[test]
	fn a_primitive_gives_way_to_the_one_that_replaces_it_at_one_distance() {
		let view = perspective(NO_SMALL_INSTANCES);
		// A plant that a billboard replaces once an error of half a unit is allowed.
		let plant = three_levels().replaced_at(Some(0.5));
		let billboard = ResidentLods::new(&[ResidentLod {
			error: 0.5,
			meshlet_count: 1,
			..ResidentLod::default()
		}]);
		let shown = |z| {
			let model = instance(0.0, z, 1.0);
			[&plant, &billboard].map(|lods| view.select(lods, WorldSphere::new(&model, SPHERE)))
		};

		// A pixel spans half a unit 250 units past the sphere. Up to there the plant draws, on its own levels.
		assert_eq!(shown(51.5), [Some(1), None]);
		assert_eq!(shown(250.0), [Some(1), None]);
		// From there on the billboard draws alone, so the plant never reaches its own coarsest level.
		assert_eq!(shown(252.0), [None, Some(0)]);
		assert_eq!(shown(2000.0), [None, Some(0)]);
		// Around the camera nothing is allowed, which is the plant's full detail.
		assert_eq!(shown(0.5), [Some(0), None]);

		// A forced level draws the plant and never the billboard.
		let forced = perspective(LodSettings {
			force: Some(7),
			..LodSettings::default()
		});
		let model = instance(0.0, 2000.0, 1.0);
		assert_eq!(
			[&plant, &billboard].map(|lods| forced.select(lods, WorldSphere::new(&model, SPHERE))),
			[Some(2), None]
		);

		// A camera that draws takeovers draws the billboard even up close, and never the plant. What nothing replaces, such
		// as another part of the mesh, stays at its coarsest.
		let sink = Sink::new(near_view(), Extent::square(1000), 0).with_detail_level(Some(DetailLevel::Takeover));
		let takeover = LodView::new(&sink, LodSettings::default());
		let sphere = WorldSphere::new(&instance(0.0, 5.0, 1.0), SPHERE);
		assert_eq!(
			[&plant, &billboard, &three_levels()].map(|lods| takeover.select(lods, sphere)),
			[None, Some(0), Some(2)]
		);
	}

	#[test]
	fn a_camera_that_draws_one_level_overrides_distance_and_the_runtime_setting() {
		let lods = three_levels();
		let forced = LodSettings {
			force: Some(0),
			..LodSettings::default()
		};
		let pinned = |level: Option<u32>| {
			let sink = Sink::new(near_view(), Extent::square(1000), 0);
			LodView::new(&sink.with_detail_level(level.map(DetailLevel::Level)), forced)
		};
		// Far away, distance alone would draw the coarsest level.
		let far = instance(0.0, 600.0, 1.0);
		assert_eq!(pinned(Some(1)).select(&lods, WorldSphere::new(&far, SPHERE)), Some(1));
		assert_eq!(
			pinned(Some(9)).select(&lods, WorldSphere::new(&far, SPHERE)),
			Some(2),
			"past the coarsest, the coarsest"
		);
		assert_eq!(
			pinned(None).select(&lods, WorldSphere::new(&far, SPHERE)),
			Some(0),
			"without one, the runtime setting forces"
		);
		assert!(
			!pinned(Some(1)).scales_alike(&pinned(Some(2))),
			"a new level picks every instance anew"
		);
	}

	#[test]
	fn small_instances_draw_coarser_levels_sooner() {
		let lods = three_levels();
		let meshlets = |settings, z| {
			let view = perspective(settings);
			lods.drawn(view.select(&lods, WorldSphere::new(&instance(0.0, z, 1.0), SPHERE)).unwrap())
				.unwrap()
				.meshlet_count
		};
		// 250 units away => 0.2% radius; continuous small-instance scaling lifts allowance from 0.5 to 5.0.
		assert_eq!(meshlets(NO_SMALL_INSTANCES, 251.0), 4);
		assert_eq!(meshlets(LodSettings::default(), 251.0), 2);
		// At 20 units it spans 2.5 % of the viewport in radius, above the default 2 % threshold.
		assert_eq!(meshlets(NO_SMALL_INSTANCES, 21.0), 8);
		assert_eq!(meshlets(LodSettings::default(), 21.0), 8);
		// A wider small radius takes it in continuously, lifting its allowance past the middle level's 0.1 error.
		let wide = LodSettings {
			small_radius: 0.08,
			..LodSettings::default()
		};
		assert_eq!(meshlets(wide, 21.0), 4);
	}

	#[test]
	fn detail_level_selection_is_independent_of_viewport_resolution() {
		let view = View::new_perspective(
			Degrees::new(60.0),
			16.0 / 9.0,
			0.1,
			100.0,
			Point::new(0.0, 0.0, 0.0),
			UnitVector::z_axis(),
		);
		let full_hd = LodView::new(&Sink::new(view, Extent::new(1920, 1080, 1), 0), LodSettings::default());
		let uhd = LodView::new(&Sink::new(view, Extent::new(3840, 2160, 1), 0), LodSettings::default());
		assert_eq!(full_hd, uhd);
	}

	#[test]
	fn a_held_pick_stands_exactly_while_it_holds() {
		let view = perspective(LodSettings::default());
		let plant = three_levels().replaced_at(Some(0.5));
		let billboard = ResidentLods::new(&[ResidentLod {
			error: 0.5,
			meshlet_count: 1,
			..ResidentLod::default()
		}]);
		// Distances on both sides of every switch: the plant's levels at errors 0.1 and 1, and the takeover at 0.5.
		let distances = (1..400).map(|step| step as f32 * 1.5);

		for lods in [three_levels(), plant, billboard] {
			let mut picks = Vec::new();
			for z in distances.clone() {
				let held = view.held(&lods, WorldSphere::new(&instance(0.0, z, 1.0), SPHERE));
				assert_eq!(
					held.wanted.map(usize::from),
					view.select(&lods, WorldSphere::new(&instance(0.0, z, 1.0), SPHERE))
				);
				if picks.last() != Some(&held.wanted) {
					picks.push(held.wanted);
				}
				// Camera at origin: shifting instance depth equals moving camera; zoom scales error_per_distance.
				for zoom in [0.25, 1.0, 3.0] {
					let zoomed = LodView {
						error_per_distance: view.error_per_distance * zoom,
						..view
					};
					assert!(zoomed.scales_alike(&view));
					for other in distances.clone() {
						let moved = LodView {
							eye: Vec3f::new(0.0, 0.0, z - other),
							..zoomed
						};
						if held.holds(&moved) {
							assert_eq!(
								zoomed.select(&lods, WorldSphere::new(&instance(0.0, other, 1.0), SPHERE)),
								held.wanted.map(usize::from),
								"picked at {z}, tested at {other} zoomed {zoom}"
							);
						}
					}
				}
			}
			assert!(picks.len() > 1, "the distances should cross a switch: {picks:?}");
		}

		// A forced level holds from anywhere, and a pick that never holds is always made again.
		let forced = perspective(LodSettings {
			force: Some(1),
			..LodSettings::default()
		});
		let held = forced.held(&three_levels(), WorldSphere::new(&instance(0.0, 5.0, 1.0), SPHERE));
		assert!(held.holds(&LodView {
			eye: Vec3f::new(0.0, 0.0, -9000.0),
			..forced
		}));
		assert!(!Held::never(Some(0)).holds(&view));
		assert!(Held::always(None).holds(&view));
		assert!(view.scales_alike(&LodView {
			eye: Vec3f::new(3.0, 0.0, 0.0),
			..view
		}));
		assert!(!view.scales_alike(&forced));
	}

	#[test]
	fn each_instance_follows_the_camera_that_shows_it_largest() {
		let base = perspective(LodSettings::default());
		let at = |z: f32| base.moved_to(Vec3f::new(0.0, 0.0, z));
		let lods = three_levels();
		let pick = |views: &LodViews, z: f32| views.held(&lods, WorldSphere::new(&instance(0.0, z, 1.0), SPHERE)).unwrap();

		// The second camera stands right by an instance that the first one barely sees.
		let views = LodViews::new([at(0.0), at(9000.0)]);
		assert_eq!(pick(&views, 9003.0).wanted, Some(0));
		assert_eq!(pick(&views, 3.0).wanted, Some(0));
		assert_eq!(pick(&LodViews::new([at(0.0)]), 9003.0).wanted, Some(2));

		// A forced level is its own camera's alone.
		let forced = LodView {
			force: Some(DetailLevel::Level(1)),
			..at(0.0)
		};
		let views = LodViews::new([forced, at(9000.0)]);
		assert_eq!(pick(&views, 3.0).wanted, Some(1));
		assert_eq!(pick(&views, 9003.0).wanted, Some(0));

		// A pick holds only while a pick made anew would be the same, whichever camera moves.
		for instance_z in [3.0, 400.0, 9003.0] {
			let held = pick(&views, instance_z);
			assert!(views.hold(&held));
			for second in (0..100).map(|step| step as f32 * 100.0) {
				let moved = LodViews::new([forced, at(second)]);
				assert!(moved.scales_alike(&views));
				if moved.hold(&held) {
					assert_eq!(pick(&moved, instance_z).wanted, held.wanted, "{instance_z} from {second}");
				}
			}
		}
		assert!(!views.scales_alike(&LodViews::new([forced])));
	}

	#[test]
	fn boxes_allow_the_error_a_pixel_covers_at_their_nearest_point_in_model_units() {
		let view = perspective(LodSettings::default());
		let close = |actual: f32, expected: f32| (actual - expected).abs() < 1e-6;

		// Doubled and 10 units ahead: nearest point is 10 units away (0.02 world / 0.01 model units per pixel).
		let space = view.in_space(&instance(0.0, 10.0, 2.0));
		assert!(close(space.allowed_error([0.0; 3], [1.0; 3]), 0.01));
		// A box around the camera allows no error.
		assert_eq!(space.allowed_error([-10.0; 3], [10.0; 3]), 0.0);
		// A collapsed model allows none anywhere.
		assert_eq!(
			view.in_space(&instance(0.0, 10.0, 0.0)).allowed_error([0.0; 3], [1.0; 3]),
			0.0
		);
		// A model stretched along one axis measures distances by its shortest axis and errors by its longest.
		let stretched = [[1.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, 10.0]].into();
		assert!(close(
			view.in_space(&stretched).allowed_error([0.0; 3], [1.0; 3]),
			10.0 / 500.0 / 4.0
		));
	}

	#[test]
	fn instances_draw_the_finest_resident_level_no_finer_than_they_want() {
		let mut lods = three_levels();
		lods.set_resident(0, false);
		lods.set_resident(1, false);

		// Wanting a level that isn't resident draws the next coarser resident one.
		assert_eq!(lods.drawn(0).unwrap().meshlet_count, 2);
		assert_eq!(lods.drawn(1).unwrap().meshlet_count, 2);

		let mut refined = three_levels();
		refined.set_resident(2, false);
		refined.levels[1].level = 40;
		lods.overlay(&refined);

		assert_eq!(lods.drawn(0).unwrap().meshlet_count, 8);
		assert_eq!((lods.drawn(1).unwrap().level, lods.drawn(2).unwrap().level), (40, 2));
	}

	#[test]
	fn bias_scales_the_allowed_error_and_force_overrides_distance() {
		let (lods, model) = (three_levels(), instance(0.0, 51.5, 1.0));
		let meshlets = |bias, force| {
			lods.drawn(
				perspective(LodSettings {
					bias,
					force,
					..NO_SMALL_INSTANCES
				})
				.select(&lods, WorldSphere::new(&model, SPHERE))
				.unwrap(),
			)
			.unwrap()
			.meshlet_count
		};

		assert_eq!(meshlets(1.0, None), 4);
		assert_eq!(meshlets(0.5, None), 8);
		assert_eq!(meshlets(10.0, None), 2);
		assert_eq!(meshlets(0.0, None), 8);

		assert_eq!(meshlets(1.0, Some(0)), 8);
		assert_eq!(meshlets(1.0, Some(2)), 2);
		// A forced level past the coarsest one draws the coarsest one.
		assert_eq!(meshlets(1.0, Some(200)), 2);
	}

	#[test]
	fn orthographic_views_draw_the_same_level_at_every_distance() {
		// 10-unit-wide ortho view into 1000px => 0.01 units/px until bias 20 allows the middle level.
		let view = View::new_orthographic(
			-5.0,
			5.0,
			-5.0,
			5.0,
			0.1,
			100.0,
			Point::new(0.0, 0.0, 0.0),
			UnitVector::z_axis(),
		);
		let sink = Sink::new(view, Extent::square(1000), 0);
		let lods = three_levels();
		let meshlets = |bias, z| {
			lods.drawn(
				LodView::new(
					&sink,
					LodSettings {
						bias,
						..NO_SMALL_INSTANCES
					},
				)
				.select(&lods, WorldSphere::new(&instance(0.0, z, 1.0), SPHERE))
				.unwrap(),
			)
			.unwrap()
			.meshlet_count
		};

		assert_eq!((meshlets(1.0, 5.0), meshlets(1.0, 80.0)), (8, 8));
		assert_eq!((meshlets(20.0, 5.0), meshlets(20.0, 80.0)), (4, 4));
	}

	#[test]
	fn runtime_parameters_set_the_bias_and_the_forced_level() {
		let settings = LodSettings::default();
		let text = |text: &str| ConfigurationValue::Text(text.to_string());

		let (biased, effective) = apply_setting(settings, LodSettings::SETTINGS, "", "bias", &text("2.5")).unwrap();
		assert_eq!((biased.bias, effective), (2.5, ConfigurationValue::Float(2.5)));
		assert!(apply_setting(settings, LodSettings::SETTINGS, "", "bias", &ConfigurationValue::Float(-1.0)).is_err());

		let (forced, effective) =
			apply_setting(settings, LodSettings::SETTINGS, "", "force", &ConfigurationValue::Integer(2)).unwrap();
		assert_eq!((forced.force, effective), (Some(2), ConfigurationValue::Integer(2)));
		let (released, effective) = apply_setting(forced, LodSettings::SETTINGS, "", "force", &text("off")).unwrap();
		assert_eq!((released.force, effective), (None, text("off")));
		assert!(apply_setting(settings, LodSettings::SETTINGS, "", "force", &text("coarse")).is_err());

		let (small, effective) = apply_setting(settings, LodSettings::SETTINGS, "", "small-radius", &text("0.012")).unwrap();
		assert_eq!((small.small_radius, effective), (0.012, ConfigurationValue::Float(0.012)));
		assert!(
			apply_setting(
				settings,
				LodSettings::SETTINGS,
				"",
				"small-radius",
				&ConfigurationValue::Float(-1.0)
			)
			.is_err()
		);

		assert!(
			apply_setting(
				settings,
				LodSettings::SETTINGS,
				"",
				"distance",
				&ConfigurationValue::Float(1.0)
			)
			.is_err()
		);
	}
}

use ghi::pod::Mat4x3f;
use maths_rs::{Vec3f, cross, dist, dot};
use resource_management::resources::geometry::mesh::MAX_PRIMITIVE_LODS;
use smallvec::SmallVec;

use crate::configuration::{Accepts, Read, Setting};
use crate::rendering::field_setting;
use crate::rendering::{DetailLevel, Sink};
