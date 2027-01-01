//! Scene helpers: crisp hardware-line visualizations for intangible scene entities (cameras, point/cone/directional
//! lights, decals, particle emitters, vector fields, and waypoints).
//!
//! Helpers render in two tiers:
//! - **Compact icons** for every enabled category, keeping the viewport readable in complex scenes.
//! - **Expanded extents** (camera near/far frustum + depth-of-field focus plane, light shadow range spheres and cones,
//!   full decal/field volumes, directional light ray bundles, and waypoint rings) for the currently **hovered** or
//!   **selected** entity, or for every visible helper when `extents` is enabled.
//!
//! Visibility is driven by the union of runtime configuration (`render.helpers.*`) and the active authoring client's
//! [`HelperOverlayState`] published through [`crate::inspector::DefaultInspector::set_helpers`].

use std::sync::atomic::{AtomicU64, Ordering};

use math::{Point, UnitVector, Vector, direction_from_orientation};
use serde::{Deserialize, Serialize};
use utils::RGBA;
use utils::hash::HashMap;
use utils::sync::Mutex;

use crate::{
	configuration::{ConfigurationPort, Setting},
	core::{
		factory::CreateMessage,
		handle::Handle,
		messaging::{
			listener::{DefaultListener, Listener as _},
			message::DeleteMessage,
			message_bus::MessageScope,
		},
	},
	gameplay::Waypoint,
	rendering::{
		Camera, ConeLight, Configured, DebugDepthMode, DebugMesh, DebugShape, Decal, DirectionalLight, Emissive as _,
		LightColor, ParticleEmitter, PointLight, ShownTransforms, Sink, VectorField, field_setting,
		pipelines::visibility::shadows::shadow_selection::resolve_shadow_range,
		targets::view::View,
	},
	simulation::space::{Orientable as _, Positionable as _, Transform},
};

/// Configuration prefix for toggling scene helpers at startup or runtime (`render.helpers.*`).
pub(crate) const HELPER_CONFIGURATION: &str = "render.helpers.";

/// Per-category toggles controlling which scene helpers draw in [`DebugMeshRenderPass`](super::DebugMeshRenderPass).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct HelperSettings {
	/// Draws every helper category below.
	pub all: bool,
	/// Draws camera helper icons (and frustums when expanded).
	pub cameras: bool,
	/// Draws every light category (`point_lights`, `cone_lights`, and `directional_lights`).
	pub lights: bool,
	/// Draws point light helper icons (and exposure-scaled shadow spheres when expanded).
	pub point_lights: bool,
	/// Draws cone light helper icons (and full inner/outer cones when expanded).
	pub cone_lights: bool,
	/// Draws directional light sun disks and arrows (and full parallel ray bundles when expanded).
	pub directional_lights: bool,
	/// Draws decal center markers and `-Z` arrows (and full projection boxes when expanded).
	pub decals: bool,
	/// Draws particle emitter markers and `+Z` emission arrows.
	pub particles: bool,
	/// Draws vector field markers (and full bounding boxes when expanded).
	pub fields: bool,
	/// Draws waypoint diamonds and facing arrows.
	pub waypoints: bool,
	/// Expands full extents (frustums, light ranges, full boxes) for every visible helper instead of only hovered/selected ones.
	pub extents: bool,
}

impl HelperSettings {
	/// Declarative runtime settings exposed under [`HELPER_CONFIGURATION`].
	pub(crate) const SETTINGS: &'static [Setting<Self>] = &[
		field_setting!("all", bool, all),
		field_setting!("cameras", bool, cameras),
		field_setting!("lights", bool, lights),
		field_setting!("point-lights", bool, point_lights),
		field_setting!("cone-lights", bool, cone_lights),
		field_setting!("directional-lights", bool, directional_lights),
		field_setting!("decals", bool, decals),
		field_setting!("particles", bool, particles),
		field_setting!("fields", bool, fields),
		field_setting!("waypoints", bool, waypoints),
		field_setting!("extents", bool, extents),
	];

	/// Default editor helper preset: every intangible category enabled as compact icons, with extents expanded on hover/selection.
	pub const fn editor_defaults() -> Self {
		Self {
			all: false,
			cameras: true,
			lights: false,
			point_lights: true,
			cone_lights: true,
			directional_lights: true,
			decals: true,
			particles: true,
			fields: true,
			waypoints: true,
			extents: false,
		}
	}

	/// Returns whether any helper category is currently enabled.
	pub const fn any_enabled(self) -> bool {
		self.all
			|| self.cameras
			|| self.lights
			|| self.point_lights
			|| self.cone_lights
			|| self.directional_lights
			|| self.decals
			|| self.particles
			|| self.fields
			|| self.waypoints
	}

	/// Combines two settings by logical OR (used to merge explicit `render.helpers.*` config with an active editor overlay).
	pub const fn union(self, other: Self) -> Self {
		Self {
			all: self.all || other.all,
			cameras: self.cameras || other.cameras,
			lights: self.lights || other.lights,
			point_lights: self.point_lights || other.point_lights,
			cone_lights: self.cone_lights || other.cone_lights,
			directional_lights: self.directional_lights || other.directional_lights,
			decals: self.decals || other.decals,
			particles: self.particles || other.particles,
			fields: self.fields || other.fields,
			waypoints: self.waypoints || other.waypoints,
			extents: self.extents || other.extents,
		}
	}

	pub const fn show_cameras(self) -> bool {
		self.all || self.cameras
	}

	pub const fn show_point_lights(self) -> bool {
		self.all || self.lights || self.point_lights
	}

	pub const fn show_cone_lights(self) -> bool {
		self.all || self.lights || self.cone_lights
	}

	pub const fn show_directional_lights(self) -> bool {
		self.all || self.lights || self.directional_lights
	}

	pub const fn show_decals(self) -> bool {
		self.all || self.decals
	}

	pub const fn show_particles(self) -> bool {
		self.all || self.particles
	}

	pub const fn show_fields(self) -> bool {
		self.all || self.fields
	}

	pub const fn show_waypoints(self) -> bool {
		self.all || self.waypoints
	}
}

/// Local-space bounding box (`center` and `half_extents`) used to draw a visual selection frame around a selected
/// mesh or entity in the viewport.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct SelectionBounds {
	/// Bounding-box center in the entity's local space.
	pub center: [f32; 3],
	/// Non-negative half-extents along each local axis.
	pub half_extents: [f32; 3],
}

impl SelectionBounds {
	/// Returns the box around `points`, or `None` without any.
	pub(crate) fn around(mut points: impl Iterator<Item = [f32; 3]>) -> Option<Self> {
		let first = points.next()?;
		let (min, max) = points.fold((first, first), |(min, max), point| {
			(
				std::array::from_fn(|axis| min[axis].min(point[axis])),
				std::array::from_fn(|axis| max[axis].max(point[axis])),
			)
		});
		Some(Self {
			center: std::array::from_fn(|axis| (min[axis] + max[axis]) * 0.5),
			half_extents: std::array::from_fn(|axis| (max[axis] - min[axis]) * 0.5),
		})
	}

	/// Returns whether every coordinate is finite and every half-extent is non-negative.
	pub fn is_valid(self) -> bool {
		self.center.iter().all(|v| v.is_finite())
			&& self.half_extents.iter().all(|v| v.is_finite() && *v >= 0.0)
	}
}

/// Authoring overlay state published by a client (such as the in-game editor or a debug webpage) through
/// [`crate::inspector::DefaultInspector::set_helpers`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct HelperOverlayState {
	/// Whether the client overlay is actively showing helpers (e.g. while the editor is open on the scene).
	pub active: bool,
	/// Per-category toggles requested while [`Self::active`] is `true`.
	pub categories: HelperSettings,
	/// Primary selected entity handle, rendered highlighted with expanded extents (or a selection wireframe box for meshes).
	pub selected: Option<Handle>,
	/// Hovered entity handle, rendered highlighted with expanded extents.
	pub hovered: Option<Handle>,
	/// Optional local-space bounds of [`Self::selected`] (e.g. a stored mesh's AABB) for the viewport selection frame.
	pub selection_bounds: Option<SelectionBounds>,
	/// Additional selected entities beyond [`Self::selected`] with their optional local-space bounds.
	pub extra_selected: Vec<(Handle, Option<SelectionBounds>)>,
}

impl HelperOverlayState {
	/// Reports whether `handle` is currently selected (either primary or in [`Self::extra_selected`]).
	pub fn is_selected(&self, handle: Handle) -> bool {
		self.selected == Some(handle) || self.extra_selected.iter().any(|(other, _)| *other == handle)
	}
}

/// Shared non-blocking bridge for [`HelperOverlayState`] owned by [`crate::inspector::DefaultInspector`] and read by
/// [`HelperStore`].
#[derive(Default)]
pub(crate) struct HelperService {
	state: Mutex<HelperOverlayState>,
	revision: AtomicU64,
}

impl HelperService {
	/// Publishes a new overlay state and bumps [`Self::revision`] if anything changed.
	pub(crate) fn set(&self, next: HelperOverlayState) -> bool {
		let mut state = self.state.lock();
		if *state == next {
			return false;
		}
		*state = next;
		self.revision.fetch_add(1, Ordering::Release);
		true
	}

	/// Returns a copy of the latest overlay state.
	pub(crate) fn snapshot(&self) -> HelperOverlayState {
		self.state.lock().clone()
	}

	/// Returns a monotonically increasing revision incremented on every state change.
	pub(crate) fn revision(&self) -> u64 {
		self.revision.load(Ordering::Acquire)
	}
}

/// One live scene entity entry paired with its latest resolved world transform.
struct Tracked<T> {
	data: T,
	transform: Transform,
}

/// Pairs one entity factory listener with its live retained entries.
struct TrackedSet<M: Clone + Send + Sync + 'static, T = M> {
	listener: DefaultListener<CreateMessage<M>>,
	entries: HashMap<Handle, Tracked<T>>,
}

impl<M: Clone + Send + Sync + 'static, T> TrackedSet<M, T> {
	fn new(world: &MessageScope) -> Self {
		Self {
			listener: world.factory::<M>().listener(),
			entries: HashMap::default(),
		}
	}

	fn adopt(&mut self, transforms: &ShownTransforms, map: impl Fn(M) -> T) -> bool {
		let mut changed = false;
		while let Some(message) = self.listener.read() {
			let handle = message.handle();
			let data = map(message.into_data());
			let transform = transforms.get(handle).cloned().unwrap_or_default();
			self.entries.insert(handle, Tracked { data, transform });
			changed = true;
		}
		changed
	}

	fn remove(&mut self, handle: Handle) -> bool {
		self.entries.remove(&handle).is_some()
	}

	fn sync_transforms(&mut self, transforms: &ShownTransforms) -> bool {
		let mut changed = false;
		for (&handle, entry) in &mut self.entries {
			if let Some(transform) = transforms.get(handle)
				&& entry.transform != *transform
			{
				entry.transform = transform.clone();
				changed = true;
			}
		}
		changed
	}
}

/// Emphasis applied to one helper based on selection, hover, and extent settings.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Focus {
	highlighted: bool,
	expanded: bool,
}

/// Tracks intangible world entities and their resolved [`ShownTransforms`] so
/// [`DebugMeshRenderPass`](super::DebugMeshRenderPass) can emit per-sink scene helpers without duplicating mesh
/// transform tables or polluting world message channels.
pub(crate) struct HelperStore {
	configuration: Configured<HelperSettings>,
	#[expect(
		clippy::disallowed_types,
		reason = "Shared non-blockingly between DefaultInspector (editor/HTTP clients) and DebugSceneManager (renderer)"
	)]
	service: Option<std::sync::Arc<HelperService>>,
	seen_revision: u64,
	overlay: HelperOverlayState,
	delete_listener: DefaultListener<DeleteMessage>,
	cameras: TrackedSet<Camera>,
	point_lights: TrackedSet<PointLight>,
	cone_lights: TrackedSet<ConeLight>,
	directional_lights: TrackedSet<DirectionalLight>,
	decals: TrackedSet<Decal, ()>,
	particles: TrackedSet<ParticleEmitter, ()>,
	fields: TrackedSet<VectorField, ()>,
	waypoints: TrackedSet<Waypoint, ()>,
	/// Latest resolved world transforms of selected entities for viewport selection framing.
	selected_transforms: Vec<(Handle, Transform, Option<SelectionBounds>)>,
}

impl HelperStore {
	/// Subscribes to intangible world entity lifecycles, declares [`HELPER_CONFIGURATION`] parameters, and connects
	/// to the shared inspector [`HelperService`].
	#[expect(
		clippy::disallowed_types,
		reason = "Shared non-blockingly between DefaultInspector (editor/HTTP clients) and DebugSceneManager (renderer)"
	)]
	pub(crate) fn new(
		world: &MessageScope,
		port: ConfigurationPort,
		service: Option<std::sync::Arc<HelperService>>,
	) -> Self {
		let overlay = service.as_deref().map_or_default(HelperService::snapshot);
		let seen_revision = service.as_deref().map_or(0, HelperService::revision);
		Self {
			configuration: Configured::new(port, HelperSettings::SETTINGS, HelperSettings::default()),
			service,
			seen_revision,
			overlay,
			delete_listener: world.channel::<DeleteMessage>().listener(),
			cameras: TrackedSet::new(world),
			point_lights: TrackedSet::new(world),
			cone_lights: TrackedSet::new(world),
			directional_lights: TrackedSet::new(world),
			decals: TrackedSet::new(world),
			particles: TrackedSet::new(world),
			fields: TrackedSet::new(world),
			waypoints: TrackedSet::new(world),
			selected_transforms: Vec::new(),
		}
	}

	/// Drains configuration updates and checks overlay state changes, waking render-on-demand applications.
	pub(crate) fn poll_changes(&mut self) -> bool {
		let before = self.configuration.settings();
		self.configuration.drain();
		let mut changed = self.configuration.settings() != before;
		if let Some(service) = &self.service {
			let revision = service.revision();
			if revision != self.seen_revision {
				self.seen_revision = revision;
				self.overlay = service.snapshot();
				changed = true;
			}
		}
		changed
	}

	/// Effective helper settings combining explicit `render.helpers.*` config and an active authoring overlay.
	fn effective_settings(&self) -> HelperSettings {
		let configured = self.configuration.settings();
		if self.overlay.active {
			configured.union(self.overlay.categories)
		} else {
			configured
		}
	}

	/// Adopts entity creations, updates, deletions, and resolved world transforms for the current frame, returning
	/// whether any visible helper state changed.
	pub(crate) fn update(&mut self, transforms: &ShownTransforms) -> bool {
		let mut changed = self.poll_changes();

		changed |= self.cameras.adopt(transforms, |v| v);
		changed |= self.point_lights.adopt(transforms, |v| v);
		changed |= self.cone_lights.adopt(transforms, |v| v);
		changed |= self.directional_lights.adopt(transforms, |v| v);
		changed |= self.decals.adopt(transforms, |_| ());
		changed |= self.particles.adopt(transforms, |_| ());
		changed |= self.fields.adopt(transforms, |_| ());
		changed |= self.waypoints.adopt(transforms, |_| ());

		while let Some(deletion) = self.delete_listener.read() {
			let handle = deletion.into_handle();
			changed |= self.cameras.remove(handle);
			changed |= self.point_lights.remove(handle);
			changed |= self.cone_lights.remove(handle);
			changed |= self.directional_lights.remove(handle);
			changed |= self.decals.remove(handle);
			changed |= self.particles.remove(handle);
			changed |= self.fields.remove(handle);
			changed |= self.waypoints.remove(handle);
		}

		let settings = self.effective_settings();
		if settings.show_cameras() {
			changed |= self.cameras.sync_transforms(transforms);
		}
		if settings.show_point_lights() {
			changed |= self.point_lights.sync_transforms(transforms);
		}
		if settings.show_cone_lights() {
			changed |= self.cone_lights.sync_transforms(transforms);
		}
		if settings.show_directional_lights() {
			changed |= self.directional_lights.sync_transforms(transforms);
		}
		if settings.show_decals() {
			changed |= self.decals.sync_transforms(transforms);
		}
		if settings.show_particles() {
			changed |= self.particles.sync_transforms(transforms);
		}
		if settings.show_fields() {
			changed |= self.fields.sync_transforms(transforms);
		}
		if settings.show_waypoints() {
			changed |= self.waypoints.sync_transforms(transforms);
		}
		// Rebuild `selected_transforms` only when the resolved set differs, avoiding per-frame allocations.
		let next_selected = self
			.overlay
			.selected
			.into_iter()
			.map(|handle| (handle, self.overlay.selection_bounds))
			.chain(
				self.overlay
					.extra_selected
					.iter()
					.copied()
					.filter(|(handle, _)| self.overlay.selected != Some(*handle)),
			)
			.filter_map(|(handle, bounds)| transforms.get(handle).map(|transform| (handle, transform, bounds)));
		let same = next_selected.clone().count() == self.selected_transforms.len()
			&& next_selected
				.clone()
				.zip(&self.selected_transforms)
				.all(|((h, t, b), (oh, ot, ob))| h == *oh && *t == *ot && b == *ob);
		if !same {
			self.selected_transforms.clear();
			self.selected_transforms
				.extend(next_selected.map(|(h, t, b)| (h, t.clone(), b)));
			changed = true;
		}
		changed
	}

	/// Returns whether `handle` is already rendered by an enabled intangible helper category.
	fn has_enabled_helper(&self, handle: Handle, settings: HelperSettings) -> bool {
		(settings.show_cameras() && self.cameras.entries.contains_key(&handle))
			|| (settings.show_point_lights() && self.point_lights.entries.contains_key(&handle))
			|| (settings.show_cone_lights() && self.cone_lights.entries.contains_key(&handle))
			|| (settings.show_directional_lights() && self.directional_lights.entries.contains_key(&handle))
			|| (settings.show_decals() && self.decals.entries.contains_key(&handle))
			|| (settings.show_particles() && self.particles.entries.contains_key(&handle))
			|| (settings.show_fields() && self.fields.entries.contains_key(&handle))
			|| (settings.show_waypoints() && self.waypoints.entries.contains_key(&handle))
	}

	/// Emits wireframe [`DebugMesh`]es for every enabled scene helper and the viewport selection highlight visible to `sink`.
	pub(crate) fn emit(&self, sink: &Sink, mut visit: impl FnMut(DebugMesh)) {
		let settings = self.effective_settings();
		let active_camera = sink.camera();
		for (selected, transform, bounds) in &self.selected_transforms {
			if active_camera != Some(*selected) && !self.has_enabled_helper(*selected, settings) {
				emit_selection_highlight(transform, *bounds, &mut visit);
			}
		}
		if !settings.any_enabled() {
			return;
		}
		let aspect = sink.view().aspect_ratio();
		let aspect = if aspect.is_finite() && aspect > 0.0 {
			aspect
		} else {
			DEFAULT_CAMERA_ASPECT
		};
		let exposure_scale = sink.exposure_scale();
		let focus_of = |handle: Handle| {
			let highlighted = self.overlay.is_selected(handle) || self.overlay.hovered == Some(handle);
			Focus {
				highlighted,
				expanded: highlighted || settings.extents,
			}
		};

		if settings.show_cameras() {
			for (&handle, entry) in &self.cameras.entries {
				// Never draw the camera currently rendering this sink right across its own lens.
				if active_camera == Some(handle) {
					continue;
				}
				emit_camera(&entry.data, &entry.transform, aspect, focus_of(handle), &mut visit);
			}
		}

		if settings.show_point_lights() {
			for (&handle, entry) in &self.point_lights.entries {
				emit_point_light(
					&entry.data,
					&entry.transform,
					exposure_scale,
					focus_of(handle),
					&mut visit,
				);
			}
		}

		if settings.show_cone_lights() {
			for (&handle, entry) in &self.cone_lights.entries {
				emit_cone_light(
					&entry.data,
					&entry.transform,
					exposure_scale,
					focus_of(handle),
					&mut visit,
				);
			}
		}

		if settings.show_directional_lights() {
			for (&handle, entry) in &self.directional_lights.entries {
				emit_directional_light(&entry.data, &entry.transform, focus_of(handle), &mut visit);
			}
		}

		if settings.show_decals() {
			for (&handle, entry) in &self.decals.entries {
				emit_decal(&entry.transform, focus_of(handle), &mut visit);
			}
		}

		if settings.show_particles() {
			for (&handle, entry) in &self.particles.entries {
				emit_particle_emitter(&entry.transform, focus_of(handle), &mut visit);
			}
		}

		if settings.show_fields() {
			for (&handle, entry) in &self.fields.entries {
				emit_vector_field(&entry.transform, focus_of(handle), &mut visit);
			}
		}

		if settings.show_waypoints() {
			for (&handle, entry) in &self.waypoints.entries {
				emit_waypoint(&entry.transform, focus_of(handle), &mut visit);
			}
		}
	}
}

/// Emits a crisp oriented wireframe bounding box (depth-tested) plus L-shaped corner brackets (x-ray overlay) around
/// the currently selected mesh or entity in the viewport.
fn emit_selection_highlight(
	transform: &Transform,
	bounds: Option<SelectionBounds>,
	visit: &mut impl FnMut(DebugMesh),
) {
	let bounds = bounds.filter(|bounds| bounds.is_valid()).unwrap_or(SelectionBounds {
		center: [0.0; 3],
		half_extents: [DEFAULT_SELECTION_HALF; 3],
	});
	let position = transform.position();
	let orientation = transform.orientation();
	let scale = transform.scale();
	let local_center = Vector::new(
		bounds.center[0] * scale.x(),
		bounds.center[1] * scale.y(),
		bounds.center[2] * scale.z(),
	);
	let world_center = position + orientation.rotate_vector(local_center);
	let half = Vector::new(
		(bounds.half_extents[0] * scale.x().abs()).max(MIN_SELECTION_HALF),
		(bounds.half_extents[1] * scale.y().abs()).max(MIN_SELECTION_HALF),
		(bounds.half_extents[2] * scale.z().abs()).max(MIN_SELECTION_HALF),
	);

	// Depth-tested oriented wireframe box hugs the visible mesh without cluttering occluded geometry.
	visit(scene_mesh(
		DebugShape::Box {
			center: world_center,
			half_extents: half,
			orientation,
		},
		SELECTION_BOX_COLOR,
	));

	// Overlay corner brackets remain visible even when the selected entity sits behind walls or props.
	let [x_axis, y_axis, z_axis] = orientation.axes();
	let tick = |extent: f32| (extent * 0.35).clamp(0.04, 0.35).min(extent);
	let (tx, ty, tz) = (tick(half.x()), tick(half.y()), tick(half.z()));
	for sx in [-1.0_f32, 1.0] {
		for sy in [-1.0_f32, 1.0] {
			for sz in [-1.0_f32, 1.0] {
				let corner = world_center + x_axis * (sx * half.x()) + y_axis * (sy * half.y()) + z_axis * (sz * half.z());
				visit(overlay_segment(corner, corner - x_axis * (sx * tx), SELECTION_BRACKET_COLOR));
				visit(overlay_segment(corner, corner - y_axis * (sy * ty), SELECTION_BRACKET_COLOR));
				visit(overlay_segment(corner, corner - z_axis * (sz * tz), SELECTION_BRACKET_COLOR));
			}
		}
	}
}

/// Emits a compact camera pyramid + top-edge up-triangle, and expands the full clip frustum + DoF focus plane on focus.
///
/// Every edge derives directly from the perspective [`View`] that the renderer builds for `camera`, so the icon,
/// up-triangle, frustum, and focus plane always share the exact rendered basis.
fn emit_camera(
	camera: &Camera,
	transform: &Transform,
	aspect: f32,
	focus: Focus,
	visit: &mut impl FnMut(DebugMesh),
) {
	let position = transform.position();
	let forward = direction_from_orientation(transform.orientation());
	let near = camera.near();
	let far = camera.far();

	let view = View::new_perspective(camera.vertical_fov(), aspect, near, far, position, forward);
	let corners = view.get_frustum_corners();
	let plane_at = |distance: f32| {
		let ratio = distance / near;
		[4, 5, 7, 6].map(|index| position + (corners[index] - position) * ratio)
	};

	let icon_color = emphasize(CAMERA_COLOR, focus.highlighted);
	let icon_depth = CAMERA_ICON_DEPTH.clamp(near, far);
	let [bl, br, tr, tl] = plane_at(icon_depth);
	for corner in [bl, br, tr, tl] {
		visit(segment(position, corner, icon_color));
	}
	for (a, b) in [(bl, br), (br, tr), (tr, tl), (tl, bl)] {
		visit(segment(a, b, icon_color));
	}
	let across = tr - tl;
	let up = tl - bl;
	let tri_left = tl + across * 0.25 + up * 0.08;
	let tri_right = tl + across * 0.75 + up * 0.08;
	let tri_tip = tl + across * 0.5 + up * 0.42;
	visit(segment(tri_left, tri_right, icon_color));
	visit(segment(tri_left, tri_tip, icon_color));
	visit(segment(tri_right, tri_tip, icon_color));

	if !focus.expanded {
		return;
	}

	let frustum_color = emphasize(CAMERA_FRUSTUM_COLOR, focus.highlighted);
	const EDGES: [(usize, usize); 12] = [
		(0, 1),
		(1, 3),
		(3, 2),
		(2, 0),
		(4, 5),
		(5, 7),
		(7, 6),
		(6, 4),
		(0, 4),
		(1, 5),
		(2, 6),
		(3, 7),
	];
	for (a, b) in EDGES {
		visit(segment(corners[a], corners[b], frustum_color));
	}

	let focus_distance = camera.focus_distance();
	if camera.f_number().is_finite() && focus_distance > near && focus_distance < far {
		let [f0, f1, f2, f3] = plane_at(focus_distance);
		let focus_color = emphasize(CAMERA_FOCUS_COLOR, focus.highlighted);
		for (a, b) in [(f0, f1), (f1, f2), (f2, f3), (f3, f0)] {
			visit(segment(a, b, focus_color));
		}
	}
}

/// Emits a point light's luminous bulb + 6 rays, and expands its exposure-scaled shadow sphere on focus.
fn emit_point_light(
	light: &PointLight,
	transform: &Transform,
	exposure_scale: f32,
	focus: Focus,
	visit: &mut impl FnMut(DebugMesh),
) {
	let position = transform.position();
	let core_color = emphasize(light_debug_color(light.color(), 0.9), focus.highlighted);

	visit(scene_mesh(
		DebugShape::Sphere {
			center: position,
			radius: POINT_LIGHT_CORE_RADIUS,
		},
		core_color,
	));
	for axis in [
		Vector::new(1.0, 0.0, 0.0),
		Vector::new(-1.0, 0.0, 0.0),
		Vector::new(0.0, 1.0, 0.0),
		Vector::new(0.0, -1.0, 0.0),
		Vector::new(0.0, 0.0, 1.0),
		Vector::new(0.0, 0.0, -1.0),
	] {
		visit(segment(
			position + axis * POINT_LIGHT_TICK_INNER,
			position + axis * POINT_LIGHT_TICK_OUTER,
			core_color,
		));
	}

	if !focus.expanded {
		return;
	}

	let range_color = emphasize(light_debug_color(light.color(), 0.35), focus.highlighted);
	let (_, far) = resolve_shadow_range(&light.emission, exposure_scale, 1.0);
	if far.is_finite() && far > POINT_LIGHT_CORE_RADIUS {
		visit(scene_mesh(
			DebugShape::Sphere {
				center: position,
				radius: far,
			},
			range_color,
		));
	}
}

/// Emits a compact cone light icon, and expands its full exposure-scaled outer + inner range cones on focus.
fn emit_cone_light(
	light: &ConeLight,
	transform: &Transform,
	exposure_scale: f32,
	focus: Focus,
	visit: &mut impl FnMut(DebugMesh),
) {
	let position = transform.position();
	let [right, up, forward] = transform.orientation().axes();
	let icon_color = emphasize(light_debug_color(light.color(), 0.9), focus.highlighted);
	let (inner, outer) = light.angles();

	visit(scene_mesh(
		DebugShape::Sphere {
			center: position,
			radius: CONE_LIGHT_APEX_RADIUS,
		},
		icon_color,
	));

	let (_, far) = resolve_shadow_range(light.emission(), exposure_scale, 1.0);
	let icon_range = if far.is_finite() && far > 0.0 {
		CONE_LIGHT_ICON_RANGE.min(far)
	} else {
		CONE_LIGHT_ICON_RANGE
	};
	emit_cone_shell(position, right, up, forward, icon_range, outer.value(), icon_color, visit);

	if !focus.expanded || !far.is_finite() || far <= 0.0 {
		return;
	}

	let outer_color = emphasize(light_debug_color(light.color(), 0.45), focus.highlighted);
	let inner_color = emphasize(light_debug_color(light.color(), 0.3), focus.highlighted);
	visit(segment(position, position + forward.into_vector() * far, inner_color));
	if far > icon_range + 1e-3 {
		emit_cone_shell(position, right, up, forward, far, outer.value(), outer_color, visit);
	}
	if inner.value() > 1e-3 {
		emit_cone_shell(position, right, up, forward, far, inner.value(), inner_color, visit);
	}
}

/// Emits one spherical-cap cone ring and four generator rays for half-angle `half_angle` (valid for all `0..=π`).
#[expect(clippy::too_many_arguments)]
fn emit_cone_shell(
	apex: Point,
	right: UnitVector,
	up: UnitVector,
	forward: UnitVector,
	range: f32,
	half_angle: f32,
	color: RGBA,
	visit: &mut impl FnMut(DebugMesh),
) {
	let (sin, cos) = half_angle.sin_cos();
	let radius = (range * sin).abs();
	let axial = range * cos;
	let center = apex + forward.into_vector() * axial;
	if radius <= 1e-4 {
		return;
	}
	visit(scene_mesh(
		DebugShape::Circle {
			center,
			radius,
			normal: forward,
		},
		color,
	));
	for offset in [
		right.into_vector() * radius,
		-right.into_vector() * radius,
		up.into_vector() * radius,
		-up.into_vector() * radius,
	] {
		visit(segment(apex, center + offset, color));
	}
}

/// Emits a directional light's sun disk and central light-travel arrow, plus 4 parallel bundle rays on focus.
fn emit_directional_light(
	light: &DirectionalLight,
	transform: &Transform,
	focus: Focus,
	visit: &mut impl FnMut(DebugMesh),
) {
	let position = transform.position();
	let [right, up, forward] = transform.orientation().axes();
	let color = emphasize(light_debug_color(light.color(), 0.9), focus.highlighted);

	visit(scene_mesh(
		DebugShape::Circle {
			center: position,
			radius: DIRECTIONAL_DISK_RADIUS,
			normal: forward,
		},
		color,
	));
	visit(scene_mesh(
		DebugShape::Circle {
			center: position,
			radius: DIRECTIONAL_DISK_RADIUS * 0.35,
			normal: forward,
		},
		color,
	));

	let ray_length = if focus.expanded {
		DIRECTIONAL_RAY_LENGTH
	} else {
		DIRECTIONAL_ICON_RAY_LENGTH
	};
	let ray = forward.into_vector() * ray_length;
	emit_arrow(position, position + ray, right, up, DIRECTIONAL_ARROW_HEAD, color, visit);

	if !focus.expanded {
		return;
	}

	let ray_color = emphasize(light_debug_color(light.color(), 0.55), focus.highlighted);
	for offset in [
		right.into_vector() * DIRECTIONAL_DISK_RADIUS,
		-right.into_vector() * DIRECTIONAL_DISK_RADIUS,
		up.into_vector() * DIRECTIONAL_DISK_RADIUS,
		-up.into_vector() * DIRECTIONAL_DISK_RADIUS,
	] {
		let start = position + offset;
		visit(segment(start, start + ray * 0.85, ray_color));
	}
}

/// Emits a compact decal icon + `-Z` projection arrow, and expands the full oriented projection box on focus.
fn emit_decal(transform: &Transform, focus: Focus, visit: &mut impl FnMut(DebugMesh)) {
	let position = transform.position();
	let orientation = transform.orientation();
	let scale = transform.scale().into_maths();
	let half_extents = Vector::new(scale.x.abs() * 0.5, scale.y.abs() * 0.5, scale.z.abs() * 0.5);
	let [right, up, forward] = orientation.axes();
	let color = emphasize(DECAL_COLOR, focus.highlighted);

	// Compact center square facing `-Z`.
	let rx = right.into_vector() * DECAL_ICON_HALF;
	let ry = up.into_vector() * DECAL_ICON_HALF;
	let [p0, p1, p2, p3] = [position - rx - ry, position + rx - ry, position + rx + ry, position - rx + ry];
	for (a, b) in [(p0, p1), (p1, p2), (p2, p3), (p3, p0)] {
		visit(segment(a, b, color));
	}
	// Decals project along local `-Z`.
	let arrow_reach = if focus.expanded {
		half_extents.z().max(0.25)
	} else {
		0.35
	};
	emit_arrow(
		position + forward.into_vector() * (arrow_reach * 0.5),
		position - forward.into_vector() * (arrow_reach * 0.5),
		right,
		up,
		(arrow_reach * 0.25).clamp(0.06, 0.22),
		color,
		visit,
	);

	if !focus.expanded {
		return;
	}

	visit(scene_mesh(
		DebugShape::Box {
			center: position,
			half_extents,
			orientation,
		},
		emphasize(DECAL_VOLUME_COLOR, focus.highlighted),
	));
}

/// Emits a particle emitter marker sphere, base ring, and `+Z` emission direction arrow.
fn emit_particle_emitter(transform: &Transform, focus: Focus, visit: &mut impl FnMut(DebugMesh)) {
	let position = transform.position();
	let [right, up, forward] = transform.orientation().axes();
	let color = emphasize(PARTICLE_COLOR, focus.highlighted);

	visit(scene_mesh(
		DebugShape::Sphere {
			center: position,
			radius: PARTICLE_MARKER_RADIUS,
		},
		color,
	));
	let ring_radius = if focus.expanded {
		PARTICLE_MARKER_RADIUS * 3.0
	} else {
		PARTICLE_MARKER_RADIUS * 1.8
	};
	visit(scene_mesh(
		DebugShape::Circle {
			center: position,
			radius: ring_radius,
			normal: forward,
		},
		color,
	));
	let length = if focus.expanded {
		PARTICLE_EXPANDED_ARROW_LENGTH
	} else {
		PARTICLE_ARROW_LENGTH
	};
	emit_arrow(
		position,
		position + forward.into_vector() * length,
		right,
		up,
		0.15,
		color,
		visit,
	);
}

/// Emits a compact vector field marker cube, and expands the full oriented bounding volume on focus.
fn emit_vector_field(transform: &Transform, focus: Focus, visit: &mut impl FnMut(DebugMesh)) {
	let position = transform.position();
	let orientation = transform.orientation();
	let color = emphasize(FIELD_COLOR, focus.highlighted);

	visit(scene_mesh(
		DebugShape::Box {
			center: position,
			half_extents: Vector::new(FIELD_ICON_HALF, FIELD_ICON_HALF, FIELD_ICON_HALF),
			orientation,
		},
		color,
	));

	if !focus.expanded {
		return;
	}

	let scale = transform.scale().into_maths();
	visit(scene_mesh(
		DebugShape::Box {
			center: position,
			half_extents: Vector::new(scale.x.abs() * 0.5, scale.y.abs() * 0.5, scale.z.abs() * 0.5),
			orientation,
		},
		emphasize(FIELD_VOLUME_COLOR, focus.highlighted),
	));
}

/// Emits a waypoint diamond marker and `+Z` facing arrow, plus a horizontal reference ring on focus.
fn emit_waypoint(transform: &Transform, focus: Focus, visit: &mut impl FnMut(DebugMesh)) {
	let position = transform.position();
	let [right, up, forward] = transform.orientation().axes();
	let color = emphasize(WAYPOINT_COLOR, focus.highlighted);

	let r = WAYPOINT_DIAMOND_RADIUS;
	let top = position + up.into_vector() * r;
	let bottom = position - up.into_vector() * r;
	let ring = [
		position + right.into_vector() * r,
		position + forward.into_vector() * r,
		position - right.into_vector() * r,
		position - forward.into_vector() * r,
	];
	for i in 0..4 {
		let a = ring[i];
		let b = ring[(i + 1) % 4];
		visit(segment(top, a, color));
		visit(segment(bottom, a, color));
		visit(segment(a, b, color));
	}

	let arrow_len = if focus.expanded { 1.4 } else { 0.65 };
	emit_arrow(
		position,
		position + forward.into_vector() * arrow_len,
		right,
		up,
		0.14,
		color,
		visit,
	);

	if focus.expanded {
		visit(scene_mesh(
			DebugShape::Circle {
				center: position,
				radius: 0.45,
				normal: UnitVector::y_axis(),
			},
			emphasize(WAYPOINT_RING_COLOR, focus.highlighted),
		));
	}
}

/// Emits a line segment from `start` to `end` with a four-barb arrowhead at `end`.
fn emit_arrow(
	start: Point,
	end: Point,
	right: UnitVector,
	up: UnitVector,
	head_length: f32,
	color: RGBA,
	visit: &mut impl FnMut(DebugMesh),
) {
	let Ok((direction, length)) = (end - start).normalize_with_length() else {
		return;
	};
	let head = head_length.min(length * 0.4);
	let wing = head * 0.45;
	let base = end - direction.into_vector() * head;
	visit(segment(start, end, color));
	for side in [
		right.into_vector() * wing,
		-right.into_vector() * wing,
		up.into_vector() * wing,
		-up.into_vector() * wing,
	] {
		visit(segment(end, base + side, color));
	}
}

/// Brightens `color` toward white and boosts opacity when the helper is hovered or selected.
fn emphasize(color: RGBA, highlighted: bool) -> RGBA {
	if !highlighted {
		return color;
	}
	RGBA::new(
		color.r + (1.0 - color.r) * 0.45,
		color.g + (1.0 - color.g) * 0.45,
		color.b + (1.0 - color.b) * 0.45,
		(color.a + 0.35).min(1.0),
	)
}

/// Normalizes a light's authored chromaticity into a bright displayable wireframe color with `alpha`.
fn light_debug_color(color: LightColor, alpha: f32) -> RGBA {
	let fallback = RGBA::new(1.0, 0.95, 0.8, alpha);
	let Ok(rgb) = color.resolve() else {
		return fallback;
	};
	let peak = rgb.x.max(rgb.y).max(rgb.z);
	if !peak.is_finite() || peak <= 1e-6 {
		return fallback;
	}
	RGBA::new(
		(rgb.x / peak).clamp(0.0, 1.0),
		(rgb.y / peak).clamp(0.0, 1.0),
		(rgb.z / peak).clamp(0.0, 1.0),
		alpha,
	)
}

fn scene_mesh(shape: DebugShape, color: RGBA) -> DebugMesh {
	DebugMesh::new(shape, color).depth_mode(DebugDepthMode::Scene)
}

fn segment(start: Point, end: Point, color: RGBA) -> DebugMesh {
	scene_mesh(DebugShape::Segment { start, end }, color)
}

fn overlay_segment(start: Point, end: Point, color: RGBA) -> DebugMesh {
	DebugMesh::new(DebugShape::Segment { start, end }, color).depth_mode(DebugDepthMode::Ignore)
}

const DEFAULT_CAMERA_ASPECT: f32 = 16.0 / 9.0;
const CAMERA_ICON_DEPTH: f32 = 0.55;
const CAMERA_COLOR: RGBA = RGBA::new(0.2, 0.85, 1.0, 0.9);
const CAMERA_FRUSTUM_COLOR: RGBA = RGBA::new(0.2, 0.85, 1.0, 0.32);
const CAMERA_FOCUS_COLOR: RGBA = RGBA::new(0.2, 0.85, 1.0, 0.55);
const DECAL_COLOR: RGBA = RGBA::new(1.0, 0.55, 0.15, 0.85);
const DECAL_VOLUME_COLOR: RGBA = RGBA::new(1.0, 0.55, 0.15, 0.45);
const PARTICLE_COLOR: RGBA = RGBA::new(0.85, 0.35, 1.0, 0.85);
const FIELD_COLOR: RGBA = RGBA::new(0.2, 0.95, 0.7, 0.8);
const FIELD_VOLUME_COLOR: RGBA = RGBA::new(0.2, 0.95, 0.7, 0.4);
const WAYPOINT_COLOR: RGBA = RGBA::new(1.0, 0.82, 0.2, 0.9);
const WAYPOINT_RING_COLOR: RGBA = RGBA::new(1.0, 0.82, 0.2, 0.45);
const SELECTION_BOX_COLOR: RGBA = RGBA::new(1.0, 0.72, 0.18, 0.92);
const SELECTION_BRACKET_COLOR: RGBA = RGBA::new(1.0, 0.85, 0.35, 0.78);
const DEFAULT_SELECTION_HALF: f32 = 0.25;
const MIN_SELECTION_HALF: f32 = 0.02;

const POINT_LIGHT_CORE_RADIUS: f32 = 0.12;
const POINT_LIGHT_TICK_INNER: f32 = 0.16;
const POINT_LIGHT_TICK_OUTER: f32 = 0.28;
const CONE_LIGHT_APEX_RADIUS: f32 = 0.08;
const CONE_LIGHT_ICON_RANGE: f32 = 0.65;
const DIRECTIONAL_DISK_RADIUS: f32 = 0.28;
const DIRECTIONAL_ICON_RAY_LENGTH: f32 = 1.1;
const DIRECTIONAL_RAY_LENGTH: f32 = 1.8;
const DIRECTIONAL_ARROW_HEAD: f32 = 0.24;
const DECAL_ICON_HALF: f32 = 0.14;
const PARTICLE_MARKER_RADIUS: f32 = 0.10;
const PARTICLE_ARROW_LENGTH: f32 = 0.65;
const PARTICLE_EXPANDED_ARROW_LENGTH: f32 = 1.2;
const FIELD_ICON_HALF: f32 = 0.14;
const WAYPOINT_DIAMOND_RADIUS: f32 = 0.18;

#[cfg(test)]
#[expect(
	clippy::disallowed_types,
	reason = "Tests mirror DefaultInspector sharing HelperService across the inspector and renderer threads"
)]
mod tests {
	use std::f32::consts::FRAC_PI_2;
	use std::sync::Arc;

	use math::{Degrees, Orientation, Radians, Scale};
	use utils::Extent;

	use super::*;
	use crate::{
		configuration::{Configuration, ConfigurationValue},
		core::{
			Creator as _,
			messaging::{
				channel::Channel as _,
				message_bus::{MessageBus, MessageBusConfig},
			},
		},
		rendering::{PhotometricIntensity, debug::scene_manager::valid_debug_mesh},
		simulation::space::TransformationUpdate,
	};

	struct Harness {
		_bus: MessageBus,
		world: MessageScope,
		configuration: Configuration,
		transforms: ShownTransforms,
		service: Arc<HelperService>,
		store: HelperStore,
	}

	impl Harness {
		fn new() -> Self {
			let bus = MessageBus::new(MessageBusConfig::new(1 << 20)).expect("valid bus");
			let world = bus.new_scope("world");
			let configuration = Configuration::new();
			let port = configuration.register(HELPER_CONFIGURATION);
			let transforms = ShownTransforms::new(&world);
			let service = Arc::new(HelperService::default());
			let store = HelperStore::new(&world, port, Some(Arc::clone(&service)));
			Self {
				_bus: bus,
				world,
				configuration,
				transforms,
				service,
				store,
			}
		}

		fn set(&self, parameter: &str, value: bool) {
			self.configuration
				.update(format!("{HELPER_CONFIGURATION}{parameter}"), ConfigurationValue::Bool(value));
		}

		fn sync(&mut self) {
			self.transforms.adopt();
			self.transforms.resolve(crate::simulation::time::MediaTime::ZERO);
			self.store.update(&self.transforms);
		}

		fn emit(&self, sink: &Sink) -> Vec<DebugMesh> {
			let mut meshes = Vec::new();
			self.store.emit(sink, |mesh| meshes.push(mesh));
			meshes
		}
	}

	fn test_sink(active_camera: Option<Handle>) -> Sink {
		let view = View::new_perspective(
			Degrees::new(60.0),
			16.0 / 9.0,
			0.1,
			100.0,
			Point::new(0.0, 2.0, -5.0),
			UnitVector::z_axis(),
		);
		let sink = Sink::new(view, Extent::rectangle(1280, 720), 0);
		match active_camera {
			Some(camera) => sink.with_camera(camera),
			None => sink,
		}
	}

	#[test]
	fn camera_helper_shows_compact_icon_by_default_expands_on_selection_and_skips_active_camera() {
		let mut harness = Harness::new();
		let pinhole = harness
			.world
			.create(Camera::new().with_clip_planes(0.5, 25.0))
			.with(Transform::from_position(Point::new(1.0, 2.0, 3.0)))
			.handle();
		let dof_camera = harness
			.world
			.create(
				Camera::new()
					.with_clip_planes(0.5, 25.0)
					.with_f_number(2.8)
					.with_focus_distance(8.0),
			)
			.with(Transform::from_position(Point::new(-2.0, 1.0, 0.0)))
			.handle();
		harness.sync();

		// Off by default.
		assert!(harness.emit(&test_sink(None)).is_empty());

		// Compact icons only: 8 pyramid/frame + 3 up-triangle = 11 segments per camera.
		harness.set("cameras", true);
		assert!(harness.store.poll_changes());
		assert!(!harness.store.poll_changes());
		harness.sync();

		let icons_only = harness.emit(&test_sink(None));
		assert!(icons_only.iter().all(|mesh| valid_debug_mesh(*mesh)));
		assert_eq!(icons_only.len(), 22);

		// Selecting `dof_camera` wakes poll_changes and expands its 12 frustum + 4 DoF focus edges (+16 -> 38 total).
		harness.service.set(HelperOverlayState {
			active: false,
			categories: HelperSettings::default(),
			selected: Some(dof_camera),
			hovered: None,
			selection_bounds: None,
			extra_selected: Vec::new(),
		});
		assert!(harness.store.poll_changes());
		let with_selection = harness.emit(&test_sink(None));
		assert_eq!(with_selection.len(), 38);

		// When `dof_camera` is the sink's active camera, only `pinhole`'s 11-segment icon draws.
		assert_eq!(harness.emit(&test_sink(Some(dof_camera))).len(), 11);
		// When `pinhole` is active, `dof_camera`'s 27-segment expanded helper draws.
		assert_eq!(harness.emit(&test_sink(Some(pinhole))).len(), 27);
	}

	#[test]
	fn lights_expand_shadow_range_on_hover_or_extents_toggle() {
		let mut harness = Harness::new();
		let point_handle = harness
			.world
			.create(
				PointLight::new(
					LightColor::LinearSrgb([1.0, 0.25, 0.0]),
					PhotometricIntensity::LuminousIntensity {
						candela: 200.0,
						reference_distance_m: 1.0,
					},
				)
				.unwrap()
				.with_shadow_far(12.0),
			)
			.with(Transform::from_position(Point::new(3.0, 4.0, 5.0)))
			.handle();

		let wide_cone_handle = harness
			.world
			.create(
				ConeLight::new(
					LightColor::LinearSrgb([0.0, 0.5, 1.0]),
					PhotometricIntensity::LuminousIntensity {
						candela: 150.0,
						reference_distance_m: 1.0,
					},
					Radians::new(0.4),
					Radians::new(FRAC_PI_2 + 0.2),
				)
				.unwrap()
				.with_shadow_far(9.0),
			)
			.with(Transform::from_position(Point::new(-3.0, 2.0, 1.0)))
			.handle();

		let directional_handle = harness
			.world
			.create(
				DirectionalLight::new(
					LightColor::Kelvin(5500.0),
					PhotometricIntensity::Illuminance {
						lux: 50_000.0,
						measurement_distance_m: 1.0,
					},
				)
				.unwrap(),
			)
			.with(Transform::new(
				Point::new(0.0, 10.0, 0.0),
				Scale::identity(),
				Orientation::from(-UnitVector::y_axis()),
			))
			.handle();

		let sink = test_sink(None);
		harness.set("point-lights", true);
		harness.sync();

		// Compact icon has no 12 m shadow sphere yet.
		let compact = harness.emit(&sink);
		assert!(compact.iter().all(|mesh| valid_debug_mesh(*mesh)));
		assert!(!compact.iter().any(|mesh| matches!(
			mesh.shape(),
			DebugShape::Sphere { radius, .. } if (radius - 12.0).abs() < 1e-4
		)));

		// Hovering expands the 12 m shadow sphere.
		harness.service.set(HelperOverlayState {
			active: false,
			categories: HelperSettings::default(),
			selected: None,
			hovered: Some(point_handle),
			selection_bounds: None,
			extra_selected: Vec::new(),
		});
		harness.sync();
		let hovered = harness.emit(&sink);
		assert!(hovered.iter().any(|mesh| matches!(
			mesh.shape(),
			DebugShape::Sphere { center, radius }
				if center == Point::new(3.0, 4.0, 5.0) && (radius - 12.0).abs() < 1e-4
		)));

		// Global `extents` expands cone and directional lights too.
		harness.set("lights", true);
		harness.set("extents", true);
		harness.sync();
		let all_expanded = harness.emit(&sink);
		assert!(all_expanded.iter().all(|mesh| valid_debug_mesh(*mesh)));
		assert!(all_expanded.len() > hovered.len());

		// Deleting all lights clears emitted meshes cleanly.
		let deletions = harness.world.channel::<DeleteMessage>();
		for handle in [point_handle, wide_cone_handle, directional_handle] {
			deletions.send(DeleteMessage::new(handle));
		}
		harness.sync();
		assert!(harness.emit(&sink).is_empty());
	}

	#[test]
	fn overlay_enables_editor_helpers_including_waypoints_and_follows_transforms() {
		let mut harness = Harness::new();
		let decal = harness
			.world
			.create(Decal::new("decals/scorch.bema"))
			.with(Transform::new(
				Point::new(1.0, 0.0, 0.0),
				Scale::new(2.0, 4.0, 0.5),
				Orientation::identity(),
			))
			.handle();
		let _emitter = harness
			.world
			.create(ParticleEmitter::new("particles/sparks.particles"))
			.with(Transform::from_position(Point::new(0.0, 3.0, 0.0)))
			.handle();
		let field = harness
			.world
			.create(VectorField::new("wind", Extent::cube(8, 8, 8)))
			.with(Transform::new(
				Point::new(-2.0, 1.0, 4.0),
				Scale::new(6.0, 2.0, 8.0),
				Orientation::identity(),
			))
			.handle();
		let _waypoint = harness
			.world
			.create(Waypoint {})
			.with(Transform::from_position(Point::new(4.0, 1.0, -2.0)))
			.handle();

		// Activate editor overlay with default categories and `field` selected.
		harness.service.set(HelperOverlayState {
			active: true,
			categories: HelperSettings::editor_defaults(),
			selected: Some(field),
			hovered: Some(decal),
			selection_bounds: None,
			extra_selected: Vec::new(),
		});
		harness.sync();

		let sink = test_sink(None);
		let meshes = harness.emit(&sink);
		assert!(meshes.iter().all(|mesh| valid_debug_mesh(*mesh)));
		// Selected field expands to its full scale/2 volume box.
		assert!(meshes.iter().any(|mesh| matches!(
			mesh.shape(),
			DebugShape::Box { center, half_extents, .. }
				if center == Point::new(-2.0, 1.0, 4.0) && half_extents == Vector::new(3.0, 1.0, 4.0)
		)));

		// Moving the hovered decal updates its expanded box on the next sync.
		harness
			.world
			.channel::<TransformationUpdate>()
			.send(TransformationUpdate::new(
				decal,
				Transform::new(Point::new(5.0, 6.0, 7.0), Scale::new(2.0, 4.0, 0.5), Orientation::identity()),
			));
		harness.sync();
		let moved = harness.emit(&sink);
		assert!(moved.iter().any(|mesh| matches!(
			mesh.shape(),
			DebugShape::Box { center, .. } if center == Point::new(5.0, 6.0, 7.0)
		)));

		// Deactivating the overlay hides editor helpers when no `render.helpers.*` config is set.
		harness.service.set(HelperOverlayState::default());
		harness.sync();
		assert!(harness.emit(&sink).is_empty());
	}

	#[test]
	fn visual_selection_draws_oriented_box_and_corner_brackets_for_non_helper_entities() {
		let mut harness = Harness::new();
		let crate_handle = Handle::new();
		harness
			.world
			.channel::<TransformationUpdate>()
			.send(TransformationUpdate::new(
				crate_handle,
				Transform::new(
					Point::new(2.0, 1.0, 0.0),
					Scale::new(2.0, 1.0, 3.0),
					Orientation::identity(),
				),
			));

		// Even with intangible helpers toggled off, selecting a mesh entity draws its oriented selection box + 24 brackets.
		harness.service.set(HelperOverlayState {
			active: false,
			categories: HelperSettings::default(),
			selected: Some(crate_handle),
			hovered: None,
			selection_bounds: Some(SelectionBounds {
				center: [0.0, 0.5, 0.0],
				half_extents: [0.5, 0.5, 0.5],
			}),
			extra_selected: Vec::new(),
		});
		harness.sync();

		let sink = test_sink(None);
		let emitted = harness.emit(&sink);
		assert!(emitted.iter().all(|mesh| valid_debug_mesh(*mesh)));
		// 1 depth-tested oriented wireframe box + 24 overlay corner bracket segments (8 corners × 3 axes).
		assert_eq!(emitted.len(), 25);
		assert!(emitted.iter().any(|mesh| matches!(
			mesh.shape(),
			DebugShape::Box { center, half_extents, .. }
				if center == Point::new(2.0, 1.5, 0.0) && half_extents == Vector::new(1.0, 0.5, 1.5)
		)));
		assert_eq!(
			emitted
				.iter()
				.filter(|mesh| mesh.selected_depth_mode() == DebugDepthMode::Ignore)
				.count(),
			24
		);

		// Clearing selection removes the visual selection cage completely.
		harness.service.set(HelperOverlayState::default());
		harness.sync();
		assert!(harness.emit(&sink).is_empty());
	}

	#[test]
	fn multi_selection_draws_selection_cages_for_every_selected_entity() {
		let mut harness = Harness::new();
		let first = Handle::new();
		let second = Handle::new();
		let channel = harness.world.channel::<TransformationUpdate>();
		channel.send(TransformationUpdate::new(
			first,
			Transform::from_position(Point::new(-2.0, 0.0, 0.0)),
		));
		channel.send(TransformationUpdate::new(
			second,
			Transform::from_position(Point::new(2.0, 0.0, 0.0)),
		));

		harness.service.set(HelperOverlayState {
			active: false,
			categories: HelperSettings::default(),
			selected: Some(first),
			hovered: None,
			selection_bounds: None,
			extra_selected: vec![(second, None)],
		});
		harness.sync();

		let emitted = harness.emit(&test_sink(None));
		// Two selected entities => 2 × 25 wireframe primitives.
		assert_eq!(emitted.len(), 50);
	}
}
