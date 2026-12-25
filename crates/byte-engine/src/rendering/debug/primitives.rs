//! Retained tracking and wireframe geometry expansion for renderer primitives (cameras, lights, decals, particle
//! emitters, and vector fields) controlled by the `render.debug.primitives.*` configuration port.

use math::{Point, UnitVector, Vector, direction_from_orientation};
use utils::RGBA;
use utils::hash::HashMap;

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
	rendering::{
		Camera, ConeLight, Configured, DebugDepthMode, DebugMesh, DebugShape, Decal, DirectionalLight, Emissive as _,
		LightColor, ParticleEmitter, PointLight, ShownTransforms, Sink, VectorField, field_setting,
		pipelines::visibility::shadows::shadow_selection::resolve_shadow_range,
		targets::view::View,
	},
	simulation::space::{Orientable as _, Positionable as _, Transform},
};

/// Configuration prefix for toggling renderer primitive debug wireframes at startup or runtime.
pub(crate) const PRIMITIVE_DEBUG_CONFIGURATION: &str = "render.debug.primitives.";

/// Runtime toggles selecting which renderer primitives [`DebugMeshRenderPass`](super::DebugMeshRenderPass) draws.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PrimitiveDebugSettings {
	/// Draws every renderer primitive category below.
	pub all: bool,
	/// Draws camera bodies, frustums, and depth-of-field focus planes (excluding the active sink camera).
	pub cameras: bool,
	/// Draws every light category (`point_lights`, `cone_lights`, and `directional_lights`).
	pub lights: bool,
	/// Draws point light cores and exposure-scaled shadow/influence spheres.
	pub point_lights: bool,
	/// Draws cone light apexes, forward axes, and inner/outer cones.
	pub cone_lights: bool,
	/// Draws directional light sun disks and parallel light-travel arrows.
	pub directional_lights: bool,
	/// Draws decal projection volumes and `-Z` projection direction arrows.
	pub decals: bool,
	/// Draws particle emitter markers and `+Z` emission direction arrows.
	pub particles: bool,
	/// Draws vector field bounding volumes.
	pub fields: bool,
}

impl PrimitiveDebugSettings {
	/// Declarative runtime settings exposed under [`PRIMITIVE_DEBUG_CONFIGURATION`].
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
	];

	/// Returns whether any primitive debug category is currently enabled.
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
	}

	const fn show_cameras(self) -> bool {
		self.all || self.cameras
	}

	const fn show_point_lights(self) -> bool {
		self.all || self.lights || self.point_lights
	}

	const fn show_cone_lights(self) -> bool {
		self.all || self.lights || self.cone_lights
	}

	const fn show_directional_lights(self) -> bool {
		self.all || self.lights || self.directional_lights
	}

	const fn show_decals(self) -> bool {
		self.all || self.decals
	}

	const fn show_particles(self) -> bool {
		self.all || self.particles
	}

	const fn show_fields(self) -> bool {
		self.all || self.fields
	}
}

/// One live renderer primitive entry paired with its latest resolved world transform.
struct Tracked<T> {
	data: T,
	transform: Transform,
}

/// Pairs one primitive factory listener with its live retained entries.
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

	fn adopt(&mut self, transforms: &ShownTransforms, map: impl Fn(M) -> T) {
		while let Some(message) = self.listener.read() {
			let handle = message.handle();
			let data = map(message.into_data());
			let transform = transforms.get(handle).cloned().unwrap_or_default();
			self.entries.insert(handle, Tracked { data, transform });
		}
	}

	fn remove(&mut self, handle: Handle) {
		self.entries.remove(&handle);
	}

	fn sync_transforms(&mut self, transforms: &ShownTransforms) {
		for (&handle, entry) in &mut self.entries {
			if let Some(transform) = transforms.get(handle) {
				entry.transform = transform.clone();
			}
		}
	}
}

/// Tracks world renderer primitives and their resolved [`ShownTransforms`] so [`DebugMeshRenderPass`](super::DebugMeshRenderPass)
/// can emit per-sink debug wireframes without duplicating scene mesh transform tables or world message traffic.
pub(crate) struct PrimitiveDebugStore {
	configuration: Configured<PrimitiveDebugSettings>,
	delete_listener: DefaultListener<DeleteMessage>,
	cameras: TrackedSet<Camera>,
	point_lights: TrackedSet<PointLight>,
	cone_lights: TrackedSet<ConeLight>,
	directional_lights: TrackedSet<DirectionalLight>,
	decals: TrackedSet<Decal, ()>,
	particles: TrackedSet<ParticleEmitter, ()>,
	fields: TrackedSet<VectorField, ()>,
}

impl PrimitiveDebugStore {
	/// Subscribes to world renderer primitive lifecycles and declares [`PRIMITIVE_DEBUG_CONFIGURATION`] parameters.
	pub(crate) fn new(world: &MessageScope, port: ConfigurationPort) -> Self {
		Self {
			configuration: Configured::new(port, PrimitiveDebugSettings::SETTINGS, PrimitiveDebugSettings::default()),
			delete_listener: world.channel::<DeleteMessage>().listener(),
			cameras: TrackedSet::new(world),
			point_lights: TrackedSet::new(world),
			cone_lights: TrackedSet::new(world),
			directional_lights: TrackedSet::new(world),
			decals: TrackedSet::new(world),
			particles: TrackedSet::new(world),
			fields: TrackedSet::new(world),
		}
	}

	/// Drains configuration updates and reports whether any setting changed, waking render-on-demand applications.
	pub(crate) fn poll_configuration(&mut self) -> bool {
		let before = self.configuration.settings();
		self.configuration.drain();
		self.configuration.settings() != before
	}

	/// Adopts primitive creations, updates, deletions, and resolved world transforms for the current frame.
	pub(crate) fn update(&mut self, transforms: &ShownTransforms) {
		self.configuration.drain();

		self.cameras.adopt(transforms, |v| v);
		self.point_lights.adopt(transforms, |v| v);
		self.cone_lights.adopt(transforms, |v| v);
		self.directional_lights.adopt(transforms, |v| v);
		self.decals.adopt(transforms, |_| ());
		self.particles.adopt(transforms, |_| ());
		self.fields.adopt(transforms, |_| ());

		while let Some(deletion) = self.delete_listener.read() {
			let handle = deletion.into_handle();
			self.cameras.remove(handle);
			self.point_lights.remove(handle);
			self.cone_lights.remove(handle);
			self.directional_lights.remove(handle);
			self.decals.remove(handle);
			self.particles.remove(handle);
			self.fields.remove(handle);
		}

		let settings = self.configuration.settings();
		if settings.show_cameras() {
			self.cameras.sync_transforms(transforms);
		}
		if settings.show_point_lights() {
			self.point_lights.sync_transforms(transforms);
		}
		if settings.show_cone_lights() {
			self.cone_lights.sync_transforms(transforms);
		}
		if settings.show_directional_lights() {
			self.directional_lights.sync_transforms(transforms);
		}
		if settings.show_decals() {
			self.decals.sync_transforms(transforms);
		}
		if settings.show_particles() {
			self.particles.sync_transforms(transforms);
		}
		if settings.show_fields() {
			self.fields.sync_transforms(transforms);
		}
	}

	/// Emits wireframe [`DebugMesh`]es for every enabled renderer primitive visible to `sink`.
	pub(crate) fn emit(&self, sink: &Sink, mut visit: impl FnMut(DebugMesh)) {
		let settings = self.configuration.settings();
		if !settings.any_enabled() {
			return;
		}
		let active_camera = sink.camera();
		let aspect = sink.view().aspect_ratio();
		let aspect = if aspect.is_finite() && aspect > 0.0 {
			aspect
		} else {
			DEFAULT_CAMERA_ASPECT
		};
		let exposure_scale = sink.exposure_scale();

		if settings.show_cameras() {
			for (&handle, entry) in &self.cameras.entries {
				// Never draw the camera currently rendering this sink right across its own lens.
				if active_camera == Some(handle) {
					continue;
				}
				emit_camera(&entry.data, &entry.transform, aspect, &mut visit);
			}
		}

		if settings.show_point_lights() {
			for entry in self.point_lights.entries.values() {
				emit_point_light(&entry.data, &entry.transform, exposure_scale, &mut visit);
			}
		}

		if settings.show_cone_lights() {
			for entry in self.cone_lights.entries.values() {
				emit_cone_light(&entry.data, &entry.transform, exposure_scale, &mut visit);
			}
		}

		if settings.show_directional_lights() {
			for entry in self.directional_lights.entries.values() {
				emit_directional_light(&entry.data, &entry.transform, &mut visit);
			}
		}

		if settings.show_decals() {
			for entry in self.decals.entries.values() {
				emit_decal(&entry.transform, &mut visit);
			}
		}

		if settings.show_particles() {
			for entry in self.particles.entries.values() {
				emit_particle_emitter(&entry.transform, &mut visit);
			}
		}

		if settings.show_fields() {
			for entry in self.fields.entries.values() {
				emit_vector_field(&entry.transform, &mut visit);
			}
		}
	}
}

/// Emits a camera pyramid icon with top up-indicator, subtle clip frustum, and optional depth-of-field focus plane.
///
/// Every edge derives directly from the perspective [`View`] that the renderer builds for `camera`, so the icon,
/// up-triangle, frustum, and focus plane always share the exact rendered basis.
fn emit_camera(camera: &Camera, transform: &Transform, aspect: f32, visit: &mut impl FnMut(DebugMesh)) {
	let position = transform.position();
	let forward = direction_from_orientation(transform.orientation());
	let near = camera.near();
	let far = camera.far();

	// Perspective frustum matching `make_perspective_view_from_camera`.
	let view = View::new_perspective(camera.vertical_fov(), aspect, near, far, position, forward);
	let corners = view.get_frustum_corners();
	// `get_frustum_corners` bit layout: bit 0 = x (-1/+1), bit 1 = y (-1/+1), bit 2 = z (0=far, 1=near in reverse-Z).
	// Scale the 4 near-plane corners along their rays from `position` to build any cross-section at `distance`.
	let plane_at = |distance: f32| {
		let ratio = distance / near;
		[4, 5, 7, 6].map(|index| position + (corners[index] - position) * ratio)
	};

	// Bright, compact Blender/Unreal-style camera pyramid + top-edge up triangle.
	let icon_depth = CAMERA_ICON_DEPTH.clamp(near, far);
	let [bl, br, tr, tl] = plane_at(icon_depth);
	for corner in [bl, br, tr, tl] {
		visit(segment(position, corner, CAMERA_COLOR));
	}
	for (a, b) in [(bl, br), (br, tr), (tr, tl), (tl, bl)] {
		visit(segment(a, b, CAMERA_COLOR));
	}
	let across = tr - tl;
	let up = tl - bl;
	let tri_left = tl + across * 0.25 + up * 0.08;
	let tri_right = tl + across * 0.75 + up * 0.08;
	let tri_tip = tl + across * 0.5 + up * 0.42;
	visit(segment(tri_left, tri_right, CAMERA_COLOR));
	visit(segment(tri_left, tri_tip, CAMERA_COLOR));
	visit(segment(tri_right, tri_tip, CAMERA_COLOR));

	// Subtle full clip frustum (near rectangle, far rectangle, and the four edges joining them).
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
		visit(segment(corners[a], corners[b], CAMERA_FRUSTUM_COLOR));
	}

	// Depth-of-field focus plane when the lens aperture is finite and inside the clip range.
	let focus = camera.focus_distance();
	if camera.f_number().is_finite() && focus > near && focus < far {
		let [f0, f1, f2, f3] = plane_at(focus);
		for (a, b) in [(f0, f1), (f1, f2), (f2, f3), (f3, f0)] {
			visit(segment(a, b, CAMERA_FOCUS_COLOR));
		}
	}
}

/// Emits a point light's core bulb, omnidirectional axis ticks, and exposure-scaled shadow/influence sphere.
fn emit_point_light(
	light: &PointLight,
	transform: &Transform,
	exposure_scale: f32,
	visit: &mut impl FnMut(DebugMesh),
) {
	let position = transform.position();
	let core_color = light_debug_color(light.color(), 0.95);
	let range_color = light_debug_color(light.color(), 0.35);

	// Bright core marker and 6 short omnidirectional rays.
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

/// Emits a cone light's apex, forward axis, outer falloff cone, and optional inner full-intensity cone.
fn emit_cone_light(
	light: &ConeLight,
	transform: &Transform,
	exposure_scale: f32,
	visit: &mut impl FnMut(DebugMesh),
) {
	let position = transform.position();
	let orientation = transform.orientation();
	let [right, up, forward] = orientation.axes();
	let outer_color = light_debug_color(light.color(), 0.9);
	let inner_color = light_debug_color(light.color(), 0.5);
	let axis_color = light_debug_color(light.color(), 0.4);

	visit(scene_mesh(
		DebugShape::Sphere {
			center: position,
			radius: CONE_LIGHT_APEX_RADIUS,
		},
		outer_color,
	));

	let (_, far) = resolve_shadow_range(light.emission(), exposure_scale, 1.0);
	if !far.is_finite() || far <= 0.0 {
		return;
	}

	// Forward axis line to the cone tip/far distance.
	visit(segment(position, position + forward.into_vector() * far, axis_color));

	let (inner, outer) = light.angles();
	emit_cone_shell(position, right, up, forward, far, outer.value(), outer_color, visit);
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

/// Emits a directional light's sun disk and parallel light-travel arrows pointing along local `+Z`.
fn emit_directional_light(light: &DirectionalLight, transform: &Transform, visit: &mut impl FnMut(DebugMesh)) {
	let position = transform.position();
	let [right, up, forward] = transform.orientation().axes();
	let color = light_debug_color(light.color(), 0.95);
	let ray_color = light_debug_color(light.color(), 0.7);

	// Sun disk rings perpendicular to the light direction.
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

	// Central ray with arrowhead plus four surrounding parallel light rays.
	let ray = forward.into_vector() * DIRECTIONAL_RAY_LENGTH;
	emit_arrow(position, position + ray, right, up, DIRECTIONAL_ARROW_HEAD, color, visit);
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

/// Emits a decal's oriented projection box (`scale` = box size) and a `-Z` projection direction arrow.
fn emit_decal(transform: &Transform, visit: &mut impl FnMut(DebugMesh)) {
	let position = transform.position();
	let orientation = transform.orientation();
	let scale = transform.scale().into_maths();
	let half_extents = Vector::new(scale.x.abs() * 0.5, scale.y.abs() * 0.5, scale.z.abs() * 0.5);
	let [right, up, forward] = orientation.axes();

	visit(scene_mesh(
		DebugShape::Box {
			center: position,
			half_extents,
			orientation,
		},
		DECAL_COLOR,
	));

	// Decals project along local `-Z`.
	let start = position + forward.into_vector() * (half_extents.z() * 0.5);
	let end = position - forward.into_vector() * (half_extents.z() * 0.5);
	let head = (half_extents.z() * 0.25).clamp(0.05, 0.25);
	emit_arrow(start, end, right, up, head, DECAL_COLOR, visit);
}

/// Emits a particle emitter marker sphere, base ring, and `+Z` emission direction arrow.
fn emit_particle_emitter(transform: &Transform, visit: &mut impl FnMut(DebugMesh)) {
	let position = transform.position();
	let [right, up, forward] = transform.orientation().axes();

	visit(scene_mesh(
		DebugShape::Sphere {
			center: position,
			radius: PARTICLE_MARKER_RADIUS,
		},
		PARTICLE_COLOR,
	));
	visit(scene_mesh(
		DebugShape::Circle {
			center: position,
			radius: PARTICLE_MARKER_RADIUS * 2.0,
			normal: forward,
		},
		PARTICLE_COLOR,
	));
	emit_arrow(
		position,
		position + forward.into_vector() * PARTICLE_ARROW_LENGTH,
		right,
		up,
		0.15,
		PARTICLE_COLOR,
		visit,
	);
}

/// Emits a vector field's oriented bounding volume (`scale` = box size).
fn emit_vector_field(transform: &Transform, visit: &mut impl FnMut(DebugMesh)) {
	let scale = transform.scale().into_maths();
	visit(scene_mesh(
		DebugShape::Box {
			center: transform.position(),
			half_extents: Vector::new(scale.x.abs() * 0.5, scale.y.abs() * 0.5, scale.z.abs() * 0.5),
			orientation: transform.orientation(),
		},
		FIELD_COLOR,
	));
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

const DEFAULT_CAMERA_ASPECT: f32 = 16.0 / 9.0;
const CAMERA_ICON_DEPTH: f32 = 0.55;
const CAMERA_COLOR: RGBA = RGBA::new(0.2, 0.85, 1.0, 0.95);
const CAMERA_FRUSTUM_COLOR: RGBA = RGBA::new(0.2, 0.85, 1.0, 0.28);
const CAMERA_FOCUS_COLOR: RGBA = RGBA::new(0.2, 0.85, 1.0, 0.55);
const DECAL_COLOR: RGBA = RGBA::new(1.0, 0.55, 0.15, 0.85);
const PARTICLE_COLOR: RGBA = RGBA::new(0.85, 0.35, 1.0, 0.9);
const FIELD_COLOR: RGBA = RGBA::new(0.2, 0.95, 0.7, 0.75);

const POINT_LIGHT_CORE_RADIUS: f32 = 0.12;
const POINT_LIGHT_TICK_INNER: f32 = 0.16;
const POINT_LIGHT_TICK_OUTER: f32 = 0.28;
const CONE_LIGHT_APEX_RADIUS: f32 = 0.09;
const DIRECTIONAL_DISK_RADIUS: f32 = 0.35;
const DIRECTIONAL_RAY_LENGTH: f32 = 1.8;
const DIRECTIONAL_ARROW_HEAD: f32 = 0.28;
const PARTICLE_MARKER_RADIUS: f32 = 0.12;
const PARTICLE_ARROW_LENGTH: f32 = 0.8;

#[cfg(test)]
mod tests {
	use std::f32::consts::FRAC_PI_2;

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
		store: PrimitiveDebugStore,
	}

	impl Harness {
		fn new() -> Self {
			let bus = MessageBus::new(MessageBusConfig::new(1 << 20)).expect("valid bus");
			let world = bus.new_scope("world");
			let configuration = Configuration::new();
			let port = configuration.register(PRIMITIVE_DEBUG_CONFIGURATION);
			let transforms = ShownTransforms::new(&world);
			let store = PrimitiveDebugStore::new(&world, port);
			Self {
				_bus: bus,
				world,
				configuration,
				transforms,
				store,
			}
		}

		fn set(&self, parameter: &str, value: bool) {
			self.configuration
				.update(format!("{PRIMITIVE_DEBUG_CONFIGURATION}{parameter}"), ConfigurationValue::Bool(value));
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
	fn camera_debug_draws_frustum_optional_focus_plane_and_skips_active_sink_camera() {
		let mut harness = Harness::new();
		let pinhole = harness
			.world
			.create(Camera::new().with_clip_planes(0.5, 25.0))
			.with(Transform::from_position(Point::new(1.0, 2.0, 3.0)))
			.handle();
		let dof_camera = harness
			.world
			.create(Camera::new().with_clip_planes(0.5, 25.0).with_f_number(2.8).with_focus_distance(8.0))
			.with(Transform::from_position(Point::new(-2.0, 1.0, 0.0)))
			.handle();
		harness.sync();

		// Off by default.
		assert!(harness.emit(&test_sink(None)).is_empty());

		// Toggling cameras wakes render-on-demand.
		harness.set("cameras", true);
		assert!(harness.store.poll_configuration());
		assert!(!harness.store.poll_configuration());
		harness.sync();

		let both = harness.emit(&test_sink(None));
		assert!(both.iter().all(|mesh| valid_debug_mesh(*mesh)));
		// Pinhole: 8 icon pyramid/frame + 3 up-triangle + 12 frustum = 23 segments.
		// DoF camera: 23 + 4 focus-plane segments = 27 segments. Total = 50.
		assert_eq!(both.len(), 50);

		// When `dof_camera` is the sink's active camera, only `pinhole` (23 meshes) is drawn.
		let without_active = harness.emit(&test_sink(Some(dof_camera)));
		assert_eq!(without_active.len(), 23);

		// When `pinhole` is the sink's active camera, only `dof_camera` (27 meshes) is drawn.
		let only_dof = harness.emit(&test_sink(Some(pinhole)));
		assert_eq!(only_dof.len(), 27);
	}

	#[test]
	fn lights_debug_draws_point_cone_and_directional_lights_with_color_and_range() {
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

		// Point lights only.
		harness.set("point-lights", true);
		harness.sync();
		let point_meshes = harness.emit(&sink);
		assert!(point_meshes.iter().all(|mesh| valid_debug_mesh(*mesh)));
		assert!(point_meshes.iter().any(|mesh| matches!(
			mesh.shape(),
			DebugShape::Sphere { center, radius }
				if center == Point::new(3.0, 4.0, 5.0) && (radius - 12.0).abs() < 1e-4
		)));
		assert!((point_meshes[0].color().r - 1.0).abs() < 1e-4 && (point_meshes[0].color().g - 0.25).abs() < 1e-4);

		// Cone lights only (even wide cone > 90° emits inner + outer circles + rays).
		harness.set("point-lights", false);
		harness.set("cone-lights", true);
		harness.sync();
		let cone_meshes = harness.emit(&sink);
		assert!(cone_meshes.iter().all(|mesh| valid_debug_mesh(*mesh)));
		let circles = cone_meshes
			.iter()
			.filter(|mesh| matches!(mesh.shape(), DebugShape::Circle { .. }))
			.count();
		assert_eq!(circles, 2, "inner and outer cone rings");

		// Directional lights only (2 disk circles + central arrow with 4 barbs + 4 parallel rays = 11).
		harness.set("cone-lights", false);
		harness.set("directional-lights", true);
		harness.sync();
		let dir_meshes = harness.emit(&sink);
		assert!(dir_meshes.iter().all(|mesh| valid_debug_mesh(*mesh)));
		assert_eq!(dir_meshes.len(), 11);

		// Master `lights` toggle shows all three light categories at once.
		harness.set("directional-lights", false);
		harness.set("lights", true);
		harness.sync();
		let all_lights = harness.emit(&sink);
		assert_eq!(all_lights.len(), point_meshes.len() + cone_meshes.len() + dir_meshes.len());

		// Deleting all lights clears emitted meshes cleanly.
		let deletions = harness.world.channel::<DeleteMessage>();
		for handle in [point_handle, wide_cone_handle, directional_handle] {
			deletions.send(DeleteMessage::new(handle));
		}
		harness.sync();
		assert!(harness.emit(&sink).is_empty());
	}

	#[test]
	fn decals_particles_fields_follow_transforms_and_master_all_toggle() {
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
		let _field = harness
			.world
			.create(VectorField::new("wind", Extent::cube(8, 8, 8)))
			.with(Transform::new(
				Point::new(-2.0, 1.0, 4.0),
				Scale::new(6.0, 2.0, 8.0),
				Orientation::identity(),
			))
			.handle();

		harness.set("all", true);
		harness.sync();

		let sink = test_sink(None);
		let meshes = harness.emit(&sink);
		assert!(meshes.iter().all(|mesh| valid_debug_mesh(*mesh)));
		assert!(meshes.iter().any(|mesh| matches!(
			mesh.shape(),
			DebugShape::Box { center, half_extents, .. }
				if center == Point::new(-2.0, 1.0, 4.0) && half_extents == Vector::new(3.0, 1.0, 4.0)
		)));

		// Moving the decal updates its debug box immediately on the next sync.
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
	}
}
