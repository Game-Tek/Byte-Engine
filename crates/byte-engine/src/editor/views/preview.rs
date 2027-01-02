//! The stage the editor's previews draw on: a scene of its own, apart from the game's world, where each preview is a
//! subject, such as a mesh or a sphere wearing a material, which a drag turns as an arcball, seen by a camera that a
//! scroll moves closer.
//!
//! [`Stage::install`] creates the scene and its visibility pipeline while the game sets up. A resource window that
//! previews something opens a slot with [`Stage::open`], shows [`Stage::image`] in its main panel, turns and zooms it
//! with [`Stage::steer`], and frees the slot with [`Stage::close`] when it closes. Render images are never freed, so a
//! closed slot is kept, shrunk to a pixel, for the next preview. See
//! [render images](/docs/reference/rendering#render-images).

use utils::Extent;

use crate::application::graphics::GraphicsApplication;
use crate::configuration::constants::up;
use crate::core::Creator as _;
use crate::core::factory::CreateMessage;
use crate::core::handle::Handle;
use crate::core::messaging::channel::{Channel as _, DefaultChannel};
use crate::core::messaging::listener::{DefaultListener, Listener as _};
use crate::core::messaging::message::DeleteMessage;
use crate::core::messaging::message_bus::MessageScope;
use crate::editor::interaction::fly::{FRAMING, heading};
use crate::gameplay::level::Placement;
use crate::inspector::Spawned;
use crate::math::{Orientation, Point, Scale, UnitVector, Vector, orientation_from_direction};
use crate::rendering::mesh::generator::SphereMeshGenerator;
use crate::rendering::{
	Camera, DirectionalLight, LightColor, PhotometricIntensity, RenderImage, RenderImageReady, RenderableMesh, SceneId,
	ScreenSceneHit, ScreenSceneQuery, SetRenderImageExtent,
};
use crate::simulation::space::Transform;
use crate::simulation::space::transform::TransformationUpdate;

/// How far apart slots stand, in meters, so no preview's camera reaches another's subject.
const SPACING: f32 = 10_000.0;
/// The farthest a level's camera sees, in meters, short of the next slot.
const LEVEL_FAR: f32 = 2_000.0;
/// The radius of the sphere a material is shown on, in meters.
const SPHERE_RADIUS: f32 = 0.5;
/// The nearest a camera can come to the box that holds its subject, in radii of the subject, which keeps it out of it.
const NEAREST: f32 = 0.03;
/// The farthest a camera can go from its subject's center, in radii of the subject. It shows an impostor with the default
/// `switch_size` take over on its own.
const FARTHEST: f32 = 40.0;
/// How much one scroll step moves the camera closer, as a share of its distance from the box that holds its subject.
const ZOOM_STEP: f32 = 0.9;
/// The heading a preview's camera looks along: from in front of the subject, a little to the side and above it, as a
/// turn about the vertical from +Z toward +X and a tilt above the horizon, in radians.
const VIEW: [f32; 2] = [std::f32::consts::PI + 0.6, -0.35];
/// How brightly the stage's sun lights it, in lux: a bright overcast day.
const SUN_ILLUMINANCE: f32 = 20_000.0;

/// The exposure, in stops, that shows a surface the stage's sun lights at mid-gray: the incident-light meter equation,
/// EV100 = log2(E·S/C) with ISO S = 100 and calibration constant C = 250, turned into stops as
/// [`Camera::set_exposure`] says.
fn stage_exposure() -> f32 {
	let ev100 = (SUN_ILLUMINANCE * 100.0 / 250.0).log2();
	-(ev100 + 1.2f32.log2())
}

/// The `Subject` enum is what a preview shows, so a resource window can ask for its own.
pub(crate) enum Subject<'a> {
	/// A sphere drawn with the material resource this names, such as a variant's `.bema` file.
	Material(&'a str),
	/// The stored mesh this names, with the box that holds it in its own coordinates.
	Mesh(&'a str, crate::math::AABB<resource_management::resources::ModelSpace>),
}

/// The point on Shoemake's arcball under a pointer at `point`, in coordinates where the ball's center is the origin,
/// its radius 1, +x right, and +y up: on the ball's front half inside it, and on its rim outside it, as `[x, y, z]`
/// with +z toward the viewer.
fn ball_point([x, y]: [f32; 2]) -> [f32; 3] {
	let squared = x * x + y * y;
	if squared <= 1.0 {
		[x, y, (1.0 - squared).sqrt()]
	} else {
		let length = squared.sqrt();
		[x / length, y / length, 0.0]
	}
}

/// The `Framing` struct is how a preview shows its subject: the subject's turn, which a drag sets as an arcball, the
/// distance of the camera that looks at it, which a scroll sets, and the point of it the camera looks at, which a pan
/// moves.
///
/// While the subject fits between the drawers, it turns about a point as far off as its center. Once it's too wide for
/// that, the user looks at a detail of it, so it turns about the surface in the middle of the view instead.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Framing {
	/// The point the camera looks at, where the subject's focus stays as it turns.
	target: Point,
	/// The subject's center in its own coordinates.
	center: Vector,
	/// The point the subject turns about, from its center, in its own coordinates.
	focus: Vector,
	/// The radius of a sphere that holds the subject, in meters, which sets how close the camera can come.
	radius: f32,
	/// The half extents of the box that holds the subject, in its own coordinates, which turns with it.
	half_extents: Vector,
	/// How far ahead of the camera the subject's center is, in meters. Only this sets how wide the subject shows, so a
	/// pan never moves the drawers.
	distance: f32,
	/// How the subject is turned.
	spin: Orientation,
	/// How far right of the picture's middle the subject shows, in pixels, and the picture's height in pixels, which
	/// sets how far the camera moves sideways to show it there.
	offset: f32,
	height: f32,
	/// How wide the room between the drawers is while they show, in pixels.
	room: f32,
}

impl Framing {
	/// Frames a subject whose center, `center` in its own coordinates, stands at `target`, held by a sphere of `radius`
	/// and by a box of `half_extents` around its center.
	pub(crate) fn new(target: Point, center: Vector, radius: f32, half_extents: Vector) -> Self {
		let radius = radius.max(0.01);
		Self {
			target,
			center,
			focus: Vector::new(0.0, 0.0, 0.0),
			radius,
			half_extents,
			distance: radius * FRAMING,
			spin: Orientation::default(),
			offset: 0.0,
			height: 1.0,
			room: f32::INFINITY,
		}
	}

	/// The tangent of half the camera's vertical field of view, which relates distances in the world to pixels.
	fn half_view() -> f32 {
		(Camera::new().vertical_fov().to_radians().value() * 0.5).tan()
	}

	/// At most how wide the subject shows in a picture `height` pixels high: the narrower of the sphere and the turned
	/// box that hold it, each seen in perspective from the camera.
	pub(crate) fn width(&self, height: f32) -> f32 {
		self.sphere_width(height).min(self.box_width(height))
	}

	/// How wide the sphere that holds the subject shows in a picture `height` pixels high.
	fn sphere_width(&self, height: f32) -> f32 {
		// A sphere of radius `r` seen from `d` away spans an angle whose tangent is `r / √(d² - r²)` either side.
		let reach = self.radius / (self.distance * self.distance - self.radius * self.radius).max(1e-6).sqrt();
		reach / Self::half_view() * height
	}

	/// How wide the box that holds the subject, turned with it, shows in a picture `height` pixels high: the span of its
	/// corners projected through the camera. A box the camera stands in shows wider than any picture.
	fn box_width(&self, height: f32) -> f32 {
		let [forward, right, _] = Self::screen_axes();
		let h = self.half_extents;
		// Pixels per unit of the tangent from the view's middle.
		let scale = height * 0.5 / Self::half_view();
		let mut span = [f32::INFINITY, f32::NEG_INFINITY];
		for corner in 0..8 {
			let sign = |bit: u32| if corner >> bit & 1 == 0 { -1.0 } else { 1.0 };
			let local = Vector::new(h.x() * sign(0), h.y() * sign(1), h.z() * sign(2));
			// The corner from the target, then from the camera, which stands `distance` back along the view.
			let placed = self.spin.rotate_vector(local);
			let depth = self.distance + placed.dot(forward);
			if depth <= 0.0 {
				return f32::INFINITY;
			}
			let x = placed.dot(right) / depth * scale;
			span = [span[0].min(x), span[1].max(x)];
		}
		span[1] - span[0]
	}

	/// Shows the subject `offset` pixels right of the picture's middle, by moving the camera sideways, so it stays
	/// centered in the room the drawers leave. `room` is that room's width while the drawers show, and the picture's
	/// height, in pixels.
	pub(crate) fn place(&mut self, offset: f32, room: [f32; 2]) {
		self.offset = offset;
		self.room = room[0];
		self.height = room[1].max(1.0);
	}

	/// The focus from the subject's center, in the world.
	fn turned_focus(&self) -> Vector {
		self.spin.rotate_vector(self.focus)
	}

	/// How far ahead of the camera the focus is, in meters.
	fn focus_distance(&self, forward: Vector) -> f32 {
		self.distance + self.turned_focus().dot(forward)
	}

	/// How far the box that holds the subject reaches from the focus toward the camera, in meters, or 0 where the line
	/// between them misses the box.
	fn front(&self, forward: Vector) -> f32 {
		let toward = self.spin.inverse().rotate_vector(-forward);
		let axes = [
			(self.focus.x(), toward.x(), self.half_extents.x()),
			(self.focus.y(), toward.y(), self.half_extents.y()),
			(self.focus.z(), toward.z(), self.half_extents.z()),
		];
		let (mut enters, mut leaves) = (f32::NEG_INFINITY, f32::INFINITY);
		for (from, step, half) in axes {
			if step.abs() > 1e-6 {
				let sides = [(-half - from) / step, (half - from) / step];
				enters = enters.max(sides[0].min(sides[1]));
				leaves = leaves.min(sides[0].max(sides[1]));
			} else if from.abs() > half {
				return 0.0;
			}
		}
		if enters <= leaves { leaves } else { 0.0 }
	}

	/// How far the camera is from the subject's box in the middle of the view, in meters.
	fn clearance(&self, forward: Vector) -> f32 {
		self.focus_distance(forward) - self.front(forward)
	}

	/// Moves the camera back out of the subject's box, if it came too close.
	fn keep_clear(&mut self, forward: Vector) {
		self.distance += (NEAREST * self.radius - self.clearance(forward)).max(0.0);
	}

	/// Moves the focus along the view, which changes nothing the camera sees: to the front of the subject's box while it's
	/// too wide for the drawers, and otherwise as far off as its center.
	fn refocus(&mut self, forward: Vector) {
		let along = if self.width(self.height) > self.room {
			-self.front(forward)
		} else {
			-self.turned_focus().dot(forward)
		};
		self.focus = self.focus + self.spin.inverse().rotate_vector(forward * along);
	}

	/// The camera's view direction, right, and up in the world, as the view it sees lays them on the screen.
	fn screen_axes() -> [Vector; 3] {
		let forward = heading(VIEW[0], VIEW[1]).into_vector();
		// Up across a view that tilts is shorter than a unit, so it's scaled back to one.
		let right = up()
			.cross(forward)
			.normalized()
			.expect("The preview's view never looks straight up or down.")
			.into_vector();
		[forward, right, forward.cross(right)]
	}

	/// Turns the subject by a drag from `from` to `to`, both in arcball coordinates: Shoemake's arcball, which turns by
	/// twice the angle between the ball points under them, about the axis across both. A drag across the ball turns
	/// the subject the way it moves, and a drag around the rim rolls it.
	pub(crate) fn turn(&mut self, from: [f32; 2], to: [f32; 2]) {
		let [forward, right, screen_up] = Self::screen_axes();
		// The ball's +z faces the viewer, which is against the camera's view.
		let world = |[x, y, z]: [f32; 3]| right * x + screen_up * y - forward * z;
		let (from, to) = (world(ball_point(from)), world(ball_point(to)));
		let axis = from.cross(to);
		// The quaternion of a dot and a cross of unit vectors turns by twice their angle.
		let Ok(turn) = Orientation::try_from_array([axis.x(), axis.y(), axis.z(), from.dot(to)]) else {
			return;
		};
		// The focus stays where it is while the center turns about it, so the center's distance changes.
		let distance = self.focus_distance(forward);
		self.spin = turn.compose(self.spin);
		self.distance = distance - self.turned_focus().dot(forward);
		self.keep_clear(forward);
	}

	/// Moves the subject with a pointer that moved by `moved`, right and down in pixels, as far as keeps the middle of the
	/// view within the subject's box.
	pub(crate) fn pan(&mut self, moved: [f32; 2]) {
		if moved == [0.0; 2] {
			return;
		}
		let [forward, right, screen_up] = Self::screen_axes();
		// What's under the pointer is about as far as the front of the box.
		let scale = self.meters_per_pixel(self.clearance(forward));
		let focus = self.turned_focus();
		// The view moves against the subject.
		let step = |axis: Vector, by: f32| {
			let at = focus.dot(axis);
			// A turn can leave the focus past the edge, from where a pan only goes back.
			let (h, local) = (self.half_extents, self.spin.inverse().rotate_vector(axis));
			let edge = h.x() * local.x().abs() + h.y() * local.y().abs() + h.z() * local.z().abs();
			let edge = edge.max(at.abs());
			axis * ((at + by).clamp(-edge, edge) - at)
		};
		let by = step(right, -moved[0] * scale) + step(screen_up, moved[1] * scale);
		self.focus = self.focus + self.spin.inverse().rotate_vector(by);
		self.refocus(forward);
		self.keep_clear(forward);
	}

	/// Moves the camera `steps` scroll steps closer, or farther for negative steps, between [`NEAREST`] and [`FARTHEST`].
	///
	/// Moving away also takes back the pan, so the subject is about centered again by the time the drawers return.
	pub(crate) fn zoom(&mut self, steps: f32) {
		if steps == 0.0 {
			return;
		}
		let [forward, ..] = Self::screen_axes();
		let clearance = self.clearance(forward);
		let zoomed = (clearance * ZOOM_STEP.powf(steps)).max(NEAREST * self.radius);
		let distance = (self.distance + zoomed - clearance).min(FARTHEST * self.radius);
		if steps < 0.0 {
			// The share of the way to where the drawers return that's left. A step takes back at most half the pan, so the
			// subject never jumps to the middle.
			let way = self.fitted(self.room, self.height) - self.distance;
			let left = 1.0 - (distance - self.distance) / way.max(f32::EPSILON);
			self.focus = self.focus * left.max(0.5f32.powf(-steps));
		}
		self.distance = distance;
		self.refocus(forward);
		self.keep_clear(forward);
	}

	/// Takes back every zoom and pan, so the camera stands as when the window opened, before [`Self::fit`]. The subject
	/// stays turned as it is.
	pub(crate) fn reset(&mut self) {
		self.focus = Vector::new(0.0, 0.0, 0.0);
		self.distance = self.radius * FRAMING;
	}

	/// Moves the camera back until the subject shows at most `width` pixels wide in a picture `height` pixels high, as far
	/// as a zoom goes, so a wide subject starts out between the drawers.
	pub(crate) fn fit(&mut self, width: f32, height: f32) {
		self.distance = self.fitted(width, height);
	}

	/// The distance [`Self::fit`] moves the camera to.
	fn fitted(mut self, width: f32, height: f32) -> f32 {
		let farthest = FARTHEST * self.radius;
		while self.width(height) > width && self.distance < farthest {
			self.distance = (self.distance * 1.02).min(farthest);
		}
		self.distance
	}

	/// How many meters a pixel spans, `distance` meters ahead of the camera.
	fn meters_per_pixel(&self, distance: f32) -> f32 {
		2.0 * distance * Self::half_view() / self.height
	}

	/// Where the camera stands, looking along its heading past the target, moved sideways by the shift.
	pub(crate) fn camera_transform(&self) -> Transform {
		let view: UnitVector = heading(VIEW[0], VIEW[1]);
		let [forward, right, _] = Self::screen_axes();
		let distance = self.focus_distance(forward);
		// The camera moves against the shift.
		let position = self.target - forward * distance - right * (self.offset * self.meters_per_pixel(distance));
		Transform::new(position, Scale::identity(), view.into())
	}

	/// Where the subject stands: turned by the spin, with its focus kept at the target.
	pub(crate) fn subject_transform(&self) -> Transform {
		let position = self.target - self.spin.rotate_vector(self.center + self.focus);
		Transform::new(position, Scale::identity(), self.spin)
	}

	/// The camera that sees the whole subject from as far as it goes, and nothing much farther.
	pub(crate) fn camera(&self) -> Camera {
		let far = self.radius * (FARTHEST + 2.0);
		Camera::new()
			.with_clip_planes((self.radius * 0.01).max(0.001), far)
			.with_exposure(stage_exposure())
	}
}

/// The `Slot` struct is one preview on the stage: its render image, the camera that draws it, and what it shows.
struct Slot {
	render_image: Handle,
	camera: Handle,
	/// The image the renderer draws into, once it answered.
	image: Option<crate::ghi::ImageHandle>,
	/// The subject's entity, while a preview uses the slot.
	subject: Option<Handle>,
	framing: Framing,
	extent: Extent,
}

/// The `Stage` struct is the editor's preview scene and the slots its resource windows show, kept for the whole run
/// since a scene's pipelines and render images can't be removed.
pub(crate) struct Stage {
	scene: SceneId,
	/// Where the stage's objects are created, apart from the world's.
	scope: MessageScope,
	slots: Vec<Slot>,
	ready: DefaultListener<RenderImageReady>,
	extents: DefaultChannel<SetRenderImageExtent>,
	/// The answers to screen queries about the stage's pictures, which the stage's own pipeline gives on its scope.
	hits: DefaultListener<CreateMessage<ScreenSceneHit>>,
}

impl Stage {
	/// Creates the stage's scene, its visibility pipeline, and its sun. Call it before the loading thread starts,
	/// since the pipeline loads on it.
	pub(crate) fn install(app: &mut GraphicsApplication) -> Self {
		use crate::application::parameters::Parameters as _;

		let scene = app.create_scene("editor preview");
		let settings = crate::rendering::pipelines::visibility::VisibilityPipelineSettings::from_parameters(
			app.parameters()
				.scope(crate::rendering::pipelines::visibility::RENDER_PARAMETERS),
		)
		.for_preview();
		app.setup_pbr_visibility_shading_render_pipeline_with(scene, settings);
		let scope = app.scene_messages(scene).clone();
		let sun = DirectionalLight::new(LightColor::kelvin(6000.0), PhotometricIntensity::illuminance(SUN_ILLUMINANCE))
			.expect("The preview's sun is a valid light.");
		// A key light from above the view, a little to its left, so the side the camera sees is lit.
		let down: UnitVector = Vector::new(-0.2, -1.0, -0.7)
			.normalized()
			.expect("The sun's direction has length.");
		scope.create(sun).with(Transform::new(
			Point::origin(),
			Scale::identity(),
			orientation_from_direction(down),
		));
		Self {
			scene,
			ready: app.messages().channel::<RenderImageReady>().listener(),
			extents: app.messages().channel(),
			hits: scope.factory::<ScreenSceneHit>().listener(),
			scope,
			slots: Vec::new(),
		}
	}

	/// Shows `subject` in a slot `extent` pixels large, reusing a free one before opening another, and returns it.
	pub(crate) fn open(&mut self, app: &GraphicsApplication, subject: Subject, extent: [u32; 2]) -> usize {
		let index = self.free_slot();
		let origin = Self::origin(index);
		let (mesh, center, radius, half_extents) = match subject {
			Subject::Material(material) => (
				RenderableMesh::generated(Box::new(
					SphereMeshGenerator::from_radius(SPHERE_RADIUS).with_material(material),
				)),
				Vector::new(0.0, 0.0, 0.0),
				SPHERE_RADIUS,
				Vector::new(SPHERE_RADIUS, SPHERE_RADIUS, SPHERE_RADIUS),
			),
			Subject::Mesh(id, bounds) => {
				let (center, half_extents) = (bounds.center(), bounds.half_extents());
				(
					RenderableMesh::resource(id),
					Vector::new(center.x(), center.y(), center.z()),
					half_extents.length(),
					Vector::new(half_extents.x(), half_extents.y(), half_extents.z()),
				)
			}
		};
		let framing = Framing::new(origin + center, center, radius, half_extents);
		let subject = Some(self.scope.create(mesh).with(framing.subject_transform()).handle());
		self.fill(app, index, subject, framing);
		self.scope
			.factory::<Camera>()
			.derive(self.slots[index].camera, framing.camera());
		self.place(index);
		self.resize(index, extent);
		index
	}

	/// Spawns the level whose source is `source` on a slot `extent` pixels large, at the slot's spot, apart from the
	/// game's world, and returns the slot, the spawn, and where the level stands. Its camera stays where
	/// [`Self::view`] puts it; [`Self::close`] deletes the level.
	pub(crate) fn open_level(
		&mut self,
		app: &mut GraphicsApplication,
		source: &str,
		extent: [u32; 2],
	) -> Result<(usize, Spawned, Point), String> {
		let index = self.free_slot();
		let origin = Self::origin(index);
		// The handle is cloned so the application's alley can be borrowed for the spawn.
		let inspector = app.inspector().clone();
		let spawned = inspector.spawn_level_in(
			&self.scope,
			source,
			Placement::at(Transform::from_position(origin)),
			app.alley_mut(),
		)?;
		// The framing only keeps the slot's shape; the level never turns, and the camera flies.
		let framing = Framing::new(origin, Vector::new(0.0, 0.0, 0.0), 1.0, Vector::new(1.0, 1.0, 1.0));
		self.fill(app, index, Some(spawned.root), framing);
		let camera = Camera::new().with_clip_planes(0.1, LEVEL_FAR).with_exposure(stage_exposure());
		self.scope.factory::<Camera>().derive(self.slots[index].camera, camera);
		self.resize(index, extent);
		Ok((index, spawned, origin))
	}

	/// The first slot no preview uses, or the next new one.
	fn free_slot(&self) -> usize {
		self.slots
			.iter()
			.position(|slot| slot.subject.is_none())
			.unwrap_or(self.slots.len())
	}

	/// Where the slot at `index` stands: each on its own spot, far from the others.
	fn origin(index: usize) -> Point {
		Point::new(index as f32 * SPACING, 0.0, 0.0)
	}

	/// Gives the slot at `index` its `subject` and `framing`, opening it with its camera and render image when it's new.
	fn fill(&mut self, app: &GraphicsApplication, index: usize, subject: Option<Handle>, framing: Framing) {
		if index == self.slots.len() {
			let camera = self.scope.create(Camera::new()).handle();
			let extent = Extent::rectangle(1, 1);
			let render_image = app
				.render_image_factory()
				.create(RenderImage::new(self.scene, extent, camera));
			self.slots.push(Slot {
				render_image,
				camera,
				image: None,
				subject,
				framing,
				extent,
			});
		} else {
			let slot = &mut self.slots[index];
			slot.subject = subject;
			slot.framing = framing;
		}
	}

	/// Moves the slot's camera and subject to explicit transforms, optionally updating camera settings and extent.
	pub(crate) fn update_slot(
		&mut self,
		index: usize,
		camera_transform: Transform,
		subject_transform: Option<Transform>,
		camera: Option<Camera>,
		extent: [u32; 2],
	) {
		if index >= self.slots.len() {
			return;
		}
		self.resize(index, extent);
		let slot = &self.slots[index];
		if let Some(camera) = camera {
			self.scope.factory::<Camera>().derive(slot.camera, camera);
		}
		let transforms = self.scope.channel::<TransformationUpdate>();
		transforms.send(TransformationUpdate::new(slot.camera, camera_transform));
		if let (Some(subject), Some(subject_transform)) = (slot.subject, subject_transform) {
			transforms.send(TransformationUpdate::new(subject, subject_transform));
		}
	}

	/// Returns the initial [`Framing`] for a preview subject at `slot`'s origin, so the editor thread can steer it
	/// purely in CPU math without round-tripping to the engine.
	pub(crate) fn framing_of(&self, index: usize) -> Option<Framing> {
		self.slots.get(index).map(|slot| slot.framing)
	}

	/// Asks which entity the slot's picture shows at `pixel`, from its top-left pixel, and returns the query, which
	/// [`Self::answered`] answers a frame or two later.
	pub(crate) fn ask(&self, index: usize, pixel: [u32; 2]) -> Handle {
		let camera = self.slots[index].camera;
		self.scope.create(ScreenSceneQuery::new(camera, pixel)).handle()
	}

	/// The answers to queries [`Self::ask`] asked that arrived since the last call, as each query with the entity it
	/// found, if any.
	pub(crate) fn answered(&mut self) -> impl Iterator<Item = (Handle, Option<Handle>)> + '_ {
		std::iter::from_fn(|| {
			let message = self.hits.read()?;
			let hit = message.data();
			Some((hit.query(), hit.entity()))
		})
	}

	/// Removes the slot's subject and shrinks its image to a pixel, which keeps it for the next preview.
	pub(crate) fn close(&mut self, index: usize) {
		if let Some(subject) = self.slots[index].subject.take() {
			self.scope.channel::<DeleteMessage>().send(DeleteMessage::new(subject));
		}
		self.resize(index, [1, 1]);
	}

	/// Learns the images the renderer draws the slots into.
	pub(crate) fn adopt(&mut self) {
		while let Some(ready) = self.ready.read() {
			if let Some(slot) = self.slots.iter_mut().find(|slot| slot.render_image == ready.render_image()) {
				slot.image = Some(ready.image());
			}
		}
	}

	/// The image the slot is drawn into, once the renderer answered.
	pub(crate) fn image(&self, index: usize) -> Option<crate::ghi::ImageHandle> {
		self.slots[index].image
	}

	/// Makes the slot's image `extent` pixels large, when it isn't already.
	pub(crate) fn resize(&mut self, index: usize, extent: [u32; 2]) {
		let slot = &mut self.slots[index];
		let extent = Extent::rectangle(extent[0].max(1), extent[1].max(1));
		if slot.extent != extent {
			slot.extent = extent;
			self.extents.send(SetRenderImageExtent::new(slot.render_image, extent));
		}
	}

	/// Moves the slot's camera and subject to where its framing puts them.
	fn place(&self, index: usize) {
		let slot = &self.slots[index];
		let transforms = self.scope.channel::<TransformationUpdate>();
		transforms.send(TransformationUpdate::new(slot.camera, slot.framing.camera_transform()));
		if let Some(subject) = slot.subject {
			transforms.send(TransformationUpdate::new(subject, slot.framing.subject_transform()));
		}
	}
}

#[cfg(test)]
mod tests {
	use super::*;
	use crate::math::direction_from_orientation;

	/// Where the subject's point at `local`, in its own coordinates, stands in the world.
	fn placed(framing: &Framing, local: Vector) -> Point {
		let transform = framing.subject_transform();
		transform.get_position() + transform.get_orientation().rotate_vector(local)
	}

	#[test]
	fn the_camera_looks_at_the_subject_from_its_framing_distance() {
		let framing = Framing::new(
			Point::new(1.0, 2.0, 3.0),
			Vector::new(0.0, 0.0, 0.0),
			2.0,
			Vector::new(1.0, 1.0, 1.0),
		);
		let transform = framing.camera_transform();
		let toward = framing.target - transform.get_position();
		assert!(
			(toward.length() - 2.0 * FRAMING).abs() < 1e-4,
			"it stands {FRAMING} radii away"
		);
		let view = direction_from_orientation(transform.get_orientation()).into_vector();
		assert!((view - toward.normalized().unwrap().into_vector()).length() < 1e-4);
	}

	#[test]
	fn a_wide_subject_starts_out_as_narrow_as_asked() {
		let framed = |half_width: f32| {
			let half_extents = Vector::new(half_width, 0.5, half_width);
			Framing::new(Point::new(0.0, 0.0, 0.0), Vector::new(0.0, 0.0, 0.0), half_extents.length(), half_extents)
		};
		let mut wide = framed(2.0);
		assert!(wide.width(720.0) > 450.0);
		wide.fit(450.0, 720.0);
		assert!((430.0..=450.0).contains(&wide.width(720.0)), "{}", wide.width(720.0));

		let mut narrow = framed(2.0);
		narrow.fit(5000.0, 720.0);
		assert_eq!(narrow, framed(2.0), "one that fits keeps its distance");
	}

	#[test]
	fn framing_again_takes_back_the_zoom_and_the_pan_and_keeps_the_turn() {
		let opened = Framing::new(Point::origin(), Vector::new(0.0, 0.0, 0.0), 1.0, Vector::new(2.0, 0.5, 0.5));
		let mut framing = opened;
		framing.turn([0.0, 0.0], [0.4, 0.2]);
		let turned = framing.subject_transform();
		framing.zoom(5.0);
		framing.pan([40.0, -20.0]);
		framing.reset();
		assert_eq!(framing.subject_transform(), turned);
		assert_eq!(framing.camera_transform(), opened.camera_transform());
	}

	#[test]
	fn the_subject_turns_about_its_center_and_the_way_the_drag_moves() {
		let center = Vector::new(0.5, 1.0, -0.25);
		let mut framing = Framing::new(Point::new(10.0, 0.0, 0.0), center, 1.0, Vector::new(0.5, 0.5, 0.5));
		assert!(
			(placed(&framing, center) - framing.target).length() < 1e-5,
			"the center starts at the target"
		);

		// The point facing the camera, under the ball's center, moves right with a drag to the right.
		let [forward, right, _] = Framing::screen_axes();
		let facing = center - forward;
		let before = placed(&framing, facing);
		framing.turn([0.0, 0.0], [0.1, 0.0]);
		let moved = placed(&framing, facing) - before;
		assert!(moved.dot(right) > 0.05, "the facing point followed the drag: {moved:?}");
		assert!(
			(placed(&framing, center) - framing.target).length() < 1e-5,
			"the center stays at the target"
		);
	}

	#[test]
	fn a_drag_from_the_middle_of_the_ball_to_its_rim_turns_half_a_turn() {
		let mut framing = Framing::new(Point::origin(), Vector::new(0.0, 0.0, 0.0), 1.0, Vector::new(0.5, 0.5, 0.5));
		let [forward, ..] = Framing::screen_axes();
		framing.turn([0.0, 0.0], [1.0, 0.0]);
		// The ball's points are a quarter turn apart, and the arcball turns by twice that.
		let facing = placed(&framing, -forward);
		assert!(
			(facing - Point::origin() - forward).length() < 1e-4,
			"the facing side turned away: {facing:?}"
		);
	}

	#[test]
	fn a_shifted_camera_shows_the_subject_that_many_pixels_from_the_middle() {
		let mut framing = Framing::new(
			Point::new(3.0, 1.0, -2.0),
			Vector::new(0.0, 0.0, 0.0),
			1.0,
			Vector::new(0.5, 0.5, 0.5),
		);
		framing.place(-150.0, [900.0, 720.0]);
		let [_, right, _] = Framing::screen_axes();
		let toward = framing.target - framing.camera_transform().get_position();
		let meters_per_pixel = 2.0 * framing.distance * Framing::half_view() / 720.0;
		assert!(
			(toward.dot(right) / meters_per_pixel + 150.0).abs() < 1e-2,
			"the subject shows 150 pixels left"
		);
	}

	#[test]
	fn the_subject_shows_as_wide_as_the_tighter_of_its_box_and_sphere_from_where_the_camera_stands() {
		let mut framing = Framing::new(Point::origin(), Vector::new(0.0, 0.0, 0.0), 1.0, Vector::new(0.5, 0.5, 0.5));
		let framed = framing.width(720.0);
		assert!(
			framed > 0.0 && framed < 720.0,
			"framed, it fits the picture's height: {framed}"
		);
		framing.zoom(4.0);
		assert!(framing.width(720.0) > framed, "it shows wider as the camera comes closer");

		// A flat panel, wide and tall but thin, held by a sphere as wide as it is tall.
		let half = Vector::new(1.0, 1.0, 0.05);
		let framing = Framing::new(Point::origin(), Vector::new(0.0, 0.0, 0.0), half.length(), half);
		assert!(
			framing.box_width(720.0) < framing.sphere_width(720.0),
			"the box is the tighter bound"
		);
		assert_eq!(framing.width(720.0), framing.box_width(720.0));

		// A rod shows as wide as its length across the screen, which a quarter turn about the screen's up changes.
		let half = Vector::new(1.0, 0.05, 0.05);
		let mut framing = Framing::new(Point::origin(), Vector::new(0.0, 0.0, 0.0), half.length(), half);
		let before = framing.width(720.0);
		framing.turn([0.0, 0.0], [std::f32::consts::FRAC_1_SQRT_2, 0.0]);
		let turned = framing.width(720.0);
		assert!((turned - before).abs() > before * 0.1, "{before} before, {turned} turned");
		assert!(turned <= framing.sphere_width(720.0));

		// A camera inside the box finds the subject wider than any picture, but the sphere still bounds it.
		let half = Vector::new(10.0, 0.1, 10.0);
		let framing = Framing::new(Point::origin(), Vector::new(0.0, 0.0, 0.0), 0.5, half);
		assert_eq!(framing.box_width(720.0), f32::INFINITY);
		assert!(framing.width(720.0).is_finite());
	}

	/// A cube a meter wide, in a window whose drawers leave 400 of its 720 pixels of height.
	fn cube() -> Framing {
		let half = Vector::new(0.5, 0.5, 0.5);
		let mut framing = Framing::new(Point::origin(), Vector::new(0.0, 0.0, 0.0), half.length(), half);
		framing.place(0.0, [400.0, 720.0]);
		framing
	}

	/// Where the camera shows the subject's point at `local`, in pixels right and down from the picture's middle.
	fn shown(framing: &Framing, local: Vector) -> [f32; 2] {
		let [forward, right, screen_up] = Framing::screen_axes();
		let seen = placed(framing, local) - framing.camera_transform().get_position();
		let pixels = 720.0 * 0.5 / Framing::half_view() / seen.dot(forward);
		[seen.dot(right) * pixels, -seen.dot(screen_up) * pixels]
	}

	#[test]
	fn a_pan_moves_the_surface_with_the_pointer_and_never_how_wide_the_subject_shows() {
		for steps in [0.0, 12.0] {
			let mut framing = cube();
			framing.zoom(steps);
			// The surface in the middle of the view, which the pointer grabs.
			let [forward, ..] = Framing::screen_axes();
			let grabbed = framing.focus - forward * framing.front(forward);
			let width = framing.width(720.0);
			framing.pan([30.0, -20.0]);
			let [x, y] = shown(&framing, grabbed);
			assert!((x - 30.0).abs() < 0.5 && (y + 20.0).abs() < 0.5, "it shows at {:?}", [x, y]);
			assert!((framing.width(720.0) - width).abs() < 1e-2);
		}
	}

	#[test]
	fn a_detail_stays_in_the_middle_as_the_subject_turns() {
		let mut framing = cube();
		framing.zoom(12.0);
		framing.pan([30.0, -20.0]);
		let detail = framing.focus;
		assert!(shown(&framing, detail).iter().all(|side| side.abs() < 1e-2));
		framing.turn([0.0, 0.0], [0.2, 0.1]);
		assert!(shown(&framing, detail).iter().all(|side| side.abs() < 1e-2));
	}

	#[test]
	fn a_pan_keeps_the_subject_in_the_middle_of_the_view() {
		let mut framing = cube();
		framing.pan([1e6, 1e6]);
		let [x, y] = shown(&framing, Vector::new(0.0, 0.0, 0.0));
		let width = framing.width(720.0);
		assert!(x > 10.0 && x < width && y > 10.0 && y < width, "it shows at {:?}", [x, y]);
	}

	#[test]
	fn the_subject_is_about_centered_again_once_the_drawers_return() {
		let mut framing = cube();
		framing.zoom(15.0);
		framing.pan([-200.0, 150.0]);
		let mut last = f32::INFINITY;
		while framing.width(720.0) > 400.0 {
			framing.zoom(-1.0);
			let [_, right, screen_up] = Framing::screen_axes();
			let focus = framing.turned_focus();
			let off = focus.dot(right).hypot(focus.dot(screen_up));
			assert!(off <= last + 1e-4, "it never moves farther off");
			last = off;
		}
		let [x, y] = shown(&framing, Vector::new(0.0, 0.0, 0.0));
		assert!(x.hypot(y) < 20.0, "it shows at {:?}", [x, y]);
	}

	#[test]
	fn zooming_stays_between_the_nearest_and_farthest_the_camera_comes() {
		let mut framing = Framing::new(Point::origin(), Vector::new(0.0, 0.0, 0.0), 1.0, Vector::new(0.5, 0.5, 0.5));
		framing.zoom(100.0);
		let [forward, ..] = Framing::screen_axes();
		assert!((framing.clearance(forward) - NEAREST).abs() < 1e-4);
		framing.zoom(-100.0);
		assert!((framing.distance - FARTHEST).abs() < 1e-4);
		// The camera sees its subject from as far as it goes.
		assert!(framing.camera().far() > framing.distance + framing.radius);
	}

	#[test]
	fn the_ball_holds_points_inside_it_and_its_rim_outside() {
		assert_eq!(ball_point([0.0, 0.0]), [0.0, 0.0, 1.0]);
		assert_eq!(ball_point([0.6, 0.0]), [0.6, 0.0, 0.8]);
		assert_eq!(ball_point([0.0, -2.0]), [0.0, -1.0, 0.0]);
	}
}
