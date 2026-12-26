/// The `DebugSceneManager` struct owns reusable geometry and the retained debug scene shared by render sinks.
///
/// Applications normally create it through
/// `crate::application::graphics::GraphicsApplication::setup_debug_mesh_render_pass` and manage
/// meshes through the returned [`crate::core::factory::Factory`].
pub struct DebugSceneManager {
	frame: Option<ghi::FrameKey>,
	debug_meshes: DebugMeshStore,
	helpers: Option<super::helpers::HelperStore>,
	meshes: DebugMeshes,
	dirty: bool,
}

impl DebugSceneManager {
	/// Creates the shared scene and uploads each reusable unit mesh once.
	pub fn new(
		context: &mut ghi::implementation::Context,
		listener: DefaultListener<CreateMessage<DebugMesh>>,
		delete_listener: DefaultListener<DeleteMessage>,
	) -> Self {
		Self {
			frame: None,
			debug_meshes: DebugMeshStore::new(listener, delete_listener),
			helpers: None,
			meshes: DebugMeshes::new(context),
			dirty: false,
		}
	}

	/// Attaches world scene-helper tracking controlled by `port` (`render.helpers.*`) and the shared inspector overlay state.
	#[expect(
		clippy::disallowed_types,
		reason = "Shared non-blockingly between DefaultInspector (editor/HTTP clients) and DebugSceneManager (renderer)"
	)]
	pub(crate) fn with_helpers(
		mut self,
		world: &crate::core::messaging::message_bus::MessageScope,
		port: crate::configuration::ConfigurationPort,
		service: Option<std::sync::Arc<super::helpers::HelperService>>,
	) -> Self {
		self.helpers = Some(super::helpers::HelperStore::new(world, port, service));
		self
	}

	/// Polls helper configuration and overlay updates for render-on-demand wakeup.
	pub(crate) fn poll_helper_changes(&mut self) -> bool {
		let changed = self
			.helpers
			.as_mut()
			.is_some_and(super::helpers::HelperStore::poll_changes);
		self.dirty |= changed;
		changed
	}

	/// Adopts debug mesh and scene helper creations, updates, deletions, and resolved transforms for the current frame.
	pub(crate) fn update_helpers(&mut self, transforms: &crate::rendering::ShownTransforms) {
		self.dirty |= self.debug_meshes.update();
		if let Some(helpers) = &mut self.helpers {
			self.dirty |= helpers.update(transforms);
		}
	}

	/// Reports and clears whether retained debug meshes or scene helpers changed since the last check.
	pub(crate) fn take_dirty(&mut self) -> bool {
		std::mem::take(&mut self.dirty)
	}

	/// Visits all enabled scene-helper meshes visible to `sink`.
	pub(crate) fn visit_helper_meshes(&self, sink: &crate::rendering::Sink, visit: impl FnMut(DebugMesh)) {
		if let Some(helpers) = &self.helpers {
			helpers.emit(sink, visit);
		}
	}

	/// Applies pending lifecycle messages once and reuses the retained scene for every later sink in that frame.
	pub(crate) fn debug_meshes(&mut self, frame: ghi::FrameKey) -> impl Iterator<Item = DebugMesh> + '_ {
		if self.frame != Some(frame) {
			self.dirty |= self.debug_meshes.update();
			self.frame = Some(frame);
		}

		self.debug_meshes.values()
	}

	/// Returns the reusable GPU mesh selected by one expanded shape instance.
	pub(crate) fn mesh(&self, kind: MeshKind) -> DebugMeshBuffers {
		match kind {
			MeshKind::Cap => self.meshes.cap,
			MeshKind::Sides => self.meshes.sides,
			MeshKind::Box => self.meshes.r#box,
			MeshKind::Line => self.meshes.line,
			MeshKind::Ring => self.meshes.ring,
		}
	}
}

/// The `DebugMeshStore` struct retains validated debug meshes by their world handle.
struct DebugMeshStore {
	listener: DefaultListener<CreateMessage<DebugMesh>>,
	delete_listener: DefaultListener<DeleteMessage>,
	/// Retained meshes in creation order, each with its creation number. Both debug pipelines blend, so meshes draw in
	/// this order.
	meshes: Vec<(u64, DebugMesh)>,
	/// The creation number of each retained handle, which finds its mesh in `meshes` without a scan.
	creations: HashMap<Handle, u64>,
	next_creation: u64,
}

impl DebugMeshStore {
	/// Creates an empty retained store connected to future lifecycle messages.
	fn new(listener: DefaultListener<CreateMessage<DebugMesh>>, delete_listener: DefaultListener<DeleteMessage>) -> Self {
		Self {
			listener,
			delete_listener,
			meshes: Vec::new(),
			creations: HashMap::default(),
			next_creation: 0,
		}
	}

	/// Applies valid creations and replacements before terminal deletions, returning whether retained meshes changed.
	fn update(&mut self) -> bool {
		let mut changed = false;
		while let Some(message) = self.listener.read() {
			let handle = message.handle();
			let debug_mesh = message.into_data();
			if valid_debug_mesh(debug_mesh) {
				match self.creations.get(&handle) {
					Some(&creation) => {
						let index = self.index_of(creation);
						if self.meshes[index].1 != debug_mesh {
							self.meshes[index].1 = debug_mesh;
							changed = true;
						}
					}
					None => {
						self.creations.insert(handle, self.next_creation);
						self.meshes.push((self.next_creation, debug_mesh));
						self.next_creation += 1;
						changed = true;
					}
				}
			} else {
				log::warn!(
					"Debug mesh was not created or updated. The most likely cause is a non-finite color or transform, a non-positive extent, or a zero-length segment."
				);
			}
		}
		while let Some(message) = self.delete_listener.read() {
			if let Some(creation) = self.creations.remove(message.handle()) {
				let index = self.index_of(creation);
				self.meshes.remove(index);
				changed = true;
			}
		}
		changed
	}

	/// Finds a retained mesh by its creation number. Meshes stay sorted by it, because new ones are only appended.
	fn index_of(&self, creation: u64) -> usize {
		self.meshes.binary_search_by_key(&creation, |(retained, _)| *retained).expect(
			"Retained debug mesh is missing. The most likely cause is that a handle's creation number outlived its mesh.",
		)
	}

	/// Visits every retained debug mesh without exposing storage identity.
	fn values(&self) -> impl Iterator<Item = DebugMesh> + '_ {
		self.meshes.iter().map(|(_, debug_mesh)| *debug_mesh)
	}
}

/// The `DebugMeshBuffers` struct holds the vertex and index buffers for one canonical unit debug mesh.
#[derive(Clone, Copy)]
pub(crate) struct DebugMeshBuffers {
	pub(crate) vertices: ghi::BufferHandle<[[f32; 3]]>,
	pub(crate) indices: ghi::BufferHandle<[u16]>,
	pub(crate) index_count: u32,
}

/// The `DebugMeshes` struct owns the canonical line-list GPU meshes reused by every debug shape.
struct DebugMeshes {
	cap: DebugMeshBuffers,
	sides: DebugMeshBuffers,
	r#box: DebugMeshBuffers,
	line: DebugMeshBuffers,
	ring: DebugMeshBuffers,
}

impl DebugMeshes {
	/// Uploads the canonical unit line-list cap, capsule sides, 12-edge box, +Z segment, and XY ring.
	fn new(context: &mut ghi::implementation::Context) -> Self {
		Self {
			cap: upload_lines(
				context,
				&[
					arc(TAU, |sin, cos| [cos, sin, 0.0]),
					arc(PI, |sin, cos| [cos, 0.0, sin]),
					arc(PI, |sin, cos| [0.0, cos, sin]),
				],
			),
			sides: upload_lines(
				context,
				&[[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0]].map(|[x, y]| vec![[x, y, -1.0], [x, y, 1.0]]),
			),
			r#box: upload_box(context),
			line: upload_mesh(context, &[[0.0, 0.0, -1.0], [0.0, 0.0, 1.0]], &[0, 1]),
			ring: upload_lines(context, &[arc(TAU, |sin, cos| [cos, sin, 0.0])]),
		}
	}
}

/// The `MeshKind` enum identifies one canonical line-list mesh owned by the debug scene.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum MeshKind {
	/// The outline of the unit half sphere toward +Z: its rim, and two half circles that cross at its top.
	Cap,
	/// The four lines along the Z axis that join the outlines of two caps.
	Sides,
	/// The 12 outer edges of the unit cube `[-1, 1]^3`, without face diagonals.
	Box,
	/// One unit segment from `-1` to `+1` on the local Z axis.
	Line,
	/// One unit circle in the XY plane.
	Ring,
}

/// Builds the 12 clean outer edges of the unit cube `[-1, 1]^3` as a line list.
fn upload_box(context: &mut ghi::implementation::Context) -> DebugMeshBuffers {
	const CORNERS: [[f32; 3]; 8] = [
		[-1.0, -1.0, -1.0],
		[1.0, -1.0, -1.0],
		[-1.0, 1.0, -1.0],
		[1.0, 1.0, -1.0],
		[-1.0, -1.0, 1.0],
		[1.0, -1.0, 1.0],
		[-1.0, 1.0, 1.0],
		[1.0, 1.0, 1.0],
	];
	const EDGES: [u16; 24] = [
		0, 1, 1, 3, 3, 2, 2, 0, // -Z face
		4, 5, 5, 7, 7, 6, 6, 4, // +Z face
		0, 4, 1, 5, 2, 6, 3, 7, // Z rails
	];
	upload_mesh(context, &CORNERS, &EDGES)
}

/// Returns points along the unit circle from angle zero to `angle`. `point` places the sine and the cosine of an angle.
fn arc(angle: f32, point: impl Fn(f32, f32) -> [f32; 3]) -> Vec<[f32; 3]> {
	const SEGMENTS_PER_TURN: f32 = 48.0;
	let segments = (SEGMENTS_PER_TURN * angle / TAU) as u16;
	(0..=segments)
		.map(|segment| {
			let (sin, cos) = (angle * f32::from(segment) / f32::from(segments)).sin_cos();
			point(sin, cos)
		})
		.collect()
}

/// Uploads polylines as a pure hardware `LineList` index buffer.
fn upload_lines(context: &mut ghi::implementation::Context, lines: &[Vec<[f32; 3]>]) -> DebugMeshBuffers {
	let (mut positions, mut indices) = (Vec::new(), Vec::new());
	for line in lines {
		let first = positions.len() as u16;
		positions.extend_from_slice(line);
		for segment in 1..line.len() as u16 {
			indices.push(first + segment - 1);
			indices.push(first + segment);
		}
	}
	upload_mesh(context, &positions, &indices)
}

/// Uploads tightly packed position and u16 index data as vertex and index buffers.
fn upload_mesh(context: &mut ghi::implementation::Context, positions: &[[f32; 3]], indices: &[u16]) -> DebugMeshBuffers {
	let vertices = context.build_buffer_with::<[[f32; 3]]>(
		ghi::resources::buffer::Builder::new(ghi::Uses::Vertex)
			.host_access(ghi::HostAccess::Write)
			.length(positions.len()),
		|buffer| buffer.copy_from_slice(positions),
	);
	let index_buffer = context.build_buffer_with::<[u16]>(
		ghi::resources::buffer::Builder::new(ghi::Uses::Index)
			.host_access(ghi::HostAccess::Write)
			.length(indices.len()),
		|buffer| buffer.copy_from_slice(indices),
	);
	DebugMeshBuffers {
		vertices,
		indices: index_buffer,
		index_count: u32::try_from(indices.len()).expect(
			"Debug mesh index count exceeds u32::MAX. The most likely cause is a unit debug mesh that is far too large.",
		),
	}
}

/// Rejects malformed messages before they can put non-finite transforms into push constants.
pub(crate) fn valid_debug_mesh(debug_mesh: DebugMesh) -> bool {
	let color = debug_mesh.color();
	if ![color.r, color.g, color.b, color.a].into_iter().all(f32::is_finite) {
		return false;
	}

	match debug_mesh.shape() {
		DebugShape::Sphere { center, radius } => math::is_finite(center) && radius.is_finite() && radius > 0.0,
		DebugShape::Box {
			center, half_extents, ..
		} => {
			math::is_finite(center)
				&& [half_extents.x(), half_extents.y(), half_extents.z()]
					.into_iter()
					.all(|extent| extent.is_finite() && extent > 0.0)
		}
		DebugShape::Capsule { start, end, radius } => valid_endpoints(start, end, true) && radius.is_finite() && radius > 0.0,
		DebugShape::Segment { start, end } => valid_endpoints(start, end, false),
		DebugShape::Circle { center, radius, .. } => math::is_finite(center) && radius.is_finite() && radius > 0.0,
	}
}

/// Checks endpoints and rejects non-zero axes whose subtraction or measured length overflows.
fn valid_endpoints(start: math::Point, end: math::Point, allow_zero_length: bool) -> bool {
	if !math::is_finite(start) || !math::is_finite(end) {
		return false;
	}
	if start == end {
		return allow_zero_length;
	}

	(end - start)
		.normalize_with_length()
		.is_ok_and(|(_, length)| length.is_finite())
}

#[cfg(test)]
mod tests {
	use math::{Orientation, Point, Vector};
	use utils::RGBA;

	use super::*;
	use crate::{core::messaging::channel::Channel as _, rendering::debug::DebugMesh};

	/// Verifies supported geometry passes the message boundary while malformed geometry and color do not.
	#[test]
	fn validation_accepts_supported_shapes_and_rejects_invalid_geometry() {
		let valid = [
			DebugShape::Sphere {
				center: Point::origin(),
				radius: 1.0,
			},
			DebugShape::Box {
				center: Point::origin(),
				half_extents: Vector::new(1.0, 2.0, 3.0),
				orientation: Orientation::identity(),
			},
			DebugShape::Capsule {
				start: Point::origin(),
				end: Point::new(0.0, 1.0, 0.0),
				radius: 0.5,
			},
			DebugShape::Segment {
				start: Point::origin(),
				end: Point::new(1.0, 0.0, 0.0),
			},
			DebugShape::Circle {
				center: Point::origin(),
				radius: 0.5,
				normal: math::UnitVector::y_axis(),
			},
		];
		assert!(
			valid
				.into_iter()
				.all(|shape| valid_debug_mesh(DebugMesh::new(shape, RGBA::white())))
		);

		let invalid = [
			DebugShape::Sphere {
				center: Point::origin(),
				radius: 0.0,
			},
			DebugShape::Box {
				center: Point::origin(),
				half_extents: Vector::new(1.0, -1.0, 1.0),
				orientation: Orientation::identity(),
			},
			DebugShape::Capsule {
				start: Point::origin(),
				end: Point::origin(),
				radius: f32::NAN,
			},
			DebugShape::Segment {
				start: Point::origin(),
				end: Point::origin(),
			},
			DebugShape::Circle {
				center: Point::origin(),
				radius: 0.0,
				normal: math::UnitVector::y_axis(),
			},
		];
		assert!(
			invalid
				.into_iter()
				.all(|shape| !valid_debug_mesh(DebugMesh::new(shape, RGBA::white())))
		);
		assert!(!valid_debug_mesh(DebugMesh::new(
			DebugShape::Sphere {
				center: Point::origin(),
				radius: 1.0,
			},
			RGBA::new(f32::NAN, 1.0, 1.0, 1.0),
		)));
		assert!(!valid_debug_mesh(DebugMesh::new(
			DebugShape::Segment {
				start: Point::new(f32::MAX, 0.0, 0.0),
				end: Point::new(-f32::MAX, 0.0, 0.0),
			},
			RGBA::white(),
		)));
	}

	/// Verifies creations persist across updates, replacements preserve identity, a malformed replacement keeps the
	/// last valid mesh, and deletion retires the mesh.
	#[test]
	fn retained_meshes_persist_until_their_handle_is_deleted() {
		let factory = crate::core::standalone::factory();
		let deletions = crate::core::standalone::channel();
		let mut meshes = DebugMeshStore::new(factory.listener(), deletions.listener());
		let initial = DebugMesh::new(
			DebugShape::Sphere {
				center: Point::origin(),
				radius: 1.0,
			},
			RGBA::white(),
		);

		let handle = factory.create(initial);
		meshes.update();
		assert_eq!(meshes.values().collect::<Vec<_>>(), [initial]);
		meshes.update();
		assert_eq!(meshes.values().collect::<Vec<_>>(), [initial]);

		let replacement = DebugMesh::new(
			DebugShape::Segment {
				start: Point::origin(),
				end: Point::new(1.0, 0.0, 0.0),
			},
			RGBA::new(1.0, 0.0, 0.0, 1.0),
		);
		factory.derive(handle, replacement);
		meshes.update();
		assert_eq!(meshes.values().collect::<Vec<_>>(), [replacement]);

		let malformed = DebugShape::Sphere {
			center: Point::origin(),
			radius: f32::NAN,
		};
		factory.derive(handle, DebugMesh::new(malformed, RGBA::white()));
		meshes.update();
		assert_eq!(meshes.values().collect::<Vec<_>>(), [replacement]);

		deletions.send(DeleteMessage::new(handle));
		meshes.update();
		assert_eq!(meshes.values().count(), 0);
	}
}

use std::f32::consts::{PI, TAU};

use ghi::context::ContextCreate as _;
use utils::hash::HashMap;

use crate::{
	core::{
		factory::CreateMessage,
		handle::Handle,
		messaging::listener::{DefaultListener, Listener as _},
		messaging::message::DeleteMessage,
	},
	rendering::debug::{DebugMesh, DebugShape},
};
