//! The engine's level kinds: the payload each one reads and the component it publishes.
//!
//! Each payload type mirrors a section of the `.level` reference. Converters check what the engine's constructors
//! would otherwise assert, so a bad level fails its spawn with a message instead of panicking.

use std::f32::consts::PI;

use math::{Point, Radians, Vector};
use serde::Deserialize;

use resource_management::resources::geometry::hull::Hull;

use super::{EntityRef, Loaded, ResourceRef, Spawner};
use crate::{
	gameplay::{Name, Segment, Waypoint, pathfinding::NavigationArea},
	simulation::physics::{Body, BodyTypes, Constraint, LocalSpace, Resistance, Shapes, build_convex_hull, build_hull_set},
};

impl Spawner {
	/// Creates a spawner that knows the engine's kinds: `name`, `mesh`, `directional_light`,
	/// `point_light`, `cone_light`, `lightmap`, `terrain`, `body`, `navigation_area`, `hinge`, `waypoint`,
	/// `sequence`, `segment`, and `camera`.
	///
	/// A build without rendering ignores `mesh`, `camera`, the lights, `lightmap`, and `terrain`, so a server spawns the
	/// same levels as its clients.
	/// Next, register your application's kinds with [`Self::register`] or [`Self::register_with`].
	pub fn with_engine_kinds() -> Self {
		let mut spawner = Self::new();
		spawner.register_with("name", name).expect(DISTINCT);
		spawner.register_with_loaded("body", body).expect(DISTINCT);
		spawner.register_with("navigation_area", navigation_area).expect(DISTINCT);
		spawner.register_with("hinge", hinge).expect(DISTINCT);
		spawner.register::<Waypoint>("waypoint").expect(DISTINCT);
		spawner.register_with("sequence", sequence).expect(DISTINCT);
		spawner.register_with("segment", segment).expect(DISTINCT);
		#[cfg(feature = "headed")]
		{
			spawner.register_with("mesh", rendering::mesh).expect(DISTINCT);
			// Cameras and lights read their own payload, the one the inspector's updates take too.
			spawner.register::<crate::rendering::Camera>("camera").expect(DISTINCT);
			spawner
				.register::<crate::rendering::DirectionalLight>("directional_light")
				.expect(DISTINCT);
			spawner
				.register::<crate::rendering::PointLight>("point_light")
				.expect(DISTINCT);
			spawner.register::<crate::rendering::ConeLight>("cone_light").expect(DISTINCT);
			spawner.register_with("decal", rendering::decal).expect(DISTINCT);
			spawner.register_with("lightmap", rendering::lightmap).expect(DISTINCT);
			spawner.register_with("terrain", rendering::terrain).expect(DISTINCT);
		}
		#[cfg(not(feature = "headed"))]
		for kind in [
			"mesh",
			"camera",
			"directional_light",
			"point_light",
			"cone_light",
			"decal",
			"lightmap",
			"terrain",
		] {
			spawner.ignore(kind).expect(DISTINCT);
		}
		spawner
	}
}

const DISTINCT: &str = "The engine's level kinds have distinct names.";

/// The `SequencePayload` struct is the authored form of a sequence player, binding slots to entities of the level.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SequencePayload {
	sequence: super::ResourceRef,
	#[serde(default)]
	bindings: std::collections::BTreeMap<String, EntityRef>,
	#[serde(default = "yes")]
	autoplay: bool,
}

/// Turns a `sequence` payload into a player of the sequence it names, which the sequence system loads.
fn sequence(payload: SequencePayload) -> Result<crate::sequence::SequencePlayer, String> {
	let mut player = crate::sequence::SequencePlayer::named(payload.sequence.into_id());
	for (slot, entity) in payload.bindings {
		player = player.bind(slot, entity.handle());
	}
	Ok(if payload.autoplay { player } else { player.paused() })
}

/// The `SegmentPayload` struct is the authored form of a [`Segment`].
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SegmentPayload {
	proxy: super::ResourceRef,
	level: super::ResourceRef,
	bounds: [[f32; 3]; 2],
	distance: f32,
}

fn segment(segment: SegmentPayload) -> Result<Segment, String> {
	let [low, high] = segment.bounds;
	if !low
		.iter()
		.zip(&high)
		.all(|(low, high)| low.is_finite() && high.is_finite() && low <= high)
	{
		return Err(format!(
			"the bounds run from {low:?} to {high:?}. Give the lowest corner first and the highest second, in meters"
		));
	}
	let corner = |[x, y, z]: [f32; 3]| Point::<LocalSpace>::new(x, y, z);
	Ok(Segment::new(
		segment.proxy.into_id(),
		segment.level.into_id(),
		[corner(low), corner(high)],
		positive(segment.distance, "distance")?,
	))
}

fn name(name: String) -> Result<Name, String> {
	if name.is_empty() {
		return Err("the name is empty. Give the entity a name or remove the component".to_string());
	}
	Ok(Name::new(name))
}

/// The `BodyPayload` struct is the authored form of a physics body.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct BodyPayload {
	#[serde(rename = "type")]
	body_type: BodyTypePayload,
	shape: ShapePayload,
	#[serde(default = "one")]
	mass: f32,
	#[serde(default)]
	velocity: [f32; 3],
	#[serde(default = "default_elasticity")]
	elasticity: f32,
	#[serde(default = "default_friction")]
	friction: f32,
	#[serde(default)]
	rolling_friction: f32,
	#[serde(default = "yes")]
	rotates: bool,
}

fn one() -> f32 {
	1.0
}

fn default_elasticity() -> f32 {
	0.1
}

fn default_friction() -> f32 {
	0.5
}

fn yes() -> bool {
	true
}

/// The `BodyTypePayload` enum is the authored form of [`BodyTypes`].
#[derive(Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
enum BodyTypePayload {
	Static,
	Kinematic,
	Dynamic,
	Sensor,
}

/// The `ShapePayload` enum is the authored form of [`Shapes`]. A hull names a baked hull set, whose shape
/// [`Loaded`] holds.
#[derive(Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
enum ShapePayload {
	Sphere {
		radius: f32,
	},
	Cube {
		half_extents: [f32; 3],
	},
	Capsule {
		radius: f32,
		height: f32,
		#[serde(default)]
		center: [f32; 3],
	},
	Hull(ResourceRef),
}

/// Builds the collision shape of the baked hull set `id`: one convex hull for one piece, a hull set for more.
pub(super) fn hull_shape(id: &str, hull: &Hull) -> Result<Shapes, String> {
	let unusable = |cause: &str| {
		format!(
			"The hull set '{id}' can't be a collision shape. The most likely cause is that {cause}. Bake the set again, and check its model has a hull node for it."
		)
	};
	let mut pieces = Vec::with_capacity(hull.pieces.len());
	let mut corners = Vec::new();
	for piece in hull.pieces() {
		corners.clear();
		corners.extend(piece.vertices.iter().map(|&corner| Point::<LocalSpace>::from_array(corner)));
		pieces.push(build_convex_hull(&corners).ok_or_else(|| unusable("a piece doesn't enclose a volume"))?);
	}
	if pieces.len() == 1 {
		return Ok(Shapes::convex_hull(pieces.remove(0)));
	}
	build_hull_set(pieces)
		.map(Shapes::hull_set)
		.ok_or_else(|| unusable("the set has no pieces"))
}

fn body(body: BodyPayload, loaded: &Loaded) -> Result<Body, String> {
	let shape = match body.shape {
		ShapePayload::Hull(set) => loaded.hull_shape(set.id()).cloned().ok_or_else(|| {
			format!(
				"the hull set '{}' isn't loaded. The most likely cause is a resource that isn't a hull set, whose ID ends in `#hulls/<set>`. Name a hull set of a model.",
				set.id()
			)
		})?,
		ShapePayload::Sphere { radius } => Shapes::sphere(positive(radius, "radius")?),
		ShapePayload::Cube { half_extents: [x, y, z] } => Shapes::cube(Vector::<LocalSpace>::new(
			positive(x, "half extent")?,
			positive(y, "half extent")?,
			positive(z, "half extent")?,
		)),
		ShapePayload::Capsule {
			radius,
			height,
			center: [x, y, z],
		} => {
			let [x, y, z] = finite_vec3([x, y, z], "capsule center")?;
			Shapes::capsule(
				positive(radius, "radius")?,
				positive(height, "height")?,
				Point::<LocalSpace>::new(x, y, z),
			)
		}
	};
	let body_type = match body.body_type {
		BodyTypePayload::Static => BodyTypes::Static,
		BodyTypePayload::Kinematic => BodyTypes::Kinematic,
		BodyTypePayload::Dynamic => BodyTypes::Dynamic,
		BodyTypePayload::Sensor => BodyTypes::Sensor,
	};
	let [x, y, z] = finite_vec3(body.velocity, "velocity")?;
	let elasticity = unit_interval(body.elasticity, "elasticity")?;
	let friction = non_negative(body.friction, "friction")?;
	let rolling_friction = non_negative(body.rolling_friction, "rolling_friction")?;
	Ok(Body::new(body_type, shape)
		.with_mass(positive(body.mass, "mass")?)
		.with_velocity(Vector::new(x, y, z))
		.with_elasticity(elasticity)
		.with_friction(friction)
		.with_rolling_friction(rolling_friction)
		.with_rotation(body.rotates))
}

/// The `NavigationAreaPayload` enum is the authored form of [`NavigationArea`].
#[derive(Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
enum NavigationAreaPayload {
	Walkable { half_extents: [f32; 2] },
	Obstacle { half_extents: [f32; 2] },
}

fn navigation_area(area: NavigationAreaPayload) -> Result<NavigationArea, String> {
	Ok(match area {
		NavigationAreaPayload::Walkable { half_extents: [x, z] } => {
			NavigationArea::walkable(positive(x, "half extent")?, positive(z, "half extent")?)
		}
		NavigationAreaPayload::Obstacle { half_extents: [x, z] } => {
			NavigationArea::obstacle(positive(x, "half extent")?, positive(z, "half extent")?)
		}
	})
}

/// The `HingePayload` struct is the authored form of a hinge [`Constraint`] between two bodies of the level.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct HingePayload {
	first: EntityRef,
	second: EntityRef,
	axis: [f32; 3],
	#[serde(default)]
	anchors: [[f32; 3]; 2],
	#[serde(default)]
	limit: Option<[f32; 2]>,
	#[serde(default)]
	elasticity: f32,
	#[serde(default)]
	friction: f32,
	#[serde(default)]
	resistance: Option<ResistancePayload>,
}

/// The `ResistancePayload` enum is the authored form of a hinge's [`Resistance`].
#[derive(Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
enum ResistancePayload {
	Linear { stiffness: f32 },
}

fn hinge(hinge: HingePayload) -> Result<Constraint, String> {
	let [x, y, z] = hinge.axis;
	let axis = Vector::<LocalSpace>::new(x, y, z)
		.normalized()
		.map_err(|_| "the axis has no length. Give it a direction such as [0, 1, 0]".to_string())?;
	let [first, second] = hinge.anchors;
	let anchor = |anchor| finite_vec3(anchor, "anchor").map(Point::<LocalSpace>::from_array);
	let (first, second) = (anchor(first)?, anchor(second)?);
	let limit = match hinge.limit {
		Some([start, end]) if (-PI..=PI).contains(&start) && start <= end && end <= PI => {
			Some(Radians::new(start)..=Radians::new(end))
		}
		Some(_) => {
			return Err(
				"the limit isn't a range of radians between -π and π. Give it as [start, end] in radians, start first"
					.to_string(),
			);
		}
		None => None,
	};
	let elasticity = unit_interval(hinge.elasticity, "elasticity")?;
	let friction = non_negative(hinge.friction, "friction")?;
	let constraint = Constraint::hinge(hinge.first.handle(), hinge.second.handle(), axis, limit)
		.with_anchors(first, second)
		.with_elasticity(elasticity)
		.with_friction(friction);
	Ok(match hinge.resistance {
		Some(ResistancePayload::Linear { stiffness }) => constraint.with_resistance(Resistance::Linear {
			stiffness: non_negative(stiffness, "stiffness")?,
		}),
		None => constraint,
	})
}

/// Returns `value` when it's finite and above zero, or an error naming the field.
fn positive(value: f32, field: &str) -> Result<f32, String> {
	if value.is_finite() && value > 0.0 {
		Ok(value)
	} else {
		Err(format!("a {field} is {value}. Give it a finite length above zero"))
	}
}

/// Returns `value` when every coordinate is finite, or an error naming the field.
fn finite_vec3(value: [f32; 3], field: &str) -> Result<[f32; 3], String> {
	if value.into_iter().all(f32::is_finite) {
		Ok(value)
	} else {
		Err(format!(
			"the {field} is {value:?}, which contains a non-finite value. Give finite coordinates"
		))
	}
}

/// Returns `value` when it's finite and non-negative, or an error naming the field.
fn non_negative(value: f32, field: &str) -> Result<f32, String> {
	if value.is_finite() && value >= 0.0 {
		Ok(value)
	} else {
		Err(format!("the {field} is {value}. Give a finite number of zero or more"))
	}
}

/// Returns `value` when it's finite and in `0..=1`, or an error naming the field.
fn unit_interval(value: f32, field: &str) -> Result<f32, String> {
	if value.is_finite() && (0.0..=1.0).contains(&value) {
		Ok(value)
	} else {
		Err(format!("the {field} is {value}. Give a finite number between 0 and 1"))
	}
}

/// The kinds that publish rendering components, which only builds with rendering have.
#[cfg(feature = "headed")]
mod rendering {
	use maths_rs::Vec3f;
	use serde::Deserialize;

	use super::positive;
	use crate::gameplay::ResourceRef;
	use crate::rendering::{
		Decal, Lightmap, RenderableMesh, RenderableTerrain,
		mesh::generator::{BoxMeshGenerator, CapsuleMeshGenerator, SphereMeshGenerator},
	};

	/// The `MeshPayload` enum is the authored form of a [`RenderableMesh`]: a resource or a generated shape.
	#[derive(Deserialize)]
	#[serde(rename_all = "snake_case", deny_unknown_fields)]
	pub(super) enum MeshPayload {
		Resource(ResourceRef),
		Box {
			half_extents: [f32; 3],
			#[serde(default)]
			material: Option<ResourceRef>,
			#[serde(default)]
			meter_uvs: bool,
		},
		Sphere {
			radius: f32,
		},
		Capsule {
			radius: f32,
			height: f32,
			#[serde(default)]
			material: Option<ResourceRef>,
		},
	}

	pub(super) fn mesh(mesh: MeshPayload) -> Result<RenderableMesh, String> {
		Ok(match mesh {
			MeshPayload::Resource(mesh) => RenderableMesh::resource(mesh.into_id()),
			MeshPayload::Box {
				half_extents: [x, y, z],
				material,
				meter_uvs,
			} => {
				let size = Vec3f::new(
					positive(x, "half extent")?,
					positive(y, "half extent")?,
					positive(z, "half extent")?,
				);
				let mut generator = BoxMeshGenerator::from_size(size);
				if let Some(material) = material {
					generator = generator.with_material(material.into_id());
				}
				if meter_uvs {
					generator = generator.with_meter_uvs();
				}
				RenderableMesh::generated(Box::new(generator))
			}
			MeshPayload::Sphere { radius } => {
				RenderableMesh::generated(Box::new(SphereMeshGenerator::from_radius(positive(radius, "radius")?)))
			}
			MeshPayload::Capsule {
				radius,
				height,
				material,
			} => {
				let mut generator = CapsuleMeshGenerator::new(positive(radius, "radius")?, positive(height, "height")?);
				if let Some(material) = material {
					generator = generator.with_material(material.into_id());
				}
				RenderableMesh::generated(Box::new(generator))
			}
		})
	}

	/// Turns the decal material variant a `decal` kind references into the component that projects it.
	pub(super) fn decal(decal: ResourceRef) -> Result<Decal, String> {
		Ok(Decal::new(decal.into_id()))
	}

	/// Turns the lightmap a `lightmap` kind references into the component that loads it.
	pub(super) fn lightmap(lightmap: ResourceRef) -> Result<Lightmap, String> {
		Ok(Lightmap::new(lightmap.into_id()))
	}

	/// Turns the terrain a `terrain` kind references into the component that draws it.
	pub(super) fn terrain(terrain: ResourceRef) -> Result<RenderableTerrain, String> {
		Ok(RenderableTerrain::resource(terrain.into_id()))
	}
}
