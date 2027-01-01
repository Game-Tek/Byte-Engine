//! A mesh, prefab, or light from the palette that the pointer carries until a click or a release places it.
//!
//! This module holds the carry's state and the pure parts of placing it: the lights the palette offers, the level a
//! mesh or light spawns as, and where a pointer's ray lands when nothing physical is under it. Spawning, moving, and
//! deleting are the editor's, through the inspector.

use crate::core::handle::Handle;
use crate::editor::saving::transform_payload;
use crate::gameplay::level::level_entity_handle_from_root;
use crate::math::{Orientation, Point, Ray, Scale, UnitVector, Vector, orientation_from_direction};
use crate::simulation::space::Transform;

/// Default size of a newly placed decal projection box, in meters (1 m × 1 m footprint, 0.25 m depth).
pub(crate) const DECAL_SCALE: [f32; 3] = [1.0, 1.0, 0.25];

/// Outward normal of the ground plane used when a pointer ray hits no physical surface.
pub(crate) fn ground_normal() -> Vector {
	Vector::new(0.0, 1.0, 0.0)
}

/// The `Style` enum is how a carried load sits on the surface under the pointer.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Style {
	/// Stands on the hit point with identity orientation and scale (meshes and prefabs).
	Upright,
	/// Lifts above the hit point and aims as the light preset specifies.
	Light(&'static Light),
	/// Aligns its local +Z axis to the hit surface normal with [`DECAL_SCALE`].
	Decal,
}

/// The `Light` struct is one kind of light the palette places, with the settings a new one starts with.
#[derive(Debug, PartialEq)]
pub(crate) struct Light {
	/// What the palette calls it.
	pub(crate) name: &'static str,
	/// The level kind that spawns it, such as `point_light`.
	pub(crate) kind: &'static str,
	/// The purpose its palette entry's icon is drawn for; see [`crate::editor::views::icons`].
	pub(crate) icon: &'static str,
	/// The kind's payload, as a level writes it.
	pub(crate) settings: &'static str,
	/// How high above the surface under the pointer it's carried and placed, in meters.
	pub(crate) lift: f32,
	/// Which way it faces, as `[x, y, z, w]`; a light shines along its local +Z.
	pub(crate) orientation: [f32; 4],
}

/// Every kind of light the engine has, as the palette offers them: a warm bulb above the floor, a spot shining
/// straight down from overhead, and a daylight sun pitched 60 degrees down.
pub(crate) const LIGHTS: [Light; 3] = [
	Light {
		name: "Point light",
		kind: "point_light",
		icon: crate::editor::views::icons::PLACE_POINT_LIGHT,
		settings: r#"{ "color": { "kelvin": 3000 }, "intensity": { "luminous_flux": { "lumens": 800 } } }"#,
		lift: 1.5,
		orientation: [0.0, 0.0, 0.0, 1.0],
	},
	Light {
		name: "Cone light",
		kind: "cone_light",
		icon: crate::editor::views::icons::PLACE_CONE_LIGHT,
		settings: r#"{ "color": { "kelvin": 4000 }, "intensity": { "luminous_intensity": { "candela": 900 } }, "inner_angle": 0.3, "outer_angle": 0.5 }"#,
		lift: 3.0,
		// A quarter turn about +X turns +Z to face down.
		orientation: [std::f32::consts::FRAC_1_SQRT_2, 0.0, 0.0, std::f32::consts::FRAC_1_SQRT_2],
	},
	Light {
		name: "Directional light",
		kind: "directional_light",
		icon: crate::editor::views::icons::PLACE_DIRECTIONAL_LIGHT,
		settings: r#"{ "color": { "kelvin": 6500 }, "intensity": { "illuminance": { "lux": 10000 } } }"#,
		lift: 5.0,
		// 60 degrees about +X: half angles of 30 degrees.
		orientation: [0.5, 0.0, 0.0, 0.866_025_4],
	},
];

/// The `Load` enum is what a carry holds, which decides when it spawns.
#[derive(Debug)]
pub(crate) enum Load {
	/// A mesh or light, spawned when the carry starts so it follows the pointer: the spawned level's root, which
	/// deleting removes it by, and its entity, the one handle after the root.
	Spawned {
		root: Handle,
		entity: Handle,
		/// The entity as a level file writes it, which a save adds once it's placed.
		source: serde_json::Value,
	},
	/// A stored prefab, by ID, spawned only where it's placed: the spawner bakes the placement into each of the
	/// prefab's entities, so they can't follow the pointer as one.
	Prefab(String),
}

/// The `Carry` struct is one mesh, prefab, decal, or light the pointer carries, from the palette until it's placed or
/// cancelled.
#[derive(Debug)]
pub(crate) struct Carry {
	pub(crate) load: Load,
	/// Whether the load was dragged out of the palette, so releasing the button places it. Otherwise it's pinned to the
	/// pointer, and the next press places it.
	pub(crate) held: bool,
	/// The surface point the pointer last carried the load to.
	pub(crate) position: Point,
	/// The outward surface normal at [`Self::position`], or [`ground_normal`] over the ground plane.
	pub(crate) normal: Vector,
	/// How the load sits on the surface (upright, lifted/aimed light, or surface-normal decal).
	pub(crate) style: Style,
}

impl Carry {
	/// Starts carrying the mesh, decal, or light that a level holding only `source` spawned under `root`, from `position`.
	pub(crate) fn spawned(
		root: Handle,
		source: serde_json::Value,
		position: Point,
		normal: Vector,
		style: Style,
		held: bool,
	) -> Self {
		let entity = level_entity_handle_from_root(root, 0);
		Self {
			load: Load::Spawned { root, entity, source },
			held,
			position,
			normal,
			style,
		}
	}

	/// Starts carrying the stored prefab `id`, to spawn where it's placed, from `position`.
	pub(crate) fn prefab(id: &str, position: Point, held: bool) -> Self {
		Self {
			load: Load::Prefab(id.to_string()),
			held,
			position,
			normal: ground_normal(),
			style: Style::Upright,
		}
	}
}

/// Where a load sits over the surface point `position` with outward `normal`: a light lifted and turned as it says,
/// a decal aligned so its local +Z points out of the surface, or anything else upright on the point.
pub(crate) fn placed(position: Point, normal: Vector, style: Style) -> Transform {
	match style {
		Style::Upright => Transform::from_position(position),
		Style::Light(light) => Transform::from_position(position + Vector::new(0.0, light.lift, 0.0))
			.rotation(Orientation::from_unit_array_unchecked(light.orientation)),
		Style::Decal => {
			let direction = normal.normalized().unwrap_or_else(|_| UnitVector::y_axis());
			Transform::new(
				position,
				Scale::new(DECAL_SCALE[0], DECAL_SCALE[1], DECAL_SCALE[2]),
				orientation_from_direction(direction),
			)
		}
	}
}

/// Returns an entity named `name` at `transform` as a level file writes it, holding the component `kind` with the
/// payload `settings`, such as a mesh's `{ "resource": { "$resource": … } }` or a light's.
pub(crate) fn level_entity(name: &str, transform: &Transform, kind: &str, settings: serde_json::Value) -> serde_json::Value {
	serde_json::json!({
		"components": {
			"name": name,
			"transform": transform_payload(transform),
			kind: settings,
		}
	})
}

/// Returns the source of a level that holds only `entity`.
pub(crate) fn level_source(entities: &[serde_json::Value]) -> String {
	serde_json::json!({ "entities": entities }).to_string()
}

/// Returns where `ray` meets the ground, the plane through the world's origin facing up, or a point on the way there or
/// into the sky when that's out of reach.
///
/// The carried mesh goes there while nothing physical is under the pointer, so it's in view wherever the pointer is.
pub(crate) fn ground_point(ray: Ray) -> Point {
	// How far it reaches for each meter the camera is above the ground, and the least height to count with. The ground
	// runs off to the horizon, where a mesh would be too small to see.
	const REACH: f32 = 10.0;
	let (height, down) = (ray.origin().y(), -ray.direction().y());
	let reach = height.max(1.0) * REACH;
	let distance = if height > 0.0 && down > 0.0 {
		(height / down).min(reach)
	} else {
		reach
	};
	ray.point_at(distance)
}

#[cfg(test)]
mod tests {
	use super::*;
	use crate::math::Vector;

	#[test]
	fn a_ray_lands_on_the_ground_or_stays_within_reach_of_the_camera() {
		let landing = |origin: [f32; 3], direction: [f32; 3]| {
			let direction = Vector::new(direction[0], direction[1], direction[2]).normalized().unwrap();
			ground_point(Ray::new(Point::new(origin[0], origin[1], origin[2]), direction)).to_array()
		};
		let near = |got: [f32; 3], want: [f32; 3]| {
			assert!(
				got.iter().zip(want).all(|(got, want)| (got - want).abs() < 1e-4),
				"{got:?} isn't {want:?}"
			);
		};
		near(landing([1.0, 2.0, 0.0], [0.0, -1.0, 1.0]), [1.0, 0.0, 2.0]);
		// Level and up, and from under the ground.
		near(landing([0.0, 2.0, 0.0], [0.0, 0.0, 1.0]), [0.0, 2.0, 20.0]);
		near(landing([0.0, 0.5, 0.0], [0.0, 1.0, 0.0]), [0.0, 10.5, 0.0]);
		near(landing([0.0, -2.0, 0.0], [0.0, -1.0, 0.0]), [0.0, -12.0, 0.0]);
	}

	#[test]
	fn the_spawned_level_holds_one_named_entity_with_its_component() {
		let transform = Transform::from_position(Point::new(1.0, 0.0, 2.0));
		let settings = serde_json::json!({ "resource": { "$resource": "props/crate.glb" } });
		let source: serde_json::Value =
			serde_json::from_str(&level_source(&[level_entity("crate", &transform, "mesh", settings)])).unwrap();
		let components = &source["entities"][0]["components"];
		assert_eq!(components["name"], "crate");
		assert_eq!(components["mesh"]["resource"]["$resource"], "props/crate.glb");
		assert_eq!(components["transform"]["position"], serde_json::json!([1.0, 0.0, 2.0]));
	}

	#[test]
	fn every_light_spawns_as_its_kind_facing_as_set() {
		use resource_management::asset::handler::implementations::models::level::bake_level;

		use crate::gameplay::level::{Loaded, Placement};

		let world = crate::core::messaging::message_bus::MessageScope::standalone("world");
		let spawner = crate::gameplay::Spawner::with_engine_kinds();
		for light in &LIGHTS {
			let transform = placed(Point::origin(), ground_normal(), Style::Light(light));
			let settings = serde_json::from_str(light.settings).unwrap();
			let source = level_source(&[level_entity(light.name, &transform, light.kind, settings)]);
			let (level, payload, _) = bake_level(source.as_bytes()).unwrap_or_else(|error| panic!("{}: {error}", light.name));
			spawner
				.spawn(
					&world,
					&Loaded::level("light.level", level, payload),
					Placement::default(),
					&mut crate::core::execution::alley::Alley::with_parallelism(1),
				)
				.unwrap_or_else(|error| panic!("{} didn't spawn: {error}", light.name));
		}
		let down: Vector = placed(Point::origin(), ground_normal(), Style::Light(&LIGHTS[1]))
			.get_orientation()
			.rotate_vector(Vector::new(0.0, 0.0, 1.0));
		assert!(down.y() < -0.999, "the cone light shines down, not along {down:?}");
	}

	#[test]
	fn decal_placement_aligns_plus_z_to_surface_normal_and_spawns() {
		use resource_management::asset::handler::implementations::models::level::bake_level;

		use crate::gameplay::level::{Loaded, Placement};

		let wall_normal = Vector::new(1.0, 0.0, 0.0);
		let wall_transform = placed(Point::new(2.0, 1.5, -3.0), wall_normal, Style::Decal);
		let plus_z: Vector = wall_transform.get_orientation().rotate_vector(Vector::new(0.0, 0.0, 1.0));
		assert!(
			(plus_z.x() - 1.0).abs() < 1e-4 && plus_z.y().abs() < 1e-4 && plus_z.z().abs() < 1e-4,
			"decal +Z should match wall normal, got {plus_z:?}"
		);
		assert_eq!(wall_transform.scale().to_array(), DECAL_SCALE);

		let floor_transform = placed(Point::origin(), ground_normal(), Style::Decal);
		let floor_z: Vector = floor_transform.get_orientation().rotate_vector(Vector::new(0.0, 0.0, 1.0));
		assert!(floor_z.y() > 0.999, "ground decal +Z should point up, got {floor_z:?}");

		let source = level_source(&[level_entity(
			"hole",
			&wall_transform,
			"decal",
			serde_json::json!({ "$resource": "decals/hole.bema" }),
		)]);
		let (level, payload, _) = bake_level(source.as_bytes()).expect("decal level bakes");
		let world = crate::core::messaging::message_bus::MessageScope::standalone("world");
		crate::gameplay::Spawner::with_engine_kinds()
			.spawn(
				&world,
				&Loaded::level("decal.level", level, payload),
				Placement::default(),
				&mut crate::core::execution::alley::Alley::with_parallelism(1),
			)
			.expect("decal entity spawns");
	}
}
