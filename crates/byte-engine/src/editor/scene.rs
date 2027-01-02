//! The scene as the editor shows it: the entities the inspector reports that have a place in the world.
//!
//! This module only turns inspector entities into rows. Polling the inspector is the editor's job, and drawing the
//! rows is the shell's.

use serde::Deserialize as _;

use crate::core::handle::Handle;
use crate::editor::views::icons;
use crate::inspector::{
	CONE_LIGHT_UPDATE_MESSAGE_TYPE, DIRECTIONAL_LIGHT_UPDATE_MESSAGE_TYPE, POINT_LIGHT_UPDATE_MESSAGE_TYPE,
};
use crate::inspector::{InspectedEntity, find_entities};
use crate::rendering::{Camera, ConeLight, DirectionalLight, PointLight};
use crate::simulation::space::Transform;

/// The `SceneEntity` struct is one row of the scene overview and what the entity's drawer shows when it is selected.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct SceneEntity {
	/// The identity the inspector and posted messages address the entity by.
	pub(crate) handle: Handle,
	/// The entity's attached name, or empty when it has none.
	pub(crate) name: String,
	/// The entity's first type without its module path, such as `Camera`.
	pub(crate) kind: String,
	/// The entity's place in the world, whole, so a move keeps its scale and orientation.
	pub(crate) transform: Transform,
	/// The entity's camera settings, when it's a camera.
	pub(crate) camera: Option<Camera>,
	/// The entity's light settings as authored, when it's a light.
	pub(crate) light: Option<SceneLight>,
	/// The entity's decal material resource ID, when it's a decal.
	pub(crate) decal: Option<String>,
	/// The entity's component types, by Rust type name, which pick the application's panels it shows.
	pub(crate) types: Vec<&'static str>,
	/// Every property the inspector tracks for the entity, by name, serialized, which the application's panels read.
	pub(crate) properties: Vec<(&'static str, serde_json::Value)>,
}

/// The `LightKind` enum is which shape of light an entity is, named as its inspector property and level kind.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum LightKind {
	Point,
	Cone,
	Directional,
}

impl LightKind {
	pub(crate) const ALL: [Self; 3] = [Self::Point, Self::Cone, Self::Directional];

	/// The inspector property and level kind that hold the light's settings.
	pub(crate) fn property(self) -> &'static str {
		match self {
			Self::Point => "point_light",
			Self::Cone => "cone_light",
			Self::Directional => "directional_light",
		}
	}

	/// What the entity's drawer calls it.
	pub(crate) fn title(self) -> &'static str {
		match self {
			Self::Point => "Point light",
			Self::Cone => "Cone light",
			Self::Directional => "Directional light",
		}
	}

	/// The inspector message that replaces its settings.
	pub(crate) fn update_message(self) -> &'static str {
		match self {
			Self::Point => POINT_LIGHT_UPDATE_MESSAGE_TYPE,
			Self::Cone => CONE_LIGHT_UPDATE_MESSAGE_TYPE,
			Self::Directional => DIRECTIONAL_LIGHT_UPDATE_MESSAGE_TYPE,
		}
	}
}

/// The `SceneLight` struct is a light's settings as the panel edits them: its shape, and its update payload as
/// authored, whose fields the panel's light settings name by JSON pointer.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct SceneLight {
	pub(crate) kind: LightKind,
	pub(crate) payload: serde_json::Value,
}

impl SceneLight {
	/// Returns this light with `payload`, as the engine reads it back, or `None` when the light's rules refuse it, such
	/// as a cone whose inner angle passes its outer one.
	pub(crate) fn with_payload(&self, payload: serde_json::Value) -> Option<Self> {
		// The engine's own types check the payload, so the panel takes exactly the values the game would.
		fn checked<T: serde::de::DeserializeOwned + serde::Serialize>(payload: serde_json::Value) -> Option<serde_json::Value> {
			serde_json::to_value(serde_json::from_value::<T>(payload).ok()?).ok()
		}
		let payload = match self.kind {
			LightKind::Point => checked::<PointLight>(payload),
			LightKind::Cone => checked::<ConeLight>(payload),
			LightKind::Directional => checked::<DirectionalLight>(payload),
		}?;
		Some(Self {
			kind: self.kind,
			payload,
		})
	}
}

/// Intangible scene entity categories visualized and pickable through scene helpers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum HelperKind {
	Camera,
	PointLight,
	ConeLight,
	DirectionalLight,
	Decal,
	ParticleEmitter,
	VectorField,
	Waypoint,
}

impl HelperKind {
	/// Reports whether this helper category is enabled by `settings`.
	pub(crate) fn enabled_in(self, settings: crate::inspector::HelperSettings) -> bool {
		match self {
			Self::Camera => settings.show_cameras(),
			Self::PointLight => settings.show_point_lights(),
			Self::ConeLight => settings.show_cone_lights(),
			Self::DirectionalLight => settings.show_directional_lights(),
			Self::Decal => settings.show_decals(),
			Self::ParticleEmitter => settings.show_particles(),
			Self::VectorField => settings.show_fields(),
			Self::Waypoint => settings.show_waypoints(),
		}
	}
}

/// What shows where the name of an entity without one goes.
pub(crate) const UNNAMED: &str = "Unnamed";

impl SceneEntity {
	/// The text to show where the entity's name goes: that an entity without one is unnamed, never something that passes
	/// for its name. Show [`Self::kind`] beside it to tell unnamed entities apart.
	pub(crate) fn label(&self) -> &str {
		if self.name.is_empty() { UNNAMED } else { &self.name }
	}

	/// The property the inspector tracks as `name`, serialized, when the entity has it.
	pub(crate) fn property(&self, name: &str) -> Option<&serde_json::Value> {
		self.properties
			.iter()
			.find_map(|(property, value)| (*property == name).then_some(value))
	}

	/// The ID of the stored mesh the entity draws, or `None` when it draws none or one that code generated.
	pub(crate) fn mesh(&self) -> Option<&str> {
		self.property("mesh")?.get("resource")?.as_str()
	}

	/// Whether this entity projects a decal.
	fn is_decal(&self) -> bool {
		self.decal.is_some() || self.types.contains(&std::any::type_name::<crate::rendering::Decal>())
	}

	/// The scene helper category of this entity, or `None` for regular mesh/non-helper entities.
	pub(crate) fn helper_kind(&self) -> Option<HelperKind> {
		if self.camera.is_some() {
			return Some(HelperKind::Camera);
		}
		if let Some(light) = &self.light {
			return Some(match light.kind {
				LightKind::Point => HelperKind::PointLight,
				LightKind::Cone => HelperKind::ConeLight,
				LightKind::Directional => HelperKind::DirectionalLight,
			});
		}
		if self.is_decal() {
			return Some(HelperKind::Decal);
		}
		if self
			.types
			.contains(&std::any::type_name::<crate::rendering::ParticleEmitter>())
		{
			return Some(HelperKind::ParticleEmitter);
		}
		if self
			.types
			.contains(&std::any::type_name::<crate::rendering::VectorField>())
		{
			return Some(HelperKind::VectorField);
		}
		if self.types.contains(&std::any::type_name::<crate::gameplay::Waypoint>()) {
			return Some(HelperKind::Waypoint);
		}
		None
	}

	/// The purpose of the icon that marks the entity's row, by what it is; see [`icons`].
	pub(crate) fn icon(&self) -> &'static str {
		if self.camera.is_some() {
			icons::CAMERA_ENTITY
		} else if self.light.is_some() {
			icons::LIGHT_ENTITY
		} else if self.is_decal() {
			icons::DECAL_ENTITY
		} else if self.property("mesh").is_some() {
			icons::MESH_ENTITY
		} else {
			icons::ENTITY
		}
	}
}

/// Builds the scene from the inspector's `entities`, keeping only entities with a transform, sorted by name, with
/// the unnamed ones last, by kind.
///
/// Compare it with the scene the shell holds and write it only when it differs, so components that follow the scene
/// stay asleep; see [`relisted`] for whether the list must be rebuilt.
pub(crate) fn collect(entities: &[InspectedEntity]) -> Vec<SceneEntity> {
	let mut rows = Vec::new();
	for entity in entities {
		let Some(transform) = entity
			.property("transform")
			.and_then(|transform| Transform::deserialize(transform).ok())
		else {
			continue;
		};
		let name = entity.name().to_string();
		let kind = entity.kind().to_string();
		let camera = entity.property("camera").and_then(|camera| Camera::deserialize(camera).ok());
		let light = LightKind::ALL.into_iter().find_map(|kind| {
			let payload = entity.property(kind.property())?.clone();
			Some(SceneLight { kind, payload })
		});
		let decal = entity
			.property("decal")
			.and_then(|decal| decal.get("material"))
			.and_then(serde_json::Value::as_str)
			.map(str::to_owned);
		rows.push(SceneEntity {
			handle: entity.handle(),
			name,
			kind,
			transform,
			camera,
			light,
			decal,
			types: entity.types().to_vec(),
			properties: entity.properties().to_vec(),
		});
	}
	// A stable order keeps rows from jumping when the inspector reports entities in another order.
	fn order(row: &SceneEntity) -> (bool, &str, &str, u32) {
		(row.name.is_empty(), &row.name, &row.kind, row.handle.id())
	}
	rows.sort_by(|a, b| order(a).cmp(&order(b)));

	rows
}

/// Whether going from the `old` scene to the `new` one changes the rows the list shows: an entity appeared,
/// disappeared, was renamed, or became another kind of thing, such as a mesh once its mesh is known. A moved entity or a
/// changed camera changes only values the entity's drawer reads on its own.
pub(crate) fn relisted(old: &[SceneEntity], new: &[SceneEntity]) -> bool {
	old.len() != new.len()
		|| new.iter().zip(old).any(|(new, old)| {
			new.handle != old.handle || new.name != old.name || new.kind != old.kind || new.icon() != old.icon()
		})
}

/// Returns the handles of the `scene` entities the overview lists for `search`, in the order it lists them.
///
/// An empty search lists the whole scene in its order. Any other search is the inspector's entity search,
/// [`find_entities`], over `entities`: the same one the console's entities view uses, best match first.
pub(crate) fn shown(entities: &[InspectedEntity], scene: &[SceneEntity], search: &str) -> Vec<Handle> {
	if search.trim().is_empty() {
		return scene.iter().map(|entity| entity.handle).collect();
	}
	find_entities(entities, search)
		.into_iter()
		.map(|entity| entity.handle())
		// The overview lists only entities with a place in the world.
		.filter(|handle| scene.iter().any(|entity| entity.handle == *handle))
		.collect()
}
