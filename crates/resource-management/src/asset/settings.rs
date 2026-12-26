//! Change one setting of an image or a model from a tool, as [`AssetManager`](super::manager::AssetManager) does.

use serde_json::Value;

use super::{
	BEADType, IMAGE_SETTINGS_KEY, JsonObject, MODEL_IMAGE_SETTINGS_KEY, ROOT_BONE_KEY, container_default_resource,
	handler::implementations::shaders::bema::{TemplateScope, material_binding},
	hull::generated_hulls,
	impostor_settings, mesh_settings, parse_image_settings,
};
use crate::{ResourceId, processing::processors::image::Semantic};

/// A change to one key of an asset's own settings: its path, and its value, or `None` to remove the key, which brings
/// back what the asset inherits. Make some with
/// [`AssetManager::set_settings`](super::manager::AssetManager::set_settings).
pub type SettingChange = (Vec<String>, Option<Value>);

/// Returns `settings`, a parsed BEAD file or `None` for a missing one, with the key at `path` set to `value`, or
/// removed for `None`. Every other key keeps its value.
///
/// Missing objects along the path are created, and objects a removal empties are removed. Fails when something along the
/// path isn't an object. A tool uses it to show a change before
/// [`AssetManager::set_settings`](super::manager::AssetManager::set_settings) has written it.
pub fn with_setting(settings: Option<BEADType>, path: &[&str], value: Option<Value>) -> Result<BEADType, String> {
	let mut settings = settings.unwrap_or_else(|| Value::Object(JsonObject::new()));
	set(&mut settings, path, value)?;
	Ok(settings)
}

fn set(settings: &mut Value, path: &[&str], value: Option<Value>) -> Result<(), String> {
	let [key, rest @ ..] = path else {
		return Err(
			"No setting was named. The most likely cause is an empty path. Name the setting's key, such as `lods.max_levels`."
				.to_string(),
		);
	};
	let Value::Object(object) = settings else {
		return Err(format!(
			"`{key}` can't be set in a value that isn't an object. The most likely cause is a hand-edited BEAD file. Make the value that holds `{key}` an object."
		));
	};
	if rest.is_empty() {
		match value {
			Some(value) => object.insert((*key).to_string(), value),
			None => object.remove(*key),
		};
		return Ok(());
	}
	if value.is_none() && !object.contains_key(*key) {
		return Ok(());
	}
	let child = object
		.entry(*key)
		.or_insert_with(|| Value::Object(JsonObject::new()));
	let removes = value.is_none();
	set(child, rest, value)?;
	if removes && child.as_object().is_some_and(JsonObject::is_empty) {
		object.remove(*key);
	}
	Ok(())
}

/// Returns whether `ignored`, the settings a bake [ignores](super::handler::AssetHandler::ignored_settings), holds the
/// setting at `path`, or an object `path` leads through.
///
/// A tool that lists settings leaves out each one this returns `true` for. The files that set them keep them.
pub fn is_ignored(ignored: &[&str], path: &[String]) -> bool {
	ignored.iter().any(|setting| {
		let mut path = path.iter();
		setting.split('.').all(|key| path.next().is_some_and(|of| of == key))
	})
}

/// Checks the settings an image bakes with the way its bake does. The error is the problem.
pub(super) fn check_image_settings(settings: &BEADType) -> Result<(), String> {
	parse_image_settings(Some(settings), IMAGE_SETTINGS_KEY, Semantic::Other).map(drop)
}

/// Checks the settings the model `id` bakes with the way its bake does, except that what they name exists. The error is
/// the problem.
pub(super) fn check_model_settings(id: ResourceId<'_>, settings: &BEADType) -> Result<(), String> {
	let spec = Some(settings);
	container_default_resource(spec)?;
	mesh_settings(spec, false)?;
	impostor_settings(spec)?;
	generated_hulls(spec)?;
	parse_image_settings(spec, MODEL_IMAGE_SETTINGS_KEY, Semantic::Other)?;
	if settings.get(ROOT_BONE_KEY).is_some_and(|bone| !bone.is_string()) {
		return Err(format!("`{ROOT_BONE_KEY}` must be the name of a skeleton node"));
	}
	for material in settings.get("asset").and_then(Value::as_object).into_iter().flat_map(JsonObject::keys) {
		let scope = TemplateScope {
			model_id: id.as_ref(),
			material,
		};
		material_binding(spec, Some(material), &scope)?;
	}
	Ok(())
}

#[cfg(test)]
mod tests {
	use serde_json::json;

	use super::{is_ignored, with_setting};

	#[test]
	fn a_setting_keeps_every_other_key() {
		let settings = json!({ "lods": { "max_levels": 3 }, "other": 1 });

		let settings = with_setting(Some(settings), &["lods", "max_error"], Some(json!(0.1))).unwrap();
		assert_eq!(settings, json!({ "lods": { "max_levels": 3, "max_error": 0.1 }, "other": 1 }));

		// Names hold dots, so a path is a list.
		let settings = with_setting(Some(settings), &["asset", "Wood.001", "asset"], Some(json!("a.bema"))).unwrap();
		assert_eq!(settings["asset"]["Wood.001"]["asset"], "a.bema");
	}

	#[test]
	fn an_ignored_setting_takes_everything_under_it_along() {
		let path = |path: &[&str]| path.iter().map(|key| (*key).to_string()).collect::<Vec<_>>();
		let ignored = ["lightmap_uvs", "image.compression"];
		assert!(is_ignored(&ignored, &path(&["lightmap_uvs"])));
		assert!(is_ignored(&ignored, &path(&["lightmap_uvs", "resolution"])));
		assert!(is_ignored(&ignored, &path(&["image", "compression"])));
		// An object that holds more than what's ignored stays.
		assert!(!is_ignored(&ignored, &path(&["image"])));
		assert!(!is_ignored(&ignored, &path(&["image", "mips"])));
		assert!(!is_ignored(&[], &path(&["lods"])));
	}

	#[test]
	fn removing_a_setting_leaves_no_empty_object_behind() {
		let settings = json!({ "lods": { "max_levels": 3 }, "precision": { "normals": "full" } });

		let settings = with_setting(Some(settings), &["lods", "max_levels"], None).unwrap();
		assert_eq!(settings, json!({ "precision": { "normals": "full" } }));
		assert_eq!(with_setting(None, &["lods", "max_levels"], None).unwrap(), json!({}));
	}

	#[test]
	fn a_path_through_something_else_fails() {
		assert!(with_setting(Some(json!([1])), &["lods"], Some(json!(1))).is_err());
		assert!(with_setting(Some(json!({ "lods": 2 })), &["lods", "enabled"], Some(json!(true))).is_err());
		assert!(with_setting(None, &[], Some(json!(1))).is_err());
	}
}
