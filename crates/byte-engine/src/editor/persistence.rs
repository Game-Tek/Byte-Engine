//! What the editor remembers between runs, and the file it keeps it in.
//!
//! [Persistent state](/docs/reference/editor/state) specifies the file. The application reads its settings as startup
//! parameters with [`PersistentState::parameters`], and the editor thread owns the state from then on.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use resource_management::parameters::Parameter;
use serde::{Deserialize, Serialize};

use crate::configuration::{ConfigurationValue, resolve_application_path};
use crate::editor::interaction::gizmo::{SnapConfig, Tool};
use crate::editor::views::palette::Recent;
use crate::simulation::space::Transform;

/// The `PersistentState` struct carries what the user set in the editor from one run to the next.
///
/// To remember something new, add a member. A file written before the member existed reads as its default.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub(crate) struct PersistentState {
	/// The settings the user changed in the palette, by full name, such as `render.lod.bias`.
	pub(crate) configuration: BTreeMap<String, ConfigurationValue>,
	/// The editor camera's last view, or `None` until it first took over from the game's.
	pub(crate) camera: Option<Transform>,
	/// How the gizmo was last set up.
	pub(crate) gizmo: GizmoSettings,
	/// What the palette was used for most recently, newest first, which it lists before anything's typed.
	pub(crate) recent: Vec<Recent>,
}

/// The `GizmoSettings` struct groups what the user picks about the gizmo, so it comes back as they left it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub(crate) struct GizmoSettings {
	/// What the gizmo does to the selection.
	pub(crate) tool: Tool,
	/// Whether Move and Rotate gizmos use the selection's local axes instead of the world's.
	pub(crate) local: bool,
	/// How its drags snap.
	pub(crate) snap: SnapConfig,
}

impl PersistentState {
	/// Returns where the application's editor keeps its state.
	pub(crate) fn path() -> PathBuf {
		resolve_application_path(None, ".byte-editor/state.json")
	}

	/// Reads the state at `path`, or returns the default when there's no file.
	pub(crate) fn read(path: &Path) -> Result<Self, String> {
		let docs = || crate::online_docs_url("reference/editor/state");
		let source = match std::fs::read_to_string(path) {
			Ok(source) => source,
			Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(Self::default()),
			Err(error) => {
				return Err(format!(
					"Editor state file '{}' couldn't be read: {error}. The most likely cause is missing read permission. Give the application read access to the file. See {}",
					path.display(),
					docs()
				));
			}
		};
		serde_json::from_str(&source).map_err(|error| {
			format!(
				"Editor state file '{}' isn't valid, so the editor starts without its saved settings: {error}. The most likely cause is a hand edit that left an error. Fix the file, or delete it to start over. See {}",
				path.display(),
				docs()
			)
		})
	}

	/// Replaces the file at `path` with this state.
	pub(crate) fn write(&self, path: &Path) -> Result<(), String> {
		let contents = serde_json::to_vec_pretty(self).expect(
			"Editor state failed to serialize. The most likely cause is a member JSON can't hold. Check the last one added.",
		);
		utils::file::write_atomically(path, &contents).map_err(|error| {
			format!(
				"Editor state file '{}' couldn't be written: {error}. The most likely cause is a directory without write permission. Give the application write access to the directory. See {}",
				path.display(),
				crate::online_docs_url("reference/editor/state")
			)
		})
	}

	/// Returns the saved settings as startup parameters. Next, layer them over the project's `config.json`.
	pub(crate) fn parameters(&self) -> Vec<Parameter> {
		self.configuration
			.iter()
			.map(|(name, value)| Parameter::new_string(name.clone(), value.to_string()))
			.collect()
	}
}

/// Returns a path for the running test's own state file, which doesn't exist yet.
#[cfg(test)]
pub(super) fn test_path() -> PathBuf {
	// The test harness names each test's thread after the test.
	let test = std::thread::current().name().unwrap_or("test").replace("::", "-");
	let directory = std::env::temp_dir().join(format!("byte-editor-{}-{test}", std::process::id()));
	let _ = std::fs::remove_dir_all(&directory);
	directory.join("state.json")
}

#[cfg(test)]
mod tests {
	use super::*;
	use crate::editor::interaction::gizmo::SnapGrid;
	use crate::editor::views::palette::{Entry, Kind};
	use crate::math::{Point, Scale, orientation_from_direction};

	fn read_text(text: &str) -> Result<PersistentState, String> {
		let path = test_path();
		utils::file::write_atomically(&path, text.as_bytes()).unwrap();
		let state = PersistentState::read(&path);
		std::fs::remove_dir_all(path.parent().unwrap()).unwrap();
		state
	}

	#[test]
	fn a_written_state_reads_back_the_same_with_each_values_type() {
		let path = test_path();
		let direction: crate::math::UnitVector = crate::math::Vector::new(1.0, -0.5, 1.0).normalized().unwrap();
		let state = PersistentState {
			configuration: BTreeMap::from([
				("physics.debug".to_owned(), ConfigurationValue::Bool(true)),
				("render.debug.targets".to_owned(), ConfigurationValue::Integer(4)),
				("render.lod.bias".to_owned(), ConfigurationValue::Float(f64::from(0.1_f32))),
				("render.lod.force".to_owned(), ConfigurationValue::from("off")),
			]),
			camera: Some(Transform::new(
				Point::new(1.0, 2.5, -3.0),
				Scale::identity(),
				orientation_from_direction(direction),
			)),
			gizmo: gizmo_settings(),
			recent: vec![Recent::new(&Entry::new("props/chair.glb", Kind::Mesh))],
		};
		state.write(&path).unwrap();
		let read = PersistentState::read(&path).unwrap();
		std::fs::remove_dir_all(path.parent().unwrap()).unwrap();

		assert_eq!(read.configuration, state.configuration);
		assert_eq!(read.gizmo, state.gizmo);
		assert_eq!(read.recent, state.recent);
		let (read, written) = (read.camera.unwrap(), state.camera.unwrap());
		assert_eq!(read.get_position(), written.get_position());
		let view = |transform: &Transform| crate::math::direction_from_orientation(transform.get_orientation()).into_vector();
		assert!((view(&read) - view(&written)).length() < 1e-5, "it keeps its heading");
	}

	/// Returns settings that all differ from the defaults.
	fn gizmo_settings() -> GizmoSettings {
		let mut snap = SnapConfig::default();
		(snap.enabled, snap.grid) = (true, SnapGrid::World);
		Tool::ALL.into_iter().for_each(|tool| snap.cycle_step(tool));
		GizmoSettings {
			tool: Tool::Rotate,
			local: true,
			snap,
		}
	}

	#[test]
	fn a_saved_step_that_is_no_preset_counts_as_the_nearest() {
		let gizmo = read_text(r#"{ "gizmo": { "snap": { "move_step": 0.45, "turn_step": 1000 } } }"#)
			.unwrap()
			.gizmo;
		assert_eq!(Tool::ALL.map(|tool| gizmo.snap.step_label(tool)), ["0.5 m", "90°", "0.1×"]);
	}

	#[test]
	fn a_missing_file_and_missing_members_read_as_defaults() {
		assert_eq!(PersistentState::read(&test_path()), Ok(PersistentState::default()));
		assert_eq!(read_text("{}"), Ok(PersistentState::default()));
		let state = read_text(r#"{ "configuration": { "physics.debug": true }, "from-a-later-version": [1] }"#).unwrap();
		assert_eq!(state.parameters(), [Parameter::new("physics.debug", "true")]);
		assert_eq!(state.camera, None);
	}

	#[test]
	fn an_invalid_file_is_an_error() {
		for text in [
			"",
			"{ \"configuration\": ",
			r#"{ "configuration": { "render": { "lod": 1 } } }"#,
			r#"{ "camera": { "orientation": [0, 0, 0, 0] } }"#,
			r#"{ "gizmo": { "tool": "shear" } }"#,
		] {
			assert!(read_text(text).is_err(), "{text:?}");
		}
	}
}
