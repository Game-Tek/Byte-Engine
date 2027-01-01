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
use crate::editor::views::fields::color_swatch_hex;
use crate::editor::views::palette::Recent;
use crate::rendering::LightColor;
use crate::simulation::space::Transform;

/// The `PersistentState` struct carries what the user set in the editor from one run to the next.
///
/// To remember something new, add a member. A file written before the member existed reads as its default.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub(crate) struct PersistentState {
	/// Original paths stay on this machine, outside the project's asset sources.
	pub(super) imports: BTreeMap<String, super::import::Origin>,
	/// The folder files were last added to, which the next import offers; empty until the user picks one.
	pub(super) import_folder: String,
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

/// Built-in named physical temperature presets used when `.byte-editor/palettes.json` does not exist yet.
const DEFAULT_SWATCHES: [(&str, f32); 7] = [
	("Candle", 1900.0),
	("Tungsten", 2700.0),
	("Halogen", 3200.0),
	("Neutral", 4500.0),
	("Daylight", 6500.0),
	("Overcast", 7500.0),
	("Blue sky", 12000.0),
];

/// The `Swatch` struct is one named color entry in [`ProjectPalette`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(crate) struct Swatch {
	/// Human-readable name shown in the Palette dropdown and swatch hover caption.
	pub(crate) name: String,
	/// Raw [`LightColor`] stamped into the selected light(s) when picked.
	pub(crate) color: LightColor,
}

impl Swatch {
	/// Formats the swatch's technical value (`3200 K` or `#7BE0FF`) for dropdown detail columns and hover captions.
	pub(crate) fn detail(&self) -> String {
		Self::default_name(self.color)
	}

	/// Returns a default name for `color` when the user submits an empty name.
	pub(crate) fn default_name(color: LightColor) -> String {
		match color {
			LightColor::Kelvin(k) => format!("{k:.0} K"),
			LightColor::LinearSrgb(_) => color_swatch_hex(color),
		}
	}
}

/// The `ProjectPalette` struct holds the project's shared named editor color swatches in `.byte-editor/palettes.json`.
///
/// Swatches are editor-only conveniences that stamp raw [`LightColor`] values when clicked; the runtime engine never
/// loads or samples this file.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub(crate) struct ProjectPalette {
	/// Saved named color swatches, in display order.
	pub(crate) swatches: Vec<Swatch>,
}

impl Default for ProjectPalette {
	fn default() -> Self {
		Self {
			swatches: DEFAULT_SWATCHES
				.into_iter()
				.map(|(name, kelvin)| Swatch {
					name: name.to_owned(),
					color: LightColor::Kelvin(kelvin),
				})
				.collect(),
		}
	}
}

impl ProjectPalette {
	/// Reads the palette at `path`, or returns the built-in default swatches when no file exists.
	pub(crate) fn read(path: &Path) -> Result<Self, String> {
		let source = match std::fs::read_to_string(path) {
			Ok(source) => source,
			Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(Self::default()),
			Err(error) => {
				return Err(format!(
					"Project palette file '{}' couldn't be read: {error}. The most likely cause is missing read permission. Give the application read access to the file.",
					path.display()
				));
			}
		};
		serde_json::from_str(&source).map_err(|error| {
			format!(
				"Project palette file '{}' isn't valid, so the editor starts with its default swatches: {error}. The most likely cause is a hand edit that left a syntax error. Fix the file, or delete it to restore defaults.",
				path.display()
			)
		})
	}

	/// Replaces the file at `path` with this palette.
	pub(crate) fn write(&self, path: &Path) -> Result<(), String> {
		let contents = serde_json::to_vec_pretty(self).expect(
			"Project palette failed to serialize. The most likely cause is a swatch value JSON can't hold. Check the last swatch added.",
		);
		utils::file::write_atomically(path, &contents).map_err(|error| {
			format!(
				"Project palette file '{}' couldn't be written: {error}. The most likely cause is a directory without write permission. Give the application write access to the directory.",
				path.display()
			)
		})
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
			imports: BTreeMap::new(),
			import_folder: "props/".to_owned(),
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
		assert_eq!(read.import_folder, state.import_folder);
		let (read, written) = (read.camera.unwrap(), state.camera.unwrap());
		assert_eq!(read.get_position(), written.get_position());
		let view = |transform: &Transform| crate::math::direction_from_orientation(transform.get_orientation()).into_vector();
		assert!((view(&read) - view(&written)).length() < 1e-5, "it keeps its heading");
	}

	/// Returns settings that all differ from the defaults.
	fn gizmo_settings() -> GizmoSettings {
		let mut snap = SnapConfig::default();
		(snap.enabled, snap.grid) = (true, SnapGrid::World);
		Tool::ALL.into_iter().for_each(|tool| snap.set_step(tool, 2.5));
		GizmoSettings {
			tool: Tool::Rotate,
			local: true,
			snap,
		}
	}

	#[test]
	fn a_saved_step_out_of_range_counts_as_the_nearest_in_it() {
		let gizmo = read_text(r#"{ "gizmo": { "snap": { "move_step": 0, "turn_step": 1000 } } }"#)
			.unwrap()
			.gizmo;
		assert_eq!(Tool::ALL.map(|tool| gizmo.snap.step_label(tool)), ["0.01 m", "180°", "0.1×"]);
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

	#[test]
	fn project_palette_round_trips_and_falls_back_to_defaults_when_missing() {
		let path = test_path().with_file_name("palettes.json");
		assert_eq!(ProjectPalette::read(&path), Ok(ProjectPalette::default()));

		let custom = ProjectPalette {
			swatches: vec![
				Swatch {
					name: "Warm Lamp".to_owned(),
					color: LightColor::kelvin(3200.0),
				},
				Swatch {
					name: "Neon Cyan".to_owned(),
					color: LightColor::linear_srgb(0.2, 0.75, 1.0),
				},
			],
		};
		custom.write(&path).unwrap();
		assert_eq!(ProjectPalette::read(&path), Ok(custom));
		std::fs::remove_dir_all(path.parent().unwrap()).unwrap();
	}
}
