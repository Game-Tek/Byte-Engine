//! What the palette's New level, New material, and New variant commands write into the folder picked for them, under the
//! name typed.
//!
//! The pure functions here build the IDs and source text; [`create`] reads what it needs from the application's
//! sources and writes the result through the inspector, which creates the folder when it doesn't exist.

use resource_management::asset::{
	Asset,
	import::{file_stem, free_stem, is_texture},
	rename::split_name,
};
use resource_management::ResourceId;
use resource_management::processing::processors::image::guess_semantic_from_name;
use serde_json::{Value, json};

use super::views::palette::{self, Create};
use crate::inspector::{DefaultInspector, MaterialHeader};

impl Create {
	/// The extensions of the files it writes, which share a name; the first is the asset's.
	pub(super) fn extensions(&self) -> &'static [&'static str] {
		match self {
			Self::Level => &["level"],
			Self::Material => &["bema", "bemx"],
			Self::Variant(_) => &["bema"],
		}
	}

	/// The ID it gets in `folder`, as `/` or a folder ID such as `levels/`, for the typed `name`, without the characters
	/// a file name can't have. An empty name gives `untitled` or `<material> variant`, and a name one of the `sources`
	/// has gets a number.
	pub(super) fn id<'a>(&self, folder: &str, name: &str, sources: impl Iterator<Item = &'a str> + Clone) -> String {
		let extension = self.extensions()[0];
		let unnamed = match self {
			Self::Level | Self::Material => "untitled".to_owned(),
			Self::Variant(parent) => format!("{} variant", palette::entity_name(parent)),
		};
		// A name typed with its extension means the same file.
		let name = name.trim();
		let name = name.strip_suffix(extension).and_then(|name| name.strip_suffix('.')).unwrap_or(name);
		let stem = free_stem(folder, &file_stem(name, &unnamed), |stem| {
			self.extensions().iter().any(|extension| {
				// Names that differ only in case are one file on macOS and Windows.
				let id = format!("{stem}.{extension}").to_lowercase();
				sources.clone().any(|source| source.to_lowercase() == id)
			})
		});
		format!("{stem}.{extension}")
	}
}

/// The entry that gives the asset `id` the typed `name`, which gets a number when one of `taken` has it. Its label is the
/// new ID. An empty name keeps the one there is.
pub(super) fn renamed(id: &str, name: &str, taken: &[palette::Entry]) -> palette::Entry {
	let (folder, old, end) = split_name(id);
	let name = name.trim();
	// A name typed with its extension means the same file.
	let wanted = file_stem(name.strip_suffix(end).unwrap_or(name), old);
	let stem = free_stem(folder, &wanted, |stem| {
		let new = format!("{stem}{end}");
		// Names that differ only in case are one file on macOS and Windows.
		!new.eq_ignore_ascii_case(id) && taken.iter().any(|entry| entry.label.eq_ignore_ascii_case(&new))
	});
	let new = format!("{stem}{end}");
	let detail = if split_name(&new).1 != wanted {
		"That name is taken".to_owned()
	} else {
		name_change(id, &new).unwrap_or_else(|| format!("Renames {}", &id[folder.len()..]))
	};
	palette::Entry {
		detail,
		..palette::Entry::new(new, palette::Kind::NewName)
	}
}

/// What to tell the user about calling the file `old` by the name `new`, when there's more to it than the name. What an
/// image holds, such as normals, is told from the end of its name.
pub(super) fn name_change(old: &str, new: &str) -> Option<String> {
	if old == new {
		return Some("This is its name now".to_owned());
	}
	let [before, after] = [old, new].map(|id| guess_semantic_from_name(ResourceId::new(id).get_base()));
	(is_texture(old.as_ref()) && before != after).then(|| "Changes how the image is read, which its name tells".to_owned())
}

/// Writes what `what` names into `folder`, as `/` or a folder ID such as `levels/`, under `name`; see [`Create::id`]. It
/// never replaces a source. Returns its ID and what's edited next: a new material's graph, or the new variant.
pub(super) fn create(
	inspector: &DefaultInspector,
	what: &Create,
	folder: &str,
	name: &str,
) -> Result<(String, Option<palette::Entry>), String> {
	let mut sources = Vec::new();
	for extension in what.extensions() {
		sources.extend(inspector.source_assets(extension)?);
	}
	let id = what.id(folder, name, sources.iter().map(String::as_str));
	let next = match what {
		Create::Level => {
			inspector.write_source_asset(&id, EMPTY_LEVEL)?;
			None
		}
		Create::Material => {
			let graph = format!("{}.bemx", id.strip_suffix(".bema").unwrap_or(&id));
			// The graph goes first, so the material's bake finds it.
			inspector.write_source_asset(&graph, EMPTY_GRAPH)?;
			inspector.write_source_asset(&id, material_source(&graph))?;
			Some(palette::Entry::new(graph, palette::Kind::Graph))
		}
		Create::Variant(parent) => {
			let source = variant_source(parent, &read_material(inspector, parent)?)?;
			inspector.write_source_asset(&id, source)?;
			Some(palette::Entry::new(id.clone(), palette::Kind::Variant))
		}
	};
	Ok((id, next))
}

/// The root materials among `assets` matching pre-parsed `headers`, with the IDs of their graphs.
pub(super) fn root_materials<'a>(
	assets: &'a [Asset],
	headers: &'a [MaterialHeader],
) -> impl Iterator<Item = (&'a Asset, &'a str)> {
	assets.iter().filter_map(move |asset| {
		let header = headers.iter().find(|header| header.id == asset.id)?;
		Some((asset, header.graph.as_deref()?))
	})
}

/// The variants among `assets` matching pre-parsed `headers`.
pub(super) fn variants<'a>(assets: &'a [Asset], headers: &'a [MaterialHeader]) -> impl Iterator<Item = &'a Asset> {
	assets.iter().filter(move |asset| {
		headers
			.iter()
			.any(|header| header.id == asset.id && header.is_variant)
	})
}

/// The `Decal`-domain materials and variants among `assets` matching pre-parsed `headers`.
pub(super) fn decal_materials<'a>(assets: &'a [Asset], headers: &'a [MaterialHeader]) -> impl Iterator<Item = &'a Asset> {
	assets.iter().filter(move |asset| {
		headers
			.iter()
			.any(|header| header.id == asset.id && header.is_decal)
	})
}

/// Parses a `.bema` source from raw UTF-8 bytes.
pub(super) fn parse_material(id: &str, bytes: &[u8]) -> Result<Value, String> {
	let text = std::str::from_utf8(bytes).map_err(|_| {
		format!(
			"Material '{id}' isn't text. The most likely cause is a binary file named as a material. Save it as UTF-8 JSON5."
		)
	})?;
	resource_management::asset::parse_json(text).map_err(|error| {
		format!(
			"Material '{id}' couldn't be read. The most likely cause is a syntax error in the file: {error}. Fix the file's JSON5."
		)
	})
}

/// Reads and parses the `.bema` source `id` via `inspector`.
pub(super) fn read_material(inspector: &DefaultInspector, id: &str) -> Result<Value, String> {
	let bytes = inspector.read_source_asset(id)?;
	parse_material(id, &bytes)
}

/// The graph of `material`, a parsed `.bema` source, when it's a root material: one without a `parent`.
#[cfg(test)]
fn root_graph(material: &Value) -> Option<String> {
	if material.get("parent").is_some() {
		return None;
	}
	material.get("graph")?.as_str().map(str::to_owned)
}

/// The source of a level with no entities, which a new level starts as.
const EMPTY_LEVEL: &str = "{\n\t\"entities\": []\n}\n";

/// The source of a graph with only its surface node, whose inputs keep their defaults, which a new material's graph
/// starts as.
const EMPTY_GRAPH: &str = "{\n\tnodes: [\n\t\t{ name: \"surface\", node: \"surface\" },\n\t],\n}\n";

/// The source of a root material in the `World` domain, with no parameters, whose surface the graph `graph` computes.
fn material_source(graph: &str) -> String {
	pretty(&json!({ "domain": "World", "graph": graph, "variables": [] }))
}

/// The source of a variant of the root material `parent`, whose parsed source is `material`, that gives each of the
/// material's parameters the material's own value, so it bakes as the material does until a value changes.
fn variant_source(parent: &str, material: &Value) -> Result<String, String> {
	let variables = material.get("variables").and_then(Value::as_array).ok_or_else(|| {
		format!("Material '{parent}' has no `variables` array. The most likely cause is a material written by hand without one. Give it a `variables` array, even an empty one.")
	})?;
	let variables: Vec<Value> = variables
		.iter()
		.map(|variable| json!({ "name": variable.get("name"), "value": variable.get("value") }))
		.collect();
	Ok(pretty(&json!({ "parent": parent, "variables": variables })))
}

/// `value` as JSON indented with tabs, as the engine's sources are, which `.bema` files, being JSON5, read.
pub(super) fn pretty(value: &Value) -> String {
	use serde::Serialize;
	let mut text = Vec::new();
	let formatter = serde_json::ser::PrettyFormatter::with_indent(b"\t");
	value
		.serialize(&mut serde_json::Serializer::with_formatter(&mut text, formatter))
		.expect("A JSON value always serializes.");
	text.push(b'\n');
	String::from_utf8(text).expect("Serialized JSON is UTF-8.")
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn a_typed_name_becomes_a_free_file_name() {
		let sources = ["levels/cave.level", "wood.bemx", "untitled.level"];
		let id = |what: &Create, folder: &str, name: &str| what.id(folder, name, sources.into_iter());
		assert_eq!(id(&Create::Level, "levels/", " Arena "), "levels/Arena.level");
		assert_eq!(id(&Create::Level, "levels/", "arena.level"), "levels/arena.level");
		assert_eq!(id(&Create::Level, "/", "cave"), "cave.level", "the other folder has the name");
		assert_eq!(id(&Create::Level, "levels/", "Cave"), "levels/Cave 2.level");
		assert_eq!(id(&Create::Level, "/", ""), "untitled 2.level");
		assert_eq!(id(&Create::Level, "/", "../a:b"), "_a_b.level");
		assert_eq!(id(&Create::Material, "/", "wood"), "wood 2.bema", "its graph's name is taken");
		let variant = Create::Variant("props/paint.bema".to_owned());
		assert_eq!(id(&variant, "/", "wood"), "wood.bema");
		assert_eq!(id(&variant, "/", ""), "paint variant.bema");
	}

	#[test]
	fn a_new_material_names_its_graph_and_declares_no_parameters() {
		let material = resource_management::asset::parse_json(&material_source("m/untitled.bemx")).unwrap();
		assert_eq!(
			material,
			json!({ "domain": "World", "graph": "m/untitled.bemx", "variables": [] })
		);
		assert_eq!(root_graph(&material).as_deref(), Some("m/untitled.bemx"));
		resource_management::formats::bemx::json::parse(EMPTY_GRAPH).expect("the new graph is valid");
	}

	#[test]
	fn a_variant_starts_with_its_materials_values_and_isnt_a_root() {
		let material = json!({
			"domain": "World",
			"graph": "paint.bemx",
			"variables": [
				{ "name": "color", "data_type": "vec3f", "value": [0.5, 0.5, 0.5], "type": "Dynamic" },
				{ "name": "albedo", "data_type": "Texture2D", "value": "rock.png" },
			],
		});
		let variant = resource_management::asset::parse_json(&variant_source("paint.bema", &material).unwrap()).unwrap();
		assert_eq!(
			variant,
			json!({
				"parent": "paint.bema",
				"variables": [{ "name": "color", "value": [0.5, 0.5, 0.5] }, { "name": "albedo", "value": "rock.png" }],
			})
		);
		assert_eq!(root_graph(&variant), None);
		assert!(variant_source("paint.bema", &json!({ "graph": "paint.bemx" })).is_err());
	}
}
