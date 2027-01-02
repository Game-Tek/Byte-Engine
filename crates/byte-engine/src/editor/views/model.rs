//! What a model's window shows beside its picture: the settings a glTF, an FBX, or a mesh part bakes with, as rows to change,
//! and the nodes to make parts of.
//!
//! A change shows at once and waits in [`Model::changes`] until the user bakes it. The editor reads the model as it would
//! be with the changes, which settles what the rows say; see [`Model::describe`].

use resource_management::asset::import::ModelPart;
use resource_management::asset::settings::{SettingChange, is_ignored, with_setting};
use crate::editor::kit::{Ask, Choice};
use resource_management::asset::import::{STANDARD_SURFACE, inline_variant};
use resource_management::asset::{ModelMaterial, ModelMaterialBinding, ModelNode, ModelParameter, ModelSource};
use serde_json::Value;

use super::changes::Changes;
use super::palette::{Kind, entity_name, resource_name};
use super::variant::{self, Kind as Holds};

/// What a setting of a model's images says while each image's own defaults give it.
const PER_IMAGE: &str = "per image";

/// The `Control` enum is how a setting's row changes it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Control {
	/// On or off.
	Switch,
	/// On, off, or left to the bake, which this says how it decides.
	Decided(&'static str),
	/// One of these, or, for a setting without a default, left out, which the first says.
	Choice(Option<&'static str>, &'static [&'static str]),
	Number,
	Text,
	/// Left to the bake, off, or a cutoff from 0 to 1, which the user types.
	Coverage,
	/// An object that's there, with settings of its own, or not, such as an impostor.
	Block,
	/// A hull set the bake generates, which its switch drops.
	Hull,
	/// The name of a hull set to generate.
	NewHull,
	/// What the material this row names draws with: the model file's own look, a variant embedded in the settings, whose rows
	/// it holds, or a variant asset.
	Material,
	/// The parent of an embedded variant.
	Parent,
	/// A parameter of an embedded variant.
	Parameter(Holds),
	/// Something the model's file says, which the row only shows.
	Fixed(&'static str),
}

/// The `Row` struct is one line of a model's settings.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Row {
	pub(crate) label: String,
	/// Where the settings hold it.
	pub(crate) path: Vec<String>,
	pub(crate) control: Control,
	/// The settings of what it picks, such as a material's embedded variant, which show in a panel of their own under it.
	pub(crate) rows: Vec<Row>,
}

impl Row {
	/// The section of the online docs that defines the setting, for [`crate::online_docs_url`].
	pub(crate) fn docs(&self) -> &'static str {
		let key = |index: usize| self.path.get(index).map_or("", String::as_str);
		match (key(0), key(1)) {
			("lods", "preserve_area") => "reference/assets#preserved-area",
			("lods", "authored") => "reference/assets#authored-detail-levels",
			("lods", "max_levels") => "reference/assets#max-levels",
			("lods", "max_error") => "reference/assets#largest-error",
			("lods", "lock_borders") => "reference/assets#lock-borders",
			("lods", _) => "reference/assets#detail-level-settings",
			("precision", _) => "reference/assets#precision",
			("lightmap_uvs", _) => "reference/assets#lightmap-uvs",
			("images", "coverage") => "reference/assets#coverage",
			("images", _) => "reference/assets#settings",
			("impostor", _) => "reference/rendering/impostors#asset-description",
			("hulls", _) if matches!(self.control, Control::Fixed(_)) => "reference/assets/hulls#authored-sets",
			("hulls", _) => "reference/assets/hulls#generated-sets",
			("asset", _) => "reference/assets#material-bindings",
			("default_resource", _) => "reference/assets#skeletal-models",
			("root_bone", _) => "reference/assets#root-bone",
			_ => "reference/assets#sidecars",
		}
	}

	/// Whether it's an entry of a list that the model's file names, such as a material.
	pub(crate) fn is_entry(&self) -> bool {
		matches!(&self.path[..], [group, _] if group == "asset" || group == "hulls")
	}

	/// The palette entry that opens the resource the setting names, or `None` for a setting that names none.
	pub(crate) fn resource(&self) -> Option<Kind> {
		let key = |index: usize| self.path.get(index).map_or("", String::as_str);
		match (key(0), key(1)) {
			_ if self.control == Control::Material => Some(Kind::Variant),
			_ if self.control == Control::Parent => Some(Kind::Variant),
			_ if self.control == Control::Parameter(Holds::Texture) => Some(Kind::Texture),
			("impostor", "material") => Some(Kind::Variant),
			("skeleton", _) => Some(Kind::MeshPreview),
			_ => None,
		}
	}
}

/// The `Group` struct is a titled block of a model's settings.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Group {
	pub(crate) title: &'static str,
	/// The key a reset removes, which brings back all the group's defaults; `None` for a group that holds more than
	/// settings with defaults.
	pub(crate) reset: Option<&'static str>,
	/// The setting that turns the whole group on, which its header holds as a switch. While it's off, the group shows no
	/// rows. `None` for a group that's always on.
	pub(crate) switch: Option<Row>,
	pub(crate) rows: Vec<Row>,
}

/// A setting a group lists: its key, its name, and how its row changes it.
type Listed = (&'static str, &'static str, Control);

const LODS: &[Listed] = &[
	("max_levels", "Max levels", Control::Number),
	("max_error", "Largest error", Control::Number),
	("lock_borders", "Lock borders", Control::Switch),
	("preserve_area", "Keep area", Control::Decided("per material")),
	("authored", "Level files", Control::Text),
];
const PRECISION: &[Listed] = &[
	("position_step", "Position step (m)", Control::Number),
	("normals", "Normals", Control::Choice(None, &["octahedral", "full"])),
];
const LIGHTMAP_UVS: &[Listed] = &[
	("source", "Source", Control::Choice(None, &["generated", "texture"])),
	("resolution", "Resolution", Control::Number),
];
const IMAGES: &[Listed] = &[
	("mips", "Mips", Control::Decided(PER_IMAGE)),
	("compression", "Compression", Control::Decided(PER_IMAGE)),
	("coverage", "Coverage", Control::Coverage),
	("cpu_readable", "CPU readable", Control::Decided(PER_IMAGE)),
];
const IMPOSTOR: &[Listed] = &[
	(
		"projection",
		"Projection",
		Control::Choice(None, &["hemi_octahedral", "octahedral"]),
	),
	("frames", "Frames", Control::Number),
	("resolution", "Resolution", Control::Number),
	("alpha_cutoff", "Alpha cutoff", Control::Number),
	("switch_size", "Switch size", Control::Number),
	("material", "Material", Control::Text),
];

/// What a material says to draw as the model's author made it.
const GENERATED: &str = "Keep original";
/// What a material with a variant in the model's settings says it draws with.
const EMBEDDED: &str = "Embedded variant";

/// The rows of the settings `key` holds.
fn rows(key: &str, settings: &[Listed]) -> Vec<Row> {
	let row = |&(name, label, control): &Listed| Row {
		label: label.to_owned(),
		path: vec![key.to_owned(), name.to_owned()],
		control,
		rows: Vec::new(),
	};
	settings.iter().map(row).collect()
}

/// The settings of `source`, in the order its window lists them. A part leaves out what's its model's, and both leave
/// out what the bake ignores.
fn groups(source: &ModelSource) -> Vec<Group> {
	let group = |title, key, settings| Group {
		title,
		reset: Some(key),
		switch: None,
		rows: rows(key, settings),
	};
	let switch = |path: &[&str], control| {
		Some(Row {
			label: "Enabled".to_owned(),
			path: path.iter().map(|key| (*key).to_owned()).collect(),
			control,
			rows: Vec::new(),
		})
	};
	let mut groups = vec![
		Group {
			switch: switch(&["lods", "enabled"], Control::Switch),
			..group("Detail levels", "lods", LODS)
		},
		group("Precision", "precision", PRECISION),
		Group {
			switch: switch(&["lightmap_uvs", "enabled"], Control::Switch),
			..group("Lightmap UVs", "lightmap_uvs", LIGHTMAP_UVS)
		},
	];
	let whole = source.part.is_none();
	if whole {
		groups.push(group("Images", "images", IMAGES));
	}

	groups.push(Group {
		title: "Impostor",
		reset: None,
		switch: switch(&["impostor"], Control::Block),
		rows: rows("impostor", IMPOSTOR),
	});

	let hull = |set: &str, control| Row {
		label: set.to_owned(),
		path: vec!["hulls".to_owned(), set.to_owned()],
		control,
		rows: Vec::new(),
	};
	let generated = source.settings["hulls"].as_object().into_iter().flatten();
	let mut hulls: Vec<_> = source.hulls.iter().map(|set| hull(set, Control::Fixed("Included"))).collect();
	hulls.extend(
		generated
			.filter(|(_, how)| !how.is_null())
			.map(|(set, _)| hull(set, Control::Hull)),
	);
	hulls.push(Row {
		label: "New hull set".to_owned(),
		path: vec!["hulls".to_owned()],
		control: Control::NewHull,
		rows: Vec::new(),
	});
	groups.push(Group {
		title: "Hulls",
		reset: None,
		switch: None,
		rows: hulls,
	});

	if !source.materials.is_empty() {
		let material = |material: &ModelMaterial| {
			let name = material.name.as_deref();
			let path = vec!["asset".to_owned(), name.unwrap_or_default().to_owned()];
			Row {
				label: name.map_or_else(|| "Unnamed".to_owned(), material_label),
				rows: variant_rows(&path, &material.binding),
				path,
				// Rules and templates hold more than rows can show, and picking something else would lose them.
				control: match (name, &material.binding) {
					(_, ModelMaterialBinding::Custom) => Control::Fixed("Custom"),
					(None, _) => Control::Fixed(GENERATED),
					(Some(_), _) => Control::Material,
				},
			}
		};
		// The settings know a material by its name, so those that share one, or have none, share a row.
		let mut rows: Vec<Row> = Vec::with_capacity(source.materials.len());
		for of in &source.materials {
			let row = material(of);
			if !rows.iter().any(|listed| listed.path == row.path) {
				rows.push(row);
			}
		}
		// First, since most visits to the settings are about the look.
		groups.insert(
			0,
			Group {
				title: "Materials",
				reset: None,
				switch: None,
				rows,
			},
		);
	}
	if source.skeletal {
		let row = |key: &str, label: &str, control| Row {
			label: label.to_owned(),
			path: vec![key.to_owned()],
			control,
			rows: Vec::new(),
		};
		groups.push(Group {
			title: "Skeleton",
			reset: None,
			switch: None,
			rows: vec![
				row(
					"default_resource",
					"Bakes as",
					Control::Choice(Some("automatic"), &["mesh", "animation"]),
				),
				row("root_bone", "Root bone", Control::Text),
				row("skeleton", "Skeleton asset", Control::Text),
			],
		});
	}
	for group in &mut groups {
		group.rows.retain(|row| !is_ignored(source.ignored, &row.path));
	}
	groups.retain(|group| !group.rows.is_empty());
	groups
}

/// The rows of the variant that `binding` embeds in the settings at `path`, or none for another binding.
fn variant_rows(path: &[String], binding: &ModelMaterialBinding) -> Vec<Row> {
	let ModelMaterialBinding::Inline { parameters, .. } = binding else {
		return Vec::new();
	};
	let row = |label: &str, keys: &[&str], control| Row {
		label: label.to_owned(),
		path: path.iter().cloned().chain(keys.iter().map(|key| (*key).to_owned())).collect(),
		control,
		rows: Vec::new(),
	};
	// A type the bake doesn't know fails it, which says so.
	let parameters = parameters.iter().filter_map(|parameter| {
		let control = Control::Parameter(Holds::of(&parameter.data_type)?);
		Some(row(&parameter.name, &["variables", &parameter.name], control))
	});
	std::iter::once(row("Parent", &["parent"], Control::Parent))
		.chain(parameters)
		.collect()
}

/// The value at `path` in `settings`, or `null` when there's none.
fn at<'a>(settings: &'a Value, path: &[String]) -> &'a Value {
	path.iter().fold(settings, |value, key| &value[key.as_str()])
}

/// Whether the own settings `source` holds have the key at `path`.
fn owns(source: &ModelSource, path: &[String]) -> bool {
	source.own.as_ref().is_some_and(|own| {
		let parent = path.split_last().map(|(key, parent)| (at(own, parent), key));
		parent.is_some_and(|(parent, key)| parent.get(key.as_str()).is_some())
	})
}

/// The `Model` struct is a glTF, an FBX, or a mesh part, as its window shows it, with what the user picked there.
pub(crate) struct Model {
	/// The model with the [`Self::changes`] made.
	pub(crate) source: ModelSource,
	/// The model as its files have it.
	saved: ModelSource,
	pub(crate) changes: Changes,
	/// The rows of [`Self::source`]'s settings.
	pub(crate) groups: Vec<Group>,
	/// The assets already made of its nodes.
	pub(crate) parts: Vec<ModelPart>,
	/// The names of the nodes ticked to make parts of.
	pub(crate) picked: Vec<String>,
	/// The files the drop that opened the window created, and those the window created since, oldest first. Empty when
	/// removing them wouldn't bring back what was there before.
	pub(crate) created: Vec<String>,
	/// The IDs of the variants its materials can draw with, once they're listed; `None` until then.
	pub(crate) variants: Option<Vec<String>>,
	/// Whether parts are being made.
	pub(crate) creating: bool,
}

impl Model {
	pub(crate) fn new(source: ModelSource, parts: Vec<ModelPart>, created: Vec<String>) -> Self {
		Self {
			groups: groups(&source),
			saved: source.clone(),
			source,
			changes: Changes::default(),
			parts,
			picked: Vec::new(),
			created,
			variants: None,
			creating: false,
		}
	}

	/// Shows the model as it was read again, with the changes made.
	pub(crate) fn describe(&mut self, source: ModelSource) {
		self.groups = groups(&source);
		self.source = source;
	}

	/// Adds a change to a setting and shows it. A removed key keeps its value until the model is read again, which finds
	/// the default. A change that leaves the settings as they're saved leaves none to bake.
	pub(crate) fn edit(&mut self, (path, value): SettingChange) {
		let keys: Vec<_> = path.iter().map(String::as_str).collect();
		// Turned back to what the model inherits, a setting needs no key of its own.
		let inherited = |value: &Value| !owns(&self.saved, &path) && at(&self.saved.settings, &path) == value;
		let own_value = value.clone().filter(|value| !inherited(value));
		// A file that can't take the change fails the check too, which says why.
		if let Ok(own) = with_setting(self.source.own.clone(), &keys, own_value.clone()) {
			self.source.own = Some(own);
		}
		if value.is_some()
			&& let Ok(settings) = with_setting(Some(self.source.settings.clone()), &keys, value.clone())
		{
			self.source.settings = settings;
		}
		if let ([group, name, keys @ ..], Some(value)) = (&path[..], &value)
			&& group == "asset"
			&& let Some(material) = (self.source.materials.iter_mut()).find(|material| material.name.as_ref() == Some(name))
		{
			bind(material, keys, value);
		}
		self.changes.add((path, own_value));
		let held = |source: &ModelSource| {
			source
				.own
				.clone()
				.filter(|own| own.as_object().is_none_or(|own| !own.is_empty()))
		};
		if !self.changes.writing() && held(&self.source) == held(&self.saved) {
			self.undo();
		} else {
			self.groups = groups(&self.source);
		}
	}

	/// Goes back to the settings the model's files have.
	pub(crate) fn undo(&mut self) {
		self.changes.clear();
		self.describe(self.saved.clone());
	}

	/// Takes the changes that were being written as saved, now that the model `id` was read with them, and shows it when
	/// no other changes were made since.
	pub(crate) fn finish_writing(&mut self, id: &str, saved: ModelSource) {
		// The first change of a model without settings of its own created its sidecar.
		if self.saved.own.is_none() && !self.created.is_empty() {
			self.created.push(format!("{id}.bead"));
		}
		self.saved = saved;
		self.changes.written();
		if self.changes.waiting().is_empty() {
			self.describe(self.saved.clone());
		}
	}

	/// Whether the model's own settings hold the key at `path`, rather than a default or an inherited value.
	pub(crate) fn owns(&self, path: &[String]) -> bool {
		owns(&self.source, path)
	}

	/// Whether `row`'s switch is on, or `None` for a row without one.
	pub(crate) fn switched(&self, row: &Row) -> Option<bool> {
		let value = at(&self.source.settings, &row.path);
		match row.control {
			Control::Switch => Some(value.as_bool().unwrap_or(false)),
			Control::Block | Control::Hull => Some(!value.is_null()),
			_ => None,
		}
	}

	/// Whether the group titled `title` shows its rows: it's on, or has no switch.
	pub(crate) fn expanded(&self, title: &str) -> bool {
		let group = self.groups.iter().find(|group| group.title == title);
		group.is_some_and(|group| group.switch.as_ref().and_then(|row| self.switched(row)).unwrap_or(true))
	}

	/// What `row` says its setting is; empty for a switch, which shows it.
	pub(crate) fn text(&self, row: &Row) -> String {
		let value = at(&self.source.settings, &row.path);
		let plain = |value: &Value| match value {
			Value::Null => "–".to_owned(),
			Value::String(text) => text.clone(),
			value => value.to_string(),
		};
		match row.control {
			Control::Switch | Control::Block | Control::Hull => String::new(),
			Control::Decided(by) => match value.as_bool() {
				Some(on) => if on { "on" } else { "off" }.to_owned(),
				None => by.to_owned(),
			},
			Control::Choice(Some(unset), _) if value.is_null() => unset.to_owned(),
			Control::Coverage => match value {
				Value::Null => PER_IMAGE.to_owned(),
				Value::Bool(false) => "off".to_owned(),
				value => plain(value),
			},
			Control::NewHull => "name".to_owned(),
			Control::Material => match self.binding(row) {
				Some(ModelMaterialBinding::Inline { .. }) => EMBEDDED.to_owned(),
				_ => self.resource(row).map_or(GENERATED.into(), resource_name).into_owned(),
			},
			Control::Parameter(holds) if holds != Holds::Texture => self
				.parameter(row)
				.map_or_else(String::new, |parameter| variant::shown(&parameter.value)),
			Control::Fixed(text) => text.to_owned(),
			_ if row.resource().is_some() => self.resource(row).map_or("–".into(), resource_name).into_owned(),
			_ => plain(value),
		}
	}

	/// The change that takes `path` out of effect: out of the model's own settings, or, when it's inherited, `null` over it.
	pub(crate) fn drop_setting(&self, path: &[String]) -> SettingChange {
		let value = if self.owns(path) { None } else { Some(Value::Null) };
		(path.to_vec(), value)
	}

	/// The change a click on `row`'s switch makes, or `None` for a row without one.
	pub(crate) fn clicked(&self, row: &Row) -> Option<SettingChange> {
		let value = at(&self.source.settings, &row.path);
		let set = |value: Value| Some((row.path.clone(), Some(value)));
		match row.control {
			Control::Switch => set((!value.as_bool().unwrap_or(false)).into()),
			Control::Block if value.is_null() => set(Value::Object(serde_json::Map::new())),
			Control::Block | Control::Hull => Some(self.drop_setting(&row.path)),
			_ => None,
		}
	}

	/// The values `row` offers, and which one it has; none for a row that takes another kind of value. A material offers
	/// the [`Self::variants`] listed so far.
	pub(crate) fn choices(&self, row: &Row) -> (Vec<Choice>, Option<usize>) {
		let choices: Vec<_> = match row.control {
			Control::Decided(by) => [by, "on", "off"].map(Choice::named).into(),
			Control::Choice(unset, values) => unset.iter().chain(values).map(|value| Choice::named(value)).collect(),
			Control::Material => {
				let variants = self.variants.iter().flatten();
				let chosen = match self.binding(row) {
					Some(ModelMaterialBinding::Variant(id)) => variants.clone().position(|of| of == id).map(|at| at + 2),
					Some(ModelMaterialBinding::Inline { .. }) => Some(1),
					_ => Some(0),
				};
				let variants = variants.map(|id| Choice {
					label: entity_name(id).to_owned(),
					detail: id.rsplit_once('/').map_or("", |(folder, _)| folder).to_owned(),
					asks: None,
				});
				return (
					[GENERATED, EMBEDDED].map(Choice::named).into_iter().chain(variants).collect(),
					chosen,
				);
			}
			Control::Coverage => {
				let value = at(&self.source.settings, &row.path);
				let cutoff = value.is_number().then(|| value.to_string());
				let chosen = if cutoff.is_some() { 2 } else { usize::from(value.is_boolean()) };
				let choices = vec![Choice::named(PER_IMAGE), Choice::named("off"), cutoff_choice(cutoff)];
				return (choices, Some(chosen));
			}
			_ => Vec::new(),
		};
		let text = self.text(row);
		let chosen = choices.iter().position(|choice| choice.label == text);
		(choices, chosen)
	}

	/// The change that gives `row` the value `index` of its [`Self::choices`], with what the user `typed` for it.
	pub(crate) fn choose(&self, row: &Row, index: usize, typed: &str) -> Option<SettingChange> {
		let set = |value: Value| Some((row.path.clone(), Some(value)));
		match row.control {
			Control::Decided(_) | Control::Coverage if index == 0 => Some(self.drop_setting(&row.path)),
			Control::Decided(_) => set((index == 1).into()),
			Control::Coverage if index == 1 => set(false.into()),
			Control::Coverage => parse_cutoff(typed).and_then(set),
			Control::Choice(Some(_), _) if index == 0 => Some((row.path.clone(), None)),
			Control::Choice(unset, values) => set((*values.get(index - unset.iter().len())?).into()),
			Control::Material if index == 0 => Some(self.drop_setting(&row.path)),
			Control::Material if index == 1 => self.embedding(row),
			Control::Material => set(serde_json::json!({ "asset": self.variants.as_ref()?.get(index - 2)? })),
			_ => None,
		}
	}

	/// The variant to embed for the material `row` names, or `None` when it has one already. It starts with
	/// the look the model file gives it, whose textures it can change, or without any, on the standard surface.
	fn embed(&self, row: &Row) -> Option<Value> {
		let material = self.material(row)?;
		if matches!(material.binding, ModelMaterialBinding::Inline { .. }) {
			return None;
		}
		let parent = if material.textures.is_empty() {
			STANDARD_SURFACE
		} else {
			&material.original
		};
		let mut variant = inline_variant(parent, material.textures.iter().cloned());
		// An asset that the folder's settings name would win over the fields beside it.
		if !self.owns(&row.path) && matches!(material.binding, ModelMaterialBinding::Variant(_)) {
			variant["asset"] = Value::Null;
		}
		Some(variant)
	}

	/// The asset ID of the resource that `row` names, or `None` while it names none, such as for a material the bake
	/// generates.
	pub(crate) fn resource(&self, row: &Row) -> Option<&str> {
		match row.control {
			Control::Material => match self.binding(row)? {
				ModelMaterialBinding::Variant(id) => Some(id),
				_ => None,
			},
			Control::Parent => match self.binding(row)? {
				ModelMaterialBinding::Inline { parent, .. } => Some(parent),
				_ => None,
			},
			Control::Parameter(_) => self.parameter(row)?.value.as_str(),
			_ => at(&self.source.settings, &row.path).as_str(),
		}
	}

	/// The material that `row`, one of its rows, is about.
	fn material(&self, row: &Row) -> Option<&ModelMaterial> {
		self.source
			.materials
			.iter()
			.find(|material| material.name.as_ref() == row.path.get(1))
	}

	/// What that material draws with.
	fn binding(&self, row: &Row) -> Option<&ModelMaterialBinding> {
		self.material(row).map(|material| &material.binding)
	}

	/// Whether `row` names a material that draws with an embedded variant.
	pub(crate) fn embeds(&self, row: &Row) -> bool {
		row.control == Control::Material && matches!(self.binding(row), Some(ModelMaterialBinding::Inline { .. }))
	}

	/// The row of the material `name`, whose card takes the files dragged over it.
	pub(crate) fn material_row(&self, name: &str) -> Option<&Row> {
		let mut rows = self.groups.iter().flat_map(|group| &group.rows);
		rows.find(|row| row.control == Control::Material && row.path.last().is_some_and(|of| of == name))
	}

	/// The change that gives the material of `row` an embedded variant that starts as its original, or `None` when it has
	/// one already.
	pub(crate) fn embedding(&self, row: &Row) -> Option<SettingChange> {
		Some((row.path.clone(), Some(self.embed(row)?)))
	}

	/// The parameter that `row` shows, of an embedded variant.
	fn parameter(&self, row: &Row) -> Option<&ModelParameter> {
		let ModelMaterialBinding::Inline { parameters, .. } = self.binding(row)? else {
			return None;
		};
		parameters.iter().find(|parameter| Some(&parameter.name) == row.path.last())
	}

	/// Each texture parameter of the embedded variants, as the rows that change them.
	pub(crate) fn texture_rows(&self) -> impl Iterator<Item = &Row> {
		let rows = self.groups.iter().flat_map(|group| &group.rows).flat_map(|row| &row.rows);
		rows.filter(|row| row.control == Control::Parameter(Holds::Texture))
	}

	/// The node's part, if there's one already.
	pub(crate) fn part(&self, node: &str) -> Option<&ModelPart> {
		self.parts.iter().find(|part| part.node == node)
	}

	/// Whether `node` can be ticked: it can be a part, and isn't one yet.
	pub(crate) fn can_pick(&self, node: &ModelNode) -> bool {
		node.problem.is_none() && self.part(&node.name).is_none()
	}

	/// Ticks the node named `name`, or clears its tick.
	pub(crate) fn pick(&mut self, name: &str) {
		match self.picked.iter().position(|picked| picked == name) {
			Some(index) => drop(self.picked.remove(index)),
			None => self.picked.push(name.to_owned()),
		}
	}

	/// Takes the parts made of the picked nodes.
	pub(crate) fn finish_creating(&mut self, parts: &[ModelPart]) {
		self.creating = false;
		if !self.created.is_empty() {
			self.created.extend(parts.iter().map(|part| part.id.clone()));
		}
		self.parts.extend_from_slice(parts);
		let made = &self.parts;
		self.picked.retain(|node| !made.iter().any(|part| part.node == *node));
	}
}

/// Shows on `material` the change that gives `keys`, under its settings, the `value`, until the model is read again, which
/// finds the parameters of another parent.
fn bind(material: &mut ModelMaterial, keys: &[String], value: &Value) {
	let text = |value: &Value| value.as_str().map(str::to_owned);
	match (keys, &mut material.binding) {
		([], binding) => {
			if let Some(id) = text(&value["asset"]) {
				*binding = ModelMaterialBinding::Variant(id);
			} else if let Some(parent) = text(&value["parent"]) {
				let parameters = material.textures.iter().map(|(name, image)| ModelParameter {
					name: name.clone(),
					data_type: "Texture2D".to_owned(),
					value: image.as_str().into(),
				});
				*binding = ModelMaterialBinding::Inline {
					parent,
					parameters: parameters.collect(),
				};
			}
		}
		([key], ModelMaterialBinding::Inline { parent, .. }) if key == "parent" => {
			*parent = text(value).unwrap_or_default();
		}
		([group, name], ModelMaterialBinding::Inline { parameters, .. }) if group == "variables" => {
			if let Some(parameter) = parameters.iter_mut().find(|parameter| parameter.name == *name) {
				parameter.value = value.clone();
			}
		}
		_ => {}
	}
}

/// The change `typed` into `row` makes, or `None` for text its setting can't take. Nothing typed brings back the default.
pub(crate) fn typed(row: &Row, typed: &str) -> Option<SettingChange> {
	let typed = typed.trim();
	let set = |value: Value| Some((row.path.clone(), Some(value)));
	match row.control {
		Control::NewHull if typed.is_empty() => None,
		Control::NewHull => {
			let mut path = row.path.clone();
			path.push(typed.to_owned());
			Some((path, Some("convex".into())))
		}
		_ if typed.is_empty() => Some((row.path.clone(), None)),
		Control::Number => {
			// A whole number stays one, which counts need.
			let whole = typed.parse::<i64>().ok().map(Value::from);
			whole.or_else(|| typed.parse::<f64>().ok().and_then(finite)).and_then(set)
		}
		Control::Text => set(typed.into()),
		Control::Parameter(holds) => holds.parse(typed).and_then(|value| set(holds.without_names(value))),
		_ => None,
	}
}

fn finite(value: f64) -> Option<Value> {
	serde_json::Number::from_f64(value).map(Value::Number)
}

/// The value of a coverage setting that the user types, with the `current` cutoff beside it, if there's one.
pub(crate) fn cutoff_choice(current: Option<String>) -> Choice {
	const RANGE: &str = "0 to 1";
	Choice {
		detail: current.unwrap_or_else(|| RANGE.to_owned()),
		asks: Some(Ask {
			hint: RANGE,
			takes: |typed| parse_cutoff(typed).is_some(),
		}),
		..Choice::named("cutoff")
	}
}

/// Reads a typed cutoff as a sidecar holds it; `None` for anything but a number from 0 to 1.
pub(crate) fn parse_cutoff(typed: &str) -> Option<Value> {
	let cutoff: f64 = typed.trim().parse().ok()?;
	(0.0..=1.0).contains(&cutoff).then(|| cutoff.into())
}

/// What a material's row calls the one a model's file calls `name`: the name as it's written, without what tools put
/// before it. Paths and namespaces, such as `/mat/`, `group|`, and `rig:`, say where the material was, not what it is.
fn material_label(name: &str) -> String {
	let mut parts = name.rsplit(['/', '|', ':']).map(str::trim);
	parts.find(|part| !part.is_empty()).unwrap_or("Unnamed").to_owned()
}

#[cfg(test)]
mod tests {
	use serde_json::json;

	use super::*;

	fn model(settings: Value, own: Option<Value>) -> Model {
		let source = ModelSource {
			part: None,
			levels: Vec::new(),
			nodes: Vec::new(),
			materials: Vec::new(),
			clips: Vec::new(),
			skeletal: true,
			hulls: vec!["cover".to_owned()],
			settings,
			own,
			ignored: &[],
		};
		Model::new(source, Vec::new(), Vec::new())
	}

	fn row<'a>(model: &'a Model, group: &str, label: &str) -> &'a Row {
		let group = model.groups.iter().find(|of| of.title == group).expect("the group shows");
		let mut rows = group.rows.iter().flat_map(|row| std::iter::once(row).chain(&row.rows));
		rows.find(|row| row.label == label).expect("the row shows")
	}

	fn switch<'a>(model: &'a Model, group: &str) -> &'a Row {
		let group = model.groups.iter().find(|of| of.title == group).expect("the group shows");
		group.switch.as_ref().expect("the group has a switch")
	}

	#[test]
	fn a_group_turned_off_shows_no_rows_until_its_turned_on() {
		let mut model = model(json!({ "lods": { "enabled": true }, "impostor": null }), None);
		assert!(model.expanded("Precision"), "a group without a switch always shows its rows");
		assert!(!model.expanded("Impostor"));

		for expanded in [false, true] {
			let edit = model.clicked(switch(&model, "Detail levels")).unwrap();
			assert_eq!(edit.0, ["lods", "enabled"]);
			model.edit(edit);
			assert_eq!(model.expanded("Detail levels"), expanded);
		}
		let edit = model.clicked(switch(&model, "Impostor")).unwrap();
		model.edit(edit);
		assert!(model.expanded("Impostor"));
	}

	#[test]
	fn a_setting_turned_back_leaves_nothing_to_bake() {
		let mut model = model(json!({ "lods": { "enabled": true, "lock_borders": false } }), None);
		let borders = row(&model, "Detail levels", "Lock borders").clone();
		for change in [model.clicked(switch(&model, "Detail levels")), model.clicked(&borders)] {
			model.edit(change.unwrap());
		}
		assert_eq!(model.changes.waiting().len(), 2);
		model.edit(model.clicked(switch(&model, "Detail levels")).unwrap());
		assert!(!model.changes.waiting().is_empty(), "the other change still waits");
		assert!(
			!model.owns(&["lods".to_owned(), "enabled".to_owned()]),
			"it goes back to the default"
		);
		model.edit(model.clicked(&borders).unwrap());
		assert!(model.changes.waiting().is_empty());
	}

	#[test]
	fn undoing_brings_back_the_saved_settings() {
		let own = json!({ "lods": { "max_levels": 3 } });
		let mut model = model(own.clone(), Some(own));
		let levels = row(&model, "Detail levels", "Max levels").clone();
		model.edit(typed(&levels, "5").unwrap());
		assert_eq!(model.text(&levels), "5");
		model.undo();
		assert_eq!(model.text(&levels), "3");
		assert!(model.changes.waiting().is_empty());
	}

	#[test]
	fn coverage_is_left_to_each_image_off_or_a_typed_cutoff_from_zero_to_one() {
		let mut model = model(json!({}), None);
		let coverage = row(&model, "Images", "Coverage").clone();
		let offered = |model: &Model| {
			let (choices, chosen) = model.choices(&coverage);
			(choices[chosen.unwrap()].label.clone(), choices[2].detail.clone())
		};
		assert_eq!(offered(&model), ("per image".to_owned(), "0 to 1".to_owned()));
		for (index, typed, value) in [(1, "", json!(false)), (2, " 0.25 ", json!(0.25)), (2, "1", json!(1.0))] {
			assert_eq!(model.choose(&coverage, index, typed).unwrap().1, Some(value));
		}
		for typed in ["1.5", "-1", "half", ""] {
			assert_eq!(model.choose(&coverage, 2, typed), None);
		}
		model.edit(model.choose(&coverage, 2, "0.25").unwrap());
		model.describe(ModelSource {
			settings: json!({ "images": { "coverage": 0.25 } }),
			..model.source.clone()
		});
		assert_eq!(offered(&model), ("cutoff".to_owned(), "0.25".to_owned()));
		assert_eq!(model.text(&coverage), "0.25");
	}

	#[test]
	fn settings_the_bake_ignores_have_no_rows() {
		let mut model = model(json!({}), Some(json!({ "lightmap_uvs": { "resolution": 128 } })));
		row(&model, "Lightmap UVs", "Resolution");

		let source = ModelSource {
			ignored: &["lightmap_uvs", "images.compression"],
			..model.source.clone()
		};
		model.describe(source);
		assert!(!model.groups.iter().any(|group| group.title == "Lightmap UVs"));
		let images = model.groups.iter().find(|group| group.title == "Images").unwrap();
		let labels: Vec<_> = images.rows.iter().map(|row| row.label.as_str()).collect();
		assert_eq!(labels, ["Mips", "Coverage", "CPU readable"]);
	}

	/// Settings that the schema leaves out are marked as errors in a code editor, though the bake takes them.
	#[compio::test]
	async fn the_model_schema_has_every_setting_with_its_default() {
		use resource_management::asset::{
			FileStorageBackend, handler::implementations::models::gltf::GLTFAssetHandler, manager::AssetManager,
		};
		use resource_management::resource::storage_backend::MemoryStorageBackend;

		let directory = std::env::temp_dir().join(format!("byte-engine-model-schema-{}", std::process::id()));
		std::fs::create_dir_all(&directory).unwrap();
		std::fs::write(directory.join("a.gltf"), br#"{ "asset": { "version": "2.0" } }"#).unwrap();
		std::fs::write(directory.join("a.gltf.bead"), b"{ impostor: {} }").unwrap();
		let mut assets = AssetManager::new(FileStorageBackend::new(directory.clone()), MemoryStorageBackend::new());
		assets.add_asset_handler(GLTFAssetHandler::default());
		let settings = assets.model("a.gltf", &[]).await.map(|model| model.settings);
		std::fs::remove_dir_all(&directory).unwrap();

		let schema: Value = serde_json::from_str(include_str!("../../../assets/schemas/model.bead.schema.json")).unwrap();
		for (group, defaults) in settings.unwrap().as_object().unwrap() {
			let listed = &schema["properties"][group];
			assert!(listed.is_object(), "{group}");
			for (key, default) in defaults.as_object().unwrap() {
				let listed = &listed["properties"][key];
				assert!(listed.is_object(), "{group}.{key}");
				// A setting without one default is decided per image or per material.
				if !default.is_null() {
					assert_eq!(&listed["default"], default, "{group}.{key}");
				}
			}
		}
	}

	#[test]
	fn a_choice_offers_its_values_and_a_picked_one_shows() {
		let mut model = model(
			json!({ "images": { "mips": null }, "precision": { "normals": "full" } }),
			None,
		);
		let labels = |choices: &[Choice]| choices.iter().map(|choice| choice.label.clone()).collect::<Vec<_>>();
		let mips = row(&model, "Images", "Mips").clone();
		let (choices, chosen) = model.choices(&mips);
		assert_eq!((labels(&choices), chosen), (["per image", "on", "off"].map(str::to_owned).into(), Some(0)));
		for (index, choice) in choices.iter().enumerate().skip(1) {
			let edit = model.choose(&mips, index, "").unwrap();
			model.edit(edit);
			assert_eq!(model.text(&mips), choice.label);
			assert_eq!(model.choices(&mips).1, Some(index));
		}
		assert_eq!(model.choose(&mips, 0, "").unwrap().1, None, "the first value leaves it to the bake");

		let normals = row(&model, "Precision", "Normals");
		let (choices, chosen) = model.choices(normals);
		assert_eq!((labels(&choices), chosen), (["octahedral", "full"].map(str::to_owned).into(), Some(1)));
		assert_eq!(model.choose(normals, 0, "").unwrap().1, Some("octahedral".into()));

		let bakes_as = row(&model, "Skeleton", "Bakes as");
		assert_eq!(model.choices(bakes_as).1, Some(0));
		assert_eq!(model.choose(bakes_as, 2, "").unwrap().1, Some("animation".into()));
	}

	#[test]
	fn a_materials_row_names_it_as_the_file_does_without_the_tools_path() {
		assert_eq!(material_label("/mat/initialShadingGroup"), "initialShadingGroup");
		assert_eq!(material_label("rig:Body_PBR_skin"), "Body_PBR_skin");
		assert_eq!(material_label("/"), "Unnamed");
	}

	#[test]
	fn a_material_offers_the_listed_variants_with_their_folders() {
		let mut model = model(json!({}), None);
		model
			.source
			.materials
			.push(seat(ModelMaterialBinding::Variant("materials/red/Leather.bema".into())));
		model.describe(model.source.clone());
		model.variants = Some(vec!["materials/Oak.bema".to_owned(), "materials/red/Leather.bema".to_owned()]);
		let seat = row(&model, "Materials", "Seat");
		let (choices, chosen) = model.choices(seat);
		let shown: Vec<_> = choices.iter().map(|of| (of.label.as_str(), of.detail.as_str())).collect();
		assert_eq!(
			shown,
			[
				("Keep original", ""),
				("Embedded variant", ""),
				("Oak", "materials"),
				("Leather", "materials/red")
			]
		);
		assert_eq!(chosen, Some(3));
		assert_eq!(
			model.choose(seat, 2, "").unwrap().1,
			Some(json!({ "asset": "materials/Oak.bema" }))
		);
	}

	/// A material with a texture of its own.
	fn seat(binding: ModelMaterialBinding) -> ModelMaterial {
		ModelMaterial {
			name: Some("Seat".to_owned()),
			binding,
			original: "sofa.glb#materials/Seat.material".to_owned(),
			textures: vec![("base_color".to_owned(), "sofa.glb#images/0".to_owned())],
		}
	}

	#[test]
	fn an_embedded_variant_shows_its_parameters_and_starts_as_the_file_has_it() {
		let mut model = model(json!({}), None);
		model.source.materials.push(seat(ModelMaterialBinding::Generated));
		model.describe(model.source.clone());
		let material = row(&model, "Materials", "Seat").clone();
		let edit = model.choose(&material, 1, "").unwrap();
		assert_eq!(
			edit.1,
			Some(json!({
				"parent": "sofa.glb#materials/Seat.material",
				"variables": { "base_color": "sofa.glb#images/0" },
			}))
		);
		model.edit(edit);
		assert_eq!(model.text(&material), "Embedded variant");
		assert!(model.choose(&material, 1, "").is_none(), "it has one already");
		let color = row(&model, "Materials", "base_color");
		assert_eq!(model.resource(color), Some("sofa.glb#images/0"));
		assert_eq!(
			model.resource(row(&model, "Materials", "Parent")),
			Some("sofa.glb#materials/Seat.material")
		);
		model.edit((color.path.clone(), Some("blue.png".into())));
		assert_eq!(model.resource(row(&model, "Materials", "base_color")), Some("blue.png"));

		model.edit(model.choose(&material, 0, "").unwrap());
		assert!(model.changes.waiting().is_empty(), "the file's own look is what was saved");
		assert_eq!(model.text(&material), "Keep original");
	}

	#[test]
	fn a_color_typed_by_name_is_kept_as_numbers() {
		let mut model = model(json!({}), None);
		let tint = ModelParameter {
			name: "tint".to_owned(),
			data_type: "vec3f".to_owned(),
			value: json!([1, 1, 1]),
		};
		model.source.materials.push(seat(ModelMaterialBinding::Inline {
			parent: "paint.bema".to_owned(),
			parameters: vec![tint],
		}));
		model.describe(model.source.clone());
		let tint = row(&model, "Materials", "tint");
		assert_eq!(model.text(tint), "1, 1, 1");
		let path = ["asset", "Seat", "variables", "tint"].map(str::to_owned);
		assert_eq!(typed(tint, "purple"), Some((path.into(), Some(json!([1, 0, 1])))));
		assert_eq!(typed(tint, "wide"), None);
	}

	#[test]
	fn typed_text_reads_as_its_setting_does() {
		let model = model(json!({}), None);
		let levels = row(&model, "Detail levels", "Max levels");
		assert_eq!(typed(levels, "3").unwrap().1, Some(json!(3)));
		assert_eq!(typed(levels, "").unwrap().1, None, "nothing typed brings back the default");
		assert_eq!(typed(levels, "many"), None);
		let set = row(&model, "Hulls", "New hull set");
		assert_eq!(
			typed(set, "body"),
			Some((vec!["hulls".to_owned(), "body".to_owned()], Some("convex".into())))
		);
		assert_eq!(typed(set, " "), None);
	}

	#[test]
	fn an_inherited_impostor_is_dropped_with_null() {
		let settings = json!({ "impostor": { "frames": 8 } });
		let inherited = model(settings.clone(), Some(json!({})));
		let enabled = switch(&inherited, "Impostor");
		assert_eq!(inherited.switched(enabled), Some(true));
		assert_eq!(inherited.text(row(&inherited, "Impostor", "Frames")), "8");
		assert_eq!(inherited.clicked(enabled).unwrap().1, Some(Value::Null));

		let own = model(settings.clone(), Some(settings));
		assert_eq!(own.clicked(switch(&own, "Impostor")).unwrap().1, None);
	}
}
