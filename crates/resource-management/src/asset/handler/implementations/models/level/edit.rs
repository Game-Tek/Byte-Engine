//! Changes to a `.level` file's text that keep everything they don't touch, comments and formatting included.
//!
//! A level's source belongs to the people who write it, so a tool that changes one entity must not reformat the rest.
//! [`LevelText`] finds where each entity's text is, and [`LevelText::with`] returns the text with components replaced
//! and entities added. It reads and writes no files; an editor pairs it with the asset manager's
//! [`read_source`](crate::asset::manager::AssetManager::read_source) and
//! [`write_source`](crate::asset::manager::AssetManager::write_source).
use std::{borrow::Cow, collections::HashMap, ops::Range};

use serde_json::Value;

use super::{ENTITY_REFERENCE, parents_first};

/// The `ComponentEdit` struct is one component to write into a level's text: a new payload for one kind of one entity.
#[derive(Clone, Debug, PartialEq)]
pub struct ComponentEdit {
	/// The entity's position in the file's `entities`, which [`LevelText::spawn_order`] gives by spawn index.
	pub entity: usize,
	/// The component's kind, such as `transform`.
	pub kind: String,
	pub payload: Value,
}

/// The `LevelText` struct lets a tool change parts of a `.level` file without rewriting the rest of it.
///
/// It finds where values start and end in one pass and checks nothing else, so it costs far less than a bake, which
/// reports what is wrong with the level. Next, read what an entity holds with [`Self::component`], and get the changed
/// text from [`Self::with`].
pub struct LevelText<'a> {
	source: &'a str,
	/// Each entity, in file order.
	entities: Vec<EntityText>,
	/// Where the bracket that closes `entities` is.
	close: usize,
	/// Whether a comma follows the last entity.
	trailing_comma: bool,
}

/// The `EntityText` struct is where one entity's text is, and the members of it that a change needs.
struct EntityText {
	text: Range<usize>,
	id: Option<Range<usize>>,
	parent: Option<Range<usize>>,
	components: Option<Range<usize>>,
}

/// What every scan that runs into unexpected text reports.
const UNREADABLE: &str = "The level's text could not be read. The most likely cause is that it isn't valid JSON5 with an `entities` array, or that its ids and parents don't form a tree. Fix the file so that it bakes.";

impl<'a> LevelText<'a> {
	/// Finds the entities of the level whose text is `source`.
	pub fn new(source: &'a str) -> Result<Self, String> {
		let mut scanner = Scanner { source, at: 0 };
		let entities = scanner.value().and_then(|root| member(source, &root, "entities"));
		let array = entities
			.filter(|entities| source[entities.clone()].starts_with('['))
			.ok_or(UNREADABLE)?;
		let mut scanner = Scanner {
			source,
			at: array.start + 1,
		};
		let mut entities = Vec::new();
		let mut trailing_comma = false;
		while scanner.next().ok_or(UNREADABLE)? != b']' {
			entities.push(scanner.entity().ok_or(UNREADABLE)?);
			trailing_comma = scanner.comma().ok_or(UNREADABLE)?;
		}
		Ok(Self {
			source,
			entities,
			close: scanner.at,
			trailing_comma,
		})
	}

	/// Returns how many entities the level holds.
	pub fn entity_count(&self) -> usize {
		self.entities.len()
	}

	/// Returns the file position of each entity by spawn index, as [`bake_level`](super::bake_level) does.
	pub fn spawn_order(&self) -> Result<Vec<usize>, String> {
		parents_first(&self.parents()?).map_err(|_| UNREADABLE.to_string())
	}

	/// Returns the file positions of the entity at position `entity` and of every entity below it, which deleting it
	/// deletes too, parents first.
	pub fn family(&self, entity: usize) -> Result<Vec<usize>, String> {
		let parents = self.parents()?;
		let mut family = vec![false; parents.len()];
		*family.get_mut(entity).ok_or(UNREADABLE)? = true;
		let mut order = self.spawn_order()?;
		// A parent comes before its children, so it's already known whether it's below the entity.
		order.retain(|&position| {
			family[position] |= parents[position].is_some_and(|parent| family[parent]);
			family[position]
		});
		Ok(order)
	}

	/// The position of each entity's parent, in file order.
	fn parents(&self) -> Result<Vec<Option<usize>>, String> {
		let mut ids = HashMap::new();
		for (index, entity) in self.entities.iter().enumerate() {
			if let Some(id) = &entity.id
				&& ids
					.insert(string_value(&self.source[id.clone()]).ok_or(UNREADABLE)?, index)
					.is_some()
			{
				return Err(UNREADABLE.to_string());
			}
		}
		let position = |parent: &Range<usize>| ids.get(&string_value(&self.source[parent.clone()])?).copied();
		self.entities
			.iter()
			.map(|entity| match &entity.parent {
				Some(parent) => position(parent).ok_or(UNREADABLE).map(Some),
				None => Ok(None),
			})
			.collect::<Result<_, _>>()
			.map_err(str::to_string)
	}

	/// Returns whether an entity has the id `id`.
	pub fn holds_id(&self, id: &str) -> bool {
		self.entities
			.iter()
			.any(|entity| self.id(entity).is_some_and(|held| held == id))
	}

	fn id(&self, entity: &EntityText) -> Option<Cow<'a, str>> {
		string_value(&self.source[entity.id.clone()?])
	}

	/// Returns the entity at position `entity` as the file writes it.
	pub fn entity(&self, entity: usize) -> Result<Value, String> {
		let entity = self.entities.get(entity).ok_or(UNREADABLE)?;
		json5::from_str(&self.source[entity.text.clone()]).map_err(|_| UNREADABLE.to_string())
	}

	/// Returns the payload of the component `kind` of the entity at position `entity`, or `None` when it has none.
	pub fn component(&self, entity: usize, kind: &str) -> Result<Option<Value>, String> {
		let entity = self.entities.get(entity).ok_or(UNREADABLE)?;
		entity
			.components
			.as_ref()
			.and_then(|components| member(self.source, components, kind))
			.map(|payload| json5::from_str(&self.source[payload]).map_err(|_| UNREADABLE.to_string()))
			.transpose()
	}

	/// Returns the text with each component of `edits` replaced, or added to its entity, without the entities at the
	/// positions `removed`, and with the entities `added` after the last one, one to a line.
	///
	/// Name each component once, and none of a removed entity. Remove an entity together with its [`Self::family`]; it's
	/// an error when an entity that stays still refers to a removed one. Comments inside what's replaced or removed are
	/// lost; all other text stays as it is.
	pub fn with(&self, edits: &[ComponentEdit], removed: &[usize], added: &[Value]) -> Result<String, String> {
		if !removed.is_empty() && !added.is_empty() {
			// The added entities go after the last one that's left, which another pass over the text finds.
			let left = self.with(edits, removed, &[])?;
			return LevelText::new(&left)?.with(&[], &[], added);
		}
		self.check_unreferenced(removed)?;
		// Text to put in place of ranges of the source, which are empty where it's only inserted.
		let mut patches = edits.iter().map(|edit| self.patch(edit)).collect::<Result<Vec<_>, _>>()?;
		patches.extend(removed.iter().map(|&entity| (self.removal(entity), String::new())));
		patches.extend(self.additions(added));
		// The sort is stable, so insertions at one place keep their order.
		patches.sort_by_key(|(range, _)| range.start);

		let grown: usize = patches.iter().map(|(_, text)| text.len()).sum();
		let mut result = String::with_capacity(self.source.len() + grown);
		let mut copied = 0;
		for (range, text) in patches {
			result.push_str(&self.source[copied..range.start]);
			result.push_str(&text);
			copied = range.end;
		}
		result.push_str(&self.source[copied..]);
		Ok(result)
	}

	/// The replacement or insertion that makes `edit`.
	fn patch(&self, edit: &ComponentEdit) -> Result<(Range<usize>, String), String> {
		let entity = self.entities.get(edit.entity).ok_or(UNREADABLE)?;
		let mut payload = String::new();
		write_inline(&edit.payload, &mut payload);
		// An added member goes right after its object's opening brace, before whatever the object holds.
		let insert = |object: &Range<usize>, text: String| {
			let start = object.start + 1;
			let comma = match (Scanner {
				source: self.source,
				at: start,
			})
			.next()
			{
				Some(b'}') => " ",
				_ => ",",
			};
			(start..start, format!(" {text}{comma}"))
		};
		let kind = Value::from(edit.kind.as_str());
		Ok(match &entity.components {
			Some(components) => match member(self.source, components, &edit.kind) {
				Some(value) => (value, payload),
				None => insert(components, format!("{kind}: {payload}")),
			},
			None => insert(&entity.text, format!("\"components\": {{ {kind}: {payload} }}")),
		})
	}

	/// Fails when an entity that stays has one of those at the positions `removed` as its parent, or refers to it from a
	/// component, since the level wouldn't bake without it.
	fn check_unreferenced(&self, removed: &[usize]) -> Result<(), String> {
		let ids: Vec<_> = removed.iter().filter_map(|&entity| self.id(&self.entities[entity])).collect();
		if ids.is_empty() {
			return Ok(());
		}
		for (position, entity) in self.entities.iter().enumerate() {
			if removed.contains(&position) {
				continue;
			}
			let parent = entity.parent.clone().and_then(|parent| string_value(&self.source[parent]));
			let mut referred = parent.filter(|parent| ids.contains(parent)).map(Cow::into_owned);
			// Few entities refer to others, so only those are parsed.
			if referred.is_none() && self.source[entity.text.clone()].contains(ENTITY_REFERENCE) {
				referred = reference_to(&self.entity(position)?, &ids);
			}
			if let Some(id) = referred {
				return Err(format!(
					"The most likely cause is that entity {position} of the file still refers to the deleted entity '{id}'. Delete that one too, or undo the deletion."
				));
			}
		}
		Ok(())
	}

	/// The text to cut to remove the entity at position `entity`: its own, the comma after it, and its lines when
	/// nothing else is on them. A comma left before the closing bracket is valid JSON5.
	fn removal(&self, entity: usize) -> Range<usize> {
		let Range { start, end } = self.entities[entity].text;
		let mut scanner = Scanner {
			source: self.source,
			at: end,
		};
		let end = if scanner.comma() == Some(true) { scanner.at } else { end };
		let rest = self.source[end..].trim_start_matches([' ', '\t']);
		let end = self.source.len() - rest.len();
		let line = self.source[..start].rfind('\n').map_or(0, |newline| newline + 1);
		let newline = ["\r\n", "\n"].into_iter().find(|newline| rest.starts_with(newline));
		match newline {
			Some(newline) if self.source[line..start].trim().is_empty() => line..end + newline.len(),
			_ => start..end,
		}
	}

	/// The insertions that add the entities `added` before the bracket that closes `entities`.
	fn additions(&self, added: &[Value]) -> Vec<(Range<usize>, String)> {
		if added.is_empty() {
			return Vec::new();
		}
		// They go on lines of their own after the last text in the array, which may be a comment.
		let end = self.source[..self.close].trim_end().len();
		let line = self.source[..self.entities.last().map_or(self.close, |last| last.text.start)]
			.rfind('\n')
			.map_or(0, |newline| newline + 1);
		let before = &self.source[line..self.entities.last().map_or(self.close, |last| last.text.start)];
		let margin = &before[..before.len() - before.trim_start().len()];
		// An entity that starts its line gives the indentation; otherwise the line holds the array, one level out.
		let starts_line = !self.entities.is_empty() && margin.len() == before.len();
		let indent = if starts_line {
			margin.to_string()
		} else {
			format!("{margin}\t")
		};

		let mut patches = Vec::with_capacity(2);
		if let Some(last) = self.entities.last()
			&& !self.trailing_comma
		{
			patches.push((last.text.end..last.text.end, ",".to_string()));
		}
		let mut text = String::new();
		for (index, entity) in added.iter().enumerate() {
			text.push('\n');
			text.push_str(&indent);
			write_inline(entity, &mut text);
			if index + 1 < added.len() || self.trailing_comma {
				text.push(',');
			}
		}
		// A bracket on the same line as the text before it moves to a line of its own.
		if !self.source[end..self.close].contains('\n') {
			text.push('\n');
			text.push_str(margin);
		}
		patches.push((end..end, text));
		patches
	}
}

/// Returns the first of `ids` that `value` refers to with an entity reference, at any depth.
fn reference_to(value: &Value, ids: &[Cow<str>]) -> Option<String> {
	match value {
		Value::Array(values) => values.iter().find_map(|value| reference_to(value, ids)),
		Value::Object(fields) => match fields.get(ENTITY_REFERENCE) {
			Some(Value::String(id)) if ids.contains(&Cow::Borrowed(id.as_str())) => Some(id.clone()),
			_ => fields.values().find_map(|value| reference_to(value, ids)),
		},
		_ => None,
	}
}

/// Writes `value` to `out` on one line, spaced as people write level files.
fn write_inline(value: &Value, out: &mut String) {
	match value {
		Value::Array(values) => {
			out.push('[');
			for (index, value) in values.iter().enumerate() {
				if index > 0 {
					out.push_str(", ");
				}
				write_inline(value, out);
			}
			out.push(']');
		}
		Value::Object(fields) if !fields.is_empty() => {
			out.push_str("{ ");
			for (index, (key, value)) in fields.iter().enumerate() {
				if index > 0 {
					out.push_str(", ");
				}
				out.push_str(&Value::from(key.as_str()).to_string());
				out.push_str(": ");
				write_inline(value, out);
			}
			out.push_str(" }");
		}
		value => out.push_str(&value.to_string()),
	}
}

/// Returns where the value of the member `name` of the object at `object` is, or `None` when it has none.
fn member(source: &str, object: &Range<usize>, name: &str) -> Option<Range<usize>> {
	if !source[object.clone()].starts_with('{') {
		return None;
	}
	let mut scanner = Scanner {
		source,
		at: object.start + 1,
	};
	while scanner.next()? != b'}' {
		let key = scanner.key()?;
		let value = scanner.value()?;
		if key == name {
			return Some(value);
		}
		scanner.comma()?;
	}
	None
}

/// Returns the text that the JSON5 string `literal` stands for, or `None` when it's no string.
fn string_value(literal: &str) -> Option<Cow<'_, str>> {
	if !literal.starts_with(['"', '\'']) {
		return None;
	}
	Some(match literal.contains('\\') {
		false => Cow::Borrowed(&literal[1..literal.len() - 1]),
		true => Cow::Owned(json5::from_str(literal).ok()?),
	})
}

/// The `Scanner` struct finds where the values of a JSON5 text start and end, which the `json5` crate doesn't report.
///
/// It steps over a value by its strings, comments, and brackets alone, so it's fast, and it doesn't check the value.
/// Every method returns `None` when the text ends or isn't what it expects.
///
/// Levels run to tens of megabytes and most saves come from unoptimized builds, so the methods pass runs of bytes with
/// [`Self::skip`] rather than look at each one.
struct Scanner<'a> {
	source: &'a str,
	/// The byte the scanner is at, always at the start of a character.
	at: usize,
}

/// Tells of each byte whether a scan can pass it without looking closer.
type Skipped = [bool; 256];

/// Whether a scan skips each byte: `listed` for those in `bytes`, and the opposite for the rest.
const fn skipped(bytes: &[u8], listed: bool) -> Skipped {
	let mut skipped = [!listed; 256];
	let mut index = 0;
	while index < bytes.len() {
		skipped[bytes[index] as usize] = listed;
		index += 1;
	}
	skipped
}

/// The ASCII bytes that JSON5 takes as whitespace.
const BLANK: &Skipped = &skipped(b" \t\n\r\x0b\x0c", true);
/// Inside an object or array, what isn't a string, comment, or bracket. A run ends at an ASCII byte, so never inside a
/// character.
const NESTED: &Skipped = &skipped(b"\"'{}[]/", false);
const DOUBLE_QUOTED: &Skipped = &skipped(b"\"\\", false);
const SINGLE_QUOTED: &Skipped = &skipped(b"'\\", false);

impl<'a> Scanner<'a> {
	/// Passes the bytes that `skipped` allows.
	fn skip(&mut self, skipped: &Skipped) {
		let bytes = self.source.as_bytes();
		// A local index keeps this loop short in unoptimized builds too.
		let mut at = self.at;
		while at < bytes.len() && skipped[bytes[at] as usize] {
			at += 1;
		}
		self.at = at;
	}

	fn byte(&self) -> Option<u8> {
		self.source.as_bytes().get(self.at).copied()
	}

	/// Skips whitespace and comments, and returns the byte after them without passing it.
	fn next(&mut self) -> Option<u8> {
		loop {
			self.skip(BLANK);
			match self.byte()? {
				b'/' if self.comment()? => {}
				byte if byte.is_ascii() => return Some(byte),
				byte => {
					// JSON5 also takes the byte order mark and Unicode's spaces as whitespace.
					let first = self.source[self.at..].chars().next()?;
					if !first.is_whitespace() && first != '\u{feff}' {
						return Some(byte);
					}
					self.at += first.len_utf8();
				}
			}
		}
	}

	/// Passes the comment at the scanner, and returns whether there was one.
	fn comment(&mut self) -> Option<bool> {
		let rest = &self.source.as_bytes()[self.at..];
		if rest.starts_with(b"//") {
			// JSON5 also ends lines with a carriage return and two Unicode separators.
			let ends = ['\n', '\r', '\u{2028}', '\u{2029}'];
			self.at += self.source[self.at..].find(ends).unwrap_or(rest.len());
		} else if rest.starts_with(b"/*") {
			self.at += 2 + self.source[self.at + 2..].find("*/")? + 2;
		} else {
			return Some(false);
		}
		Some(true)
	}

	/// Passes the string whose opening `quote` is at the scanner.
	fn string(&mut self, quote: u8) -> Option<()> {
		self.at += 1;
		let text = if quote == b'"' { DOUBLE_QUOTED } else { SINGLE_QUOTED };
		loop {
			self.skip(text);
			match self.byte()? {
				// An escaped quote doesn't end the string. What else follows a backslash passes as text.
				b'\\' => self.at += 2,
				_ => {
					self.at += 1;
					return Some(());
				}
			}
		}
	}

	/// Passes the next value, and returns where it is.
	fn value(&mut self) -> Option<Range<usize>> {
		self.next()?;
		let start = self.at;
		let mut depth = 0u32;
		loop {
			if depth > 0 {
				self.skip(NESTED);
			}
			match self.byte()? {
				quote @ (b'"' | b'\'') => self.string(quote)?,
				b'{' | b'[' => {
					depth += 1;
					self.at += 1;
					continue;
				}
				b'}' | b']' if depth > 0 => {
					depth -= 1;
					self.at += 1;
				}
				// The comma or bracket after a number or word ends it.
				b'}' | b']' | b',' if depth == 0 => break,
				b'/' if self.comment()? => continue,
				_ => {
					self.at += 1;
					// A number or word goes on until whitespace, or one of the above.
					let ends = |byte: u8| byte.is_ascii_whitespace() || matches!(byte, b',' | b'}' | b']' | b'/');
					if depth > 0 || !self.byte().is_none_or(ends) {
						continue;
					}
				}
			}
			if depth == 0 {
				break;
			}
		}
		(self.at > start).then_some(start..self.at)
	}

	/// Passes the next member's key and the colon after it, and returns the key.
	fn key(&mut self) -> Option<Cow<'a, str>> {
		let first = self.next()?;
		let start = self.at;
		let quoted = matches!(first, b'"' | b'\'');
		if quoted {
			self.string(first)?;
		} else {
			let ends = |character: char| character.is_whitespace() || matches!(character, ':' | '/');
			self.at += self.source[start..].find(ends)?;
		}
		let text = &self.source[start..self.at];
		if self.next()? != b':' {
			return None;
		}
		self.at += 1;
		if quoted {
			return string_value(text);
		}
		Some(match text.contains('\\') {
			false => Cow::Borrowed(text),
			true => Cow::Owned(json5::from_str(&format!("\"{text}\"")).ok()?),
		})
	}

	/// Passes the next value, which must be an entity, and returns where it and its members are.
	fn entity(&mut self) -> Option<EntityText> {
		if self.next()? != b'{' {
			return None;
		}
		let start = self.at;
		self.at += 1;
		let (mut id, mut parent, mut components) = (None, None, None);
		while self.next()? != b'}' {
			let key = self.key()?;
			let value = self.value()?;
			match key.as_ref() {
				"id" => id = Some(value),
				"parent" => parent = Some(value),
				"components" => components = Some(value),
				_ => {}
			}
			self.comma()?;
		}
		self.at += 1;
		Some(EntityText {
			text: start..self.at,
			id,
			parent,
			components,
		})
	}

	/// Passes the comma after a value, and returns whether there was one. Without one, the bracket that closes the
	/// value's object or array must follow.
	fn comma(&mut self) -> Option<bool> {
		match self.next()? {
			b',' => {
				self.at += 1;
				Some(true)
			}
			b'}' | b']' => Some(false),
			_ => None,
		}
	}
}

#[cfg(test)]
mod tests {
	use serde_json::json;

	use super::{super::bake_level, *};

	fn edit(entity: usize, kind: &str, payload: Value) -> ComponentEdit {
		ComponentEdit {
			entity,
			kind: kind.to_string(),
			payload,
		}
	}

	/// Applies the changes, and checks that the result still bakes.
	fn changed(source: &str, edits: &[ComponentEdit], added: &[Value]) -> String {
		let text = LevelText::new(source).unwrap().with(edits, &[], added).unwrap();
		bake_level(text.as_bytes()).unwrap_or_else(|error| panic!("{error}\n{text}"));
		text
	}

	const LEVEL: &str = r#"// A room } with "quotes" in a comment.
{
	'$schema': "level.schema.json",
	entities: [
		{
			// Keeps the ceiling up, doesn't it?
			id: "post", /* ] */
			components: {
				name: "it's a \"post\" }",
				transform: { position: [1, 2, 3] }, // in meters
			},
		},
		{ "components": { "name": "bare" } },
		{ id: 'group' },
	], // the end
}
"#;

	#[test]
	fn a_level_without_changes_keeps_its_text() {
		assert_eq!(changed(LEVEL, &[], &[]), LEVEL);
	}

	#[test]
	fn a_replaced_component_changes_only_its_payload() {
		let payload = json!({ "position": [4.5, 2, 3] });
		let text = changed(LEVEL, &[edit(0, "transform", payload.clone())], &[]);
		assert_eq!(
			text,
			LEVEL.replace("{ position: [1, 2, 3] }", r#"{ "position": [4.5, 2, 3] }"#)
		);
		assert_eq!(
			LevelText::new(&text).unwrap().component(0, "transform").unwrap(),
			Some(payload)
		);
	}

	#[test]
	fn a_missing_component_is_added_to_its_entity() {
		let edits = [
			edit(2, "waypoint", json!({})),
			edit(1, "transform", json!({ "scale": [2, 2, 2] })),
		];
		let text = changed(LEVEL, &edits, &[]);
		let text = LevelText::new(&text).unwrap();
		assert_eq!(text.component(1, "transform").unwrap(), Some(json!({ "scale": [2, 2, 2] })));
		assert_eq!(text.component(1, "name").unwrap(), Some(json!("bare")));
		assert_eq!(text.component(2, "waypoint").unwrap(), Some(json!({})));
		assert_eq!(text.component(2, "transform").unwrap(), None);
		let empty = changed(
			"{ entities: [{}, { components: {} }] }",
			&[edit(0, "name", json!("a")), edit(1, "name", json!("b"))],
			&[],
		);
		assert_eq!(
			LevelText::new(&empty).unwrap().component(1, "name").unwrap(),
			Some(json!("b"))
		);
	}

	#[test]
	fn added_entities_follow_the_last_one_on_lines_of_their_own() {
		let added = [json!({ "components": { "name": "new" } }), json!({ "id": "last" })];
		let text = changed(LEVEL, &[], &added);
		let new =
			"\t\t{ id: 'group' },\n\t\t{ \"components\": { \"name\": \"new\" } },\n\t\t{ \"id\": \"last\" },\n\t], // the end";
		assert_eq!(text, LEVEL.replace("\t\t{ id: 'group' },\n\t], // the end", new));

		// A comment after the last entity stays with it, and a missing comma is added before the comment.
		let source = "{\n\t\"entities\": [\n\t\t{ \"id\": \"a\" } // first\n\t]\n}\n";
		assert_eq!(
			changed(source, &[], &added[1..]),
			"{\n\t\"entities\": [\n\t\t{ \"id\": \"a\" }, // first\n\t\t{ \"id\": \"last\" }\n\t]\n}\n"
		);
		for empty in [
			"{ entities: [] }",
			"{\n\tentities: [\n\t],\n}",
			"{\n\tentities: [ // none\n\t],\n}",
		] {
			let text = changed(empty, &[], &added);
			assert_eq!(LevelText::new(&text).unwrap().entities.len(), 2, "{text}");
		}
	}

	#[test]
	fn an_entity_can_change_in_the_text_that_adds_one() {
		let source = "{ entities: [{ components: { transform: {} } }] }";
		let text = changed(
			source,
			&[edit(0, "transform", json!({ "position": [1, 0, 0] }))],
			&[json!({})],
		);
		assert_eq!(
			text,
			"{ entities: [{ components: { transform: { \"position\": [1, 0, 0] } } },\n\t{}\n] }"
		);
	}

	#[test]
	fn text_that_is_no_level_is_rejected() {
		for source in [
			"",
			"[]",
			"{}",
			"{ entities: {} }",
			"{ entities: [{ ",
			"{ entities: [{} {}] }",
			"{ entities: ['a",
		] {
			assert!(LevelText::new(source).is_err(), "{source}");
		}
	}

	#[test]
	fn the_spawn_order_is_the_one_a_bake_gives() {
		let children_first = r#"{ entities: [
			{ parent: 'b\u0061se', components: { transform: {} } },
			{ "id": "top", "parent": "base" },
			{ id: "base" }, // spawns first
			{ parent: "top" },
		] }"#;
		for source in [children_first, "{ entities: [{}, { id: 'a' }, {}] }", "{ entities: [] }"] {
			let text = LevelText::new(source).unwrap();
			assert_eq!(
				text.spawn_order().unwrap(),
				bake_level(source.as_bytes()).unwrap().2,
				"{source}"
			);
		}
		for source in [
			"{ entities: [{ parent: 'nobody' }] }",
			"{ entities: [{ id: 'a', parent: 'b' }, { id: 'b', parent: 'a' }] }",
			"{ entities: [{ id: 'a' }, { id: 'a' }, { parent: 'a' }] }",
		] {
			assert!(LevelText::new(source).unwrap().spawn_order().is_err(), "{source}");
		}
	}

	#[test]
	fn a_removed_entity_takes_its_comma_and_its_line() {
		let source = "{ entities: [\n\t{ id: 'a' }, // first\n\t{ id: 'b' },\n\t{ id: 'c' }\n] }";
		let text = LevelText::new(source).unwrap();
		let left = |removed: &[usize], added: &[Value]| {
			let left = text.with(&[], removed, added).unwrap();
			bake_level(left.as_bytes()).unwrap_or_else(|error| panic!("{error}\n{left}"));
			left
		};
		assert_eq!(left(&[1], &[]), source.replace("\t{ id: 'b' },\n", ""));
		assert_eq!(
			left(&[0], &[]),
			source.replace("{ id: 'a' }, ", ""),
			"a comment beside it stays"
		);
		assert_eq!(left(&[2], &[]), source.replace("\t{ id: 'c' }\n", ""));
		let added = left(&[0, 1, 2], &[json!({ "id": "d" })]);
		assert_eq!(LevelText::new(&added).unwrap().entity(0).unwrap(), json!({ "id": "d" }));
		let added = left(&[2], &[json!({ "id": "d" })]);
		assert_eq!(LevelText::new(&added).unwrap().entity(2).unwrap(), json!({ "id": "d" }));
		let line = LevelText::new("{ entities: [{ id: 'a' }, {}, {}] }").unwrap();
		assert_eq!(line.with(&[], &[1, 2], &[]).unwrap(), "{ entities: [{ id: 'a' }, ] }");
	}

	#[test]
	fn a_family_is_an_entity_and_everything_below_it() {
		let text =
			LevelText::new("{ entities: [{ parent: 'b' }, { id: 'a' }, { id: 'b', parent: 'a' }, {}, { parent: 'a' }] }")
				.unwrap();
		assert_eq!(text.family(1).unwrap(), [1, 2, 0, 4]);
		assert_eq!(text.family(2).unwrap(), [2, 0]);
		assert_eq!(text.family(3).unwrap(), [3]);
	}

	#[test]
	fn an_entity_others_refer_to_cannot_leave_them_behind() {
		let source = "{ entities: [{ id: 'a' }, { components: { link: { to: [{ $entity: 'a' }] } } }, { parent: 'a' }] }";
		let text = LevelText::new(source).unwrap();
		assert!(
			text.with(&[], &[0, 2], &[]).unwrap_err().contains("'a'"),
			"a component refers to it"
		);
		assert!(
			text.with(&[], &[0, 1], &[]).unwrap_err().contains("'a'"),
			"a child belongs to it"
		);
		assert!(text.with(&[], &[0, 1, 2], &[]).is_ok());
	}
}
