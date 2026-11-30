use std::ops::Index;

use super::*;

impl<'a> Index<&str> for Node<'a> {
	type Output = Node<'a>;

	fn index(&self, index: &str) -> &Self::Output {
		let child =
			match &self.node {
				Nodes::Scope { children, .. } => {
					children.iter().find(|child| {
						matches!(
							child.node(),
							Nodes::Scope { .. }
								| Nodes::Struct { .. } | Nodes::Member { .. }
								| Nodes::Function { .. } | Nodes::Descriptor { .. }
								| Nodes::Sampler { .. } | Nodes::Input { .. }
								| Nodes::Output { .. } | Nodes::TaskPayload { .. }
								| Nodes::Workgroup { .. }
								| Nodes::Const { .. }
						) && child.name() == Some(index)
					})
				}
				Nodes::Struct { fields, .. } => fields
					.iter()
					.find(|field| matches!(field.node(), Nodes::Member { .. }) && field.name() == Some(index)),
				_ => panic!("Cannot search  in these"),
			};

		child.unwrap_or_else(|| panic!("Not found"))
	}
}

pub(super) trait ParserIterator<'a> {
	fn next_is(&mut self, f: impl Fn(&'a str) -> bool) -> Result<&'a str, ParsingFailReasons>;
	fn next_str(&mut self, expected: &'a str) -> Result<&'a str, ParsingFailReasons>;
	fn next_identifier(&mut self) -> Result<&'a str, ParsingFailReasons>;
	/// Reads a reference to a declaration, which may be a module path. Declarations name themselves with
	/// [`ParserIterator::next_identifier`], which rejects paths.
	fn next_path(&mut self) -> Result<&'a str, ParsingFailReasons>;
}

impl<'i, 'a> ParserIterator<'a> for std::slice::Iter<'i, &'a str> {
	fn next_is(&mut self, f: impl Fn(&'a str) -> bool) -> Result<&'a str, ParsingFailReasons> {
		let token = self.next().ok_or(ParsingFailReasons::StreamEndedPrematurely)?;
		if f(token) {
			Ok(token)
		} else {
			Err(ParsingFailReasons::NotMine)
		}
	}

	fn next_str(&mut self, expected: &'a str) -> Result<&'a str, ParsingFailReasons> {
		self.next_is(|v| v == expected)
	}

	fn next_identifier(&mut self) -> Result<&'a str, ParsingFailReasons> {
		self.next_is(is_identifier)
	}

	fn next_path(&mut self) -> Result<&'a str, ParsingFailReasons> {
		self.next_is(is_path)
	}
}

fn is_identifier_char(character: char) -> bool {
	// TODO: validate number at end of identifier
	character.is_alphanumeric() || character == '_'
}

fn is_identifier(value: &str) -> bool {
	// `if`, `match`, and `for` start statements or values, so a name like `if` would read `if (c)` as a call.
	if matches!(
		value,
		"struct" | "fn" | "let" | "return" | "const" | "match" | "if" | "for" | "else" | "mod" | "use"
	) {
		return false;
	}
	value.chars().all(is_identifier_char)
}

/// Reports whether `value` names a declaration: an identifier, or identifiers joined by `::` into a module path such
/// as `lighting::brdf::ggx` or `::byte_engine::color::Color`. See [`crate::tokenizer::tokenize`], which keeps a path in one token.
pub(crate) fn is_path(value: &str) -> bool {
	// A leading `::` starts the path at the asset root.
	let value = value.strip_prefix("::").unwrap_or(value);
	// Every token is tested, so split on the character `:`, which needs no substring searcher, instead of on `::`.
	// Identifiers never hold `:`, so a path is identifiers with exactly one empty piece between each two.
	let mut pieces = value.split(':');
	loop {
		if !pieces
			.next()
			.is_some_and(|segment| !segment.is_empty() && is_identifier(segment))
		{
			return false;
		}
		match pieces.next() {
			None => return true,
			Some("") => {}
			Some(_) => return false,
		}
	}
}
