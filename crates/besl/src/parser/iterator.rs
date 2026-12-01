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

/// The deepest chain of nested parses the parser accepts. Each dispatch to alternative parsers, statement, block,
/// `match`, match arm, and module goes one level deeper, so a nested `if` takes two levels and a binary operator three.
/// Parsing recurses once per level, and in an unoptimized build a 2 MiB thread stack overflows past about 400 levels
/// of nested statements. The deepest program the linker's nesting limit accepts takes about 190 levels.
const MAX_NESTING_DEPTH: u32 = 256;

/// The `Tokens` struct is the parser's cursor over a token stream. Parsers take it by value and return where they
/// stopped, so trying an alternative is a cheap clone. It also carries how deeply the syntax being parsed is nested,
/// so recursion stays bounded.
///
/// Create it with [`Tokens::new`] over the output of [`crate::tokenizer::tokenize`]. Parsers that recurse call
/// [`Tokens::descend`] before the nested parse and [`Tokens::ascend`] on the cursor it returns.
#[derive(Clone, Debug)]
pub(crate) struct Tokens<'i, 'a> {
	tokens: std::slice::Iter<'i, &'a str>,
	/// How many nested parses enclose the cursor.
	depth: u32,
}

impl<'i, 'a> Tokens<'i, 'a> {
	/// Starts a cursor at the first of `tokens`, outside any nesting.
	pub(crate) fn new(tokens: &'i [&'a str]) -> Self {
		Self {
			tokens: tokens.iter(),
			depth: 0,
		}
	}

	/// Returns the tokens not read yet.
	pub(crate) fn as_slice(&self) -> &'i [&'a str] {
		self.tokens.as_slice()
	}

	/// Returns how many tokens are left.
	pub(crate) fn len(&self) -> usize {
		self.tokens.len()
	}

	/// Returns this cursor one nesting level deeper, for a parse nested inside the current one. Past
	/// [`MAX_NESTING_DEPTH`] it returns [`ParsingFailReasons::NestedTooDeeply`], which every parser passes on instead
	/// of trying an alternative.
	pub(crate) fn descend(&self) -> Result<Self, ParsingFailReasons> {
		if self.depth >= MAX_NESTING_DEPTH {
			return Err(ParsingFailReasons::NestedTooDeeply {
				limit: MAX_NESTING_DEPTH,
			});
		}
		Ok(Self {
			tokens: self.tokens.clone(),
			depth: self.depth + 1,
		})
	}

	/// Runs `parse` one nesting level deeper, and returns what it parsed with the cursor back at this level. See
	/// [`Tokens::descend`].
	pub(crate) fn nested<T>(
		&self,
		parse: impl FnOnce(Self) -> Result<(T, Self), ParsingFailReasons>,
	) -> Result<(T, Self), ParsingFailReasons> {
		let (parsed, rest) = parse(self.descend()?)?;
		Ok((parsed, self.ascend(rest)))
	}

	/// Returns `nested`, a cursor a nested parse returned, back at this cursor's nesting level.
	pub(crate) fn ascend(&self, nested: Self) -> Self {
		Self {
			tokens: nested.tokens,
			depth: self.depth,
		}
	}
}

impl<'i, 'a> Iterator for Tokens<'i, 'a> {
	type Item = &'i &'a str;

	fn next(&mut self) -> Option<Self::Item> {
		self.tokens.next()
	}
}

impl<'i, 'a> ParserIterator<'a> for Tokens<'i, 'a> {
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
