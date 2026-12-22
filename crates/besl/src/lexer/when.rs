//! Checks `when` blocks against Rust's `match` rules and normalizes them into switch-ready arms.
//!
//! These functions only see pattern values and statement lists. [`super::lowering`] lexes the scrutinee and the
//! arm bodies, then calls [`WhenDomain::of`], [`WhenDomain::pattern_value`], and [`normalize_arms`] to build a
//! [`Nodes::When`](super::Nodes::When).

use rustc_hash::FxHashSet;

use super::{LexError, WhenArm, NodeId, Program};
use crate::parser;

const WHEN_DOCS_PATH: &str = "reference/besl/language#when";

/// The `WhenDomain` struct describes the values a `when` scrutinee can hold,
/// so the lexer can type-check patterns and prove a `when` exhaustive.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct WhenDomain {
	/// The scrutinee's type name, used in error messages.
	type_name: &'static str,
	minimum: i64,
	maximum: i64,
}

impl WhenDomain {
	/// Returns the domain of a scrutinee type, or an error when BESL can't match that type yet.
	pub(super) fn of(program: &Program, r#type: Option<&NodeId>) -> Result<Self, LexError> {
		let Some(r#type) = r#type else {
			return Err(LexError::invalid(format!(
				"Can't infer the type of the value a `when` branches on. The most likely cause is an expression without a known scalar type. Store it in a typed `let` first. See {docs}.",
				docs = crate::online_docs_url(WHEN_DOCS_PATH)
			)));
		};

		let (type_name, minimum, maximum) = match program.name(*r#type) {
			Some("bool") => ("bool", 0, 1),
			Some("u8") => ("u8", 0, u8::MAX.into()),
			Some("u16") => ("u16", 0, u16::MAX.into()),
			Some("u32") => ("u32", 0, u32::MAX.into()),
			Some("i32") => ("i32", i32::MIN.into(), i32::MAX.into()),
			other => {
				return Err(LexError::invalid(format!(
					"Can't branch with `when` on a value of type `{}`. The most likely cause is a value that isn't a `bool`, `u8`, `u16`, `u32`, or `i32` value. See {docs}.",
					other.unwrap_or("unnamed"),
					docs = crate::online_docs_url(WHEN_DOCS_PATH)
				)));
			}
		};

		Ok(Self {
			type_name,
			minimum,
			maximum,
		})
	}

	/// Returns the value a literal pattern matches, or `None` for `_`.
	/// Rejects literals of another type and literals out of the scrutinee type's range, as Rust does.
	pub(super) fn pattern_value(&self, pattern: &parser::WhenPattern) -> Result<Option<i64>, LexError> {
		let parser::WhenPattern::Literal { value, negative } = *pattern else {
			return Ok(None);
		};

		let magnitude = match value {
			// Only signed types accept a leading `-`.
			_ if negative && self.minimum == 0 => None,
			"false" | "true" if self.type_name == "bool" => Some(i64::from(value == "true")),
			_ if self.type_name == "bool" => None,
			// Integer literals are plain decimal digits. A value too large for `i64` is out of every range.
			_ if value.bytes().all(|byte| byte.is_ascii_digit()) => Some(value.parse().unwrap_or(i64::MAX)),
			_ => None,
		};
		let Some(magnitude) = magnitude else {
			return Err(LexError::invalid(format!(
				"`when` pattern `{}{value}` doesn't have type `{}`. The most likely cause is a pattern of a different type than the value being matched. See {docs}.",
				if negative { "-" } else { "" },
				self.type_name,
				docs = crate::online_docs_url(WHEN_DOCS_PATH)
			)));
		};

		let value = if negative { -magnitude } else { magnitude };
		if !(self.minimum..=self.maximum).contains(&value) {
			return Err(LexError::invalid(format!(
				"`when` pattern `{value}` is out of range for `{}`. The most likely cause is a literal larger than the scrutinee type can hold. See {docs}.",
				self.type_name,
				docs = crate::online_docs_url(WHEN_DOCS_PATH)
			)));
		}

		Ok(Some(value))
	}
}

/// Applies Rust's first-match-wins rule to lexed arms and checks that they cover `domain`.
///
/// Each input arm pairs its pattern values, with `None` for `_`, with its body. The result has distinct labels,
/// drops values and arms no input could reach, and returns the body for every other value as the default. A `when`
/// that covers every value without `_` turns its last arm into the default, so every target sees a `switch` that
/// always takes a branch.
#[allow(clippy::type_complexity)]
pub(super) fn normalize_arms<T>(
	domain: WhenDomain,
	arms: Vec<(Vec<Option<i64>>, T)>,
) -> Result<(Vec<(Vec<i64>, T)>, T), LexError> {
	let mut seen = FxHashSet::default();
	let mut normalized = Vec::with_capacity(arms.len());

	for (values, body) in arms {
		// A `_` alternative catches every value earlier arms left, so later arms can never run.
		if values.contains(&None) {
			return Ok((normalized, body));
		}

		let values: Vec<i64> = values.into_iter().flatten().filter(|value| seen.insert(*value)).collect();
		if !values.is_empty() {
			normalized.push((values, body));
		}
	}

	if seen.len() as u64 != domain.maximum.abs_diff(domain.minimum) + 1 {
		return Err(LexError::invalid(format!(
			"Non-exhaustive `when` on `{}`. The most likely cause is a missing `_` arm for the values no other arm lists, or a missing `false => {{}}` arm on a `bool`. See {docs}.",
			domain.type_name,
			docs = crate::online_docs_url(WHEN_DOCS_PATH)
		)));
	}

	let (_, last) = normalized
		.pop()
		.expect("A type with at least two values is only covered by at least one arm");
	Ok((normalized, last))
}

/// Splits the normalized arms of a `when` on a `bool` into its `true` and `false` bodies, so the lexer can lower it to
/// a two-way [`Nodes::Conditional`](super::Nodes::Conditional) that backends write as `if`/`else`. Returns the arms
/// unchanged for an integer, or when a `_` or `true | false` arm took both values, which leaves one body that always
/// runs.
#[allow(clippy::type_complexity)]
pub(super) fn bool_branches<T>(
	domain: WhenDomain,
	mut arms: Vec<(Vec<i64>, T)>,
	default: T,
) -> Result<(T, T), (Vec<(Vec<i64>, T)>, T)> {
	if domain.type_name != "bool" || arms.len() != 1 {
		return Err((arms, default));
	}
	// Normalization leaves at most one labelled arm on a `bool`; the default holds the other value.
	let (values, labelled) = arms.pop().expect("Checked to hold one arm");
	Ok(if values == [1] { (labelled, default) } else { (default, labelled) })
}

/// Turns normalized arms into the [`WhenArm`]s of a [`Nodes::When`](super::Nodes::When).
pub(super) fn when_arms(arms: Vec<(Vec<i64>, Vec<NodeId>)>) -> Vec<WhenArm> {
	arms.into_iter()
		.map(|(values, statements)| WhenArm { values, statements })
		.collect()
}
