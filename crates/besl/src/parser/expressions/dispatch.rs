use super::*;
use crate::parser::tree::FeatureParser;

/// Runs `attempt` with each parser in order and returns the first success.
///
/// A parser that declines with [`ParsingFailReasons::NotMine`] or runs out of tokens lets the next one try. A parser
/// that reports [`ParsingFailReasons::BadSyntax`] recognized the syntax, so its error is returned at once, as is
/// [`ParsingFailReasons::NestedTooDeeply`]. Letting the
/// next parser retry the same tokens would re-parse every nested construct once per alternative, which takes
/// exponential time on deeply nested input.
fn first_match<P, T>(
	parsers: &[P],
	iterator: &Tokens<'_, '_>,
	mut attempt: impl FnMut(&P) -> Result<T, ParsingFailReasons>,
) -> Result<T, ParsingFailReasons> {
	let mut error = None;
	for parser in parsers {
		match attempt(parser) {
			Ok(result) => return Ok(result),
			Err(ParsingFailReasons::NotMine) => {}
			Err(error @ (ParsingFailReasons::BadSyntax { .. } | ParsingFailReasons::NestedTooDeeply { .. })) => return Err(error),
			Err(other) => {
				error.get_or_insert(other);
			}
		}
	}

	Err(error.unwrap_or_else(|| ParsingFailReasons::BadSyntax {
		message: format!(
			"Tried several parsers none could handle the syntax for statement: {}",
			iterator.clone().next().unwrap()
		),
	}))
}

/// Runs declaration parsers in order until one accepts the token stream, one nesting level deeper. See [`first_match`]
/// for error selection.
pub(crate) fn execute_parsers<'i, 'a: 'i>(
	parsers: &[FeatureParser<'i, 'a>],
	iterator: Tokens<'i, 'a>,
) -> FeatureParserResult<'i, 'a> {
	let nested = iterator.descend()?;
	let (node, rest) = first_match(parsers, &nested, |parser| parser(nested.clone()))?;
	Ok((node, iterator.ascend(rest)))
}

/// Runs expression parsers in order until one appends its atoms to `atoms`, one nesting level deeper. A parser that
/// fails leaves `atoms` as it found it. See [`first_match`] for error selection.
pub(crate) fn execute_expression_parsers<'i, 'a: 'i>(
	parsers: &[ExpressionParser<'i, 'a>],
	iterator: Tokens<'i, 'a>,
	atoms: &mut Vec<Atoms<'a>>,
) -> ExpressionParserResult<'i, 'a> {
	let nested = iterator.descend()?;
	let rest = first_match(parsers, &nested, |parser| {
		let length = atoms.len();
		parser(nested.clone(), atoms).inspect_err(|_| atoms.truncate(length))
	})?;
	Ok(iterator.ascend(rest))
}

/// Runs expression parsers in order for optional syntax, one nesting level deeper, returning where the first
/// successful one stopped. When every parser fails, `atoms` is left unchanged and the result is `None`, unless the
/// syntax nests too deeply, which is an error.
pub(crate) fn try_expression_parsers<'i, 'a: 'i>(
	parsers: &[ExpressionParser<'i, 'a>],
	iterator: &Tokens<'i, 'a>,
	atoms: &mut Vec<Atoms<'a>>,
) -> Result<Option<Tokens<'i, 'a>>, ParsingFailReasons> {
	let nested = iterator.descend()?;
	for parser in parsers {
		let length = atoms.len();
		match parser(nested.clone(), atoms) {
			Ok(rest) => return Ok(Some(iterator.ascend(rest))),
			Err(error @ ParsingFailReasons::NestedTooDeeply { .. }) => return Err(error),
			Err(_) => atoms.truncate(length),
		}
	}
	Ok(None)
}
