//! The operators BESL source spells, with the precedence the parser orders expressions by.

/// The `Operators` enum names every BESL binary operator. The parser reads it from source tokens with
/// [`Operators::from_token`] and orders expressions by [`Operators::precedence`], and backends match it to emit
/// operator syntax.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Operators {
	Plus,
	Minus,
	Multiply,
	Divide,
	Modulo,
	ShiftLeft,
	ShiftRight,
	BitwiseAnd,
	BitwiseOr,
	BitwiseXor,
	Assignment,
	Equality,
	LessThan,
	Inequality,
	GreaterThan,
	LessThanOrEqual,
	GreaterThanOrEqual,
	LogicalAnd,
	LogicalOr,
}

/// Pairs each operator with its source token and binding precedence. A lower precedence binds tighter. Member
/// access binds tightest, at 1, then the prefix [`UnaryOperators`], at [`UNARY_PRECEDENCE`].
const OPERATOR_TOKENS: [(&str, Operators, u8); 19] = [
	("=", Operators::Assignment, 11),
	("||", Operators::LogicalOr, 9),
	("|", Operators::BitwiseOr, 9),
	// XOR binds tighter than OR and looser than AND, matching C-family shading languages.
	("^", Operators::BitwiseXor, 8),
	("&&", Operators::LogicalAnd, 7),
	("&", Operators::BitwiseAnd, 7),
	("==", Operators::Equality, 6),
	("!=", Operators::Inequality, 6),
	("<", Operators::LessThan, 6),
	(">", Operators::GreaterThan, 6),
	("<=", Operators::LessThanOrEqual, 6),
	(">=", Operators::GreaterThanOrEqual, 6),
	("<<", Operators::ShiftLeft, 5),
	(">>", Operators::ShiftRight, 5),
	("+", Operators::Plus, 4),
	("-", Operators::Minus, 4),
	("*", Operators::Multiply, 3),
	("/", Operators::Divide, 3),
	("%", Operators::Modulo, 3),
];

/// How loosely the prefix [`UnaryOperators`] bind: tighter than every binary operator, so `-a * b` is `(-a) * b`, and
/// looser than member access, so `-a.b` is `-(a.b)`. See [`Operators::precedence`] for the scale.
pub(crate) const UNARY_PRECEDENCE: u8 = 2;

impl Operators {
	/// Reads the operator a source token spells, or returns `None` for any other token.
	pub fn from_token(token: &str) -> Option<Self> {
		OPERATOR_TOKENS
			.iter()
			.find(|(operator_token, ..)| *operator_token == token)
			.map(|(_, operator, _)| *operator)
	}

	/// Returns the token that spells this operator in BESL source.
	pub fn token(&self) -> &'static str {
		OPERATOR_TOKENS
			.iter()
			.find(|(_, operator, _)| operator == self)
			.map_or("", |(token, ..)| *token)
	}

	/// Returns how loosely this operator binds. The parser splits an expression at its loosest operator first.
	pub fn precedence(&self) -> u8 {
		OPERATOR_TOKENS
			.iter()
			.find(|(_, operator, _)| operator == self)
			.map_or(0, |(.., precedence)| *precedence)
	}
}

/// The `UnaryOperators` enum names the BESL prefix operators. The parser reads them from source tokens with
/// [`UnaryOperators::from_token`], and backends write them back with [`UnaryOperators::token`], which every target
/// shading language spells the same way.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UnaryOperators {
	/// `-value` negates a float or integer scalar or vector. An unsigned value wraps, as in C-family shading languages.
	Negate,
	/// `!value` negates a `bool`.
	LogicalNot,
	/// `~value` flips every bit of an integer scalar or vector.
	BitwiseNot,
}

impl UnaryOperators {
	/// Reads the prefix operator a source token spells, or returns `None` for any other token.
	pub fn from_token(token: &str) -> Option<Self> {
		match token {
			"-" => Some(Self::Negate),
			"!" => Some(Self::LogicalNot),
			"~" => Some(Self::BitwiseNot),
			_ => None,
		}
	}

	/// Returns the token that spells this operator in BESL and in every target shading language.
	pub fn token(self) -> &'static str {
		match self {
			Self::Negate => "-",
			Self::LogicalNot => "!",
			Self::BitwiseNot => "~",
		}
	}
}
