//! Parses BESL declarations and executable syntax from a token stream.

use std::num::{NonZeroU32, NonZeroUsize};

use super::iterator::{ParserIterator, Tokens, is_path};
use super::tree::{AtomRecordField, Atoms, ExpressionParser, ExpressionParserResult, FeatureParserResult};
use super::*;
use crate::lexer::BufferMemoryClass;

mod declarations;
mod dispatch;
mod syntax;
mod types;

pub(crate) use declarations::*;
pub(crate) use dispatch::*;
pub(crate) use syntax::*;
pub(crate) use types::*;
