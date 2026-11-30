//! Portable VM value parsing, construction, encoding, and numeric semantics.

use super::super::*;

mod operations;
mod representation;
mod serialization;
mod slot_value;

pub(crate) use operations::*;
pub use representation::Value;
pub(crate) use serialization::*;
pub(crate) use slot_value::*;
