//! Keys that name the slots components declare under a context, and the paths they hash to.

use std::{
	fmt::Write,
	hash::{Hash, Hasher},
	num::NonZeroU64,
};

use utils::hash::FxHasher;

/// The `ElementKey` struct names one slot under a context: an element, a component, or a mount.
///
/// Pass it to `Context::element`. A static name identifies a fixed part of a component, such as `"title"`. A name
/// made at runtime, such as one node of a graph, is keyed by its content: pass `format_args!("node-{id}")`, which is
/// hashed as it is formatted, or an owned `String`, which gives the same key. Siblings declared from one list use a
/// `(name, index)` pair, such as `("row", index)`.
///
/// Keys under one parent must be distinct: declaring the same key twice under the same parent in one frame is an
/// error. A key is hashed when it is made, so it never allocates or keeps the name alive.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ElementKey(u64);

impl ElementKey {
	/// Keys a slot by a hash computed elsewhere, such as a collection item's.
	pub(crate) fn hashed(hash: u64) -> Self {
		Self(hash)
	}

	/// Hashes a name and, for one slot of a list, its index. A plain name and the same name with an index differ.
	fn new(name: &str, index: Option<usize>) -> Self {
		let mut hasher = KeyHasher::default();
		let _ = hasher.write_str(name);
		hasher.finish(index)
	}
}

impl From<&str> for ElementKey {
	fn from(name: &str) -> Self {
		Self::new(name, None)
	}
}

impl From<String> for ElementKey {
	fn from(name: String) -> Self {
		Self::new(&name, None)
	}
}

impl From<(&str, usize)> for ElementKey {
	fn from((name, index): (&str, usize)) -> Self {
		Self::new(name, Some(index))
	}
}

impl From<std::fmt::Arguments<'_>> for ElementKey {
	fn from(name: std::fmt::Arguments<'_>) -> Self {
		let mut hasher = KeyHasher::default();
		// Hashing never fails, so only a failing `Display` implementation in `name` could stop the write early.
		let _ = std::fmt::write(&mut hasher, name);
		hasher.finish(None)
	}
}

/// The `PathKey` enum is one step of the way to an element that [`Engine::find`](crate::ui::Engine::find) follows: a slot
/// named as its component names it, or an item of a list.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PathKey {
	/// The slot with this key.
	Slot(ElementKey),
	/// The item now at this place in the list that [`each`](crate::ui::EvaluationContext::each) keeps under the element.
	/// Items are keyed by their data, so only their place can be named.
	Item(usize),
}

impl<K: Into<ElementKey>> From<K> for PathKey {
	fn from(key: K) -> Self {
		Self::Slot(key.into())
	}
}

/// The `KeyHasher` struct hashes a key's name one byte at a time, so a name formatted in pieces hashes like the same
/// name in one string.
#[derive(Default)]
struct KeyHasher(FxHasher);

impl KeyHasher {
	fn finish(mut self, index: Option<usize>) -> ElementKey {
		// The terminator keeps a name from running into its index.
		self.0.write_u8(0xff);
		index.hash(&mut self.0);
		ElementKey(self.0.finish())
	}
}

impl Write for KeyHasher {
	fn write_str(&mut self, part: &str) -> std::fmt::Result {
		part.bytes().for_each(|byte| self.0.write_u8(byte));
		Ok(())
	}
}

/// Returns the path, and so the element id, of the slot `key` declared in the context at path `parent`.
///
/// This is a pure function of its inputs: the same key under the same parent always gives the same id, and no tree
/// lookup is needed to compute it. The root context's path is `0`, which no slot can have.
pub(crate) fn slot_path(parent: u64, key: ElementKey) -> NonZeroU64 {
	let mut hasher = FxHasher::default();
	hasher.write_u64(parent);
	hasher.write_u64(key.0);
	// Spread every bit so sibling and nested ids are unrelated; the multiply-rotate hash alone leaves weak high bits.
	let mut id = hasher.finish();
	id ^= id >> 33;
	id = id.wrapping_mul(0xff51_afd7_ed55_8ccd);
	id ^= id >> 33;
	NonZeroU64::new(id).unwrap_or(NonZeroU64::MIN)
}
