use std::{
	borrow::Borrow,
	fmt::{self, Write},
};

use serde::{Deserialize, Serialize};

/// The `ResourceId` struct provides the unique identifier used to locate a stored resource.
///
/// Its first half comes from the ID up to its fragment and its second half from the rest, as
/// [identity](/docs/reference/resource-store#identity) defines. So the resources of one source file are neighbors
/// wherever a store orders by it, and storing or reading many of them touches few places of the store's index.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ResourceId(pub(crate) [u8; 16]);

impl From<&str> for ResourceId {
	fn from(value: &str) -> Self {
		// The fragment keeps its `#`, so an ID with an empty fragment differs from one with none.
		let (base, fragment) = value.split_at(value.find('#').unwrap_or(value.len()));
		let mut bytes = [0; 16];
		bytes[..8].copy_from_slice(&md5::compute(base).0[..8]);
		bytes[8..].copy_from_slice(&md5::compute(fragment).0[..8]);
		Self(bytes)
	}
}

impl ResourceId {
	/// Parses exactly 32 hexadecimal digits, accepting either letter case.
	pub fn from_uid_hex(value: &str) -> Option<Self> {
		let mut bytes = [0; 16];
		utils::hex::decode_into(value, &mut bytes)?;
		Some(Self(bytes))
	}

	pub fn to_hex(self) -> String {
		self.into()
	}
}

impl fmt::Display for ResourceId {
	fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
		utils::hex::encode_to(&self.0, formatter)
	}
}

impl From<ResourceId> for [u8; 16] {
	fn from(val: ResourceId) -> Self {
		val.0
	}
}

impl AsRef<[u8; 16]> for ResourceId {
	fn as_ref(&self) -> &[u8; 16] {
		&self.0
	}
}

impl Borrow<[u8; 16]> for &ResourceId {
	fn borrow(&self) -> &[u8; 16] {
		&self.0
	}
}

#[cfg(test)]
mod tests {
	use super::ResourceId;

	#[test]
	fn string_ids_use_stable_md5_bytes_and_hex_round_trip() {
		let id = ResourceId::from("hello");

		// The first halves of the MD5 of `hello` and of the MD5 of an empty fragment.
		assert_eq!(id.to_hex(), "5d41402abc4b2a76d41d8cd98f00b204");
		assert_eq!(ResourceId::from_uid_hex(&id.to_hex()), Some(id));
		assert_eq!(ResourceId::from_uid_hex("5D41402ABC4B2A76D41D8CD98F00B204"), Some(id));
	}

	#[test]
	fn the_resources_of_one_file_have_neighboring_uids() {
		let uid = |id: &str| ResourceId::from(id).to_hex();
		let file = uid("props/crate.usd");

		for fragment in ["#mesh/a", "#mesh/b", "#"] {
			let resource = uid(&format!("props/crate.usd{fragment}"));
			assert_eq!(resource[..16], file[..16], "'{fragment}' should sort with its file");
			assert_ne!(resource, file, "'{fragment}' should differ from its file");
		}
		assert_ne!(uid("props/barrel.usd#mesh/a")[..16], file[..16]);
		assert_ne!(uid("props/crate.usd#mesh/a"), uid("props/crate.usd#mesh/b"));
	}
}

impl From<ResourceId> for String {
	fn from(val: ResourceId) -> Self {
		let mut s = String::with_capacity(32);
		write!(s, "{val}").expect("Writing a resource ID to a String cannot fail");
		s
	}
}
