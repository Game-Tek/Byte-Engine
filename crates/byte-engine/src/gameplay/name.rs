use std::borrow::Cow;

use crate::core::factory::CreateMessage;

/// The `Name` struct gives an entity a human-readable identity for inspection and tooling.
///
/// Attach a name while spawning an entity with
/// [`Creation::with`](crate::core::factory::Creation::with). The inspector can
/// then return or filter the entity by this exact value. Names are not unique,
/// so one query can return multiple entities.
///
/// Most names are string literals, so static text is kept borrowed and only
/// runtime-built names allocate.
#[derive(Clone, Debug, PartialEq, Eq, Hash, facet::Facet)]
#[facet(opaque, proxy = SerializableName)]
pub struct Name(Cow<'static, str>);

/// The `NameUpdate` type replaces an entity's name: a [`Name`] created again under the entity's handle.
/// The inspector posts it as `NameUpdate`.
pub type NameUpdate = CreateMessage<Name>;

/// Checked reflection boundary of [`Name`] rejecting empty strings.
#[derive(facet::Facet)]
#[facet(transparent)]
struct SerializableName(String);

impl TryFrom<SerializableName> for Name {
	type Error = String;

	fn try_from(value: SerializableName) -> Result<Self, Self::Error> {
		if value.0.is_empty() {
			return Err(
				"Entity name cannot be empty. The most likely cause is an empty `NameUpdate` payload. Send a non-empty string."
					.to_string(),
			);
		}
		Ok(Self(Cow::Owned(value.0)))
	}
}

impl From<&Name> for SerializableName {
	fn from(name: &Name) -> Self {
		Self(name.0.to_string())
	}
}

impl Name {
	/// Creates a name from static or owned text.
	pub fn new(name: impl Into<Cow<'static, str>>) -> Self {
		let name = name.into();
		assert!(
			!name.is_empty(),
			"Name cannot be empty. The most likely cause is that an entity name was created from an empty string."
		);
		Self(name)
	}

	/// Returns the text used by inspection and tooling.
	pub fn as_str(&self) -> &str {
		&self.0
	}
}

/// A name serializes as its text, as the inspector's `name` property shows it.
impl serde::Serialize for Name {
	fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
		serializer.serialize_str(self.as_str())
	}
}

impl AsRef<str> for Name {
	fn as_ref(&self) -> &str {
		self.as_str()
	}
}

impl From<&'static str> for Name {
	fn from(name: &'static str) -> Self {
		Self::new(name)
	}
}

impl From<String> for Name {
	fn from(name: String) -> Self {
		Self::new(name)
	}
}

impl From<Cow<'static, str>> for Name {
	fn from(name: Cow<'static, str>) -> Self {
		Self::new(name)
	}
}
