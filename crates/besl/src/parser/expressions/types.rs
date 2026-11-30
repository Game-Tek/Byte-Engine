//! Parses the type names BESL declarations and expressions spell: named, fixed-array, and record types.

use super::*;

/// Parses the brace-enclosed `name: type` fields of an anonymous record type of `role`.
fn parse_record_type<'i, 'a: 'i>(
	mut iterator: std::slice::Iter<'i, &'a str>,
	role: RecordRole,
) -> Result<(Vec<TypeField<'a>>, std::slice::Iter<'i, &'a str>), ParsingFailReasons> {
	let invalid = || ParsingFailReasons::BadSyntax {
		message: format!(
			"Invalid anonymous {role} type. The most likely cause is a missing `name: type` field, comma, or closing }}."
		),
	};
	iterator.next_str("{").map_err(|_| invalid())?;
	let mut fields = Vec::new();
	loop {
		if iterator.clone().next().copied() == Some("}") {
			iterator.next();
			return Ok((fields, iterator));
		}
		let name = iterator.next_identifier().map_err(|_| invalid())?;
		iterator.next_str(":").map_err(|_| invalid())?;
		let base_type = iterator.next_path().map_err(|_| invalid())?;
		// `primitive<T>` marks a value of type `T` that the mesh stage writes once per primitive.
		let per_primitive = base_type == "primitive" && iterator.clone().next().copied() == Some("<");
		let (type_name, next) = if per_primitive {
			iterator.next_str("<").map_err(|_| invalid())?;
			let element = iterator.next_path().map_err(|_| invalid())?;
			iterator.next_str(">").map_err(|_| invalid())?;
			(TypeName::Named(element), iterator)
		} else {
			parse_type_name(iterator, base_type)?
		};
		iterator = next;
		fields.push(TypeField {
			name,
			type_name,
			per_primitive,
		});
		match iterator.clone().next().copied() {
			Some(",") => {
				iterator.next();
			}
			Some("}") => {}
			_ => return Err(invalid()),
		}
	}
}

/// Parses named, fixed-array, and anonymous record types without flattening their structure.
pub(crate) fn parse_type_name<'i, 'a: 'i>(
	mut iterator: std::slice::Iter<'i, &'a str>,
	base_type: &'a str,
) -> Result<(TypeName<'a>, std::slice::Iter<'i, &'a str>), ParsingFailReasons> {
	let role = match base_type {
		"interface" => Some(RecordRole::Interface),
		"output" => Some(RecordRole::Output),
		_ => None,
	};
	let mut type_name = if let Some(role) = role.filter(|_| iterator.clone().next().copied() == Some("{")) {
		let (fields, next) = parse_record_type(iterator, role)?;
		iterator = next;
		TypeName::Record { role, fields }
	} else {
		TypeName::Named(base_type)
	};

	while iterator.clone().next().copied() == Some("[") {
		iterator.next_str("[")?;
		let count = iterator
			.next_is(|token| token.chars().all(|c| c.is_ascii_digit()))?
			.parse::<u32>()
			.map_err(|_| ParsingFailReasons::BadSyntax {
				message: format!("Invalid array count for type {}", type_name),
			})?;
		iterator.next_str("]")?;

		type_name = TypeName::Array {
			element: Box::new(type_name),
			count,
		};
	}

	Ok((type_name, iterator))
}
