//! Checks `InputAttachment` descriptors, the `load` reads of them, and the attachments one shader names. See the
//! [input attachment specification](/docs/reference/besl/interface#input-attachments).

use super::*;

const INPUT_ATTACHMENTS_DOCS_PATH: &str = "reference/besl/interface#input-attachments";

/// Resolves an `InputAttachment` descriptor's type from its texel `format` and its `attachment` property.
pub(super) fn resolve_input_attachment(format: Option<&str>, attachment: Option<u32>) -> Result<BindingTypes, LexError> {
	// Only a 32-bit unsigned attachment reads integers; every other format reads through the float overload.
	let texels = match format {
		None => None,
		Some("r32ui") => Some(UnsignedTexels::R32),
		Some(format) => {
			return Err(LexError::invalid(format!(
				"InputAttachment<{format}> isn't an input attachment format. The most likely cause is a texel format other than `r32ui`, which is the only one an input attachment names. Write `InputAttachment` for a floating-point, normalized, or sRGB attachment, or `InputAttachment<r32ui>` for a `U32` one. See {}.",
				crate::online_docs_url(INPUT_ATTACHMENTS_DOCS_PATH)
			)));
		}
	};
	let Some(attachment) = attachment else {
		return Err(LexError::invalid(format!(
			"Input attachment descriptor is missing `attachment`. The most likely cause is an omitted `attachment` property, which names the render pass attachment the descriptor reads. Add `attachment: N`, where N is the attachment's index in the pass. See {}.",
			crate::online_docs_url(INPUT_ATTACHMENTS_DOCS_PATH)
		)));
	};
	let attachment = u8::try_from(attachment)
		.ok()
		.filter(|attachment| *attachment < MAX_INPUT_ATTACHMENTS)
		.ok_or_else(|| {
			LexError::invalid(format!(
				"Input attachment index {attachment} is out of range. The most likely cause is an attachment index past the eight color attachments a render pass has. Use an `attachment` from 0 through {}. See {}.",
				MAX_INPUT_ATTACHMENTS - 1,
				crate::online_docs_url(INPUT_ATTACHMENTS_DOCS_PATH)
			))
		})?;
	Ok(BindingTypes::InputAttachment { texels, attachment })
}

/// The properties of one source descriptor that the input attachment rules check.
pub(super) struct DescriptorProperties<'a> {
	pub(super) name: &'a str,
	pub(super) attachment: Option<u32>,
	pub(super) read: bool,
	pub(super) write: bool,
	pub(super) has_count: bool,
	pub(super) has_memory_class: bool,
	pub(super) sampler: Option<&'a str>,
}

/// Checks that only an input attachment names an `attachment`, and that an input attachment takes only the
/// properties it can use: read access, and no `count`, `memory`, or `sampler`.
pub(super) fn validate_descriptor(r#type: &BindingTypes, properties: &DescriptorProperties) -> Result<(), LexError> {
	let DescriptorProperties { name, .. } = *properties;
	if !matches!(r#type, BindingTypes::InputAttachment { .. }) {
		if properties.attachment.is_some() {
			return Err(LexError::invalid(format!(
				"Descriptor `{name}` declares `attachment`, but it isn't an input attachment. The most likely cause is an `attachment` property on a texture, image, buffer, or acceleration structure descriptor. Remove the property, or set the descriptor's type to `InputAttachment`. See {}.",
				crate::online_docs_url(INPUT_ATTACHMENTS_DOCS_PATH)
			)));
		}
		return Ok(());
	}
	let invalid = |property: &str, cause: &str, fix: &str| {
		Err(LexError::invalid(format!(
			"Input attachment `{name}` declares {property}. The most likely cause is {cause}. {fix} See {}.",
			crate::online_docs_url(INPUT_ATTACHMENTS_DOCS_PATH)
		)))
	};
	if properties.write || !properties.read {
		return invalid(
			"write access",
			"an input attachment declared like a storage image, but a fragment only reads the attachment it draws into",
			"Set `access: read`, and write the attachment through a fragment output.",
		);
	}
	if properties.has_count {
		return invalid(
			"a `count`",
			"an array of attachments declared as one descriptor",
			"Remove `count`, and declare one input attachment per attachment.",
		);
	}
	if properties.has_memory_class {
		return invalid(
			"a `memory` class",
			"a buffer property on an input attachment",
			"Remove `memory`.",
		);
	}
	if properties.sampler.is_some() {
		return invalid(
			"a `sampler`",
			"a sampler on an input attachment, which reads its own pixel without filtering",
			"Remove `sampler`.",
		);
	}
	Ok(())
}

/// Checks that `load` reads an input attachment. A resource whose type linking doesn't know matches the float
/// overload, so this rejects a texture or image there instead of letting backends lower it as a framebuffer read.
pub(super) fn validate_load(program: &Program, intrinsic: &str, argument: &NodeId) -> Result<(), LexError> {
	if intrinsic != "load" || input_attachment(program, argument).is_some() {
		return Ok(());
	}
	Err(LexError::invalid(format!(
		"`load` reads a resource that isn't an input attachment. The most likely cause is a texture or storage image passed to `load`, which reads only input attachments. Read a texture with `fetch` or a storage image with `image_load`, or declare the resource as an `InputAttachment`. See {}.",
		crate::online_docs_url(INPUT_ATTACHMENTS_DOCS_PATH)
	)))
}

/// Checks that a function call doesn't take an input attachment. Backends read an input attachment where it's
/// declared, so a helper reads it through `load` on the descriptor itself.
pub(super) fn validate_function_argument(program: &Program, function: &str, argument: &NodeId) -> Result<(), LexError> {
	if input_attachment(program, argument).is_none() {
		return Ok(());
	}
	Err(LexError::invalid(format!(
		"Function `{function}` takes an input attachment. The most likely cause is a helper function that reads the attachment through a parameter. Call `load` on the descriptor inside `{function}` instead, or pass the value `load` returns. See {}.",
		crate::online_docs_url(INPUT_ATTACHMENTS_DOCS_PATH)
	)))
}

/// Checks that no two input attachments of one shader's descriptor sets name the same attachment. `bindings` are the
/// bindings of every set the shader takes, in any order.
pub(super) fn validate_unique_attachments<'n>(
	program: &Program,
	bindings: impl IntoIterator<Item = &'n NodeId>,
) -> Result<(), LexError> {
	// The binding that names each attachment index so far. Eight indices fit on the stack.
	let mut named = [None; MAX_INPUT_ATTACHMENTS as usize];
	for binding in bindings {
		let Nodes::Binding(binding) = program[binding].node() else {
			continue;
		};
		let BindingTypes::InputAttachment { attachment, .. } = &binding.r#type else {
			continue;
		};
		let name = &binding.name;
		match named[usize::from(*attachment)].replace(*name) {
			Some(first) if first != *name => {
				return Err(LexError::invalid(format!(
					"Input attachments `{}` and `{}` both read attachment {attachment}. The most likely cause is a copied descriptor whose `attachment` wasn't changed. Give each input attachment the index of a different attachment, or read the attachment through one descriptor. See {}.",
					program.text(first),
					program.text(*name),
					crate::online_docs_url(INPUT_ATTACHMENTS_DOCS_PATH)
				)));
			}
			_ => {}
		}
	}
	Ok(())
}

/// Returns the type of the input attachment `expression` names, or `None` when it names another value or resource.
fn input_attachment<'p>(program: &'p Program, expression: &NodeId) -> Option<&'p BindingTypes> {
	match program[crate::referenced_binding(program, expression)?].node() {
		Nodes::Binding(binding) if matches!(binding.r#type, BindingTypes::InputAttachment { .. }) => Some(&binding.r#type),
		_ => None,
	}
}
