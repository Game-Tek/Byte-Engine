#[cfg(debug_assertions)]
use serde_json::{Value, json};

#[cfg(debug_assertions)]
use crate::ResourceTraceItem;
#[cfg(debug_assertions)]
use crate::tools::beld::commands::shared::{insert_trace_json, read_resource_trace};
use crate::tools::beld::{
	OutputFormat, Payload,
	commands::shared::{
		attach_trace, log_failure, open_read_only_storage, payload_format, print_human, read_payload, write_json,
	},
};
use crate::{
	ResourceId,
	tools::inspect::{ResourceDocument, inspect_payload},
	resource::{ReDBStorageBackend, ReadStorageBackend, ResourceId as ResourceUid, resource_handler::MultiResourceReader},
};

/// Inspects one resource by ID or UID and writes it in the selected format, the JSON format to `output`.
///
/// Pass `payload` to add the decoded stream bytes, which needs [`OutputFormat::JSON`]. Call [`crate::tools::beld::query`] when you
/// need to find resources by class or indexed properties first, or [`crate::tools::beld::bake_dry_run`] to see what a bake would
/// produce without a store.
pub async fn inspect(
	destination_path: String,
	id: String,
	format: OutputFormat,
	payload: Payload,
	output: &mut impl std::io::Write,
) -> Result<(), i32> {
	let payload = payload_format(payload, format)?;
	let storage_backend = open_read_only_storage(destination_path, "inspect")
		.await
		.map_err(log_failure)?;
	let resource = read_resource(&storage_backend, &id).await;
	let Some((resource, reader)) = resource else {
		#[cfg(debug_assertions)]
		{
			let trace = read_resource_trace(&storage_backend, &id).await?;
			if !trace.is_empty() {
				return print_trace_only_inspection(&id, &trace, format, output);
			}
		}
		log::error!(
			"Failed to inspect resource '{}'. The most likely cause is that no baked resource exists for the given ID or UID.",
			id
		);
		return Err(1);
	};

	let inspection = crate::tools::inspect::inspect_resource(&resource).map_err(|error| {
		log::error!("{}", error);
		1
	})?;

	if inspection.unsupported_resource_section {
		log::warn!(
			"Unsupported resource class '{}'. Printing metadata without a deserialized resource section.",
			resource.class()
		);
	}
	let mut document = inspection.json;
	attach_provenance(&mut document, &storage_backend, resource.id())?;
	attach_trace(&mut document, &storage_backend, resource.id()).await?;

	let payload_bytes = match payload {
		Some(_) => Some(read_payload(&resource, reader).await?),
		None => None,
	};
	let payload = match (payload, &payload_bytes) {
		(Some(payload), Some(bytes)) => Some(inspect_payload(&resource, bytes, payload).map_err(|error| {
			log::error!("{}", error);
			1
		})?),
		_ => None,
	};

	match format {
		OutputFormat::Human => print_human(&document),
		OutputFormat::JSON => write_json(
			output,
			&ResourceDocument {
				json: &document,
				payload: payload.as_ref(),
			},
		)?,
	}

	Ok(())
}

/// Adds what the store remembers about how `id` came to be stored, so a reader can see what its bake observed and
/// which bake stores it. A resource without a record gets nothing.
fn attach_provenance(output: &mut serde_json::Value, storage_backend: &ReDBStorageBackend, id: &str) -> Result<(), i32> {
	let provenance = storage_backend.read_provenance(ResourceId::new(id)).map_err(|error| {
		log::error!("{error}");
		1
	})?;
	let (Some(provenance), Some(output)) = (provenance, output.as_object_mut()) else {
		return Ok(());
	};

	let mut record = serde_json::Map::new();
	if let Some(inputs) = provenance.inputs() {
		record.insert("inputs".into(), inputs.iter().map(|input| input.key()).collect());
	}
	record.insert("outputs".into(), provenance.outputs().to_vec().into());
	record.insert("producers".into(), provenance.producers().to_vec().into());
	output.insert("provenance".into(), record.into());

	Ok(())
}

/// Prints diagnostics for an ID whose resource bake failed completely.
#[cfg(debug_assertions)]
pub(super) fn print_trace_only_inspection(
	id: &str,
	trace: &[ResourceTraceItem],
	format: OutputFormat,
	output: &mut impl std::io::Write,
) -> Result<(), i32> {
	let mut document = json!({
		"id": id,
		"resource": Value::Null,
	});
	insert_trace_json(&mut document, trace);

	match format {
		OutputFormat::Human => print_human(&document),
		OutputFormat::JSON => write_json(output, &document)?,
	}

	Ok(())
}

async fn read_resource(
	storage_backend: &ReDBStorageBackend,
	id: &str,
) -> Option<(crate::SerializableResource, MultiResourceReader)> {
	if let Some(uid) = ResourceUid::from_uid_hex(id)
		&& let Some(resource) = storage_backend.read_uid(uid).await
	{
		return Some(resource);
	}

	storage_backend.read(ResourceId::new(id)).await
}
