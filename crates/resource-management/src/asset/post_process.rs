//! Post-processes: steps an application installs to derive extra data for one class of resource after any handler
//! bakes it and before the store writes it.
//!
//! The [assets reference](/docs/reference/assets#post-processes) specifies when they run.

use crate::{
	Model, ProcessedAsset, ResourceHighDeserializer, ResourceHighValidator, ResourceId,
	asset::handler::{BakeContext, LoadErrors},
};

/// The `PostProcess` trait lets an application add data to every resource of one class, whichever source format
/// and handler bake it, like foot contacts on every animation clip.
///
/// Install one with [`AssetManager::add_post_process`](crate::asset::manager::AssetManager::add_post_process) in the
/// application's baking configuration, so a debug run and a BELD bake apply it alike.
pub trait PostProcess: Send + Sync + 'static {
	/// The model of the class this post-process changes. Its class name selects the resources it sees.
	type Model: Model
		+ rkyv::Archive<
			Archived: for<'a> rkyv::bytecheck::CheckBytes<ResourceHighValidator<'a>>
			              + rkyv::Deserialize<Self::Model, ResourceHighDeserializer>,
		>;

	/// Returns a fingerprint of the post-process's code and configuration. Changing it makes every resource of the
	/// class stale.
	fn identity(&self) -> u64;

	/// Changes `model`, the resource `id` names, before it is stored.
	///
	/// Use `context` to log or to read settings. Returning an error fails the bake; log why with
	/// [`BakeContext::error`] first.
	fn process(&self, context: &BakeContext<'_>, id: ResourceId<'_>, model: &mut Self::Model) -> Result<(), LoadErrors>;
}

/// The `DynPostProcess` trait lets the asset manager keep post-processes of different models in one list.
pub(crate) trait DynPostProcess: Send + Sync {
	/// Returns the class of the resources this post-process sees.
	fn class(&self) -> &'static str;

	fn identity(&self) -> u64;

	/// Runs the post-process over the serialized `resource`, which must be of [`Self::class`].
	fn process(&self, context: &BakeContext<'_>, resource: &mut ProcessedAsset) -> Result<(), LoadErrors>;
}

impl<P: PostProcess> DynPostProcess for P {
	fn class(&self) -> &'static str {
		P::Model::get_class()
	}

	fn identity(&self) -> u64 {
		PostProcess::identity(self)
	}

	fn process(&self, context: &BakeContext<'_>, resource: &mut ProcessedAsset) -> Result<(), LoadErrors> {
		let mut model = crate::from_slice::<P::Model>(resource.serialized_metadata()).map_err(|error| {
			context.error(format_args!(
				"Post-process could not read resource '{}'. The most likely cause is that the handler stored metadata that doesn't match its class '{}': {error}.",
				resource.id(),
				resource.class()
			));
			LoadErrors::FailedToProcess
		})?;
		PostProcess::process(self, context, ResourceId::new(resource.id()), &mut model)?;
		resource.replace_model(model);
		Ok(())
	}
}

/// Returns the name of the setting that holds the identities of the post-processes of `class`.
pub(crate) fn post_process_setting(class: &str) -> String {
	format!("post_process:{class}")
}
