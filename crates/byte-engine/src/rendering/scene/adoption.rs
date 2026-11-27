//! What a pass builds from a published pipeline, made again each time the pipeline is rebuilt.
//!
//! Simple passes keep an `Adoption` of what they build, and pipelines whose descriptor set layouts are only known
//! once they are published keep [`PublishedSets`].

use crate::rendering::shaders::set_layout::{PipelineSets, Resource, create_sets};

/// The `Adoption` struct holds what a simple pass builds from its published pipeline, such as its descriptor sets,
/// and builds it again each time the pipeline is rebuilt.
///
/// A pass whose pipeline or adoption failed logs the failure once and stays idle until the pipeline is rebuilt.
#[derive(Clone, Copy)]
pub(crate) struct Adoption<T: Copy> {
	/// The pipeline revision that `ready`, or the failure, belongs to.
	revision: u64,
	ready: Option<T>,
	failed: bool,
}

impl<T: Copy> Default for Adoption<T> {
	fn default() -> Self {
		Self {
			revision: 0,
			ready: None,
			failed: false,
		}
	}
}

impl<T: Copy> Adoption<T> {
	/// Returns what `adopt` built from `pipeline`, calling it once the pipeline is published and again after each
	/// rebuild. Returns `None` while the pipeline is pending, or when it or `adopt` failed. `label` names the pass in
	/// the logged errors.
	pub(crate) fn get(
		&mut self,
		pipeline_manager: &crate::rendering::PipelineManagerClient,
		pipeline: crate::rendering::PipelineRef,
		label: &str,
		adopt: impl FnOnce() -> Result<T, String>,
	) -> Option<T> {
		let revision = pipeline_manager.revision(pipeline);
		if self.revision != revision {
			*self = Self {
				revision,
				..Self::default()
			};
		}
		if self.ready.is_some() || self.failed {
			return self.ready;
		}
		match pipeline_manager.get(pipeline) {
			crate::rendering::PipelineState::Pending => return None,
			crate::rendering::PipelineState::Failed => {
				log::error!(
					"The pipeline of pass `{label}` is unavailable. The most likely cause is that its pipeline asset or shader dependency failed to bake or compile."
				);
				self.failed = true;
				return None;
			}
			crate::rendering::PipelineState::Ready(_) => {}
		}
		match adopt() {
			Ok(ready) => self.ready = Some(ready),
			Err(error) => {
				log::error!("Pass `{label}` could not adopt its pipeline: {error}");
				self.failed = true;
			}
		}
		self.ready
	}
}

/// The `PublishedSets` struct holds the descriptor sets of one pipeline whose layouts are only known once it is
/// published, and makes them again when the pipeline is rebuilt.
///
/// Keep one next to the pipeline's [`PipelineRef`](crate::rendering::PipelineRef) and call [`Self::get`] each
/// frame before recording.
#[derive(Clone, Copy, Default)]
pub struct PublishedSets(Adoption<PipelineSets>);

impl PublishedSets {
	/// Returns the pipeline's sets, creating them with [`create_sets`] the first time the pipeline is available and
	/// after each rebuild. Returns `None` while the pipeline is unavailable, or when `resources` do not match its
	/// layouts, which is logged once per revision.
	pub fn get(
		&mut self,
		frame: &mut ghi::implementation::Frame,
		pipeline_manager: &crate::rendering::PipelineManagerClient,
		pipeline: crate::rendering::PipelineRef,
		name: &str,
		resources: &[Resource],
	) -> Option<PipelineSets> {
		self.0.get(pipeline_manager, pipeline, name, || {
			let layouts = pipeline_manager.sets(pipeline).expect(
				"A published pipeline has no descriptor set layouts. The most likely cause is a publish that set the pipeline ready without its sets.",
			);
			create_sets(frame, name, &layouts, resources)
		})
	}
}
