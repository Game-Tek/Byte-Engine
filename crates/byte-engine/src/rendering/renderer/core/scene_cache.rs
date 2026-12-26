//! Automatic static 3D scene caching per render sink.
//!
//! When a scene sink's inputs, scene state, and pre-overlay passes stay unchanged for [`SCENE_SETTLE_FRAMES`]
//! consecutive frames, the renderer saves the pre-overlay `final_target` into a lazily allocated cached image and
//! restores it on subsequent static frames instead of re-running the 3D scene and post-processing passes. Trailing
//! `Over` overlays (such as the editor UI) continue rendering live on top of the restored frame and are notified via
//! [`Sink::scene_changed`] so their backdrop blurs skip redundant per-frame re-damage.

use ghi::context::ContextCreate as _;
use ghi::submission::frame::Frame as _;
use smallvec::SmallVec;
use utils::Extent;

use crate::accessibility::MotionPreference;
use crate::core::handle::Handle;
use crate::rendering::render_pass::bypass::ImageBypassPass;
use crate::rendering::render_pass::{RenderPassReturn, RenderPassState, SceneDirty};
use crate::rendering::targets::sink::MotionBlurReach;
use crate::rendering::{AutoExposure, DetailLevel, ExponentialHeightFog, PipelineManagerClient, Sink, Sun, TargetSet, View};
use crate::simulation::time::MediaTime;

/// Number of consecutive clean frames required after a full scene change so temporal passes (Surfel GI, TAA,
/// reflections, auto-exposure, and per-frame history copies) converge before freezing the pre-overlay image.
pub(super) const SCENE_SETTLE_FRAMES: u32 = 16;

/// The `SinkCacheKey` struct captures every per-sink parameter that affects the pre-overlay rendered frame.
///
/// Sub-pixel raster jitter is excluded because temporal anti-aliasing intentionally varies jitter across settle frames.
/// Trailing overlay coverage is excluded because [`CacheAction::RenderAndSave`] renders with empty coverage so every
/// pixel behind UI panels is shaded at full resolution.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct SinkCacheKey {
	output_extent: Extent,
	render_extent: Extent,
	camera: Option<Handle>,
	view: View,
	exposure_scale: f32,
	auto_exposure: Option<AutoExposure>,
	lens: [f32; 3],
	detail_level: Option<DetailLevel>,
	motion: MotionPreference,
	sun: Option<Sun>,
	fog: Option<ExponentialHeightFog>,
	time: MediaTime,
	frame_interval: MediaTime,
	lens_blur: Option<[f32; 2]>,
	motion_blur: Option<MotionBlurReach>,
	read_targets: TargetSet,
	/// Enabled/bypassed state of the scene background and every non-`Over` registration in registration order.
	pre_overlay_states: SmallVec<[RenderPassState; 16]>,
}

impl SinkCacheKey {
	/// Builds the cache signature for `sink` at simulation `time` with `pre_overlay_states`.
	pub(super) fn from_sink(
		sink: &Sink,
		time: MediaTime,
		pre_overlay_states: SmallVec<[RenderPassState; 16]>,
	) -> Self {
		Self {
			output_extent: sink.output_extent(),
			render_extent: sink.render_extent(),
			camera: sink.camera(),
			view: sink.view(),
			exposure_scale: sink.exposure_scale(),
			auto_exposure: sink.auto_exposure(),
			lens: sink.lens(),
			detail_level: sink.detail_level(),
			motion: sink.motion(),
			sun: sink.sun(),
			fog: sink.fog(),
			time,
			frame_interval: sink.frame_interval(),
			lens_blur: sink.lens_blur(),
			motion_blur: sink.motion_blur_reach(),
			read_targets: sink.read_targets(),
			pre_overlay_states,
		}
	}
}

/// The `CacheAction` enum decides what the renderer records before trailing `Over` overlays for one scene sink.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum CacheAction {
	/// Render the full 3D scene and pre-overlay passes without saving a cached copy.
	RenderOnly,
	/// Render the full 3D scene and pre-overlay passes with empty VRS coverage, then copy `final_target` into the
	/// cached image right before `Over` overlays.
	RenderAndSave,
	/// Skip the 3D scene and pre-overlay passes and restore the cached image into `final_target` right before `Over`
	/// overlays.
	RestoreCached,
}

/// The `CacheState` struct holds the pure convergence and invalidation state machine for one scene sink.
#[derive(Clone, Debug, Default)]
pub(super) struct CacheState {
	key: Option<Box<SinkCacheKey>>,
	settled_frames: u32,
	has_valid_cache: bool,
}

impl CacheState {
	/// Advances the cache state for one frame and returns whether to render, render and save, or restore.
	pub(super) fn advance(
		&mut self,
		key: SinkCacheKey,
		dirty: SceneDirty,
		can_cache: bool,
		can_restore: bool,
		settle_frames: u32,
	) -> CacheAction {
		let settle_frames = settle_frames.max(1);
		if !can_cache {
			self.set_key(key);
			self.settled_frames = 0;
			self.has_valid_cache = false;
			return CacheAction::RenderOnly;
		}
		let key_changed = self.key.as_deref() != Some(&key);
		let effective_dirty = if key_changed { SceneDirty::Full } else { dirty };
		if key_changed {
			self.set_key(key);
		}

		match effective_dirty {
			SceneDirty::Full => {
				self.settled_frames = 0;
				self.has_valid_cache = false;
				CacheAction::RenderOnly
			}
			SceneDirty::Shallow => {
				self.has_valid_cache = false;
				if self.settled_frames >= settle_frames {
					// The underlying 3D scene already converged; refresh the cached image in one frame.
					CacheAction::RenderAndSave
				} else {
					CacheAction::RenderOnly
				}
			}
			SceneDirty::None => {
				if self.has_valid_cache && can_restore {
					return CacheAction::RestoreCached;
				}
				self.settled_frames = self.settled_frames.saturating_add(1).min(settle_frames);
				if self.settled_frames >= settle_frames {
					CacheAction::RenderAndSave
				} else {
					CacheAction::RenderOnly
				}
			}
		}
	}

	/// Stores `key`, reusing the boxed slot once allocated so steady-state updates allocate nothing.
	fn set_key(&mut self, key: SinkCacheKey) {
		match &mut self.key {
			Some(slot) => **slot = key,
			None => self.key = Some(Box::new(key)),
		}
	}

	/// Marks that a save copy was recorded for the current key so later clean frames may restore from it.
	pub(super) fn mark_saved(&mut self) {
		self.has_valid_cache = true;
	}

	/// Resets convergence and discards any cached frame.
	pub(super) fn invalidate(&mut self) {
		self.settled_frames = 0;
		self.has_valid_cache = false;
	}
}

/// GPU image and copy passes created lazily the first time a scene sink converges and saves a static frame.
struct SceneCacheGpu {
	cached_image: ghi::ImageHandle,
	save_pass: ImageBypassPass,
	restore_pass: ImageBypassPass,
}

/// The `SceneFrameCache` struct pairs per-sink cache convergence state with lazily allocated GPU save/restore passes.
#[derive(Default)]
pub(super) struct SceneFrameCache {
	state: CacheState,
	gpu: Option<Box<SceneCacheGpu>>,
}

impl SceneFrameCache {
	/// Advances the cache state for one frame, checking restore pass readiness before committing to a cache hit.
	pub(super) fn decide(
		&mut self,
		frame: &mut ghi::implementation::Frame,
		key: SinkCacheKey,
		dirty: SceneDirty,
		can_cache: bool,
	) -> CacheAction {
		let can_restore = self.gpu.as_mut().is_some_and(|gpu| gpu.restore_pass.is_ready(frame));
		self.state
			.advance(key, dirty, can_cache, can_restore, SCENE_SETTLE_FRAMES)
	}

	/// Resets convergence and discards any cached frame (e.g. when a sink skips rendering a frame).
	pub(super) fn invalidate(&mut self) {
		self.state.invalidate();
	}

	/// Lazily allocates the cached image and prepares the copy from `final_target` into it at `sink.output_extent()`.
	///
	/// Marks the cache valid only when both the save command was prepared and the restore pipeline is ready.
	#[allow(clippy::too_many_arguments)]
	pub(super) fn prepare_save<'a>(
		&mut self,
		frame: &mut ghi::implementation::Frame,
		pipeline_manager: &PipelineManagerClient,
		final_target: ghi::ImageOrSwapchain,
		format: ghi::Formats,
		output_uses: ghi::Uses,
		sink: &Sink,
		frame_allocator: &'a bumpalo::Bump,
	) -> Option<RenderPassReturn<'a>> {
		let extent = sink.output_extent();
		let gpu = self.gpu.get_or_insert_with(|| {
			let cached_image = frame.build_image(
				ghi::resources::image::Builder::new(format, ghi::Uses::Image | output_uses)
					.name("Cached Scene Frame")
					.extent(extent),
			);
			let save_pass = ImageBypassPass::copy(
				pipeline_manager,
				"Scene Cache Save",
				final_target,
				cached_image,
				format,
			);
			let restore_pass = ImageBypassPass::copy(
				pipeline_manager,
				"Scene Cache Restore",
				cached_image,
				final_target,
				format,
			);
			Box::new(SceneCacheGpu {
				cached_image,
				save_pass,
				restore_pass,
			})
		});
		frame.resize_image(gpu.cached_image.into(), extent);
		let output_sink = sink.at_output();
		let command = gpu.save_pass.prepare(frame, &output_sink, frame_allocator)?;
		if gpu.restore_pass.is_ready(frame) {
			self.state.mark_saved();
		}
		Some(command)
	}

	/// Prepares the copy from the cached image back into `final_target` at `sink.output_extent()`.
	pub(super) fn prepare_restore<'a>(
		&mut self,
		frame: &mut ghi::implementation::Frame,
		sink: &Sink,
		frame_allocator: &'a bumpalo::Bump,
	) -> Option<RenderPassReturn<'a>> {
		let gpu = self.gpu.as_mut()?;
		let output_sink = sink.at_output();
		gpu.restore_pass.prepare(frame, &output_sink, frame_allocator)
	}
}

#[cfg(test)]
mod tests {
	use super::*;

	fn sample_key(extent: Extent, time_ms: i64, exposure: f32) -> SinkCacheKey {
		let sink = Sink::new(View::identity(), extent, 0)
			.with_camera(Handle::from_id(1))
			.with_exposure_scale(exposure);
		SinkCacheKey::from_sink(&sink, MediaTime::from_ticks(time_ms), SmallVec::new())
	}

	#[test]
	fn converges_over_settle_frames_then_restores_while_static() {
		let mut state = CacheState::default();
		let key = sample_key(Extent::rectangle(3840, 2160), 1000, 1.0);

		// First frame establishes key (`key_changed` -> Full), so it renders without settling.
		assert_eq!(state.advance(key.clone(), SceneDirty::None, true, false, 3), CacheAction::RenderOnly);
		// Frames 1..2 of settling render normally.
		assert_eq!(state.advance(key.clone(), SceneDirty::None, true, false, 3), CacheAction::RenderOnly);
		assert_eq!(state.advance(key.clone(), SceneDirty::None, true, false, 3), CacheAction::RenderOnly);
		// Frame 3 reaches settle count and saves.
		assert_eq!(state.advance(key.clone(), SceneDirty::None, true, false, 3), CacheAction::RenderAndSave);
		state.mark_saved();
		// Subsequent static frames hit the cache as long as restore is ready.
		assert_eq!(state.advance(key.clone(), SceneDirty::None, true, true, 3), CacheAction::RestoreCached);
		assert_eq!(state.advance(key.clone(), SceneDirty::None, true, true, 3), CacheAction::RestoreCached);
		// If restore pipeline is temporarily unavailable, falls back to RenderAndSave.
		assert_eq!(state.advance(key, SceneDirty::None, true, false, 3), CacheAction::RenderAndSave);
	}

	#[test]
	fn shallow_dirty_refreshes_settled_cache_in_one_frame() {
		let mut state = CacheState::default();
		let key = sample_key(Extent::rectangle(1920, 1080), 500, 1.0);

		// Establish and settle over 2 frames.
		assert_eq!(state.advance(key.clone(), SceneDirty::None, true, false, 2), CacheAction::RenderOnly);
		assert_eq!(state.advance(key.clone(), SceneDirty::None, true, false, 2), CacheAction::RenderOnly);
		assert_eq!(state.advance(key.clone(), SceneDirty::None, true, false, 2), CacheAction::RenderAndSave);
		state.mark_saved();
		assert_eq!(state.advance(key.clone(), SceneDirty::None, true, true, 2), CacheAction::RestoreCached);

		// Gizmo or debug-mesh change (Shallow) re-renders and saves in 1 frame without resetting convergence.
		assert_eq!(state.advance(key.clone(), SceneDirty::Shallow, true, true, 2), CacheAction::RenderAndSave);
		state.mark_saved();
		// The very next clean frame hits cache immediately.
		assert_eq!(state.advance(key, SceneDirty::None, true, true, 2), CacheAction::RestoreCached);
	}

	#[test]
	fn full_dirty_or_key_change_resets_convergence() {
		let mut state = CacheState::default();
		let key = sample_key(Extent::rectangle(1920, 1080), 500, 1.0);

		assert_eq!(state.advance(key.clone(), SceneDirty::None, true, false, 2), CacheAction::RenderOnly);
		assert_eq!(state.advance(key.clone(), SceneDirty::None, true, false, 2), CacheAction::RenderOnly);
		assert_eq!(state.advance(key.clone(), SceneDirty::None, true, false, 2), CacheAction::RenderAndSave);
		state.mark_saved();
		assert_eq!(state.advance(key, SceneDirty::None, true, true, 2), CacheAction::RestoreCached);

		// Exposure adaptation or simulation time advancing invalidates and resets settle count.
		let time_advanced = sample_key(Extent::rectangle(1920, 1080), 516, 1.0);
		assert_eq!(state.advance(time_advanced.clone(), SceneDirty::None, true, true, 2), CacheAction::RenderOnly);
		assert_eq!(state.advance(time_advanced.clone(), SceneDirty::None, true, true, 2), CacheAction::RenderOnly);
		assert_eq!(state.advance(time_advanced.clone(), SceneDirty::None, true, true, 2), CacheAction::RenderAndSave);
		state.mark_saved();
		assert_eq!(state.advance(time_advanced.clone(), SceneDirty::None, true, true, 2), CacheAction::RestoreCached);

		// Resource loading / full scene dirty resets convergence too.
		assert_eq!(state.advance(time_advanced.clone(), SceneDirty::Full, true, true, 2), CacheAction::RenderOnly);
		assert_eq!(state.advance(time_advanced.clone(), SceneDirty::None, true, true, 2), CacheAction::RenderOnly);
		assert_eq!(state.advance(time_advanced, SceneDirty::None, true, true, 2), CacheAction::RenderAndSave);
	}

	#[test]
	fn cannot_cache_blocks_saving_and_restoring() {
		let mut state = CacheState::default();
		let key = sample_key(Extent::rectangle(1920, 1080), 500, 1.0);

		assert_eq!(state.advance(key.clone(), SceneDirty::None, true, false, 1), CacheAction::RenderOnly);
		assert_eq!(state.advance(key.clone(), SceneDirty::None, true, false, 1), CacheAction::RenderAndSave);
		state.mark_saved();
		assert_eq!(state.advance(key.clone(), SceneDirty::None, true, true, 1), CacheAction::RestoreCached);

		// A debug view or non-final screenshot disables caching and resets state.
		assert_eq!(state.advance(key.clone(), SceneDirty::None, false, true, 1), CacheAction::RenderOnly);
		assert_eq!(state.advance(key, SceneDirty::None, true, true, 1), CacheAction::RenderAndSave);
	}
}
