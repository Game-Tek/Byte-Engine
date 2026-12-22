//! A bounded estimate of stale shadow error. No readback or per-map scene traversal.
//! Sample a few joints and rigid centers. Compare both positions through today's camera,
//! so camera motion alone does not invalidate an otherwise correct cached shadow.
use ghi::pod::Mat4f;

use super::*;
use crate::core::handle::Handle;

const PIXELS: f32 = 4.0;
const PERSISTENCE: u8 = 3;
const RECOVERY: u8 = 30;
type Position = [f32; 3];
type Samples = [Option<(Handle, Position)>; 8];

#[derive(Default)]
pub(crate) struct Probes {
	pub(crate) samples: Samples,
	pub(crate) camera: Mat4f,
	pub(crate) half_extent: [f32; 2],
}

#[derive(Clone, Copy, Default)]
pub(super) struct History {
	samples: Samples,
	bad_frames: u8,
}

fn project(m: &Mat4f, [x, y, z]: Position) -> Option<[f32; 2]> {
	let w = m.x.w * x + m.y.w * y + m.z.w * z + m.w.w;
	let depth = m.x.z * x + m.y.z * y + m.z.z * z + m.w.z;
	if w <= f32::EPSILON || depth < 0.0 || depth > w {
		return None;
	}
	let u = m.x.x * x + m.y.x * y + m.z.x * z + m.w.x;
	let v = m.x.y * x + m.y.y * y + m.z.y * z + m.w.y;
	(u.abs() <= w && v.abs() <= w).then_some([u / w, v / w])
}

impl History {
	pub(super) fn capture(&mut self, probes: &Probes) {
		self.samples = probes.samples;
		self.bad_frames = 0;
	}

	pub(super) fn observe(
		&mut self,
		probes: &Probes,
		view: &ShaderViewData,
		previous: Option<&ShaderViewData>,
		directional: bool,
		missing_pixels: f32,
	) -> Option<f32> {
		let error = match previous {
			Some(old) => self.motion(probes, view, old, directional),
			None if missing_pixels >= PIXELS
				&& probes.samples.iter().flatten().any(|&(_, point)| {
					project(&view.view_projection, point).is_some() && project(&probes.camera, point).is_some()
				}) =>
			{
				missing_pixels
			}
			None => 0.0,
		};
		self.bad_frames = if error >= PIXELS {
			self.bad_frames.saturating_add(1)
		} else {
			0
		};
		(self.bad_frames >= PERSISTENCE).then_some(error)
	}

	fn motion(&self, probes: &Probes, view: &ShaderViewData, old: &ShaderViewData, directional: bool) -> f32 {
		// Move the old sample with the light. A cascade's origin follows the camera instead.
		let offset = if directional {
			[0.0; 3]
		} else {
			let a = old.inverse_view.w;
			let b = view.inverse_view.w;
			[b.x - a.x, b.y - a.y, b.z - a.z]
		};
		for (last, now) in self.samples.iter().zip(&probes.samples) {
			let Some((handle, point)) = *now else { continue };
			let Some((id, [x, y, z])) = *last else { continue };
			if id != handle {
				continue;
			}
			let before = [x + offset[0], y + offset[1], z + offset[2]];
			if before == point || project(&view.view_projection, point).is_none() {
				continue;
			}
			let (Some(a), Some(b)) = (project(&probes.camera, before), project(&probes.camera, point)) else {
				continue;
			};
			let [w, h] = probes.half_extent;
			let error = ((a[0] - b[0]) * w).abs().max(((a[1] - b[1]) * h).abs());
			if error >= PIXELS {
				return error;
			}
		}
		0.0
	}
}

#[derive(Clone, Default)]
pub(super) struct Warning {
	quiet: u8,
	pending: Option<(ShadowDraw, usize, u32, f32, u64)>,
}

impl Warning {
	pub(super) fn begin(&mut self) {
		self.pending = None;
		self.quiet = self.quiet.saturating_sub(1);
	}

	pub(super) fn report(&mut self, map: ShadowDraw, light: usize, age: u32, pixels: f32, cost: u64) {
		if self.quiet == 0 {
			self.pending = Some((map, light, age, pixels, cost));
		}
		self.quiet = RECOVERY;
	}
}

/// Debug-only starvation metadata captured during [`ShadowMapStates::plan`] and evaluated on [`ShadowMapStates::commit`].
pub(super) struct PlannedStarvation {
	skipped: Vec<(Unit, ShadowDraw, usize, f32, u64)>,
	frame_share: u64,
	total_cost: u64,
}

impl PlannedStarvation {
	pub(super) fn collect(
		selection: &ShadowLightSelection<'_>,
		competing: &[(Unit, f32, u64)],
		drawn: &[bool],
		frame_share: u64,
	) -> Self {
		let total_cost = competing.iter().map(|(_, _, cost)| *cost).sum();
		let skipped = competing
			.iter()
			.zip(drawn)
			.filter_map(|(&(unit, importance, cost), &draw)| {
				if draw {
					return None;
				}
				let light = match unit {
					Unit::Cascade { slot, .. } => selection.suns[slot].index,
					Unit::Cone(position) => selection.cones[position].index,
					Unit::PointFace { position, .. } => selection.points[position].index,
				};
				Some((unit, unit.draw(selection), light, importance, cost))
			})
			.collect();
		Self {
			skipped,
			frame_share,
			total_cost,
		}
	}
}

impl ShadowMapStates {
	pub(super) fn check_starvation(&mut self, planned: &PlannedStarvation, views: &ShadowViews) {
		self.warning.begin();
		let round = planned.total_cost.div_ceil(planned.frame_share.max(1));
		for &(unit, map, light, importance, cost) in &planned.skipped {
			let state = self.state_mut(unit);
			let age = state.age.saturating_add(1);
			let missing_pixels = if !state.is_drawn() && (planned.frame_share == 0 || u64::from(age) > round) {
				importance.sqrt()
			} else {
				0.0
			};
			if let Some(error) = state.history.observe(
				&views.probes,
				unit.view(views),
				state.drawn.as_ref(),
				matches!(unit, Unit::Cascade { .. }),
				missing_pixels,
			) {
				self.warning.report(map, light, age, error, cost);
			}
		}
	}

	/// Only report work that the renderer actually recorded.
	pub(super) fn warn_if_starved(&self, budget: u64) {
		if let Some((map, light, age, pixels, cost)) = self.warning.pending {
			log::warn!(
				"Shadow update starvation for light {light}, {:?} layer {}. Skipped {age} frames, estimated motion or missing coverage {pixels:.1} px. Map costs {cost} texels, render.shadow-maps.update-texels={budget}.",
				map.image,
				map.layer
			);
		}
	}
}

#[cfg(test)]
mod tests {
	use super::*;

	fn scene() -> (Probes, ShaderViewData) {
		let mut view: ShaderViewData = bytemuck::Zeroable::zeroed();
		view.view_projection.x.x = 1.0;
		view.view_projection.y.y = 1.0;
		view.view_projection.z.z = 1.0;
		view.view_projection.w.w = 1.0;
		let mut probes = Probes {
			camera: view.view_projection,
			half_extent: [100.0; 2],
			..Default::default()
		};
		probes.samples[0] = Some((Handle::new(), [0.0, 0.0, 0.5]));
		(probes, view)
	}

	#[test]
	fn only_sustained_visible_error_since_the_last_draw_triggers_a_warning() {
		let (mut probes, view) = scene();
		let mut history = History::default();
		history.capture(&probes);
		probes.camera.w.x = 0.25;
		for x in [0.0, 0.01, 0.02, 0.03, 0.08, 0.08, 2.0, 0.08, 0.08] {
			probes.samples[0].as_mut().unwrap().1[0] = x;
			assert_eq!(history.observe(&probes, &view, Some(&view), false, 0.0), None);
		}
		assert!(history.observe(&probes, &view, Some(&view), false, 0.0).is_some());
		history.capture(&probes);
		assert_eq!(history.observe(&probes, &view, Some(&view), false, 0.0), None);
	}

	#[test]
	fn missing_maps_need_visible_coverage_and_warnings_rearm_after_recovery() {
		let (probes, view) = scene();
		let mut history = History::default();
		for _ in 0..4 {
			assert_eq!(history.observe(&probes, &view, None, false, 1.0), None);
		}
		let mut warning = Warning::default();
		let map = ShadowDraw {
			image: ShadowImage::Cone(0),
			layer: 0,
			view: 0,
		};
		for frame in 1..=40 {
			warning.begin();
			if let Some(error) = history.observe(&probes, &view, None, false, 100.0) {
				warning.report(map, 0, frame, error, 128 * 128);
			}
			assert_eq!(warning.pending.is_some(), frame == u32::from(PERSISTENCE));
		}
		for _ in 0..RECOVERY {
			warning.begin();
		}
		warning.report(map, 0, 1, 10.0, 128 * 128);
		assert!(warning.pending.is_some());
	}
}
