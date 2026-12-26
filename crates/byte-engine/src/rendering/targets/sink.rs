use math::Matrix;
use utils::Extent;

use crate::{
	core::handle::Handle,
	rendering::{DetailLevel, ExponentialHeightFog, SceneId, Sun, TargetId, TargetSet, targets::view::View},
	simulation::time::MediaTime,
};

/// Minimum gap (m) beyond focal length where a lens can focus without unbounded circle of confusion.
const MIN_FOCUS_BEYOND_FOCAL_LENGTH: f32 = 0.001;

/// Motion-blur smear bounds returned by [`crate::rendering::render_pass::PassHints::motion_blur`] so VRS can coarsen smeared areas.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MotionBlurReach {
	/// How long the shutter stays open each frame.
	pub shutter: MediaTime,
	/// The longest blur, in output pixels from a pixel to either end of its blur.
	pub max_radius: f32,
}

/// The most opaque and the most blurred rectangles a [`ScreenCoverage`] holds.
pub const MAX_COVERAGE_REGIONS: usize = 8;

/// Normalized `[x0, y0, x1, y1]` overlay regions (opaque/blurred) from [`crate::rendering::render_pass::PassHints::coverage`] so VRS can skip or coarsen hidden areas.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct ScreenCoverage {
	opaque: [[f32; 4]; MAX_COVERAGE_REGIONS],
	blurred: [[f32; 4]; MAX_COVERAGE_REGIONS],
	opaque_count: u8,
	blurred_count: u8,
}

impl ScreenCoverage {
	/// Appends an opaque overlay rectangle; drops past [`MAX_COVERAGE_REGIONS`] (safely shading more).
	pub fn push_opaque(&mut self, bounds: [f32; 4]) {
		if (self.opaque_count as usize) < MAX_COVERAGE_REGIONS {
			self.opaque[self.opaque_count as usize] = bounds;
			self.opaque_count += 1;
		}
	}

	/// Appends a backdrop-blurred overlay rectangle; drops past [`MAX_COVERAGE_REGIONS`] (safely shading finer).
	pub fn push_blurred(&mut self, bounds: [f32; 4]) {
		if (self.blurred_count as usize) < MAX_COVERAGE_REGIONS {
			self.blurred[self.blurred_count as usize] = bounds;
			self.blurred_count += 1;
		}
	}

	/// Builder variant of [`Self::push_opaque`]; drops past [`MAX_COVERAGE_REGIONS`].
	pub fn with_opaque(mut self, bounds: [f32; 4]) -> Self {
		self.push_opaque(bounds);
		self
	}

	/// Builder variant of [`Self::push_blurred`]; drops past [`MAX_COVERAGE_REGIONS`].
	pub fn with_blurred(mut self, bounds: [f32; 4]) -> Self {
		self.push_blurred(bounds);
		self
	}

	/// Returns the rectangles the overlays paint fully opaque.
	pub fn opaque(&self) -> &[[f32; 4]] {
		&self.opaque[..self.opaque_count as usize]
	}

	/// Returns the rectangles where the overlays show the scene only through a backdrop blur.
	pub fn blurred(&self) -> &[[f32; 4]] {
		&self.blurred[..self.blurred_count as usize]
	}

	/// Appends `other`'s rectangles after this coverage's own, as many as fit.
	pub fn extend(&mut self, other: &Self) {
		for &bounds in other.opaque() {
			self.push_opaque(bounds);
		}
		for &bounds in other.blurred() {
			self.push_blurred(bounds);
		}
	}

	/// Returns this coverage with `other`'s rectangles after its own, as many as fit.
	pub fn union(mut self, other: Self) -> Self {
		self.extend(&other);
		self
	}
}

/// Fraction of frame motion covered by `shutter` in `[0, 1]` (0 if closed or unknown interval).
pub(crate) fn shutter_fraction(shutter: MediaTime, frame_interval: MediaTime) -> f32 {
	let interval = frame_interval.as_seconds_f32();
	if interval > 0.0 {
		(shutter.as_seconds_f32() / interval).clamp(0.0, 1.0)
	} else {
		0.0
	}
}

/// Per-frame render destination bundling camera view, extents, exposure, lens, hints, and sink index.
#[derive(Debug, Clone, Copy)]
pub struct Sink {
	/// The view the frame renders from, without jitter.
	view: View,
	/// The sub-pixel offset the frame rasterizes through, in pixels; see [`Self::with_jitter`].
	jitter: [f32; 2],
	/// The extent scene pipelines and the passes before an upscaling pass render at; see [`Self::with_render_scale`].
	render_extent: Extent,
	/// The sink's own pixel extent: its window's or render image's.
	output_extent: Extent,
	/// True from the upscaling pass onward so [`Self::extent`] returns `output_extent`; see [`Self::at_output`].
	at_output: bool,
	exposure_scale: f32,
	/// How the sink's camera adapts its exposure, or `None` while it keeps its own.
	auto_exposure: Option<crate::rendering::AutoExposure>,
	/// The lens's f-number, focus distance in meters, and sensor height in meters; see [`Self::with_lens`].
	lens: [f32; 3],
	frame_interval: MediaTime,
	/// The player's motion preference; see [`Self::with_motion`].
	motion: crate::accessibility::MotionPreference,
	/// The shown debug views of the pass or scene pipeline preparing with this sink; see [`Self::with_debug_views`].
	debug_views: u32,
	/// The scene's sun; see [`Self::with_sun`].
	sun: Option<Sun>,
	/// The scene's fog; see [`Self::with_fog`].
	fog: Option<ExponentialHeightFog>,
	/// The camera the sink shows; see [`Self::with_camera`].
	camera: Option<Handle>,
	/// Whether the frame continues the sink's previous one; see [`Self::with_history`].
	history_continues: bool,
	/// The scene the sink shows; see [`Self::with_scene`].
	scene: SceneId,
	/// The detail level the camera draws meshes at; see [`Self::with_detail_level`].
	detail_level: Option<DetailLevel>,
	/// The targets the sink's enabled passes read this frame; see [`Self::with_read_targets`].
	read_targets: TargetSet,
	/// The blur diameter bounds of the enabled pass that blurs by the lens; see [`Self::with_lens_blur`].
	lens_blur: Option<[f32; 2]>,
	/// The shutter and reach of the enabled pass that blurs by motion; see [`Self::with_motion_blur`].
	motion_blur: Option<MotionBlurReach>,
	/// What the overlays over the sink's scene hide of it; see [`Self::with_coverage`].
	coverage: ScreenCoverage,
	/// Whether any entity transform, XR pose, or in-place deformation/particle simulation moved this frame.
	scene_motion: bool,
	/// Whether the scene image under trailing overlays changed this frame (false when restored from a static scene cache).
	scene_changed: bool,
	index: usize,
}

impl Sink {
	/// Creates a sink with neutral exposure and pinhole lens; call [`Self::with_exposure_scale`] and [`Self::with_lens`] for a [`crate::rendering::Camera`].
	pub fn new(view: View, extent: Extent, index: usize) -> Self {
		Self {
			view,
			jitter: [0.0; 2],
			render_extent: extent,
			output_extent: extent,
			at_output: false,
			exposure_scale: 1.0,
			auto_exposure: None,
			lens: [f32::INFINITY, 10.0, 0.024],
			frame_interval: MediaTime::ZERO,
			motion: crate::accessibility::MotionPreference::Full,
			debug_views: 0,
			sun: None,
			fog: None,
			camera: None,
			history_continues: true,
			scene: SceneId::WORLD,
			detail_level: None,
			read_targets: TargetSet::default(),
			lens_blur: None,
			motion_blur: None,
			coverage: ScreenCoverage::default(),
			scene_motion: true,
			scene_changed: true,
			index,
		}
	}

	/// Sets lens parameters (`f_number`, `focus_distance`, `sensor_height`) used by depth of field.
	pub fn with_lens(mut self, f_number: f32, focus_distance: f32, sensor_height: f32) -> Self {
		self.lens = [f_number, focus_distance, sensor_height];
		self
	}

	/// Returns the lens's f-number, focus distance in meters, and sensor height in meters. See [`Self::with_lens`].
	pub fn lens(&self) -> [f32; 3] {
		self.lens
	}

	/// Returns `[focal_length, aperture, clamped_focus_distance]` in meters (clamped past focal length).
	pub(crate) fn thin_lens(&self) -> [f32; 3] {
		let [f_number, focus_distance, sensor_height] = self.lens;
		let sensor_height = if sensor_height.is_finite() && sensor_height > 0.0 {
			sensor_height
		} else {
			0.024
		};
		let half_fov_tan = (self.view.y_fov().to_radians() * 0.5).tan();
		let focal_length = if half_fov_tan.is_finite() && half_fov_tan > f32::EPSILON {
			sensor_height / (2.0 * half_fov_tan)
		} else {
			0.0
		};
		let aperture = if !f_number.is_nan() && f_number > 0.0 {
			focal_length / f_number
		} else {
			0.0
		};
		let min_focus = focal_length + MIN_FOCUS_BEYOND_FOCAL_LENGTH;
		let focus_distance = if focus_distance.is_finite() {
			focus_distance.max(min_focus)
		} else {
			min_focus
		};
		[focal_length, aperture, focus_distance]
	}

	/// Sets sub-pixel raster jitter in pixels (`+x` right, `+y` down); [`Self::view`] stays unjittered for velocity/reprojection.
	pub fn with_jitter(mut self, offset: [f32; 2]) -> Self {
		self.jitter = offset;
		self
	}

	/// Sets targets read by enabled passes so scene pipelines can skip unused outputs (e.g. velocity).
	pub fn with_read_targets(mut self, targets: TargetSet) -> Self {
		self.read_targets = targets;
		self
	}

	/// Sets lens-blur diameter bounds (px) from [`crate::rendering::render_pass::PassHints::lens_blur`] so VRS can coarsen blurred regions.
	pub fn with_lens_blur(mut self, bounds: Option<[f32; 2]>) -> Self {
		self.lens_blur = bounds;
		self
	}

	/// Returns the blur diameter bounds set with [`Self::with_lens_blur`].
	pub fn lens_blur(&self) -> Option<[f32; 2]> {
		self.lens_blur
	}

	/// Sets motion-blur reach from [`crate::rendering::render_pass::PassHints::motion_blur`] so VRS can coarsen smeared regions.
	pub fn with_motion_blur(mut self, reach: Option<MotionBlurReach>) -> Self {
		self.motion_blur = reach;
		self
	}

	/// Returns the raw motion-blur reach set with [`Self::with_motion_blur`].
	pub(crate) fn motion_blur_reach(&self) -> Option<MotionBlurReach> {
		self.motion_blur
	}

	/// Sets overlay coverage from [`crate::rendering::render_pass::PassHints::coverage`] so VRS can skip or coarsen hidden regions.
	pub fn with_coverage(mut self, coverage: ScreenCoverage) -> Self {
		self.coverage = coverage;
		self
	}

	/// Returns the coverage set with [`Self::with_coverage`].
	pub fn coverage(&self) -> &ScreenCoverage {
		&self.coverage
	}

	/// Returns `[shutter_fraction, max_radius]` in output pixels, or `None` if disabled, zero-shutter, or reduced motion.
	pub(crate) fn motion_blur(&self) -> Option<[f32; 2]> {
		let reach = self.motion_blur?;
		let fraction = match self.motion {
			crate::accessibility::MotionPreference::Full => shutter_fraction(reach.shutter, self.frame_interval),
			crate::accessibility::MotionPreference::Reduced => 0.0,
		};
		(fraction > 0.0).then_some([fraction, reach.max_radius])
	}

	/// Circle of confusion (px) as an affine function `[c0, c1]` of reverse-Z depth `d` (`c0 + c1 * d`) from the thin-lens model.
	pub(crate) fn circle_of_confusion(&self) -> [f32; 2] {
		let [focal_length, aperture, focus_distance] = self.thin_lens();
		let [_, _, sensor_height] = self.lens;
		let sensor_height = if sensor_height.is_finite() && sensor_height > 0.0 {
			sensor_height
		} else {
			0.024
		};
		let denom = focus_distance - focal_length;
		let view = self.view;
		let (near, far) = (view.near(), view.far());
		if !(denom.is_finite()
			&& denom > 0.0
			&& near.is_finite()
			&& far.is_finite()
			&& near > 0.0
			&& far > near)
		{
			return [0.0, 0.0];
		}
		// The circle of confusion of a point at infinity, in pixels; a pinhole's infinite f-number makes it 0.
		let at_infinity = aperture * focal_length / denom * self.extent().height() as f32 / sensor_height;
		let c0 = at_infinity * (1.0 - focus_distance / far);
		let c1 = -at_infinity * focus_distance * (far - near) / (near * far);
		if c0.is_finite() && c1.is_finite() {
			[c0, c1]
		} else {
			[0.0, 0.0]
		}
	}

	/// True if an enabled pass reads `target` this frame; see [`Self::with_read_targets`].
	pub fn reads(&self, target: TargetId) -> bool {
		self.read_targets.contains(target)
	}

	/// Returns the targets the sink's enabled passes read in its frame; see [`Self::with_read_targets`].
	pub(crate) fn read_targets(&self) -> TargetSet {
		self.read_targets
	}

	/// Returns the sub-pixel offset set by [`Self::with_jitter`], or zero while the sink isn't jittered.
	pub fn jitter(&self) -> [f32; 2] {
		self.jitter
	}

	/// True when sub-pixel jitter is active (biases material mip selection and animates blue noise).
	pub fn is_jittered(&self) -> bool {
		self.jitter != [0.0; 2]
	}

	/// Returns the view scene pipelines rasterize through: [`Self::view`] moved by the [jitter](Self::with_jitter).
	pub fn jittered_view(&self) -> View {
		if self.is_jittered() {
			self.view.with_pixel_offset(self.jitter, self.render_extent)
		} else {
			self.view
		}
	}

	/// Returns the camera's view.
	pub fn camera_view(&self) -> View {
		self.view
	}

	/// Sets how the sink's camera adapts its exposure, as returned by [`crate::rendering::Camera::auto_exposure`].
	pub fn with_auto_exposure(mut self, auto_exposure: Option<crate::rendering::AutoExposure>) -> Self {
		self.auto_exposure = auto_exposure;
		self
	}

	/// Sets the camera exposure as a linear factor, as returned by [`crate::rendering::Camera::exposure_scale`].
	pub fn with_exposure_scale(mut self, exposure_scale: f32) -> Self {
		self.exposure_scale = exposure_scale;
		self
	}

	/// Sets elapsed time since the previous frame for time-based passes like motion blur.
	pub fn with_frame_interval(mut self, frame_interval: MediaTime) -> Self {
		self.frame_interval = frame_interval;
		self
	}

	/// Sets motion preference; [`crate::accessibility::MotionPreference::Reduced`] disables motion effects.
	pub fn with_motion(mut self, motion: crate::accessibility::MotionPreference) -> Self {
		self.motion = motion;
		self
	}

	/// Sets packed debug-view bits for the current node; read via `crate::rendering::DebugViews::shown`.
	pub(crate) fn with_debug_views(mut self, packed: u32) -> Self {
		self.debug_views = packed;
		self
	}

	/// Returns the packed debug views set with [`Self::with_debug_views`], `0` when none is shown.
	pub(crate) fn debug_views(&self) -> u32 {
		self.debug_views
	}

	/// Sets the active sun for sky and fog passes (`None` if no directional light exists).
	pub fn with_sun(mut self, sun: Option<Sun>) -> Self {
		self.sun = sun;
		self
	}

	/// Returns the scene's sun, or `None` while the scene has no [`crate::rendering::DirectionalLight`].
	pub fn sun(&self) -> Option<Sun> {
		self.sun
	}

	/// Sets the fog the frame shows, `None` while the scene has none. The height fog pass reads it with [`Self::fog`].
	pub fn with_fog(mut self, fog: Option<ExponentialHeightFog>) -> Self {
		self.fog = fog;
		self
	}

	/// Returns the scene's newest [`ExponentialHeightFog`], or `None` while the scene has none.
	pub fn fog(&self) -> Option<ExponentialHeightFog> {
		self.fog
	}

	/// Unjittered view for culling and reprojection; rasterization uses [`Self::jittered_view`].
	pub fn view(&self) -> View {
		self.view
	}

	/// Active extent for the current pass: [`Self::render_extent`] before upscaling, [`Self::output_extent`] from it onward.
	pub fn extent(&self) -> Extent {
		if self.at_output {
			self.output_extent
		} else {
			self.render_extent
		}
	}

	/// Sets render extent to `scale` of output extent (min 1px), from `PassHints::render_scale`.
	pub fn with_render_scale(mut self, scale: f32) -> Self {
		self.render_extent = render_extent(self.output_extent, scale);
		self
	}

	/// Marks the sink as post-upscale so [`Self::extent`] returns `output_extent`.
	pub fn at_output(mut self) -> Self {
		self.at_output = true;
		self
	}

	/// Returns the extent the scene renders at, which an upscaling pass reads its inputs at.
	pub fn render_extent(&self) -> Extent {
		self.render_extent
	}

	/// Returns the sink's own pixel extent, which an upscaling pass writes `main` at.
	pub fn output_extent(&self) -> Extent {
		self.output_extent
	}

	/// Forces a fixed mesh LOD (`None` selects by distance); see [`crate::rendering::Camera::detail_level`].
	pub fn with_detail_level(mut self, level: Option<DetailLevel>) -> Self {
		self.detail_level = level;
		self
	}

	/// Returns the forced mesh LOD, or `None` when selecting by distance.
	pub fn detail_level(&self) -> Option<DetailLevel> {
		self.detail_level
	}

	/// Auto-exposure settings (`None` keeps manual exposure and skips metering).
	pub fn auto_exposure(&self) -> Option<crate::rendering::AutoExposure> {
		self.auto_exposure
	}

	/// Linear camera exposure multiplied into scene light before tone mapping.
	pub fn exposure_scale(&self) -> f32 {
		self.exposure_scale
	}

	/// Elapsed time since the previous frame, or zero on the first frame / tests.
	pub fn frame_interval(&self) -> MediaTime {
		self.frame_interval
	}

	/// Player's motion preference (defaults to `Full`; see `Renderer::set_motion`).
	pub fn motion(&self) -> crate::accessibility::MotionPreference {
		self.motion
	}

	/// Jittered view-projection for scene rasterization; post-TAA overlays use [`Self::view`].
	pub fn view_projection(&self) -> Matrix {
		self.jittered_view().view_projection()
	}

	/// Returns the renderer-local sink index.
	pub fn index(&self) -> usize {
		self.index
	}

	/// Sets the sink's camera handle for camera-addressed queries like [`crate::rendering::ScreenSceneQuery`].
	pub fn with_camera(mut self, camera: Handle) -> Self {
		self.camera = Some(camera);
		self
	}

	/// Returns the camera the sink shows, or `None` for a sink built without one, such as one made for a test.
	pub fn camera(&self) -> Option<Handle> {
		self.camera
	}

	/// Marks whether temporal history continues (`false` on camera cuts or teleports).
	pub fn with_history(mut self, continues: bool) -> Self {
		self.history_continues = continues;
		self
	}

	/// True if temporal passes may reuse prior-frame history (alongside technique/extent checks).
	pub fn history_continues(&self) -> bool {
		self.history_continues
	}

	/// Sets which [`SceneId`] this sink renders (defaults to `SceneId::WORLD`).
	pub fn with_scene(mut self, scene: SceneId) -> Self {
		self.scene = scene;
		self
	}

	/// Returns the scene the sink shows; see [`Self::with_scene`].
	pub fn scene(&self) -> SceneId {
		self.scene
	}

	/// Records whether the scene had any transform, pose, or in-place deformation motion this frame.
	pub fn with_scene_motion(mut self, scene_motion: bool) -> Self {
		self.scene_motion = scene_motion;
		self
	}

	/// Reports whether the scene had any transform, pose, or in-place deformation motion this frame.
	pub fn has_scene_motion(&self) -> bool {
		self.scene_motion
	}

	/// Marks whether the rendered scene image beneath trailing overlays changed this frame.
	///
	/// Set to `false` when the renderer restored an unchanged cached scene frame so trailing overlays can skip
	/// per-frame backdrop-blur re-damage over the static scene.
	pub fn with_scene_changed(mut self, scene_changed: bool) -> Self {
		self.scene_changed = scene_changed;
		self
	}

	/// Reports whether the rendered scene image beneath trailing overlays changed this frame.
	pub fn scene_changed(&self) -> bool {
		self.scene_changed
	}
}

/// Scales `output` by `scale` per axis, rounded to nearest pixel (minimum 1).
fn render_extent(output: Extent, scale: f32) -> Extent {
	let scale = if scale.is_finite() && scale > 0.0 { scale } else { 1.0 };
	let axis = |pixels: u32| ((pixels as f32 * scale).round() as u32).max(1);
	Extent::rectangle(axis(output.width()), axis(output.height()))
}

#[cfg(test)]
mod tests {
	use utils::Extent;

	use super::Sink;
	use crate::rendering::targets::view::View;

	#[test]
	fn passes_before_the_upscaler_see_the_scaled_extent_and_later_ones_the_output_extent() {
		let sink = Sink::new(View::identity(), Extent::rectangle(1920, 1080), 0).with_render_scale(2.0 / 3.0);
		assert_eq!(sink.extent(), Extent::rectangle(1280, 720));
		assert_eq!(sink.at_output().extent(), Extent::rectangle(1920, 1080));
		assert_eq!(sink.at_output().render_extent(), Extent::rectangle(1280, 720));
	}

	#[test]
	fn the_render_extent_keeps_at_least_one_pixel() {
		let sink = Sink::new(View::identity(), Extent::rectangle(3, 1), 0).with_render_scale(0.1);
		assert_eq!(sink.extent(), Extent::rectangle(1, 1));
	}

	#[test]
	fn thin_lens_and_circle_of_confusion_stay_finite_on_degenerate_views() {
		let sink = Sink::new(View::identity(), Extent::rectangle(1920, 1080), 0)
			.with_lens(0.0, f32::NAN, 0.0)
			.with_render_scale(f32::NAN);
		let [focal, aperture, focus] = sink.thin_lens();
		assert!(focal.is_finite() && aperture.is_finite() && focus.is_finite());
		let [c0, c1] = sink.circle_of_confusion();
		assert!(c0.is_finite() && c1.is_finite());
		assert_eq!(sink.render_extent(), Extent::rectangle(1920, 1080));
	}
}
