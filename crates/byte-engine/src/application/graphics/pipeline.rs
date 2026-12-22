//! Graphics pipeline and render-pass setup.

#![expect(
	clippy::disallowed_types,
	reason = "Not given one owner yet; see \"Give the remaining shared state one owner\" in todo.md"
)]

use super::*;

impl GraphicsApplication {
	/// Installs the retained wireframe debug pass; register after tone mapping/overlays to keep debug colors unprocessed and before the first window.
	/// Publish [`rendering::DebugMesh`] via the returned [`Factory`] (`derive` replaces, [`DeleteMessage`] removes).
	pub fn setup_debug_mesh_render_pass(&mut self) -> Factory<rendering::DebugMesh> {
		let factory = self.world().factory::<rendering::DebugMesh>();
		// Register future-only lifecycle listeners before returning the producer factory.
		let listener = factory.listener();
		let delete_listener = self.world().channel::<DeleteMessage>().listener();
		let scene = rendering::DebugSceneManager::new(self.renderer.context_mut(), listener, delete_listener);
		self.renderer.add_render_pass(scene, rendering::SinkScope::All);

		factory
	}

	/// Installs the minimal scene pipeline for `scene` and queues its async mesh-loader lane on the loading thread.
	/// Start that thread with [`GraphicsApplication::launch_deferred_tasks_thread`] after setup.
	pub fn setup_simple_render_pipeline(&mut self, scene: SceneId) {
		let scope = self.scene_messages(scene).clone();
		let application_resources = self.resource_manager.clone();

		let (loader, renderer) = self.loader_and_renderer_mut();
		let pipeline_compiler = renderer.pipeline_manager_client();
		let resource_store = std::sync::Arc::new(std::sync::Mutex::new(
			rendering::pipelines::simple::resource_manager::SimpleResourceStore::new(renderer.context_mut()),
		));
		let (simple_loader, simple_loader_lanes) = rendering::pipelines::simple::resource_manager::SimpleLoader::spawn(
			loader,
			renderer.context_mut(),
			application_resources,
			resource_store.clone(),
		);

		let pipeline_manager = SimplePipelineManager::new(
			self.renderer.context_mut(),
			&scope,
			pipeline_compiler,
			simple_loader,
			&resource_store,
		);
		self.renderer.add_pipeline_manager(scene, pipeline_manager);
		self.run_on_loading_thread(simple_loader_lanes.into_iter().map(|lane| lane.run()));
	}

	/// Installs the visibility-buffer PBR pipeline once per `scene` and queues its mesh/material/texture loader lanes.
	/// Start the loading thread with [`GraphicsApplication::launch_deferred_tasks_thread`], then create an [`Environment`](crate::rendering::Environment) on `scene`.
	pub fn setup_pbr_visibility_shading_render_pipeline(&mut self, scene: SceneId) {
		let visibility_pipeline_settings = VisibilityPipelineSettings::from_parameters(
			self.parameters().scope(rendering::pipelines::visibility::RENDER_PARAMETERS),
		);
		self.setup_pbr_visibility_shading_render_pipeline_with(scene, visibility_pipeline_settings);
	}

	/// Installs the visibility-buffer PBR pipeline for `scene` with explicit `visibility_pipeline_settings`.
	pub(crate) fn setup_pbr_visibility_shading_render_pipeline_with(
		&mut self,
		scene: SceneId,
		visibility_pipeline_settings: VisibilityPipelineSettings,
	) {
		let _span = tracing::debug_span!("GraphicsApplication::setup_pbr_visibility_shading_render_pipeline").entered();
		let scope = self.scene_messages(scene).clone();
		let [
			ambient_occlusion_configuration,
			gtao_configuration,
			cortao_configuration,
			gi_configuration,
			surfel_gi_configuration,
			probe_gi_configuration,
			contact_shadow_configuration,
			reflection_configuration,
			shading_rate_configuration,
			lod_configuration,
		] = [
			"render.ambient-occlusion.",
			"render.gtao.",
			"render.cortao.",
			"render.gi.",
			"render.surfel-gi.",
			"render.probe-gi.",
			"render.contact-shadows.",
			"render.reflections.",
			"render.shading-rate.",
			"render.lod.",
		]
		.map(|prefix| self.configure(prefix));

		let application_resource_manager = self.resource_manager.clone();
		let (loader, renderer) = self.loader_and_renderer_mut();
		let pipeline_manager = renderer.pipeline_manager_client();

		// Only surfel GI and probe GI trace rays, and only a device that traces rays needs the flat triangle lists they read.
		let ray_tracing = visibility_pipeline_settings.features().traces_rays()
			&& ghi::context::Context::supports_ray_tracing(renderer.context_mut());
		let geometry = rendering::pipelines::visibility::GeometryHandles::new(
			renderer.context_mut(),
			visibility_pipeline_settings.geometry_capacity(),
			ray_tracing,
		);

		let (visibility_loader, visibility_loader_lanes) = rendering::pipelines::visibility::spawn_loader(
			loader,
			renderer.context_mut(),
			application_resource_manager,
			&geometry,
			pipeline_manager.clone(),
			visibility_pipeline_settings.features().material_evaluation,
		);

		self.run_on_loading_thread(visibility_loader_lanes.into_iter().map(|lane| lane.run()));

		let graphics_queue = self.renderer.graphics_queue();
		let visibility_pipeline_manager = VisibilityPipelineManager::new(
			self.renderer.context_mut(),
			graphics_queue,
			&scope,
			geometry,
			visibility_loader,
			pipeline_manager,
			ambient_occlusion_configuration,
			gtao_configuration,
			cortao_configuration,
			gi_configuration,
			surfel_gi_configuration,
			probe_gi_configuration,
			contact_shadow_configuration,
			reflection_configuration,
			shading_rate_configuration,
			lod_configuration,
			visibility_pipeline_settings,
		);
		self.renderer.add_pipeline_manager(scene, visibility_pipeline_manager);
	}

	/// Installs GPU particles for `scene` over the scene pipeline (before post-processing so bloom/tonemapping affect them) and queues its loader lane.
	/// Call after scene pipeline setup and before [`GraphicsApplication::launch_deferred_tasks_thread`].
	pub fn setup_particles(&mut self, scene: SceneId) {
		let scope = self.scene_messages(scene).clone();
		let resources = self.resource_manager_handle();
		let (loader, renderer) = self.loader_and_renderer_mut();
		let pipeline_manager = renderer.pipeline_manager_client();
		// Systems are small records read once each, so one general lane keeps up.
		let (systems_loader, lanes) = loader.spawn(rendering::particles::ParticleSystemLoader { resources }, 1, 1, 16);
		let particle_manager = rendering::particles::ParticleManager::new(&scope, pipeline_manager, systems_loader);
		self.renderer.add_pipeline_manager(scene, particle_manager);
		self.run_on_loading_thread(lanes.into_iter().map(|lane| lane.run()));
	}

	/// Installs a retained UI overlay pass named `name` (`render.pass.<name>`) for `window` (`None` = every camera window, `Some` = that camera-less window).
	/// Pass the same `fonts` to [`crate::ui::Engine::with_fonts`] so layout and rendering match; later calls draw over earlier ones.
	pub fn setup_ui_render_pass(
		&mut self,
		window: Option<crate::core::handle::Handle>,
		name: &'static str,
		ui: &Factory<Render>,
		fonts: crate::ui::Fonts<'_>,
	) -> rendering::RenderFeatureId<UiOverlay> {
		let _span = tracing::debug_span!("GraphicsApplication::setup_ui_render_pass").entered();
		use rendering::render_passes::camera_effects::motion_blur::{MotionBlur, MotionBlurPassSettings};

		UiRenderPass::request_pipelines(&self.renderer.pipeline_manager_client());
		// Every UI pass reads the materials its elements paint with through the application's one loader.
		let materials = self.ui_materials();
		// Every UI pass takes the `render.ui-motion-blur.` parameters on a port of its own.
		let motion_blur = MotionBlur::new(MotionBlurPassSettings::default(), self.configure("render.ui-motion-blur."));
		let overlay = UiOverlay::new(name, fonts, ui.listener(), materials, Some(motion_blur));
		let scope = match window {
			None => rendering::SinkScope::Windows,
			Some(window) => rendering::SinkScope::Window(window),
		};
		self.renderer.add_render_pass(overlay, scope)
	}

	/// Installs the AgX tonemapping pass (`render.pass.agx`); register before creating a window.
	pub fn setup_agx_tonemap_render_pass(&mut self) {
		self.setup_image_transform_render_pass(&rendering::render_passes::tone_mapping::agx::TONE_MAPPING);
	}

	/// Installs display sRGB encoding without tonemapping (`render.pass.srgb-display`); omit if a tone mapper already outputs display-encoded color.
	pub fn setup_srgb_display_render_pass(&mut self) {
		self.setup_image_transform_render_pass(&rendering::render_passes::tone_mapping::srgb_display::ENCODING);
	}

	/// Installs Stephen Hill's fitted ACES v1 tonemapping + sRGB output pass (`render.pass.aces`); register after scene-linear passes and before windows.
	pub fn setup_aces_tonemap_render_pass(&mut self) {
		self.setup_image_transform_render_pass(&rendering::render_passes::tone_mapping::aces::TONE_MAPPING);
	}

	/// Installs John Hable's Uncharted 2 filmic tonemapping + sRGB output pass (`render.pass.hable`); register after scene-linear passes and before windows.
	pub fn setup_hable_tonemap_render_pass(&mut self) {
		self.setup_image_transform_render_pass(&rendering::render_passes::tone_mapping::hable::TONE_MAPPING);
	}

	/// Installs one image transform as a pixel step for every render sink.
	fn setup_image_transform_render_pass(
		&mut self,
		configuration: &'static rendering::render_passes::tone_mapping::image_transform::Configuration,
	) {
		self.renderer.add_pixel_step(
			configuration.pipeline_id,
			rendering::render_passes::tone_mapping::image_transform::ImageTransform { configuration },
		);
	}

	/// Installs energy-conserving HDR bloom (`render.pass.bloom`, `render.bloom.pixel-weights`); call after scene-light passes and before tone mapping.
	pub fn setup_bloom_render_pass(&mut self, settings: BloomPassSettings) {
		use rendering::render_passes::camera_effects::bloom::{BloomComposite, BloomCompositePass};

		let bloom = Bloom::new(settings, self.configure("render.bloom."));
		self.renderer.add_render_pass(bloom, rendering::SinkScope::All);
		self.renderer
			.add_pixel_step(BloomCompositePass::PIPELINE, BloomComposite { settings });
	}

	/// Installs GPU auto-exposure metering (`render.pass.auto-exposure`) for cameras using [`rendering::Camera::with_auto_exposure`].
	/// Call after scene-light/fog passes and before color correction and tone mapping; leaves `main` unchanged.
	pub fn setup_auto_exposure_render_pass(&mut self) {
		self.renderer.add_render_pass(
			rendering::render_passes::camera_effects::auto_exposure::AutoExposureMeter,
			rendering::SinkScope::All,
		);
	}

	/// Installs camera-lens depth of field (`render.pass.depth-of-field`) driven by each camera's f-number and focus distance.
	/// Call after scene-light/fog passes and before motion blur, lens flare, bloom, and tone mapping.
	pub fn setup_depth_of_field_render_pass(
		&mut self,
		settings: rendering::render_passes::camera_effects::depth_of_field::DepthOfFieldPassSettings,
	) {
		self.renderer.add_render_pass(
			rendering::render_passes::camera_effects::depth_of_field::DepthOfField { settings },
			rendering::SinkScope::All,
		);
	}

	/// Installs velocity-based motion blur (`render.pass.motion-blur`, `render.motion-blur.taps`); requires the visibility pipeline's `Velocity` target.
	/// Call after scene-light/fog passes and before lens flare, bloom, and tone mapping so bright highlights glow over blurred motion.
	pub fn setup_motion_blur_render_pass(
		&mut self,
		settings: rendering::render_passes::camera_effects::motion_blur::MotionBlurPassSettings,
	) {
		let motion_blur = rendering::render_passes::camera_effects::motion_blur::MotionBlur::new(
			settings,
			self.configure("render.motion-blur."),
		);
		self.renderer.add_render_pass(motion_blur, rendering::SinkScope::All);
	}

	/// Installs screen-space lens flare (`render.pass.lens-flare`); call after scene-light passes and before bloom/tone mapping so ghosts bloom naturally.
	pub fn setup_lens_flare_render_pass(
		&mut self,
		settings: rendering::render_passes::camera_effects::lens_flare::LensFlarePassSettings,
	) {
		self.renderer.add_render_pass(
			rendering::render_passes::camera_effects::lens_flare::LensFlare { settings },
			rendering::SinkScope::All,
		);
	}

	/// Installs film grain (`render.pass.film-grain`); call after tone mapping/SMAA so antialiasing does not smooth it away, and before UI.
	pub fn setup_film_grain_render_pass(
		&mut self,
		settings: rendering::render_passes::camera_effects::film_grain::FilmGrainPassSettings,
	) {
		use rendering::render_passes::camera_effects::film_grain::{FilmGrain, FilmGrainPass};

		self.renderer.add_pixel_step(FilmGrainPass::PIPELINE, FilmGrain { settings });
	}

	/// Installs scene-linear color correction (`render.pass.color-correction`); call after bloom/scene-light passes and before LUT or tone mapping.
	pub fn setup_color_correction_render_pass(
		&mut self,
		settings: rendering::render_passes::tone_mapping::color_correction::ColorCorrectionPassSettings,
	) {
		use rendering::render_passes::tone_mapping::color_correction::{ColorCorrection, ColorCorrectionPass};

		self.renderer
			.add_pixel_step(ColorCorrectionPass::PIPELINE, ColorCorrection { settings });
	}

	/// Installs fused ACEScct LUT grading + fitted SDR output; call after scene-linear effects in place of a tone mapper (load `lut` via [`crate::rendering::render_passes::tone_mapping::lut::PreparedLut::load`]).
	pub fn setup_aces_color_grading_render_pass(
		&mut self,
		lut: crate::rendering::render_passes::tone_mapping::lut::PreparedLut,
		settings: crate::rendering::render_passes::tone_mapping::lut::LutPassSettings,
	) {
		self.setup_lut_workflow_render_pass(lut, LutWorkflow::Aces, settings);
	}

	/// Installs fused ACEScct LUT grading + ACES 2.0 Rec.709 100-nit output; call after scene-linear effects in place of a tone mapper.
	pub fn setup_aces2_color_grading_render_pass(
		&mut self,
		lut: crate::rendering::render_passes::tone_mapping::lut::PreparedLut,
		settings: crate::rendering::render_passes::tone_mapping::lut::LutPassSettings,
	) {
		self.setup_lut_workflow_render_pass(lut, LutWorkflow::Aces2, settings);
	}

	/// Installs single-lookup baked color grading (look + display transform pre-baked into `lut`); call after scene-linear effects in place of a tone mapper.
	pub fn setup_baked_color_grading_render_pass(
		&mut self,
		lut: crate::rendering::render_passes::tone_mapping::lut::PreparedLut,
	) {
		// A baked table has no partial strength: its input and output are in different encodings.
		let settings = crate::rendering::render_passes::tone_mapping::lut::LutPassSettings { strength: 1.0 };
		self.setup_lut_workflow_render_pass(lut, LutWorkflow::Baked, settings);
	}

	/// Installs fused DaVinci Wide Gamut/Intermediate LUT grading + AgX SDR output; call after scene-linear effects in place of a tone mapper.
	pub fn setup_dwg_color_grading_render_pass(
		&mut self,
		lut: crate::rendering::render_passes::tone_mapping::lut::PreparedLut,
		settings: crate::rendering::render_passes::tone_mapping::lut::LutPassSettings,
	) {
		self.setup_lut_workflow_render_pass(lut, LutWorkflow::DaVinciWideGamut, settings);
	}

	/// Installs creative 3D LUT grading from a [`crate::rendering::render_passes::tone_mapping::lut::PreparedLut`]; call after HDR scene passes and before tone mapping.
	pub fn setup_lut_render_pass(
		&mut self,
		lut: crate::rendering::render_passes::tone_mapping::lut::PreparedLut,
		settings: crate::rendering::render_passes::tone_mapping::lut::LutPassSettings,
	) {
		self.setup_lut_workflow_render_pass(lut, LutWorkflow::Creative, settings);
	}

	/// Installs one LUT workflow for every render sink.
	fn setup_lut_workflow_render_pass(
		&mut self,
		lut: crate::rendering::render_passes::tone_mapping::lut::PreparedLut,
		workflow: LutWorkflow,
		settings: crate::rendering::render_passes::tone_mapping::lut::LutPassSettings,
	) {
		self.renderer
			.add_pixel_step(workflow.pipeline_id(), LutGrading { workflow, lut, settings });
	}

	/// Installs spatial SMAA as a standalone pass; call after the pass producing `main` and before sharp overlays.
	pub fn setup_smaa_render_pass(&mut self) {
		self.renderer.add_render_pass(Smaa, rendering::SinkScope::All);
	}

	/// Installs temporal antialiasing (`render.pass.taa`, `render.taa.`) in place of SMAA; requires visibility pipeline velocity.
	/// Call after scene/particles/fog and before DoF, motion blur, lens flare, bloom, and tone mapping.
	pub fn setup_taa_render_pass(&mut self, settings: rendering::render_passes::anti_aliasing::taa::TaaPassSettings) {
		let taa = rendering::render_passes::anti_aliasing::taa::Taa::new(settings, self.configure("render.taa."));
		self.renderer.add_render_pass(taa, rendering::SinkScope::All);
	}

	/// Installs exponential height fog (`render.pass.exponential-height-fog`) reading the newest fog and sun from [`rendering::Sink`].
	/// Call after scene/particles and before lens flare, bloom, and tone mapping so bright light glows through fog.
	pub fn setup_exponential_height_fog_render_pass(&mut self) {
		use rendering::render_passes::height_fog::{ExponentialHeightFogRenderPass, ExponentialHeightFogStep};

		self.renderer
			.add_pixel_step(ExponentialHeightFogRenderPass::PIPELINE, ExponentialHeightFogStep);
	}

	/// Installs the atmosphere sky (`render.pass.atmosphere sky`, `render.sky.haze`) drawn between opaque and transparent surfaces.
	/// Lit by the newest [`DirectionalLight`](rendering::DirectionalLight) from [`rendering::Sink::sun`]; stays black without one.
	pub fn setup_atmosphere_sky_render_pass(&mut self, settings: AtmosphereSkyRenderPassSettings) {
		// One sky draws every sink's background and lights each scene while it selects no `Environment`.
		let sky = AtmosphereSky::new(settings, self.configure("render.sky."));
		self.renderer.set_scene_background(sky);
	}

	/// Runs every loader lane as a task on the loading thread that [`Self::launch_deferred_tasks_thread`] starts.
	fn run_on_loading_thread<F: Future<Output = ()> + 'static>(&mut self, lanes: impl IntoIterator<Item = F> + Send + 'static) {
		self.add_deferred_task(move |runtime| lanes.into_iter().for_each(|lane| runtime.spawn(lane).detach()));
	}
}

#[cfg(test)]
mod ui_source_tests {
	use super::*;
	use crate::ui::{Engine, Size};

	/// Creates an engine whose root renders on every evaluation, so each test controls what it publishes.
	fn rendering_engine() -> Engine {
		let mut engine = Engine::new();
		engine.mount(async move |ctx| {
			let _root = ctx.element("root").container(|c| c).await;
			loop {
				ctx.render().await;
			}
		});
		engine
	}

	#[test]
	fn only_the_newest_changed_render_is_adopted() {
		let factory = crate::core::standalone::factory();
		let mut overlay = UiOverlay::new("ui", &[], factory.listener(), crate::ui::material::UiMaterials::none(), None);
		let mut engine = rendering_engine();
		let allocator = bumpalo::Bump::new();
		let mut publish = |size| {
			engine.evaluate(Size::new(size, size), &allocator);
			let render = engine.render();
			factory.create(render.clone());
			render.revision()
		};
		publish(100);
		assert!(overlay.adopt());
		// The same tree at the same size yields the same revision.
		publish(100);
		assert!(!overlay.adopt());
		let resized = publish(120);
		assert!(overlay.adopt());
		assert_eq!(overlay.adopted().revision(), Some(resized));

		// Only the newest of several pending renders is adopted.
		publish(150);
		let newest = publish(200);
		assert!(overlay.adopt());
		assert_eq!(overlay.adopted().revision(), Some(newest));
	}

	#[test]
	fn adopted_ui_returns_render_buffers_to_the_engine() {
		let factory = crate::core::standalone::factory();
		let mut overlay = UiOverlay::new("ui", &[], factory.listener(), crate::ui::material::UiMaterials::none(), None);
		let mut engine = rendering_engine();
		let allocator = bumpalo::Bump::new();
		let mut publish = |size| {
			engine.evaluate(Size::new(size, size), &allocator);
			let render = engine.render();
			factory.create(render.clone());
			std::ptr::from_ref::<crate::ui::layout::engine::RenderContents>(render)
		};
		let first = publish(100);
		assert!(overlay.adopt());
		// Once the overlay has adopted the render, nothing else holds it, so the next change is written in place.
		assert_eq!(publish(120), first);
	}
}
