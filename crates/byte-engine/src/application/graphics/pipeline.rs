//! Graphics pipeline and render-pass setup.

#![expect(
	clippy::disallowed_types,
	reason = "Not given one owner yet; see \"Give the remaining shared state one owner\" in todo.md"
)]

use super::*;

impl GraphicsApplication {
	/// Installs the retained wireframe debug scene after the render passes registered before this call.
	///
	/// Call this after tone mapping, every other image effect, and any overlay it
	/// should cover to keep debug colors unchanged and on top. The pass also supports
	/// registration before tone mapping when post-processed, scene-linear debug
	/// colors are useful. In either position, depth-aware messages read the scene
	/// pipeline's `depth` image without modifying it. Register this pass before
	/// creating the first window. Next, call [`Factory::create`] once for each
	/// [`rendering::DebugMesh`], [`Factory::derive`] to replace it, and
	/// a [`DeleteMessage`] on the world scope to remove it.
	pub fn setup_debug_mesh_render_pass(&mut self) -> Factory<rendering::DebugMesh> {
		let factory = self.world().factory::<rendering::DebugMesh>();
		// Register future-only lifecycle listeners before returning the producer factory.
		let listener = factory.listener();
		let delete_listener = self.world().channel::<DeleteMessage>().listener();
		let scene = rendering::DebugSceneManager::new(self.renderer.context_mut(), listener, delete_listener);
		self.renderer.add_render_pass(scene, rendering::SinkScope::All);

		factory
	}

	/// Installs a text overlay that prints the transform of the entity `handle` names in the top-left corner of every
	/// window with a camera.
	///
	/// Register it after every pass it should cover, usually last, so grading and film grain leave the text unchanged. A
	/// scene pipeline must come first, so the overlay has a `main` image to draw over. Like every pass, register it before
	/// the first window is adopted, which may be in the tick that creates the window and the entity. The overlay shows
	/// transforms published from the start of the tick it is registered in, and "no transform" until one arrives. It
	/// shows the newest published transform, without blending between simulation steps. Use `render.pass.debug-overlay`
	/// to turn it on or off at runtime.
	///
	/// Next, move the entity by sending a [`TransformationUpdate`] for `handle`.
	pub fn setup_debug_overlay_render_pass(&mut self, handle: crate::core::handle::Handle) {
		UiRenderPass::request_pipelines(&self.renderer.pipeline_manager_client());
		// One listener for every sink, created now so the transform published with the entity isn't missed.
		let source = crate::ui::debug_overlay::DebugOverlaySource::new(
			handle,
			self.world().channel::<TransformationUpdate>().listener(),
		);
		// The text belongs to the window, so render images leave it out.
		self.renderer.add_render_pass(source, rendering::SinkScope::Windows);
	}

	/// Installs the simple scene pipeline and registers its asynchronous mesh-loading worker.
	///
	/// This setup is the smallest end-to-end implementation of
	/// [`rendering::resources::loading`]. It creates one loader lane and a Simple-owned store
	/// whose position and index streams intentionally differ from Visibility
	/// storage. The application's [`Loader`](rendering::resources::loading::Loader) uploads the
	/// lane's meshes. Simple's shaders use the renderer's asynchronous pipeline
	/// compilation servers; this setup never waits for shader resources.
	///
	/// The lane runs on the loading thread, so start that thread with
	/// [`GraphicsApplication::launch_deferred_tasks_thread`] after every subsystem has
	/// registered its work. That thread also runs the loader. The pipeline draws
	/// `scene`, [`SceneId::WORLD`] or a scene from [`GraphicsApplication::create_scene`].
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

	/// Installs the visibility-buffer PBR scene pipeline and its loader lanes.
	///
	/// Visibility loads meshes, materials, and textures through one lane pool. A
	/// mesh load requests its materials as soon as it reads their names, and a
	/// material load requests its textures the same way, so all three load at
	/// once. Mesh loads append parallel geometry streams, material loads assign
	/// table slots, and texture loads finish CPU or native GPU-I/O uploads before
	/// publishing residency. These choices belong to Visibility; they are not
	/// requirements of the shared loader.
	///
	/// Every loader lane runs on the loading thread, which
	/// [`GraphicsApplication::launch_deferred_tasks_thread`] starts together with the
	/// application's [`Loader`](rendering::resources::loading::Loader).
	///
	/// The pipeline draws `scene`: [`SceneId::WORLD`] for every window, or a scene from
	/// [`GraphicsApplication::create_scene`]. Each call installs an instance with its own GPU state, so install it once
	/// per scene.
	///
	/// Next, create an [`Environment`](crate::rendering::Environment) through
	/// [`MessageScope::factory`](crate::core::messaging::message_bus::MessageScope::factory) on the scene's scope to select the HDR
	/// image used for ambient and specular reflections.
	pub fn setup_pbr_visibility_shading_render_pipeline(&mut self, scene: SceneId) {
		let scope = self.scene_messages(scene).clone();
		let visibility_pipeline_settings = VisibilityPipelineSettings::from_parameters(
			self.parameters().scope(rendering::pipelines::visibility::RENDER_PARAMETERS),
		);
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

	/// Installs the GPU particle runtime on top of the scene pipeline registered before it.
	///
	/// Call this after the scene pipeline setup, such as [`GraphicsApplication::setup_pbr_visibility_shading_render_pipeline`], and before
	/// [`GraphicsApplication::launch_deferred_tasks_thread`], which runs the lane that loads particle systems. Particles add their
	/// light to the scene's `main` color before post-processing, so bloom and tone mapping treat them like any other
	/// emitter. A system costs nothing on frames without live particles.
	///
	/// The particles belong to `scene`, [`SceneId::WORLD`] or a scene from [`GraphicsApplication::create_scene`]. Next,
	/// create a [`rendering::ParticleEmitter`] naming a `.particles` asset, with a [`crate::simulation::space::Transform`], through
	/// [`Creator::create`] on that scene's scope.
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

	/// Installs a retained UI render pass fed by UI render messages from `ui`.
	///
	/// Each call adds its own pass, which draws its UI over `main` as everything registered before it left it, so a later
	/// call draws over an earlier one: a game's HUD, then a tool such as an editor over the HUD. `name` tells the passes
	/// apart: `render.pass.<name>` enables or bypasses this one, the inspector reports its GPU time under that name, and
	/// its render targets are `<name>` and `<name> layer`. Give every call a different name; see
	/// [Draw one interface over another](/docs/use/gui/interfaces#draw-one-interface-over-another).
	///
	/// `window` is where the pass draws: `None` draws in every window with a camera, over its scene, but not in render
	/// images, which show the scene alone, and `Some` draws
	/// only in that window, which must have no camera, over black; see
	/// [Open an interface in a window of its own](/docs/use/gui/interfaces#open-an-interface-in-a-window-of-its-own). Register a
	/// window's pass right after creating the window.
	///
	/// Register this pass before publishing renders that every sink must observe.
	/// The source subscribes immediately and retains the latest render for sinks
	/// initialized later. `fonts` are the fonts text is drawn with, the first being the default, or empty for a system
	/// font; pass the same list to [`crate::ui::Engine::with_fonts`] so layout and drawing agree. See
	/// [`crate::ui::Fonts`].
	///
	/// Every pass blurs moving elements along their motion. The `render.ui-motion-blur.` settings, shared by all passes,
	/// set the shutter, the longest blur, and the samples per pixel, and `render.ui-motion-blur.taps` set to 1 turns it
	/// off; see [Motion blur](/docs/reference/gui/rendering#motion-blur).
	pub fn setup_ui_render_pass(
		&mut self,
		window: Option<crate::core::handle::Handle>,
		name: &'static str,
		ui: &Factory<Render>,
		fonts: crate::ui::Fonts<'_>,
	) -> rendering::RenderFeatureId<UiOverlay> {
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

	/// Installs the AGX tonemapping pass for post-scene color mapping.
	///
	/// Register it before creating a window; use `render.pass.agx` to enable or bypass it at runtime.
	pub fn setup_agx_tonemap_render_pass(&mut self) {
		self.setup_image_transform_render_pass(&rendering::render_passes::tone_mapping::agx::TONE_MAPPING);
	}

	/// Installs display sRGB encoding without applying a tone-mapping curve.
	///
	/// Use this as the final post-scene pass for SDR scenes whose colors already
	/// fit in the display range. Omit this setup when a tone mapper or color-grading
	/// pass already produces display-encoded output. Register it before creating a
	/// window; use `render.pass.srgb-display` to enable or bypass it at runtime.
	pub fn setup_srgb_display_render_pass(&mut self) {
		self.setup_image_transform_render_pass(&rendering::render_passes::tone_mapping::srgb_display::ENCODING);
	}

	/// Installs an ACES tonemapping pass for post-scene color mapping.
	///
	/// The pass applies Stephen Hill's fitted approximation of the ACES v1 reference rendering and sRGB output
	/// transforms, not the reference transforms themselves, and encodes the result for an sRGB display. It reads
	/// scene-linear floating-point `main`, so use it in place of another tone mapper, after the passes that write scene
	/// light. Register it before creating a window; use `render.pass.aces` to enable or bypass it at runtime.
	pub fn setup_aces_tonemap_render_pass(&mut self) {
		self.setup_image_transform_render_pass(&rendering::render_passes::tone_mapping::aces::TONE_MAPPING);
	}

	/// Installs John Hable's filmic tonemapping pass from Uncharted 2 for post-scene color mapping.
	///
	/// The pass applies Hable's published curve to each channel, with the published exposure bias of 2 and linear white of
	/// 11.2, so scene values from 5.6 up show as white, and encodes the result for an sRGB display. It reads scene-linear
	/// floating-point `main`, so use it in place of another tone mapper, after the passes that write scene light. Register
	/// it before creating a window; use `render.pass.hable` to enable or bypass it at runtime.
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

	/// Installs an HDR bloom pass for every current and future render sink.
	///
	/// The pass moves `settings.scatter` of every pixel's scene-linear light into a faint tail
	/// around it within `main`, adding no light, so call it after the passes that write scene light, such as the visibility
	/// pipeline and the atmosphere sky, and before tone mapping. Later passes consume its
	/// remapped `main` output. Use `render.pass.bloom` to enable or bypass it at runtime, and `render.bloom.pixel-weights`
	/// to choose how its prefilter averages the scene.
	pub fn setup_bloom_render_pass(&mut self, settings: BloomPassSettings) {
		use rendering::render_passes::camera_effects::bloom::{BloomComposite, BloomCompositePass};

		let bloom = Bloom::new(settings, self.configure("render.bloom."));
		self.renderer.add_render_pass(bloom, rendering::SinkScope::All);
		self.renderer
			.add_pixel_step(BloomCompositePass::PIPELINE, BloomComposite { settings });
	}

	/// Installs the auto exposure meter for every current and future render sink.
	///
	/// The meter adapts the exposure of every camera that asks for it with [`rendering::Camera::with_auto_exposure`]:
	/// it measures the scene light the camera's sinks show on the GPU and moves their exposure toward it over time,
	/// the way an eye adapts. Every other camera keeps its own exposure. Call it after the passes that write scene
	/// light, such as the visibility pipeline, the atmosphere sky, and
	/// [`GraphicsApplication::setup_exponential_height_fog_render_pass`], and before
	/// [`GraphicsApplication::setup_color_correction_render_pass`] and tone mapping. It leaves `main` unchanged. Use
	/// `render.pass.auto-exposure` to enable or bypass it at runtime; while bypassed, every camera keeps its own
	/// exposure.
	pub fn setup_auto_exposure_render_pass(&mut self) {
		self.renderer.add_render_pass(
			rendering::render_passes::camera_effects::auto_exposure::AutoExposureMeter,
			rendering::SinkScope::All,
		);
	}

	/// Installs depth of field for every current and future render sink.
	///
	/// The pass blurs `main` by each sink's camera lens, set with [`rendering::Camera::set_f_number`] and
	/// [`rendering::Camera::set_focus_distance`], within the blur diameters `settings` allow. Set
	/// [`DepthOfFieldPassSettings::max_blur_diameter`](rendering::render_passes::camera_effects::depth_of_field::DepthOfFieldPassSettings::max_blur_diameter)
	/// to bound its cost when the lens can blur widely. The `depth-of-field.circle-of-confusion` debug view shows how far
	/// each pixel is out of focus. Call it after the passes that write
	/// scene light and [`GraphicsApplication::setup_exponential_height_fog_render_pass`], and before [`GraphicsApplication::setup_motion_blur_render_pass`],
	/// [`GraphicsApplication::setup_lens_flare_render_pass`], [`GraphicsApplication::setup_bloom_render_pass`], and tone mapping. Use `render.pass.depth-of-field`
	/// to enable or bypass it at runtime.
	pub fn setup_depth_of_field_render_pass(
		&mut self,
		settings: rendering::render_passes::camera_effects::depth_of_field::DepthOfFieldPassSettings,
	) {
		self.renderer.add_render_pass(
			rendering::render_passes::camera_effects::depth_of_field::DepthOfField { settings },
			rendering::SinkScope::All,
		);
	}

	/// Installs the depth-of-field reference for every current and future render sink, bypassed.
	///
	/// While `render.pass.depth-of-field-reference=enabled`, each sink's view moves over its camera's aperture from frame
	/// to frame, and the pass replaces `main` with the mean of those frames: the lens's exact blur for a still scene,
	/// slow to converge, to compare [`GraphicsApplication::setup_depth_of_field_render_pass`] against. It starts over whenever the camera, its
	/// lens, or the window's size changes, and past 1,024 frames it averages the latest 1,024 or so. Call it where
	/// [`GraphicsApplication::setup_depth_of_field_render_pass`] goes, and bypass motion blur while it runs.
	pub fn setup_depth_of_field_reference_render_pass(&mut self) {
		self.renderer.add_render_pass(
			rendering::render_passes::camera_effects::depth_of_field::DepthOfFieldReference,
			rendering::SinkScope::All,
		);
		self.renderer
			.set_render_pass_state("depth-of-field-reference", rendering::render_pass::RenderPassState::Bypassed);
	}

	/// Installs motion blur for every current and future render sink.
	///
	/// The pass smears `main` along each pixel's motion since the previous frame, for the fraction of the frame
	/// `settings.shutter` stays open, so camera turns, camera moves, and moving meshes all blur. It reads the `Velocity`
	/// target, so install the visibility pipeline first. Call it after the passes that write scene light and
	/// [`GraphicsApplication::setup_exponential_height_fog_render_pass`], and before
	/// [`GraphicsApplication::setup_lens_flare_render_pass`], [`GraphicsApplication::setup_bloom_render_pass`], and tone mapping, so light glows over the blurred
	/// image. Later passes consume its remapped `main` output. Use `render.pass.motion-blur` to enable or bypass it at
	/// runtime, and `render.motion-blur.taps` to change the most taps per pixel; both also take a startup parameter.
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

	/// Installs a screen-space lens flare pass for every current and future render sink.
	///
	/// The pass casts tinted ghosts and a halo from scene-linear light above `settings.threshold`
	/// and adds them onto `main`. Call it after the passes that write scene light and before
	/// [`GraphicsApplication::setup_bloom_render_pass`] and tone mapping, so the ghosts glow with the rest of the scene.
	/// Later passes consume its remapped `main` output. Use `render.pass.lens-flare` to enable or
	/// bypass it at runtime.
	pub fn setup_lens_flare_render_pass(
		&mut self,
		settings: rendering::render_passes::camera_effects::lens_flare::LensFlarePassSettings,
	) {
		self.renderer.add_render_pass(
			rendering::render_passes::camera_effects::lens_flare::LensFlare { settings },
			rendering::SinkScope::All,
		);
	}

	/// Installs a film grain pass for every current and future render sink.
	///
	/// The pass gives the display-encoded picture the grain of scanned film stock, with `settings` choosing its strength,
	/// size, and how it follows brightness. Call it after tone mapping, color grading, and [`GraphicsApplication::setup_smaa_render_pass`], so
	/// none of them smooths the grain away, and before [`GraphicsApplication::setup_ui_render_pass`], so the UI stays clean. Use
	/// `render.pass.film-grain` to enable or bypass it at runtime.
	pub fn setup_film_grain_render_pass(
		&mut self,
		settings: rendering::render_passes::camera_effects::film_grain::FilmGrainPassSettings,
	) {
		use rendering::render_passes::camera_effects::film_grain::{FilmGrain, FilmGrainPass};

		self.renderer.add_pixel_step(FilmGrainPass::PIPELINE, FilmGrain { settings });
	}

	/// Installs exposure, white balance, tone curve, split tone, and saturation correction for every render sink.
	///
	/// Call this after every pass that writes scene light, such as
	/// [`GraphicsApplication::setup_bloom_render_pass`], so they are corrected too, and before a LUT or
	/// tone mapper, such as [`GraphicsApplication::setup_lut_render_pass`] or
	/// [`GraphicsApplication::setup_agx_tonemap_render_pass`], which then receive the corrected
	/// scene-linear `main`. Use `render.pass.color-correction` to enable or bypass it
	/// at runtime.
	pub fn setup_color_correction_render_pass(
		&mut self,
		settings: rendering::render_passes::tone_mapping::color_correction::ColorCorrectionPassSettings,
	) {
		use rendering::render_passes::tone_mapping::color_correction::{ColorCorrection, ColorCorrectionPass};

		self.renderer
			.add_pixel_step(ColorCorrectionPass::PIPELINE, ColorCorrection { settings });
	}

	/// Installs a fused ACEScg/ACEScct grading and SDR output pass from a prepared LUT.
	///
	/// The LUT must accept and return ACEScct values. The pass uses an AP1-aware
	/// fitted SDR transform; it does not claim ACES reference-transform compliance.
	/// Load it with [`crate::rendering::render_passes::tone_mapping::lut::PreparedLut::load`] on
	/// application-owned asynchronous work before calling this setup function. Call
	/// this after scene-linear effects. Later passes consume its remapped `main` output.
	pub fn setup_aces_color_grading_render_pass(
		&mut self,
		lut: crate::rendering::render_passes::tone_mapping::lut::PreparedLut,
		settings: crate::rendering::render_passes::tone_mapping::lut::LutPassSettings,
	) {
		self.setup_lut_workflow_render_pass(lut, LutWorkflow::Aces, settings);
	}

	/// Installs a fused ACEScct grading and ACES 2.0 SDR output pass from a prepared LUT.
	///
	/// The LUT must accept and return ACEScct values, like the LUT for
	/// [`GraphicsApplication::setup_aces_color_grading_render_pass`]. In place of that pass's fitted curve, this
	/// pass renders the look with the ACES 2.0 output transform for a Rec.709, D65,
	/// 100-nit display, which has softer mid-tone contrast, a longer highlight roll-off,
	/// and hue-preserving chroma compression. Load the LUT with
	/// [`crate::rendering::render_passes::tone_mapping::lut::PreparedLut::load`] on
	/// application-owned asynchronous work before calling this setup function. Call
	/// this after scene-linear effects, in place of a tone mapper. Later passes consume
	/// its remapped `main` output.
	pub fn setup_aces2_color_grading_render_pass(
		&mut self,
		lut: crate::rendering::render_passes::tone_mapping::lut::PreparedLut,
		settings: crate::rendering::render_passes::tone_mapping::lut::LutPassSettings,
	) {
		self.setup_lut_workflow_render_pass(lut, LutWorkflow::Aces2, settings);
	}

	/// Installs a color-grading pass that reads one baked table, in place of a look and its output transform.
	///
	/// The LUT must be a table its sidecar baked through a shader, such as the ACES 2.0 color-grading shader: the table
	/// then holds the look and the display transform together, and this pass costs one lookup per pixel. Colors between
	/// the table's entries are interpolated, so the picture approximates what
	/// [`GraphicsApplication::setup_aces2_color_grading_render_pass`] renders exactly; a larger table comes closer. Load the LUT with
	/// [`crate::rendering::render_passes::tone_mapping::lut::PreparedLut::load`] on application-owned asynchronous work before calling
	/// this setup function. Call this after scene-linear effects, in place of a tone mapper. Later passes consume its
	/// remapped `main` output.
	pub fn setup_baked_color_grading_render_pass(
		&mut self,
		lut: crate::rendering::render_passes::tone_mapping::lut::PreparedLut,
	) {
		// A baked table has no partial strength: its input and output are in different encodings.
		let settings = crate::rendering::render_passes::tone_mapping::lut::LutPassSettings { strength: 1.0 };
		self.setup_lut_workflow_render_pass(lut, LutWorkflow::Baked, settings);
	}

	/// Installs a fused DaVinci Wide Gamut/Intermediate grading and SDR output pass from a prepared LUT.
	///
	/// The LUT must accept and return DaVinci Wide Gamut/Intermediate values. The
	/// pass uses AgX for SDR display rendering and does not claim parity with
	/// DaVinci Resolve color management. Load it with
	/// [`crate::rendering::render_passes::tone_mapping::lut::PreparedLut::load`] on
	/// application-owned asynchronous work before calling this setup function. Call
	/// this after scene-linear effects. Later passes consume its remapped `main` output.
	pub fn setup_dwg_color_grading_render_pass(
		&mut self,
		lut: crate::rendering::render_passes::tone_mapping::lut::PreparedLut,
		settings: crate::rendering::render_passes::tone_mapping::lut::LutPassSettings,
	) {
		self.setup_lut_workflow_render_pass(lut, LutWorkflow::DaVinciWideGamut, settings);
	}

	/// Installs a 3D LUT grading pass from asynchronously prepared resource data.
	///
	/// Load the resource once with
	/// [`crate::rendering::render_passes::tone_mapping::lut::PreparedLut::load`] on
	/// application-owned asynchronous work. Each sink receives its own copy of the
	/// bytes, which its pass drops after the first upload. Call this after passes that
	/// produce the HDR `main` target and before tone mapping.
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

	/// Installs spatial SMAA for every current and future render sink.
	///
	/// This adds a self-contained post-scene pass without coalescing it with tone mapping
	/// or other independent passes. Call it after the setup that produces the `main` color
	/// input you want SMAA to filter, and before any overlay pass you want to keep sharp.
	pub fn setup_smaa_render_pass(&mut self) {
		self.renderer.add_render_pass(Smaa, rendering::SinkScope::All);
	}

	/// Installs temporal antialiasing for every current and future render sink, in place of
	/// [`GraphicsApplication::setup_smaa_render_pass`].
	///
	/// The pass jitters each sink's view by a fraction of a pixel every frame and blends the frames, so it smooths edges,
	/// thin lines, and shimmering highlights, and settles the noise of effects that sample per pixel. It rejects history
	/// that no longer matches the scene to keep moving objects from trailing. Call it after the scene pipeline, particles,
	/// and height fog, and before depth of field, motion blur, lens flare, bloom, and tone mapping. It needs the visibility
	/// pipeline, which writes the velocity it reprojects with. Use `render.pass.taa` to enable or bypass it, and the
	/// `render.taa.` parameters to tune it, at runtime.
	pub fn setup_taa_render_pass(&mut self, settings: rendering::render_passes::anti_aliasing::taa::TaaPassSettings) {
		let taa = rendering::render_passes::anti_aliasing::taa::Taa::new(settings, self.configure("render.taa."));
		self.renderer.add_render_pass(taa, rendering::SinkScope::All);
	}

	/// Installs exponential height fog for every current and future render sink.
	///
	/// The fog hides distant surfaces and the horizon behind mist that thins with altitude, lit by the sky and the
	/// newest [`DirectionalLight`](rendering::DirectionalLight). Call it after the scene pipeline and [`GraphicsApplication::setup_particles`], and before
	/// [`GraphicsApplication::setup_lens_flare_render_pass`], [`GraphicsApplication::setup_bloom_render_pass`], and tone mapping, so bright light glows through the
	/// fog. Use `render.pass.exponential-height-fog` to enable or bypass it at runtime.
	///
	/// The pass draws nothing until a fog exists. Next, create an [`rendering::ExponentialHeightFog`] through
	/// [`MessageScope::factory`](crate::core::messaging::message_bus::MessageScope::factory), in any tick, before or after the window:
	/// the pass reads the newest fog and sun from [`rendering::Sink`].
	pub fn setup_exponential_height_fog_render_pass(&mut self) {
		use rendering::render_passes::height_fog::{ExponentialHeightFogRenderPass, ExponentialHeightFogStep};

		self.renderer
			.add_pixel_step(ExponentialHeightFogRenderPass::PIPELINE, ExponentialHeightFogStep);
	}

	/// Installs the atmosphere sky as every sink's scene background.
	///
	/// Scene pipelines draw it after opaque surfaces and before transparent ones, so transparent surfaces blend over
	/// the sky. Use `render.pass.atmosphere sky` to enable or bypass it at runtime; bypassed, the background is black.
	///
	/// The newest [`DirectionalLight`](rendering::DirectionalLight) is the sky's sun: its illuminance sets the sky's brightness and color, and its
	/// transform sets the sun's direction. Without one, the sky stays black.
	///
	/// `settings` sets the atmosphere and how much of the screen the sky covers. The default fills the whole screen, below
	/// the horizon too. For a camera that never looks down past the horizon, set
	/// [`AtmosphereSkyRenderPassSettings::skip_below_horizon`] and a lower
	/// [`AtmosphereSkyRenderPassSettings::screen_height`], such as `0.5`, to draw fewer pixels.
	/// Use `render.sky.haze` to change [`AtmosphereSkyRenderPassSettings::haze`] at runtime.
	///
	/// The sky reads its sun from [`rendering::Sink::sun`], so a light created in any tick, before or after the window,
	/// lights it.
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
	use crate::ui::{Context, ElementContext, Engine, Size};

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
