//! Conventional setup components for [`GraphicsApplication`].
//!
//! [`GraphicsApplication::default_setup`] is the batteries-included path used by the `triangle`
//! example. Applications that replace a subsystem can call the remaining setup
//! functions individually; the `window` example demonstrates that narrower
//! composition.

impl GraphicsApplication {
	/// Installs the standard assets, input devices, audio worker, visibility
	/// rendering pipeline, and window.
	///
	/// After setup, create application actions and select scene lighting through
	/// [`GraphicsApplication::world`], then run the application with
	/// [`GraphicsApplication::do_loop`].
	pub fn default_setup(&mut self) {
		self.setup_default_resource_and_asset_management(configure_default_baking);

		self.setup_default_input();

		self.setup_default_audio();

		self.setup_pbr_visibility_shading_render_pipeline(SceneId::WORLD);

		self.setup_particles(SceneId::WORLD);

		self.setup_default_window();

		self.launch_deferred_tasks_thread();
	}

	/// Runs the application's deferred loading tasks and its [`Loader`](crate::rendering::resources::loading::Loader) on one
	/// application-owned loading thread.
	///
	/// Launch the thread after every subsystem has registered its loading work with
	/// [`GraphicsApplication::add_deferred_task`]. Tasks run in registration order,
	/// after the loader starts. Pipelines set up afterwards cannot add loader lanes.
	pub fn launch_deferred_tasks_thread(&mut self) {
		let _span = tracing::debug_span!("GraphicsApplication::launch_deferred_tasks_thread").entered();
		let (loader, tasks) = self.take_loading_work();
		self.threads
			.push(Thread::new(self.application.events().listener(), move |mut events| {
				let runtime = build_single_threaded_async_runtime();

				// Compio separates task execution from I/O polling. Enter the runtime so
				// resource futures can access it, then drive both halves until shutdown.
				runtime.enter(|| {
					if let Some(loader) = loader {
						loader.run(&runtime);
					}
					for task in tasks {
						task(&runtime);
					}
					drive_runtime(&runtime, || matches!(events.read(), Some(Events::Close)));
				});
			}));
	}

	/// Creates the 1920x1080 window used by the default headed setup.
	pub fn setup_default_window(&mut self) {
		self.window_factory()
			.create(Window::new(self.get_name(), Extent::rectangle(1920, 1080)));
	}

	/// In debug builds, connects the asset directory and the other [asset mounts](/docs/reference/assets#mounts) to the
	/// resource manager, with the bake services and asset handlers `configure` installs for the application's
	/// parameters.
	///
	/// Pass the function the application's own BELD passes to `resource_management::tools::beld::run`, such as
	/// [`configure_default_baking`], so a debug run and a release bake produce the same resources. Release builds
	/// intentionally leave the manager without asset processors and must receive their complete resource store from BELD.
	#[cfg_attr(not(debug_assertions), allow(unused_variables))]
	pub fn setup_default_resource_and_asset_management(
		&mut self,
		configure: impl FnOnce(&mut AssetManager, &[Parameter]) + Send + 'static,
	) {
		let _span = tracing::debug_span!("GraphicsApplication::setup_default_resource_and_asset_management").entered();
		#[cfg(debug_assertions)]
		{
			use resource_management::parameters::Parameters as _;

			use crate::configuration::{application_directory, resolve_application_path};

			// The asset manager's own options live in the `assets` scope; asset handlers still read the whole set.
			let options = self.parameters().scope("assets");
			let assets_path = resolve_application_path(options.get_parameter("path"), "assets");
			// The same mounts BELD reads, so a bake that reads `app:config.json` reads the file a release bake does.
			let sources = Mounts::from_parameters(
				FileStorageBackend::new(assets_path),
				&application_directory(),
				self.parameters(),
			)
			.unwrap_or_else(|error| panic!("{error}"));

			// The same patterns BELD reads, so a debug run never bakes what a release bake leaves out.
			let excluded = options
				.get_elements("exclude")
				.map(|pattern| utils::Glob::new(pattern.value()))
				.collect();
			let parameters = self.parameters().to_vec();
			let reporter = super::asset_stream::open(self.world());

			// The resource manager's host thread builds the asset manager over the store it keeps, so the manager that is
			// already shared starts baking without anyone handing the store over.
			self.resource_manager.install_assets(sources, move |asset_manager| {
				asset_manager.set_excluded_assets(excluded);
				configure(asset_manager, &parameters);
				asset_manager.set_parameters(parameters);
				asset_manager.set_bake_reporter(reporter);
			});
		}
	}

	/// Installs the device classes expected by [`super::process_default_window_input`].
	///
	/// Next, create application-level actions through [`GraphicsApplication::world`].
	/// The application tick translates window events and emits their resolved action
	/// values.
	pub fn setup_default_input(&mut self) {
		let _span = tracing::debug_span!("GraphicsApplication::setup_default_input").entered();
		let input = &mut self.input.collector;
		let pointer = register_pointer_device_class(input);
		let mouse = register_mouse_device_class(input);
		let keyboard = register_keyboard_device_class(input);
		let gamepad = register_gamepad_device_class(input);
		self.input.gamepad_class = Some(gamepad);
		self.input.keyboard_class = Some(keyboard);
		// The first preferences report may come before input is set up, so the keyboard takes it here too.
		input.set_repeat(keyboard, super::keyboard_repeat(&self.system_preferences));
		input.create_device(&pointer);
		input.create_device(&mouse);
		input.create_device(&keyboard);
		input.create_device(&gamepad);
	}

	/// Starts the audio worker, its byte-bounded global sample pool, and the
	/// router that hands it every scene's playbacks.
	///
	/// The output layout comes from the `audio.speakers` parameter: `auto` (the default), `mono`, `stereo`, or `5.1`.
	/// An unattended run (the `unattended` parameter) opens no device and mixes silently.
	/// Next, submit a [`crate::audio::generator::Generator`] through
	/// [`GraphicsApplication::generator_factory`] to make it available to the audio
	/// worker, or publish an [`crate::audio::graph::AudioGraph`] or an [`crate::audio::graph::AudioGraphAsset`] on a scene, with a
	/// transform under its handle to hear it through the scene's [`crate::audio::Microphone`].
	pub fn setup_default_audio(&mut self) {
		let _span = tracing::debug_span!("GraphicsApplication::setup_default_audio").entered();
		use resource_management::parameters::Parameters as _;

		let layout = self.parameters().get_parameter("audio.speakers").and_then(speaker_layout);
		// No one listens to an unattended run, so it never plays on the machine's speakers.
		let audible = self.clock.unattended.is_none();
		let (mut router, link) = AudioRouter::new(self.world());
		// Scenes created before audio was set up are heard too; `create_scene` adds the later ones.
		for scene in &self.scenes[1..] {
			router.follow(&scene.scope);
		}
		crate::simulation::time::TimeSink::on_time_state(&mut router, self.clock.world.state());
		self.audio_router = Some(router);

		let pool = self
			.parameters()
			.get_parameter("audio.sample-pool-mib")
			.and_then(sample_pool_config)
			.unwrap_or_default();
		let (mut sample_loader_client, sample_loader) = AudioSampleLoader::new(self.resource_manager.clone(), pool);

		self.add_deferred_task(move |runtime| {
			runtime.spawn(sample_loader.run()).detach();
		});

		self.threads.push(Thread::new(self.application.events().listener(), {
			let mut generators_listener = self.generator_factory.listener();

			move |mut receiver| {
				let mut audio_system = DefaultAudioSystem::new(layout, audible);

				let _span = debug_span!("Render audio").entered();

				loop {
					if matches!(receiver.read(), Some(Events::Close)) {
						break;
					}

					while let Some(message) = generators_listener.read() {
						audio_system.create_generator(message.into_data());
					}

					// Each command is O(1) on the audio side; the router decided every lookup.
					while let Ok(Some(command)) = link.commands.try_recv_realtime() {
						match command {
							AudioCommand::Play {
								voice,
								source,
								channel,
								placement,
							} => {
								// Starting a voice replaces what its slot played before any completion can be adopted.
								audio_system.start_voice(voice, channel, placement);
								sample_loader_client.queue(voice, source);
							}
							AudioCommand::Stop(voice) => {
								sample_loader_client.remove(voice);
								audio_system.stop_voice(voice);
							}
							AudioCommand::Place { voice, placement } => audio_system.place_voice(voice, placement),
							AudioCommand::ChannelVolume { channel, volume } => audio_system.set_channel_volume(channel, volume),
							AudioCommand::OutputDevice(device) => audio_system.set_output_device(device.as_deref()),
							AudioCommand::SetPaused(paused) => audio_system.set_paused(paused),
						}
					}

					audio_system.flush_sample_lease_releases(|id| sample_loader_client.return_lease(id));
					if audio_system.take_refill_request() {
						sample_loader_client.request_refill();
					}

					sample_loader_client.update(|voice, sample, render_plan| {
						audio_system.create_audio_graph(voice, sample, render_plan);
					});
					sample_loader_client.drain_failed(|voice| audio_system.finish_voice(voice));
					audio_system.flush_finished_voices(|voice| matches!(link.finished.try_send_realtime(voice), Ok(true)));

					audio_system.render_available();
				}

				log::debug!("Exiting audio thread");
			}
		}));
	}

	/// Creates the world's animation system from the application's `animation` parameters.
	///
	/// Call before starting the loading thread and creating animators. Next, register graphs with
	/// [`AnimationSystem::register`](crate::animation::system::AnimationSystem::register) and step the system each frame.
	pub fn setup_animation_system(&mut self) -> crate::animation::system::AnimationSystem {
		let _span = tracing::debug_span!("GraphicsApplication::setup_animation_system").entered();
		use resource_management::parameters::Parameters as _;

		let (system, worker) = crate::animation::system::AnimationSystem::new(
			self.world(),
			self.resource_manager_handle(),
			self.parameters().scope("animation"),
		);

		self.add_deferred_task(move |runtime| {
			runtime.spawn(worker.run()).detach();
		});

		system
	}

	/// Creates the world's sequence system with the track kinds `kinds` and queues its load worker on the loading
	/// thread.
	///
	/// Pass [`TrackKinds::with_engine_kinds`](crate::sequence::TrackKinds::with_engine_kinds) plus your application's
	/// kinds. Once the window that cutscenes cut is open, pass its handle to
	/// [`SequenceSystem::set_window`](crate::sequence::SequenceSystem::set_window). Next, step the system each simulation step with
	/// [`SequenceSystem::step`](crate::sequence::SequenceSystem::step), after gameplay tasks and before animation and
	/// physics.
	pub fn setup_sequence_system(&mut self, kinds: crate::sequence::TrackKinds) -> crate::sequence::SequenceSystem {
		let _span = tracing::debug_span!("GraphicsApplication::setup_sequence_system").entered();
		let (system, worker) =
			crate::sequence::SequenceSystem::new(self.world(), self.messages(), kinds, self.resource_manager_handle());

		self.add_deferred_task(move |runtime| {
			runtime.spawn(worker.run()).detach();
		});

		system
	}

	/// Creates the world's segment system and queues its load worker on the loading thread.
	///
	/// Call it before starting the loading thread and spawning levels with segments. Next, step the system each tick with
	/// [`SegmentSystem::step`](crate::gameplay::SegmentSystem::step), passing where the camera is, and cascade the
	/// world's [`SceneGraph`](crate::gameplay::SceneGraph) after it.
	pub fn setup_segment_system(&mut self) -> crate::gameplay::SegmentSystem {
		let (system, worker) = crate::gameplay::SegmentSystem::new(self.world(), self.resource_manager_handle());

		self.add_deferred_task(move |runtime| {
			runtime.spawn(worker.run()).detach();
		});

		system
	}

	/// Creates an [`AnimationPool`] with the given decoded-clip byte budget and
	/// queues its load worker on the application's loading thread.
	///
	/// Next, call [`AnimationPool::update`] once per tick before advancing graph
	/// players that share the pool, then create animation graphs through
	/// [`crate::animation::graph::AnimationGraphPlayer`].
	pub fn setup_animation_pool(&mut self, byte_budget: NonZeroUsize) -> AnimationPool {
		// The pool owns pose evaluation state on the application thread while its
		// worker resolves animation resources asynchronously.
		let (pool, worker) = AnimationPool::new(self.resource_manager_handle(), byte_budget);

		self.add_deferred_task(move |runtime| {
			runtime.spawn(worker.run()).detach();
		});

		pool
	}
}

/// Runs the tasks of `runtime` until `stop` returns `true`, on the thread that entered the runtime.
///
/// The loop wakes for ready tasks, finished I/O, and the earliest timer, so timed tasks such as the loader's
/// completion checks run on time. While nothing is ready, it still checks `stop` at least every 6 ms.
pub fn drive_runtime(runtime: &compio::runtime::Runtime, mut stop: impl FnMut() -> bool) {
	const MAX_IDLE: std::time::Duration = std::time::Duration::from_millis(6);

	while !stop() {
		let timeout = if runtime.run() {
			std::time::Duration::ZERO
		} else {
			runtime.current_timeout().map_or(MAX_IDLE, |timer| timer.min(MAX_IDLE))
		};
		runtime.poll_with(Some(timeout));
	}
}

/// Creates the single-threaded runtime used by default background workers.
pub fn build_single_threaded_async_runtime() -> compio::runtime::Runtime {
	compio::runtime::Runtime::new().unwrap_or_else(|error| {
		panic!(
			"Failed to create a background worker's runtime. The most likely cause is that the process ran out of file handles, since each runtime opens one for its event queue. Raise the open file limit before you start the application, such as with `ulimit -n 10240`. Error: {error}"
		)
	})
}

/// A loading operation that spawns its work on the provided runtime.
pub(crate) type DeferredTask = Box<dyn FnOnce(&compio::runtime::Runtime) + Send>;

/// Configures `asset_manager` to bake the way the standard engine does: installs the bake services every handler
/// shares, then the material, model, image, font, terrain, audio, and standalone-shader handlers, for the visibility renderer
/// configured by the `render` scope of `parameters`.
///
/// Pass it to [`GraphicsApplication::setup_default_resource_and_asset_management`] and to `resource_management::tools::beld::run`, so a debug run
/// and a baked store produce the same resources from the same assets with the same services. An application with its
/// own formats calls it, then adds its handlers with [`AssetManager::add_asset_handler`], in one function it passes to
/// both.
///
/// The services are [`default_image_processor`], one [`VisibilityShaderGenerator`] that `.bema` `World` materials and
/// glTF and FBX materials all target, one [`UiShaderGenerator`] that `.bema` `UI` materials target, and the [`CommonShaderGenerator`] transform, which leaves out of standalone shaders the
/// features the parameters leave out. Impostors bake with the engine's impostor baker, which draws their atlases with the
/// visibility renderer's shaders, and the proxies of a level's cells bake their surfaces with the engine's proxy
/// surface baker, which traces rays into the cells' meshes.
pub fn configure_default_baking(asset_manager: &mut AssetManager, parameters: &[Parameter]) {
	let features = VisibilityFeatures::from_parameters(parameters.scope(RENDER_PARAMETERS));

	// A full bake skips the engine assets only left-out features use, and assembles the shaders gathered from every
	// material last: the renderer's, and, where shaders compile to DXIL, the DX12 variants of every specialized one.
	asset_manager.set_discovery_filter(move |id| !features.excludes(id));
	asset_manager.set_assembled_resources(
		features
			.assembled_resources()
			.iter()
			.chain(shader_variants_resources())
			.chain(std::iter::once(&resource_management::resources::shading::pipeline::FUSION_CATALOG_ID))
			.map(|id| (*id).to_string())
			.collect(),
	);
	asset_manager.set_image_processor(default_image_processor());
	// Impostors draw their atlases with the visibility renderer's own shaders.
	// The GPU bakes share one device and I/O queue, on a thread that lives as long as the bakers do.
	let bake_worker = crate::rendering::baking::spawn_bake_worker();
	asset_manager.set_impostor_baker(crate::rendering::impostors::bake::VisibilityBaker {
		worker: bake_worker.clone(),
	});
	// Cell proxies record their surfaces by tracing rays into the cell's meshes, read with the materials' own code.
	asset_manager.set_proxy_surface_baker(crate::rendering::proxies::bake::TransferBaker {
		worker: bake_worker.clone(),
	});
	let visibility = VisibilityShaderGenerator::with_features(features);
	// Impostor materials share the visibility renderer's shaders, with the frame blend in front of their graphs.
	asset_manager.set_program_generator(resource_management::asset::impostor::IMPOSTOR_DOMAIN, visibility.impostors());
	// Decal materials have no shader of their own: the opaque evaluation shaders embed them.
	asset_manager.set_program_generator(crate::rendering::decal::DECAL_DOMAIN, visibility.decals());
	asset_manager.set_program_generator(WORLD_DOMAIN, visibility);
	asset_manager.set_program_generator(UI_DOMAIN, UiShaderGenerator::new());
	asset_manager.set_program_transform(CommonShaderGenerator::with_features(features));

	asset_manager.add_asset_handler(BEMAAssetHandler);
	// Lightmaps bake at the meshes' lightmap UVs, so meshes get them only in a bake that builds lightmaps in.
	asset_manager.add_asset_handler(FBXAssetHandler::default().with_lightmap_uvs(features.baked_gi));
	asset_manager.add_asset_handler(GLTFAssetHandler::default().with_lightmap_uvs(features.baked_gi));
	asset_manager.add_asset_handler(UsdAssetHandler);
	// The image and EXR handlers both handle `Image` sources and the asset manager picks the first match, so the image
	// handler must come first.
	asset_manager.add_asset_handler(ImageAssetHandler);
	asset_manager.add_asset_handler(IESAssetHandler);
	asset_manager.add_asset_handler(PipelineAssetHandler);
	asset_manager.add_asset_handler(FusionAssetHandler);
	asset_manager.add_asset_handler(FlipbookAssetHandler);
	asset_manager.add_asset_handler(VideoFlipbookAssetHandler);
	asset_manager.add_asset_handler(LevelAssetHandler::default());
	asset_manager.add_asset_handler(PrefabAssetHandler);
	asset_manager.add_asset_handler(AudioGraphAssetHandler);
	asset_manager.add_asset_handler(SequenceAssetHandler);
	asset_manager.add_asset_handler(SetupAssetHandler);
	asset_manager.add_asset_handler(ParticleSystemAssetHandler);
	asset_manager.add_asset_handler(EXRAssetHandler);
	asset_manager.add_asset_handler(EnvironmentMapAssetHandler);
	asset_manager.add_asset_handler(TerrainAssetHandler);
	asset_manager.add_asset_handler(LUTAssetHandler);
	asset_manager.add_asset_handler(FontAssetHandler);
	asset_manager.add_asset_handler(SvgAssetHandler);
	asset_manager.add_asset_handler(WAVAssetHandler);
	asset_manager.add_asset_handler(OGGAssetHandler);
	asset_manager.add_asset_handler(BESLShaderAssetHandler);
	asset_manager.add_asset_handler(crate::animation::matching::MotionDatabaseAssetHandler);
	// Debug builds draw thumbnails of images, materials, and meshes for tools; release bakes never store them.
	#[cfg(debug_assertions)]
	asset_manager
		.add_asset_handler(resource_management::asset::handler::implementations::thumbnail::ThumbnailAssetHandler::default());
	// Only a project that builds baked GI in traces lightmaps, which needs a GPU that traces rays.
	if features.baked_gi {
		asset_manager.add_asset_handler(crate::gameplay::level::lightmap::LightmapAssetHandler { worker: bake_worker });
	}
}

/// Returns an image processor with GPU mip and environment-map generators, falling back to CPU generation for each one
/// whose GPU setup fails.
///
/// [`configure_default_baking`] installs it with [`AssetManager::set_image_processor`].
pub fn default_image_processor() -> ImageProcessor {
	let mips = MipGenerator::Gpu(MaterialMipGenerator::lazy_default_gpu());
	let ibl = IBLGenerator::with_lazy_default_gpu();

	ImageProcessor::new(mips, ibl)
}

use std::num::NonZeroUsize;

#[cfg(debug_assertions)]
use resource_management::asset::{FileStorageBackend, Mounts};
use resource_management::parameters::Parameter;
use resource_management::parameters::Parameters as _;
use resource_management::{
	asset::{
		handler::implementations::{
			audio::audio_graph::AudioGraphAssetHandler,
			audio::ogg::OGGAssetHandler,
			audio::wav::WAVAssetHandler,
			environment::EnvironmentMapAssetHandler,
			font::FontAssetHandler,
			images::exr::EXRAssetHandler,
			images::flipbook::{FlipbookAssetHandler, VideoFlipbookAssetHandler},
			images::ies::IESAssetHandler,
			images::image::ImageAssetHandler,
			images::lut::LUTAssetHandler,
			images::svg::SvgAssetHandler,
			models::fbx::FBXAssetHandler,
			models::gltf::GLTFAssetHandler,
			models::level::LevelAssetHandler,
			models::prefab::PrefabAssetHandler,
			models::terrain::TerrainAssetHandler,
			models::usd::UsdAssetHandler,
			sequence::{SequenceAssetHandler, SetupAssetHandler},
			shaders::bema::{BEMAAssetHandler, WORLD_DOMAIN, shader_variants_resources},
			shaders::besl::BESLShaderAssetHandler,
			shaders::fusion::FusionAssetHandler,
			shaders::particles::ParticleSystemAssetHandler,
			shaders::pipeline::PipelineAssetHandler,
		},
		manager::AssetManager,
	},
	processing::ibl::IBLGenerator,
	processing::processors::image::ImageProcessor,
	resources::image::mips::{MipGenerator, gpu::MaterialMipGenerator},
};
use tracing::debug_span;
use utils::Extent;

use super::GraphicsApplication;
use crate::rendering::SceneId;
use crate::rendering::pipelines::visibility::CommonShaderGenerator;
use crate::rendering::pipelines::visibility::{RENDER_PARAMETERS, VisibilityFeatures, VisibilityShaderGenerator};
use crate::ui::material::{UI_DOMAIN, UiShaderGenerator};
use crate::{
	animation::graph::AnimationPool,
	audio::{
		audio_system::DefaultAudioSystem,
		routing::{AudioCommand, AudioRouter},
		sample_loader::{AudioSampleLoader, AudioSamplePoolConfig},
	},
	core::{
		execution::thread::{Events, Thread},
		messaging::listener::Listener as _,
	},
	input::utils::{
		register_gamepad_device_class, register_keyboard_device_class, register_mouse_device_class,
		register_pointer_device_class,
	},
	rendering::targets::window::Window,
};

/// The bytes in one MiB, the unit `audio.sample-pool-mib` takes.
const MIB: NonZeroUsize = NonZeroUsize::new(1024 * 1024).unwrap();

/// Returns the sample pool the `audio.sample-pool-mib` parameter sizes, or `None` for the default: for a value that
/// isn't a whole number of one or more MiB, which the log reports.
fn sample_pool_config(parameter: &resource_management::parameters::Parameter) -> Option<AudioSamplePoolConfig> {
	parameter
		.parse::<NonZeroUsize>()
		.ok()
		.and_then(|mib| mib.checked_mul(MIB))
		.map(AudioSamplePoolConfig::new)
		.or_else(|| {
			log::warn!(
				"Audio sample pool size `{}` is invalid, so the pool keeps its default. The most likely cause is a value that isn't a whole number of MiB. Set `audio.sample-pool-mib` to a whole number of one or more.",
				parameter.value()
			);
			None
		})
}

/// Returns the layout the `audio.speakers` parameter asks for, or `None` to follow the device: for `auto`, and for an
/// unknown value, which the log reports.
fn speaker_layout(
	parameter: &resource_management::parameters::Parameter,
) -> Option<ahi::audio_hardware_interface::ChannelLayout> {
	if parameter.value() == "auto" {
		return None;
	}
	parameter
		.parse()
		.inspect_err(|error| {
			log::warn!(
				"{error} Audio follows the device's speakers instead. Set `audio.speakers` to `auto`, `mono`, `stereo`, or `5.1`."
			)
		})
		.ok()
}
