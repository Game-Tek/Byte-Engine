use super::{MainPlace, SceneId, SinkEntry, SinkMode, SinkTarget, gpu_metric_name, jitter_offset, main_places, scene_order};

/// The last pass that replaces `main` writes the final target and the overlays after it draw over it, as the
/// [terminal pass](/docs/reference/rendering#pipelines-and-passes) rule gives it.
#[test]
fn overlays_after_the_last_replacement_draw_over_the_final_target() {
	use MainPlace::{Before, Over, Terminal};
	// Overlay, pass, pass, overlay, overlay: the first overlay has a pass after it, so it is not at the end.
	let places = main_places(&[true, false, false, true, true], true);
	assert_eq!(places.as_slice(), [Before, Before, Terminal, Over, Over]);
	assert_eq!(main_places(&[false, false], true).as_slice(), [Before, Terminal]);
	// With only overlays, the scene's `main` is copied to the final target and every overlay draws over it.
	assert_eq!(main_places(&[true, true], true).as_slice(), [Over, Over]);
	// A sink with no `main` at all has nothing to draw over, so its last overlay starts the picture.
	assert_eq!(main_places(&[true, true], false).as_slice(), [Before, Terminal]);
	assert!(main_places(&[], true).is_empty());
}

/// The offsets repeat every 8 frames, stay inside the pixel, and average near its center, as the
/// [jitter](/docs/reference/rendering#jitter) specification gives them.
#[test]
fn jitter_offsets_cycle_through_the_halton_points_inside_the_pixel() {
	let offsets = (0..8).map(|frame| jitter_offset(frame, 1.0)).collect::<Vec<_>>();
	assert_eq!(offsets[0], [0.0, 1.0 / 3.0 - 0.5]);
	assert_eq!(offsets[1], [-0.25, 2.0 / 3.0 - 0.5]);
	assert!(offsets.iter().all(|[x, y]| x.abs() < 0.5 && y.abs() < 0.5));
	assert!((0..8).all(|frame| jitter_offset(frame, 1.0) == jitter_offset(frame + 8, 1.0)));
	let [sum_x, sum_y] = offsets.iter().fold([0.0, 0.0], |[sx, sy], [x, y]| [sx + x, sy + y]);
	assert!((sum_x / 8.0).abs() < 0.07 && (sum_y / 8.0).abs() < 0.07);
}

/// A render pixel half an output pixel wide takes ⌈8 / 0.5²⌉ = 32 offsets, as the
/// [jitter](/docs/reference/rendering#jitter) specification gives them.
#[test]
fn jitter_offsets_take_more_phases_at_a_lower_render_scale() {
	let period =
		|scale: f32| (1..=64).find(|&n| (0..64).all(|frame| jitter_offset(frame, scale) == jitter_offset(frame + n, scale)));
	assert_eq!(period(1.0), Some(8));
	assert_eq!(period(0.5), Some(32));
}

/// Saves `data` to a fresh path under the system's temporary directory and returns what the file holds
/// afterwards, or `None` when there is no file. `existing` is what the file holds before the save.
fn saved(name: &str, existing: Option<&[u8]>, data: ghi::resources::pipelines::CacheData) -> Option<Vec<u8>> {
	let path = std::env::temp_dir().join(format!("byte-engine-{}-{name}.pipelines", std::process::id()));
	if let Some(existing) = existing {
		std::fs::write(&path, existing).unwrap();
	}
	let result = super::save_pipeline_cache(&path, data);
	let contents = std::fs::read(&path).ok();
	let _ = std::fs::remove_file(&path);
	result.unwrap();
	contents
}

/// New pipelines are appended to the loaded file, a file the device kept nothing of is replaced, and a run that
/// compiled nothing touches no file.
#[test]
fn pipeline_cache_save_appends_replaces_or_skips_the_file() {
	let data = |loaded: &'static [u8], added: &'static [u8]| ghi::resources::pipelines::CacheData { loaded, added };
	let cases: [(&str, Option<&[u8]>, _, Option<&[u8]>); 4] = [
		("append", Some(b"old"), data(b"old", b"new"), Some(b"oldnew")),
		("replace", Some(b"stale file"), data(b"", b"new"), Some(b"new")),
		("create", None, data(b"", b"new"), Some(b"new")),
		("unchanged", None, data(b"old", b""), None),
	];
	for (name, existing, data, expected) in cases {
		assert_eq!(saved(name, existing, data).as_deref(), expected, "{name}");
	}
}

#[test]
fn gpu_metrics_are_named_by_kind_and_sink() {
	assert_eq!(
		gpu_metric_name("scene", "VisibilityPipelineManager", 0),
		"scene.VisibilityPipelineManager"
	);
	assert_eq!(gpu_metric_name("stage", "shadow-maps", 0), "stage.shadow-maps");
	assert_eq!(gpu_metric_name("pass", "Bloom", 2), "pass.Bloom@2");
}

/// A window with its own graph has no camera, so it sorts after every scene, the world included: a scene pipeline that
/// took it for its first camera fitted shadows to a view that sees nothing.
#[test]
#[allow(unsafe_code, reason = "The test makes up an opaque GHI handle, which nothing uses.")]
fn a_window_without_a_camera_belongs_to_no_scene() {
	let handle = crate::core::handle::Handle::from_id(1);
	// SAFETY: The value is nonzero, and both handles are transparent over the same opaque representation.
	let image = unsafe { std::mem::transmute::<u64, crate::ghi::ImageHandle>(1) };
	let sink = |mode| {
		Some(SinkEntry {
			target: SinkTarget::Image {
				handle,
				scene: SceneId::WORLD,
				image,
				extent: utils::Extent::square(1),
			},
			mode,
			tails: Default::default(),
		})
	};
	let sinks = [
		sink(SinkMode::WindowGraph { built: true }),
		sink(SinkMode::Scene {
			camera: handle,
			last_shown: None,
			last_view: None,
			pending_init: false,
			cache: super::scene_cache::SceneFrameCache::default(),
		}),
	];
	assert_eq!(scene_order(&sinks, 1), SceneId::WORLD.index());
	assert_eq!(scene_order(&sinks, 0), usize::MAX);
}

#[cfg(target_os = "macos")]
#[test]
fn post_acquire_watchdog_distinguishes_off_cpu_blocking_from_thread_cpu() {
	let metrics = crate::core::metrics::Metrics::new();
	let watchdog = super::PostAcquireWatchdog::new(&metrics);
	let start = super::PostAcquireStart::now();
	// Sleeping puts the thread off-CPU, so elapsed wall time must clearly exceed thread CPU time.
	std::thread::sleep(std::time::Duration::from_millis(20));
	watchdog.record(&metrics, start);
	metrics.end_tick(crate::core::metrics::TickClock {
		tick: 0,
		frame: Some(0),
		time: std::time::Duration::from_millis(20),
		delta: std::time::Duration::from_millis(20),
		presented: true,
	});
	let rows = serde_json::to_value(metrics.ticks_since(None)).unwrap();
	let cpu_map = rows[0]["cpu"].as_object().unwrap();
	let wall_ms = cpu_map["Renderer::post_acquire_wall"].as_f64().unwrap();
	let thread_cpu_ms = cpu_map["Renderer::post_acquire_cpu"].as_f64().unwrap();
	assert!(wall_ms >= 15.0, "expected >=15 ms wall time, got {wall_ms} ms");
	assert!(
		wall_ms > thread_cpu_ms + 10.0,
		"expected wall ({wall_ms} ms) to exceed thread CPU ({thread_cpu_ms} ms) during sleep"
	);
}
