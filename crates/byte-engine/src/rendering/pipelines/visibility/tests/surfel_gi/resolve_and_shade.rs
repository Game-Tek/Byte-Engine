//! Tests of resolving surfel light into pixels and shading ray hits.

use super::*;

impl WallSink {
	pub(super) fn new() -> Self {
		let program = asset!("surfel-resolve.besl");
		let mut parameters = program.buffer("surfel_resolve_parameters");
		for (m, v) in [
			("view_to_world", Value::Mat4F(IDENTITY_MATRIX)),
			("debug_view_first_slot", Value::U32(0)),
			("spawn_tiles_per_row", Value::U32(1)),
			("spawn_tile_count", Value::U32(1)),
			("spawn_probability", Value::F32(1.0)),
		] {
			parameters.write(m, v).expect(m);
		}
		let texels = vec![[WALL_DEPTH, 0.0, 0.0, 1.0]; (RESOLVE_EXTENT * RESOLVE_EXTENT) as usize];
		Self {
			view: screen_view_buffer(&program, "screen_view", RESOLVE_EXTENT, RESOLVE_EXTENT),
			spawns: program.array_buffer("surfel_spawns", 1),
			depth: Texture::from_texels(RESOLVE_EXTENT, RESOLVE_EXTENT, &texels),
			normals: empty_image(RESOLVE_EXTENT, RESOLVE_EXTENT),
			history: empty_image(RESOLVE_EXTENT, RESOLVE_EXTENT),
			weights: empty_image(RESOLVE_EXTENT, RESOLVE_EXTENT),
			parameters,
			program,
		}
	}

	pub(super) fn wall_point(pixel: [u32; 2]) -> [f32; 3] {
		let [x, y] = ssgi_ray_at(pixel[0], pixel[1], RESOLVE_EXTENT);
		[x * WALL_DEPTH, y * WALL_DEPTH, WALL_DEPTH]
	}

	fn dispatch_resolve(&mut self, set: &mut SurfelSet, history_texs: Option<&mut [Texture; 4]>) {
		let program = &self.program;
		let mut descriptors = program.bindings();
		set.bind(program, &mut descriptors);
		descriptors.bind_buffer("screen_view", &mut self.view);
		descriptors.bind_buffer("surfel_resolve_parameters", &mut self.parameters);
		descriptors.bind_buffer("surfel_spawns", &mut self.spawns);
		descriptors.bind_texture("depth_pyramid", &mut self.depth);
		if let Some([hist, wts, depth, norms]) = history_texs {
			descriptors.bind_texture("surfel_previous_history", hist);
			descriptors.bind_texture("surfel_previous_weights", wts);
			descriptors.bind_texture("surfel_previous_depth", depth);
			descriptors.bind_texture("surfel_previous_normals", norms);
		}
		descriptors.bind_image("normal_output", &mut self.normals);
		descriptors.bind_image("surfel_history_output", &mut self.history);
		descriptors.bind_image("surfel_weights_output", &mut self.weights);
		run_workgroup_containing::<TILE_WORKGROUP_SIZE>(&self.program, descriptors, TILE_WORKGROUP_WIDTH, [0, 0]);
	}

	pub(super) fn resolve(&mut self, set: &mut SurfelSet) {
		self.dispatch_resolve(set, None);
	}

	pub(super) fn resolve_over_history(&mut self, set: &mut SurfelSet, light: [f32; 4], confidence: f32) {
		for (m, v) in [
			("current_view_to_previous_clip", Value::Mat4F(column_major(ssgi_projection()))),
			("current_view_to_previous_view", Value::Mat4F(IDENTITY_MATRIX)),
			("history_valid", Value::U32(1)),
			("history_exposure_ratio", Value::F32(1.0)),
		] {
			self.parameters.write(m, v).expect(m);
		}
		let tex = |val: [f32; 4]| {
			Texture::from_texels(
				RESOLVE_EXTENT,
				RESOLVE_EXTENT,
				&vec![val; (RESOLVE_EXTENT * RESOLVE_EXTENT) as usize],
			)
		};
		let mut prev = [
			tex(light),
			tex([confidence, 0.0, 0.0, 0.0]),
			tex([WALL_DEPTH, 0.0, 0.0, 1.0]),
			tex(SSGI_WALL_NORMAL),
		];
		self.dispatch_resolve(set, Some(&mut prev));
	}

	pub(super) fn spawn(&self, member: &str) -> Value {
		self.spawns.read(Place::from(0).member(member)).expect(member)
	}

	pub(super) fn light(&self, pixel: [u32; 2]) -> [f32; 4] {
		rgba(&self.history, pixel)
	}

	pub(super) fn confidence(&self, pixel: [u32; 2]) -> f32 {
		rgba(&self.weights, pixel)[0]
	}
}

#[test]
pub(super) fn surfel_resolve_blends_the_light_of_the_surfels_around_each_pixel() {
	let passes = SurfelPasses::new();
	let mut set = SurfelSet::new(&passes);
	let mut sink = WallSink::new();
	let (near, far, young) = ([0.5, 0.25, 0.125, 0.75], [0.25, 0.5, 1.0, 0.25], [1.0, 2.0, 3.0, 0.5]);
	for (slot, pixel, light, weight) in [
		(0, [1, 1], near, 1.0),
		(1, [5, 1], far, 1.0),
		(2, [1, 6], [8.0, 8.0, 8.0, 1.0], 0.0),
		(3, [6, 6], young, 0.25),
	] {
		set.place(slot, WallSink::wall_point(pixel), WALL_NORMAL);
		set.set_record(slot, "irradiance", Value::Vec4F16(light.map(f16::from_f32)));
		set.set_record(slot, "weight", Value::F32(weight));
	}
	passes.run_grid(&mut set);
	sink.resolve(&mut set);

	assert_rgba_close(sink.light([1, 1]), near, 0.0001);
	assert_rgba_close(sink.light([5, 1]), far, 0.0001);
	assert_rgba_close(sink.light([3, 1]), std::array::from_fn(|c| (near[c] + far[c]) * 0.5), 0.001);
	assert!((sink.confidence([1, 1]) - 1.0).abs() < 0.0001);
	assert_rgba_close(sink.light([6, 6]), young, 0.001);
	assert!((sink.confidence([6, 6]) - 0.25).abs() < 0.0001);
	for pixel in [[1, 6], [7, 3]] {
		assert_rgba_close(sink.light(pixel), [0.0; 4], 0.0);
		assert_eq!(sink.confidence(pixel), 0.0, "pixel {pixel:?}");
	}
}

#[test]
pub(super) fn surfel_resolve_occlusion_hides_a_surfel_behind_a_wall() {
	let passes = SurfelPasses::new();
	let mut set = SurfelSet::new(&passes);
	let mut sink = WallSink::new();
	let (clear, walled) = ([0.5, 0.25, 0.125, 0.75], [8.0, 8.0, 8.0, 0.25]);
	for (slot, pixel, light) in [(0, [2, 2], clear), (1, [4, 2], walled), (2, [6, 6], walled)] {
		set.place(slot, WallSink::wall_point(pixel), WALL_NORMAL);
		set.set_record(slot, "irradiance", Value::Vec4F16(light.map(f16::from_f32)));
	}
	for slot in [1, 2] {
		set.set_depths(slot, 0.001);
	}
	passes.run_grid(&mut set);
	sink.resolve(&mut set);

	assert_rgba_close(sink.light([3, 2]), clear, 0.0001);
	assert_rgba_close(sink.light([2, 2]), clear, 0.0001);
	assert_rgba_close(sink.light([5, 6]), [0.0, 0.0, 0.0, 1.0], 1e-6);
	assert!(sink.confidence([5, 6]) > 0.0);
}

pub(super) const WHITE_HIT: &str = "
main: fn (input: StageInput, payload: HitSurface) -> HitSurface {
	let hit_surface: HitSurface = payload;
	hit_surface.albedo = vec3f16(1.0, 1.0, 1.0);
	hit_surface.front_face = 1;
	hit_surface.emission = vec3f(0.0, 0.0, 0.0);
	hit_surface.normal = vec3f16(normalize(vec3f(0.0, 0.0, 0.0) - input.ray_direction));
	return hit_surface;
}
";

pub(super) struct WhiteShade {
	pub(super) pipeline: RayTracingPipeline,
	pub(super) shade: ExecutableProgram,
	pub(super) hits: Buffer,
	pub(super) lights: Buffer,
}

impl WhiteShade {
	pub(super) fn new() -> Self {
		use super::super::super::materials::shader_generator::{
			MATERIAL_HIT_LAYERS, MATERIAL_HIT_MODULES, embedded_modules, layered_program,
		};
		let builtins = besl::Builtins::new();
		let modules = embedded_modules();
		let shade = || {
			compile(&besl::lex(&builtins, with_engine_modules(&asset_source("visibility/surfel-shade.besl"))).expect("shade"))
		};
		let (pass, shade) = (shade(), shade());
		let mut white_hit = besl::parse(WHITE_HIT).expect("parse white hit");
		let main = white_hit.get_mut("main").expect("main").clone();
		let white_hit = layered_program(
			main,
			&MATERIAL_HIT_LAYERS,
			&MATERIAL_HIT_MODULES,
			modules.get(&MATERIAL_HIT_MODULES),
		)
		.expect("layered white hit");
		let white_hit = compile(&besl::lex(&builtins, white_hit).expect("link white hit"));
		let hits = shade.array_buffer("ray_hits", RAY_BUDGET as usize);
		let mut lights = shade.buffer("surfel_lighting_data");
		lights.write("exposure", Value::F32(1.0)).expect("exposure");
		let pipeline = RayTracingPipeline::new(pass, vec![white_hit]).expect("rt pipeline");
		Self {
			pipeline,
			shade,
			hits,
			lights,
		}
	}

	pub(super) fn shade(&mut self, set: &mut SurfelSet, rays: &[([f32; 3], [f32; 3], f32)]) {
		self.shade_in(set, rays, &AccelerationStructure::new(Vec::new(), Vec::new()));
	}

	pub(super) fn shade_in(&mut self, set: &mut SurfelSet, rays: &[([f32; 3], [f32; 3], f32)], scene: &AccelerationStructure) {
		for (ray, (origin, direction, distance)) in rays.iter().enumerate() {
			for (m, v) in [
				("origin", Value::Vec3F(*origin)),
				("distance", Value::F32(*distance)),
				("direction", Value::Vec3F(*direction)),
				("record", Value::U32(0)),
			] {
				self.hits.write(Place::from(ray).member(m), v).expect(m);
			}
			set.sorted_hits.write(ray, Value::U32(ray as u32)).expect("sorted hit");
		}
		set.hit_sort
			.write("hit_count", Value::U32(rays.len() as u32))
			.expect("hit_count");
		let shade = &self.shade;
		let mut descriptors = shade.bindings();
		set.bind(shade, &mut descriptors);
		descriptors.bind_buffer("ray_hits", &mut self.hits);
		descriptors.bind_buffer("surfel_lighting_data", &mut self.lights);
		descriptors.bind_acceleration_structure("scene_structure", scene);
		self.pipeline
			.trace_rays(&mut descriptors, &[0], [rays.len() as u32, 1, 1])
			.expect("trace");
	}
}

#[test]
pub(super) fn surfel_shade_occlusion_hides_a_surfel_behind_a_wall() {
	let passes = SurfelPasses::new();
	let mut shade = WhiteShade::new();
	let mut set = SurfelSet::new(&passes);
	for (slot, x, light) in [(0, 0.06, [0.5, 0.25, 0.125, 0.75]), (1, -0.06, [8.0, 8.0, 8.0, 0.25])] {
		set.place(slot, [x, 0.0, WALL_DEPTH], WALL_NORMAL);
		set.set_record(slot, "irradiance", Value::Vec4F16(light.map(f16::from_f32)));
	}
	set.set_depths(1, 0.001);
	passes.run_grid(&mut set);
	shade.shade(&mut set, &[([0.0; 3], [0.0, 0.0, 1.0], WALL_DEPTH)]);

	let Value::Vec3F(r) = set.ray_results.read(Place::from(0).member("radiance")).expect("radiance") else {
		panic!("expected radiance");
	};
	assert_rgba_close([r[0], r[1], r[2], 0.0], [0.5, 0.25, 0.125, 0.0], 0.0001);
	assert_eq!(set.pool_count("hit_spawns"), 0);
}

#[test]
pub(super) fn surfel_shade_lights_a_hit_with_the_scenes_lights_unless_something_hides_them() {
	let passes = SurfelPasses::new();
	let mut shade = WhiteShade::new();
	let mut set = SurfelSet::new(&passes);
	passes.run_grid(&mut set);
	let hit = [([0.0; 3], [0.0, 0.0, 1.0], WALL_DEPTH)];
	let light = |shade: &mut WhiteShade, light_type: u32, direction: [f32; 3]| {
		shade.lights.write("light_count", Value::U32(1)).expect("light_count");
		for (f, v) in [
			("position", Value::Vec3F([0.0, 0.0, WALL_DEPTH - 0.5])),
			("color", Value::Vec3F([std::f32::consts::FRAC_PI_4; 3])),
			("direction", Value::Vec3F(direction)),
			("cone_cosines", Value::Vec2F([0.9, 0.8])),
			("flags", Value::U32(light_type)),
			("reach", Value::F32(10.0)),
		] {
			shade.lights.write(Place::from("lights").at(0).member(f), v).expect(f);
		}
	};
	let radiance = |set: &SurfelSet| match set.ray_results.read(Place::from(0).member("radiance")) {
		Ok(Value::Vec3F(r)) => r,
		v => panic!("radiance: {v:?}"),
	};

	light(&mut shade, 0, [0.0; 3]);
	shade.shade(&mut set, &hit);
	let [r, g, b] = radiance(&set);
	assert_rgba_close([r, g, b, 0.0], [1.0, 1.0, 1.0, 0.0], 0.0001);

	let board = |x: f32, y: f32| [x, y, WALL_DEPTH - 0.25];
	let blocker = quad_scene([board(-1.0, -1.0), board(1.0, -1.0), board(1.0, 1.0), board(-1.0, 1.0)]);
	shade.shade_in(&mut set, &hit, &blocker);
	assert_eq!(radiance(&set), [0.0; 3]);

	light(&mut shade, 1, [0.0, 0.0, 1.0]);
	shade.shade(&mut set, &hit);
	assert!((radiance(&set)[0] - 1.0).abs() < 0.0001);
	light(&mut shade, 1, [0.0, 0.0, -1.0]);
	shade.shade(&mut set, &hit);
	assert_eq!(radiance(&set), [0.0; 3]);
}

#[test]
pub(super) fn surfel_shade_asks_for_a_surfel_where_an_uncovered_hit_lands_once_per_cell() {
	let passes = SurfelPasses::new();
	let mut shade = WhiteShade::new();
	let mut set = SurfelSet::new(&passes);
	let (seen, bounced) = ([0.0, 0.05, 0.0], [-1.0, 0.05, 0.0]);
	set.place(0, seen, UP);
	set.place(1, bounced, UP);
	set.set_state(1, "bounce", 1);
	passes.run_grid(&mut set);
	let hits = [
		(seen, [0.5, 0.5, 2.0]),
		(seen, [0.55, 0.45, 2.0]),
		(seen, [1.5, 0.5, 2.0]),
		(bounced, [-1.5, 0.5, 2.0]),
	];
	assert_eq!(cell_of(hits[0].1), cell_of(hits[1].1));
	let rays = hits.map(|(origin, hit)| {
		let d: [f32; 3] = std::array::from_fn(|a| hit[a] - origin[a]);
		let len = length(d);
		(origin, d.map(|c| c / len), len)
	});
	for (ray, caster) in [0, 0, 0, 1].into_iter().enumerate() {
		set.rays.write(ray, Value::U32(caster)).expect("ray");
	}
	shade.shade(&mut set, &rays);

	assert_eq!(set.pool_count("hit_spawns"), 2);
	let reqs: Vec<[f32; 3]> = (0..2)
		.map(|r| match set.hit_spawns.read(Place::from(r).member("position")) {
			Ok(Value::Vec3F(p)) => p,
			v => panic!("spawn: {v:?}"),
		})
		.collect();
	let near = |a, b| distance(a, b) < 0.001;
	assert!(reqs.iter().any(|r| near(*r, hits[0].1) || near(*r, hits[1].1)) && reqs.iter().any(|r| near(*r, hits[2].1)));
}

#[test]
pub(super) fn surfel_allocate_hits_spawns_bounced_surfels_while_the_pool_has_room() {
	let passes = SurfelPasses::new();
	let requests = [[0.5, 0.5, 2.0], [1.5, 0.5, 2.0], [2.5, 0.5, 2.0]];
	for (used, bounced, expected) in [(2, 0, 3), (4, 1, 0), (12, 0, 0)] {
		let mut set = SurfelSet::new(&passes);
		set.parameters.write("surfel_capacity", Value::U32(16)).expect("cap");
		for slot in 0..used {
			set.place(slot, [-1.0 - slot as f32, 0.05, 0.0], UP);
			set.set_state(slot, "life", 7);
		}
		for (m, v) in [
			("high_water", used),
			("last_alive", used),
			("last_bounced", bounced),
			("hit_spawns", requests.len() as u32),
		] {
			set.set_pool_count(m, v);
		}
		for (req, pos) in requests.iter().enumerate() {
			set.hit_spawns
				.write(Place::from(req).member("position"), Value::Vec3F(*pos))
				.expect("pos");
			set.hit_spawns
				.write(Place::from(req).member("normal"), Value::U32(encode_normal(WALL_NORMAL)))
				.expect("norm");
		}
		dispatch(&passes.allocate_hits, &mut set, MAX_HIT_SPAWNS as u32);

		let spawned: Vec<u32> = (used..16).filter(|&s| set.state(s, "life") == 1).collect();
		assert_eq!(spawned.len(), expected, "used={used}, bounced={bounced}");
		for slot in spawned {
			assert_eq!(set.state(slot, "bounce"), 1);
			assert_eq!(set.record(slot, "irradiance"), Value::Vec4F16([f16::ZERO; 4]));
			assert_eq!(set.record(slot, "weight"), Value::F32(0.0));
			let Value::Vec3F(pos) = set.record(slot, "position") else {
				panic!("pos")
			};
			assert!(requests.contains(&pos), "{pos:?}");
		}
	}
}

pub(super) fn floor_at(y: f32) -> AccelerationStructure {
	let c = |x: f32, z: f32| [x, y, z];
	quad_scene([c(-10.0, -10.0), c(10.0, -10.0), c(10.0, 10.0), c(-10.0, 10.0)])
}
