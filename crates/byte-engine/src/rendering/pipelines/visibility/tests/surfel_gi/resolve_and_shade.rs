//! Tests of resolving surfel light into pixels and shading ray hits.

use super::*;

impl WallSink {
	pub(super) fn new() -> Self {
		let program = asset!("surfel-resolve.besl");
		let mut parameters = program.buffer("surfel_resolve_parameters");
		for (member, value) in [
			("view_to_world", Value::Mat4F(IDENTITY_MATRIX)),
			("debug_view_first_slot", Value::U32(0)),
			("spawn_tiles_per_row", Value::U32(1)),
			("spawn_tile_count", Value::U32(1)),
			// Every candidate passes the random draw, which scales with the wall's one-meter depth.
			("spawn_probability", Value::F32(1.0)),
		] {
			parameters.write(member, value).expect("surfel resolve parameters");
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

	/// Returns the point of the wall that resolve pixel `pixel` sees.
	pub(super) fn wall_point(pixel: [u32; 2]) -> [f32; 3] {
		let [x, y] = ssgi_ray_at(pixel[0], pixel[1], RESOLVE_EXTENT);
		[x * WALL_DEPTH, y * WALL_DEPTH, WALL_DEPTH]
	}

	/// Runs the resolve over the whole image, which is one workgroup.
	pub(super) fn resolve(&mut self, set: &mut SurfelSet) {
		let program = &self.program;
		let mut descriptors = program.bindings();
		set.bind(program, &mut descriptors);
		descriptors.bind_buffer("screen_view", &mut self.view);
		descriptors.bind_buffer("surfel_resolve_parameters", &mut self.parameters);
		descriptors.bind_buffer("surfel_spawns", &mut self.spawns);
		descriptors.bind_texture("depth_pyramid", &mut self.depth);
		descriptors.bind_image("normal_output", &mut self.normals);
		descriptors.bind_image("surfel_history_output", &mut self.history);
		descriptors.bind_image("surfel_weights_output", &mut self.weights);
		run_workgroup_containing::<TILE_WORKGROUP_SIZE>(&self.program, descriptors, TILE_WORKGROUP_WIDTH, [0, 0]);
	}

	/// Runs the resolve as [`Self::resolve`] does, over a previous frame, seen by a camera that didn't move, whose
	/// history holds `light` with `confidence` at every pixel.
	pub(super) fn resolve_over_history(&mut self, set: &mut SurfelSet, light: [f32; 4], confidence: f32) {
		for (member, value) in [
			("current_view_to_previous_clip", Value::Mat4F(column_major(ssgi_projection()))),
			("current_view_to_previous_view", Value::Mat4F(IDENTITY_MATRIX)),
			("history_valid", Value::U32(1)),
			("history_exposure_ratio", Value::F32(1.0)),
		] {
			self.parameters.write(member, value).expect("surfel resolve parameters");
		}
		let texels = |value: [f32; 4]| {
			Texture::from_texels(
				RESOLVE_EXTENT,
				RESOLVE_EXTENT,
				&vec![value; (RESOLVE_EXTENT * RESOLVE_EXTENT) as usize],
			)
		};
		let mut previous_history = texels(light);
		let mut previous_weights = texels([confidence, 0.0, 0.0, 0.0]);
		let mut previous_depth = texels([WALL_DEPTH, 0.0, 0.0, 1.0]);
		let mut previous_normals = texels(SSGI_WALL_NORMAL);
		let program = &self.program;
		let mut descriptors = program.bindings();
		set.bind(program, &mut descriptors);
		descriptors.bind_buffer("screen_view", &mut self.view);
		descriptors.bind_buffer("surfel_resolve_parameters", &mut self.parameters);
		descriptors.bind_buffer("surfel_spawns", &mut self.spawns);
		descriptors.bind_texture("depth_pyramid", &mut self.depth);
		descriptors.bind_texture("surfel_previous_history", &mut previous_history);
		descriptors.bind_texture("surfel_previous_weights", &mut previous_weights);
		descriptors.bind_texture("surfel_previous_depth", &mut previous_depth);
		descriptors.bind_texture("surfel_previous_normals", &mut previous_normals);
		descriptors.bind_image("normal_output", &mut self.normals);
		descriptors.bind_image("surfel_history_output", &mut self.history);
		descriptors.bind_image("surfel_weights_output", &mut self.weights);
		run_workgroup_containing::<TILE_WORKGROUP_SIZE>(&self.program, descriptors, TILE_WORKGROUP_WIDTH, [0, 0]);
	}

	pub(super) fn spawn(&self, member: &str) -> Value {
		self.spawns.read(Place::from(0).member(member)).expect("surfel spawn request")
	}

	/// Returns the light the resolve accumulated at `pixel`, which is its estimate on a first frame.
	pub(super) fn light(&self, pixel: [u32; 2]) -> [f32; 4] {
		rgba(&self.history, pixel)
	}

	/// Returns the confidence the resolve accumulated at `pixel`, which is its estimate's on a first frame.
	pub(super) fn confidence(&self, pixel: [u32; 2]) -> f32 {
		rgba(&self.weights, pixel)[0]
	}
}

/// Verifies each pixel blends the light of the surfels around it by their weights, normalized over how much lookups
/// trust them, so a young surfel shows its own light at once, with only the confidence its rays earned. A pixel no
/// trusted surfel lights, such as one beside a surfel that holds no rays yet, has neither light nor confidence, and
/// leaves its light to the reconstruction passes.
#[test]
pub(super) fn surfel_resolve_blends_the_light_of_the_surfels_around_each_pixel() {
	let passes = SurfelPasses::new();
	let mut set = SurfelSet::new(&passes);
	let mut sink = WallSink::new();
	let near = [0.5, 0.25, 0.125, 0.75];
	let far = [0.25, 0.5, 1.0, 0.25];
	let young = [1.0, 2.0, 3.0, 0.5];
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
	// Halfway between the two lit surfels, both weigh the same.
	assert_rgba_close(
		sink.light([3, 1]),
		std::array::from_fn(|channel| (near[channel] + far[channel]) * 0.5),
		0.001,
	);
	// A pixel at a trusted surfel's center is fully confident.
	assert!((sink.confidence([1, 1]) - 1.0).abs() < 0.0001, "{}", sink.confidence([1, 1]));
	// The young surfel's light shows as it is, with a quarter of the confidence.
	assert_rgba_close(sink.light([6, 6]), young, 0.001);
	assert!((sink.confidence([6, 6]) - 0.25).abs() < 0.0001, "{}", sink.confidence([6, 6]));
	// The surfel without rays lights nothing, so its pixel, like one far from every surfel, has neither light nor
	// confidence.
	for pixel in [[1, 6], [7, 3]] {
		assert_rgba_close(sink.light(pixel), [0.0; 4], 0.0);
		assert_eq!(sink.confidence(pixel), 0.0, "pixel {pixel:?}");
	}
}

/// Verifies a pixel takes no light from a surfel whose radial depth puts a wall between them, and the light of a surfel
/// with a clear view, and that a pixel hidden from every surfel around it gets neither their light nor the sky, but
/// the confidence of the surfels that hide it, so the reconstruction keeps it dark.
#[test]
pub(super) fn surfel_resolve_occlusion_hides_a_surfel_behind_a_wall() {
	let passes = SurfelPasses::new();
	let mut set = SurfelSet::new(&passes);
	let mut sink = WallSink::new();
	let clear = [0.5, 0.25, 0.125, 0.75];
	let walled = [8.0, 8.0, 8.0, 0.25];
	for (slot, pixel, light) in [(0, [2, 2], clear), (1, [4, 2], walled), (2, [6, 6], walled)] {
		set.place(slot, WallSink::wall_point(pixel), WALL_NORMAL);
		set.set_record(slot, "irradiance", Value::Vec4F16(light.map(f16::from_f32)));
	}
	// Every direction of the walled surfels' hemispheres ends a millimeter away, so the wall's pixels around them lie
	// behind it.
	for slot in [1, 2] {
		set.set_depths(slot, 0.001);
	}
	passes.run_grid(&mut set);
	sink.resolve(&mut set);

	// Halfway between the clear surfel and a walled one, only the clear one lights the pixel, and the walled one's
	// light doesn't reach the clear one's pixel at the edge of its disc either.
	assert_rgba_close(sink.light([3, 2]), clear, 0.0001);
	assert_rgba_close(sink.light([2, 2]), clear, 0.0001);
	// The pixel beside the other walled surfel lies within its disc but only behind its wall: it is confidently dark.
	assert_rgba_close(sink.light([5, 6]), [0.0, 0.0, 0.0, 1.0], 0.000001);
	assert!(sink.confidence([5, 6]) > 0.0);
}

/// A closest hit that reports a white, single-sided surface facing the ray, standing in for a material's.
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

/// The `WhiteShade` struct runs the shade pass with a white closest hit standing in for every material's. Its light
/// table starts empty, so a hit's light is the surfels' alone until a test adds lights.
pub(super) struct WhiteShade {
	pub(super) pipeline: RayTracingPipeline,
	/// A copy of the shade pass, which names the descriptors of the pass the pipeline owns.
	pub(super) shade: ExecutableProgram,
	pub(super) hits: Buffer,
	pub(super) lights: Buffer,
}

impl WhiteShade {
	pub(super) fn new() -> Self {
		let builtins = besl::Builtins::new();
		let modules = embedded_modules();
		let shade = || {
			compile(
				&besl::lex(&builtins, with_engine_modules(&asset_source("visibility/surfel-shade.besl")))
					.expect("the shade pass should link"),
			)
		};
		let (pass, shade) = (shade(), shade());
		// Material hit shaders stack on the layers the shader generator gives them.
		// The stand-in takes the layers and modules every material's closest hit takes.
		use super::super::super::materials::shader_generator::{
			MATERIAL_HIT_LAYERS, MATERIAL_HIT_MODULES, embedded_modules, layered_program,
		};
		let mut white_hit = besl::parse(WHITE_HIT).expect("the white hit should parse");
		let main = white_hit.get_mut("main").expect("the white hit declares `main`").clone();
		let white_hit = layered_program(
			main,
			&MATERIAL_HIT_LAYERS,
			&MATERIAL_HIT_MODULES,
			modules.get(&MATERIAL_HIT_MODULES),
		)
		.expect("the white hit should take the material hit layers");
		let white_hit = compile(&besl::lex(&builtins, white_hit).expect("the white hit should link"));
		let hits = shade.array_buffer("ray_hits", RAY_BUDGET as usize);
		let mut lights = shade.buffer("surfel_lighting_data");
		lights.write("exposure", Value::F32(1.0)).expect("lighting exposure");
		let pipeline = RayTracingPipeline::new(pass, vec![white_hit]).expect("the white hit should run in the shade pass");
		Self {
			pipeline,
			shade,
			hits,
			lights,
		}
	}

	/// Shades the frame's hits in a scene without geometry: ray `i` leaves `rays[i]`'s origin along its direction, a unit
	/// vector, and hits a surface facing back along it its distance away.
	pub(super) fn shade(&mut self, set: &mut SurfelSet, rays: &[([f32; 3], [f32; 3], f32)]) {
		self.shade_in(set, rays, &AccelerationStructure::new(Vec::new(), Vec::new()));
	}

	/// Does what [`Self::shade`] does, with `scene` as what the hits' shadow rays test.
	pub(super) fn shade_in(&mut self, set: &mut SurfelSet, rays: &[([f32; 3], [f32; 3], f32)], scene: &AccelerationStructure) {
		for (ray, (origin, direction, distance)) in rays.iter().enumerate() {
			for (member, value) in [
				("origin", Value::Vec3F(*origin)),
				("distance", Value::F32(*distance)),
				("direction", Value::Vec3F(*direction)),
				("record", Value::U32(0)),
			] {
				self.hits.write(Place::from(ray).member(member), value).expect("surfel hit");
			}
			// The sort lists the hits in ray order.
			set.sorted_hits.write(ray, Value::U32(ray as u32)).expect("sorted hit");
		}
		set.hit_sort
			.write("hit_count", Value::U32(rays.len() as u32))
			.expect("surfel hit count");
		let shade = &self.shade;
		let mut descriptors = shade.bindings();
		set.bind(shade, &mut descriptors);
		descriptors.bind_buffer("ray_hits", &mut self.hits);
		descriptors.bind_buffer("surfel_lighting_data", &mut self.lights);
		descriptors.bind_acceleration_structure("scene_structure", scene);
		self.pipeline
			.trace_rays(&mut descriptors, &[0], [rays.len() as u32, 1, 1])
			.expect("the shade pass should shade the hits");
	}
}

/// Verifies a ray's hit takes the light of a surfel that sees it and none from a surfel whose radial depth puts a wall
/// between them, as a pixel does, so bounce light doesn't pass through walls, and that a covered hit asks for no surfel.
#[test]
pub(super) fn surfel_shade_occlusion_hides_a_surfel_behind_a_wall() {
	let passes = SurfelPasses::new();
	let mut shade = WhiteShade::new();
	let mut set = SurfelSet::new(&passes);
	// A ray from the camera hits the wall straight ahead, halfway between a surfel with a clear view of the hit and one
	// whose every direction ends a millimeter away.
	let clear = [0.5, 0.25, 0.125, 0.75];
	let walled = [8.0, 8.0, 8.0, 0.25];
	for (slot, x, light) in [(0, 0.06, clear), (1, -0.06, walled)] {
		set.place(slot, [x, 0.0, WALL_DEPTH], WALL_NORMAL);
		set.set_record(slot, "irradiance", Value::Vec4F16(light.map(f16::from_f32)));
	}
	set.set_depths(1, 0.001);
	passes.run_grid(&mut set);
	shade.shade(&mut set, &[([0.0; 3], [0.0, 0.0, 1.0], WALL_DEPTH)]);

	// The white surface reflects the clear surfel's light alone; the walled one's would brighten it about tenfold.
	let Value::Vec3F(radiance) = set.ray_results.read(Place::from(0).member("radiance")).expect("ray radiance") else {
		panic!("Expected the ray's radiance.");
	};
	assert_rgba_close([radiance[0], radiance[1], radiance[2], 0.0], [0.5, 0.25, 0.125, 0.0], 0.0001);
	assert_eq!(set.pool_count("hit_spawns"), 0);
}

/// Verifies a hit reflects the scene's point and cone lights as the light table describes them, unless geometry hides
/// them: a point light half a meter in front of a white wall, of π/4 candela, gives it irradiance π and radiance one.
#[test]
pub(super) fn surfel_shade_lights_a_hit_with_the_scenes_lights_unless_something_hides_them() {
	let passes = SurfelPasses::new();
	let mut shade = WhiteShade::new();
	let mut set = SurfelSet::new(&passes);
	passes.run_grid(&mut set);
	let hit = [([0.0; 3], [0.0, 0.0, 1.0], WALL_DEPTH)];
	let quarter_pi = std::f32::consts::FRAC_PI_4;
	// Light type 0 is a point light, 1 a cone light.
	let light = |shade: &mut WhiteShade, light_type: u32, direction: [f32; 3]| {
		shade.lights.write("light_count", Value::U32(1)).expect("light count");
		for (field, value) in [
			("position", Value::Vec3F([0.0, 0.0, WALL_DEPTH - 0.5])),
			("color", Value::Vec3F([quarter_pi; 3])),
			("direction", Value::Vec3F(direction)),
			("cone_cosines", Value::Vec2F([0.9, 0.8])),
			("type", Value::U32(light_type)),
			("reach", Value::F32(10.0)),
		] {
			shade
				.lights
				.write(Place::from("lights").at(0).member(field), value)
				.expect("light");
		}
	};
	let radiance = |set: &SurfelSet| match set.ray_results.read(Place::from(0).member("radiance")) {
		Ok(Value::Vec3F(radiance)) => radiance,
		value => panic!("Unexpected ray radiance: {value:?}."),
	};

	light(&mut shade, 0, [0.0; 3]);
	shade.shade(&mut set, &hit);
	let [red, green, blue] = radiance(&set);
	assert_rgba_close([red, green, blue, 0.0], [1.0, 1.0, 1.0, 0.0], 0.0001);

	// A board between the wall and the light hides it.
	let board = |x: f32, y: f32| [x, y, WALL_DEPTH - 0.25];
	let blocker = quad_scene([board(-1.0, -1.0), board(1.0, -1.0), board(1.0, 1.0), board(-1.0, 1.0)]);
	shade.shade_in(&mut set, &hit, &blocker);
	assert_eq!(radiance(&set), [0.0; 3]);

	// A cone light aimed at the wall lights it fully, and one aimed away not at all.
	light(&mut shade, 1, [0.0, 0.0, 1.0]);
	shade.shade(&mut set, &hit);
	assert!((radiance(&set)[0] - 1.0).abs() < 0.0001, "{:?}", radiance(&set));
	light(&mut shade, 1, [0.0, 0.0, -1.0]);
	shade.shade(&mut set, &hit);
	assert_eq!(radiance(&set), [0.0; 3]);
}

/// Verifies a hit no surfel covers asks for a surfel there, once per grid cell a frame, and only when a surfel the
/// camera saw cast its ray, so later bounces never spawn surfels of their own.
#[test]
pub(super) fn surfel_shade_asks_for_a_surfel_where_an_uncovered_hit_lands_once_per_cell() {
	let passes = SurfelPasses::new();
	let mut shade = WhiteShade::new();
	let mut set = SurfelSet::new(&passes);
	// A surfel a pixel spawned, and one a hit spawned.
	let seen = [0.0, 0.05, 0.0];
	let bounced = [-1.0, 0.05, 0.0];
	set.place(0, seen, UP);
	set.place(1, bounced, UP);
	set.set_state(1, "bounce", 1);
	passes.run_grid(&mut set);
	// The first two hits land in one cell of a wall no surfel covers, the third in another of its cells, and the fourth,
	// of the bounced surfel's ray, in a third.
	let hits = [
		(seen, [0.5, 0.5, 2.0]),
		(seen, [0.55, 0.45, 2.0]),
		(seen, [1.5, 0.5, 2.0]),
		(bounced, [-1.5, 0.5, 2.0]),
	];
	assert_eq!(cell_of(hits[0].1), cell_of(hits[1].1));
	let rays = hits.map(|(origin, hit)| {
		let offset: [f32; 3] = std::array::from_fn(|axis| hit[axis] - origin[axis]);
		let length = length(offset);
		(origin, offset.map(|coordinate| coordinate / length), length)
	});
	for (ray, caster) in [0, 0, 0, 1].into_iter().enumerate() {
		set.rays.write(ray, Value::U32(caster)).expect("ray record");
	}
	shade.shade(&mut set, &rays);

	assert_eq!(set.pool_count("hit_spawns"), 2);
	let requests: Vec<[f32; 3]> = (0..2)
		.map(|request| match set.hit_spawns.read(Place::from(request).member("position")) {
			Ok(Value::Vec3F(position)) => position,
			value => panic!("Unexpected spawn request: {value:?}."),
		})
		.collect();
	let near = |a: [f32; 3], b: [f32; 3]| distance(a, b) < 0.001;
	assert!(
		requests
			.iter()
			.any(|request| near(*request, hits[0].1) || near(*request, hits[1].1))
			&& requests.iter().any(|request| near(*request, hits[2].1)),
		"Expected one request in each uncovered cell the seen surfel's rays hit, found {requests:?}."
	);
}

/// Verifies the spawn requests of rays' hits become surfels one bounce from the camera, without light, while the
/// surfels hits spawned stay below a quarter of the live surfels and the pool keeps a quarter of its slots free for the
/// surfaces the camera sees, and none once either share is reached.
#[test]
pub(super) fn surfel_allocate_hits_spawns_bounced_surfels_while_the_pool_has_room() {
	let passes = SurfelPasses::new();
	let requests = [[0.5, 0.5, 2.0], [1.5, 0.5, 2.0], [2.5, 0.5, 2.0]];
	// A pool of 16 slots, with the slots in use, the live surfels the grid counted, and how many of them hits spawned:
	// room for all three requests; one hit-spawned surfel of four live ones; and 12 slots in use, the most the camera's
	// reserve leaves the hits.
	for (used, bounced, expected) in [(2, 0, 3), (4, 1, 0), (12, 0, 0)] {
		let mut set = SurfelSet::new(&passes);
		set.parameters
			.write("surfel_capacity", Value::U32(16))
			.expect("surfel capacity");
		for slot in 0..used {
			set.place(slot, [-1.0 - slot as f32, 0.05, 0.0], UP);
			set.set_state(slot, "life", 7);
		}
		set.set_pool_count("high_water", used);
		set.set_pool_count("last_alive", used);
		set.set_pool_count("last_bounced", bounced);
		for (request, position) in requests.iter().enumerate() {
			for (member, value) in [
				("position", Value::Vec3F(*position)),
				("normal", Value::U32(encode_normal(WALL_NORMAL))),
			] {
				set.hit_spawns
					.write(Place::from(request).member(member), value)
					.expect("hit spawn request");
			}
		}
		set.set_pool_count("hit_spawns", requests.len() as u32);
		dispatch(&passes.allocate_hits, &mut set, MAX_HIT_SPAWNS as u32);

		let spawned: Vec<u32> = (used..16).filter(|&slot| set.state(slot, "life") == 1).collect();
		assert_eq!(spawned.len(), expected, "{used} slots in use, {bounced} bounced");
		for slot in spawned {
			assert_eq!(set.state(slot, "bounce"), 1);
			assert_eq!(set.record(slot, "irradiance"), Value::Vec4F16([f16::ZERO; 4]));
			assert_eq!(set.record(slot, "weight"), Value::F32(0.0));
			let Value::Vec3F(position) = set.record(slot, "position") else {
				panic!("Expected a surfel position.");
			};
			assert!(requests.contains(&position), "{position:?}");
		}
	}
}

/// Returns a square floor at height `y`, 20 meters on a side, as one instance of a VM scene.
pub(super) fn floor_at(y: f32) -> AccelerationStructure {
	let corner = |x: f32, z: f32| [x, y, z];
	quad_scene([
		corner(-10.0, -10.0),
		corner(10.0, -10.0),
		corner(10.0, 10.0),
		corner(-10.0, 10.0),
	])
}
