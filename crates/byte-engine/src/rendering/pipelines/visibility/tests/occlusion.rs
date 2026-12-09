//! Tests of occlusion culling against the occlusion pyramid, and of the pyramid itself.

use super::*;

/// Returns the reversed depth the occlusion fixture camera stores for a surface `z` units in front of it.
pub(super) fn occlusion_fixture_depth(z: f32) -> f32 {
	let projection = fixture_camera(2.0).projection();
	let clip = projection * maths_rs::Vec4f::new(0.0, 0.0, z, 1.0);
	clip.z / clip.w
}

/// Builds a full production-extent occlusion pyramid whose mip zero holds `depth(x, y)`. Each later level keeps the
/// farthest of four texels, as the production build does.
pub(super) fn occlusion_pyramid(depth: impl Fn(u32, u32) -> f32) -> Texture {
	let mut level: Vec<f32> = (0..MAX_DEPTH_PYRAMID_WIDTH * MAX_DEPTH_PYRAMID_HEIGHT)
		.map(|index| depth(index % MAX_DEPTH_PYRAMID_WIDTH, index / MAX_DEPTH_PYRAMID_WIDTH))
		.collect();
	let texels = |level: &[f32]| level.iter().map(|&depth| [depth, 0.0, 0.0, 1.0]).collect::<Vec<_>>();
	let mut pyramid = Texture::from_texels(MAX_DEPTH_PYRAMID_WIDTH, MAX_DEPTH_PYRAMID_HEIGHT, &texels(&level));
	for mip in 1..MAX_DEPTH_PYRAMID_MIP_COUNT {
		let source_width = MAX_DEPTH_PYRAMID_WIDTH >> (mip - 1);
		let [width, height] = [MAX_DEPTH_PYRAMID_WIDTH >> mip, MAX_DEPTH_PYRAMID_HEIGHT >> mip];
		level = (0..width * height)
			.map(|index| {
				let [x, y] = [index % width * 2, index / width * 2];
				let at = |x: u32, y: u32| level[(y * source_width + x) as usize];
				at(x, y).min(at(x + 1, y)).min(at(x, y + 1)).min(at(x + 1, y + 1))
			})
			.collect();
		pyramid.add_mip(Texture::from_texels(width, height, &texels(&level)));
	}
	pyramid
}

/// The `CameraOcclusion` struct selects how a task-shader fixture culls by occlusion, as one of the camera's passes.
pub(super) struct CameraOcclusion<'a> {
	pub(super) phase: OcclusionPhase,
	pub(super) pyramid: &'a mut Texture,
	/// The fixture work item's record of unoccluded meshlets. The late phase overwrites it.
	pub(super) record: &'a mut u32,
}

/// Runs the camera's task workgroup over `center_radii`, culling by occlusion in `phase`, and returns the relative
/// indices of the meshlets it emitted.
///
/// The instance bounds wrap every meshlet.
pub(super) fn camera_occlusion_meshlets(
	center_radii: &[[f32; 4]],
	mesh: TaskMeshFixture,
	phase: OcclusionPhase,
	pyramid: &mut Texture,
	record: &mut u32,
) -> Vec<u32> {
	let mesh = TaskMeshFixture {
		bounding_sphere: [0.0, 0.0, 10.0, 25.0],
		..mesh
	};
	let occlusion = CameraOcclusion { phase, pyramid, record };
	task_payload(&run_meshlet_task_workgroup(
		&[],
		[0, 1],
		0.0,
		center_radii,
		mesh,
		0,
		Some(occlusion),
	))
	.into_iter()
	.map(|word| match word {
		Value::U32(word) => word & ((1 << MESHLET_INSTANCE_BITS) - 1),
		word => panic!("Unexpected task payload word: {word:?}."),
	})
	.collect()
}

/// Returns how many of one meshlet's copies a pass that only tests occlusion keeps.
pub(super) fn occlusion_tested_meshlets(center_radius: [f32; 4], mesh: TaskMeshFixture, pyramid: &mut Texture) -> usize {
	camera_occlusion_meshlets(&[center_radius], mesh, OcclusionPhase::Test, pyramid, &mut 0).len()
}

/// A meshlet in front of the fixture wall, and one behind it.
pub(super) const IN_FRONT_OF_WALL: [f32; 4] = [0.0, 0.0, 3.0, 0.25];
pub(super) const BEHIND_WALL: [f32; 4] = [0.0, 0.0, 10.0, 0.5];

/// Returns a pyramid whose every texel holds a wall five units in front of the fixture camera.
pub(super) fn wall_pyramid() -> Texture {
	occlusion_pyramid(|_, _| occlusion_fixture_depth(5.0))
}

/// Verifies a pass that tests occlusion drops geometry behind the pyramid's surfaces, and keeps geometry in front of
/// them.
#[test]
pub(super) fn task_main_culls_meshlets_hidden_behind_the_occlusion_pyramid() {
	let mesh = TaskMeshFixture::default();
	let mut wall = wall_pyramid();

	assert_eq!(occlusion_tested_meshlets(BEHIND_WALL, mesh, &mut wall), 0);
	assert_eq!(occlusion_tested_meshlets(IN_FRONT_OF_WALL, mesh, &mut wall), 1);
}

/// Verifies one uncovered texel anywhere under a meshlet's screen footprint keeps it, so culling never removes geometry
/// that shows through a gap.
#[test]
pub(super) fn task_main_keeps_meshlets_seen_through_a_gap_in_the_occlusion_pyramid() {
	// The meshlet covers about the center twentieth of the screen's width. Leave one texel inside it uncovered.
	let gap = [MAX_DEPTH_PYRAMID_WIDTH / 2 + 3, MAX_DEPTH_PYRAMID_HEIGHT / 2 - 5];
	let mut pyramid = occlusion_pyramid(|x, y| if [x, y] == gap { 0.0 } else { occlusion_fixture_depth(5.0) });

	assert_eq!(
		occlusion_tested_meshlets(BEHIND_WALL, TaskMeshFixture::default(), &mut pyramid),
		1
	);
}

/// Verifies geometry that reaches past the screen edge or the near plane is kept, because the pyramid holds nothing
/// there.
#[test]
pub(super) fn task_main_keeps_meshlets_the_occlusion_pyramid_cannot_see_whole() {
	let mut wall = wall_pyramid();
	let mesh = TaskMeshFixture::default();
	// The fixture camera spans 90 degrees vertically at an aspect ratio of two, so x = 2z is the right screen edge.
	let at_screen_edge = [19.8, 0.0, 10.0, 0.5];
	let at_near_plane = [0.0, 0.0, 0.3, 0.25];

	assert_eq!(occlusion_tested_meshlets(at_screen_edge, mesh, &mut wall), 1);
	assert_eq!(occlusion_tested_meshlets(at_near_plane, mesh, &mut wall), 1);
}

/// Verifies posed geometry is never culled by occlusion, since its bind-pose bounds do not hold its pose.
#[test]
pub(super) fn task_main_keeps_skinned_meshlets_behind_the_occlusion_pyramid() {
	let skinned = TaskMeshFixture {
		flags: MESH_INSTANCE_FLAG_DEFORMED,
		..Default::default()
	};

	assert_eq!(occlusion_tested_meshlets(BEHIND_WALL, skinned, &mut wall_pyramid()), 1);
}

/// Verifies the camera's early and late passes together draw every unoccluded meshlet exactly once, whatever the
/// previous frame recorded, and that the late pass records exactly the unoccluded meshlets.
#[test]
pub(super) fn camera_passes_draw_each_unoccluded_meshlet_once_and_record_them() {
	// Meshlets zero and one stand in front of the wall, and meshlet two behind it.
	let meshlets = [IN_FRONT_OF_WALL, [0.5, 0.0, 3.0, 0.25], BEHIND_WALL];
	let mesh = TaskMeshFixture::default();
	let mut wall = wall_pyramid();

	for previous_record in 0..8u32 {
		let mut record = previous_record;
		let early = camera_occlusion_meshlets(&meshlets, mesh, OcclusionPhase::Early, &mut wall, &mut record);
		assert_eq!(
			record, previous_record,
			"The early pass must leave the record to the late pass."
		);
		let late = camera_occlusion_meshlets(&meshlets, mesh, OcclusionPhase::Late, &mut wall, &mut record);

		let expected_early: Vec<u32> = (0..3).filter(|meshlet| previous_record & (1 << meshlet) != 0).collect();
		assert_eq!(
			early, expected_early,
			"The early pass draws what the previous frame recorded."
		);
		let mut drawn = [early, late].concat();
		drawn.sort();
		assert!(
			drawn == [0, 1] || drawn == [0, 1, 2] && previous_record & 0b100 != 0,
			"Expected each unoccluded meshlet once, and the hidden one only if the early pass drew it from a stale record. previous_record={previous_record:#05b}, drawn={drawn:?}"
		);
		assert_eq!(record, 0b011);
	}
}

/// Verifies the late pass clears the record of an instance outside the view, so the next early pass skips it.
#[test]
pub(super) fn late_pass_clears_the_record_of_instances_outside_the_view() {
	let outside = TaskMeshFixture {
		bounding_sphere: [100.0, 0.0, 10.0, 0.5],
		..Default::default()
	};
	let mut wall = wall_pyramid();
	let mut record = 0b1;
	let occlusion = CameraOcclusion {
		phase: OcclusionPhase::Late,
		pyramid: &mut wall,
		record: &mut record,
	};

	run_meshlet_task_workgroup(&[], [0, 1], 0.0, &[[100.0, 0.0, 10.0, 0.5]], outside, 0, Some(occlusion));

	assert_eq!(record, 0);
}

/// The occlusion pyramid base stage's 8x8 workgroup, and the tail stage's 16x8 one.
pub(super) const HIZ_BASE_WORKGROUP_WIDTH: u32 = 8;
pub(super) const HIZ_BASE_WORKGROUP_SIZE: usize = 64;
pub(super) const HIZ_TAIL_WORKGROUP_WIDTH: u32 = 16;
pub(super) const HIZ_TAIL_WORKGROUP_SIZE: usize = 128;

/// Returns the 16-bit floats the occlusion pyramid's seed may store for `depth`: the nearest one at or below it, and,
/// when the nearest overall lies above, also the step below that, which the seed's scaling can land on.
pub(super) fn seeded_depths(depth: f32) -> [f32; 2] {
	let nearest = half::f16::from_f32(depth);
	if nearest.to_f32() > depth {
		let below = half::f16::from_bits(nearest.to_bits() - 1);
		[below.to_f32(), half::f16::from_bits(below.to_bits() - 1).to_f32()]
	} else {
		[nearest.to_f32(); 2]
	}
}

/// Reduces a level of `width` by `height` texels to the farthest of each 2x2 block, as the production build does.
pub(super) fn farthest_of_four(level: &[f32], width: u32, height: u32) -> Vec<f32> {
	(0..width / 2 * (height / 2))
		.map(|index| {
			let [x, y] = [index % (width / 2) * 2, index / (width / 2) * 2];
			let at = |x: u32, y: u32| level[(y * width + x) as usize];
			at(x, y).min(at(x + 1, y)).min(at(x, y + 1)).min(at(x + 1, y + 1))
		})
		.collect()
}

/// Reads a one-channel image back as a row-major vector.
pub(super) fn channel(image: &Texture, width: u32, height: u32) -> Vec<f32> {
	(0..width * height)
		.map(|index| rgba(image, [index % width, index / width])[0])
		.collect()
}

/// Runs the occlusion pyramid base stage's one 8x8 block over a depth buffer of `width` by `height` pixels holding
/// `depth(x, y)`, and returns mips zero through three of that block.
pub(super) fn run_hiz_base(width: u32, height: u32, depth: impl Fn(u32, u32) -> f32) -> [Vec<f32>; 4] {
	let program = asset!("hiz-base.besl");
	let texels = (0..width * height)
		.map(|index| [depth(index % width, index / width), 0.0, 0.0, 1.0])
		.collect::<Vec<_>>();
	let mut source = Texture::from_texels(width, height, &texels);
	let mut levels = [8, 4, 2, 1].map(|size| empty_image(size, size));

	let mut descriptors = program.bindings();
	descriptors.bind_texture("source_depth", &mut source);
	for (index, level) in levels.iter_mut().enumerate() {
		descriptors.bind_image(format!("level_{index}").as_str(), level);
	}
	run_workgroup_containing::<HIZ_BASE_WORKGROUP_SIZE>(&program, descriptors, HIZ_BASE_WORKGROUP_WIDTH, [0, 0]);
	std::array::from_fn(|level| channel(&levels[level], 8 >> level, 8 >> level))
}

/// Verifies each seeded texel keeps the farthest depth of every pixel its footprint touches, including pixels it only
/// partly covers, stored as the 16-bit float at or just below it, and that each level above holds the farthest of
/// four texels of the one below.
#[test]
pub(super) fn occlusion_pyramid_base_seeds_the_farthest_depth_and_reduces_its_block() {
	// 60x63 pixels map onto 8x8 texels (4K-like fractional ratio ~7.5x7.875), so boundary texels straddle pixels.
	let depth = |x: u32, y: u32| (((x * 7 + y * 13) % 29) as f32 + 1.0) / 31.0;
	let [level_0, level_1, level_2, level_3] = run_hiz_base(60, 63, depth);

	for (index, &stored) in level_0.iter().enumerate() {
		let [x, y] = [index as u32 % 8, index as u32 / 8];
		let mut farthest = 1.0f32;
		for py in y * 63 / 8..((y + 1) * 63).div_ceil(8) {
			for px in x * 60 / 8..((x + 1) * 60).div_ceil(8) {
				farthest = farthest.min(depth(px, py));
			}
		}
		assert!(
			seeded_depths(farthest).contains(&stored),
			"Texel ({x}, {y}) holds {stored} for a farthest depth of {farthest}. The most likely cause is a wrong footprint or a rounding toward the camera."
		);
	}
	assert_eq!(level_1, farthest_of_four(&level_0, 8, 8));
	assert_eq!(level_2, farthest_of_four(&level_1, 4, 4));
	assert_eq!(level_3, farthest_of_four(&level_2, 2, 2));
}

/// Verifies the seed stores a depth that is a 16-bit float, including zero, exactly, and never rounds one toward the
/// camera, which would let the pyramid cull a surface in front of what was drawn.
#[test]
pub(super) fn occlusion_pyramid_seed_never_rounds_toward_the_camera() {
	let depths = [0.0, 0.5, 0.999_511_7, 0.1, 0.7, 0.123_456_79, 0.000_061_035_156, 0.3];
	let [level_0, ..] = run_hiz_base(8, 8, |x, y| if y == 0 && x < 8 { depths[x as usize] } else { 1.0 });

	for (&depth, &stored) in depths.iter().zip(&level_0) {
		assert!(
			stored <= depth,
			"Depth {depth} was stored as {stored}, nearer than drawn. The most likely cause is that the seed rounded to the nearest 16-bit float."
		);
		assert_eq!(
			half::f16::from_f32(stored).to_f32(),
			stored,
			"Depth {depth} was stored as {stored}, which is not a 16-bit float, so the image would round it again."
		);
		// At most two steps of the 16-bit significand below the nearest 16-bit float.
		let nearest = half::f16::from_f32(depth);
		let two_below = half::f16::from_bits(nearest.to_bits().saturating_sub(2)).to_f32();
		assert!(
			stored >= two_below,
			"Depth {depth} was stored as {stored}, further than two 16-bit steps below it. The most likely cause is an over-eager rounding step."
		);
	}
}

/// Verifies the tail stage takes a 64x32 mip three to the 2x1 top, each level the farthest of four texels below it.
#[test]
pub(super) fn occlusion_pyramid_tail_reduces_mip_four_to_the_top() {
	let program = asset!("hiz-tail.besl");
	let level_3: Vec<f32> = (0..64 * 32).map(|index| ((index * 11 % 37) as f32 + 1.0) / 40.0).collect();
	let texels = level_3.iter().map(|&depth| [depth, 0.0, 0.0, 1.0]).collect::<Vec<_>>();
	let mut source = Texture::from_texels(64, 32, &texels);
	let mut levels = [[32, 16], [16, 8], [8, 4], [4, 2], [2, 1]].map(|[width, height]| empty_image(width, height));

	let mut descriptors = program.bindings();
	descriptors.bind_image("source_level", &mut source);
	for (index, level) in levels.iter_mut().enumerate() {
		descriptors.bind_image(format!("level_{}", index + 4).as_str(), level);
	}
	run_workgroup_containing::<HIZ_TAIL_WORKGROUP_SIZE>(&program, descriptors, HIZ_TAIL_WORKGROUP_WIDTH, [0, 0]);

	let mut expected = level_3;
	for ([width, height], level) in [[64, 32], [32, 16], [16, 8], [8, 4], [4, 2]].into_iter().zip(&levels) {
		expected = farthest_of_four(&expected, width, height);
		assert_eq!(
			channel(level, width / 2, height / 2),
			expected,
			"Level {width}x{height} reduced wrongly."
		);
	}
}
