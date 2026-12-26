//! Tests of directional shadow cascade fitting.

use super::*;

/// A camera 1.7 m above a floor, looking a little down toward a 4 m wall 20 m ahead, with sky above the wall, under two
/// diagonal suns.
pub(super) struct ReceiverFitScene {
	/// Each sun's frustum-fitted cascades, by sun slot.
	pub(super) suns: Vec<[crate::rendering::lighting::csm::CascadeFrame; super::super::layout::SHADOW_CASCADE_COUNT]>,
	pub(super) shader_data: super::super::render_pass::ReceiverFitShaderData,
	/// Each pixel's reversed device depth, zero for the sky.
	pub(super) device_depth: Vec<[f32; 4]>,
	/// Each receiver's cascade and world-space position.
	pub(super) receivers: Vec<(usize, [f32; 3])>,
}

pub(super) fn receiver_fit_scene() -> ReceiverFitScene {
	use crate::rendering::{Sink, View, lighting::csm};

	let camera = View::new_perspective(
		math::Degrees::new(75.0),
		1.0,
		0.1,
		1000.0,
		math::Point::new(0.0, 1.7, 0.0),
		math::Vector::new(0.0, -0.3, 1.0).normalized().expect("camera direction"),
	);
	let suns = [math::Vector::new(0.5, -1.0, 0.3), math::Vector::new(-0.4, -1.0, -0.6)]
		.map(|direction| {
			csm::make_cascade_frames(
				camera,
				direction.normalized().expect("sun direction"),
				super::super::layout::SHADOW_CASCADE_COUNT,
				super::super::layout::DEFAULT_SHADOW_MAP_RESOLUTION,
				csm::CascadeSplits::default(),
			)
			.collect::<smallvec::SmallVec<[_; 4]>>()
			.into_inner()
			.expect("four cascades")
		})
		.to_vec();
	let cascades = &suns[0];
	let extent = utils::Extent::square(RECEIVER_FIT_EXTENT);
	let screen = super::super::render_pass::screen_view_data(&Sink::new(camera, extent, 0), extent);
	// Every cascade draws this frame.
	let every_cascade = (1 << (super::super::layout::SHADOW_CASCADE_COUNT * suns.len())) - 1;
	let shader_data = super::super::render_pass::receiver_fit_shader_data(
		screen,
		camera,
		&suns,
		super::super::layout::DEFAULT_SHADOW_MAP_RESOLUTION,
		every_cascade,
		0,
	);

	let camera_to_world = math::inverse(camera.view());
	let position = camera_to_world * maths_rs::Vec4f::new(0.0, 0.0, 0.0, 1.0);
	let mut device_depth = Vec::new();
	let mut receivers = Vec::new();
	for y in 0..RECEIVER_FIT_EXTENT {
		for x in 0..RECEIVER_FIT_EXTENT {
			let ray_x = x as f32 * screen.pixel_to_ray_mul[0] + screen.pixel_to_ray_add[0];
			let ray_y = y as f32 * screen.pixel_to_ray_mul[1] + screen.pixel_to_ray_add[1];
			// One unit of view-space depth along the pixel's ray, in world space.
			let step = camera_to_world * maths_rs::Vec4f::new(ray_x, ray_y, 1.0, 0.0);
			let floor = (step.y < 0.0).then_some(-position.y / step.y);
			let wall = (step.z > 0.0)
				.then_some((RECEIVER_FIT_WALL_Z - position.z) / step.z)
				.filter(|distance| (0.0..=RECEIVER_FIT_WALL_HEIGHT).contains(&(position.y + distance * step.y)));
			let distance = [floor, wall].into_iter().flatten().reduce(f32::min);
			let depth = distance.map_or(0.0, |distance| {
				screen.depth_unproject_numerator / distance - screen.depth_unproject_denominator_offset
			});
			device_depth.push([depth, 0.0, 0.0, 1.0]);
			if let Some(distance) = distance
				&& let Some(cascade) = cascades.iter().position(|frame| distance < frame.slice_far)
			{
				let point = position + step * distance;
				receivers.push((cascade, [point.x, point.y, point.z]));
			}
		}
	}
	ReceiverFitScene {
		suns,
		shader_data,
		device_depth,
		receivers,
	}
}

pub(super) fn receiver_fit_buffer(
	program: &ExecutableProgram,
	descriptor: &str,
	data: &super::super::render_pass::ReceiverFitShaderData,
) -> besl::vm::Buffer {
	let mut fit = program.buffer(descriptor);
	for (index, row) in data.view_to_cascade_rows.iter().enumerate() {
		fit.write(Place::from("view_to_cascade_rows").at(index), Value::Vec4F(*row))
			.expect("receiver fit rows");
	}
	for (index, frame) in data.cascade_frames.iter().enumerate() {
		fit.write(Place::from("cascade_frames").at(index), Value::Vec4F(*frame))
			.expect("receiver fit frames");
	}
	for (member, value) in [
		("split_far", data.split_far),
		("pixel_to_ray", data.pixel_to_ray),
		("depth_unproject", data.depth_unproject),
		("fit_constants", data.fit_constants),
	] {
		fit.write(member, Value::Vec4F(value)).expect("receiver fit constants");
	}
	fit.write("cascade_masks", Value::Vec4U(data.cascade_masks))
		.expect("receiver fit cascade masks");
	fit
}

/// Runs the depth pyramid pass with the cascade fit enabled over the whole scene and returns the receiver bounds it
/// found.
pub(super) fn run_receiver_bounds(scene: &ReceiverFitScene) -> besl::vm::Buffer {
	let program = asset!("depth-pyramid.besl");
	let half_extent = RECEIVER_FIT_EXTENT / 2;
	let mut depth = Texture::from_texels(RECEIVER_FIT_EXTENT, RECEIVER_FIT_EXTENT, &scene.device_depth);
	let mut view = half_resolution_view_data(&program, half_extent, half_extent);
	let mut reduced: [Texture; 5] =
		std::array::from_fn(|level| empty_image((half_extent >> level).max(1), (half_extent >> level).max(1)));
	let mut fit = receiver_fit_buffer(&program, RECEIVER_FIT, &scene.shader_data);
	let mut bounds = program.buffer(RECEIVER_BOUNDS);
	let mut push_constant = program.push_constant_buffer();
	push_constant
		.write("fitted_suns", Value::U32(scene.suns.len() as u32))
		.expect("depth pyramid push constant");
	let tiles = RECEIVER_FIT_EXTENT / RECEIVER_BOUNDS_TILE;
	for tile in 0..tiles * tiles {
		let base = [
			tile % tiles * DEPTH_PYRAMID_WORKGROUP_WIDTH,
			tile / tiles * DEPTH_PYRAMID_WORKGROUP_HEIGHT,
		];
		let mut descriptors = program.bindings();
		descriptors.bind_buffer(HALF_RESOLUTION_VIEW, &mut view);
		descriptors.bind_texture("source_depth", &mut depth);
		for (name, image) in REDUCED_DEPTH_NAMES.into_iter().zip(&mut reduced) {
			descriptors.bind_image(name, image);
		}
		descriptors.bind_buffer(RECEIVER_BOUNDS, &mut bounds);
		descriptors.bind_buffer(RECEIVER_FIT, &mut fit);
		descriptors.bind_push_constant(&mut push_constant);
		run_workgroup_containing::<DEPTH_PYRAMID_WORKGROUP_SIZE>(&program, descriptors, DEPTH_PYRAMID_WORKGROUP_WIDTH, base);
	}
	bounds
}

/// Runs the cascade fit on `bounds` over views holding every sun's frustum-fitted cascades after the camera, with the
/// cascade masks of `shader_data`, and returns the views it wrote. `drawn_views` holds each cascade's last drawn view
/// across runs.
pub(super) fn run_cascade_fit(
	program: &ExecutableProgram,
	scene: &ReceiverFitScene,
	shader_data: &super::super::render_pass::ReceiverFitShaderData,
	bounds: &mut besl::vm::Buffer,
	size_steps: &mut besl::vm::Buffer,
	drawn_views: &mut besl::vm::Buffer,
) -> besl::vm::Buffer {
	let mut views = program.buffer(VIEWS);
	for (cascade, frame) in scene.suns.iter().flatten().enumerate() {
		let view = frame.view.view();
		for (field, value) in [
			("view", Value::Mat4x3F(bytemuck::cast(ghi::pod::Mat4x3f::from(view)))),
			("view_projection", Value::Mat4F(column_major(frame.view.view_projection()))),
			(
				"inverse_view_projection",
				Value::Mat4F(column_major(math::inverse(frame.view.view_projection()))),
			),
			(
				"inverse_view",
				Value::Mat4x3F(bytemuck::cast(ghi::pod::Mat4x3f::from(math::inverse(view)))),
			),
			("far", Value::F32(frame.slice_far)),
		] {
			views
				.write(Place::from(1 + cascade).member(field), value)
				.expect("cascade view");
		}
	}
	let mut fit = receiver_fit_buffer(program, RECEIVER_FIT, shader_data);
	// One workgroup fits each sun, one lane per cascade.
	for sun in 0..scene.suns.len() as u32 {
		let mut descriptors = program.bindings();
		descriptors.bind_buffer(VIEWS, &mut views);
		descriptors.bind_buffer(RECEIVER_BOUNDS, bounds);
		descriptors.bind_buffer(RECEIVER_FIT, &mut fit);
		descriptors.bind_buffer(CASCADE_SIZE_STEPS, size_steps);
		descriptors.bind_buffer(DRAWN_CASCADE_VIEWS, drawn_views);
		run_workgroup_containing::<4>(program, descriptors, 4, [4 * sun, 0]);
	}
	views
}

pub(super) fn read_matrix(views: &besl::vm::Buffer, view_index: usize, field: &str) -> Vec<f32> {
	match views.read(Place::from(view_index).member(field)).expect("fitted view") {
		Value::Mat4F(matrix) => matrix.to_vec(),
		Value::Mat4x3F(matrix) => matrix.to_vec(),
		value => panic!("Unexpected view matrix value: {value:?}."),
	}
}

/// Applies a column-major matrix with `rows` rows to a point.
pub(super) fn transform_point(matrix: &[f32], rows: usize, point: [f32; 3]) -> Vec<f32> {
	(0..rows)
		.map(|row| (0..3).map(|column| matrix[column * rows + row] * point[column]).sum::<f32>() + matrix[3 * rows + row])
		.collect()
}

/// Returns the half width, in meters, of the square an orthographic view-projection covers.
pub(super) fn fitted_half_extent(view_projection: &[f32]) -> f32 {
	1.0 / (view_projection[0].powi(2) + view_projection[4].powi(2) + view_projection[8].powi(2)).sqrt()
}

/// Verifies the GPU shrinks each cascade to the surfaces its camera sees, keeps them inside the edge margin, keeps the
/// texel grid fixed in the world, keeps its view matrices consistent, and leaves a cascade without receivers as the CPU
/// fitted it.
#[test]
pub(super) fn cascades_fit_the_receivers_the_camera_sees_in_the_besl_vm() {
	use crate::rendering::lighting::csm::{CASTER_REACH, EDGE_TEXELS};

	let scene = receiver_fit_scene();
	let mut bounds = run_receiver_bounds(&scene);
	let program = asset!("directional-shadow-cascade-fit.besl");
	let mut size_steps = program.buffer(CASCADE_SIZE_STEPS);
	let mut drawn_views = program.buffer(DRAWN_CASCADE_VIEWS);
	let views = run_cascade_fit(
		&program,
		&scene,
		&scene.shader_data,
		&mut bounds,
		&mut size_steps,
		&mut drawn_views,
	);
	let resolution = super::super::layout::DEFAULT_SHADOW_MAP_RESOLUTION as f32;

	// The fit resets the bounds it read, so the next frame's depth pyramid pass merges into empty boxes.
	for bound in 0..24 * scene.suns.len() {
		assert_eq!(
			bounds.read(bound).expect("receiver bound"),
			Value::U32(0),
			"Bound {bound} was not reset after the fit. The most likely cause is that the fit skipped the store."
		);
	}

	// Every sun fits its own cascades, which follow the earlier suns' in the views; a pixel's cascade depends only on
	// its distance from the camera, so every sun's cascades hold the same receivers.
	for (fitted_box, frame) in scene.suns.iter().flatten().enumerate() {
		let cascade = fitted_box % super::super::layout::SHADOW_CASCADE_COUNT;
		let view_projection = read_matrix(&views, 1 + fitted_box, "view_projection");
		let half_extent = fitted_half_extent(&view_projection);
		let receivers = scene
			.receivers
			.iter()
			.filter(|(receiver_cascade, _)| *receiver_cascade == cascade)
			.map(|(_, point)| *point)
			.collect::<Vec<_>>();
		if receivers.is_empty() {
			assert_eq!(
				view_projection,
				column_major(frame.view.view_projection()),
				"Fitted cascade {fitted_box} has no receivers but changed. The most likely cause is that the fit rewrote an empty cascade."
			);
			continue;
		}
		assert!(
			half_extent <= frame.half_extent * 1.0001,
			"Fitted cascade {fitted_box} grew from {} to {half_extent} meters. The most likely cause is that the fit is not limited by the frustum fit.",
			frame.half_extent
		);

		// Receivers stay inside the edge margin, less the texel the grid snap may take, and inside the depth range past
		// the caster reach.
		let depth_range = 1.0 / view_projection[10].abs();
		let edge = 1.0 - 2.0 * (EDGE_TEXELS - 1.0) / resolution;
		for point in &receivers {
			let ndc = transform_point(&view_projection, 4, *point);
			assert!(
				ndc[0].abs() <= edge && ndc[1].abs() <= edge,
				"Fitted cascade {fitted_box} receiver {point:?} lies at {ndc:?}, inside the edge margin. The most likely cause is that the receiver bounds or the fit's padding are wrong."
			);
			assert!(
				(-0.0001..=1.0001 - CASTER_REACH / depth_range).contains(&ndc[2]),
				"Fitted cascade {fitted_box} receiver {point:?} lies at depth {} of 0..{}. The most likely cause is that the fit's depth range misses its receivers or its caster reach.",
				ndc[2],
				1.0 - CASTER_REACH / depth_range
			);
		}

		// The world origin lands on a texel corner.
		let origin = transform_point(&view_projection, 4, [0.0, 0.0, 0.0]);
		for coordinate in [origin[0], origin[1]] {
			let texel = (coordinate * 0.5 + 0.5) * resolution;
			assert!(
				(texel - texel.round()).abs() < 0.02,
				"Fitted cascade {fitted_box} puts the world origin at texel {texel}. The most likely cause is that the fit does not snap to the world-fixed texel grid."
			);
		}

		// The light's position is the center of the view's light-facing side, and the view inverts the inverse view.
		let inverse_view = read_matrix(&views, 1 + fitted_box, "inverse_view");
		let light_position = [inverse_view[9], inverse_view[10], inverse_view[11]];
		let light_ndc = transform_point(&view_projection, 4, light_position);
		assert!(
			light_ndc[0].abs() < 0.0001 && light_ndc[1].abs() < 0.0001 && (light_ndc[2] - 1.0).abs() < 0.0001,
			"Fitted cascade {fitted_box} light position maps to {light_ndc:?}. The most likely cause is that the inverse view did not move with the view-projection."
		);
		let view = read_matrix(&views, 1 + fitted_box, "view");
		let light_view_position = transform_point(&view, 3, light_position);
		assert!(
			light_view_position.iter().all(|coordinate| coordinate.abs() < 0.001),
			"Fitted cascade {fitted_box} view maps its own light position to {light_view_position:?}. The most likely cause is that the view did not move with the inverse view."
		);
		let inverse_view_projection = read_matrix(&views, 1 + fitted_box, "inverse_view_projection");
		for point in &receivers {
			let ndc = transform_point(&view_projection, 4, *point);
			let back = transform_point(&inverse_view_projection, 4, [ndc[0], ndc[1], ndc[2]]);
			assert!(
				back.iter().zip(point).all(|(back, point)| (back - point).abs() < 0.01),
				"Fitted cascade {fitted_box} takes receiver {point:?} back to {back:?}. The most likely cause is that the inverse view-projection did not follow the view-projection."
			);
		}
	}

	// The camera sees the floor from about a meter away, so the first cascade drops the empty space in front of it.
	let first = fitted_half_extent(&read_matrix(&views, 1, "view_projection"));
	assert!(
		first < scene.suns[0][0].half_extent * 0.8,
		"The first cascade only shrank from {} to {first} meters. The most likely cause is that the receiver bounds span the whole frustum slice.",
		scene.suns[0][0].half_extent
	);
}

/// Verifies a cascade that doesn't draw keeps the view it was last drawn with instead of this frame's fit, and that a
/// cascade that holds no drawn map gets a view that no receiver falls in, while both drop their receiver bounds.
#[test]
pub(super) fn cascades_that_do_not_draw_keep_their_drawn_view_in_the_besl_vm() {
	let scene = receiver_fit_scene();
	let program = asset!("directional-shadow-cascade-fit.besl");
	let mut size_steps = program.buffer(CASCADE_SIZE_STEPS);
	let mut drawn_views = program.buffer(DRAWN_CASCADE_VIEWS);

	// The first frame draws every cascade from the receivers the camera sees.
	let drawn = run_cascade_fit(
		&program,
		&scene,
		&scene.shader_data,
		&mut run_receiver_bounds(&scene),
		&mut size_steps,
		&mut drawn_views,
	);
	// The second draws only the first sun's first cascade, from a box that fits it differently. The first sun's second
	// cascade holds its map from the first frame, and the third holds none.
	let masks = super::super::render_pass::ReceiverFitShaderData {
		cascade_masks: [0b0001, 0b0011, 0, 0],
		..scene.shader_data
	};
	let mut bounds = box_bounds(&program, 0.25);
	for first in [6, 12] {
		bounds.write(first, Value::U32(1)).expect("receiver bounds");
	}
	let views = run_cascade_fit(&program, &scene, &masks, &mut bounds, &mut size_steps, &mut drawn_views);

	let view_projection = |views: &besl::vm::Buffer, view| read_matrix(views, view, "view_projection");
	assert_ne!(
		view_projection(&views, 1),
		view_projection(&drawn, 1),
		"The cascade that draws should fit this frame's receivers."
	);
	for field in ["view", "view_projection", "inverse_view_projection", "inverse_view"] {
		assert_eq!(
			read_matrix(&views, 2, field),
			read_matrix(&drawn, 2, field),
			"The cascade that doesn't draw changed its {field}. The most likely cause is that the fit did not restore its drawn view."
		);
	}
	let outside = transform_point(&view_projection(&views, 3), 4, [1.0, 2.0, 3.0]);
	assert_eq!(
		outside,
		[2.0, 0.0, 0.0, 1.0],
		"A cascade without a drawn map should put every receiver outside it."
	);
	for bound in 6..18 {
		assert_eq!(
			bounds.read(bound).expect("receiver bound"),
			Value::U32(0),
			"Bound {bound} of a cascade that doesn't draw was not dropped."
		);
	}
}

/// Returns bounds holding one box, centered in the frustum fit, `half_size` normalized device units wide in x and y.
pub(super) fn box_bounds(program: &ExecutableProgram, half_size: f32) -> besl::vm::Buffer {
	const STEPS_PER_UNIT: f32 = 4_194_304.0;
	const OFFSET: f32 = 8_388_608.0;
	let lower = |coordinate: f32| 16_777_216 - ((coordinate * STEPS_PER_UNIT).floor() + OFFSET) as u32;
	let upper = |coordinate: f32| ((coordinate * STEPS_PER_UNIT).ceil() + OFFSET) as u32;
	let mut bounds = program.buffer(RECEIVER_BOUNDS);
	for (index, code) in [
		lower(-half_size),
		lower(-half_size),
		lower(0.4),
		upper(half_size),
		upper(half_size),
		upper(0.5),
	]
	.into_iter()
	.enumerate()
	{
		bounds.write(index, Value::U32(code)).expect("receiver bounds");
	}
	bounds
}

/// Verifies a cascade grows as soon as its receivers need it but shrinks only once they fit two size steps smaller, so
/// receivers hovering at a step do not switch its size every frame.
#[test]
pub(super) fn cascade_fit_shrinks_only_by_two_size_steps_in_the_besl_vm() {
	let scene = receiver_fit_scene();
	let program = asset!("directional-shadow-cascade-fit.besl");
	let mut size_steps = program.buffer(CASCADE_SIZE_STEPS);
	let mut drawn_views = program.buffer(DRAWN_CASCADE_VIEWS);
	let mut fit = |half_size: f32| {
		let mut bounds = box_bounds(&program, half_size);
		let views = run_cascade_fit(
			&program,
			&scene,
			&scene.shader_data,
			&mut bounds,
			&mut size_steps,
			&mut drawn_views,
		);
		fitted_half_extent(&read_matrix(&views, 1, "view_projection"))
	};

	let fitted = fit(0.5);
	assert!(
		fitted < scene.suns[0][0].half_extent,
		"The box should shrink the first cascade."
	);
	assert_eq!(fit(0.5 * 0.95), fitted, "A box one step smaller should keep the size.");
	let shrunk = fit(0.5 * 0.75);
	assert!(
		shrunk < fitted * 0.85,
		"A box three steps smaller should shrink the cascade, found {shrunk} of {fitted}."
	);
	assert_eq!(fit(0.5), fitted, "The original box should grow the cascade back at once.");
}
