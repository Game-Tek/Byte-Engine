//! Tests of the decal clusters: which decals the decal-cluster pass lists in each light cluster.

use super::*;

/// Runs the decal-cluster pass for one cluster, seen by [`fixture_camera`] at an aspect ratio of one, and returns its
/// first two mask words.
fn run_decal_clusters(decals: &[super::super::layout::shader_data::DecalData], cluster: u32) -> [u32; 2] {
	let program = asset!("decal-clusters.besl");
	let parameters = super::super::layout::shader_data::LightClusterParameters::from(fixture_camera(1.0));
	let mut cluster_parameters = program.buffer("light_cluster_parameters");
	for (field, value) in [
		("view", Value::Mat4x3F(bytemuck::cast(parameters.view))),
		("edge_slopes", Value::Vec2F(parameters.edge_slopes)),
		("near", Value::F32(parameters.near)),
		("depth_slice_scale", Value::F32(parameters.depth_slice_scale)),
	] {
		cluster_parameters.write(field, value).expect("decal cluster parameter");
	}
	let mut table = program.buffer("decal_table");
	table
		.write("decal_count", Value::U32(decals.len() as u32))
		.expect("decal count");
	for (index, decal) in decals.iter().enumerate() {
		table
			.write(
				Place::from("decals").at(index).member("decal_to_world"),
				Value::Mat4x3F(bytemuck::cast(decal.decal_to_world)),
			)
			.expect("decal box");
	}
	let mut masks = program.buffer("decal_cluster_masks");
	let lanes: [Lane; 8] = std::array::from_fn(|lane| Lane {
		thread_idx: lane as u32,
		threadgroup_position: cluster,
		..Lane::default()
	});
	let mut descriptors = program.bindings();
	descriptors.bind_buffer("decal_table", &mut table);
	descriptors.bind_buffer("light_cluster_parameters", &mut cluster_parameters);
	descriptors.bind_buffer("decal_cluster_masks", &mut masks);
	run_workgroup(&program, descriptors, &lanes);
	let base = cluster as usize * super::super::layout::DECAL_CLUSTER_MASK_WORDS;
	[read_u32(&masks, base), read_u32(&masks, base + 1)]
}

/// Returns the record of a decal whose box is centered at `position` and turned and sized by `orientation` and `scale`.
fn decal_at(
	position: math::Point,
	orientation: math::Orientation,
	scale: math::Scale,
) -> super::super::layout::shader_data::DecalData {
	let transform = crate::simulation::space::Transform::new(position, scale, orientation);
	super::super::layout::shader_data::DecalData {
		decal_to_world: transform.get_matrix().into(),
		material: 0,
		arm: 0,
		_padding: [0; 2],
	}
}

/// Verifies each cluster lists exactly the decals whose boxes overlap it, with one bit per decal-table entry, by the
/// box's turned extent rather than its center.
#[test]
fn decal_clusters_hold_the_decals_whose_boxes_overlap_them() {
	use math::{Orientation, Point, Scale};

	let small = Scale::new(0.2, 0.2, 0.2);
	// In front of the camera, 20 m away, and behind it.
	let in_front = decal_at(Point::new(0.0, 0.0, 20.0), Orientation::identity(), small);
	let behind = decal_at(Point::new(0.0, 0.0, -20.0), Orientation::identity(), small);
	// A slab 0.1 m wide and 8 m long, 15 m away, first lying along the view axis and then turned across it. Along the
	// view axis it spans 11 m to 19 m of depth; turned, it stays near 15 m.
	let along = decal_at(Point::new(0.0, 0.0, 15.0), Orientation::identity(), Scale::new(0.1, 0.1, 8.0));
	let across = decal_at(
		Point::new(0.0, 0.0, 15.0),
		math::orientation_from_direction(math::UnitVector::<math::WorldSpace>::x_axis()),
		Scale::new(0.1, 0.1, 8.0),
	);
	let mut decals = vec![in_front, behind, along, across];
	// Decals far to the side fill the rest of the first mask word, so the last decal, in front again, lands in the
	// second word.
	decals.resize(32, decal_at(Point::new(500.0, 0.0, 20.0), Orientation::identity(), small));
	decals.push(in_front);

	// Slice 18 spans about 17.8 m to 23.7 m of view depth, slice 17 about 13.3 m to 17.8 m, and slice 8 1 m to 1.33 m. Column 8 and row 4 sit just
	// right of and below the center of the image, which the small boxes at the center reach.
	let far_cluster = light_cluster_index(8, 4, 18);
	let middle_cluster = light_cluster_index(8, 4, 17);
	let near_cluster = light_cluster_index(8, 4, 8);

	assert_eq!(run_decal_clusters(&decals, far_cluster), [0b101, 1]);
	assert_eq!(run_decal_clusters(&decals, middle_cluster), [0b1100, 0]);
	assert_eq!(run_decal_clusters(&decals, near_cluster), [0, 0]);
}
