pub(crate) const DECODE_F16_VEC2_SOURCE: &str = r#"
decode_f16_vec2: fn (encoded: vec2f16) -> vec2f {
	return vec2f(encoded);
}
"#;

pub(crate) const DECODE_OCTAHEDRAL_NORMAL_SOURCE: &str = r#"
decode_octahedral_normal: fn (encoded: vec2u16) -> vec3f {
	// Combine UNORM expansion and the [-1, 1] remap so each component needs one scale.
	let octahedral: vec2f = vec2f(f32(u32(encoded.x)), f32(u32(encoded.y))) * 0.00003051804379339284
		- vec2f(1.0, 1.0);
	let normal_z: f32 = 1.0 - abs(octahedral.x) - abs(octahedral.y);
	// The lower hemisphere is folded over the diagonals. The fold is zero on the upper one, so no branch is needed.
	let fold: f32 = max(0.0 - normal_z, 0.0);
	return vec3f(
		octahedral.x - (step(0.0, octahedral.x) * 2.0 - 1.0) * fold,
		octahedral.y - (step(0.0, octahedral.y) * 2.0 - 1.0) * fold,
		normal_z
	);
}
"#;

/// Picks the pixel a thread of a per-material evaluation pipeline shades from its slot's list, and the instance that
/// covers it. The surface prefix follows.
///
/// Workgroups have 128 threads and are laid out in rows of 1,024, as `material-offset.besl` writes the indirect
/// dispatch. A list holds the slot's tiles, then its pixels of other tiles. The first workgroups shade two tiles each,
/// 64 threads a tile along its rows, and every other thread is idle and takes one of the slot's pixels. The
/// `tile_threshold` specialization constant picks one of three shapes, and the compiler keeps only its code:
///
/// - Above 64, the lists hold no tiles, and a workgroup shades 128 consecutive pixels.
/// - At 64, a listed tile is wholly the slot's, so its threads shade it without a test. The threads after the tiles'
///   take the pixels in order, so the empty half of the last tile workgroup and every later workgroup take work
///   without an atomic.
/// - Below 64, a tile can hold other slots' pixels, and a thread whose pixel isn't this slot's is idle too. An idle
///   thread claims the slot's next pixel, until the pixels run out.
///
/// Every shape reads the visibility image once, at one place, after the thread has its pixel. A second read on a path
/// the compiler can't rule out duplicates the code after it.
pub(crate) const MATERIAL_EVALUATION_LIST_SOURCE: &str = r#"
material_evaluation_list: fn (input: StageInput) -> void {
	let group: u32 = input.thread_id.y * 1024 + input.thread_id.x / 128;
	let lane: u32 = input.thread_idx;
	// One dispatch shades the list of an evaluation slot, which holds the pixels of every material that compiled to
	// this pipeline. Each pixel reads its own material below.
	let evaluation_index: u32 = push_constant.evaluation_index;
	let offset: u32 = visibility_buffer.material_offset.material_offset[evaluation_index];
	let pixels: u32 = visibility_buffer.material_count.material_pixels[evaluation_index];
	let image_extent: vec2u = image_size(visibility_buffer.visibility);
	// The thread's entry among the list's pixels, which start after its tiles, and the pixel of its tile when it has
	// one. Below 64, the slot test also reads the tile pixel's visibility ID and decodes its work item.
	let pixel_entry: u32 = group * 128 + lane;
	let first_pixel: u32 = 0;
	let pixel_coordinates: vec2u = vec2u(0, 0);
	let tile_pixel: bool = false;
	let visibility_id: u32 = VISIBILITY_EMPTY;
	let work_item: u32 = 0;
	when tile_threshold <= 64 {
		true => {
			let tiles: u32 = visibility_buffer.material_count.material_tiles[evaluation_index];
			first_pixel = tiles;
			let tile_entry: u32 = group * 2 + lane / 64;
			when tile_threshold == 64 {
				true => {
					// Only a tile wholly of this slot reaches the list, so every pixel of it lies inside the image and is this
					// dispatch's to write. The threads after the tiles' take the pixels at their distance from them.
					when tile_entry < tiles {
						true => {
							let packed_tile: vec2u16 = visibility_buffer.pixel_mapping.pixel_mapping[offset + tile_entry];
							pixel_coordinates = vec2u(
								(u32(packed_tile.x) - 1) * 8 + lane % 8,
								(u32(packed_tile.y) - 1) * 8 + (lane % 64) / 8
							);
							tile_pixel = true;
						}
						false => {
							pixel_entry = pixel_entry - tiles * 64;
						}
					}
				}
				false => {
					when tile_entry < tiles {
						true => {
							let packed_tile: vec2u16 = visibility_buffer.pixel_mapping.pixel_mapping[offset + tile_entry];
							let raw_tile: vec2u = vec2u(u32(packed_tile.x), u32(packed_tile.y));
							let slot_pixel: vec2u = vec2u((raw_tile.x - 1) * 8 + lane % 8, (raw_tile.y - 1) * 8 + (lane % 64) / 8);
							when raw_tile.x != 0 && raw_tile.y != 0 && slot_pixel.x < image_extent.x && slot_pixel.y < image_extent.y {
								true => {
									let tile_id: u32 = image_load_u32(visibility_buffer.visibility, slot_pixel);
									// A tile holds the pixels of every slot that covers part of it; only this slot's are this
									// dispatch's to write.
									when tile_id != VISIBILITY_EMPTY {
										true => {
											// A pixel that takes its block's anchor's shading under variable rate shading, or that an
											// overlay paints over, is none of the tile's, as the prepasses counted it, so its thread
											// stays idle.
											let rate_filled: bool = false;
											let rate_tiles: vec2u = image_size(visibility_buffer.shading_rate);
											when raw_tile.x - 1 < rate_tiles.x && raw_tile.y - 1 < rate_tiles.y {
												true => {
													let rate_texel: u32 = image_load_u32(visibility_buffer.shading_rate, vec2u(raw_tile.x - 1, raw_tile.y - 1));
													when rate_texel == SHADING_RATE_COVERED {
														true => {
															rate_filled = true;
														}
														false => when rate_texel != 0 {
															true => {
																let rate_anchor: vec2u = shading_rate_anchor(rate_texel, slot_pixel, image_extent);
																rate_filled = (rate_anchor.x != slot_pixel.x || rate_anchor.y != slot_pixel.y)
																	&& image_load_u32(visibility_buffer.visibility, rate_anchor) == tile_id;
															}
															false => {}
														}
													}
												}
												false => {}
											}
											when !rate_filled {
												true => {
													let tile_item: u32 = visible_work_item(scene, tile_id);
													when scene.material_evaluations.evaluation_indices[scene.mesh_instances[work_item_instance(tile_item)].material & MESH_INSTANCE_MATERIAL_MASK] == evaluation_index {
														true => {
															pixel_coordinates = slot_pixel;
															tile_pixel = true;
															visibility_id = tile_id;
															work_item = tile_item;
														}
														false => {}
													}
												}
												false => {}
											}
										}
										false => {}
									}
								}
								false => {}
							}
						}
						false => {}
					}
					// Every thread of the subgroup reaches the claim, so each idle thread takes one pixel. One atomic reserves
					// the subgroup's pixels, and each idle thread takes the next after the idle threads before it. A claim past
					// the slot's pixels finds no entry below and returns.
					let idle: bool = !tile_pixel;
					let idle_mask: vec4u = subgroup_ballot(idle);
					let idle_rank: u32 = subgroup_exclusive_count(idle);
					let claim_base: u32 = 0;
					when subgroup_ballot_any(idle_mask) {
						true => {
							let leader: u32 = subgroup_ballot_find_lsb(idle_mask);
							let leader_base: u32 = 0;
							when subgroup_lane_index() == leader {
								true => {
									leader_base = atomic_add(
										visibility_buffer.material_claims.material_claims[evaluation_index],
										subgroup_ballot_count(idle_mask)
									);
								}
								false => {}
							}
							claim_base = subgroup_broadcast_u32(leader_base, leader);
						}
						false => {}
					}
					pixel_entry = claim_base + idle_rank;
				}
			}
		}
		false => {}
	}
	when !tile_pixel {
		true => {
			when pixel_entry >= pixels {
				true => {
					return;
				}
				false => {}
			}
			let packed_coordinates: vec2u16 = visibility_buffer.pixel_mapping.pixel_mapping[offset + first_pixel + pixel_entry];
			let raw_coordinates: vec2u = vec2u(
				u32(packed_coordinates.x),
				u32(packed_coordinates.y)
			);
			when raw_coordinates.x == 0 || raw_coordinates.y == 0 {
				true => {
					return;
				}
				false => {}
			}
			pixel_coordinates = raw_coordinates - vec2u(1, 1);
			when pixel_coordinates.x >= image_extent.x || pixel_coordinates.y >= image_extent.y {
				true => {
					return;
				}
				false => {}
			}
		}
		false => {}
	}
	// Only the slot test below 64 reads an ID before this, so in the other shapes the compiler folds the test away and
	// every thread reads it here. A listed pixel always holds a drawn triangle.
	when visibility_id == VISIBILITY_EMPTY {
		true => {
			visibility_id = image_load_u32(visibility_buffer.visibility, pixel_coordinates);
			work_item = visible_work_item(scene, visibility_id);
		}
		false => {}
	}
	let instance_index: u32 = work_item_instance(work_item);
	let mesh_instance: MeshInstance = scene.mesh_instances[instance_index];
}
"#;

/// Fills the opaque uber shader's workgroup window of indirect diffuse texels, then waits for every thread of the tile.
///
/// Each 8 x 8 tile's pixels read their indirect diffuse taps from one window of at most 6 x 6 half-resolution texels,
/// so 36 threads fetch the window once instead of every pixel fetching its four taps. The window starts at the first
/// texel the tile's first pixel reads, as `indirect_diffuse_window_origin` finds it, and holds texels clamped to the
/// image the same way the taps clamp them, so every tap of the tile lands inside it. The fill reads
/// `push_constant.indirect_diffuse`, so a project without an indirect diffuse source drops it. Under lightmaps, value 3,
/// pixels read no window. Every thread reaches the barrier, those past the image's edge too.
pub(crate) const MATERIAL_EVALUATION_TILE_WINDOW_SOURCE: &str = r#"
material_evaluation_tile_window: fn (input: StageInput) -> void {
	when push_constant.indirect_diffuse != 0 && push_constant.indirect_diffuse != 3 {
		true => {
			when input.thread_idx < 36 {
				true => {
					let window_extent: vec2u = texture_size(material_evaluation.indirect_diffuse_history);
					let window_origin: vec2u = indirect_diffuse_window_origin(input.thread_id, image_size(material_evaluation.lit_map), window_extent);
					let window_texel: vec2u = vec2u(
						min(window_origin.x + input.thread_idx % 6, window_extent.x - 1),
						min(window_origin.y + input.thread_idx / 6, window_extent.y - 1)
					);
					// The same three images, at the same precision, as the taps of `sample_screen_space_indirect_diffuse`.
					tile_indirect_depths[input.thread_idx] = fetch(material_evaluation.depth_pyramid, window_texel).x;
					let window_normal: vec4f = fetch(material_evaluation.indirect_diffuse_normals, window_texel);
					tile_indirect_normals[input.thread_idx] = vec2f(window_normal.x, window_normal.y);
					tile_indirect_lights[input.thread_idx] = fetch(material_evaluation.indirect_diffuse_history, window_texel);
				}
				false => {}
			}
		}
		false => {}
	}
	workgroup_barrier();
}
"#;

/// Picks the pixel a thread of an uber evaluation shader shades: its own pixel of the 8 x 8 tile its workgroup
/// covers. A pixel no surface covers returns; the shader that sets `clears_background`, one of the opaque phase's,
/// first writes what the per-material mode's pixel mapping writes there: zeros, so the background and the next frame's
/// rays never read light of an older frame, and the background's motion. The surface prefix follows.
pub(crate) const MATERIAL_EVALUATION_TILE_SOURCE: &str = r#"
material_evaluation_tile: fn (input: StageInput) -> void {
	let pixel_coordinates: vec2u = input.thread_id;
	let image_extent: vec2u = image_size(visibility_buffer.visibility);
	when pixel_coordinates.x >= image_extent.x || pixel_coordinates.y >= image_extent.y {
		true => {
			return;
		}
		false => {}
	}
	let visibility_id: u32 = image_load_u32(visibility_buffer.visibility, pixel_coordinates);
	when visibility_id == VISIBILITY_EMPTY {
		true => {
			when clears_background {
				true => {
					let zero: vec4f = vec4f(0.0, 0.0, 0.0, 0.0);
					write(material_evaluation.lit_map, pixel_coordinates, zero);
					write(material_evaluation.diffuse_radiance_map, pixel_coordinates, zero);
					write(material_evaluation.subsurface_albedo, pixel_coordinates, zero);
					// No evaluation writes the background's motion, so this shader writes it and clears its reactive mask.
					when material_evaluation.motion_parameters.writes_motion != 0 {
						true => {
							let motion: vec2f = background_motion(
								material_evaluation.motion_parameters.background_to_previous_clip,
								material_evaluation.motion_parameters.jitter,
								pixel_coordinates,
								vec2f(f32(image_extent.x), f32(image_extent.y))
							);
							write(material_evaluation.velocity_map, pixel_coordinates, vec4f(motion.x, motion.y, 0.0, 0.0));
							write(material_evaluation.reactive_map, pixel_coordinates, zero);
						}
						false => {}
					}
				}
				false => {}
			}
			return;
		}
		false => {}
	}
	// Under variable rate shading, a pixel whose block's anchor shows its triangle takes the anchor's shading from the
	// fill, and a pixel an overlay paints over takes none. A partial tile at the edge has no rate texel and shades every
	// pixel.
	let rate_tiles: vec2u = image_size(visibility_buffer.shading_rate);
	when (pixel_coordinates.x >> 3) < rate_tiles.x && (pixel_coordinates.y >> 3) < rate_tiles.y {
		true => {
			let rate_texel: u32 = image_load_u32(visibility_buffer.shading_rate, vec2u(pixel_coordinates.x >> 3, pixel_coordinates.y >> 3));
			when rate_texel == SHADING_RATE_COVERED {
				true => {
					return;
				}
				false => when rate_texel != 0 {
					true => {
						let rate_anchor: vec2u = shading_rate_anchor(rate_texel, pixel_coordinates, image_extent);
						when (rate_anchor.x != pixel_coordinates.x || rate_anchor.y != pixel_coordinates.y)
							&& image_load_u32(visibility_buffer.visibility, rate_anchor) == visibility_id {
							true => {
								return;
							}
							false => {}
						}
					}
					false => {}
				}
			}
		}
		false => {}
	}
	// The ID names the lane that culled the pixel's meshlet; the lane's work item names the instance.
	let work_item: u32 = visible_work_item(scene, visibility_id);
	let instance_index: u32 = work_item_instance(work_item);
	let mesh_instance: MeshInstance = scene.mesh_instances[instance_index];
	// The arm key of the pixel's material, which selects its surface code below.
	let material_arm: u32 = scene.material_evaluations.evaluation_indices[mesh_instance.material & MESH_INSTANCE_MATERIAL_MASK];
}
"#;

/// Leaves an opaque uber shader's thread at a pixel the phase's other shader shades: `translucent_arm_bit` is the
/// lowest bit of this shader's arm keys, which `uber_arm_key` sets for translucent materials alone.
pub(crate) const MATERIAL_EVALUATION_TILE_KIND_SOURCE: &str = r#"
material_evaluation_tile_kind: fn () -> void {
	when (material_arm & 1) != translucent_arm_bit {
		true => {
			return;
		}
		false => {}
	}
}
"#;

/// Rebuilds the pixel's surface from the visibility buffer: its triangle, perspective-correct barycentrics and their
/// one-pixel differences, position, normal, and view vector. A pixel source declares `pixel_coordinates`,
/// `image_extent`, `visibility_id`, `work_item`, `instance_index`, and `mesh` first.
pub(crate) const MATERIAL_EVALUATION_PREFIX_SOURCE: &str = r#"
material_evaluation_prefix: fn (input: StageInput) -> void {
	// The camera draws the level the instance record names, so the work item and the lane give the meshlet in it.
	let level: PrimitiveLod = scene.primitive_lods[mesh_instance.level & MESH_INSTANCE_LEVEL_MASK];
	let meshlet_triangle_index: u32 = visibility_triangle(visibility_id);
	let meshlet_index: u32 = level.first_meshlet + visible_meshlet(visibility_id, work_item);
	let meshlet: Meshlet = scene.meshlets[meshlet_index];
	// Materials of one slot run the same program and differ only in the textures they bind, so the texture slots come
	// from the pixel's own material. Pixel mapping groups pixels by tile, so neighboring lanes usually share it.
	let material: Material = scene.materials.materials[mesh_instance.material & MESH_INSTANCE_MATERIAL_MASK];

	let triangle_corner_base: u32 = (meshlet_triangle_offset(level, meshlet) + meshlet_triangle_index) * 3;
	let use_local_vertices: bool = draws_local_vertices(mesh_instance.level, meshlet.vertex_info);
	let triangle_vertex_indices: u32[3] = u32[3](0, 0, 0);
	let position0: vec3f = vec3f(0.0, 0.0, 0.0);
	let position1: vec3f = vec3f(0.0, 0.0, 0.0);
	let position2: vec3f = vec3f(0.0, 0.0, 0.0);
	let encoded_normal0: vec2u16 = vec2u16(0, 0);
	let encoded_normal1: vec2u16 = vec2u16(0, 0);
	let encoded_normal2: vec2u16 = vec2u16(0, 0);
	let encoded_uv0: vec2f16 = vec2f16(0.0, 0.0);
	let encoded_uv1: vec2f16 = vec2f16(0.0, 0.0);
	let encoded_uv2: vec2f16 = vec2f16(0.0, 0.0);
	// Non-deformed meshlets pack quantized position, UV, and octahedral normal into `meshlet_vertices`
	// records in meshlet-local order, replacing `vertex_indices` + 3 scattered attribute buffers. Deformed instances
	// fall back to the indexed vertex streams.
	when use_local_vertices {
		true => {
			let local_base: u32 = meshlet_vertex_index_offset(level, meshlet);
			let p0: u32 = u32(scene.meshlet_triangles[triangle_corner_base]);
			let p1: u32 = u32(scene.meshlet_triangles[triangle_corner_base + 1]);
			let p2: u32 = u32(scene.meshlet_triangles[triangle_corner_base + 2]);
			let local0: MeshletVertex = scene.meshlet_vertices[local_base + p0];
			let local1: MeshletVertex = scene.meshlet_vertices[local_base + p1];
			let local2: MeshletVertex = scene.meshlet_vertices[local_base + p2];
			let aabb_min: vec3f = lod_aabb_min(level);
			let aabb_extent: vec3f = lod_aabb_extent(level);
			position0 = meshlet_vertex_position_in_aabb(local0, aabb_min, aabb_extent);
			position1 = meshlet_vertex_position_in_aabb(local1, aabb_min, aabb_extent);
			position2 = meshlet_vertex_position_in_aabb(local2, aabb_min, aabb_extent);
			encoded_normal0 = meshlet_vertex_normal(local0);
			encoded_normal1 = meshlet_vertex_normal(local1);
			encoded_normal2 = meshlet_vertex_normal(local2);
			encoded_uv0 = local0.uv;
			encoded_uv1 = local1.uv;
			encoded_uv2 = local2.uv;
		}
		false => {
			triangle_vertex_indices = compute_vertex_indices(scene, mesh_instance, meshlet, triangle_corner_base);
			position0 = scene.vertex_positions[triangle_vertex_indices[0]];
			position1 = scene.vertex_positions[triangle_vertex_indices[1]];
			position2 = scene.vertex_positions[triangle_vertex_indices[2]];
			encoded_normal0 = scene.vertex_normals[triangle_vertex_indices[0]];
			encoded_normal1 = scene.vertex_normals[triangle_vertex_indices[1]];
			encoded_normal2 = scene.vertex_normals[triangle_vertex_indices[2]];
		}
	}
	let model_space_vertex_positions: vec4f[3] = vec4f[3](
		vec4f(position0.x, position0.y, position0.z, 1.0),
		vec4f(position1.x, position1.y, position1.z, 1.0),
		vec4f(position2.x, position2.y, position2.z, 1.0)
	);
	// Octahedral decoding leaves a normal shorter than one. Interpolation below weights the normals as they are,
	// so they are made unit length first.
	let model_space_vertex_normals: vec3f[3] = vec3f[3](
		normalize(decode_octahedral_normal(encoded_normal0)),
		normalize(decode_octahedral_normal(encoded_normal1)),
		normalize(decode_octahedral_normal(encoded_normal2))
	);
	let nc: vec2f = make_raster_ndc_from_pixel_coordinates(pixel_coordinates, image_extent);
	let model: mat4x3f = mesh_instance.model;
	let view_projection: mat4f = scene.views.views[push_constant.camera_view].view_projection;
	let world_vertex_position0: vec3f = model * model_space_vertex_positions[0];
	let world_vertex_position1: vec3f = model * model_space_vertex_positions[1];
	let world_vertex_position2: vec3f = model * model_space_vertex_positions[2];
	let clip_vertex_position0: vec4f = view_projection * vec4f(world_vertex_position0.x, world_vertex_position0.y, world_vertex_position0.z, 1.0);
	let clip_vertex_position1: vec4f = view_projection * vec4f(world_vertex_position1.x, world_vertex_position1.y, world_vertex_position1.z, 1.0);
	let clip_vertex_position2: vec4f = view_projection * vec4f(world_vertex_position2.x, world_vertex_position2.y, world_vertex_position2.z, 1.0);
	// Perspective-correct barycentrics. A vertex's screen-space weight divided by its w is affine across the screen, and
	// so is the sum of the three, 1 / w, so each pixel's weights are the ratios of those planes at the pixel. They are
	// evaluated once and every attribute below is interpolated from the triangle's edges.
	let triangle_interpolation: TriangleInterpolation = compute_triangle_interpolation(
		clip_vertex_position0,
		clip_vertex_position1,
		clip_vertex_position2
	);
	let triangle_raw_ddx: vec3f = triangle_interpolation.raw_ddx;
	let triangle_raw_ddy: vec3f = triangle_interpolation.raw_ddy;
	let inverse_w_dx: f32 = dot(triangle_raw_ddx, vec3f(1.0, 1.0, 1.0));
	let inverse_w_dy: f32 = dot(triangle_raw_ddy, vec3f(1.0, 1.0, 1.0));
	let interpolation_delta: vec2f = nc - triangle_interpolation.origin;
	let inverse_w_at_pixel: f32 = triangle_interpolation.inverse_w.x + interpolation_delta.x * inverse_w_dx
		+ interpolation_delta.y * inverse_w_dy;
	let perspective_w: f32 = 1.0 / inverse_w_at_pixel;
	// The planes of vertices 1 and 2 start at zero at the planes' origin, vertex 0, whose weight is the rest.
	let weighted_barycentric: vec2f = vec2f(
		interpolation_delta.x * triangle_raw_ddx.y + interpolation_delta.y * triangle_raw_ddy.y,
		interpolation_delta.x * triangle_raw_ddx.z + interpolation_delta.y * triangle_raw_ddy.z
	);
	let barycentric: vec2f = weighted_barycentric * perspective_w;
	// How the weights change to the next pixel to the right and to the next one up in normalized device coordinates.
	// Like a raster pass's quad derivatives, these are differences between two pixels, not the planes' slope at this
	// one, so texture gradients stay what they were.
	let ndc_step_x: f32 = 2.0 / f32(image_extent.x);
	let ndc_step_y: f32 = 2.0 / f32(image_extent.y);
	let barycentric_dx: vec2f = (weighted_barycentric + vec2f(triangle_raw_ddx.y, triangle_raw_ddx.z) * ndc_step_x)
		/ (inverse_w_at_pixel + inverse_w_dx * ndc_step_x) - barycentric;
	let barycentric_dy: vec2f = (weighted_barycentric + vec2f(triangle_raw_ddy.y, triangle_raw_ddy.z) * ndc_step_y)
		/ (inverse_w_at_pixel + inverse_w_dy * ndc_step_y) - barycentric;

	let world_edge1: vec3f = world_vertex_position1 - world_vertex_position0;
	let world_edge2: vec3f = world_vertex_position2 - world_vertex_position0;
	let world_space_vertex_position: vec3f = world_vertex_position0 + barycentric.x * world_edge1
		+ barycentric.y * world_edge2;
	let position_derivative_x: vec3f = barycentric_dx.x * world_edge1 + barycentric_dx.y * world_edge2;
	let position_derivative_y: vec3f = barycentric_dy.x * world_edge1 + barycentric_dy.y * world_edge2;
	// The normal is interpolated in model space and turned into world space once, instead of turning all three. The
	// turn is linear, so the direction is the same as turning each vertex normal first.
	let model_space_normal: vec3f = model_space_vertex_normals[0]
		+ barycentric.x * (model_space_vertex_normals[1] - model_space_vertex_normals[0])
		+ barycentric.y * (model_space_vertex_normals[2] - model_space_vertex_normals[0]);
	let world_space_normal: vec3f = transform_normal(model[0], model[1], model[2], model_space_normal);
	let world_space_vertex_normal: vec3f = normalize(world_space_normal);
	let N: vec3f = world_space_vertex_normal;
	let inverse_view: mat4x3f = scene.views.views[push_constant.camera_view].inverse_view;
	let camera_position: vec3f = inverse_view[3];
	let V: vec3f = normalize(camera_position - world_space_vertex_position);
	// Only double-sided materials rasterize back faces, so only they need the check.
	when (mesh_instance.level & MESH_INSTANCE_FLAG_DOUBLE_SIDED) != 0 {
		true => {
			N = facing_normal(N, V, world_edge1, world_edge2);
		}
		false => {}
	}
	// Shading reads the view vector and the interpolated normal at half precision. The triangle normal below stays
	// at full precision for reflection visibility and the world-space ray offset.
	let V_material: vec3f16 = vec3f16(V);
	let base_normal: vec3f16 = vec3f16(N);
	// Reflection visibility and ray offsets follow the triangle plane, not its interpolated shading normals.
	// Point toward the camera so a visible back face of a double-sided surface offsets into the visible half-space.
	let geometric_normal: vec3f = normalize(cross(world_edge1, world_edge2));
	when dot(geometric_normal, V) < 0.0 {
		true => {
			geometric_normal = geometric_normal * (0.0 - 1.0);
		}
		false => {}
	}
}
"#;

/// Writes an opaque pixel's motion since the previous frame to `Velocity` and clears its reactive mask, in a frame where
/// an enabled pass reads `Velocity`. It runs right after [`MATERIAL_EVALUATION_PREFIX_SOURCE`], which rebuilt the
/// triangle, so its values are dead before the material code runs.
///
/// Both points come from the pixel's barycentrics: the current one on the prefix's jittered clip corners, the previous
/// one on the previous frame's posed vertices, turned by the transform the previous frame stored, so rounding moves
/// both alike and a still surface shows no motion. See the temporal antialiasing design note.
pub(crate) const MATERIAL_EVALUATION_MOTION_SOURCE: &str = r#"
material_evaluation_motion: fn () -> void {
	when material_evaluation.motion_parameters.writes_motion != 0 {
		true => {
			let model_point: vec3f = position0 + barycentric.x * (position1 - position0) + barycentric.y * (position2 - position0);
			let previous_model_point: vec3f = model_point;
			// Skinning and displacement keep each deformed vertex's object-space delta (`previous - current`) in
			// `previous_vertex_deltas`; deformed instances read the indexed streams, so the triangle's vertex indices are set.
			when (mesh_instance.level & MESH_INSTANCE_FLAG_DEFORMED) != 0 {
				true => {
					let delta0: vec3f = vec3f(material_evaluation.previous_vertex_deltas[triangle_vertex_indices[0]]);
					let delta1: vec3f = vec3f(material_evaluation.previous_vertex_deltas[triangle_vertex_indices[1]]);
					let delta2: vec3f = vec3f(material_evaluation.previous_vertex_deltas[triangle_vertex_indices[2]]);
					previous_model_point = model_point + delta0 + barycentric.x * (delta1 - delta0) + barycentric.y * (delta2 - delta0);
				}
				false => {}
			}
			// The jittered clip positions of the triangle's corners are linear in its points, so the same barycentrics place
			// the point on them; the previous frame's stored transform turns it in one product.
			let jittered_clip: vec4f = clip_vertex_position0 + barycentric.x * (clip_vertex_position1 - clip_vertex_position0)
				+ barycentric.y * (clip_vertex_position2 - clip_vertex_position0);
			let clip_before: mat4f = previous_clip_from_model(
				material_evaluation.motion_parameters.previous_transforms_valid,
				material_evaluation.previous_clip_transforms[instance_index],
				material_evaluation.motion_parameters.previous_view_projection,
				model
			);
			let motion: vec2f = surface_motion(
				jittered_clip,
				material_evaluation.motion_parameters.jitter,
				clip_before * vec4f(previous_model_point.x, previous_model_point.y, previous_model_point.z, 1.0),
				vec2f(f32(image_extent.x), f32(image_extent.y))
			);
			write(material_evaluation.velocity_map, pixel_coordinates, vec4f(motion.x, motion.y, 0.0, 0.0));
			write(material_evaluation.reactive_map, pixel_coordinates, vec4f(0.0, 0.0, 0.0, 0.0));
		}
		false => {}
	}
}
"#;

/// Reverses `normal` when the camera sees the back of the surface, as glTF requires for double-sided materials.
///
/// A compute pass has no front-facing signal. The pixel sees the back face when the camera and the interpolated
/// normal lie on opposite sides of the surface plane, which any two vectors along it give, for any triangle winding.
/// The material prefix passes the triangle's world-space edges, which decide the same way for every pixel of a
/// triangle, even one seen almost edge-on.
pub(crate) const FACING_NORMAL_SOURCE: &str = r#"
facing_normal: fn (normal: vec3f, to_camera: vec3f, surface_vector0: vec3f, surface_vector1: vec3f) -> vec3f {
	let surface_normal: vec3f = cross(surface_vector0, surface_vector1);
	when dot(surface_normal, to_camera) * dot(surface_normal, normal) < 0.0 {
		true => {
			return normal * (0.0 - 1.0);
		}
		false => {}
	}
	return normal;
}
"#;

/// Returns the scale and bias of `F0` in a GGX lobe's directional albedo at `cosine`, the share of arriving light it
/// reflects: `E = F0 · scale + bias`. Material evaluation weighs reflected light with it, and the diffuse terms take
/// what it leaves.
///
/// It is Brian Karis's fit of the split-sum environment BRDF, based on Dimitar Lazarov's work. Epic permits use
/// without attribution: https://www.unrealengine.com/en-US/blog/physically-based-shading-on-mobile
pub(crate) const ENVIRONMENT_BRDF_SOURCE: &str = r#"
environment_brdf: fn (cosine: f16, roughness: f16) -> vec2f16 {
	let c0: vec4f16 = vec4f16(0.0 - 1.0, 0.0 - 0.0275, 0.0 - 0.572, 0.022);
	let c1: vec4f16 = vec4f16(1.0, 0.0425, 1.04, 0.0 - 0.04);
	let r: vec4f16 = roughness * c0 + c1;
	let a004: f16 = min(r.x * r.x, pow(f16(2.0), (f16(0.0) - f16(9.28)) * cosine)) * r.x + r.y;
	return vec2f16(0.0 - 1.04, 1.04) * a004 + vec2f16(r.z, r.w);
}
"#;

/// Returns the share of light arriving at `cosine` that a dielectric surface's specular lobe leaves to diffuse, one
/// minus its directional albedo with `F0` 0.04.
///
/// Diffuse light belongs to the dielectric layer, so metalness scales it apart from this. The fit overshoots one at
/// grazing angles on mirror-smooth surfaces, which the clamp absorbs.
pub(crate) const DIFFUSE_TRANSMISSION_SOURCE: &str = r#"
diffuse_transmission: fn (cosine: f16, roughness: f16) -> f16 {
	let brdf: vec2f16 = environment_brdf(cosine, roughness);
	return clamp(f16(1.0) - (f16(0.04) * brdf.x + brdf.y), f16(0.0), f16(1.0));
}
"#;

/// Returns the share of the environment's reflection a mirror direction `reflection` keeps above the geometric surface
/// whose normal is `geometric_normal`, `clamp(1 + 1.3·dot(R, Ng), 0, 1)²`.
///
/// Russell's horizon occlusion, "Horizon Occlusion for Normal Mapped Reflections" (Marmoset, 2015). A normal map can
/// tilt the shading normal so its mirror direction points toward or into the surface, where the environment can't be
/// seen; the share falls to zero once the direction is 0.77 below the surface's plane.
pub(crate) const HORIZON_OCCLUSION_SOURCE: &str = r#"
horizon_occlusion: fn (reflection: vec3f, geometric_normal: vec3f) -> f32 {
	let horizon: f32 = clamp(1.0 + 1.3 * dot(reflection, geometric_normal), 0.0, 1.0);
	return horizon * horizon;
}
"#;

/// Returns the share of a traced source's light that ambient occlusion leaves: `ambient_visibility /
/// source_visibility`, at most one.
///
/// Surfel GI, probe GI, and lightmaps trace rays, so their light already holds the occlusion those rays found, and
/// `source_visibility` is the share of them that reached the environment. Multiplying that light by ambient occlusion's visibility
/// would darken an occluder both saw twice. This is the rule the environment's visibility follows, the smaller of the
/// two estimates, applied to light that already carries one of them; it is this engine's own rule, not a published
/// one. See the lighting design note.
pub(crate) const TRACED_LIGHT_OCCLUSION_SOURCE: &str = r#"
traced_light_occlusion: fn (ambient_visibility: f32, source_visibility: f32) -> f32 {
	return min(ambient_visibility / max(source_visibility, 0.0001), 1.0);
}
"#;

/// Returns an arc cosine accurate to about 0.007 radians with one square root, Lagarde's fit as Intel's XeGTAO and
/// Unity's HDRP use it, for [`CONE_SPECULAR_OCCLUSION_SOURCE`]'s cone angles.
pub(crate) const FAST_ACOS_SOURCE: &str = r#"
fast_acos: fn (x: f32) -> f32 {
	let magnitude: f32 = abs(x);
	let result: f32 = (1.57079632679 - 0.156583 * magnitude) * sqrt(1.0 - magnitude);
	when x < 0.0 {
		true => {
			return 3.14159265359 - result;
		}
		false => {}
	}
	return result;
}
"#;

/// Returns the share of a reflection's lobe that the open directions around a pixel let through.
///
/// Jimenez, Wu, Pesce, and Jarabo's cone-cone specular occlusion, "Practical Realtime Strategies for Accurate Indirect
/// Occlusion" (2016), as Unity's HDRP writes it in `GetSpecularOcclusionFromBentAO`. The open directions form a cone
/// around `bent_normal` whose cosine `√(1 − visibility)` holds the cosine-weighted `visibility`; the lobe is a cone
/// around `reflection` with a cosine of `2^(−3.32193·α²)`, where `alpha` is the roughness squared. The share is the
/// cones' intersection, by a smoothstep fit of the solid angle two caps share, divided by the lobe's solid angle.
pub(crate) const CONE_SPECULAR_OCCLUSION_SOURCE: &str = r#"
cone_specular_occlusion: fn (bent_normal: vec3f, reflection: vec3f, visibility: f32, alpha: f32) -> f32 {
	let visibility_cos: f32 = sqrt(clamp(1.0 - visibility, 0.0, 1.0));
	let clamped_alpha: f32 = max(alpha, 0.01);
	let lobe_cos: f32 = pow(2.0, 0.0 - 3.32192809489 * clamped_alpha * clamped_alpha);
	let visibility_angle: f32 = fast_acos(visibility_cos);
	let lobe_angle: f32 = fast_acos(lobe_cos);
	let separation: f32 = fast_acos(clamp(dot(bent_normal, reflection), -1.0, 1.0));
	let difference: f32 = abs(visibility_angle - lobe_angle);
	// The cap of the smaller cone, which is all the two can share.
	let smaller_cap: f32 = 6.28318530718 * (1.0 - max(visibility_cos, lobe_cos));
	let shared: f32 = 0.0;
	when separation <= difference {
		true => {
			shared = smaller_cap;
		}
		false => {
			when separation < visibility_angle + lobe_angle {
				true => {
					let overlap: f32 = 1.0 - clamp((separation - difference) / max(visibility_angle + lobe_angle - difference, 0.0001), 0.0, 1.0);
					shared = smoothstep(0.0, 1.0, overlap) * smaller_cap;
				}
				false => {}
			}
		}
	}
	return clamp(shared / (6.28318530718 * (1.0 - lobe_cos)), 0.0, 1.0);
}
"#;

/// Returns the share of a reflection's lobe that the open directions around a pixel let through, from how open they
/// are alone: Lagarde and de Rousiers' fit, "Moving Frostbite to Physically Based Rendering" (2014), as Unity's HDRP
/// writes it in `GetSpecularOcclusionFromAmbientOcclusion`. `visibility` is the cosine-weighted share of the hemisphere
/// left open and `alpha` the roughness squared. Material evaluation uses it where the lobe is too wide for
/// [`CONE_SPECULAR_OCCLUSION_SOURCE`]'s direction to matter.
pub(crate) const LAGARDE_SPECULAR_OCCLUSION_SOURCE: &str = r#"
lagarde_specular_occlusion: fn (NdotV: f32, visibility: f32, alpha: f32) -> f32 {
	return clamp(pow(NdotV + visibility, exp2(-16.0 * alpha - 1.0)) - 1.0 + visibility, 0.0, 1.0);
}
"#;

/// Returns Christensen and Burley's per-channel profile scale `d = ℓ / s` for the mean free path `radius`, in meters,
/// and the multiple-scattering `albedo`, with their searchlight fit `s = 1.85 − A + 7·|A − 0.8|³`.
///
/// "Approximate Reflectance Profiles for Efficient Subsurface Scattering", Christensen and Burley, 2015.
pub(crate) const BURLEY_DISTANCE_SOURCE: &str = r#"
burley_distance: fn (radius: vec3f16, albedo: vec3f16) -> vec3f16 {
	let offset: vec3f16 = albedo - vec3f16(0.8, 0.8, 0.8);
	let magnitude: vec3f16 = vec3f16(abs(offset.x), abs(offset.y), abs(offset.z));
	let shape: vec3f16 = vec3f16(1.85, 1.85, 1.85) - albedo + f16(7.0) * magnitude * magnitude * magnitude;
	return radius / shape;
}
"#;

/// Returns the share of light per channel that crosses `thickness` meters of a material whose profile scale is
/// `distance`, `¼·e^(−t/d) + ¾·e^(−t/(3d))`, the transmittance of Christensen and Burley's profile that Golubev's
/// "Efficient Screen-Space Subsurface Scattering" (2018) uses for thin geometry.
pub(crate) const BURLEY_TRANSMITTANCE_SOURCE: &str = r#"
burley_transmittance: fn (thickness: f16, distance: vec3f16) -> vec3f16 {
	let t: vec3f = vec3f(f32(thickness), f32(thickness), f32(thickness))
		/ max(vec3f(distance), vec3f(0.000001, 0.000001, 0.000001));
	return vec3f16(
		0.25 * exp(0.0 - t.x) + 0.75 * exp(0.0 - t.x / 3.0),
		0.25 * exp(0.0 - t.y) + 0.75 * exp(0.0 - t.y / 3.0),
		0.25 * exp(0.0 - t.z) + 0.75 * exp(0.0 - t.z / 3.0)
	);
}
"#;

/// Returns the cosine-weighted average over the hemisphere of a dielectric GGX lobe's directional albedo, `E_avg`.
///
/// Direct diffuse light divides by `1 - E_avg`, so a surface lit evenly from every direction diffuses exactly the share
/// [`DIFFUSE_TRANSMISSION_SOURCE`] leaves toward the viewer. The quadratic fits the average of
/// [`ENVIRONMENT_BRDF_SOURCE`], integrated numerically, within 0.004 for every roughness.
pub(crate) const AVERAGE_SPECULAR_ALBEDO_SOURCE: &str = r#"
average_specular_albedo: fn (roughness: f16) -> f16 {
	return f16(0.0939) + roughness * (f16(0.0146) * roughness - f16(0.0962));
}
"#;

/// Returns the Trowbridge-Reitz (GGX) distribution toward `half_vector` for the lobe width `alpha`, roughness squared,
/// which lights the direct specular lobe.
///
/// It follows Filament: `1 - (n·h)²` is written as `|n × h|²`, which doesn't cancel near the peak, and it runs in f32,
/// because a smooth lobe peaks far past the half-float range. See "Smooth highlights stay finite" in the lighting design
/// note.
pub(crate) const TROWBRIDGE_REITZ_SOURCE: &str = r#"
trowbridge_reitz: fn (normal: vec3f, half_vector: vec3f, alpha: f32) -> f32 {
	let normal_cross_half: vec3f = cross(normal, half_vector);
	let alpha_n_dot_h: f32 = max(dot(normal, half_vector), 0.0) * alpha;
	let root: f32 = alpha / (dot(normal_cross_half, normal_cross_half) + alpha_n_dot_h * alpha_n_dot_h);
	return root * root * 0.31830988618;
}
"#;

/// Returns the direct specular response of the Cook-Torrance BRDF to one light from direction `L`, which multiplies
/// the light's irradiance. Material evaluation's sun and local light loops share it, so both lobes stay one formula.
///
/// Schlick's Fresnel is written as `F0 (1 - f) + f`, so `1 - F0` is not kept live through the light loops.
pub(crate) const DIRECT_SPECULAR_SOURCE: &str = r#"
direct_specular: fn (
	normal: vec3f16,
	V: vec3f16,
	L: vec3f16,
	NdotV: f16,
	NdotL: f16,
	F0: vec3f16,
	lobe_alpha: f32,
	geometry_k: f16,
	geometry_view: f16
) -> vec3f {
	let H: vec3f16 = normalize(V + L);
	let fresnel_base: f16 = clamp(f16(1.0) - max(dot(H, V), f16(0.0)), f16(0.0), f16(1.0));
	let fresnel_squared: f16 = fresnel_base * fresnel_base;
	let fresnel_factor: f16 = fresnel_squared * fresnel_squared * fresnel_base;
	let F: vec3f16 = F0 * (f16(1.0) - fresnel_factor) + vec3f16(fresnel_factor, fresnel_factor, fresnel_factor);
	let NDF: f32 = trowbridge_reitz(vec3f(normal), vec3f(H), lobe_alpha);
	let geometry_light: f16 = NdotL / (NdotL * (1.0 - geometry_k) + geometry_k);
	return vec3f(F) * (NDF * f32(geometry_view * geometry_light) / (4.0 * f32(NdotV) * f32(NdotL) + 0.000001));
}
"#;

/// Resolves the first shadowed sun's visibility for a blended surface, which lies in front of the depth the sun
/// visibility pass resolved, so the transparent phase filters that sun's cascades itself, with that pass's filter.
///
/// It runs right after the surface is rebuilt and before the material body, as the sun visibility pass resolves its
/// first sun outside its loop over suns. It reads only the rebuilt position, its derivatives, and the geometric
/// normal, so the filter's registers compete with neither the material's outputs nor the BRDF terms, and only the one
/// `first_sun_visibility` stays live through the body and into the light loop. A pixel the sun doesn't reach pays for
/// a resolve it doesn't use, which the search settles in four gathers where nothing shadows it.
pub(crate) const MATERIAL_EVALUATION_BLENDED_SUN_SOURCE: &str = r#"
material_evaluation_blended_sun: fn () -> void {
	let first_sun_visibility: f16 = 1.0;
	when transparent {
		true => {
			first_sun_visibility = f16(resolve_blended_sun_shadow(
				scene, directional_shadows, 0,
				world_space_vertex_position, perspective_w,
				position_derivative_x, position_derivative_y, geometric_normal
			));
		}
		false => {}
	}
}
"#;

pub(crate) const MATERIAL_EVALUATION_UV_SOURCE: &str = r#"
material_evaluation_uv: fn () -> void {
	// Runtime UVs use half-float storage and are expanded only for materials that sample them. Non-deformed meshlets
	// already loaded `encoded_uv0..2` from `meshlet_vertices`; only deformed instances read `scene.vertex_uvs`.
	when !use_local_vertices {
		true => {
			encoded_uv0 = scene.vertex_uvs[triangle_vertex_indices[0]];
			encoded_uv1 = scene.vertex_uvs[triangle_vertex_indices[1]];
			encoded_uv2 = scene.vertex_uvs[triangle_vertex_indices[2]];
		}
		false => {}
	}
	let vertex_uv0: vec2f = decode_f16_vec2(encoded_uv0);
	let uv_edge1: vec2f = decode_f16_vec2(encoded_uv1) - vertex_uv0;
	let uv_edge2: vec2f = decode_f16_vec2(encoded_uv2) - vertex_uv0;
	let vertex_uv: vec2f = vertex_uv0 + barycentric.x * uv_edge1 + barycentric.y * uv_edge2;
	// A jittered frame scales the differences down to read one texture level finer. The tangent frame only reads
	// their directions, which the scale keeps.
	let texture_footprint: f32 = scene.frame.texture_footprint;
	let uv_derivative_x: vec2f = (barycentric_dx.x * uv_edge1 + barycentric_dx.y * uv_edge2) * texture_footprint;
	let uv_derivative_y: vec2f = (barycentric_dy.x * uv_edge1 + barycentric_dy.y * uv_edge2) * texture_footprint;
}
"#;

pub(crate) const MATERIAL_EVALUATION_TANGENT_SOURCE: &str = r#"
material_evaluation_tangent: fn () -> void {
	// T and B are normalized, so only the sign of the UV mapping's determinant matters. Taking the sign instead of
	// dividing by it keeps a mapping without area, such as a strip whose UVs lie on a line, from turning the frame into
	// NaN; the floor under the lengths does the same for a mapping whose UVs do not change at all.
	let uv_determinant: f32 = uv_derivative_x.x * uv_derivative_y.y - uv_derivative_y.x * uv_derivative_x.y;
	let tangent_sign: f32 = step(0.0, uv_determinant) * 2.0 - 1.0;
	let tangent_direction: vec3f = tangent_sign
		* (uv_derivative_y.y * position_derivative_x - uv_derivative_x.y * position_derivative_y);
	let bitangent_direction: vec3f = tangent_sign
		* ((0.0 - uv_derivative_y.x) * position_derivative_x + uv_derivative_x.x * position_derivative_y);
	let length_squared_floor: f32 = 0.000000000000000000000000000001;
	// The UV directions lie in the triangle's plane, which tilts away from an interpolated normal on curved surfaces.
	// Projecting the tangent onto the normal's plane keeps the frame orthonormal, as tangent-space normal maps assume.
	let tangent_in_plane: vec3f = tangent_direction - N * dot(N, tangent_direction);
	let tangent: vec3f = tangent_in_plane
		* inversesqrt(max(dot(tangent_in_plane, tangent_in_plane), length_squared_floor));
	// glTF and MikkTSpace bake normal maps with green pointing up the image, toward decreasing v, so the bitangent is
	// the normal crossed with the tangent, turned away from the direction v increases in.
	let normal_cross_tangent: vec3f = cross(N, tangent);
	let bitangent_sign: f32 = 1.0 - step(0.0, dot(normal_cross_tangent, bitangent_direction)) * 2.0;
	// The frame only rotates the half-precision material normal, so it is kept at half precision too.
	let T: vec3f16 = vec3f16(tangent);
	let B: vec3f16 = vec3f16(normal_cross_tangent * bitangent_sign);
}
"#;

pub(crate) const MATERIAL_EVALUATION_DEFAULTS_SOURCE: &str = r#"
material_evaluation_defaults: fn () -> void {
	// Material inputs are normalized or artist-bounded values. Keep them compact until lighting needs f32 range.
	let albedo: vec4f16 = vec4f16(1.0, 0.0, 0.0, 1.0);
	let normal: vec3f16 = vec3f16(0.0, 0.0, 1.0);
	let metalness: f16 = 0.0;
	let roughness: f16 = 0.5;
	let occlusion: f16 = 1.0;
	let emission: vec3f = vec3f(0.0, 0.0, 0.0);
	let transmission: vec3f = vec3f(0.0, 0.0, 0.0);
	let translucency: vec3f16 = vec3f16(0.0, 0.0, 0.0);
	// Below zero, the material sets no `subsurface_radius` or `thickness`: it doesn't scatter, or passes no light
	// through its thickness.
	let subsurface_radius: vec3f16 = vec3f16(-1.0, -1.0, -1.0);
	let subsurface_thickness: f16 = -1.0;
}
"#;

pub(crate) const MATERIAL_EVALUATION_TANGENT_NORMAL_SOURCE: &str = r#"
material_evaluation_normal: fn () -> void {
	normal = vec3f16(normalize(f32(normal.x) * vec3f(T) + f32(normal.y) * vec3f(B) + f32(normal.z) * vec3f(base_normal)));
}
"#;

pub(crate) const MATERIAL_EVALUATION_GEOMETRY_NORMAL_SOURCE: &str = r#"
material_evaluation_normal: fn () -> void {
	normal = base_normal;
}
"#;

pub(crate) const IES_PROFILE_UV_SOURCE: &str = r#"
// Converts a light-to-surface ray into the full Type C IES texture domain.
// The orientation-packed C0 tangent defines the horizontal zero plane without a world-axis singularity.
ies_profile_uv: fn (
	emission_direction: vec3f,
	axis: vec3f,
	encoded_c0_tangent: vec2u16
) -> vec2f {
	let axial: f32 = clamp(dot(axis, emission_direction), 0.0 - 1.0, 1.0);
	let polar_radians: f32 = atan2(sqrt(max(1.0 - axial * axial, 0.0)), axial);
	let decoded_c0_tangent: vec3f = decode_octahedral_normal(encoded_c0_tangent);
	// Packing can introduce a small axial component, so restore the orthonormal IES frame before sampling.
	let c0_tangent: vec3f = normalize(decoded_c0_tangent - axis * dot(axis, decoded_c0_tangent));
	let c90_tangent: vec3f = cross(axis, c0_tangent);
	let horizontal_radians: f32 = atan2(
		dot(emission_direction, c90_tangent),
		dot(emission_direction, c0_tangent)
	);
	return vec2f(
		fract(horizontal_radians * 0.15915494309189535 + 1.0),
		polar_radians * 0.3183098861837907
	);
}
"#;

pub(crate) const IES_PROFILE_SAMPLE_SOURCE: &str = r#"
sample_ies_profile: fn (
	scene: Scene,
	profile_index: u32,
	emission_direction: vec3f,
	axis: vec3f,
	encoded_c0_tangent: vec2u16
) -> f32 {
	let uv: vec2f = ies_profile_uv(emission_direction, axis, encoded_c0_tangent);
	return max(
		sample_texture_2d_array_grad(scene.ies_profiles, profile_index, uv, vec2f(0.0, 0.0), vec2f(0.0, 0.0)).x,
		0.0
	);
}
"#;

/// Resolves what the lighting suffix reads of the surface beyond the material's outputs, from the triangle and the
/// material alone: a lit instance's lightmap light, the albedo the diffuse light is weighted by, and the translucency
/// a `thickness` sets. It also writes a subsurface pixel's shape and albedo images. The monolithic evaluation shaders
/// run it right before the suffix, and the deferred surface shaders before they write the G-buffer, so both modes
/// light the same values.
pub(crate) const MATERIAL_EVALUATION_SURFACE_RESOLVE_SOURCE: &str = r#"
material_evaluation_surface_resolve: fn () -> void {
	// Below zero in alpha, no lightmap lights the pixel. Every `lightmap_*` statement is stripped when `baked_gi` is off.
	let lightmap_enabled: bool = push_constant.indirect_diffuse == 3;
	let lightmap_light: vec4f = vec4f(0.0, 0.0, 0.0, 0.0 - 1.0);
	when !transparent {
		true => {
			when lightmap_enabled {
				true => {
					// Lightmaps light the instances they give a rectangle; the rest take the environment's light alone. The
					// branch samples `lightmaps`, so a project without lightmaps drops it.
					let lightmap_slot: u32 = (mesh_instance.level >> 26) & 31;
					when lightmap_slot != 0 {
						true => {
							let lightmap_vertex_indices: u32[3] = triangle_vertex_indices;
							when use_local_vertices {
								true => {
									lightmap_vertex_indices = compute_vertex_indices(scene, mesh_instance, meshlet, triangle_corner_base);
								}
								false => {}
							}
							// UNORM16 lightmap UVs, interpolated like the texture coordinates, then placed in the instance's rectangle.
							let lightmap_scale: f32 = 1.0 / 65535.0;
							let lightmap_encoded0: vec2u16 = scene.vertex_lightmap_uvs[lightmap_vertex_indices[0]];
							let lightmap_encoded1: vec2u16 = scene.vertex_lightmap_uvs[lightmap_vertex_indices[1]];
							let lightmap_encoded2: vec2u16 = scene.vertex_lightmap_uvs[lightmap_vertex_indices[2]];
							let lightmap_uv0: vec2f = vec2f(f32(u32(lightmap_encoded0.x)), f32(u32(lightmap_encoded0.y))) * lightmap_scale;
							let lightmap_uv1: vec2f = vec2f(f32(u32(lightmap_encoded1.x)), f32(u32(lightmap_encoded1.y))) * lightmap_scale;
							let lightmap_uv2: vec2f = vec2f(f32(u32(lightmap_encoded2.x)), f32(u32(lightmap_encoded2.y))) * lightmap_scale;
							let lightmap_uv: vec2f = lightmap_uv0 + barycentric.x * (lightmap_uv1 - lightmap_uv0)
								+ barycentric.y * (lightmap_uv2 - lightmap_uv0);
							// The instance's rectangle, as 0.16 fixed-point scale and offset fractions of the lightmap.
							let rectangle_scale: f32 = 1.0 / 65536.0;
							let lightmap_texel_uv: vec2f = vec2f(
								lightmap_uv.x * f32(mesh_instance.surface.x & 65535) + f32(mesh_instance.surface.y & 65535),
								lightmap_uv.y * f32(mesh_instance.surface.x >> 16) + f32(mesh_instance.surface.y >> 16)
							) * rectangle_scale;
							// The lightmap has one level, so zero derivatives read it.
							let lightmap_texel: vec4f = sample_texture_2d_array_grad(
								scene.lightmaps, lightmap_slot - 1, lightmap_texel_uv, vec2f(0.0, 0.0), vec2f(0.0, 0.0)
							);
							// The bake stored irradiance over π in nits, not pre-exposed, holding the environment's light its paths
							// reached, and in alpha the share of the paths that reached the environment.
							lightmap_light = vec4f(lightmap_texel.x, lightmap_texel.y, lightmap_texel.z, clamp(lightmap_texel.w, 0.0, 1.0));
						}
						false => {}
					}
				}
				false => {}
			}
		}
		false => {}
	}
	let albedo_rgb: vec3f16 = vec3f16(albedo.x, albedo.y, albedo.z);
	// Whether this pixel's diffuse light scatters; a transparent subsurface material doesn't.
	let subsurface_scatters: bool = !transparent && subsurface_radius.x >= f16(0.0);
	let diffuse_albedo_rgb: vec3f16 = albedo_rgb;
	when subsurface_scatters {
		true => {
			diffuse_albedo_rgb = vec3f16(sqrt(albedo_rgb.x), sqrt(albedo_rgb.y), sqrt(albedo_rgb.z));
		}
		false => {}
	}
	// Light on the far side of a subsurface material crosses its thickness, losing what the scattering profile
	// carries elsewhere, and enters weighted like the near side's light. A transparent subsurface material doesn't
	// scatter, so the share it passes is the full albedo's.
	when subsurface_thickness >= f16(0.0) {
		true => {
			translucency = diffuse_albedo_rgb
				* burley_transmittance(subsurface_thickness, burley_distance(subsurface_radius, albedo_rgb));
		}
		false => {}
	}
	// A subsurface pixel leaves what the subsurface pass needs to shape its spread and color the result. Every other
	// opaque pixel marks itself as not scattering when a frame has subsurface materials; when none are active, the
	// subsurface pass does not run and these 62 MB/frame storage writes are skipped.
	when push_constant.subsurface_active {
		true => {
			when subsurface_scatters {
				true => {
					let subsurface_distance: vec3f16 = burley_distance(subsurface_radius, albedo_rgb);
					write(
						material_evaluation.subsurface_shape,
						pixel_coordinates,
						vec4f(f32(subsurface_distance.x), f32(subsurface_distance.y), f32(subsurface_distance.z), 0.0)
					);
					write(
						material_evaluation.subsurface_albedo,
						pixel_coordinates,
						vec4f(f32(diffuse_albedo_rgb.x), f32(diffuse_albedo_rgb.y), f32(diffuse_albedo_rgb.z), 1.0)
					);
				}
				false => {
					when !transparent {
						true => {
							write(material_evaluation.subsurface_albedo, pixel_coordinates, vec4f(0.0, 0.0, 0.0, 0.0));
						}
						false => {}
					}
				}
			}
		}
		false => {}
	}
}
"#;

pub(crate) const MATERIAL_EVALUATION_SUFFIX_DIRECT_SOURCE: &str = r#"
material_evaluation_suffix_direct: fn () -> void {
	// The fraction of the hemisphere around the normal that nearby geometry leaves open to the environment. Ambient
	// occlusion and the indirect diffuse source each estimate it for opaque surfaces, so a transparent surface has neither, and
	// either may be off.
	let environment_visibility: f32 = 1.0;
	// The indirect diffuse source's light: what SSGI's rays hit, already weighted by the fraction of rays that hit, or
	// everything surfel GI's rays reached, the environment included.
	let screen_space_irradiance: vec3f = vec3f(0.0, 0.0, 0.0);
	// Whether the pixel adds the environment's diffuse light itself, which surfel GI's light already holds.
	let adds_environment_diffuse: bool = true;
	when !transparent {
		true => {
			when lightmap_enabled {
				true => {
					// A lit instance's lightmap light, which the surface resolve read, replaces the environment's diffuse light.
					// Its alpha is the share of the texel's paths that reached the environment, which occludes its reflections as
					// the rays' hit fraction does for the other sources, or below zero where no lightmap lights the pixel.
					when lightmap_light.w >= 0.0 {
						true => {
							screen_space_irradiance = vec3f(lightmap_light.x, lightmap_light.y, lightmap_light.z);
							adds_environment_diffuse = false;
							environment_visibility = lightmap_light.w;
						}
						false => {}
					}
				}
				false => {}
			}
			when push_constant.indirect_diffuse != 0 && push_constant.indirect_diffuse != 3 {
				true => {
					// SSGI and surfel GI both store their light in view space at half resolution. The pixel's own surface picks
					// the history texels that lie on it. Alpha is the fraction of rays that hit, so the rest reach the
					// environment.
					// The surface in view space, made here so neither stays live through the material body.
					let view_space_surface_position: vec3f = scene.views.views[push_constant.camera_view].view * vec4f(
						world_space_vertex_position.x,
						world_space_vertex_position.y,
						world_space_vertex_position.z,
						1.0
					);
					// Surfel GI's ray-traced light is tested against the triangle's plane, with the nearest-depth fallback for
					// a surface thinner than a history texel; SSGI's against the shading normal.
					let surfel_gi: bool = push_constant.indirect_diffuse == 2;
					let reconstruction_normal: vec3f = vec3f(base_normal);
					when surfel_gi {
						true => {
							reconstruction_normal = geometric_normal;
						}
						false => {}
					}
					let view_space_normal: vec3f = scene.views.views[push_constant.camera_view].view * vec4f(
						reconstruction_normal.x,
						reconstruction_normal.y,
						reconstruction_normal.z,
						0.0
					);
					let screen_space_indirect: vec4f = sample_screen_space_indirect_diffuse(
						material_evaluation,
						pixel_coordinates, image_extent, view_space_surface_position, view_space_normal, surfel_gi
					);
					// Both sources carry pre-exposed light through half-float images. Undo that scale before combining it
					// with physical lighting, so the final exposure below applies exactly once.
					screen_space_irradiance = vec3f(screen_space_indirect.x, screen_space_indirect.y, screen_space_indirect.z)
						/ material_evaluation.lighting_data.exposure;
					// Filter rounding can push the hit fraction past one. The clamp keeps the base of the specular fit's pow nonnegative.
					environment_visibility = clamp(1.0 - screen_space_indirect.w, 0.0, 1.0);
				}
				false => {}
			}
			// The value 2 means surfel GI lit the frame, and its rays gathered the environment's light where they missed.
			when push_constant.indirect_diffuse == 2 {
				true => {
					adds_environment_diffuse = false;
				}
				false => {}
			}
			when push_constant.ambient_occlusion != 0 {
				true => {
					let ambient_visibility: f32 = fetch(material_evaluation.ao, pixel_coordinates).x;
					// Surfel, probe, and lightmap light already holds the occlusion their rays found, and `environment_visibility`
					// is still the share of them that reached the environment, so ambient occlusion adds only what it finds beyond that.
					when push_constant.indirect_diffuse == 2 || !adds_environment_diffuse {
						true => {
							screen_space_irradiance = screen_space_irradiance
								* traced_light_occlusion(ambient_visibility, environment_visibility);
						}
						false => {}
					}
					// Both passes estimate the same visibility, so multiplying them would darken an occluder they both see
					// twice. The smaller one keeps an occluder that only one of them resolves, such as a crease below SSGI's
					// half resolution.
					environment_visibility = min(environment_visibility, ambient_visibility);
				}
				false => {}
			}
		}
		false => {}
	}
	// Environment maps store arbitrary units; the intensity calibrates them to the lux their Environment requests.
	// Skip the irradiance cubemap fetch on near-black albedo surfaces (e.g. water) and pure metals unless translucent.
	let indirect_diffuse_radiance: vec3f = screen_space_irradiance;
	let has_diffuse_response: bool = max(f32(albedo.x), max(f32(albedo.y), f32(albedo.z))) * (1.0 - f32(metalness)) > 0.0001
		|| max(f32(translucency.x), max(f32(translucency.y), f32(translucency.z))) > 0.0;
	when adds_environment_diffuse && has_diffuse_response {
		true => {
			indirect_diffuse_radiance = indirect_diffuse_radiance
				+ sample_environment_irradiance(material_evaluation, vec3f(normal)) * (material_evaluation.lighting_data.environment_intensity * environment_visibility);
		}
		false => {}
	}
	// The irradiance debug view sums every light's irradiance onto the indirect one; nothing else reads the sum, so a
	// bake without debug views drops it with the gated additions below.
	let total_irradiance: vec3f = indirect_diffuse_radiance;
	// The BRDF constants come after the screen-space reads above, so they are not live while those fetches wait.
	// Preserve compact material values and normalized vectors through the BRDF.
	// Positions, shadow projections, HDR radiance, and accumulation remain f32.
	let one_minus_metalness: f16 = f16(1.0) - metalness;
	let F0: vec3f16 = vec3f16(0.04, 0.04, 0.04) * one_minus_metalness + albedo_rgb * metalness;
	let NdotV: f16 = max(dot(normal, V_material), f16(0.0));
	let roughness_alpha: f16 = roughness * roughness;
	// The α lights see, at least Filament's single-precision floor of 0.045², so a mirror-smooth lobe, such as calm
	// water's, peaks at a finite value. See `trowbridge_reitz`.
	let light_lobe_alpha: f32 = max(f32(roughness) * f32(roughness), 0.002025);
	let adjusted_roughness: f16 = roughness + 1.0;
	let geometry_k: f16 = adjusted_roughness * adjusted_roughness / 8.0;
	// These terms depend only on the shaded pixel. Evaluate them once instead of once per light.
	let geometry_view: f16 = NdotV / (NdotV * (1.0 - geometry_k) + geometry_k);
	// Diffuse light takes the share the specular lobe leaves on the way out toward the viewer, and indirect light, which
	// arrives from the whole hemisphere, the average share on the way in. See the lighting design note.
	// A subsurface material weights its diffuse light by the square root of its albedo where the light enters, and the
	// subsurface pass applies the other square root where the light leaves, after spreading it. Both halves keep the
	// albedo's detail while the light bleeds. See the subsurface scattering design note.
	//
	// The view direction's split-sum fit serves three terms: the diffuse share toward the viewer, here and for the far
	// side's light, and the reflectance after the trace. It is fitted once and kept through the light loop, two halves,
	// instead of being fitted again for each.
	let view_brdf: vec2f16 = environment_brdf(NdotV, roughness);
	let view_diffuse_transmission: f16 = clamp(f16(1.0) - (f16(0.04) * view_brdf.x + view_brdf.y), f16(0.0), f16(1.0));
	let indirect_diffuse_albedo: vec3f16 = one_minus_metalness * view_diffuse_transmission * diffuse_albedo_rgb;
	// Every factor of the direct diffuse weight except the share each light's angle leaves. Folding them here keeps
	// the albedo, metalness, and view terms out of the light loop: of the shader's regions, the loop slows down the most
	// for every value held live across it (2026-10-05).
	let direct_diffuse_normalization: f16 = f16(1.0) / (f16(3.14159265359) * (f16(1.0) - average_specular_albedo(roughness)));
	let direct_diffuse_albedo: vec3f16 = indirect_diffuse_albedo * direct_diffuse_normalization;
	// Indirect diffuse light and emission seed the diffuse sum, so neither they nor the material terms that weight them
	// stay live through the loop. Material occlusion, like baked AO, applies to indirect light only. Direct light has
	// its own shadows.
	let diffuse: vec3f = vec3f(indirect_diffuse_albedo) * indirect_diffuse_radiance * f32(occlusion) + emission;
	// A translucent surface is a thin sheet: `translucency` is the share of the light entering one face that leaves
	// the other, as the albedo is the share that leaves the face it entered. Light on the far side of the surface
	// therefore takes the diffuse weights with that share in place of the albedo. See the lighting design note.
	// A material that is not translucent drops every statement that reads these locals.
	let indirect_translucency: vec3f16 = one_minus_metalness * view_diffuse_transmission * translucency;
	let direct_translucency: vec3f16 = indirect_translucency * direct_diffuse_normalization;
	// Where the surface passes no light, such as a stem in a leaf atlas, far-side lights are skipped before their
	// shadows are filtered.
	let passes_light: bool = max(max(translucency.x, translucency.y), translucency.z) > 0.0;
	// The environment lights the far side too, even where surfel GI or a lightmap holds its light for the near side:
	// they, like screen-space and ray-traced light, gather the near side only, so they add nothing here.
	when passes_light {
		true => {
			diffuse = diffuse + vec3f(indirect_translucency)
				* sample_environment_irradiance(material_evaluation, vec3f(0.0, 0.0, 0.0) - vec3f(normal))
				* (material_evaluation.lighting_data.environment_intensity * environment_visibility * f32(occlusion));
		}
		false => {}
	}
	let specular: vec3f = vec3f(0.0, 0.0, 0.0);
	// The light table lists its directional lights first. Every pixel visits all of them, so this loop is uniform
	// across the dispatch and reads no cluster: a scene lit only by suns never runs the cluster lookup below.
	let directional_light_count: u32 = material_evaluation.lighting_data.directional_light_count;
	// The sun visibility pass resolved every sun's shadow map and contact shadows for every opaque pixel, sun slot `s`
	// in channel `s`, so the pixel's texel is read once for all of its suns.
	let suns_visibility: vec4f = vec4f(1.0, 1.0, 1.0, 1.0);
	when !transparent && directional_light_count != 0 {
		true => {
			suns_visibility = fetch(material_evaluation.sun_visibility, pixel_coordinates);
		}
		false => {}
	}
	for (let light_index: u32 = 0; light_index < directional_light_count; light_index = light_index + 1) {
		// A sun keeps the direction its light travels in `position`.
		let L: vec3f = vec3f(0.0, 0.0, 0.0) - material_evaluation.lighting_data.lights[light_index].position;
		// The light's blinds weigh it by how straight the camera looks toward it: the cosine between the view ray, -V,
		// and L. Blinds of zero leave it whole. See the lighting reference's blinds.
		let blinds_weight: f32 = 1.0;
		let blinds: u32 = u32(material_evaluation.lighting_data.lights[light_index].blinds);
		when blinds != 0 {
			true => {
				blinds_weight = 1.0 - f32(blinds) * (1.0 - max(0.0 - dot(V, L), 0.0)) / 255.0;
				when blinds_weight <= 0.0 {
					true => {
						continue;
					}
					false => {}
				}
			}
			false => {}
		}

		let L_material: vec3f16 = vec3f16(L);
		// The cosine of the light on the side of the surface it lights. A negative cosine puts the light on the far
		// side, where it lights only a surface that passes light.
		let light_cosine: f16 = dot(normal, L_material);
		let NdotL: f16 = max(light_cosine, f16(0.0));
		when passes_light && light_cosine < 0.0 {
			true => {
				NdotL = f16(0.0) - light_cosine;
			}
			false => {}
		}
		when NdotL <= 0.0 {
			true => {
				continue;
			}
			false => {}
		}

		let occlusion_factor: f16 = 1.0;
		let shadow_view0: u32 = material_evaluation.lighting_data.lights[light_index].shadow_views[0];
		when shadow_view0 != 0 {
			true => {
				when !transparent {
					true => {
						let sun_slot: u32 = material_evaluation.lighting_data.lights[light_index].shadow_layer;
						let sun_visibility_value: f32 = suns_visibility.x;
						when sun_slot == 1 {
							true => {
								sun_visibility_value = suns_visibility.y;
							}
							false => when sun_slot == 2 {
								true => {
									sun_visibility_value = suns_visibility.z;
								}
								false => when sun_slot == 3 {
									true => {
										sun_visibility_value = suns_visibility.w;
									}
									false => {}
								}
							}
						}
						occlusion_factor = f16(sun_visibility_value);
					}
					false => {
						// The first shadowed sun's visibility was resolved before the material body.
						occlusion_factor = first_sun_visibility;
						// The bake removes this block from a project that shadows one sun, so its shaders hold one resolve.
						when directional_shadows.sun_parameters.later_suns != 0 {
							true => {
								let sun_slot: u32 = material_evaluation.lighting_data.lights[light_index].shadow_layer;
								when sun_slot != 0 {
									true => {
										occlusion_factor = f16(resolve_blended_sun_shadow(
											scene, directional_shadows, sun_slot,
											world_space_vertex_position, perspective_w,
											position_derivative_x, position_derivative_y, geometric_normal
										));
									}
									false => {}
								}
							}
							false => {}
						}
					}
				}
				when occlusion_factor == 0.0 {
					true => {
						continue;
					}
					false => {}
				}
			}
			false => {}
		}
		let attenuation: f32 = blinds_weight;

		// Light that crossed the surface left its specular share on the far face, so it adds diffuse light only.
		when passes_light && light_cosine < 0.0 {
			true => {
				diffuse = diffuse + vec3f(direct_translucency * diffuse_transmission(NdotL, roughness))
					* material_evaluation.lighting_data.lights[light_index].color
					* (attenuation * f32(NdotL * occlusion_factor));
				continue;
			}
			false => {}
		}

		let local_specular: vec3f = direct_specular(
			normal, V_material, L_material, NdotV, NdotL, F0, light_lobe_alpha, geometry_k, geometry_view
		);
		let local_diffuse: vec3f16 = direct_diffuse_albedo * diffuse_transmission(NdotL, roughness);
		let light_color: vec3f = material_evaluation.lighting_data.lights[light_index].color;
		let irradiance: vec3f = light_color * (attenuation * f32(NdotL * occlusion_factor));
		diffuse = diffuse + vec3f(local_diffuse) * irradiance;
		specular = specular + local_specular * irradiance;
		// The irradiance view of `MATERIAL_DEBUG_VIEWS`.
		when push_constant.debug_view_irradiance {
			true => {
				total_irradiance = total_irradiance + irradiance;
			}
			false => {}
		}
	}
}
"#;

/// Returns the index of the light cluster that holds a pixel at view depth `perspective_w`: 16 columns, 8 rows, and 24
/// depth slices that grow exponentially with depth, the grid the light-cluster pass fills. Local lights and decals both
/// find their cluster masks through it.
pub(crate) const LIGHT_CLUSTER_OF_PIXEL_SOURCE: &str = r#"
light_cluster_of_pixel: fn (pixel: vec2u, extent: vec2u, perspective_w: f32, near: f32, depth_slice_scale: f32) -> u32 {
	let column: u32 = u32(min((f32(pixel.x) + 0.5) * 16.0 / f32(extent.x), 15.0));
	let row: u32 = u32(min((f32(pixel.y) + 0.5) * 8.0 / f32(extent.y), 7.0));
	let slice: u32 = u32(clamp(floor(log2(perspective_w / near) * depth_slice_scale), 0.0, 23.0));
	return (slice * 8 + row) * 16 + column;
}
"#;

/// Evaluates the clustered local lights (point and cone) affecting this pixel, accumulating into `diffuse`, `specular`,
/// and `total_irradiance`. Monolithic and transparent shaders inline this right after the sun loop; deferred mode moves
/// it into a separate additive lighting draw (`material-lighting-local.uber`) so zero-local-light scenes never pay its
/// register footprint.
pub(crate) const MATERIAL_EVALUATION_LOCAL_LIGHTS_SOURCE: &str = r#"
material_evaluation_local_lights: fn () -> void {
	let local_light_count: u32 = material_evaluation.lighting_data.light_count;
	let local_directional_light_count: u32 = material_evaluation.lighting_data.directional_light_count;
	// Local lights come after the suns. Visit only the ones the light-cluster pass bucketed into this pixel's cluster:
	// 16 columns, 8 rows, and 24 depth slices that grow exponentially with view depth. Each cluster stores one bit per
	// light-table entry, and never a sun's.
	when local_light_count > local_directional_light_count {
		true => {
			let cluster_mask_base: u32 = light_cluster_of_pixel(
				pixel_coordinates,
				image_extent,
				perspective_w,
				material_evaluation.light_cluster_parameters.near,
				material_evaluation.light_cluster_parameters.depth_slice_scale
			) * 32;
			let cluster_mask_word_count: u32 = (local_light_count + 31) >> 5;

			for (let mask_word: u32 = local_directional_light_count >> 5; mask_word < cluster_mask_word_count; mask_word = mask_word + 1) {
				// Each pass takes the lowest remaining light and clears its bit, so `continue` moves on to the next light.
				for (
					let light_bits: u32 = material_evaluation.light_cluster_masks.words[cluster_mask_base + mask_word];
					light_bits != 0;
					light_bits = light_bits & (light_bits - 1)
				) {
					let light_index: u32 = mask_word * 32 + find_lsb(light_bits);
					let light_type: u32 = material_evaluation.lighting_data.lights[light_index].type;
					let light_position: vec3f = material_evaluation.lighting_data.lights[light_index].position;
					let surface_to_light: vec3f = light_position - world_space_vertex_position;
					let distance_squared: f32 = dot(surface_to_light, surface_to_light);
					when distance_squared <= 0.0 {
						true => {
							continue;
						}
						false => {}
					}
					let L: vec3f = surface_to_light * inversesqrt(distance_squared);
					let attenuation: f32 = 1.0 / distance_squared;

					// The light's blinds weigh it by how straight the camera looks toward it: the cosine between the view ray, -V,
					// and L. Blinds of zero leave it whole. See the lighting reference's blinds.
					let blinds_weight: f32 = 1.0;
					let blinds: u32 = u32(material_evaluation.lighting_data.lights[light_index].blinds);
					when blinds != 0 {
						true => {
							blinds_weight = 1.0 - f32(blinds) * (1.0 - max(0.0 - dot(V, L), 0.0)) / 255.0;
							when blinds_weight <= 0.0 {
								true => {
									continue;
								}
								false => {}
							}
						}
						false => {}
					}

					let L_material: vec3f16 = vec3f16(L);
					// The cosine of the light on the side of the surface it lights. A negative cosine puts the light on the far
					// side, where it lights only a surface that passes light.
					let light_cosine: f16 = dot(normal, L_material);
					let NdotL: f16 = max(light_cosine, f16(0.0));
					when passes_light && light_cosine < 0.0 {
						true => {
							NdotL = f16(0.0) - light_cosine;
						}
						false => {}
					}
					when NdotL <= 0.0 {
						true => {
							continue;
						}
						false => {}
					}

					let occlusion_factor: f16 = 1.0;
					// The cheap factors come first: the cone's falloff, then the IES profile's one texel. Either can drop the
					// light, and then the shadow filter, which reads eight or sixteen texels, never runs.
					when light_type == 1 {
						true => {
							let cone_direction: vec3f16 = vec3f16(material_evaluation.lighting_data.lights[light_index].direction);
							let cone_cosine: f16 = dot(cone_direction, vec3f16(0.0, 0.0, 0.0) - L_material);
							let cone_factor: f16 = f16(cone_attenuation(
								f32(cone_cosine),
								material_evaluation.lighting_data.lights[light_index].cone_cosines.x,
								material_evaluation.lighting_data.lights[light_index].cone_cosines.y
							));
							when cone_factor <= 0.0 {
								true => {
									continue;
								}
								false => {}
							}
							attenuation = attenuation * f32(cone_factor);
						}
						false => {}
					}
					when material_evaluation.lighting_data.lights[light_index].ies_profile != 4294967295 {
						true => {
							let emission_direction: vec3f = vec3f(0.0, 0.0, 0.0) - L;
							let profile_axis: vec3f = material_evaluation.lighting_data.lights[light_index].direction;
							let intensity_factor: f32 = sample_ies_profile(
								scene,
								material_evaluation.lighting_data.lights[light_index].ies_profile,
								emission_direction,
								profile_axis,
								material_evaluation.lighting_data.lights[light_index].ies_c0_tangent
							);
							when intensity_factor <= 0.0 {
								true => {
									continue;
								}
								false => {}
							}
							attenuation = attenuation * intensity_factor;
						}
						false => {}
					}
					let shadow_view_index: u32 = material_evaluation.lighting_data.lights[light_index].shadow_views[0];
					when shadow_view_index != 0 {
						true => {
							let shadow_layer: u32 = material_evaluation.lighting_data.lights[light_index].shadow_layer;
							let shadow_size_class: u32 = material_evaluation.lighting_data.lights[light_index].shadow_size_class;
							when light_type == 0 {
								true => {
									// Size class `c` holds cube faces of `128 << c` texels per side; `shadow_layer` is the cube.
									occlusion_factor = f16(sample_point_shadow(
										scene,
										material_evaluation.point_shadow_maps[shadow_size_class],
										f32(128 << shadow_size_class),
										shadow_view_index,
										shadow_layer,
										world_space_vertex_position,
										light_position,
										position_derivative_x,
										position_derivative_y
									));
								}
								false => when light_type == 1 {
									true => {
										occlusion_factor = f16(sample_cone_shadow(
											scene,
											material_evaluation.cone_shadow_maps[shadow_size_class],
											shadow_view_index,
											shadow_layer,
											world_space_vertex_position,
											position_derivative_x,
											position_derivative_y
										));
									}
									false => {}
								}
							}
							when occlusion_factor == 0.0 {
								true => {
									continue;
								}
								false => {}
							}
						}
						false => {}
					}

					attenuation = attenuation * blinds_weight;

					// Light that crossed the surface left its specular share on the far face, so it adds diffuse light only.
					when passes_light && light_cosine < 0.0 {
						true => {
							diffuse = diffuse + vec3f(direct_translucency * diffuse_transmission(NdotL, roughness))
								* material_evaluation.lighting_data.lights[light_index].color
								* (attenuation * f32(NdotL * occlusion_factor));
							continue;
						}
						false => {}
					}

					let local_specular: vec3f = direct_specular(
						normal, V_material, L_material, NdotV, NdotL, F0, light_lobe_alpha, geometry_k, geometry_view
					);
					let local_diffuse: vec3f16 = direct_diffuse_albedo * diffuse_transmission(NdotL, roughness);
					let light_color: vec3f = material_evaluation.lighting_data.lights[light_index].color;
					let irradiance: vec3f = light_color * (attenuation * f32(NdotL * occlusion_factor));
					diffuse = diffuse + vec3f(local_diffuse) * irradiance;
					specular = specular + local_specular * irradiance;
					// The irradiance view of `MATERIAL_DEBUG_VIEWS`.
					when push_constant.debug_view_irradiance {
						true => {
							total_irradiance = total_irradiance + irradiance;
						}
						false => {}
					}
				}
			}
		}
		false => {}
	}
}
"#;

pub(crate) const MATERIAL_EVALUATION_SUFFIX_FINAL_SOURCE: &str = r#"
material_evaluation_suffix_final: fn () -> void {
	// The half-precision view vector the lights above used. Keeping the f32 one live through the light loop for this
	// alone made material evaluation 1.7 % slower (2026-10-05), and it already bends the mirror ray no more than the
	// half-precision material normal does.
	let incident: vec3f = vec3f(0.0, 0.0, 0.0) - vec3f(V_material);
	let reflection_direction: vec3f = incident - 2.0 * dot(incident, vec3f(normal)) * vec3f(normal);
	// SSGI rays read this one frame later. View-dependent specular is left out: a surface receives the light that
	// leaves a neighbor toward it, not the highlight the camera sees, and highlights would turn into sparkling noise.
	// Pre-exposure keeps daylight radiance within the half-float range. SSGI rescales previous-frame light when
	// exposure changes, and the material consumer removes that scale before combining it with physical lighting.
	// Alpha keeps the view depth, the clip w of this pixel, so a ray can tell which pixel belongs to the surface it hit.
	// It is written before the reflection trace, which cannot change it, so the diffuse sum does not stay live through
	// the ray march. Only SSGI reads the diffuse light, so it is written only in frames that SSGI lights.
	// A subsurface pixel leaves its diffuse light, less emission, for the subsurface pass to spread; the surface resolve
	// wrote what the pass needs to shape the spread and color the result. SSGI rays then read the light the pixel would
	// leave unscattered: the other square root of the albedo, applied in place.
	when subsurface_scatters {
		true => {
			let subsurface_light: vec3f = diffuse - emission;
			let subsurface_exposed: vec3f = subsurface_light * material_evaluation.lighting_data.exposure;
			write(
				material_evaluation.subsurface_diffuse,
				pixel_coordinates,
				vec4f(subsurface_exposed.x, subsurface_exposed.y, subsurface_exposed.z, 1.0)
			);
			diffuse = emission + subsurface_light * vec3f(diffuse_albedo_rgb);
		}
		false => {}
	}
	when !transparent {
		true => {
			when push_constant.ssgi != 0 {
				true => {
					let diffuse_radiance: vec3f = diffuse * material_evaluation.lighting_data.exposure;
					write(
						material_evaluation.diffuse_radiance_map,
						pixel_coordinates,
						vec4f(diffuse_radiance.x, diffuse_radiance.y, diffuse_radiance.z, perspective_w)
					);
				}
				false => {}
			}
		}
		false => {}
	}
	// Visibility covers the cosine-weighted hemisphere, but a reflection gathers light from a lobe around the mirror
	// direction that narrows as roughness falls: keep the share of that lobe the open directions let through.
	// Reflection rays stop at nearby geometry, so the light they find carries its own occlusion.
	//
	// From roughness 0.4, the lobe is wide enough that Lagarde's fit, which needs no direction, stands in for the cone
	// test. Below it, `cone_specular_occlusion` centers the open directions on the
	// bent normal, which is read only here, after the light loop, so neither its fetch nor its frame stays live through
	// the lights, and rough pixels never read it.
	let specular_occlusion: f32 = 0.0;
	when f32(roughness) >= 0.4 {
		true => {
			specular_occlusion = lagarde_specular_occlusion(f32(NdotV), environment_visibility, f32(roughness_alpha));
		}
		false => {
			// Without ambient occlusion, the shading normal stands in for the mean open direction.
			let bent_normal: vec3f = vec3f(normal);
			when !transparent && push_constant.ambient_occlusion != 0 {
				true => {
					// The half-resolution bent normal blends between texels. Its technique stores its two components across
					// the view vector in the frame t = normalize(up × V), b = V × t; the view's rotation carries that frame to
					// world space, where the view's up axis and V rebuild it. The bent normal lies in the hemisphere around V,
					// which gives its third component.
					let encoded_bent_normal: vec4f = texture_lod(
						material_evaluation.ambient_occlusion_bent_normal,
						vec2f(
							(f32(pixel_coordinates.x) + 0.5) / f32(image_extent.x),
							(f32(pixel_coordinates.y) + 0.5) / f32(image_extent.y)
						),
						0.0
					);
					let bent_x: f32 = encoded_bent_normal.x * 2.0 - 1.0;
					let bent_y: f32 = encoded_bent_normal.y * 2.0 - 1.0;
					let bent_inverse_view: mat4x3f = scene.views.views[push_constant.camera_view].inverse_view;
					let view_up: vec3f = bent_inverse_view[1];
					let frame_t: vec3f = normalize(cross(view_up, V));
					let frame_b: vec3f = cross(V, frame_t);
					bent_normal = normalize(
						frame_t * bent_x + frame_b * bent_y + V * sqrt(max(1.0 - bent_x * bent_x - bent_y * bent_y, 0.0))
					);
				}
				false => {}
			}
			specular_occlusion = cone_specular_occlusion(bent_normal, reflection_direction, environment_visibility, f32(roughness_alpha));
		}
	}
	// The split-sum reflectance toward the viewer, and the weight of reflected light, with the material occlusion that
	// applies to indirect light.
	let specular_reflectance: vec3f = vec3f(F0 * view_brdf.x + view_brdf.y);
	let specular_weight: vec3f = specular_reflectance * f32(occlusion);
	// The subsurface pass adds a subsurface pixel's diffuse light once it has spread it, so the lit image holds only
	// the light that doesn't scatter.
	when subsurface_scatters {
		true => {
			diffuse = emission;
		}
		false => {}
	}
	// Everything but the reflected light is known before the trace, so fold transmission and horizon occlusion here
	// instead of keeping `transmission`, `specular_reflectance`, and `geometric_normal` live across the ray march.
	let direct_and_diffuse: vec3f = diffuse + specular;
	// Light crossing the surface reaches the viewer where the surface reflects none, so the reflected and the
	// transmitted light never add to more than the light they share. A material that writes no transmission drops this
	// statement.
	direct_and_diffuse = direct_and_diffuse + transmission * (vec3f(1.0, 1.0, 1.0) - specular_reflectance);
	// A normal map can tilt the mirror direction toward or past the surface the geometry has, where the environment
	// can't be seen. See `horizon_occlusion`.
	let environment_specular_weight: f32 = specular_occlusion * horizon_occlusion(reflection_direction, geometric_normal);
}
"#;

/// Evaluates screen-space and environment specular reflections inline and produces pre-exposed `lit` radiance.
pub(crate) const MATERIAL_REFLECTION_INLINE_SOURCE: &str = r#"
material_reflection_inline: fn () -> void {
	// Screen-space reflections replace the environment where the mirror ray finds visible geometry, with its light
	// blurred to the width of the roughness's cone. Up to `max_roughness` the ray traces, and over the last 0.2 below
	// it the reflection fades back to the prefiltered environment. A reflection that points into the geometric surface
	// would only find the surface itself.
	let max_reflection_roughness: f32 = material_evaluation.reflection_parameters.max_roughness;
	let screen_space_reflection: vec4f = vec4f(0.0, 0.0, 0.0, 0.0);
	when f32(roughness) < max_reflection_roughness && dot(reflection_direction, geometric_normal) > 0.0 {
		true => {
			screen_space_reflection = trace_screen_space_reflection(
				material_evaluation,
				world_space_vertex_position,
				geometric_normal,
				reflection_direction,
				perspective_w,
				f32(roughness),
				scene.views.views[push_constant.camera_view].view_projection
			);
		}
		false => {}
	}
	let reflection_weight: f32 = screen_space_reflection.w * clamp((max_reflection_roughness - f32(roughness)) * 5.0, 0.0, 1.0);
	// Sample the environment after the screen-space trace so its radiance does not stay live through the march, and
	// skip the cubemap fetch altogether where a clean screen-space hit replaces it completely.
	let environment_specular: vec3f = vec3f(0.0, 0.0, 0.0);
	when reflection_weight < 1.0 {
		true => {
			let reflection_radiance: vec3f = sample_environment_specular(material_evaluation, reflection_direction, f32(roughness))
				* material_evaluation.lighting_data.environment_intensity;
			environment_specular = reflection_radiance * environment_specular_weight;
		}
		false => {}
	}
	let specular_radiance: vec3f = environment_specular * (1.0 - reflection_weight)
		+ vec3f(screen_space_reflection.x, screen_space_reflection.y, screen_space_reflection.z) * reflection_weight;
	// Pre-expose: store light already multiplied by the camera exposure, so real-world intensities such as a
	// 100,000 lux sun on a glossy surface stay within the half-float range of the lit map.
	let lit: vec3f = (direct_and_diffuse + specular_weight * specular_radiance) * material_evaluation.lighting_data.exposure;
	// Only the irradiance debug view reads this; a bake without debug views leaves it dead.
	let exposed_irradiance: vec3f = total_irradiance * material_evaluation.lighting_data.exposure;
}
"#;

/// Exports each 2x2 block's reflection ray, geometric normal, alpha-weighted specular weight, roughness, and the
/// blended surface's reverse-Z depth for the transparent phase's half-resolution reflection trace, leaving specular
/// reflection out of `lit` so the composite adds it afterward.
pub(crate) const MATERIAL_REFLECTION_TRANSPARENT_SOURCE: &str = r#"
material_reflection_transparent: fn () -> void {
	when ((pixel_coordinates.x | pixel_coordinates.y) & 1) == 0 {
		true => {
			let half_pixel: vec2u = vec2u(pixel_coordinates.x >> 1, pixel_coordinates.y >> 1);
			let oct_reflection: vec2f = octahedral_encode(reflection_direction);
			let oct_normal: vec2f = octahedral_encode(geometric_normal);
			write(
				transparent_reflections.reflection_ray,
				half_pixel,
				vec4f(oct_reflection.x, oct_reflection.y, oct_normal.x, oct_normal.y)
			);
			// Keep the weight unexposed in [0, 1] so low daylight exposures don't underflow half-float storage; the
			// trace applies exposure after multiplying by the reflected radiance.
			let reflection_alpha: f32 = f32(clamp(albedo.w, f16(0.0), f16(1.0)));
			write(
				transparent_reflections.reflection_specular,
				half_pixel,
				vec4f(
					specular_weight.x * reflection_alpha,
					specular_weight.y * reflection_alpha,
					specular_weight.z * reflection_alpha,
					f32(roughness)
				)
			);
			// The trace rebuilds the surface's position from its depth, which `Depth`, the opaque layer's, doesn't hold.
			// Reverse-Z device depth is `numerator / w - offset`, and the prefix already interpolated 1/w at this pixel.
			let surface_depth: f32 = material_evaluation.half_resolution_view.depth_unproject_numerator * inverse_w_at_pixel
				- material_evaluation.half_resolution_view.depth_unproject_denominator_offset;
			write(transparent_reflections.reflection_depth, half_pixel, vec4f(surface_depth, 0.0, 0.0, 0.0));
		}
		false => {}
	}
	let lit: vec3f = direct_and_diffuse * material_evaluation.lighting_data.exposure;
	let exposed_irradiance: vec3f = total_irradiance * material_evaluation.lighting_data.exposure;
}
"#;

/// Writes the lit pixel from an opaque compute material evaluation shader into `lit_map`.
pub(crate) const MATERIAL_LIT_STORAGE_OUTPUT_SOURCE: &str = r#"
material_lit_storage_output: fn () -> void {
	// The next frame's reflection rays read this light, highlights included, at the pixels their hits land on.
	write(material_evaluation.lit_map, pixel_coordinates, vec4f(lit.x, lit.y, lit.z, 1.0));
}
"#;

/// Writes the lit pixel from a raster fragment shader into the `lit_output` color attachment, letting hardware
/// premultiplied blending composite the transparent phase directly in tile memory.
pub(crate) const MATERIAL_LIT_FRAGMENT_OUTPUT_SOURCE: &str = r#"
material_lit_fragment_output: fn () -> void {
	when transparent {
		true => {
			let source_alpha: f32 = f32(clamp(albedo.w, f16(0.0), f16(1.0)));
			// Blended light has no velocity of its own, so temporal antialiasing trusts its history less where it covers
			// more. The cap keeps a little history under opaque blends, which steadies their edges. The depth test keeps one
			// blended surface at each pixel, so each pixel has one to write.
			write(material_evaluation.reactive_map, pixel_coordinates, vec4f(min(source_alpha, 0.9), 0.0, 0.0, 0.0));
			lit_output = vec4f(lit.x * source_alpha, lit.y * source_alpha, lit.z * source_alpha, source_alpha);
		}
		false => {
			lit_output = vec4f(lit.x, lit.y, lit.z, 1.0);
		}
	}
}
"#;

// Computes the projected receiver plane so cone PCF compares each texel against the depth at that texel's center.
// Returning no correction for a degenerate projection keeps the existing bias as a safe fallback.

/// Returns the mip level an isotropic read of a material texture takes for how its coordinate changes across the pixel.
pub(crate) const MATERIAL_TEXTURE_LEVEL_SOURCE: &str = r#"
material_texture_level: fn (scene: Scene, texture_index: u32, uv_derivative_x: vec2f, uv_derivative_y: vec2f) -> f32 {
	let tex_size_u: vec2u = texture_size(scene.textures[texture_index]);
	let tex_size: vec2f = vec2f(f32(tex_size_u.x), f32(tex_size_u.y));
	let ddx: vec2f = uv_derivative_x * tex_size;
	let ddy: vec2f = uv_derivative_y * tex_size;
	return 0.5 * log2(max(max(dot(ddx, ddx), dot(ddy, ddy)), 1.0));
}
"#;

/// Finds where the view ray meets the relief a BEMX `parallax` node describes, after Tatarchuk, "Practical Parallax
/// Occlusion Mapping with Approximate Soft Shadows for Detailed Surface Rendering" (2006).
///
/// `view` is the direction toward the viewer in the tangent frame, whose bitangent points toward decreasing `v`. Calls
/// [`MATERIAL_TEXTURE_LEVEL_SOURCE`] once, so every step is one read at a fixed level.
pub(crate) const MARCH_HEIGHT_FIELD_SOURCE: &str = r#"
march_height_field: fn (
	scene: Scene,
	texture_index: u32,
	uv: vec2f,
	uv_derivative_x: vec2f,
	uv_derivative_y: vec2f,
	view: vec3f,
	scale: f32,
	min_steps: f32,
	max_steps: f32
) -> vec2f {
	let level: f32 = material_texture_level(scene, texture_index, uv_derivative_x, uv_derivative_y);
	// Interpolated normals can lean past the view at a silhouette, so the floor keeps the ray finite and going down.
	let facing: f32 = clamp(view.z, 0.05, 1.0);
	// The whole path from height one to zero runs away from the viewer.
	let reach: vec2f = vec2f(0.0 - view.x, view.y) * (scale / facing);
	let step_count: u32 = u32(max_steps + (min_steps - max_steps) * facing);
	let step_size: f32 = 1.0 / f32(step_count);
	// How far the ray is above the relief. The surface itself counts as height one, where the ray starts.
	let previous_gap: f32 = 0.0;
	for (let index: u32 = 1; index <= step_count; index = index + 1) {
		let depth: f32 = f32(index) * step_size;
		let gap: f32 = 1.0 - depth - texture_lod(scene.textures[texture_index], uv + reach * depth, level).x;
		when gap < 0.0 {
			true => {
				// Relief is a straight line between two steps, so the ray crosses it where the gap reaches zero.
				return uv + reach * (depth - step_size * (gap / (gap - previous_gap)));
			}
			false => {}
		}
		previous_gap = gap;
	}
	return uv + reach;
}
"#;

/// Samples a non-albedo, non-normal material texture (roughness, occlusion, metalness, opacity, translucency, etc.)
/// isotropically via explicit mip LOD so scalar/auxiliary maps bypass anisotropic filtering on `scene.textures`.
pub(crate) const SAMPLE_MATERIAL_ISOTROPIC_SOURCE: &str = r#"
sample_material_isotropic: fn (
	scene: Scene,
	texture_index: u32,
	uv: vec2f,
	uv_derivative_x: vec2f,
	uv_derivative_y: vec2f
) -> vec4f {
	let level: f32 = material_texture_level(scene, texture_index, uv_derivative_x, uv_derivative_y);
	return texture_lod(scene.textures[texture_index], uv, level);
}
"#;

pub(crate) const U16_TO_U32_SOURCE: &str = "u16_to_u32: fn (value: u16) -> u32 { return u32(value); }";

pub(crate) const CONE_ATTENUATION_SOURCE: &str = "cone_attenuation: fn (cosine: f32, inner_cosine: f32, outer_cosine: f32) -> f32 { return clamp((cosine - outer_cosine) / (inner_cosine - outer_cosine), 0.0, 1.0); }";

// Resolve all three triangle vertices together so the instance's vertex base is read once.
pub(crate) const COMPUTE_VERTEX_INDICES_SOURCE: &str = r#"
compute_vertex_indices: fn (scene: Scene, mesh_instance: MeshInstance, meshlet: Meshlet, triangle_corner_base: u32) -> u32[3] {
	let lod: PrimitiveLod = scene.primitive_lods[mesh_instance.level & MESH_INSTANCE_LEVEL_MASK];
	let vertex_index_base: u32 = instance_vertex_base(mesh_instance.level, mesh_instance.surface.x, lod.vertex_base);
	let relative_index_base: u32 = meshlet_vertex_index_offset(lod, meshlet);
	let corner0: u32 = u32(scene.meshlet_triangles[triangle_corner_base]);
	let corner1: u32 = u32(scene.meshlet_triangles[triangle_corner_base + 1]);
	let corner2: u32 = u32(scene.meshlet_triangles[triangle_corner_base + 2]);
	return u32[3](
		vertex_index_base + u16_to_u32(scene.vertex_indices[relative_index_base + corner0]),
		vertex_index_base + u16_to_u32(scene.vertex_indices[relative_index_base + corner1]),
		vertex_index_base + u16_to_u32(scene.vertex_indices[relative_index_base + corner2])
	);
}
"#;

// Share the clip-space basis between geometry and optional UV interpolation.
pub(crate) const COMPUTE_TRIANGLE_INTERPOLATION_SOURCE: &str = r#"
compute_triangle_interpolation: fn (
	clip_position0: vec4f,
	clip_position1: vec4f,
	clip_position2: vec4f
) -> TriangleInterpolation {
	let inverse_w: vec3f = vec3f(
		1.0 / clip_position0.w,
		1.0 / clip_position1.w,
		1.0 / clip_position2.w
	);
	let origin: vec2f = vec2f(
		clip_position0.x * inverse_w.x,
		clip_position0.y * inverse_w.x
	);
	let ndc1: vec2f = vec2f(
		clip_position1.x * inverse_w.y,
		clip_position1.y * inverse_w.y
	);
	let ndc2: vec2f = vec2f(
		clip_position2.x * inverse_w.z,
		clip_position2.y * inverse_w.z
	);
	let determinant: f32 =
		(ndc2.x - ndc1.x) * (origin.y - ndc1.y) -
		(origin.x - ndc1.x) * (ndc2.y - ndc1.y);
	let inverse_determinant: f32 = 1.0 / determinant;
	let raw_ddx: vec3f = vec3f(
		ndc1.y - ndc2.y,
		ndc2.y - origin.y,
		origin.y - ndc1.y
	) * inverse_determinant * inverse_w;
	let raw_ddy: vec3f = vec3f(
		ndc2.x - ndc1.x,
		origin.x - ndc2.x,
		ndc1.x - origin.x
	) * inverse_determinant * inverse_w;
	return TriangleInterpolation(origin, inverse_w, raw_ddx, raw_ddy);
}
"#;
