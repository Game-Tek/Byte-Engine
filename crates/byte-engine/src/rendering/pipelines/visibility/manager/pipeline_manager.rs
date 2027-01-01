//! The visibility pipeline's frame work for the renderer: preparing, recording, and retiring each frame through the
//! [`PipelineManager`] trait.

use super::*;

impl PipelineManager for VisibilityPipelineManager {
	fn try_build(&mut self, context: &mut ghi::implementation::Context, pending: &mut PendingCommands) -> bool {
		if self.world.is_some() {
			return true;
		}
		if self
			.layout_pipelines
			.iter()
			.any(|&(layer, pipeline)| self.pipeline_manager.layout(pipeline, layer).is_none())
		{
			return false;
		}
		let mut layouts = SetLayouts::default();
		for &(layer, pipeline) in &self.layout_pipelines {
			let layout = self
				.pipeline_manager
				.layout(pipeline, layer)
				.expect("Layout was verified present above.");
			layouts.insert(layer, layout);
		}
		if let Some(build) = self.build.take() {
			let mut world = build(context, pending, layouts);
			for pending in self.pending_sinks.drain(..) {
				world.finish_sink(context, pending);
			}
			world.marked = std::mem::take(&mut self.pending_marks);
			self.world = Some(world);
		}
		self.world.is_some()
	}

	fn is_ready(&self) -> bool {
		self.world.is_some()
	}

	fn update(&mut self, transforms: &ShownTransforms) {
		if let Some(world) = &mut self.world {
			world.update(transforms);
		}
	}

	fn mark_entities(&mut self, entities: &[Handle]) {
		let marked = match &mut self.world {
			Some(world) => {
				world.marks_changed = true;
				&mut world.marked
			}
			None => &mut self.pending_marks,
		};
		marked.clear();
		marked.extend_from_slice(entities);
	}

	fn has_in_place_motion(&self) -> bool {
		self.world.as_ref().is_some_and(|world| {
			!world.scene.render_info.skinning_dispatches.is_empty() || world.scene.render_info.displacement_chunks != 0
		})
	}

	fn adopt_and_check_dirty(
		&mut self,
		frame: &mut ghi::implementation::Frame,
		sinks: &[Sink],
		transforms: &ShownTransforms,
		background: &mut crate::rendering::SceneBackgroundFrame<'_>,
		fields: &Fields,
	) -> crate::rendering::render_pass::SceneDirty {
		let Some(world) = &mut self.world else {
			return crate::rendering::render_pass::SceneDirty::Full;
		};
		world.adopt_and_check_dirty(frame, sinks, transforms, background, fields)
	}

	fn record_frame_timing(
		&mut self,
		frame: u64,
		gpu_frame: std::time::Duration,
		frame_budget: Option<std::time::Duration>,
		counter_duration: &dyn Fn(ghi::CounterHandle) -> Option<std::time::Duration>,
	) {
		let Some(world) = &mut self.world else {
			return;
		};
		let shadow_gpu = world.sink_states.first().map_or(std::time::Duration::ZERO, |state| {
			state.render_pass.stage_counters().shadow_redraw_duration(counter_duration)
		});
		world
			.shadow_states
			.observe_frame_gpu(frame, gpu_frame, shadow_gpu, frame_budget);
	}

	fn prepare<'a>(
		&'a mut self,
		frame: &mut ghi::implementation::Frame,
		sinks: &[Sink],
		frame_allocator: &'a bumpalo::Bump,
		transforms: &ShownTransforms,
		alley: &mut Alley,
		time: crate::simulation::time::MediaTime,
		background: &mut crate::rendering::SceneBackgroundFrame<'_>,
		fields: &Fields,
	) -> SmallVec<[(usize, crate::rendering::render_pass::FrameSchedule<'a>); 16]> {
		let Some(world) = &mut self.world else {
			return SmallVec::new();
		};
		world.prepare(frame, sinks, frame_allocator, transforms, alley, time, background, fields)
	}

	fn create_sink(&mut self, sink_id: usize, render_pass_builder: &mut RenderPassBuilder) {
		// Lit and depth keep a copy per frame in flight: reflection rays read the light and depth the previous frame left.
		// In deferred mode, opaque lighting, subsurface, the sky, and transparents all write `Lit` as a render-target
		// attachment, so omitting `Uses::Storage` avoids `MTLTextureUsage::ShaderWrite` and preserves Apple Silicon hardware
		// lossless compression across every pass that reads or writes `Lit`.
		let lit_uses = if self.settings.features().material_evaluation == MaterialEvaluationMode::Deferred {
			ghi::Uses::RenderTarget | ghi::Uses::Image | ghi::Uses::TransferDestination
		} else {
			ghi::Uses::RenderTarget | ghi::Uses::Image | ghi::Uses::Storage | ghi::Uses::TransferDestination
		};
		let lit = render_pass_builder.create_history_target(
			ghi::resources::image::Builder::new(crate::rendering::SCENE_COLOR_FORMAT, lit_uses).name("Lit"),
			1,
		);
		let depth = render_pass_builder.create_history_target(
			ghi::resources::image::Builder::new(ghi::Formats::Depth32, ghi::Uses::DepthStencil | ghi::Uses::Image)
				.name("Depth")
				.optimized_clear_value(ghi::ClearValue::Depth(0.0)),
			1,
		);
		// One 32-bit visibility ID per pixel, which names the drawn triangle through the frame's work items.
		let visibility = render_pass_builder.create_render_target(
			ghi::resources::image::Builder::new(ghi::Formats::U32, ghi::Uses::RenderTarget | ghi::Uses::Image)
				.name("Visibility"),
		);
		// The transparent draw's nearest blended surface, resolved in tile memory so it never writes `Depth`.
		let transparent_depth = render_pass_builder.create_transient_render_target(
			ghi::resources::image::Builder::new(ghi::Formats::Depth32, ghi::Uses::DepthStencil).name("Transparent Depth"),
		);
		// The blended layer's visibility IDs, which only a frame that takes screen queries stores to `Visibility`.
		let transparent_visibility = render_pass_builder.create_transient_render_target(
			ghi::resources::image::Builder::new(ghi::Formats::U32, ghi::Uses::RenderTarget).name("Transparent Visibility"),
		);
		let marked = create_marked_targets(render_pass_builder);
		let transparent_reflections = create_transparent_reflection_targets(render_pass_builder);
		let max_depth_pyramid =
			super::super::render_pass::create_max_depth_pyramid(render_pass_builder.context());
		render_pass_builder.alias("Depth", "depth");
		render_pass_builder.alias("Lit", "main");
		render_pass_builder.create_scene_background(crate::rendering::render_pass::SceneBackgroundTargets {
			color: lit.into(),
			depth: depth.into(),
		});
		let indirect_diffuse = create_indirect_diffuse_targets(render_pass_builder);
		let diffuse_radiance = self
			.settings
			.features()
			.ssgi
			.then(|| create_diffuse_radiance_target(render_pass_builder));
		let sun_visibility = create_sun_visibility_targets(render_pass_builder, self.settings.features().shadowed_suns);
		let ambient_occlusion = create_ambient_occlusion_targets(render_pass_builder);
		let fog_light = create_fog_light_target(render_pass_builder);
		let backdrop = create_backdrop_target(render_pass_builder);
		let subsurface = self
			.settings
			.features()
			.subsurface
			.then(|| create_subsurface_targets(render_pass_builder));
		let velocity = create_velocity_targets(render_pass_builder);
		let shading_rate = self
			.settings
			.features()
			.shading_rate
			.then(|| create_shading_rate_targets(render_pass_builder));
		let gbuffer = (self.settings.features().material_evaluation == MaterialEvaluationMode::Deferred)
			.then(|| super::super::render_pass::create_gbuffer_targets(render_pass_builder));
		let stage_counters = super::super::render_pass::StageCounters::new(render_pass_builder);
		let surfel_gi = self.settings.features().surfel_gi && self.ray_tracing;
		let surfels = surfel_gi.then(|| create_surfel_targets(render_pass_builder));
		let probe_gi = self.settings.features().probe_gi && self.ray_tracing;
		// A pass declares at most eight views, so the two after material evaluation's are surfel GI's when it is built
		// in, and probe GI's otherwise.
		let debug_views = render_pass_builder.debug_views(if surfel_gi {
			&SURFEL_DEBUG_VIEW_NAMES
		} else if probe_gi {
			&PROBE_DEBUG_VIEW_NAMES
		} else {
			&super::super::materials::shader_generator::MATERIAL_DEBUG_VIEW_NAMES
		});

		let pending = PendingSink {
			id: sink_id,
			targets: SinkTargets {
				lit,
				depth,
				max_depth_pyramid,
				visibility: visibility.into(),
				transparent_depth: transparent_depth.into(),
				transparent_visibility: transparent_visibility.into(),
				marked,
				transparent_reflections,
				indirect_diffuse,
				diffuse_radiance,
				surfels,
				sun_visibility,
				ambient_occlusion,
				fog_light,
				backdrop,
				subsurface,
				velocity,
				gbuffer,
				shading_rate,
			},
			stage_counters,
			debug_views,
		};
		if let Some(world) = &mut self.world {
			world.finish_sink(render_pass_builder.context(), pending);
		} else {
			self.pending_sinks.push(pending);
		}
	}
}

impl VisibilityWorld {
	/// Drains creation messages in dependency order: resources first so their loads start before any entity
	/// needs them, then lights, meshes, and environments.
	fn update(&mut self, transforms: &ShownTransforms) {
		// Queries come first: the meshes one names were created before it, so once the query is read, reading the meshes
		// below can't miss one, even while another thread creates them.
		while let Some(message) = self.ready_query_listener.read() {
			self.ready_queries.push(message.handle(), *message.data());
			self.scene_dirty = true;
		}
		while let Some(message) = self.resource_listener.read() {
			self.loader.request_resource(message.into_data());
			self.scene_dirty = true;
		}
		// Concrete routes keep application-defined creation strongly typed. The scene erases each light only at its
		// storage boundary.
		while let Some(message) = self.cone_light_listener.read() {
			self.create_light(message.handle(), message.into_data().into(), transforms);
			self.scene_dirty = true;
		}
		while let Some(message) = self.directional_light_listener.read() {
			self.create_light(message.handle(), message.into_data().into(), transforms);
			self.scene_dirty = true;
		}
		while let Some(message) = self.point_light_listener.read() {
			self.create_light(message.handle(), message.into_data().into(), transforms);
			self.scene_dirty = true;
		}
		while let Some(message) = self.decal_listener.read() {
			self.create_decal(message.handle(), message.into_data(), transforms);
			self.scene_dirty = true;
		}
		while let Some(message) = self.mesh_listener.read() {
			self.request_mesh(message.handle(), message.into_data(), transforms);
			self.scene_dirty = true;
		}
		while let Some(message) = self.terrain_listener.read() {
			self.create_terrain(message.handle(), message.into_data(), transforms);
			self.scene_dirty = true;
		}
		while let Some(message) = self.fog_listener.read() {
			self.fog = Some(*message.data());
			self.scene_dirty = true;
		}
		while let Some(message) = self.environment_listener.read() {
			self.create_environment(message.into_data());
			self.scene_dirty = true;
		}
		while let Some(message) = self.lightmap_listener.read() {
			let holder = message.handle();
			// The ID moves into the lightmaps, and the loader gets the one copy it keeps.
			if let Some(id) = self.lightmaps.request(holder, message.into_data().into_resource_id()) {
				self.loader.request_lightmap(id.to_owned());
				self.scene_dirty = true;
			}
		}
	}

	/// Adopts per-frame scene edits, runtime settings, resource completions, fields, and screen queries without
	/// recording GPU work, returning how dirty this scene is for static scene caching.
	fn adopt_and_check_dirty(
		&mut self,
		frame: &mut ghi::implementation::Frame,
		sinks: &[Sink],
		transforms: &ShownTransforms,
		background: &mut crate::rendering::SceneBackgroundFrame<'_>,
		fields: &Fields,
	) -> crate::rendering::render_pass::SceneDirty {
		let scene_updated = debug_span!("Visibility::adopt_scene_updates").in_scope(|| self.adopt_scene_updates(transforms));
		let settings_changed = self.apply_runtime_settings();
		let generated_environment = background.environment_maps();
		let resources_changed = debug_span!("Visibility::adopt_resource_completions")
			.in_scope(|| self.adopt_resource_completions(frame, transforms, generated_environment));
		let fields_changed = self.follow_fields(frame, fields);
		let sequence = frame.key().sequence_index() as usize;
		self.adopt_screen_queries(frame, sequence, sinks);
		self.adopted_frame = Some(frame.key());

		let scene_dirty = std::mem::take(&mut self.scene_dirty);
		let marks_changed = std::mem::take(&mut self.marks_changed);
		let pending_work = scene_dirty
			|| scene_updated
			|| settings_changed
			|| resources_changed
			|| fields_changed
			|| self.instances_stale
			|| self.instances_moved
			|| !self.rebaked_meshes.is_empty()
			|| !self.refreshed_lods.is_empty()
			|| !self.scene.render_info.posed_uv_copies.is_empty()
			|| !self.materials_copies_current[sequence]
			|| self.stale_work[sequence]
			|| !self.stale_records[sequence].is_empty()
			|| !self.ready_queries.is_empty()
			|| self.uber_shaders.iter().any(|shader| shader.loading)
			|| self.coverage_arms.loading
			|| self.displacement_arms.loading;
		if pending_work {
			crate::rendering::render_pass::SceneDirty::Full
		} else if marks_changed || self.screen_queries.has_pending() {
			crate::rendering::render_pass::SceneDirty::Shallow
		} else {
			crate::rendering::render_pass::SceneDirty::None
		}
	}

	fn prepare<'a>(
		&'a mut self,
		frame: &mut ghi::implementation::Frame,
		sinks: &[Sink],
		frame_allocator: &'a bumpalo::Bump,
		transforms: &ShownTransforms,
		alley: &mut Alley,
		time: crate::simulation::time::MediaTime,
		background: &mut crate::rendering::SceneBackgroundFrame<'_>,
		fields: &Fields,
	) -> SmallVec<[(usize, crate::rendering::render_pass::FrameSchedule<'a>); 16]> {
		let already_adopted = self.adopted_frame.take() == Some(frame.key());
		if !already_adopted {
			debug_span!("Visibility::adopt_scene_updates").in_scope(|| self.adopt_scene_updates(transforms));
			self.apply_runtime_settings();
			let generated_environment = background.environment_maps();
			debug_span!("Visibility::adopt_resource_completions")
				.in_scope(|| self.adopt_resource_completions(frame, transforms, generated_environment));
			self.follow_fields(frame, fields);
		}
		// A jittered frame reads textures one level finer, since the temporal blend averages away the aliasing the finer
		// level would bring, and a scene rendered below its output extent reads them as fine as the output's pixels; see
		// the jitter rules in the rendering reference.
		let texture_footprint = sinks.first().map_or(1.0, |sink| {
			let render_scale = sink.render_extent().width() as f32 / sink.output_extent().width().max(1) as f32;
			render_scale * if sink.is_jittered() { 0.5 } else { 1.0 }
		});
		// The masked cutoff follows the first sink's jitter, as the texture footprint does: only a temporal blend averages
		// the noise into partial coverage.
		let noise_slice = match sinks.first() {
			Some(sink) if sink.is_jittered() => blue_noise_slice(sink, frame.key().frame_index()),
			_ => FIXED_CUTOFF,
		};
		*frame.map(self.scene.frame_buffer) = ShaderFrame {
			time: time.as_seconds_f32(),
			texture_footprint,
			noise_slice,
			counts_meshlets: u32::from(self.runtime_settings.lod.settings().count_meshlets),
			// Detail levels follow the first sink's camera, as the instances' levels do below.
			shadow_level_error: self
				.runtime_settings
				.lod
				.settings()
				.shadow_level_error(sinks.first().and_then(Sink::detail_level)),
			occlusion_mask: (super::super::render_pass::occlusion_table_len(self.settings.instance_capacity.meshlet_groups) - 1)
				as u32,
		};
		// Each frame sequence has its own buffers, so changed tables are copied into each one on its own frame.
		let sequence = frame.key().sequence_index() as usize;
		if !self.materials_copies_current[sequence] {
			self.materials_copies_current[sequence] = true;
			frame.map(self.materials_buffer).copy_from_slice(&*self.materials);
			frame
				.map(self.material_evaluations_buffer)
				.copy_from_slice(&*self.material_evaluations);
		}
		if !already_adopted {
			self.adopt_screen_queries(frame, sequence, sinks);
		}
		// Detail levels follow the first sink's camera, like the views and exposure below.
		let lod_view = sinks
			.first()
			.map(|sink| LodView::new(sink, self.runtime_settings.lod.settings()));
		// Terrains place this frame's node instances before the frame lists its instances.
		self.stream_terrains(frame.key().frame_index(), lod_view, transforms);
		self.release_unused_meshes(frame.key().frame_index());
		// A camera that only moved, zoomed, or changed size leaves most instances as they are, so they are followed,
		// not rebuilt. A forced level or a switch of projection picks every level anew.
		let moved = lod_view != self.instances_lod_view;
		self.instances_stale |= match (&lod_view, &self.instances_lod_view) {
			(Some(view), Some(last)) => !view.scales_alike(last),
			(None, None) => false,
			_ => true,
		};
		self.instances_lod_view = lod_view;
		if self.instances_stale || moved || std::mem::take(&mut self.instances_moved) {
			let updated = self.update_active_instances(lod_view, !self.instances_stale, alley);
			self.instances_stale = updated.outdated;
			self.virtual_shadow_changes = range_union(self.virtual_shadow_changes.clone(), updated.records.clone());
			for stale in &mut self.stale_records {
				*stale = range_union(stale.clone(), updated.records.clone());
			}
			if updated.relisted {
				self.stale_work = [true; ghi::MAX_FRAMES_IN_FLIGHT];
			}
		} else {
			// Nothing the instances are made from changed, so the frame draws the ones it has.
			self.mesh_residencies
				.repeat_frame(|key, primitives| self.loader.request_mesh_levels(key, primitives));
		}
		// The GPU builds the work from the instances each phase lists, so only a new list is written.
		if std::mem::take(&mut self.stale_work[sequence]) {
			self.mesh_work.write_lists(frame, &self.scene.render_info);
		}
		let instances = &self.scene.scene_mesh_instances;
		let marked = self
			.marked
			.iter()
			.flat_map(|&entity| self.scene.renderables.primitives(entity))
			.filter(|&&slot| instances.get(slot).is_some())
			.filter_map(|slot| Some((self.instance_kept.get(slot.index())?.phase()?, slot.index() as u32)));
		self.mesh_work.write_marked(frame, marked);
		let dispatches = self.mesh_work.dispatches();

		// Decals blend into the surfaces the opaque evaluation shaders shade, so every sink reads one table.
		let decal_count = debug_span!("Visibility::write_decals").in_scope(|| self.write_decals(frame));
		self.scene.render_info.decal_count = decal_count;
		crate::rendering::warn_once(&mut self.warnings.light_limit, self.scene.lights.len() > MAX_LIGHTS, || {
			format!(
				"Too many lights for the visibility pipeline. The most likely cause is that the scene contains more than {MAX_LIGHTS} lights."
			)
		});
		// Resolve each light's IES profile once; selection, shadow views, and the lighting upload read it by index.
		let profiles = &self.loaded_ies_profiles;
		let mut ies_scales = Vec::with_capacity_in(self.scene.lights.len().min(MAX_LIGHTS), frame_allocator);
		ies_scales.extend(
			self.scene
				.lights
				.iter()
				.take(MAX_LIGHTS)
				.map(|(_, light, _)| resolve_ies_profile(light, profiles)),
		);
		let budget = self.settings.shadow_budget();
		let select_span = debug_span!("Visibility::select_shadow_lights", lights = self.scene.lights.len()).entered();
		let shadows = ShadowLightSelection::select(
			self.scene.lights.iter().map(|(_, light, transform)| (light, transform)),
			sinks,
			&budget,
			|index| ies_scales[index].0,
			&self.shadow_slots,
		);
		drop(select_span);
		crate::rendering::warn_once(&mut self.warnings.shadow_budget, shadows.unshadowed_count > 0, || {
			format!(
				"{} lights remain lit without shadows. The most likely cause is that more visible lights need shadows than the {} set by the `{SHADOW_MAP_BUDGET_PARAMETER}` render parameter holds, that the directional cascades' resolution leaves too little of it, or that more directional lights shine than the {} the `{DIRECTIONAL_LIGHTS_MAX_PARAMETER}` render parameter lets cast shadows. Raise the parameter that fits, and bake the resources again after changing `{DIRECTIONAL_LIGHTS_MAX_PARAMETER}`.",
				shadows.unshadowed_count,
				utils::ByteSize(u64::from(self.settings.shadow_map_budget_mib) << 20),
				self.settings.features().shadowed_suns,
			)
		});
		self.shadow_layout = retain_layout(self.shadow_layout, shadows.layout(), &budget);
		self.shadow_slots = shadows.slots();
		// Shadow views follow the first sink's camera, and each map's importance the largest sink.
		#[cfg(debug_assertions)]
		let shadow_probes = sinks.first().map(|sink| self.shadow_probes(sink)).unwrap_or_default();
		self.shadow_views.clear();
		#[cfg(debug_assertions)]
		{
			self.shadow_views.probes = shadow_probes;
		}
		let cascades = debug_span!("Visibility::shadow_views").in_scope(|| {
			sinks
				.first()
				.map(|sink| fill_shadow_views(&self.settings, sink, &shadows, &ies_scales, &mut self.shadow_views))
				.unwrap_or_default()
		});
		let sink_pixels = sinks
			.iter()
			.map(|sink| sink.extent().width() as f32 * sink.extent().height() as f32)
			.fold(0.0, f32::max);
		// Plan shadow updates without mutating or cloning `self.shadow_states`; commit only once frame-wide work records.
		let has_dynamic_casters = !self.scene.render_info.skinning_dispatches.is_empty()
			|| self.scene.render_info.displacement_chunks != 0
			|| self.instances_moved;
		let (shadow_plan, shadow_draws) = debug_span!("Visibility::update_shadow_states").in_scope(|| {
			self.shadow_states.plan(
				&shadows,
				self.shadow_layout,
				&self.shadow_views,
				sink_pixels,
				self.settings.directional_shadow_map_resolution,
				self.settings.shadow_update_texels,
				has_dynamic_casters,
			)
		});
		self.write_views(frame, sinks, &shadow_plan);
		// Under virtual shadow maps the first sun's levels take the directional views, level `l` view `1 + l`, placed
		// around the first sink's camera.
		let virtual_shadow_placement = match (sinks.first(), shadows.suns.first()) {
			(Some(sink), Some(sun)) if self.virtual_shadow_maps.enabled() => {
				let eye = sink.view().eye();
				let camera = math::Point::new(eye.x, eye.y, eye.z);
				let levels = place_virtual_shadow_levels(
					sun.direction,
					sink.view(),
					self.settings.virtual_shadows(),
					self.virtual_shadow_levels.as_ref(),
				);
				let views = frame.map(self.scene.views_buffer);
				for (level, view) in levels.views.iter().enumerate() {
					views[DIRECTIONAL_SHADOW_VIEW_OFFSET + level] = ShaderViewData::from(*view);
				}
				Some((sink.view(), camera, levels))
			}
			_ => None,
		};
		// Every view that draws geometry this frame: sink cameras, drawn shadow maps, and the virtual shadow caster region.
		let mut active_views = Vec::with_capacity_in(
			sinks.len().min(MAX_SINK_CAMERAS) + shadow_draws.len() + usize::from(virtual_shadow_placement.is_some()),
			frame_allocator,
		);
		if !sinks.is_empty() {
			let views = frame.map(self.scene.views_buffer);
			for sink_index in 0..sinks.len().min(MAX_SINK_CAMERAS) {
				active_views.push(ViewFrustum::from_view_projection(
					&views[CAMERA_VIEW_OFFSET + sink_index].view_projection,
				));
			}
			for draw in &shadow_draws {
				active_views.push(ViewFrustum::from_view_projection(&views[draw.view as usize].view_projection));
			}
		}
		if let Some((camera_view, _, levels)) = &virtual_shadow_placement
			&& let Some(caster_view) = levels.caster_view(
				*camera_view,
				self.settings.virtual_shadows(),
				self.settings.cascade_splits().distance(),
			) {
			active_views.push(ViewFrustum::from_view(caster_view));
		}
		// A local light casts shadows only once its map holds a drawn one.
		let shadow_for = |index| shadow_plan.shadow_for(&self.shadow_states, &shadows, index);
		// Like the views above, exposure comes from the first sink; every sink shares one lighting upload.
		let exposure = sinks.first().map_or(1.0, Sink::exposure_scale);
		debug_span!("Visibility::write_lighting").in_scope(|| {
			self.scene
				.write_lighting(frame, shadow_for, exposure, self.environment.intensity(), &ies_scales)
		});
		let drawn_cascades = shadow_plan.drawn_cascades(&self.shadow_states, shadows.layout().suns);
		let shadow_suns = {
			let shadows = shadows;
			shadows.suns
		};
		let shadow_work = ShadowWork {
			suns: shadow_suns,
			cascade_resolution: self.settings.directional_shadow_map_resolution,
			receiver_fit: if self.settings.cascade_fitting == CascadeFitting::Receivers {
				cascades
			} else {
				Default::default()
			},
			drawn_cascades,
			layout: self.shadow_layout,
			draws: shadow_draws,
		};
		// Skinned and displaced instances move their vertices only when visible in at least one active view. Their
		// bounds change with them, so the virtual shadow map's pages over them are drawn again.
		let (rewritten, moved) = self.deform_instances(frame, &active_views, alley, frame_allocator);
		self.virtual_shadow_changes = range_union(self.virtual_shadow_changes.clone(), range_union(rewritten.clone(), moved));
		for stale in &mut self.stale_records {
			*stale = range_union(stale.clone(), rewritten.clone());
		}
		// Every frame sequence has its own copy of the instance table, so each takes what changed since its last frame.
		let stale = std::mem::replace(&mut self.stale_records[sequence], 0..0);
		if !stale.is_empty() {
			frame.map(self.scene.mesh_instances_buffer)[stale.clone()].copy_from_slice(&self.instance_records[stale]);
		}
		// Instances write their own parameter blocks as the frame names them, so the changes are copied after.
		if let Some((first, changes)) = self.material_parameters.take_changes(sequence) {
			frame.map(self.material_parameters_buffer)[first..first + changes.len()].copy_from_slice(changes);
		}
		let virtual_shadows = virtual_shadow_placement.map(|(_, camera, levels)| {
			// The rewritten records, and the ones that appeared or left since the map last recorded.
			let records = self.instance_kept.len();
			let previous = self.virtual_shadow_records;
			let changed = range_union(
				self.virtual_shadow_changes.clone(),
				previous.min(records)..previous.max(records),
			);
			let data = ShaderVirtualShadowFrame::new(
				&levels,
				self.settings.virtual_shadows(),
				camera,
				self.settings.cascade_splits().distance(),
				changed.start as u32..changed.end as u32,
				records as u32,
			);
			(levels, data)
		});

		let indirect_diffuse = indirect_diffuse_source(
			self.runtime_settings.gi.settings(),
			self.settings.features(),
			self.ray_tracing,
		);
		let loaded_materials = &self.loaded_materials;
		let alpha_mode = |material: u32| {
			loaded_materials
				.get(material as usize)
				.and_then(Option::as_ref)
				.map_or(&AlphaMode::Blend, |material| &material.alpha_mode)
		};
		// Surfel and probe rays trace once their shading pipeline published, with the material hit groups it has. The
		// meshes the frame draws for the first time get their hit records before the table is written from them, so it
		// holds every record an instance of the frame reports.
		let shading = match indirect_diffuse {
			Some(IndirectDiffuseSource::Surfels) => self.surfel_shading.as_mut(),
			Some(IndirectDiffuseSource::Probes) => self.probe_shading.as_mut(),
			_ => None,
		};
		let ray_tracing_span = debug_span!("Visibility::prepare_ray_tracing").entered();
		let tracing = match (&mut self.acceleration_structures, shading) {
			(Some(structures), Some(shading)) => {
				let record_materials = structures.admit(frame, &self.traced_primitives, alpha_mode);
				shading
					.prepare(frame, &self.pipeline_manager, record_materials)
					.map(|(pipeline, table)| RayTracing {
						scene: self.scene.descriptor_set,
						ray_traced_scene: structures.descriptor_set(),
						pipeline,
						table,
					})
			}
			_ => None,
		};
		let surfels = match (indirect_diffuse, &self.surfel_pool, sinks.first(), tracing, &self.ray_hits) {
			(Some(IndirectDiffuseSource::Surfels), Some(pool), Some(sink), Some(tracing), Some(hits)) => pool.prepare(
				frame,
				&self.pipeline_manager,
				sink,
				SurfelLight {
					exposure,
					previous_exposure: self.surfel_exposure,
					environment_intensity: self.environment.intensity(),
				},
				tracing,
				hits,
			),
			_ => None,
		};
		let probes = match (indirect_diffuse, &self.probe_volume, sinks.first(), tracing, &self.ray_hits) {
			(Some(IndirectDiffuseSource::Probes), Some(volume), Some(sink), Some(tracing), Some(hits)) => volume.prepare(
				frame,
				&self.pipeline_manager,
				sink,
				exposure,
				self.environment.intensity(),
				tracing,
				hits,
			),
			_ => None,
		};
		// Until its pipelines compile, surfel GI or probe GI can't light a frame, and SSGI lights it when the project
		// built SSGI in.
		let indirect_diffuse = match (indirect_diffuse, surfels, probes) {
			(Some(IndirectDiffuseSource::Surfels), None, _) | (Some(IndirectDiffuseSource::Probes), _, None) => {
				self.settings.features().ssgi.then_some(IndirectDiffuseSource::ScreenSpace)
			}
			(source, ..) => source,
		};
		if let Some(pool) = self.surfel_pool.as_ref().filter(|_| surfels.is_some())
			&& frame.key().frame_index().is_multiple_of(GI_LOG_INTERVAL)
			&& let Some(counts) = pool.counts(frame)
		{
			log::debug!(
				"Surfel GI keeps {} surfels alive, {} of them spawned by rays' hits, in {} cell entries; the last grid recycled {}, and the frame before it spawned {} and lost {} while its rays' hits asked for {}. Young and changing surfels wanted {} rays and traced {}; settled ones wanted {} and traced {}.",
				counts.last_alive,
				counts.last_bounced,
				counts.cell_entries,
				counts.last_recycled,
				counts.last_spawned,
				counts.last_lost,
				counts.last_hit_spawns,
				counts.priority_wanted,
				counts.priority_rays,
				counts.regular_wanted,
				counts.regular_rays,
			);
		}
		if let Some(volume) = self.probe_volume.as_ref().filter(|_| probes.is_some())
			&& frame.key().frame_index().is_multiple_of(GI_LOG_INTERVAL)
			&& let Some(schedule) = volume.schedule(frame)
		{
			log::debug!(
				"Probe GI holds {} active, {} idle, {} buried, and {} unset probes; the frame before updated {}.",
				schedule.last_active,
				schedule.last_idle,
				schedule.last_buried,
				schedule.last_unset,
				schedule.last_count,
			);
		}
		// The acceleration structures build with the surfel grid or the probe updates, so only a frame that surfel GI or
		// probe GI lights builds them.
		let acceleration_structures = match (surfels.is_some() || probes.is_some(), &mut self.acceleration_structures) {
			(true, Some(structures)) => Some(structures.prepare(frame, &mut self.traced_primitives, frame_allocator)),
			_ => None,
		};
		drop(ray_tracing_span);
		let frame_work = FrameWork {
			skinning: &self.skinning_pass,
			displacement: self
				.scene
				.render_info
				.displacement_pipeline
				.map(|pipeline| (&self.displacement_pass, pipeline)),
			mesh_work: &self.mesh_work,
			shadows: &self.shadow_maps,
			virtual_shadows: virtual_shadows.as_ref().map(|(_, data)| (&self.virtual_shadow_maps, *data)),
			acceleration_structures,
		};
		// The lighting shaders alone take the G-buffer's layer, so each sink's set waits for them.
		if let Some(layout) = &self.scene.render_info.gbuffer_layout {
			for state in &mut self.sink_states {
				state.render_pass.create_gbuffer_set(frame, layout);
			}
		}
		let render_info = &self.scene.render_info;
		// The technique that evaluates every sink's ambient occlusion this frame, with its own tuning.
		let ambient_occlusion = self
			.runtime_settings
			.ambient_occlusion
			.settings()
			.active()
			.map(|technique| match technique {
				AmbientOcclusionTechnique::Gtao => AmbientOcclusion::Gtao(self.runtime_settings.gtao.settings()),
				AmbientOcclusionTechnique::Cortao => AmbientOcclusion::Cortao(self.runtime_settings.cortao.settings()),
			});
		let previously_recorded_sinks = &self.recorded_sinks;
		let recorded_exposure = self.recorded_exposure;
		let recorded_indirect_diffuse = self.recorded_indirect_diffuse;
		let mut recorded_sinks = SmallVec::<[RecordedSink; 4]>::new();
		let mut frame_work_recorded = false;
		let screen_queries = &mut self.screen_queries;
		let count_meshlets = self.runtime_settings.lod.settings().count_meshlets;
		// Each sink reads its camera from its position among the scene's sinks, as `write_views` placed it.
		if sinks.len() > MAX_SINK_CAMERAS && !std::mem::replace(&mut self.warnings.sink_cameras, true) {
			warn!(
				"Drew only the first {MAX_SINK_CAMERAS} of a scene's {} sinks. The most likely cause is more windows, render images, and XR views showing one scene than the visibility pipeline has camera views for. Show the scene in fewer sinks, or raise `MAX_SINK_CAMERAS` and the view counts the shaders declare.",
				sinks.len()
			);
		}
		let commands = sinks
			.iter()
			.take(MAX_SINK_CAMERAS)
			.enumerate()
			.filter_map(|(position, sink)| {
				let state = self.sink_states.iter().find(|state| state.id == sink.index())?;
				Some((CAMERA_VIEW_OFFSET + position, sink, &state.render_pass))
			})
			.enumerate()
			.filter_map(|(command_index, (camera_view, sink, render_pass))| {
				// Frame-wide work runs once per frame, with the first sink, whose camera the views were made for. Later sinks
				// record after it in the same command buffer, so they sample the maps it rendered.
				let frame_work = (command_index == 0).then_some(frame_work);
				// A sink that cut, did not record last frame, or was resized since has no usable history.
				let history = previously_recorded_sinks
					.iter()
					.find(|previous| {
						sink.history_continues() && previous.index == sink.index() && previous.extent == sink.extent()
					})
					.map(|previous| SinkHistory {
						view: previous.view,
						exposure: recorded_exposure,
						indirect_diffuse: recorded_indirect_diffuse,
						read_targets: previous.read_targets,
					});
				let _span = debug_span!("Visibility::prepare_sink", sink = sink.index()).entered();
				if count_meshlets
					&& frame.key().frame_index().is_multiple_of(GI_LOG_INTERVAL)
					&& let Some(kept) = render_pass.kept_meshlets(frame)
				{
					log_kept_meshlets(sink.index(), camera_view, kept);
				}
				// The sink reads the pixels of the oldest queries that name its camera.
				let taken = sink.camera().map(|camera| screen_queries.take(camera)).unwrap_or_default();
				let points = taken
					.iter()
					.map(|(_, query)| query.point())
					.collect::<SmallVec<[[u32; 2]; 16]>>();
				let query_stages = render_pass.prepare_screen_queries(frame, &points);
				let local_lights_scissor = if self.settings.features().material_evaluation == MaterialEvaluationMode::Deferred {
					let lighting_data = frame.map(self.scene.lighting_data);
					let local_lights =
						&lighting_data.lights[lighting_data.directional_count as usize..lighting_data.count as usize];
					super::super::render_pass::local_lights_scissor(local_lights, &sink.view(), sink.extent(), exposure)
				} else {
					None
				};
				let backdrop_rect = super::super::render_pass::backdrop_rect(
					render_info.transparent_instances.iter().filter_map(|drawn| {
						let entity = self.scene.scene_mesh_instances.get_slot(drawn.mesh_instance_index as usize)?;
						let material = self
							.loaded_materials
							.get(entity.shader_mesh_instance.material_index() as usize)
							.and_then(Option::as_ref)?;
						material.reads_backdrop.then(|| super::super::render_pass::BackdropInstance {
							model: entity.shader_mesh_instance.model(),
							bounds_min: entity.bounds_min,
							bounds_max: entity.bounds_max,
							unbounded: entity.deform.is_some(),
						})
					}),
					&sink.view(),
					sink.extent(),
				);
				let schedule = render_pass.prepare(
					frame,
					sink,
					camera_view,
					frame_work,
					dispatches,
					render_info,
					&shadow_work,
					history,
					exposure,
					local_lights_scissor,
					backdrop_rect,
					indirect_diffuse,
					surfels,
					probes,
					ambient_occlusion,
					self.runtime_settings.contact_shadow.settings(),
					self.runtime_settings.reflections.settings(),
					self.runtime_settings.shading_rate.settings(),
					self.fog.as_ref(),
					&mut *background,
					query_stages,
					// The unjittered views follow the sinks' cameras in the same order.
					(!self.marked.is_empty()).then_some(camera_view - CAMERA_VIEW_OFFSET + MARKED_VIEW_OFFSET),
					count_meshlets,
					frame_allocator,
				);
				// Queries a frame doesn't read wait for the next one, ahead of newer queries.
				if schedule.is_some() && query_stages.is_some() {
					screen_queries.record(sequence, sink.index(), &taken);
				} else {
					screen_queries.put_back(taken);
				}
				let schedule = schedule?;
				recorded_sinks.push(RecordedSink::from_sink(sink));
				frame_work_recorded |= command_index == 0;
				Some((sink.index(), schedule))
			})
			.collect();
		// The reads name instance slots, which the answers turn into the entities the slots held in this frame.
		if self.screen_queries.has_recorded(sequence) {
			let entities = &self.scene.scene_mesh_instances;
			self.screen_queries.remember_slots(
				sequence,
				(0..entities.slots_len()).map(|slot| entities.get_slot(slot).map(|entity| entity.handle)),
			);
		}
		if frame_work_recorded {
			self.shadow_states.commit(
				frame.key().frame_index(),
				shadow_plan,
				&self.shadow_views,
				#[cfg(debug_assertions)]
				self.settings.shadow_update_texels,
			);
			if let Some((levels, _)) = virtual_shadows {
				self.virtual_shadow_levels = Some(levels);
				self.virtual_shadow_changes = 0..0;
				self.virtual_shadow_records = self.instance_kept.len();
			}
			// The frame-wide work stored the surfels' light at this frame's exposure.
			if surfels.is_some() {
				self.surfel_exposure = exposure;
			}
		}
		// The sink that records the frame-wide work records the builds the acceleration structures picked, if any.
		if let Some(structures) = &mut self.acceleration_structures {
			structures.commit(frame_work_recorded);
		}
		// The frame-wide work records the UV copies of new posed ranges with the skinning dispatches.
		self.posed_uv_copies_recorded = frame_work_recorded;
		self.recorded_sinks = recorded_sinks;
		self.recorded_exposure = exposure;
		self.recorded_indirect_diffuse = indirect_diffuse;
		// No sink draws anything until the passes' own pipelines compiled, so nothing counts as drawn before that.
		if !self.recorded_sinks.is_empty() {
			let renderables = &self.scene.renderables;
			let instances = &self.scene.scene_mesh_instances;
			let readiness = &self.readiness;
			self.ready_queries.answer(
				|entity| {
					!renderables.is_waiting(entity)
						&& renderables
							.primitives(entity)
							.iter()
							.filter_map(|&slot| instances.get(slot))
							.all(|instance| readiness.is_renderable_settled(instance.materials))
				},
				|query| {
					self.ready_answers.create(crate::rendering::DrawReady::new(query));
				},
			);
		}
		commands
	}

	fn finish_sink(&mut self, context: &mut ghi::implementation::Context, pending: PendingSink) {
		let render_pass = VisibilityRenderPass::new(
			context,
			&self.layouts,
			self.pipeline_manager.clone(),
			self.scene.descriptor_set,
			self.scene.views_buffer.into(),
			self.scene.lighting_data,
			self.scene.decal_table,
			pending.targets,
			&self.shadow_maps,
			&self.virtual_shadow_maps,
			pending.stage_counters,
			self.settings.features(),
			self.settings.instance_capacity.meshlet_groups,
			self.probe_volume.is_some(),
			pending.debug_views,
			self.blue_noise,
			self.cortao_tables,
			self.geometry.previous_vertex_deltas,
			self.settings.instance_capacity.instances,
		);
		context.write(&self.environment.bound.descriptor_writes(render_pass.material_evaluation()));
		self.sink_states.push(SinkState {
			id: pending.id,
			render_pass,
		});
	}
}
