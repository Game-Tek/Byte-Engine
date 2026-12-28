//! Adopting what the loader made resident: textures, IES profiles, materials and their coverage and uber shaders, and
//! the material lists draws read.

use super::*;

/// Identifies which shared assembled shader lacks a loaded material's arm.
#[derive(Clone, Copy)]
enum MissingArm {
	Uber(UberVariant),
	Coverage,
	Displacement,
}

impl VisibilityWorld {
	/// Finishes renderer-specific adoption of loaded resources and publishes only fully usable ones.
	///
	/// `generated_environment` holds the maps of the environment the scene background generates, such as the atmosphere
	/// sky's, once a frame filled them. It lights the scene while the scene selects no [`Environment`].
	pub(super) fn adopt_resource_completions(
		&mut self,
		frame: &mut ghi::implementation::Frame,
		transforms: &ShownTransforms,
		generated_environment: Option<crate::rendering::EnvironmentMaps>,
	) -> bool {
		let mut events = std::mem::take(&mut self.resource_events);
		let mut changed = self.loader.update(frame, &mut events) || !events.is_empty();
		// Only events that change entity or material admission need an instance rebuild; texture mip refinements
		// rewrite their bindless slot without changing any instance record.
		let mut instances_changed = false;
		let mut materials_changed = false;
		for event in events.drain(..) {
			match event {
				VisibilityLoaderEvent::MeshReady { key } => {
					let Some(mesh) = self.loader.mesh(key) else {
						continue;
					};
					// The base block holds each primitive's coarsest level.
					let coarsest = mesh
						.primitives
						.iter()
						.map(|primitive| primitive.lods.levels().len() as u8 - 1);
					self.mesh_residencies.add_mesh(key, coarsest);
					for handle in self.scene.renderables.mesh_ready(key) {
						self.add_renderable(handle, key, model_of(handle, transforms));
					}
					instances_changed = true;
				}
				VisibilityLoaderEvent::MeshRebaked { key } => {
					if !self.rebaked_meshes.contains(&key) {
						self.rebaked_meshes.push(key);
					}
				}
				VisibilityLoaderEvent::MeshLevelsLoaded { key, primitives } => {
					for levels in &primitives {
						if levels.block.is_some() {
							self.mesh_residencies.loaded(key, levels.primitive, levels.finest);
							self.refreshed_lods.insert((key, levels.primitive));
						} else if let Some((released, released_primitive)) =
							self.mesh_residencies
								.without_room(key, levels.primitive, ghi::MAX_FRAMES_IN_FLIGHT as u64)
						{
							self.loader.release_mesh_levels(released, released_primitive);
							self.refreshed_lods.insert((released, released_primitive));
						}
					}
					self.mesh_residencies.load_finished(key, primitives);
				}
				VisibilityLoaderEvent::MeshLevelsUnavailable { key, error } => {
					self.mesh_residencies.unavailable(key);
					warn!(
						"Visibility finer detail levels of mesh {key:?} are unavailable; its instances keep their coarser levels. {error}"
					);
				}
				VisibilityLoaderEvent::MaterialReady(material, evaluation) => {
					self.adopt_material(material, evaluation);
					materials_changed = true;
				}
				VisibilityLoaderEvent::AssembledShaderReady(shader) => match shader {
					CompiledAssembledShader::Uber {
						variant,
						keys,
						pipeline,
						compact_pipeline,
					} => {
						self.adopt_uber_shader(
							variant,
							keys,
							UberShaderPayload {
								pipeline,
								compact_pipeline,
								name: if variant.translucent {
									"Translucent Uber Shader".into()
								} else {
									"Uber Shader".into()
								},
							},
						);
						materials_changed = true;
					}
					CompiledAssembledShader::Coverage { keys, pipelines } => {
						self.scene.render_info.coverage_pipelines = Some(pipelines);
						self.coverage_arms.publish(keys, ());
						self.refresh_materials(|material| material.coverage_arm.is_some());
						materials_changed = true;
					}
					CompiledAssembledShader::Displacement { keys, pipeline, layout } => {
						self.displacement_pass.create_set(frame, &layout, &self.geometry);
						self.scene.render_info.displacement_pipeline = Some(pipeline);
						self.displacement_arms.publish(keys, ());
						self.refresh_materials(|material| material.displacement.is_some());
						materials_changed = true;
					}
					CompiledAssembledShader::Lighting {
						pipeline,
						compact_pipeline,
						local_pipeline,
						local_compact_pipeline,
						gbuffer_layout,
					} => {
						self.scene.render_info.gbuffer_layout = Some(gbuffer_layout);
						self.scene.render_info.lighting_pipeline = Some(pipeline);
						self.scene.render_info.lighting_compact_pipeline = Some(compact_pipeline);
						self.scene.render_info.local_lighting_pipeline = Some(local_pipeline);
						self.scene.render_info.local_lighting_compact_pipeline = Some(local_compact_pipeline);
					}
				},
				VisibilityLoaderEvent::AssembledShaderUnavailable { kind, error } => match kind {
					AssembledShaderKind::Uber(variant) => {
						self.uber_shaders[variant.index()].abandon();
						materials_changed = true;
						error!(
							"The uber material evaluation shader {} is unavailable: {error}",
							variant.shader()
						);
					}
					AssembledShaderKind::Coverage => {
						self.coverage_arms.abandon();
						materials_changed = true;
						error!("The coverage shaders of the masked passes are unavailable: {error}");
					}
					AssembledShaderKind::Displacement => {
						self.displacement_arms.abandon();
						materials_changed = true;
						error!("The displacement shader is unavailable: {error}");
					}
					AssembledShaderKind::Lighting => {
						error!("The deferred lighting shader is unavailable, so no frame draws: {error}");
					}
				},
				VisibilityLoaderEvent::MaterialUnavailable { index } => {
					materials_changed |= self.readiness.set_material_drawable(index, false);
				}
				VisibilityLoaderEvent::SlotFailed(slot) => self.readiness.set_failed(slot),
				VisibilityLoaderEvent::TextureReady(texture) => materials_changed |= self.adopt_texture(frame, texture),
				VisibilityLoaderEvent::LightmapReady(lightmap) => {
					let slots = self
						.lightmaps
						.adopt(&lightmap.id, lightmap.holder, &lightmap.instances, lightmap.pages.len());
					match slots {
						Some(slots) => {
							for (&slot, page) in slots.iter().zip(lightmap.pages) {
								frame.write(&[self.scene.binder().texture_element("lightmaps", page, slot)]);
								// A slot keeps the page of the lightmap that last used it bound until another page takes
								// it, since a bound image can't be deleted.
								if let Some(replaced) = self.lightmap_pages[slot as usize].replace(page) {
									frame.delete_image(replaced);
								}
							}
							self.refresh_instance_lightmaps();
							instances_changed = true;
						}
						// A lightmap the world stopped naming while it loaded is never bound.
						None => {
							for page in lightmap.pages {
								frame.delete_image(page);
							}
						}
					}
				}
				VisibilityLoaderEvent::EnvironmentReady { id, environment } => {
					if self
						.environment
						.requested
						.as_ref()
						.is_some_and(|requested| requested.id == id)
					{
						self.environment.bind(environment);
					}
				}
				VisibilityLoaderEvent::TerrainReady { id, terrain } => {
					let mut changes = std::mem::take(&mut self.terrain_changes);
					self.terrains.adopt(&id, terrain, &mut changes);
					self.apply_terrain_changes(&mut changes, transforms);
					self.terrain_changes = changes;
					instances_changed = true;
				}
				VisibilityLoaderEvent::MeshUnavailable { key, error } => {
					// Nothing will make the mesh resident, so its renderables stop waiting; creating one again requests it again.
					let mut dropped = 0;
					while let Some(handle) = self.scene.renderables.waiter(key) {
						self.remove_mesh_instance(handle);
						dropped += 1;
					}
					if dropped > 0 {
						instances_changed = true;
					}
					self.rebaked_meshes.retain(|rebaked| *rebaked != key);
					warn!(
						"Visibility mesh {key:?} could not be loaded, so its {dropped} renderables are not drawn. The most likely cause is a missing or invalid mesh asset. Fix the asset, then create the renderables again. {error}"
					);
				}
				VisibilityLoaderEvent::Unavailable { resource, error } => {
					warn!("Visibility {resource} is unavailable: {error}");
				}
			}
		}
		self.resource_events = events;
		self.reload_rebaked_meshes();
		self.refresh_entity_lods();
		// Every replacement is in its slot now, so nothing binds the images it replaced.
		self.loader.delete_replaced_images(frame);
		if materials_changed {
			self.fail_undrawable_materials();
			self.rebuild_material_lists();
		}
		if instances_changed || materials_changed {
			self.instances_changed();
		}
		// The generated environment lights the scene until the scene selects one, from the frame after its first fill, so
		// nothing reads its maps before they hold light.
		if self.environment.requested.is_none()
			&& let Some(crate::rendering::EnvironmentMaps {
				irradiance: irradiance_image,
				specular: specular_image,
				intensity,
			}) = generated_environment
		{
			if self.environment.bound.specular_image != specular_image {
				self.environment.bind(ResidentEnvironment {
					irradiance_image,
					specular_image,
					sampler: self.loader.environment_sampler,
					// Generated light carries its own physical scale in `intensity`, so no requested lux rescales it.
					upward_illuminance: 0.0,
					intensity,
				});
			} else {
				if self.environment.bound.intensity != intensity {
					self.environment.bound.intensity = intensity;
					changed = true;
				}
			}
		}
		if self.environment.descriptors_dirty {
			changed = true;
			self.environment.descriptors_dirty = false;
			for sink_state in &self.sink_states {
				frame.write(
					&self
						.environment
						.bound
						.descriptor_writes(sink_state.render_pass.material_evaluation()),
				);
			}
			// Surfel and probe rays that miss see the same environment.
			if let Some(pool) = &self.surfel_pool {
				frame.write(&pool.environment_writes(self.environment.bound));
			}
			if let Some(volume) = &self.probe_volume {
				frame.write(&volume.environment_writes(self.environment.bound));
			}
		}
		changed || self.loader.has_pending_publications()
	}

	/// Gives every resident instance the rectangle the resident lightmap holds for it, after the lightmap changed.
	pub(super) fn refresh_instance_lightmaps(&mut self) {
		for entity in self.scene.scene_mesh_instances.iter_mut() {
			entity.lightmap = self.lightmaps.instance(entity.handle, entity.primitive);
		}
		self.instances_changed();
	}

	/// Publishes one texture the loader already transferred, and returns whether it is a material texture slot's first
	/// image and a loaded material samples it.
	pub(super) fn adopt_texture(&mut self, frame: &mut ghi::implementation::Frame, texture: ResidentTexture) -> bool {
		let ResidentTexture {
			id,
			array,
			index,
			image,
			photometry,
		} = texture;
		frame.write(&[self.scene.binder().texture_element(array.binding(), image, index)]);
		if array == TextureArray::IesProfile {
			self.adopt_ies_profile(id, index, photometry);
			return false;
		}
		// A finer image replacing a coarse one, or a texture whose materials still wait on other resources, changes no
		// material's readiness, so the material lists stay. When a masked material's coarse opacity mip refines to its
		// full mip chain, cached static VSM pages must redraw so alpha-tested foliage shadows sharpen instead of staying
		// baked from the 128x128 coarse mip.
		let became_ready = self.readiness.set_texture_ready(index, true);
		if !became_ready && self.virtual_shadow_maps.enabled() && self.masked_texture_slots.contains(&index) {
			self.virtual_shadow_maps.invalidate_all();
		}
		became_ready
	}

	/// Records IES profile `id`, resident in `ies_profiles` slot `index`, for the lights that name it, or reports a
	/// profile whose calibration the loader rejected.
	pub(super) fn adopt_ies_profile(
		&mut self,
		id: String,
		index: u32,
		photometry: Option<resource_management::resources::image::ImagePhotometry>,
	) {
		match photometry {
			Some(photometry) if photometry.intensity_scale_candela.is_finite() && photometry.intensity_scale_candela > 0.0 => {
				self.loaded_ies_profiles.insert(
					id,
					IesProfileTexture {
						profile_index: index,
						intensity_scale_candela: photometry.intensity_scale_candela,
					},
				);
			}
			_ if self.scene.lights.iter().any(|(_, light, _)| {
				light
					.local()
					.and_then(LocalEmission::ies_profile)
					.is_some_and(|profile| profile.resource_id() == id.as_str())
			}) =>
			{
				warn!(
					"Visibility IES profile is invalid: {id}. The most likely cause is that the image was not baked from a usable .ies file or has an invalid candela scale. See {}",
					crate::online_docs_url("use/lighting/local-lights#use-an-ies-profile")
				);
			}
			_ => {}
		}
	}

	/// Points the scene set at the application's vector fields and gives every material that reads fields the slots
	/// its names resolve to, whenever a field was created or removed or such a material loaded.
	///
	/// A removed field's image stays bound, which is harmless: its record in the table says no field holds the slot.
	pub(super) fn follow_fields(&mut self, frame: &mut ghi::implementation::Frame, fields: &Fields) -> bool {
		if self.fields_generation == Some(fields.generation()) {
			return false;
		}
		self.fields_generation = Some(fields.generation());

		let scene = self.scene.binder();
		let mut writes = SmallVec::<[ghi::DescriptorWrite; 8]>::new();
		writes.push(scene.buffer("vector_field_table", fields.table()));
		for (slot, image) in fields.images() {
			let array = match FieldKind::of_slot(slot) {
				FieldKind::Plane => "vector_fields_2d",
				FieldKind::Volume => "vector_fields_3d",
			};
			writes.push(scene.texture_element(array, image, FieldKind::image_index(slot)));
		}
		frame.write(&writes);

		for (material, names) in &self.material_fields {
			let slots = &mut self.materials[*material as usize].fields;
			// The shader generator refuses a graph that reads more fields than an entry holds.
			for (slot, name) in slots.iter_mut().zip(names) {
				*slot = fields.slot(name).unwrap_or(u32::MAX);
			}
		}
		if !self.material_fields.is_empty() {
			self.materials_copies_current = [false; ghi::MAX_FRAMES_IN_FLIGHT];
		}
		true
	}

	/// Adopts material metadata and its `evaluation` into the canonical table and wires its texture dependencies. A
	/// material the uber shaders evaluate becomes available once its phase's uber shader holds its arm.
	///
	/// Next, call [`Self::rebuild_material_lists`] once the frame's events are adopted.
	pub(super) fn adopt_material(&mut self, material: ResidentMaterial, evaluation: MaterialEvaluator<ghi::PipelineHandle>) {
		let ResidentMaterial {
			id,
			index,
			alpha_mode,
			double_sided,
			coverage_arm,
			impostor,
			decal,
			displacement,
			texture_slots: textures,
			parameters,
			hit_group,
			reads_backdrop,
			scatters,
			fields,
			..
		} = material;
		for shading in [&mut self.surfel_shading, &mut self.probe_shading].into_iter().flatten() {
			shading.set_material(index, hit_group.as_ref());
		}
		let (record, overflow) = MaterialData::describe(&textures, coverage_arm, alpha_mode);
		if overflow {
			warn!(
				"Visibility material {id} has too many texture slots. The most likely cause is that the material shader expects more textures than the visibility material data supports."
			);
		}
		self.materials[index as usize] = record;
		// A reloaded material may read other fields than before. Its slots are resolved with the next frame's fields.
		self.material_fields.retain(|(material, _)| *material != index);
		if !fields.is_empty() {
			self.material_fields.push((index, fields));
			self.fields_generation = None;
		}

		let name: Arc<str> = id.into();
		let covered = self.drawable(evaluation, alpha_mode, coverage_arm, displacement, &name);
		if matches!(alpha_mode, AlphaMode::Mask(_)) {
			self.masked_texture_slots.extend(textures.iter().flatten().copied());
		}
		self.readiness.set_material(index, textures.into_iter().flatten(), covered);
		let slot = index as usize;
		if slot >= self.loaded_materials.len() {
			self.loaded_materials.resize_with(slot + 1, || None);
		}
		self.material_parameters.adopt_material(index, name.clone(), parameters);
		self.loaded_materials[slot] = Some(LoadedMaterial {
			index,
			evaluation,
			name,
			alpha_mode,
			double_sided,
			coverage_arm,
			impostor,
			decal,
			displacement,
			reads_backdrop,
			scatters,
		});
		self.materials_copies_current = [false; ghi::MAX_FRAMES_IN_FLIGHT];
	}

	/// Returns whether `evaluation` can shade a material of `alpha_mode` now: always for its own pipeline, and for an arm
	/// once the uber shader of its phase and kind holds it.
	pub(super) fn covers(&self, evaluation: MaterialEvaluator<ghi::PipelineHandle>, alpha_mode: AlphaMode) -> bool {
		match evaluation {
			// Every per-material shader baked after a decal material holds its arm, and none lists its arms.
			MaterialEvaluator::Pipeline(_) | MaterialEvaluator::Embedded(_) => true,
			MaterialEvaluator::Arm(key) => {
				self.uber_shaders[UberVariant::of_arm(key, matches!(alpha_mode, AlphaMode::Blend)).index()].holds(Some(key))
			}
		}
	}

	/// Returns whether the published shaders draw a material: its evaluation shades it, the coverage shaders test it when
	/// it's masked, and the displacement shader moves it when it displaces. For each shader that lacks the material's
	/// arm, it bakes that shader again or reports the material.
	pub(super) fn drawable(
		&mut self,
		evaluation: MaterialEvaluator<ghi::PipelineHandle>,
		alpha_mode: AlphaMode,
		coverage_arm: Option<u32>,
		displacement: Option<MaterialDisplacement>,
		name: &str,
	) -> bool {
		let evaluated = self.covers(evaluation, alpha_mode);
		let tested = self.coverage_arms.holds(coverage_arm);
		let moved = self
			.displacement_arms
			.holds(displacement.map(|displacement| displacement.arm));
		// Only an arm can be uncovered: a material's own pipeline always shades it.
		if !evaluated && let MaterialEvaluator::Arm(key) = evaluation {
			self.rebake_or_report(
				MissingArm::Uber(UberVariant::of_arm(key, matches!(alpha_mode, AlphaMode::Blend))),
				name,
			);
		}
		if !tested {
			self.rebake_or_report(MissingArm::Coverage, name);
		}
		if !moved {
			self.rebake_or_report(MissingArm::Displacement, name);
		}
		evaluated && tested && moved
	}

	/// Makes every loaded material that `affected` selects available exactly when the published shaders draw it. A
	/// newly published shader refreshes the materials it may hold the arms of.
	///
	/// Next, call [`Self::rebuild_material_lists`] once the frame's events are adopted.
	pub(super) fn refresh_materials(&mut self, affected: impl Fn(&LoadedMaterial) -> bool) {
		for slot in 0..self.loaded_materials.len() {
			let Some(material) = self.loaded_materials[slot].as_ref().filter(|material| affected(material)) else {
				continue;
			};
			let (index, name) = (material.index, material.name.clone());
			let (evaluation, alpha_mode) = (material.evaluation, material.alpha_mode);
			let (coverage_arm, displacement) = (material.coverage_arm, material.displacement);
			let drawable = self.drawable(evaluation, alpha_mode, coverage_arm, displacement, &name);
			self.readiness.set_material_drawable(index, drawable);
		}
	}

	/// Marks every loaded material as failed when a shader it needs lacks its arm and isn't on its way, so nothing waits
	/// for a material no later shader will draw.
	fn fail_undrawable_materials(&mut self) {
		for material in self.loaded_materials.iter().flatten() {
			let displacement = material.displacement.map(|displacement| displacement.arm);
			let evaluation_failed = match material.evaluation {
				MaterialEvaluator::Pipeline(_) | MaterialEvaluator::Embedded(_) => false,
				MaterialEvaluator::Arm(key) => {
					let variant = UberVariant::of_arm(key, matches!(material.alpha_mode, AlphaMode::Blend));
					self.uber_shaders[variant.index()].failed(Some(key))
				}
			};
			if evaluation_failed
				|| self.coverage_arms.failed(material.coverage_arm)
				|| self.displacement_arms.failed(displacement)
			{
				self.readiness.set_failed(FailedSlot::Material(material.index));
			}
		}
	}

	/// Publishes the newly compiled uber shader of `variant`, and makes every material of the variant available
	/// exactly when the shader holds its arm.
	///
	/// Next, call [`Self::rebuild_material_lists`] once the frame's events are adopted.
	pub(super) fn adopt_uber_shader(&mut self, variant: UberVariant, keys: Box<[u32]>, payload: UberShaderPayload) {
		self.uber_shaders[variant.index()].publish(keys, payload);
		self.refresh_materials(|material| match material.evaluation {
			MaterialEvaluator::Arm(key) => UberVariant::of_arm(key, matches!(material.alpha_mode, AlphaMode::Blend)) == variant,
			MaterialEvaluator::Pipeline(_) | MaterialEvaluator::Embedded(_) => false,
		});
	}

	/// Handles a material whose arm a shared shader lacks: dev builds rebake from stored materials; release builds log an error.
	///
	/// While the shader is loading or rebaking for another material, its arrival rechecks the materials instead.
	fn rebake_or_report(&mut self, missing: MissingArm, material: &str) {
		let arms_loading = match missing {
			MissingArm::Uber(variant) => self.uber_shaders[variant.index()].is_loading(),
			MissingArm::Coverage => self.coverage_arms.is_loading(),
			MissingArm::Displacement => self.displacement_arms.is_loading(),
		};
		if arms_loading {
			return;
		}
		#[cfg(debug_assertions)]
		{
			let _ = material;
			match missing {
				MissingArm::Uber(variant) => {
					self.uber_shaders[variant.index()].start_loading();
					self.loader.rebake_uber_shader(variant);
				}
				MissingArm::Coverage => {
					self.coverage_arms.start_loading();
					self.loader.rebake_coverage_shaders();
				}
				MissingArm::Displacement => {
					self.displacement_arms.start_loading();
					self.loader.rebake_displacement_shader();
				}
			}
		}
		#[cfg(not(debug_assertions))]
		{
			let (cause, docs_path) = match missing {
				MissingArm::Uber(_) => (
					"the uber material evaluation shaders were baked before this material",
					"use/resources/bake#choose-how-materials-are-evaluated",
				),
				MissingArm::Coverage => (
					"the masked passes' coverage shaders were baked before this masked material",
					"use/resources/bake",
				),
				MissingArm::Displacement => (
					"the displacement shader was baked before this displacing material",
					"use/resources/bake",
				),
			};
			error!(
				"Visibility material {material} is not drawn. The most likely cause is that {cause}. Bake the resources again with `beld bake`. See {}.",
				crate::online_docs_url(docs_path)
			);
		}
	}

	/// Rebuilds the opaque and transparent material evaluation lists and gives every ready material its evaluation slot.
	///
	/// Materials whose programs differ only in the textures they bind request equal pipelines, which the pipeline
	/// manager compiles once, so grouping ready materials by pipeline finds them without comparing programs. Each
	/// group gets one slot in the list of its phase, and each phase records one dispatch per slot it draws instead of
	/// one per material. A
	/// material that isn't ready keeps [`NO_EVALUATION`]; no admitted instance uses it.
	///
	/// The transparent phase's list, and in the uber modes the opaque phase's too, holds the phase's uber shaders alone,
	/// the translucent materials' after the others', and a ready material's table entry holds its arm key, which its
	/// shader matches.
	pub(super) fn rebuild_material_lists(&mut self) {
		let render_info = &mut self.scene.render_info;
		render_info.opaque_evaluations.clear();
		render_info.transparent_evaluations.clear();
		self.material_evaluations.fill(NO_EVALUATION);
		self.materials_copies_current = [false; ghi::MAX_FRAMES_IN_FLIGHT];
		// An instance's evaluation slot comes from these lists.
		self.instances_stale = true;
		// Each phase's uber shader evaluates every ready material keyed into it, so it reads the backdrop when any of them
		// does. Every mode keys blended materials into the transparent phase's uber shaders.
		let mut reads_backdrop = false;
		let mut scatters = false;
		let mut translucent = false;
		let deferred = self.settings.features().material_evaluation == MaterialEvaluationMode::Deferred;
		for material in self.loaded_materials.iter().flatten() {
			if let MaterialEvaluator::Arm(key) = material.evaluation
				&& self.readiness.is_material_ready(material.index)
			{
				// Deferred opaque surface shaders dispatch on dense `0..N-1` indices into `BACKGROUND`'s sorted arm table.
				let evaluation = if deferred && !matches!(material.alpha_mode, AlphaMode::Blend) {
					self.uber_shaders[UberVariant::BACKGROUND.index()]
						.index_of(key)
						.unwrap_or(key)
				} else {
					key
				};
				self.material_evaluations[material.index as usize] = evaluation;
				reads_backdrop |= material.reads_backdrop;
				scatters |= material.scatters;
				translucent |= (key & 1) != 0;
			}
		}
		// `UberVariant::ALL` lists each phase's translucent shader after its other one. A shader the mode doesn't
		// load stays `None`.
		for variant in UberVariant::ALL {
			// Deferred opaque surface shaders only write the G-buffer, so all opaque materials share one draw.
			if deferred && !variant.transparent && variant.translucent {
				continue;
			}
			let Some(shader) = self.uber_shaders[variant.index()].payload() else {
				continue;
			};
			// The opaque phase's translucent shader leaves the background to the other one, so it waits for it.
			if variant.translucent
				&& !variant.transparent
				&& self.uber_shaders[UberVariant::BACKGROUND.index()].payload().is_none()
			{
				continue;
			}
			let evaluations = if variant.transparent {
				&mut render_info.transparent_evaluations
			} else {
				&mut render_info.opaque_evaluations
			};
			evaluations.push(MaterialEvaluation {
				name: shader.name.clone(),
				index: variant.evaluation_index(),
				pipeline: shader.pipeline,
				compact_pipeline: shader.compact_pipeline,
				reads_backdrop,
				scatters,
				translucent: variant.translucent || (deferred && !variant.transparent && translucent),
			});
		}
		if self.settings.features().material_evaluation.assembles_materials() {
			return;
		}
		// The availability graph combines pipeline and texture readiness before a material reaches an evaluation.
		let mut ready = self
			.loaded_materials
			.iter()
			.flatten()
			.filter(|material| self.readiness.is_material_ready(material.index))
			.filter_map(|material| match material.evaluation {
				MaterialEvaluator::Pipeline(pipeline) => Some((pipeline, material)),
				MaterialEvaluator::Arm(_) | MaterialEvaluator::Embedded(_) => None,
			})
			.collect::<Vec<_>>();
		ready.sort_unstable_by_key(|(pipeline, material)| (*pipeline, material.index));
		for (evaluation_index, materials) in ready.chunk_by(|(left, _), (right, _)| left == right).enumerate() {
			let evaluation_index = evaluation_index as u32;
			for (_, material) in materials {
				self.material_evaluations[material.index as usize] = evaluation_index;
			}
			// Only opaque materials have pipelines of their own.
			let (pipeline, first) = materials[0];
			render_info.opaque_evaluations.push(MaterialEvaluation {
				name: match materials.len() {
					1 => first.name.clone(),
					count => format!("{} and {} more", first.name, count - 1).into(),
				},
				index: evaluation_index,
				pipeline,
				compact_pipeline: None,
				// Materials that share a pipeline share their program, so the first one speaks for the slot.
				reads_backdrop: first.reads_backdrop,
				scatters: first.scatters,
				translucent: false,
			});
		}
	}
}
