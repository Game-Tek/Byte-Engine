//! Adopting what the loader made resident: textures, IES profiles, materials and their coverage and uber shaders, and
//! the material lists draws read.

use super::*;

impl VisibilityPipelineManager {
	/// Finishes renderer-specific adoption of loaded resources and publishes only fully usable ones.
	///
	/// `generated_environment` holds the maps of the environment the scene background generates, such as the atmosphere
	/// sky's, once a frame filled them. It lights the scene while the scene selects no [`Environment`].
	pub(super) fn adopt_resource_completions(
		&mut self,
		frame: &mut ghi::implementation::Frame,
		transforms: &ShownTransforms,
		generated_environment: Option<crate::rendering::EnvironmentMaps>,
	) {
		let mut events = std::mem::take(&mut self.resource_events);
		self.loader.update(frame, &mut events);
		// Every event changes what some instance draws: a mesh, a level, a material, a texture, or a lightmap. A level
		// that arrives or leaves changes only its own primitive's instances, which are picked again without a rebuild.
		if events.iter().any(|event| {
			!matches!(
				event,
				VisibilityLoaderEvent::MeshLevelsLoaded { .. } | VisibilityLoaderEvent::MeshLevelsUnavailable { .. }
			)
		}) {
			self.instances_changed();
		}
		// Material readiness changes rebuild the material lists once, after every event of the frame.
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
				VisibilityLoaderEvent::UberShaderReady { variant, keys, pipeline } => {
					self.adopt_uber_shader(
						variant,
						UberShader {
							keys,
							pipeline,
							name: if variant.translucent {
								"Translucent Uber Shader".into()
							} else {
								"Uber Shader".into()
							},
						},
					);
					materials_changed = true;
				}
				VisibilityLoaderEvent::CoverageShadersReady { keys, pipelines } => {
					self.scene.render_info.coverage_pipelines = Some(pipelines);
					self.coverage_arms.publish(keys);
					self.refresh_materials(|material| material.coverage_arm.is_some());
					materials_changed = true;
				}
				VisibilityLoaderEvent::CoverageShadersUnavailable { error } => {
					self.coverage_arms.abandon();
					error!("The coverage shaders of the masked passes are unavailable: {error}");
				}
				VisibilityLoaderEvent::DisplacementShaderReady { keys, pipeline } => {
					self.scene.render_info.displacement_pipeline = Some(pipeline);
					self.displacement_arms.publish(keys);
					self.refresh_materials(|material| material.displacement.is_some());
					materials_changed = true;
				}
				VisibilityLoaderEvent::DisplacementShaderUnavailable { error } => {
					self.displacement_arms.abandon();
					error!("The displacement shader is unavailable: {error}");
				}
				VisibilityLoaderEvent::LightingShaderReady {
					pipeline,
					local_pipeline,
				} => {
					self.scene.render_info.lighting_pipeline = Some(pipeline);
					self.scene.render_info.local_lighting_pipeline = Some(local_pipeline);
				}
				VisibilityLoaderEvent::LightingShaderUnavailable { error } => {
					error!("The deferred lighting shader is unavailable, so no frame draws: {error}");
				}
				VisibilityLoaderEvent::UberShaderUnavailable { variant, error } => {
					self.uber_shaders_loading[variant.index()] = false;
					error!(
						"The uber material evaluation shader {} is unavailable: {error}",
						variant.shader()
					);
				}
				VisibilityLoaderEvent::MaterialUnavailable { index } => {
					self.availability.set_key_available(&Availability::Material(index), false);
					materials_changed = true;
				}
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
				}
				VisibilityLoaderEvent::MeshUnavailable { key, error } => {
					// Nothing will make the mesh resident, so its renderables stop waiting; creating one again requests it again.
					let mut dropped = 0;
					while let Some(handle) = self.scene.renderables.waiter(key) {
						self.remove_mesh_instance(handle);
						dropped += 1;
					}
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
		self.refresh_entity_lods();
		// Every replacement is in its slot now, so nothing binds the images it replaced.
		self.loader.delete_replaced_images(frame);
		if materials_changed {
			self.rebuild_material_lists();
		}
		// The generated environment lights the scene until the scene selects one, from the frame after its first fill, so
		// nothing reads its maps before they hold light.
		if self.environment.requested.is_none()
			&& let Some(crate::rendering::EnvironmentMaps {
				irradiance: irradiance_image,
				specular: specular_image,
			}) = generated_environment
		{
			if self.environment.bound.specular_image != specular_image {
				self.environment.bind(ResidentEnvironment {
					irradiance_image,
					specular_image,
					sampler: self.loader.environment_sampler,
					// Generated light is physical already, so no requested lux rescales it.
					upward_illuminance: 0.0,
				});
			}
		}
		if self.environment.descriptors_dirty {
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
	}

	/// Gives every resident instance the rectangle the resident lightmap holds for it, after the lightmap changed.
	pub(super) fn refresh_instance_lightmaps(&mut self) {
		for entity in self.scene.render_entities.iter_mut() {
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
		// Decals name their images by ID, and a material may have loaded one before any decal asked for it.
		self.resident_textures.insert(id, index);
		let texture = self.availability.get_or_insert(Availability::Texture(index), false);
		// A finer image replacing a coarse one changes no material's readiness, so the material lists stay.
		if self.availability.is_ready(texture) {
			return false;
		}
		self.availability.set_available(texture, true);
		self.loaded_materials
			.iter()
			.flatten()
			.any(|material| material.texture_indices.contains(&index))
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
					crate::online_docs_url("use/lighting#use-an-ies-profile")
				);
			}
			_ => {}
		}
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
			displacement,
			texture_slots: textures,
			parameters,
			hit_group,
			reads_backdrop,
			scatters,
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

		let name: Arc<str> = id.into();
		let covered = self.drawable(evaluation, alpha_mode, coverage_arm, displacement, &name);
		let texture_indices = textures.into_iter().flatten().collect::<Vec<_>>();
		let material = self.availability.get_or_insert(Availability::Material(index), false);
		// Keep the material unavailable while replacing its dependency set so renderables cannot observe a
		// transiently complete branch.
		self.availability.set_available(material, false);
		self.availability.clear_dependencies(material).expect(
			"Visibility material dependencies could not be replaced. The most likely cause is a stale material availability handle.",
		);
		for texture_index in &texture_indices {
			let texture = self.availability.get_or_insert(Availability::Texture(*texture_index), false);
			self.availability.add_dependency(material, texture).expect(
				"Visibility material dependency could not be registered. The most likely cause is a cyclic or stale resource relationship.",
			);
		}
		self.availability.set_available(material, covered);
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
			displacement,
			texture_indices,
			reads_backdrop,
			scatters,
		});
		self.materials_copies_current = [false; ghi::MAX_FRAMES_IN_FLIGHT];
	}

	/// Returns whether `evaluation` can shade a material of `alpha_mode` now: always for its own pipeline, and for an arm
	/// once the uber shader of its phase and kind holds it.
	pub(super) fn covers(&self, evaluation: MaterialEvaluator<ghi::PipelineHandle>, alpha_mode: AlphaMode) -> bool {
		match evaluation {
			MaterialEvaluator::Pipeline(_) => true,
			MaterialEvaluator::Arm(key) => self.uber_shaders
				[UberVariant::of_arm(key, matches!(alpha_mode, AlphaMode::Blend)).index()]
			.as_ref()
			.is_some_and(|shader| shader.keys.binary_search(&key).is_ok()),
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
			self.uncovered(UberVariant::of_arm(key, matches!(alpha_mode, AlphaMode::Blend)), name);
		}
		if !tested {
			self.untested(name);
		}
		if !moved {
			self.unmoved(name);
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
			self.availability.set_key_available(&Availability::Material(index), drawable);
		}
	}

	/// Handles a displacing material whose arm the displacement shader lacks. Development builds bake it again from
	/// every material the store holds; release builds can't, so they report the material.
	///
	/// While the displacement shader is loading, or baking again for another material, its arrival checks the
	/// materials again instead.
	pub(super) fn unmoved(&mut self, material: &str) {
		if self.displacement_arms.is_loading() {
			return;
		}
		#[cfg(debug_assertions)]
		{
			let _ = material;
			self.displacement_arms.start_loading();
			self.loader.rebake_displacement_shader();
		}
		#[cfg(not(debug_assertions))]
		error!(
			"Visibility material {material} is not drawn. The most likely cause is that the displacement shader was baked before this displacing material. Bake the resources again with `beld bake`. See {}.",
			crate::online_docs_url("use/resources/bake")
		);
	}

	/// Handles a masked material whose arm the coverage shaders lack. Development builds bake them again from every
	/// material the store holds; release builds can't, so they report the material.
	///
	/// While the coverage shaders are loading, or baking again for another material, their arrival checks the materials
	/// again instead.
	pub(super) fn untested(&mut self, material: &str) {
		if self.coverage_arms.is_loading() {
			return;
		}
		#[cfg(debug_assertions)]
		{
			let _ = material;
			self.coverage_arms.start_loading();
			self.loader.rebake_coverage_shaders();
		}
		#[cfg(not(debug_assertions))]
		error!(
			"Visibility material {material} is not drawn. The most likely cause is that the masked passes' coverage shaders were baked before this masked material. Bake the resources again with `beld bake`. See {}.",
			crate::online_docs_url("use/resources/bake")
		);
	}

	/// Publishes the newly compiled uber `shader` of `variant`, and makes every material of the variant available
	/// exactly when the shader holds its arm.
	///
	/// Next, call [`Self::rebuild_material_lists`] once the frame's events are adopted.
	pub(super) fn adopt_uber_shader(&mut self, variant: UberVariant, shader: UberShader) {
		self.uber_shaders[variant.index()] = Some(shader);
		self.uber_shaders_loading[variant.index()] = false;
		self.refresh_materials(|material| match material.evaluation {
			MaterialEvaluator::Arm(key) => UberVariant::of_arm(key, matches!(material.alpha_mode, AlphaMode::Blend)) == variant,
			MaterialEvaluator::Pipeline(_) => false,
		});
	}

	/// Handles a material whose arm the uber shader of its `variant` lacks. Development builds bake the shader
	/// again from every material the store holds; release builds can't, so they report the material.
	///
	/// While the variant's shader is loading, or baking again for another material, its arrival checks the materials
	/// again instead.
	pub(super) fn uncovered(&mut self, variant: UberVariant, material: &str) {
		let phase = variant.index();
		if self.uber_shaders_loading[phase] {
			return;
		}
		#[cfg(debug_assertions)]
		{
			let _ = material;
			self.uber_shaders_loading[phase] = true;
			self.loader.rebake_uber_shader(variant);
		}
		#[cfg(not(debug_assertions))]
		error!(
			"Visibility material {material} is not drawn. The most likely cause is that the uber material evaluation shaders were baked before this material. Bake the resources again with `beld bake`. See {}.",
			crate::online_docs_url("use/resources/bake#choose-how-materials-are-evaluated")
		);
	}

	/// Rebuilds the opaque and transparent material evaluation lists and gives every ready material its evaluation slot.
	///
	/// Materials whose programs differ only in the textures they bind request equal pipelines, which the pipeline
	/// manager compiles once, so grouping ready materials by pipeline finds them without comparing programs. Each
	/// group gets one slot in the list of its phase, and each phase records one dispatch per slot it draws instead of
	/// one per material. A
	/// material that isn't ready keeps [`NO_EVALUATION`]; no admitted instance uses it.
	///
	/// In the uber mode, each phase's list holds its uber shaders alone, the translucent materials' after the others',
	/// and a ready material's table entry holds its arm key, which its shader matches.
	pub(super) fn rebuild_material_lists(&mut self) {
		let render_info = &mut self.scene.render_info;
		render_info.opaque_evaluations.clear();
		render_info.transparent_evaluations.clear();
		self.material_evaluations.fill(NO_EVALUATION);
		self.materials_copies_current = [false; ghi::MAX_FRAMES_IN_FLIGHT];
		// An instance's evaluation slot comes from these lists.
		self.instances_stale = true;
		if self.settings.features().material_evaluation.assembles_materials() {
			// Each phase's uber shader evaluates every ready material, so it reads the backdrop when any of them does.
			let mut reads_backdrop = false;
			let mut scatters = false;
			for material in self.loaded_materials.iter().flatten() {
				if let MaterialEvaluator::Arm(key) = material.evaluation
					&& self.availability.is_key_ready(&Availability::Material(material.index))
				{
					self.material_evaluations[material.index as usize] = key;
					reads_backdrop |= material.reads_backdrop;
					scatters |= material.scatters;
				}
			}
			let deferred = self.settings.features().material_evaluation == MaterialEvaluationMode::Deferred;
			// `UberVariant::ALL` lists each phase's translucent shader after its other one.
			for variant in UberVariant::ALL {
				// Deferred opaque surface shaders only write the G-buffer, so all opaque materials share one draw.
				if deferred && !variant.transparent && variant.translucent {
					continue;
				}
				let Some(shader) = &self.uber_shaders[variant.index()] else {
					continue;
				};
				// The opaque phase's translucent shader leaves the background to the other one, so it waits for it.
				if variant.translucent && !variant.transparent && self.uber_shaders[UberVariant::BACKGROUND.index()].is_none() {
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
					reads_backdrop,
					scatters,
				});
			}
			return;
		}
		// The availability graph combines pipeline and texture readiness before a material reaches an evaluation.
		let mut ready = self
			.loaded_materials
			.iter()
			.flatten()
			.filter(|material| self.availability.is_key_ready(&Availability::Material(material.index)))
			.filter_map(|material| match material.evaluation {
				MaterialEvaluator::Pipeline(pipeline) => Some((pipeline, material)),
				MaterialEvaluator::Arm(_) => None,
			})
			.collect::<Vec<_>>();
		ready.sort_unstable_by_key(|(pipeline, material)| (*pipeline, material.index));
		for (evaluation_index, materials) in ready.chunk_by(|(left, _), (right, _)| left == right).enumerate() {
			let evaluation_index = evaluation_index as u32;
			for (_, material) in materials {
				self.material_evaluations[material.index as usize] = evaluation_index;
			}
			// The loader specializes every pipeline for its material's phase, so a slot belongs to one phase.
			let (pipeline, first) = materials[0];
			let evaluations = if matches!(first.alpha_mode, AlphaMode::Blend) {
				&mut render_info.transparent_evaluations
			} else {
				&mut render_info.opaque_evaluations
			};
			evaluations.push(MaterialEvaluation {
				name: match materials.len() {
					1 => first.name.clone(),
					count => format!("{} and {} more", first.name, count - 1).into(),
				},
				index: evaluation_index,
				pipeline,
				// Materials that share a pipeline share their program, so the first one speaks for the slot.
				reads_backdrop: first.reads_backdrop,
				scatters: first.scatters,
			});
		}
	}
}
