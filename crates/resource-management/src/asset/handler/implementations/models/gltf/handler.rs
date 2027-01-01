use super::*;
use crate::asset::{handler::implementations::models::model_holds, import::Outline};

/// The `GLTFAssetHandler` struct provides the glTF boundary used to bake renderable meshes, skeletal clips, materials, and images.
///
/// Generated materials target the asset manager's
/// [`ProgramGenerator`](crate::shader::program::ProgramGenerator).
#[derive(Default)]
pub struct GLTFAssetHandler {
	lightmap_uvs: bool,
}

impl GLTFAssetHandler {
	/// Returns this handler set to give every unskinned primitive lightmap UVs when `enabled`, unless the model's BEAD
	/// file sets `lightmap_uvs.enabled` to `false`.
	///
	/// The engine's default bake configuration enables it when the bake builds in baked GI, so lightmaps can bake
	/// the model's meshes.
	pub fn with_lightmap_uvs(mut self, enabled: bool) -> Self {
		self.lightmap_uvs = enabled;
		self
	}

	/// Packs glTF primitives through the shared mesh processor, naming each primitive's material by its slot.
	///
	/// The work is synchronous, so it yields between primitives to let futures joined with it, such as the material
	/// bakes, keep dispatching and collecting their work.
	async fn process_geometry<'a>(
		url: ResourceId<'_>,
		buffers: &[Cow<'_, [u8]>],
		vertex_layout: Vec<VertexComponent>,
		skeleton: Option<Link<SkeletonModel>>,
		skin_bindings: Vec<SkinBinding>,
		primitives: &[(gltf::Primitive<'a>, math::Matrix, Option<u32>, Option<u32>)],
		material_slots: &[usize],
		settings: MeshSettings,
	) -> Result<MeshProcessorSession, LoadErrors> {
		let skin_joint_counts = skin_bindings.iter().map(|skin| skin.entries.len()).collect::<Vec<_>>();
		let mut mesh_processor = MeshProcessorSession::new(vertex_layout, skeleton, skin_bindings, settings);

		for ((primitive, transform, transform_node, skin), material_slot) in primitives.iter().zip(material_slots) {
			validate_gltf_flattened_animation_transform(*transform, *transform_node).map_err(|error| {
				log::error!("Failed to import glTF animated mesh transform '{}': {error}", url.as_ref());
				LoadErrors::FailedToProcess
			})?;
			// A mesh may be instanced by both skinned and rigid nodes; rigid instances deliberately ignore complete skin
			// streams.
			if skin.is_some() {
				validate_gltf_skin_attribute_sets(primitive).map_err(|error| {
					log::error!("Failed to import glTF vertex layout '{}': {error}", url.as_ref());
					LoadErrors::FailedToProcess
				})?;
			}

			let source = GltfPrimitiveSource {
				primitive,
				buffers,
				material_slot: *material_slot,
				transform: *transform,
				transform_node: *transform_node,
				skin: *skin,
				skin_joint_count: skin.map(|skin| skin_joint_counts[skin as usize]),
			};
			mesh_processor.push_primitive(&source).map_err(|error| {
				match error {
					MeshPrimitiveProcessingError::Source(error) => {
						log::error!("Failed to import glTF mesh '{}': {error}", url.as_ref());
					}
					MeshPrimitiveProcessingError::Processing(error) => {
						log::error!("Failed to process glTF mesh '{}': {error}", url.as_ref());
					}
				}
				LoadErrors::FailedToProcess
			})?;
			crate::r#async::yield_now().await;
		}

		Ok(mesh_processor)
	}

	/// Imports the mesh hierarchy, skins, materials, and primitives of a glTF, or of its node `part`, and stores the
	/// mesh under `url`. `source_id` is the glTF itself.
	async fn store_selected_mesh<'a>(
		&self,
		context: BakeContext<'_>,
		url: ResourceId<'_>,
		source_id: ResourceId<'_>,
		spec: Option<&serde_json::Value>,
		gltf: &'a gltf::Gltf,
		buffers: &[Cow<'_, [u8]>],
		part: Option<&str>,
	) -> Result<(), LoadErrors> {
		let (settings, impostor) = mesh_settings(spec, self.lightmap_uvs)
			.and_then(|settings| Ok((settings, impostor_settings(spec)?)))
			.map_err(|error| {
				log::error!(
					"Failed to read glTF mesh settings '{}': {error}. The most likely cause is a mistyped `lods`, `lightmap_uvs`, or `impostor` object in the asset's BEAD file.",
					url.as_ref()
				);
				LoadErrors::FailedToProcess
			})?;
		if matches!(crate::asset::authored_level_pattern(spec), Ok(Some(_))) {
			log::error!(
				"glTF asset '{}' sets `lods.authored`, but only FBX models read authored detail levels. The most likely cause is a directory `.bead` meant for FBX models that also applies to this one. Move the setting to a directory or sidecar that only FBX models read.",
				url.as_ref()
			);
			return Err(LoadErrors::FailedToProcess);
		}
		let mut graph = import_gltf_node_graph(gltf).map_err(|error| {
			log::error!("Failed to import glTF node hierarchy '{}': {error}", url.as_ref());
			LoadErrors::FailedToProcess
		})?;
		declare_root_bone(&context, spec, &mut graph.skeleton)?;
		let GltfSelection {
			nodes: mut flat_tree,
			to_mesh,
		} = select_gltf_nodes(&context, url, gltf, &graph, part)?;

		let mut skin_bindings = Vec::new();
		let mut skin_binding_by_node = HashMap::new();
		// A hull node's geometry bakes into its hull set, never into the mesh.
		flat_tree.retain(|node| gltf_hull_set(node).is_none());
		let vertex_layout = gltf_vertex_layout(&flat_tree);
		for node in &flat_tree {
			if node.mesh().is_none() || node.skin().is_none() || skin_binding_by_node.contains_key(&node.index()) {
				continue;
			}
			let binding = import_gltf_skin_binding(node, buffers, &graph).map_err(|error| {
				log::error!("Failed to import glTF skin binding '{}': {error}", url.as_ref());
				LoadErrors::FailedToProcess
			})?;
			let binding_index = skin_bindings.len() as u32;
			skin_bindings.push(binding);
			skin_binding_by_node.insert(node.index(), binding_index);
		}

		// A part is a rigid mesh, which no clip of its model poses.
		let retain_skeleton = part.is_none() && (!skin_bindings.is_empty() || gltf.animations().next().is_some());
		let primitives_and_transform = flat_tree
			.iter()
			.filter_map(|node| {
				let mesh = node.mesh()?;
				let transform = to_mesh * graph.source_global_transforms[node.index()];
				// Retaining the dense node lets CPU animation drive both skinned and rigid primitives.
				let transform_node = retain_skeleton.then_some(graph.source_to_dense[node.index()]);
				let skin = skin_binding_by_node.get(&node.index()).copied();
				Some(
					mesh.primitives()
						.map(move |primitive| (primitive, transform, transform_node, skin)),
				)
			})
			.flatten()
			.collect::<Vec<_>>();
		let skeleton = if retain_skeleton {
			let skeleton_id = generated_skeleton_id(source_id.get_base().as_ref());
			Some(store_model::<SkeletonModel>(context, &skeleton_id, graph.skeleton, &[]).await?)
		} else {
			None
		};
		// Geometry doesn't depend on material contents, so it is packed while the material textures and shaders bake on
		// the worker pool, and the resolved materials are attached when the mesh is committed.
		let (unique_materials, material_slots) =
			unique_gltf_materials(primitives_and_transform.iter().map(|(primitive, ..)| primitive.material()));
		let (materials, mesh) = std::future::join!(
			async {
				match part {
					Some(_) => bake_part_materials(context, spec, source_id, &unique_materials).await,
					None => resolve_gltf_materials(context, spec, url, gltf, &unique_materials).await,
				}
			},
			Self::process_geometry(
				url,
				buffers,
				vertex_layout,
				skeleton,
				skin_bindings,
				&primitives_and_transform,
				&material_slots,
				settings,
			),
		)
		.await;

		let (materials, mesh) = (materials?, mesh?);
		commit_model_mesh(context, url, impostor, mesh, &materials).await
	}
}

/// Selects the nodes `url` is made of: the glTF's scenes, or its node `part` and everything under it.
fn select_gltf_nodes<'a>(
	context: &BakeContext<'_>,
	url: ResourceId<'_>,
	gltf: &'a gltf::Gltf,
	graph: &GltfNodeGraph,
	part: Option<&str>,
) -> Result<GltfSelection<'a>, LoadErrors> {
	match part {
		Some(name) => GltfSelection::part(gltf, graph, name).map_err(|problem| {
			mesh_part_error(context, url, format_args!("its model's node '{name}' can't be a part: {problem}"))
		}),
		None => Ok(GltfSelection::scenes(gltf)),
	}
}

/// Bakes the hull set `set` of a glTF, or of its node `part`: one piece per hull node of that name, or one piece
/// generated from the geometry the mesh draws when the sidecar asks for it.
async fn store_gltf_hull(
	context: BakeContext<'_>,
	url: ResourceId<'_>,
	spec: Option<&serde_json::Value>,
	gltf: &gltf::Gltf,
	buffers: &[Cow<'_, [u8]>],
	set: &str,
	part: Option<&str>,
) -> Result<(), LoadErrors> {
	let graph = import_gltf_node_graph(gltf).map_err(|error| {
		log::error!("Failed to import glTF node hierarchy '{}': {error}", url.as_ref());
		LoadErrors::FailedToProcess
	})?;
	// The same nodes in the same order as the mesh bake walks them, so pieces keep the file's order.
	let GltfSelection { nodes, to_mesh } = select_gltf_nodes(&context, url, gltf, &graph, part)?;
	let (hull_nodes, render_nodes): (Vec<_>, Vec<_>) = nodes.iter().partition(|node| gltf_hull_set(node).is_some());
	let described: Vec<HullNode<'_>> = hull_nodes
		.iter()
		.map(|node| HullNode {
			name: node.name().unwrap_or_default(),
			set: gltf_hull_set(node).unwrap_or_default(),
			skinned: node.skin().is_some(),
		})
		.collect();

	// Appends every position of the node's geometry, in the mesh's space.
	let positions_of = |node: &gltf::Node<'_>, positions: &mut Vec<Point<ModelSpace>>| -> Result<(), GltfImportError> {
		let Some(mesh) = node.mesh() else { return Ok(()) };
		let transform = to_mesh * graph.source_global_transforms[node.index()];
		for primitive in mesh.primitives() {
			let reader = primitive.reader(|buffer| Some(&buffers[buffer.index()]));
			let read = reader.read_positions().ok_or(GltfImportError::MissingPositions)?;
			positions.extend(
				read.map(|position| Point::from_maths(transform * Point::<ModelSpace>::from_array(position).into_maths())),
			);
		}
		Ok(())
	};

	bake_hull_set(
		context,
		url,
		spec,
		set,
		&described,
		|index, positions| positions_of(hull_nodes[index], positions),
		|positions| render_nodes.iter().try_for_each(|node| positions_of(node, positions)),
	)
	.await
}

impl AssetHandler for GLTFAssetHandler {
	fn can_handle(&self, r#type: &str) -> bool {
		r#type == "gltf" || r#type == "glb" || r#type.eq_ignore_ascii_case(MESH_PART_ASSET_TYPE)
	}

	fn imports(&self) -> &'static [&'static str] {
		&["glb", "gltf"]
	}

	fn outline(&self, name: ResourceId<'_>, bytes: &[u8]) -> Result<Outline, String> {
		let (gltf, _) = parse_gltf(name, bytes).map_err(|_| {
			"The most likely cause is a damaged file, or one that isn't glTF 2.0. Export the model again.".to_string()
		})?;
		let buffers = gltf.buffers().filter_map(|buffer| match buffer.source() {
			gltf::buffer::Source::Uri(uri) => Some(uri),
			gltf::buffer::Source::Bin => None,
		});
		let images = gltf.images().filter_map(|image| match image.source() {
			gltf::image::Source::Uri { uri, .. } => Some(uri),
			gltf::image::Source::View { .. } => None,
		});
		let files = buffers
			.chain(images)
			.filter(|uri| !uri.starts_with("data:"))
			// A name that isn't UTF-8 once decoded names no asset, so its file is reported as missing.
			.map(|uri| urlencoding::decode(uri).map_or_else(|_| uri.to_string(), std::borrow::Cow::into_owned))
			.collect();
		Ok(Outline {
			plain: {
				let primitives = gltf.meshes().flat_map(|mesh| mesh.primitives());
				let (materials, _) = unique_gltf_materials(primitives.map(|primitive| primitive.material()));
				crate::asset::import::plain(materials.iter().map(|material| {
					let surface = material.pbr_metallic_roughness();
					let textured = surface.base_color_texture().is_some()
						|| surface.metallic_roughness_texture().is_some()
						|| material.normal_texture().is_some()
						|| material.occlusion_texture().is_some()
						|| material.emissive_texture().is_some();
					(material.name(), textured)
				}))
			},
			holds: model_holds(
				gltf.nodes().filter(|node| node.mesh().is_some()).count(),
				gltf.animations().count(),
				gltf.images()
					.filter(|image| match image.source() {
						gltf::image::Source::Uri { uri, .. } => uri.starts_with("data:"),
						gltf::image::Source::View { .. } => true,
					})
					.count(),
			),
			files,
		})
	}

	fn classes(&self, r#type: &str) -> &'static [&'static str] {
		if r#type.eq_ignore_ascii_case(MESH_PART_ASSET_TYPE) {
			return &["Mesh"];
		}
		// The file's content and its `default_resource` setting decide which.
		&["Mesh", "Animation"]
	}

	fn identity(&self) -> u64 {
		// Lightmap UVs add a vertex stream to every mesh the handler bakes.
		u64::from(self.lightmap_uvs)
	}

	fn ignored_settings(&self) -> &'static [&'static str] {
		// Only an FBX bakes against another file's skeleton, or takes its levels from other files.
		if self.lightmap_uvs {
			&["skeleton", "lods.authored"]
		} else {
			&["skeleton", "lods.authored", "lightmap_uvs"]
		}
	}

	async fn bake<'a>(&'a self, context: BakeContext<'a>, url: ResourceId<'a>) -> Result<(), LoadErrors> {
		// Resolve the container base so generated skeleton and animation fragments never become part of the source filename.
		let base = url.get_base();

		let asset_id = ResourceId::new(base.as_ref());

		// A mesh part names the glTF to read. Every other asset is the glTF.
		let part = if asset_id.get_asset_type().eq_ignore_ascii_case(MESH_PART_ASSET_TYPE) {
			let manifest = context.resolve(asset_id).await?;
			Some(MeshPart::parse(asset_id, &manifest).map_err(|cause| {
				mesh_part_error(
					&context,
					asset_id,
					format_args!("its file is invalid. The most likely cause is {cause}. Fix the field."),
				)
			})?)
		} else {
			None
		};
		let source_id = part.as_ref().map_or(asset_id, |part| ResourceId::new(&part.source));

		let data = context.resolve(source_id).await.inspect_err(|error| {
			if part.is_some() && error.blames_source() {
				mesh_part_error(
					&context,
					asset_id,
					format_args!(
						"its model '{}' can't be read. The most likely cause is a model that was moved, renamed, or deleted. Set `source` to the model's path from the part's folder.",
						source_id.as_ref()
					),
				);
			}
		})?;
		let mut spec = context.load_sidecar(source_id).await?;
		if let Some(part) = &part {
			let settings = part.settings.clone();
			spec = Some(match spec {
				Some(spec) => crate::asset::storage_backend::merge_bead(spec, settings),
				None => settings,
			});
		}
		let part = part.as_ref().map(|part| part.node.as_str());

		// Arena-backed source bytes borrow the bake allocator, so parsing stays in this task instead of crossing a thread
		// boundary.
		let (gltf, binary_blob) = parse_gltf(source_id, &data)?;

		let fragment = url.get_fragment();
		let request = match ContainerRequest::of(fragment.as_ref().map(|fragment| fragment.as_ref())) {
			Some(request) => request,
			None if part.is_some() => ContainerRequest::Mesh,
			None => ContainerRequest::unfragmented(
				&context,
				url,
				spec.as_ref(),
				render_nodes(&gltf).any(|node| node.mesh().is_some()),
				gltf.animations().len(),
				"glTF",
				"animation clips",
			)?,
		};

		// Everything else a model stores stays the model's.
		if part.is_some()
			&& !matches!(
				request,
				ContainerRequest::Mesh | ContainerRequest::Impostor | ContainerRequest::Hull(_)
			) {
			return Err(crate::asset::missing_fragment(context, url));
		}

		let animation_fragment = match request {
			ContainerRequest::Skeleton => {
				let mut graph = import_gltf_node_graph(&gltf).map_err(|error| {
					log::error!("Failed to import glTF skeleton '{}': {error}", url.as_ref());
					LoadErrors::FailedToProcess
				})?;
				declare_root_bone(&context, spec.as_ref(), &mut graph.skeleton)?;

				return context.store(ProcessedAsset::new(url, graph.skeleton), &[]).await.map(drop);
			}
			// A material fragment bakes that one generated material, its shader, and the images it samples, without
			// the mesh.
			ContainerRequest::Material => {
				// A source variant can inherit the container graph. Only a variant request follows its binding.
				let binding = spec.as_ref().filter(|_| !url.as_ref().ends_with(".material"));
				let material =
					generated_material_for_id(&gltf, binding, url).ok_or_else(|| missing_generated_material(context, url))?;

				return resolve_gltf_materials(context, binding, source_id, &gltf, &[material])
					.await
					.map(drop);
			}
			ContainerRequest::Image(fragment) => {
				let image = image_for_gltf_fragment(&gltf, fragment).ok_or(LoadErrors::FailedToProcess)?;

				// Materials decide how an image is sampled; a standalone image falls back to its file name.
				let semantic =
					gltf_image_semantics(&gltf)[image.index()].unwrap_or_else(|| guess_semantic_from_name(url.get_base()));

				let image = load_gltf_fragment_image(context, source_id, image, binary_blob.as_deref()).await?;
				let (channels, encoding) = gltf_image_source_layout(image.format)?;
				let extent = Extent::rectangle(image.width, image.height);
				let source = ImageSource::new(extent, channels, encoding, &image.pixels);

				return store_imported_image(context, url, semantic, spec.as_ref(), source).await;
			}
			ContainerRequest::Animation(fragment) => Some(fragment),
			ContainerRequest::Mesh | ContainerRequest::Impostor | ContainerRequest::Hull(_) => None,
		};

		let required_buffers = animation_fragment
			.map(|fragment| required_gltf_animation_buffers(&gltf, fragment))
			.transpose()
			.map_err(|error| {
				log::error!("Failed to select glTF animation '{}': {error}", url.as_ref());

				LoadErrors::FailedToProcess
			})?;

		let buffers = load_gltf_buffers(
			context.asset_storage_backend(),
			source_id,
			&gltf,
			binary_blob,
			required_buffers.as_deref(),
			context.allocator(),
		)
		.await?;

		if let ContainerRequest::Hull(set) = request {
			return store_gltf_hull(context, url, spec.as_ref(), &gltf, &buffers, set, part).await;
		}

		let Some(fragment) = animation_fragment else {
			// An impostor bakes with its mesh, which is stored under the asset's own ID.
			let mesh_url = if request == ContainerRequest::Impostor { asset_id } else { url };
			return self
				.store_selected_mesh(context, mesh_url, source_id, spec.as_ref(), &gltf, &buffers, part)
				.await;
		};

		// Store the clip together with its generated skeleton dependency.
		let mut graph = import_gltf_node_graph(&gltf).map_err(|error| {
			log::error!("Failed to import glTF animation skeleton '{}': {error}", url.as_ref());
			LoadErrors::FailedToProcess
		})?;
		declare_root_bone(&context, spec.as_ref(), &mut graph.skeleton)?;
		let skeleton_id = generated_skeleton_id(base.as_ref());
		let skeleton = store_model::<SkeletonModel>(context, &skeleton_id, graph.skeleton, &[]).await?;
		let mut animation =
			import_gltf_animation(&gltf, &buffers, fragment, &graph.source_to_dense, skeleton).map_err(|error| {
				log::error!("Failed to import glTF animation '{}': {error}", url.as_ref());
				LoadErrors::FailedToProcess
			})?;
		declare_clip_events(&context, spec.as_ref(), gltf.animations().len(), &mut animation)?;
		// Read as stored, so the clip measures the root bone a post-process may have set on the skeleton.
		let skeleton = context.model(&animation.skeleton).await.inspect_err(|_| {
			context.error(format_args!(
				"Animation skeleton '{}' could not be read. The most likely cause is a skeleton that failed to bake. Bake it again.",
				animation.skeleton.id().as_str()
			));
		})?;
		animation.measure_root_displacement(&skeleton);

		context.store(ProcessedAsset::new(url, animation), &[]).await.map(drop)
	}
}
