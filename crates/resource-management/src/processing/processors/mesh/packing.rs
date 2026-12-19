/// The `MeshPrimitiveProcessingError` enum preserves source-format failures alongside common processor failures.
#[derive(Debug, PartialEq, Eq)]
pub enum MeshPrimitiveProcessingError<E> {
	Source(E),
	Processing(MeshProcessingError),
}

impl<E: std::fmt::Display> std::fmt::Display for MeshPrimitiveProcessingError<E> {
	fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
		match self {
			Self::Source(error) => error.fmt(formatter),
			Self::Processing(error) => error.fmt(formatter),
		}
	}
}

impl<E> From<MeshProcessingError> for MeshPrimitiveProcessingError<E> {
	fn from(error: MeshProcessingError) -> Self {
		Self::Processing(error)
	}
}

/// The `MeshProcessorSession` struct runs the common mesh-processing pipeline after format-specific import.
///
/// It keeps reusable scratch and final stream writers alive across borrowed primitives. Start one with [`Self::new`].
pub struct MeshProcessorSession {
	vertex_layout: Vec<VertexComponent>,
	skeleton: Option<ReferenceModel<SkeletonModel>>,
	skins: Vec<SkinBinding>,
	/// One block per vertex stream, holding the current primitive's attributes in source order until its vertices are
	/// ordered by detail level and moved to [`Self::blocks`].
	source_blocks: Vec<PackedStreamBlock>,
	/// The payload's streams, one block per stream type and detail level, created as levels appear.
	blocks: Vec<PackedStreamBlock>,
	/// Processed primitives. Until the mesh finishes, each one's material holds its material slot.
	primitives: Vec<Primitive>,
	/// The coarser levels whose pieces were scaled back to their kept area, in primitive order. Whether a
	/// primitive keeps them depends on its material, which is only known when the mesh finishes.
	area_levels: Vec<AreaLevel>,
	/// The positions of every [`AreaLevel`], each level's in one range.
	area_positions: Vec<[f32; 3]>,
	settings: MeshSettings,
	scratch: MeshProcessingScratch,
}

impl Clone for MeshProcessorSession {
	/// Copies what the session has processed, so it can finish twice: once as it is and once with more primitives, as
	/// a mesh with an impostor is stored before its impostor bakes and again after. The scratch isn't copied.
	fn clone(&self) -> Self {
		Self {
			vertex_layout: self.vertex_layout.clone(),
			skeleton: self.skeleton.clone(),
			skins: self.skins.clone(),
			source_blocks: self.source_blocks.clone(),
			blocks: self.blocks.clone(),
			primitives: self.primitives.clone(),
			area_levels: self.area_levels.clone(),
			area_positions: self.area_positions.clone(),
			settings: self.settings,
			scratch: MeshProcessingScratch::default(),
		}
	}
}

impl MeshProcessorSession {
	/// Starts a short-lived processing session that borrows one source primitive at a time.
	///
	/// Call [`Self::push_primitive`] for each imported primitive, then call [`Self::finish`] for the payload to
	/// store. Each primitive names its material by its slot in the list the finish call receives. `settings` sets how
	/// many coarser detail levels each primitive gets, how precisely the mesh is stored, and whether unskinned primitives
	/// get lightmap UVs, which the session adds to `vertex_layout` itself.
	///
	/// The model handler guarantees what the session packs: a canonical `vertex_layout`, skins whose joints name nodes
	/// of `skeleton`, and primitives whose skin and transform node match them.
	pub fn new(
		mut vertex_layout: Vec<VertexComponent>,
		skeleton: Option<ReferenceModel<SkeletonModel>>,
		skins: Vec<SkinBinding>,
		settings: MeshSettings,
	) -> Self {
		if settings.lightmap_uvs.is_some() {
			// Lightmap UVs are generated, never authored, so the session declares their stream.
			vertex_layout.push(VertexComponent::canonical(VertexSemantics::LightmapUV));
		}
		debug_assert!(is_canonical_layout(&vertex_layout), "mesh vertex layout should be canonical");
		for component in &mut vertex_layout {
			if component.semantic == VertexSemantics::Normal {
				component.format = settings.precision.normals.format().to_string();
			}
		}
		debug_assert!(
			skins.is_empty() || skeleton.is_some(),
			"skins should come with their skeleton"
		);

		// Vertex streams follow the declaration order of `VertexSemantics`, then the generated streams.
		let mut semantics = vertex_layout.iter().map(|component| component.semantic).collect::<Vec<_>>();
		semantics.sort_by_key(|semantic| *semantic as usize);
		let stream_order = semantics.into_iter().map(Streams::Vertices).chain([
			Streams::Indices(IndexStreamTypes::VertexIndices),
			Streams::Indices(IndexStreamTypes::MeshletTriangles),
			Streams::Meshlets,
			Streams::LevelPositions,
		]);

		let source_blocks = stream_order
			.enumerate()
			.map(|(order, stream_type)| PackedStreamBlock {
				stream_type,
				level: 0,
				order,
				stride: stream_stride(&vertex_layout, stream_type),
				bytes: Vec::new(),
			})
			.collect();
		Self {
			vertex_layout,
			skeleton,
			skins,
			source_blocks,
			blocks: Vec::new(),
			primitives: Vec::new(),
			area_levels: Vec::new(),
			area_positions: Vec::new(),
			settings,
			scratch: MeshProcessingScratch::default(),
		}
	}

	/// Adds a final skin binding and returns the palette index that a later source primitive should reference.
	pub fn add_skin(&mut self, skin: SkinBinding) -> u32 {
		debug_assert!(self.skeleton.is_some(), "skins should come with their skeleton");
		self.skins.push(skin);
		self.skins.len() as u32 - 1
	}

	/// Processes one borrowed primitive immediately so the handler can reuse its source-format scratch afterward.
	///
	/// A primitive with more vertices than one primitive holds becomes several, as
	/// [primitive limits](/docs/reference/assets#primitive-limits) specifies. Every fallible step of a primitive runs
	/// before it writes to the payload blocks, so a failed primitive leaves them untouched, though the parts of a split
	/// primitive pushed before the failure stay.
	pub fn push_primitive<P: MeshPrimitiveSource>(
		&mut self,
		primitive: &P,
	) -> Result<(), MeshPrimitiveProcessingError<P::Error>> {
		let vertex_count = primitive.positions().map_err(MeshPrimitiveProcessingError::Source)?.len();
		if vertex_count > MAX_PRIMITIVE_VERTICES && primitive.authored_levels().is_empty() {
			return self.push_split_primitive(primitive);
		}
		for block in &mut self.source_blocks {
			block.bytes.clear();
		}
		self.push_primitive_inner(primitive)
	}

	/// Splits `primitive` into parts that each fit a primitive and pushes them in order.
	fn push_split_primitive<P: MeshPrimitiveSource>(
		&mut self,
		primitive: &P,
	) -> Result<(), MeshPrimitiveProcessingError<P::Error>> {
		let source = SplitPrimitive::read(primitive).map_err(MeshPrimitiveProcessingError::Source)?;
		if !source.indices.len().is_multiple_of(3) {
			return Err(MeshProcessingError::InvalidTriangleIndexCount.into());
		}
		let parts = partition_triangles(&source.indices, source.vertex_count(), MAX_PRIMITIVE_VERTICES)?;
		for part in &parts {
			for block in &mut self.source_blocks {
				block.bytes.clear();
			}
			self.push_primitive_inner(&source.part(part)).map_err(|error| match error {
				MeshPrimitiveProcessingError::Processing(error) => MeshPrimitiveProcessingError::Processing(error),
				MeshPrimitiveProcessingError::Source(never) => match never {},
			})?;
		}
		Ok(())
	}

	/// Packs one primitive into aggregate stream writers while using scratch only for meshopt's random-access inputs.
	fn push_primitive_inner<P: MeshPrimitiveSource>(
		&mut self,
		primitive: &P,
	) -> Result<(), MeshPrimitiveProcessingError<P::Error>> {
		let primitive_index = self.primitives.len();
		let positions = primitive.positions().map_err(MeshPrimitiveProcessingError::Source)?;
		let position_count = positions.len();
		self.scratch.positions.clear();
		self.scratch.positions.reserve(position_count);
		for position in positions {
			self.scratch
				.positions
				.push(position.map_err(MeshPrimitiveProcessingError::Source)?.to_array());
		}
		if position_count > MAX_PRIMITIVE_VERTICES {
			return Err(MeshProcessingError::TooManyVertices {
				primitive: primitive_index,
				vertices: position_count,
			}
			.into());
		}
		let bounds = bounding_box_from_positions(&self.scratch.positions).ok_or(MeshProcessingError::InvalidPositionData)?;

		let indices = primitive.indices().map_err(MeshPrimitiveProcessingError::Source)?;
		self.scratch.indices.clear();
		self.scratch.indices.reserve(indices.len());
		for index in indices {
			self.scratch
				.indices
				.push(index.map_err(MeshPrimitiveProcessingError::Source)?);
		}
		if !self.scratch.indices.len().is_multiple_of(3) {
			return Err(MeshProcessingError::InvalidTriangleIndexCount.into());
		}
		let index_count = self.scratch.indices.len();
		let authored_levels = primitive.authored_levels();
		// Model handlers split levels into whole, nonempty, increasing ranges, and leave them out of skinned and
		// lightmapped primitives.
		debug_assert!(authored_levels_are_valid(authored_levels, index_count));
		debug_assert!(authored_levels.is_empty() || (primitive.skin().is_none() && self.settings.lightmap_uvs.is_none()));
		// Full detail ends where the first authored level starts.
		let full_end = authored_levels.first().map_or(index_count, |level| level.start);
		rewind_triangles_to_clockwise(&mut self.scratch.indices);
		// Generated lightmap UVs split vertices along chart seams, so they run before anything indexes the final vertices.
		let lightmap_uvs = match self.settings.lightmap_uvs {
			Some(settings) if primitive.skin().is_none() && !self.scratch.indices.is_empty() => {
				let texture = match settings.source {
					LightmapUvSource::Texture => texture_lightmap_uvs(primitive, primitive_index)?,
					LightmapUvSource::Generated => None,
				};
				Some(texture.unwrap_or_else(|| {
					generate_lightmap_uvs(&self.scratch.positions, &mut self.scratch.indices, settings)
				}))
			}
			_ => None,
		};
		// A layout has one UV per vertex, split or not.
		let vertex_count = lightmap_uvs.as_ref().map_or(position_count, |layout| layout.uvs.len());
		// The source fits, so only the chart seams' splits can push the primitive past the limit.
		if vertex_count > MAX_PRIMITIVE_VERTICES {
			return Err(MeshProcessingError::TooManyLightmapVertices {
				primitive: primitive_index,
				vertices: vertex_count,
			}
			.into());
		}
		for range in level_ranges(authored_levels, index_count) {
			meshopt::optimize_vertex_cache_in_place(&mut self.scratch.indices[range], vertex_count);
		}
		let mut source_streams = self.append_primitive_vertex_streams(primitive, position_count)?;
		if let Some(layout) = &lightmap_uvs {
			if layout.cramped {
				log::warn!(
					"Lightmap UV charts of primitive {primitive_index} lie closer than two texels apart. The most likely cause is that the primitive has more charts than the `lightmap_uvs.resolution` of its model's BEAD file leaves room for. Raise `lightmap_uvs.resolution` in the BEAD file. See {}.",
					crate::online_docs_url("reference/assets#lightmap-uvs")
				);
			}
			// Texture UVs keep the source vertices; only generated charts split them.
			if !layout.xref.is_empty() {
				expand_vertex_streams(
					&mut self.source_blocks,
					&mut source_streams,
					&layout.xref,
					&mut self.scratch.gather,
				);
				self.scratch.gather_positions.clear();
				self.scratch
					.gather_positions
					.extend(layout.xref.iter().map(|&vertex| self.scratch.positions[vertex as usize]));
				std::mem::swap(&mut self.scratch.positions, &mut self.scratch.gather_positions);
			}
			source_streams.push(append_generated_stream(
				source_block(&mut self.source_blocks, Streams::Vertices(VertexSemantics::LightmapUV)),
				|bytes| {
					for uv in &layout.uvs {
						write_f32_components(bytes, uv);
					}
				},
			));
		}

		// meshopt reads native-endian positions, which is what casting the position scratch gives it.
		let positions = meshopt::VertexDataAdapter::new(bytemuck::cast_slice(&self.scratch.positions), 12, 0)
			.map_err(|_| MeshProcessingError::FailedToBuildMeshlets)?;
		// A skinned primitive keeps full detail only. Its error would be measured in the bind pose and its bounds do
		// not follow the animation, so a renderer could not tell when a coarser level is safe to draw.
		let coarser_levels = if primitive.skin().is_none() {
			read_normals(&self.source_blocks, &source_streams, &mut self.scratch.normals);
			let cross_seams = seams_only_shade(&self.source_blocks, &source_streams, &positions);
			let full = &self.scratch.indices[..full_end];
			let max_levels = primitive.level_count().map_or(self.settings.lods.max_levels, |count| {
				count.min(self.settings.lods.max_levels)
			});
			let max_levels = (max_levels as usize).clamp(1, MAX_PRIMITIVE_LODS);
			// Authored levels keep their places, each measured against full detail since it carries no error of its
			// own. A level number past the limit is left out.
			let authored: Vec<(usize, SimplifiedLod)> = level_ranges(authored_levels, index_count)
				.skip(1)
				.zip(authored_levels)
				.take_while(|(_, authored)| (authored.level as usize) < max_levels)
				.map(|(range, authored)| {
					let indices = self.scratch.indices[range].to_vec();
					let error = level_distance(&self.scratch.positions, full, &indices);
					let level = SimplifiedLod {
						indices,
						error,
						generated: false,
					};
					(authored.level as usize, level)
				})
				.collect();
			// The numbers no authored level takes before an authored one are its gap, filled with levels simplified
			// from the level before it. Each is kept only while its error stays below the authored level's and the
			// authored level still removes its share of its triangles, so a gap can end up shorter than its numbers.
			let mut levels: Vec<SimplifiedLod> = Vec::with_capacity(max_levels - 1);
			for (number, level) in authored {
				let room = (number - 1).saturating_sub(levels.len());
				if room > 0 {
					let (finer, finer_error) = levels.last().map_or((full, 0.0), |level| (&level.indices[..], level.error));
					let fill = simplify_levels(
						finer,
						finer_error,
						&positions,
						&self.scratch.normals,
						cross_seams,
						&mut self.scratch.vertex_locks,
						MeshLodSettings {
							max_levels: (room + 1) as u8,
							..self.settings.lods
						},
					);
					let coarser_triangles = level.indices.len() / 3;
					levels.extend(fill.into_iter().take_while(|fill| {
						fill.error < level.error
							&& coarser_triangles as f32 <= (fill.indices.len() / 3) as f32 * (1.0 - LOD_MIN_REDUCTION)
					}));
				}
				// Selection assumes error never falls as levels get coarser.
				let error = level.error.max(levels.last().map_or(0.0, |level| level.error));
				levels.push(SimplifiedLod { error, ..level });
			}
			// The levels the authored ones leave room for simplify the coarsest of them.
			let (coarsest, base_error) = levels.last().map_or((full, 0.0), |level| (&level.indices[..], level.error));
			let generated = simplify_levels(
				coarsest,
				base_error,
				&positions,
				&self.scratch.normals,
				cross_seams,
				&mut self.scratch.vertex_locks,
				MeshLodSettings {
					max_levels: (max_levels - levels.len()) as u8,
					..self.settings.lods
				},
			);
			levels.extend(generated);
			levels
		} else {
			Vec::new()
		};

		// Level 0 is the source triangle list. Every level gets its own meshlets over the primitive's vertices.
		let level_indices =
			std::iter::once(&self.scratch.indices[..full_end]).chain(coarser_levels.iter().map(|level| &level.indices[..]));
		let levels = level_indices
			.map(|indices| {
				meshopt::clusterize::build_meshlets(
					indices,
					&positions,
					MESHLET_MAX_VERTICES,
					MESHLET_MAX_TRIANGLES,
					MESHLET_CONE_WEIGHT,
				)
			})
			.collect::<Vec<_>>();
		// Renderers address a level's meshlets with a bounded index width, so a level past it could never be drawn.
		if let Some((level, meshlets)) = levels
			.iter()
			.enumerate()
			.find(|(_, meshlets)| meshlets.len() > MAX_LEVEL_MESHLETS)
		{
			return Err(MeshProcessingError::TooManyLevelMeshlets {
				primitive: primitive_index,
				level,
				meshlets: meshlets.len(),
			}
			.into());
		}
		let vertex_counts = order_vertices_by_level(
			levels
				.iter()
				.map(|level| level.iter().flat_map(|meshlet| meshlet.vertices.iter().copied())),
			vertex_count,
			&mut self.scratch.vertex_order,
			&mut self.scratch.vertex_remap,
		);
		// Generated levels scale their pieces back to their kept area unless the asset turned it off. The material decides
		// the default, so the positions wait in the session until the mesh finishes.
		if self.settings.lods.preserve_area != Some(false) && coarser_levels.iter().any(|level| level.generated) {
			let levels =
				std::iter::once(&self.scratch.indices[..full_end]).chain(coarser_levels.iter().map(|level| &level.indices[..]));
			let pieces = pieces(&self.scratch.positions, levels, &mut self.scratch.pieces);
			let generated = coarser_levels.iter().zip(1..).filter(|(coarser, _)| coarser.generated);
			for (coarser, level) in generated {
				let vertices = &self.scratch.vertex_order[..vertex_counts[level] as usize];
				let displacement = preserve_area(
					&self.scratch.positions,
					&pieces,
					&coarser.indices,
					vertices,
					&mut self.scratch.pieces,
					&mut self.scratch.gather_positions,
				);
				let start = self.area_positions.len();
				self.area_positions.extend_from_slice(&self.scratch.gather_positions);
				self.area_levels.push(AreaLevel {
					primitive: primitive_index,
					level: level as u8,
					positions: start..self.area_positions.len(),
					displacement,
				});
			}
		}
		let errors = std::iter::once(0.0).chain(coarser_levels.iter().map(|level| level.error));
		let lods = levels
			.iter()
			.zip(errors)
			.zip(&vertex_counts)
			.map(|((meshlets, error), &vertex_count)| PrimitiveLod {
				meshlet_count: meshlets.len() as u32,
				vertex_count,
				error,
			})
			.collect();

		// Nothing below fails, so the primitive's payload writes happen only once it is known to be valid.
		let mut primitive_streams = Vec::with_capacity(source_streams.len() * levels.len() + 4 * levels.len());
		for source in &source_streams {
			split_vertex_stream(
				&self.source_blocks,
				&mut self.blocks,
				source,
				&self.scratch.vertex_order,
				&vertex_counts,
				&mut primitive_streams,
			);
		}
		let remap = &self.scratch.vertex_remap;
		for (level, meshlets) in levels.iter().enumerate() {
			let coarser_vertices = vertex_counts.get(level + 1).copied().unwrap_or(0);
			let vertex_count = vertex_counts[level] as usize;
			let level = level as u8;
			primitive_streams.push(append_generated_stream(
				level_block(&mut self.blocks, &self.source_blocks, Streams::Indices(IndexStreamTypes::VertexIndices), level),
				|bytes| {
					let mut distances = IndexDistances::new(coarser_vertices);
					for &index in meshlets.iter().flat_map(|meshlet| meshlet.vertices) {
						let index = remap[index as usize] as usize;
						debug_assert!(
							index < vertex_count,
							"Meshlet vertex index leaves its level's vertex prefix. The most likely cause is a vertex order that does not put a level's vertices before the finer levels' vertices."
						);
						bytes.extend(distances.encode(index as u16).to_le_bytes());
					}
				},
			));
			primitive_streams.push(append_generated_stream(
				level_block(
					&mut self.blocks,
					&self.source_blocks,
					Streams::Indices(IndexStreamTypes::MeshletTriangles),
					level,
				),
				|bytes| {
					for meshlet in meshlets.iter() {
						bytes.extend_from_slice(meshlet.triangles);
					}
				},
			));
			primitive_streams.push(append_generated_stream(
				level_block(&mut self.blocks, &self.source_blocks, Streams::Meshlets, level),
				|bytes| {
					for meshlet in meshlets.iter() {
						// Bounds enclose the positions as they are stored, which are only known once the mesh finishes.
						let counts = [meshlet.vertices.len(), meshlet.triangles.len() / 3].map(|count| count as u8);
						bytes.extend_from_slice(&MeshletRecord::unbounded(counts[0], counts[1]).to_bytes());
					}
				},
			));
		}

		self.primitives.push(Primitive {
			material: primitive.material_slot() as u32,
			transform_node: primitive.transform_node(),
			skin: primitive.skin(),
			streams: primitive_streams,
			bounding_box: bounds,
			bounding_sphere: bounding_sphere(&bounds, &self.scratch.positions),
			vertex_count: vertex_count as u32,
			lods,
			replaced_at: None,
			caster_radius: primitive.caster_radius(),
		});
		Ok(())
	}

	/// Returns whether any primitive is skinned.
	pub fn is_skinned(&self) -> bool {
		!self.skins.is_empty()
	}

	/// Returns whether other primitives take over from any primitive, as [`Self::replace_primitives`] makes them.
	pub fn has_takeovers(&self) -> bool {
		self.primitives.iter().any(|primitive| primitive.replaced_at.is_some())
	}

	/// Returns how many primitives the session holds, which is the index the next pushed primitive gets.
	pub fn primitive_count(&self) -> usize {
		self.primitives.len()
	}

	/// Makes the primitives `by` take the place of the primitives `replaced` from a distance on, as a billboard takes
	/// the place of the model it was made from.
	///
	/// The error between the two sets, measured at their full detail, becomes the error `replaced` ends at and the
	/// error `by` starts at, and every level of `by` adds it to its own. All of them get one bounding sphere, so a
	/// renderer that measures distance with it switches both sets together. Call it once both sets are pushed.
	pub fn replace_primitives(&mut self, replaced: std::ops::Range<usize>, by: std::ops::Range<usize>) {
		let surface = |primitives: std::ops::Range<usize>, positions: &mut Vec<[f32; 3]>| {
			let mut indices = Vec::new();
			for primitive in &self.primitives[primitives] {
				self.append_full_detail(primitive, positions, &mut indices);
			}
			indices
		};
		// Both surfaces index one list of positions, which is what the level measure takes.
		let mut positions = Vec::new();
		let replaced_indices = surface(replaced.clone(), &mut positions);
		let by_indices = surface(by.clone(), &mut positions);
		// The takeover can't come before the last level it replaces, and an error of zero would hide neither side.
		let error = self.primitives[replaced.clone()]
			.iter()
			.filter_map(|primitive| primitive.lods.last())
			.map(|lod| lod.error)
			.fold(level_distance(&positions, &replaced_indices, &by_indices), f32::max)
			.max(f32::MIN_POSITIVE);

		let involved = || replaced.clone().chain(by.clone());
		let sphere = enclosing_sphere(involved().map(|index| &self.primitives[index]));
		for index in involved() {
			self.primitives[index].bounding_sphere = sphere;
		}
		for primitive in &mut self.primitives[replaced] {
			primitive.replaced_at = Some(error);
		}
		for lod in self.primitives[by].iter_mut().flat_map(|primitive| &mut primitive.lods) {
			lod.error += error;
		}
	}

	/// Pushes the proxy box of an impostor drawn with material slot `material_slot`, and makes it take over from every
	/// primitive pushed before it once the mesh's projected diameter falls below `switch_size` of the view's shorter
	/// side, as the [impostors reference](/docs/reference/rendering/visibility/impostors#detail-level) specifies.
	///
	/// Every primitive gets the bake sphere, which bounds them all at full detail, and the method returns it. Call it
	/// once every other primitive is pushed, on a mesh without skins and without primitives that already take over
	/// from others.
	pub fn push_impostor(&mut self, material_slot: usize, switch_size: f32) -> [f32; 4] {
		debug_assert!(self.skins.is_empty(), "skinned meshes have no impostor");
		debug_assert!(
			self.primitives.iter().all(|primitive| primitive.replaced_at.is_none()),
			"an impostor takes over from primitives no other primitive takes over from"
		);
		let sphere = enclosing_sphere(self.primitives.iter());
		let error = super::super::impostor::takeover_error(sphere[3], switch_size);
		let proxy = super::super::impostor::ProxyBox::new(sphere, material_slot);
		let replaced = self.primitives.len();
		self.push_primitive(&proxy)
			.unwrap_or_else(|error| panic!("The proxy box is valid geometry, so packing it can't fail: {error:?}"));
		for primitive in &mut self.primitives[..replaced] {
			primitive.replaced_at = Some(error);
			primitive.bounding_sphere = sphere;
		}
		let impostor = &mut self.primitives[replaced];
		impostor.bounding_sphere = sphere;
		impostor.lods[0].error = error;
		sphere
	}

	/// Appends the full-detail surface of a processed `primitive`, read back from the payload blocks: its vertices to
	/// `positions` and its triangles, as indices of `positions`, to `indices`.
	fn append_full_detail(&self, primitive: &Primitive, positions: &mut Vec<[f32; 3]>, indices: &mut Vec<u32>) {
		let first = positions.len() as u32;
		// Each level's stream holds the vertices it adds to the coarser levels, so they are read coarsest first.
		for level in (0..primitive.lods.len() as u8).rev() {
			let level_positions = stored_stream(&self.blocks, primitive, Streams::Vertices(VertexSemantics::Position), level);
			positions.extend(level_positions.as_chunks().0.iter().map(read_vec3));
		}
		visit_triangles(
			stored_stream(&self.blocks, primitive, Streams::Meshlets, 0),
			stored_stream(&self.blocks, primitive, Streams::Indices(IndexStreamTypes::VertexIndices), 0),
			stored_stream(
				&self.blocks,
				primitive,
				Streams::Indices(IndexStreamTypes::MeshletTriangles),
				0,
			),
			primitive.coarser_vertex_count(0),
			|triangle| indices.extend(triangle.map(|vertex| first + u32::from(vertex))),
		)
		.expect("the session packed these streams itself");
	}

	/// Appends the authored vertex streams for one primitive.
	fn append_primitive_vertex_streams<P: MeshPrimitiveSource>(
		&mut self,
		primitive: &P,
		position_count: usize,
	) -> Result<Vec<Stream>, MeshPrimitiveProcessingError<P::Error>> {
		let vertex_skin = primitive.vertex_skin().map_err(MeshPrimitiveProcessingError::Source)?;
		debug_assert_eq!(
			primitive.skin().is_some(),
			vertex_skin.is_some(),
			"a skin should come with its weights"
		);
		debug_assert!(primitive.transform_node().is_none() || self.skeleton.is_some());

		let mut streams = Vec::with_capacity(self.vertex_layout.len());
		streams.push(append_generated_stream(
			source_block(&mut self.source_blocks, Streams::Vertices(VertexSemantics::Position)),
			|bytes| {
				for position in &self.scratch.positions {
					write_f32_components(bytes, position);
				}
			},
		));
		append_optional_f32(
			&mut streams,
			&mut self.source_blocks,
			VertexSemantics::Normal,
			position_count,
			primitive
				.normals()
				.map_err(MeshPrimitiveProcessingError::Source)?
				.map(|normals| normals.map(|normal| normal.map(Vector::to_array))),
		)?;
		append_optional_f32(
			&mut streams,
			&mut self.source_blocks,
			VertexSemantics::Tangent,
			position_count,
			primitive.tangents().map_err(MeshPrimitiveProcessingError::Source)?,
		)?;
		append_optional_f32(
			&mut streams,
			&mut self.source_blocks,
			VertexSemantics::BiTangent,
			position_count,
			primitive
				.bitangents()
				.map_err(MeshPrimitiveProcessingError::Source)?
				.map(|bitangents| bitangents.map(|bitangent| bitangent.map(Vector::to_array))),
		)?;
		append_optional_f32(
			&mut streams,
			&mut self.source_blocks,
			VertexSemantics::UV,
			position_count,
			primitive.uvs().map_err(MeshPrimitiveProcessingError::Source)?,
		)?;
		append_optional_f32(
			&mut streams,
			&mut self.source_blocks,
			VertexSemantics::Color,
			position_count,
			primitive.colors().map_err(MeshPrimitiveProcessingError::Source)?,
		)?;
		if let Some(vertex_skin) = vertex_skin {
			append_vertex_skin(
				&mut streams,
				&mut self.source_blocks,
				vertex_skin,
				&self.skins[primitive.skin().expect("a primitive with weights has a skin") as usize],
			)?;
		}

		Ok(streams)
	}

	/// Returns whether each primitive preserves area: as the settings say, or, when they leave it to the material,
	/// when its material in `slot_materials` is alpha-masked. Call it while primitives still hold material slots.
	fn primitives_preserving_area(&self, slot_materials: &[ReferenceModel<VariantModel>]) -> Vec<bool> {
		self.primitives
			.iter()
			.map(|primitive| {
				self.settings.lods.preserve_area.unwrap_or_else(|| {
					slot_materials
						.get(primitive.material as usize)
						.and_then(|material| crate::from_slice::<VariantModel>(&material.resource).ok())
						.is_some_and(|variant| matches!(variant.alpha_mode, AlphaMode::Mask(_)))
				})
			})
			.collect()
	}

	/// Finishes the mesh: its metadata, its stream descriptions, and the payload that holds every stream.
	///
	/// `materials` holds the material of each slot primitives referenced, as its bake returned it: the mesh stores
	/// their IDs, and reads their alpha modes to decide which primitives preserve area. Store the payload whole, with
	/// [`BakeContext::store_owned`](crate::asset::handler::BakeContext::store_owned), so storage can compress it.
	pub fn finish(self, materials: &[ReferenceModel<VariantModel>]) -> ProcessedMesh {
		let (mesh, stream_descriptions, blocks) = self.finish_parts(materials);
		let mut buffer = Vec::with_capacity(blocks.iter().map(|block| block.bytes.len()).sum());
		// Each block is freed once copied, so a large mesh isn't held twice.
		for block in blocks {
			buffer.extend_from_slice(&block.bytes);
		}

		ProcessedMesh {
			mesh,
			stream_descriptions,
			buffer: buffer.into_boxed_slice(),
		}
	}

	/// Builds the final metadata and returns the completed blocks in payload order.
	fn finish_parts(
		mut self,
		slot_materials: &[ReferenceModel<VariantModel>],
	) -> (MeshModel, Vec<StreamDescription>, Vec<PackedStreamBlock>) {
		// Primitives that preserve area store each coarser level's positions, and that level's error grows by the
		// farthest a vertex moved. Primitives still hold material slots here, which the default reads.
		let preserves_area = self.primitives_preserving_area(slot_materials);
		for area_level in &self.area_levels {
			if !preserves_area[area_level.primitive] {
				continue;
			}
			let positions = &self.area_positions[area_level.positions.clone()];
			let stream = append_generated_stream(
				level_block(
					&mut self.blocks,
					&self.source_blocks,
					Streams::LevelPositions,
					area_level.level,
				),
				|bytes| {
					for position in positions {
						write_f32_components(bytes, position);
					}
				},
			);
			let primitive = &mut self.primitives[area_level.primitive];
			primitive.streams.push(stream);
			primitive.lods[area_level.level as usize].error += area_level.displacement;
		}
		let position_step = self.round_positions();
		self.measure_bounds(position_step);
		for primitive in &mut self.primitives {
			// Selection assumes error never falls as levels get coarser.
			let mut error: f32 = 0.0;
			for lod in &mut primitive.lods {
				error = error.max(lod.error);
				lod.error = error;
			}
		}

// The stored mesh names each distinct variant once, in first-use order, and primitives index that list.
		// Meshes use few distinct materials, so a linear search beats hashing each variant ID.
		let mut materials: Vec<crate::Link> = Vec::with_capacity(slot_materials.len());
		for primitive in &mut self.primitives {
			let slot = primitive.material as usize;
			let material = slot_materials.get(slot).unwrap_or_else(|| {
				panic!(
					"Mesh material slot {slot} is out of range for {} materials. The most likely cause is an importer that numbered its primitives' materials differently from the list it passed to finish the mesh.",
					slot_materials.len()
				)
			});
			primitive.material = match materials
				.iter()
				.position(|existing| existing.id().as_ref() == material.id().as_ref())
			{
				Some(index) => index as u32,
				None => {
					materials.push(crate::Link::new(material.id().as_ref()));
					(materials.len() - 1) as u32
				}
			};
		}

		let active_vertex_components = self
			.vertex_layout
			.into_iter()
			.filter(|component| {
				self.blocks
					.iter()
					.find(|block| block.stream_type == Streams::Vertices(component.semantic))
					.is_some_and(|block| !block.bytes.is_empty())
			})
			.collect::<Vec<_>>();
		self.blocks.retain(|block| !block.bytes.is_empty());
		// Levels follow one another, full detail first, so a reader that loads a range of levels reads one span.
		self.blocks.sort_by_key(|block| (block.level, block.order));
		let mut streams = Vec::with_capacity(self.blocks.len());
		let mut stream_descriptions = Vec::with_capacity(self.blocks.len());
		let mut offset = 0;
		for block in &self.blocks {
			let size = block.bytes.len();
			streams.push(Stream {
				offset,
				size,
				stream_type: block.stream_type,
				level: block.level,
				stride: block.stride,
			});
			let description = StreamDescription::new(mesh_stream_name(block.stream_type, block.level), size, offset);
			stream_descriptions.push(match block.stream_type {
				// Indices are a byte or two each, which the store compresses as plain bytes.
				Streams::Indices(_) => description,
				Streams::Vertices(_) | Streams::Meshlets | Streams::LevelPositions => {
					description.with_element_size(block.stride)
				}
			});
			offset += size;
		}
		(
			MeshModel {
				skeleton: self.skeleton,
				skins: self.skins,
				vertex_components: active_vertex_components,
				position_step,
				streams,
				materials,
				primitives: self.primitives,
			},
			stream_descriptions,
			self.blocks,
		)
	}

	/// Rounds every position to a whole multiple of the mesh's position step, stores it as that multiple, and returns
	/// the step.
	///
	/// The step depends on the mesh's size, so positions stay floats until the mesh finishes. Bounding spheres grow by the
	/// farthest a vertex moved. They all grow alike, so primitives that share one keep sharing it.
	fn round_positions(&mut self) -> f32 {
		let is_position = |block: &&mut PackedStreamBlock| {
			matches!(
				block.stream_type,
				Streams::Vertices(VertexSemantics::Position) | Streams::LevelPositions
			)
		};
		let largest = self
			.blocks
			.iter_mut()
			.filter(is_position)
			.flat_map(|block| block.bytes.as_chunks().0)
			.flat_map(read_vec3)
			.fold(0.0_f32, |largest, coordinate| largest.max(coordinate.abs()));
		let extent = self
			.primitives
			.iter()
			.map(|primitive| primitive.bounding_box)
			.reduce(|bounds, next| bounds.union(&next))
			.map_or(0.0, |bounds| {
				let (min, max) = (bounds.min().to_array(), bounds.max().to_array());
				(0..3).map(|axis| max[axis] - min[axis]).fold(0.0, f32::max)
			});
		let step = self.settings.precision.step(extent, largest);
		let mut moved = 0.0_f32;
		for block in self.blocks.iter_mut().filter(is_position) {
			for bytes in block.bytes.as_chunks_mut().0 {
				let exact = read_vec3(bytes);
				*bytes = encode_position(exact, step);
				let rounded = decode_position(bytes, step);
				moved = moved.max((0..3).map(|axis| (rounded[axis] - exact[axis]).powi(2)).sum::<f32>().sqrt());
			}
		}
		for primitive in &mut self.primitives {
			primitive.bounding_sphere[3] += moved;
		}
		step
	}

	/// Measures each primitive's box and each meshlet's sphere and normal cone around the positions as they are stored.
	fn measure_bounds(&mut self, position_step: f32) {
		let position = |stored: &[u8; POSITION_SIZE]| decode_position(stored, position_step);
		let mut shared = Vec::<[f32; 3]>::new();
		let mut own = Vec::<[f32; 3]>::new();
		let mut vertices = Vec::<u32>::new();
		let mut records = Vec::<[u8; MESHLET_RECORD_SIZE]>::new();
		for primitive in &mut self.primitives {
			shared.clear();
			for level in (0..primitive.lods.len() as u8).rev() {
				let stored = stored_stream(&self.blocks, primitive, Streams::Vertices(VertexSemantics::Position), level);
				shared.extend(stored.as_chunks().0.iter().map(position));
			}
			for (number, lod) in primitive.lods.iter().enumerate() {
				let level = number as u8;
				// A level that preserves area draws its vertices at positions of its own.
				own.clear();
				let stored = stored_stream(&self.blocks, primitive, Streams::LevelPositions, level);
				own.extend(stored.as_chunks().0.iter().map(position));
				let drawn = if own.is_empty() {
					&shared[..lod.vertex_count as usize]
				} else {
					&own[..]
				};
				let Some(bounds) = bounding_box_from_positions(drawn) else {
					continue;
				};
				let corners = (bounds.min().to_array(), bounds.max().to_array());
				let adapter = meshopt::VertexDataAdapter::new(bytemuck::cast_slice(drawn), size_of::<[f32; 3]>(), 0)
					.expect("a slice of positions holds three floats each");

				let mut distances = IndexDistances::new(primitive.coarser_vertex_count(number));
				let indices = stored_stream(
					&self.blocks,
					primitive,
					Streams::Indices(IndexStreamTypes::VertexIndices),
					level,
				);
				vertices.clear();
				vertices.extend(
					indices
						.as_chunks::<2>()
						.0
						.iter()
						.map(|distance| u32::from(distances.decode(u16::from_le_bytes(*distance)))),
				);
				let mut vertices = &vertices[..];
				let mut triangles = stored_stream(
					&self.blocks,
					primitive,
					Streams::Indices(IndexStreamTypes::MeshletTriangles),
					level,
				);
				records.clear();
				for record in stored_stream(&self.blocks, primitive, Streams::Meshlets, level).as_chunks().0 {
					let counts = MeshletRecord::from_bytes(record);
					let meshlet = meshopt::clusterize::Meshlet {
						vertices: split_front(&mut vertices, counts.vertex_count as usize),
						triangles: split_front(&mut triangles, counts.triangle_count as usize * 3),
					};
					let bounds = meshopt::clusterize::compute_meshlet_bounds(meshlet, &adapter);
					let record = MeshletRecord::new(
						[counts.vertex_count, counts.triangle_count],
						meshlet.vertices.iter().map(|&vertex| drawn[vertex as usize]),
						bounds.center,
						(bounds.cone_axis_s8, bounds.cone_cutoff_s8),
						corners,
					);
					records.push(record.to_bytes());
				}
				if let Some(stream) = primitive.stream(Streams::Meshlets, level) {
					let block = self
						.blocks
						.iter_mut()
						.find(|block| block.stream_type == Streams::Meshlets && block.level == level)
						.expect("a primitive's meshlets are in their level's block");
					block.bytes[stream.offset..][..stream.size].copy_from_slice(records.as_flattened());
				}
			}
			if let Some(bounds) = bounding_box_from_positions(&shared) {
				primitive.bounding_box = bounds;
			}
		}
	}
}

/// Returns `primitive`'s range of one stored stream of `blocks`, which is empty for a level that has none.
fn stored_stream<'a>(blocks: &'a [PackedStreamBlock], primitive: &Primitive, stream_type: Streams, level: u8) -> &'a [u8] {
	let Some(stream) = primitive.stream(stream_type, level) else {
		return &[];
	};
	let block = blocks
		.iter()
		.find(|block| block.stream_type == stream_type && block.level == level)
		.expect("a primitive's stream is in its level's block");
	&block.bytes[stream.offset..][..stream.size]
}

/// Takes the first `count` values off the front of `values`.
fn split_front<'a, T>(values: &mut &'a [T], count: usize) -> &'a [T] {
	let (front, rest) = values.split_at(count);
	*values = rest;
	front
}

/// The `ProcessedMesh` struct stores the packed mesh resource and its stream payload.
#[derive(Debug)]
pub struct ProcessedMesh {
	pub mesh: MeshModel,
	pub stream_descriptions: Vec<StreamDescription>,
	pub buffer: Box<[u8]>,
}

#[derive(Default)]
struct MeshProcessingScratch {
	positions: Vec<[f32; 3]>,
	indices: Vec<u32>,
	/// Normals of the current primitive, three components per vertex, for simplification.
	normals: Vec<f32>,
	/// Lock storage the simplifier requires alongside attributes.
	vertex_locks: Vec<bool>,
	/// Source vertex of each output vertex.
	vertex_order: Vec<u32>,
	/// Output vertex of each source vertex.
	vertex_remap: Vec<u32>,
	/// Staging for a vertex stream or the positions while lightmap UVs split their vertices or a level scales its
	/// pieces.
	gather: Vec<u8>,
	gather_positions: Vec<[f32; 3]>,
	pieces: PieceScratch,
}

/// The `AreaLevel` struct holds one coarser level's preserved-area positions until the mesh finishes and its
/// primitive's material decides whether they are stored.
#[derive(Clone)]
struct AreaLevel {
	primitive: usize,
	level: u8,
	/// The level's positions in [`MeshProcessorSession::area_positions`], one per vertex of the level, in output order.
	positions: std::ops::Range<usize>,
	/// The farthest a vertex of the level's triangles moved, which its error grows by.
	displacement: f32,
}

#[derive(Clone)]
struct PackedStreamBlock {
	stream_type: Streams,
	level: u8,
	/// Position of the stream type in the payload's stream order, within its level.
	order: usize,
	/// The size of one stored element. While a primitive's normals wait in a source block, they are still three floats.
	stride: usize,
	bytes: Vec<u8>,
}

fn append_optional_f32<const N: usize, I, E>(
	primitive_streams: &mut Vec<Stream>,
	blocks: &mut [PackedStreamBlock],
	semantic: VertexSemantics,
	position_count: usize,
	values: Option<I>,
) -> Result<(), MeshPrimitiveProcessingError<E>>
where
	I: ExactSizeIterator<Item = Result<[f32; N], E>>,
{
	let Some(values) = values else {
		return Ok(());
	};
	if values.len() != position_count {
		return Err(MeshProcessingError::AttributeLengthMismatch(semantic).into());
	}
	let stream_type = Streams::Vertices(semantic);
	// Model handlers read only the attributes the layout declares.
	let block = source_block(blocks, stream_type);
	let offset = block.bytes.len();
	for value in values {
		write_f32_components(&mut block.bytes, &value.map_err(MeshPrimitiveProcessingError::Source)?);
	}
	primitive_streams.push(Stream {
		offset,
		size: block.bytes.len() - offset,
		stream_type,
		level: 0,
		stride: size_of::<[f32; N]>(),
	});
	Ok(())
}

/// Appends the joints and weights of one skinned primitive, which model handlers import with one normalized value per
/// position.
fn append_vertex_skin<I, E>(
	primitive_streams: &mut Vec<Stream>,
	blocks: &mut [PackedStreamBlock],
	values: I,
	skin: &SkinBinding,
) -> Result<(), MeshPrimitiveProcessingError<E>>
where
	I: ExactSizeIterator<Item = Result<VertexSkin, E>>,
{
	let block_index = |semantic| {
		blocks
			.iter()
			.position(|block| block.stream_type == Streams::Vertices(semantic))
			.expect("a skinned layout should declare joints and weights")
	};
	let joints_index = block_index(VertexSemantics::Joints);
	let weights_index = block_index(VertexSemantics::Weights);
	let joints_offset = blocks[joints_index].bytes.len();
	let weights_offset = blocks[weights_index].bytes.len();
	for value in values {
		let value = value.map_err(MeshPrimitiveProcessingError::Source)?;
		debug_assert!(is_normalized_vertex_skin(&value, skin));
		blocks[joints_index]
			.bytes
			.extend_from_slice(value.joints.map(u16::to_le_bytes).as_flattened());
		write_f32_components(&mut blocks[weights_index].bytes, &value.weights);
	}
	for (index, offset, semantic) in [
		(joints_index, joints_offset, VertexSemantics::Joints),
		(weights_index, weights_offset, VertexSemantics::Weights),
	] {
		let stream_type = Streams::Vertices(semantic);
		primitive_streams.push(Stream {
			offset,
			size: blocks[index].bytes.len() - offset,
			stream_type,
			level: 0,
			stride: blocks[index].stride,
		});
	}
	Ok(())
}

/// Appends what `write` produces to `block` and returns the range it wrote.
fn append_generated_stream(block: &mut PackedStreamBlock, write: impl FnOnce(&mut Vec<u8>)) -> Stream {
	let offset = block.bytes.len();
	write(&mut block.bytes);
	Stream {
		offset,
		size: block.bytes.len() - offset,
		stream_type: block.stream_type,
		level: block.level,
		stride: block.stride,
	}
}

/// Returns the source block that collects the current primitive's `stream_type` attributes.
fn source_block(source_blocks: &mut [PackedStreamBlock], stream_type: Streams) -> &mut PackedStreamBlock {
	source_blocks
		.iter_mut()
		.find(|block| block.stream_type == stream_type)
		.expect("processor stream order should contain every generated stream")
}

/// Returns the payload block for `stream_type` at `level`, creating it with the stride and order of its source block.
fn level_block<'a>(
	blocks: &'a mut Vec<PackedStreamBlock>,
	source_blocks: &[PackedStreamBlock],
	stream_type: Streams,
	level: u8,
) -> &'a mut PackedStreamBlock {
	let index = match blocks
		.iter()
		.position(|block| block.stream_type == stream_type && block.level == level)
	{
		Some(index) => index,
		None => {
			let template = source_blocks
				.iter()
				.find(|block| block.stream_type == stream_type)
				.expect("processor stream order should contain every generated stream");
			blocks.push(PackedStreamBlock {
				stream_type,
				level,
				order: template.order,
				stride: template.stride,
				bytes: Vec::new(),
			});
			blocks.len() - 1
		}
	};
	&mut blocks[index]
}

/// Orders a primitive's vertices by the coarsest detail level that uses them, coarsest first, and returns how many
/// vertices each level needs.
///
/// `levels` yields each level's meshlet vertex indices, finest first. A level then uses only vertices that it or a
/// coarser level introduces, which is a prefix of the order, so a renderer holding a level holds every coarser level's
/// vertices and loads a finer level by appending. Within a level, vertices follow the order its meshlets first name them
/// in, which keeps neighbors together and lets [`IndexDistances`] store most names in few bits. Vertices no level uses go
/// last, with full detail. `order` receives the source vertex of each output vertex and `remap` the output vertex of each
/// source vertex.
fn order_vertices_by_level<L: Iterator<Item = u32>>(
	levels: impl DoubleEndedIterator<Item = L> + ExactSizeIterator,
	vertex_count: usize,
	order: &mut Vec<u32>,
	remap: &mut Vec<u32>,
) -> Vec<u32> {
	const UNPLACED: u32 = u32::MAX;
	order.clear();
	remap.clear();
	remap.resize(vertex_count, UNPLACED);
	let mut place = |vertex: u32, order: &mut Vec<u32>| {
		let output = &mut remap[vertex as usize];
		if *output == UNPLACED {
			*output = order.len() as u32;
			order.push(vertex);
		}
	};
	let mut counts = Vec::with_capacity(levels.len());
	for indices in levels.rev() {
		for vertex in indices {
			place(vertex, order);
		}
		counts.push(order.len() as u32);
	}
	for vertex in 0..vertex_count as u32 {
		place(vertex, order);
	}
	counts.reverse();
	if let Some(full) = counts.first_mut() {
		*full = vertex_count as u32;
	}
	counts
}

/// Moves one primitive vertex stream from its source block into the payload's level blocks, in level order.
///
/// Level k receives the vertices it adds to the coarser levels: output vertices `vertex_counts[k + 1]..vertex_counts[k]`.
/// A stream that only some primitives carry, such as skin joints, follows the same split. Normals are encoded on the way
/// when the mesh stores them as octahedral ones.
fn split_vertex_stream(
	source_blocks: &[PackedStreamBlock],
	blocks: &mut Vec<PackedStreamBlock>,
	source: &Stream,
	order: &[u32],
	vertex_counts: &[u32],
	primitive_streams: &mut Vec<Stream>,
) {
	let source_bytes = &source_blocks
		.iter()
		.find(|block| block.stream_type == source.stream_type)
		.expect("a primitive stream is appended to a block of its type")
		.bytes[source.offset..source.offset + source.size];
	for level in 0..vertex_counts.len() {
		let first = vertex_counts.get(level + 1).copied().unwrap_or(0) as usize;
		let last = vertex_counts[level] as usize;
		if first == last {
			continue;
		}
		let block = level_block(blocks, source_blocks, source.stream_type, level as u8);
		let octahedral =
			source.stream_type == Streams::Vertices(VertexSemantics::Normal) && block.stride == OCTAHEDRAL_NORMAL_SIZE;
		primitive_streams.push(append_generated_stream(block, |bytes| {
			for &vertex in &order[first..last] {
				let value = &source_bytes[vertex as usize * source.stride..][..source.stride];
				if octahedral {
					let normal = read_vec3(value.first_chunk().expect("a source normal is three floats"));
					bytes.extend_from_slice(encode_octahedral_normal(normal).map(u16::to_le_bytes).as_flattened());
				} else {
					bytes.extend_from_slice(value);
				}
			}
		}));
	}
}

/// Copies each of one primitive's source streams through `xref`, the source vertex of each vertex lightmap UVs split
/// the primitive into, so every attribute follows its vertex to the charts it lies on.
fn expand_vertex_streams(source_blocks: &mut [PackedStreamBlock], streams: &mut [Stream], xref: &[u32], gather: &mut Vec<u8>) {
	for stream in streams {
		let block = source_blocks
			.iter_mut()
			.find(|block| block.stream_type == stream.stream_type)
			.expect("a primitive stream is appended to a block of its type");
		let bytes = &block.bytes[stream.offset..stream.offset + stream.size];
		gather.clear();
		for &vertex in xref {
			gather.extend_from_slice(&bytes[vertex as usize * stream.stride..][..stream.stride]);
		}
		block.bytes.truncate(stream.offset);
		block.bytes.extend_from_slice(gather);
		stream.size = gather.len();
	}
}

/// Returns a sphere around `positions`, as xyz center and w radius, centered on their bounding box.
///
/// Centering on the box keeps it close to the smallest sphere for the elongated shapes meshes usually have.
fn bounding_sphere(bounds: &AABB<ModelSpace>, positions: &[[f32; 3]]) -> [f32; 4] {
	let center = bounds.center().to_array();
	let radius = positions
		.iter()
		.map(|position| (0..3).map(|axis| (position[axis] - center[axis]).powi(2)).sum::<f32>().sqrt())
		.fold(0.0f32, f32::max);
	[center[0], center[1], center[2], radius]
}

/// Reports whether `levels` split `index_count` triangle indices into full detail and coarser levels that each hold
/// at least one whole triangle, numbered in increasing order from 1.
fn authored_levels_are_valid(levels: &[AuthoredLevel], index_count: usize) -> bool {
	// Every range holding at least one index also keeps the starts in order and inside the list.
	levels.iter().all(|level| level.start.is_multiple_of(3))
		&& level_ranges(levels, index_count).all(|range| !range.is_empty())
		&& levels.first().is_none_or(|level| level.level >= 1)
		&& levels.windows(2).all(|pair| pair[0].level < pair[1].level)
}

/// Yields the index range of full detail, then of each of the `levels` of a primitive with `index_count` triangle
/// indices.
fn level_ranges(levels: &[AuthoredLevel], index_count: usize) -> impl Iterator<Item = std::ops::Range<usize>> + '_ {
	let starts = levels.iter().map(|level| level.start);
	std::iter::once(0)
		.chain(starts.clone())
		.zip(starts.chain([index_count]))
		.map(|(start, end)| start..end)
}

/// Copies the normals just packed for one primitive into `scratch`, three components per vertex. Leaves it empty
/// when the primitive has no normals.
///
/// Attributes stream from the source straight into their blocks, so the packed bytes are the only copy the simplifier
/// can read at random.
fn read_normals(blocks: &[PackedStreamBlock], primitive_streams: &[Stream], scratch: &mut Vec<f32>) {
	let stream_type = Streams::Vertices(VertexSemantics::Normal);
	scratch.clear();
	let Some(stream) = primitive_streams.iter().find(|stream| stream.stream_type == stream_type) else {
		return;
	};
	let block = blocks
		.iter()
		.find(|block| block.stream_type == stream_type)
		.expect("a primitive stream is appended to a block of its type");
	// The block is a byte vector with no alignment guarantee, so each component is decoded instead of cast.
	let bytes = block.bytes[stream.offset..stream.offset + stream.size].as_chunks::<4>().0;
	scratch.extend(bytes.iter().map(|bytes| f32::from_le_bytes(*bytes)));
}

/// Returns whether vertices at the same position differ in nothing but the directions they shade with, as those of flat
/// faces and hard edges do.
///
/// The simplifier keeps every seam by default, so a flat-shaded primitive, where each edge is one, would get no coarser
/// levels. A collapse across a seam in shading only changes shading, which the simplifier weighs, while one across a
/// seam in texture coordinates smears the texture.
fn seams_only_shade(
	blocks: &[PackedStreamBlock],
	primitive_streams: &[Stream],
	positions: &meshopt::VertexDataAdapter<'_>,
) -> bool {
	let welded = meshopt::generate_position_remap(positions);
	let mapped = primitive_streams.iter().filter(|stream| {
		matches!(
			stream.stream_type,
			Streams::Vertices(VertexSemantics::UV | VertexSemantics::LightmapUV | VertexSemantics::Color)
		)
	});
	mapped.into_iter().all(|stream| {
		let block = blocks
			.iter()
			.find(|block| block.stream_type == stream.stream_type)
			.expect("a primitive stream is appended to a block of its type");
		let bytes = &block.bytes[stream.offset..stream.offset + stream.size];
		let value = |vertex: usize| &bytes[vertex * stream.stride..][..stream.stride];
		welded
			.iter()
			.enumerate()
			.all(|(vertex, &first)| value(vertex) == value(first as usize))
	})
}

fn write_f32_components<const N: usize>(bytes: &mut Vec<u8>, value: &[f32; N]) {
	bytes.extend_from_slice(value.map(f32::to_le_bytes).as_flattened());
}

fn read_vec3(bytes: &[u8; size_of::<[f32; 3]>()]) -> [f32; 3] {
	let components: &[[u8; 4]; 3] = bytemuck::cast_ref(bytes);
	components.map(f32::from_le_bytes)
}

fn bounding_box_from_positions(positions: &[[f32; 3]]) -> Option<AABB<ModelSpace>> {
	let first = *positions.first()?;
	let (mut minimum, mut maximum) = (first, first);
	for position in positions {
		if position.iter().any(|component| !component.is_finite()) {
			return None;
		}
		for axis in 0..3 {
			minimum[axis] = minimum[axis].min(position[axis]);
			maximum[axis] = maximum[axis].max(position[axis]);
		}
	}
	Some(AABB::new(Point::from_array(minimum), Point::from_array(maximum)))
}

/// Rewinds counter-clockwise source triangles so processed meshes always use clockwise front faces.
pub(super) fn rewind_triangles_to_clockwise(indices: &mut [u32]) {
	debug_assert!(
		indices.len().is_multiple_of(3),
		"Triangle index streams must be emitted in groups of three"
	);
	for triangle in indices.as_chunks_mut::<3>().0 {
		triangle.swap(1, 2);
	}
}

/// Returns the element stride of `stream_type`. Vertex streams take it from their declared format.
fn stream_stride(vertex_layout: &[VertexComponent], stream_type: Streams) -> usize {
	match stream_type {
		Streams::Vertices(semantic) => vertex_layout
			.iter()
			.find(|component| component.semantic == semantic)
			.and_then(VertexComponent::size)
			.expect("validated vertex layouts declare a sized format for every stream"),
		Streams::Indices(IndexStreamTypes::VertexIndices) => size_of::<u16>(),
		Streams::Indices(IndexStreamTypes::MeshletTriangles) => size_of::<u8>(),
		Streams::Meshlets => MESHLET_RECORD_SIZE,
		Streams::LevelPositions => POSITION_SIZE,
	}
}

/// Returns the payload name of a mesh stream, such as `level[0].Vertex.Position`.
fn mesh_stream_name(stream_type: Streams, level: u8) -> String {
	format!("level[{level}].{}", stream_name(stream_type))
}

fn stream_name(stream_type: Streams) -> &'static str {
	match stream_type {
		Streams::Vertices(VertexSemantics::Position) => "Vertex.Position",
		Streams::Vertices(VertexSemantics::Normal) => "Vertex.Normal",
		Streams::Vertices(VertexSemantics::Tangent) => "Vertex.Tangent",
		Streams::Vertices(VertexSemantics::BiTangent) => "Vertex.BiTangent",
		Streams::Vertices(VertexSemantics::UV) => "Vertex.UV",
		Streams::Vertices(VertexSemantics::Color) => "Vertex.Color",
		Streams::Vertices(VertexSemantics::Joints) => "Vertex.Joints",
		Streams::Vertices(VertexSemantics::Weights) => "Vertex.Weights",
		Streams::Vertices(VertexSemantics::LightmapUV) => "Vertex.LightmapUV",
		Streams::Indices(IndexStreamTypes::VertexIndices) => "VertexIndices",
		Streams::Indices(IndexStreamTypes::MeshletTriangles) => "MeshletTriangles",
		Streams::Meshlets => "Meshlets",
		Streams::LevelPositions => "LevelPositions",
	}
}

const MESHLET_MAX_VERTICES: usize = 64;
use super::MESHLET_MAX_TRIANGLES;
use crate::resources::geometry::mesh::MAX_PRIMITIVE_VERTICES;
const MESHLET_CONE_WEIGHT: f32 = 0.25;

use math::{AABB, Point, Vector};

use super::{
	MeshSettings,
	coverage::{PieceScratch, pieces, preserve_area},
	lightmap_uvs::{LightmapUvSource, LightmapUvs, generate_lightmap_uvs},
	lod::{LOD_MIN_REDUCTION, SimplifiedLod, MeshLodSettings, level_distance, simplify_levels},
	source::{AuthoredLevel, MeshPrimitiveSource, VertexSkin},
	split::{SplitPrimitive, partition_triangles},
	validation::{MeshProcessingError, is_canonical_layout, is_normalized_vertex_skin},
};
use crate::{
	ReferenceModel, StreamDescription,
	resources::{
		ModelSpace,
		shading::material::VariantModel,
		geometry::mesh::{MAX_LEVEL_MESHLETS, MAX_PRIMITIVE_LODS, MeshModel, Primitive, PrimitiveLod},
		geometry::streams::{
			IndexDistances, MESHLET_RECORD_SIZE, MeshletRecord, OCTAHEDRAL_NORMAL_SIZE, POSITION_SIZE, decode_position,
			encode_octahedral_normal, encode_position, visit_triangles,
		},
		geometry::skeleton::{SkeletonModel, SkinBinding},
	},
	types::{AlphaMode, IndexStreamTypes, Stream, Streams, VertexComponent, VertexSemantics},
};

/// Reads the texture UVs of `primitive` as its lightmap UVs, or returns `None`, with a warning, when it has none or they
/// leave the unit square, so the caller generates lightmap UVs instead.
fn texture_lightmap_uvs<P: MeshPrimitiveSource>(
	primitive: &P,
	primitive_index: usize,
) -> Result<Option<LightmapUvs>, MeshPrimitiveProcessingError<P::Error>> {
	let docs = crate::online_docs_url("reference/assets#lightmap-uvs");
	let Some(uvs) = primitive.uvs().map_err(MeshPrimitiveProcessingError::Source)? else {
		log::warn!(
			"Primitive {primitive_index} gets generated lightmap UVs instead of its texture UVs. The most likely cause is that it has no texture UVs. Remove `lightmap_uvs.source` from its model's BEAD file, or give the model texture UVs. See {docs}."
		);
		return Ok(None);
	};
	let uvs = uvs
		.collect::<Result<Vec<[f32; 2]>, _>>()
		.map_err(MeshPrimitiveProcessingError::Source)?;
	// The lightmap stores UVs as UNORM16, so a coordinate outside the unit square would clamp onto its edge.
	if uvs.iter().flatten().any(|value| !(0.0..=1.0).contains(value)) {
		log::warn!(
			"Primitive {primitive_index} gets generated lightmap UVs instead of its texture UVs. The most likely cause is that its texture UVs repeat or leave the unit square. Remove `lightmap_uvs.source` from its model's BEAD file, or use a model whose texture UVs map every surface once. See {docs}."
		);
		return Ok(None);
	}
	Ok(Some(LightmapUvs {
		xref: Vec::new(),
		uvs,
		cramped: false,
	}))
}

/// Returns a sphere around the spheres of `primitives`, centered on the box around them, as xyz center and w radius.
fn enclosing_sphere<'a>(primitives: impl Iterator<Item = &'a Primitive> + Clone) -> [f32; 4] {
	let (mut min, mut max) = ([f32::INFINITY; 3], [f32::NEG_INFINITY; 3]);
	for primitive in primitives.clone() {
		let [x, y, z, radius] = primitive.bounding_sphere;
		for (axis, center) in [x, y, z].into_iter().enumerate() {
			min[axis] = min[axis].min(center - radius);
			max[axis] = max[axis].max(center + radius);
		}
	}
	let center: [f32; 3] = std::array::from_fn(|axis| (min[axis] + max[axis]) * 0.5);
	let radius = primitives
		.map(|primitive| {
			let [x, y, z, radius] = primitive.bounding_sphere;
			let offset = [x - center[0], y - center[1], z - center[2]];
			offset.iter().map(|component| component * component).sum::<f32>().sqrt() + radius
		})
		.fold(0.0, f32::max);
	[center[0], center[1], center[2], radius]
}
