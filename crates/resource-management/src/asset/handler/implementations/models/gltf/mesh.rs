use super::*;

/// Returns the set the node is a piece of, as written, when its name makes it a [hull node](crate::asset::hull).
pub(crate) fn gltf_hull_set<'a>(node: &gltf::Node<'a>) -> Option<&'a str> {
	crate::asset::hull::hull_node_set(node.name()?)
}

/// Returns the nodes whose geometry the model draws: every node that isn't a hull node.
pub(crate) fn render_nodes<'a>(gltf: &'a gltf::Gltf) -> impl Iterator<Item = gltf::Node<'a>> + Clone {
	gltf.nodes().filter(|node| gltf_hull_set(node).is_none())
}

/// Returns the vertex layout of a mesh made of every primitive `nodes` draw: each component that any of them has.
pub(crate) fn gltf_vertex_layout(nodes: &[gltf::Node<'_>]) -> Vec<VertexComponent> {
	let primitives = || nodes.iter().filter_map(|node| node.mesh()).flat_map(|mesh| mesh.primitives());
	[
		(VertexSemantics::Position, gltf::Semantic::Positions),
		(VertexSemantics::Normal, gltf::Semantic::Normals),
		(VertexSemantics::Tangent, gltf::Semantic::Tangents),
		(VertexSemantics::UV, gltf::Semantic::TexCoords(0)),
		(VertexSemantics::Color, gltf::Semantic::Colors(0)),
		(VertexSemantics::Joints, gltf::Semantic::Joints(0)),
		(VertexSemantics::Weights, gltf::Semantic::Weights(0)),
	]
	.into_iter()
	.filter(|(_, attribute)| primitives().any(|primitive| primitive.get(attribute).is_some()))
	.map(|(semantic, _)| VertexComponent::canonical(semantic))
	.collect()
}

/// The `GltfPrimitiveSource` struct lends one glTF primitive and its accessor data to the common mesh processor.
pub(crate) struct GltfPrimitiveSource<'a> {
	pub(crate) primitive: &'a gltf::Primitive<'a>,
	pub(crate) buffers: &'a [Cow<'a, [u8]>],
	pub(crate) material_slot: usize,
	pub(crate) transform: math::Matrix,
	pub(crate) transform_node: Option<u32>,
	pub(crate) skin: Option<u32>,
	pub(crate) skin_joint_count: Option<usize>,
}

impl<'a> GltfPrimitiveSource<'a> {
	fn reader(&self) -> gltf::mesh::Reader<'a, 'a, impl Clone + Fn(gltf::Buffer<'a>) -> Option<&'a [u8]>> {
		let buffers = self.buffers;
		self.primitive.reader(move |buffer| Some(&buffers[buffer.index()]))
	}
}

impl MeshPrimitiveSource for GltfPrimitiveSource<'_> {
	type Error = GltfImportError;

	fn material_slot(&self) -> usize {
		self.material_slot
	}

	fn transform_node(&self) -> Option<u32> {
		self.transform_node
	}

	fn skin(&self) -> Option<u32> {
		self.skin
	}

	fn indices(&self) -> Result<impl ExactSizeIterator<Item = Result<u32, Self::Error>> + '_, Self::Error> {
		Ok(self
			.reader()
			.read_indices()
			.ok_or(GltfImportError::MissingIndices)?
			.into_u32()
			.map(Ok))
	}

	fn positions(&self) -> Result<impl ExactSizeIterator<Item = Result<Point<ModelSpace>, Self::Error>> + '_, Self::Error> {
		let transform = self.transform;
		Ok(self
			.reader()
			.read_positions()
			.ok_or(GltfImportError::MissingPositions)?
			.map(move |position| {
				Ok(Point::from_maths(
					transform * Point::<ModelSpace>::from_array(position).into_maths(),
				))
			}))
	}

	fn normals(
		&self,
	) -> Result<Option<impl ExactSizeIterator<Item = Result<Vector<ModelSpace>, Self::Error>> + '_>, Self::Error> {
		let Some(normals) = self.reader().read_normals() else {
			return Ok(None);
		};
		let normal_transform = gltf_normal_transform(self.transform)?;
		Ok(Some(
			normals.map(move |normal| transform_gltf_unit_direction(&normal_transform, normal)),
		))
	}

	fn tangents(&self) -> Result<Option<impl ExactSizeIterator<Item = Result<[f32; 4], Self::Error>> + '_>, Self::Error> {
		// glTF ignores the tangents of a primitive without normals.
		if self.primitive.get(&gltf::Semantic::Normals).is_none() {
			return Ok(None);
		}
		let Some(tangents) = self.reader().read_tangents() else {
			return Ok(None);
		};
		let transform = self.transform;
		let orientation = gltf_transform_orientation(transform)?;
		Ok(Some(tangents.map(move |tangent| {
			transform_gltf_tangent(&transform, orientation, tangent)
		})))
	}

	fn uvs(&self) -> Result<Option<impl ExactSizeIterator<Item = Result<[f32; 2], Self::Error>> + '_>, Self::Error> {
		Ok(self.reader().read_tex_coords(0).map(|uvs| uvs.into_f32().map(Ok)))
	}

	fn colors(&self) -> Result<Option<impl ExactSizeIterator<Item = Result<[f32; 4], Self::Error>> + '_>, Self::Error> {
		Ok(self.reader().read_colors(0).map(|colors| colors.into_rgba_f32().map(Ok)))
	}

	fn vertex_skin(&self) -> Result<Option<impl ExactSizeIterator<Item = Result<VertexSkin, Self::Error>> + '_>, Self::Error> {
		let Some(joint_count) = self.skin_joint_count else {
			return Ok(None);
		};
		let reader = self.reader();
		let vertex_count = reader.read_positions().ok_or(GltfImportError::MissingPositions)?.len();
		Ok(Some(gltf_vertex_skin(&reader, vertex_count, joint_count)?))
	}
}
